use std::{
    fs,
    path::PathBuf,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use teeup_cli::{
    build_provider,
    provider::{DeploySpec, render_confidential_compose},
    state::{SessionRecord, SessionStore},
    watchdog::wait_for_idle,
};
use teeup_protocol::model_digest::compute_model_path_digest;
use teeup_proxy::client::{AttestedClient, AttestedClientConfig};
use teeup_verifier::VerificationPolicy;

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("teeup-cli-test-{label}-{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn e2e_local_provider_with_measured_model_dir_and_idle_auto_shutdown() {
    let root = temp_dir("idle-e2e");
    let store = SessionStore::new(root.join("home")).unwrap();
    let model_dir = root.join("qwen3-weights");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), br#"{"arch":"qwen3"}"#).unwrap();
    fs::write(model_dir.join("model-00001.safetensors"), b"real-model-weights-v1").unwrap();

    let expected_digest = compute_model_path_digest(&model_dir).unwrap().digest;

    let provider = build_provider("local").unwrap();
    let spec = DeploySpec {
        name: "idle-test".to_string(),
        model_id: "Qwen/Qwen3-32B".to_string(),
        model_digest: Some(expected_digest.clone()),
        model_dir: Some(model_dir.clone()),
        gateway_image: "unused".to_string(),
        vllm_image: "unused".to_string(),
        workdir: store.workdir_for("idle-test").unwrap(),
        padding_block: 256,
        region_or_zone: None,
        gpu_type: None,
        local_upstream: None,
        dry_run: false,
    };

    let provisioned = provider.up(&spec).await.unwrap();
    assert_eq!(
        provisioned.resolved_model_digest.as_deref(),
        Some(expected_digest.as_str())
    );

    let session = SessionRecord {
        name: spec.name.clone(),
        cloud: "local".to_string(),
        instance_id: provisioned.instance_id.clone(),
        model_id: spec.model_id.clone(),
        model_digest: provisioned.resolved_model_digest.clone(),
        remote_gateway_url: provisioned.remote_gateway_url.clone(),
        local_proxy_addr: "127.0.0.1:0".to_string(),
        idle_timeout_secs: 1,
        created_at_unix: 0,
        metadata: provisioned.metadata.clone(),
    };
    store.save(&session).unwrap();
    assert_eq!(store.list().unwrap().len(), 1);

    let policy = VerificationPolicy {
        allow_mock: true,
        allow_any_measurement: false,
        require_gpu_attestation: true,
        allowed_measurements: provisioned.expected_measurement.into_iter().collect(),
        expected_model_id: Some(spec.model_id.clone()),
        expected_model_digest: Some(expected_digest),
        trusted_mock_signers_b64: provisioned.expected_mock_signer_b64.into_iter().collect(),
        max_quote_age_secs: 300,
    };
    let client = Arc::new(
        AttestedClient::new(AttestedClientConfig {
            remote_gateway_url: provisioned.remote_gateway_url.clone(),
            policy,
            padding_block: 256,
            reverify_interval_secs: 600,
            pccs_url: None,
            nras_jwks_url: None,
            allow_tcb_out_of_date: false,
        })
        .unwrap(),
    );
    let verified = client.verify_and_pin().await.unwrap();
    assert!(verified.gpu_verified);
    client.probe_model(&session.model_id).await.unwrap();
    let error = client.probe_model("unavailable/model").await.unwrap_err();
    assert!(error.to_string().contains("missing from /v1/models"));
    assert_eq!(client.in_flight_requests(), 0);

    // Monotonic Idle Watchdog MUST trigger after 1s of inactivity
    tokio::time::timeout(
        Duration::from_secs(3),
        wait_for_idle(Arc::clone(&client), 1, Duration::from_millis(100)),
    )
    .await
    .expect("idle watchdog should trigger within 3 seconds");

    provider.down(&session).await.unwrap();
    store.delete(&session.name).unwrap();
    assert!(store.list().unwrap().is_empty());

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn startup_fails_closed_when_mounted_model_weights_are_tampered() {
    let root = temp_dir("tampered-weights");
    let model_dir = root.join("weights");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("model.safetensors"), b"authentic-weights").unwrap();
    let official_digest = compute_model_path_digest(&model_dir).unwrap().digest;

    fs::write(model_dir.join("model.safetensors"), b"authentic-weightS").unwrap();

    let provider = build_provider("local").unwrap();
    let spec = DeploySpec {
        name: "tamper-test".to_string(),
        model_id: "Qwen/Qwen3-32B".to_string(),
        model_digest: Some(official_digest),
        model_dir: Some(model_dir),
        gateway_image: "unused".to_string(),
        vllm_image: "unused".to_string(),
        workdir: root.join("work"),
        padding_block: 256,
        region_or_zone: None,
        gpu_type: None,
        local_upstream: None,
        dry_run: false,
    };

    let err = provider.up(&spec).await.unwrap_err().to_string();
    assert!(
        err.contains("MODEL INTEGRITY CHECK FAILED"),
        "expected fail-closed integrity error, got: {err}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[tokio::test]
async fn cloud_providers_render_safe_manifests_and_gate_unfinished_live_backends() {
    let root = temp_dir("dry-run");
    let model_dir = root.join("shared-models");
    fs::create_dir_all(&model_dir).unwrap();

    for cloud in ["docker", "phala", "gcp", "azure"] {
        let workdir = root.join(cloud);
        fs::create_dir_all(&workdir).unwrap();
        let provider = build_provider(cloud).unwrap();
        let spec = DeploySpec {
            name: format!("test-{cloud}"),
            model_id: "Qwen/Qwen3-32B".to_string(),
            model_digest: Some("sha256:expected1234".to_string()),
            model_dir: Some(model_dir.clone()),
            gateway_image: "ghcr.io/teeup/teeup-gateway:v0.1".to_string(),
            vllm_image: "vllm/vllm-openai:latest".to_string(),
            workdir: workdir.clone(),
            padding_block: 256,
            region_or_zone: None,
            gpu_type: None,
            local_upstream: None,
            dry_run: true,
        };

        let provisioned = provider.up(&spec).await.unwrap();
        assert!(!provisioned.instance_id.is_empty());

        let manifest_path = match cloud {
            "docker" => workdir.join("docker-compose.yml"),
            "phala" => workdir.join("docker-compose.dstack.yml"),
            "gcp" => workdir.join("startup-script.sh"),
            _ => workdir.join("cloud-init.yaml"),
        };
        let content = fs::read_to_string(&manifest_path).unwrap();
        assert!(content.contains("--no-enable-prefix-caching"));
        assert!(content.contains("--disable-log-requests"));
        assert!(content.contains("TEEUP_MODEL_DIR"));
        assert!(content.contains("TEEUP_EXPECTED_MODEL_DIGEST"));
        if cloud == "phala" {
            assert!(content.contains("/var/run/dstack.sock"));
            assert!(content.contains("nvattest"));
        }
        if cloud == "gcp" {
            assert!(content.contains("/sys/kernel/config/tsm/report"));
            assert!(content.contains("linux-tdx"));
            assert!(content.contains("nvattest"));
        }
        if cloud == "azure" {
            // P0-6 regression: Live Azure provisioning MUST fail closed until AMD SEV-SNP verifier is enabled
            let mut live_spec = spec.clone();
            live_spec.dry_run = false;
            assert!(provider.up(&live_spec).await.is_err());
        }
    }

    // P0-2 regression: --expected-model-digest without --model-dir MUST fail closed (no fake declared digest!)
    let unmeasured_digest_spec = DeploySpec {
        name: "unmeasured".to_string(),
        model_id: "Qwen/Qwen3-32B".to_string(),
        model_digest: Some("sha256:expected1234".to_string()),
        model_dir: None,
        gateway_image: "img".to_string(),
        vllm_image: "img".to_string(),
        workdir: root.clone(),
        padding_block: 256,
        region_or_zone: None,
        gpu_type: None,
        local_upstream: None,
        dry_run: true,
    };
    let err = render_confidential_compose(&unmeasured_digest_spec, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--model-dir"), "unexpected error: {err}");

    // P0-6 regression: YAML injection via newline in model_id MUST be rejected
    let bad_spec = DeploySpec {
        name: "inj".to_string(),
        model_id: "Qwen\n      TEEUP_TEE_MODE: mock".to_string(),
        model_digest: None,
        model_dir: None,
        gateway_image: "img".to_string(),
        vllm_image: "img".to_string(),
        workdir: root.clone(),
        padding_block: 256,
        region_or_zone: None,
        gpu_type: None,
        local_upstream: None,
        dry_run: true,
    };
    assert!(render_confidential_compose(&bad_spec, true).is_err());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn session_reservation_and_partial_recovery() {
    let root = temp_dir("recovery");
    let store = SessionStore::new(root.clone()).unwrap();
    let second = SessionStore::new(root.clone()).unwrap();
    let lock = store.try_lock("active").unwrap().unwrap();
    assert!(second.try_lock("active").unwrap().is_none());
    assert!(second.try_lock("other").unwrap().is_some());
    drop(lock);
    assert!(second.try_lock("active").unwrap().is_some());
    assert_ne!(store.stop_path("active", 1).unwrap(), store.stop_path("active", 2).unwrap());

    let mut rec = SessionRecord {
        name: "active".into(),
        cloud: "local".into(),
        instance_id: "first".into(),
        model_id: "model".into(),
        model_digest: None,
        remote_gateway_url: String::new(),
        local_proxy_addr: String::new(),
        idle_timeout_secs: 1,
        created_at_unix: 1,
        metadata: Default::default(),
    };
    store.save(&rec).unwrap();
    rec.instance_id = "second".into();
    store.save(&rec).unwrap();
    fs::write(root.join("sessions/corrupt.json"), "{").unwrap();
    fs::write(root.join("sessions/partial.tmp"), "{").unwrap();
    let mut errors = Vec::new();
    let records = second.list_with_errors(&mut errors).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].instance_id, "second");
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("corrupt.json"));
    assert!(second.list().is_err());
    fs::remove_dir_all(root).unwrap();
}
