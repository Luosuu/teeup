use std::{net::SocketAddr, sync::Arc};

use serde_json::{Value, json};
use teeup_gateway::{
    attestation::MockAttestationProvider,
    mock_llm::mock_llm_router,
    server::{GatewayConfig, GatewayState, build_router as build_gateway_router},
};
use teeup_proxy::{
    client::{AttestedClient, AttestedClientConfig},
    server::build_router as build_proxy_router,
};
use teeup_verifier::VerificationPolicy;
use tokio::net::TcpListener;

async fn spawn_stack(
    measurement: &str,
    model_id: &str,
    model_digest: &str,
) -> (SocketAddr, String) {
    let llm_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    let model_owned = model_id.to_string();
    tokio::spawn(async move {
        axum::serve(llm_listener, mock_llm_router(model_owned))
            .await
            .unwrap();
    });

    let mock_att = MockAttestationProvider::new(
        measurement.to_string(),
        true,
        "Mock-H100-80GB".to_string(),
        "on".to_string(),
    );
    let signer_pubkey = mock_att.signer_pubkey_b64();

    let gw_state = Arc::new(
        GatewayState::new(
            GatewayConfig {
                upstream_base_url: format!("http://{llm_addr}"),
                model_id: model_id.to_string(),
                model_digest: model_digest.to_string(),
            },
            Arc::new(mock_att),
        )
        .unwrap(),
    );
    let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(gw_listener, build_gateway_router(gw_state))
            .await
            .unwrap();
    });

    (gw_addr, signer_pubkey)
}

#[tokio::test]
async fn e2e_encrypted_chat_non_streaming_and_sse_streaming() {
    let measurement = "sha256:reproducible-enclave-v1";
    let model_id = "Qwen/Qwen3-32B";
    let model_digest = "sha256:weights-verified-1234";

    let (gw_addr, signer_pubkey) = spawn_stack(measurement, model_id, model_digest).await;

    let policy = VerificationPolicy {
        allow_mock: true,
        allow_any_measurement: false,
        require_gpu_attestation: true,
        allowed_measurements: vec![measurement.to_string()],
        expected_model_id: Some(model_id.to_string()),
        expected_model_digest: Some(model_digest.to_string()),
        trusted_mock_signers_b64: vec![signer_pubkey],
        max_quote_age_secs: 300,
    };

    let client = Arc::new(
        AttestedClient::new(AttestedClientConfig {
            remote_gateway_url: format!("http://{gw_addr}"),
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
    assert_eq!(verified.model_id, model_id);

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(proxy_listener, build_proxy_router(client))
            .await
            .unwrap();
    });

    let http = reqwest::Client::builder().no_proxy().build().unwrap();

    // Check /_teeup/status
    let status: Value = http
        .get(format!("http://{proxy_addr}/_teeup/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["verified"], true);
    assert_eq!(status["enclave"]["gpu_verified"], true);

    // 1. Standard non-streaming OpenAI chat completion
    let resp: Value = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": model_id,
            "stream": false,
            "messages": [{"role": "user", "content": "top secret merger memo"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.contains("top secret merger memo"));

    // 2. Streaming SSE OpenAI chat completion
    let sse_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": model_id,
            "stream": true,
            "messages": [{"role": "user", "content": "streamed confidential query"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), 200);
    let content_type = sse_resp
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap();
    assert!(content_type.contains("text/event-stream"));

    let sse_text = sse_resp.text().await.unwrap();
    assert!(sse_text.contains("streamed"));
    assert!(sse_text.contains("confidential"));
    assert!(sse_text.contains("data: [DONE]"));
}

#[tokio::test]
async fn rejects_mock_enclave_by_default_fail_closed() {
    let (gw_addr, _) = spawn_stack("mock-v1", "Qwen/Qwen3-32B", "sha256:abc").await;

    let client = AttestedClient::new(AttestedClientConfig {
        remote_gateway_url: format!("http://{gw_addr}"),
        policy: VerificationPolicy::default(),
        padding_block: 256,
        reverify_interval_secs: 600,
        pccs_url: None,
        nras_jwks_url: None,
        allow_tcb_out_of_date: false,
    })
    .unwrap();

    let err = client.verify_and_pin().await.unwrap_err().to_string();
    assert!(
        err.contains("mock attestation is rejected"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn rejects_tampered_measurement_or_model_downgrade() {
    let (gw_addr, signer_pubkey) =
        spawn_stack("sha256:evil-modified-image", "Qwen/Qwen3-32B", "sha256:downgraded-8b").await;

    let bad_measurement_policy = VerificationPolicy {
        allow_mock: true,
        allow_any_measurement: false,
        require_gpu_attestation: true,
        allowed_measurements: vec!["sha256:expected-good-image".to_string()],
        expected_model_id: Some("Qwen/Qwen3-32B".to_string()),
        expected_model_digest: None,
        trusted_mock_signers_b64: vec![signer_pubkey.clone()],
        max_quote_age_secs: 300,
    };
    let c1 = AttestedClient::new(AttestedClientConfig {
        remote_gateway_url: format!("http://{gw_addr}"),
        policy: bad_measurement_policy,
        padding_block: 256,
        reverify_interval_secs: 600,
        pccs_url: None,
        nras_jwks_url: None,
        allow_tcb_out_of_date: false,
    })
    .unwrap();
    let err1 = c1.verify_and_pin().await.unwrap_err().to_string();
    assert!(err1.contains("not in allowed policy list"), "got: {err1}");

    let bad_model_policy = VerificationPolicy {
        allow_mock: true,
        allow_any_measurement: false,
        require_gpu_attestation: true,
        allowed_measurements: vec!["sha256:evil-modified-image".to_string()],
        expected_model_id: Some("Qwen/Qwen3-32B".to_string()),
        expected_model_digest: Some("sha256:official-32b-weights".to_string()),
        trusted_mock_signers_b64: vec![signer_pubkey],
        max_quote_age_secs: 300,
    };
    let c2 = AttestedClient::new(AttestedClientConfig {
        remote_gateway_url: format!("http://{gw_addr}"),
        policy: bad_model_policy,
        padding_block: 256,
        reverify_interval_secs: 600,
        pccs_url: None,
        nras_jwks_url: None,
        allow_tcb_out_of_date: false,
    })
    .unwrap();
    let err2 = c2.verify_and_pin().await.unwrap_err().to_string();
    assert!(err2.contains("model_digest mismatch"), "got: {err2}");
}

#[tokio::test]
async fn detects_mitm_ciphertext_tampering_on_wire() {
    use axum::{Router, body::Bytes, extract::Request, response::IntoResponse, routing::any};
    use futures_util::StreamExt;

    let measurement = "sha256:mitm-test-v1";
    let model_id = "Qwen/Qwen3-32B";
    let model_digest = "sha256:mitm-weights";
    let (gw_addr, signer_pubkey) = spawn_stack(measurement, model_id, model_digest).await;

    let mitm_client = reqwest::Client::builder().no_proxy().build().unwrap();
    let gw_base = format!("http://{gw_addr}");
    let mitm_app = Router::new().fallback(any(move |req: Request| {
        let client = mitm_client.clone();
        let base = gw_base.clone();
        async move {
            let path = req
                .uri()
                .path_and_query()
                .map(|p| p.as_str().to_string())
                .unwrap_or_default();
            let method = req.method().clone();
            let headers = req.headers().clone();
            let body = axum::body::to_bytes(req.into_body(), 10 * 1024 * 1024)
                .await
                .unwrap();

            let mut rb = client.request(method, format!("{base}{path}")).body(body);
            for (k, v) in &headers {
                if k.as_str().starts_with("x-teeup-") || k == "content-type" {
                    rb = rb.header(k, v);
                }
            }
            let upstream = rb.send().await.unwrap();
            let status = upstream.status();
            let resp_headers = upstream.headers().clone();
            let mut raw = upstream.bytes().await.unwrap().to_vec();

            if path.starts_with("/v1/encrypted") && !raw.is_empty() {
                let last = raw.len() - 1;
                raw[last] ^= 0xff;
            }

            let mut resp = (status, Bytes::from(raw)).into_response();
            for (k, v) in &resp_headers {
                if k.as_str().starts_with("x-teeup-") || k == "content-type" {
                    resp.headers_mut().insert(k, v.clone());
                }
            }
            resp
        }
    }));

    let mitm_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mitm_addr = mitm_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mitm_listener, mitm_app).await.unwrap();
    });

    let policy = VerificationPolicy {
        allow_mock: true,
        allow_any_measurement: false,
        require_gpu_attestation: true,
        allowed_measurements: vec![measurement.to_string()],
        expected_model_id: Some(model_id.to_string()),
        expected_model_digest: Some(model_digest.to_string()),
        trusted_mock_signers_b64: vec![signer_pubkey],
        max_quote_age_secs: 300,
    };
    let client = Arc::new(
        AttestedClient::new(AttestedClientConfig {
            remote_gateway_url: format!("http://{mitm_addr}"),
            policy,
            padding_block: 256,
            reverify_interval_secs: 600,
            pccs_url: None,
            nras_jwks_url: None,
            allow_tcb_out_of_date: false,
        })
        .unwrap(),
    );
    client.verify_and_pin().await.unwrap();

    let inner = teeup_protocol::framing::InnerHttpRequest {
        method: "POST".to_string(),
        path_and_query: "/v1/chat/completions".to_string(),
        headers: std::collections::BTreeMap::from([(
            "content-type".to_string(),
            "application/json".to_string(),
        )]),
        body_b64: base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            br#"{"model":"Qwen/Qwen3-32B","stream":false,"messages":[{"role":"user","content":"hi"}]}"#,
        ),
        padding_block: 256,
    };

    match client.forward_encrypted(&inner).await {
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("decryption failed") || msg.contains("aead"),
                "unexpected error: {msg}"
            );
        }
        Ok((_head, mut stream)) => {
            let mut saw_error = false;
            while let Some(item) = stream.next().await {
                if item.is_err() {
                    saw_error = true;
                    break;
                }
            }
            assert!(
                saw_error,
                "expected AEAD integrity error when MITM tampered ciphertext"
            );
        }
    }
}

#[tokio::test]
async fn e2e_nvattest_collector_to_nras_v3_es384_jwks_verification() {
    use axum::{
        Json, Router,
        routing::{get, post},
    };
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD as B64URL};
    use p384::{
        PublicKey,
        ecdsa::{Signature, SigningKey, signature::Signer},
    };
    use sha2::{Digest, Sha256};
    use teeup_gateway::gpu_attestation::NvattestCollector;
    use teeup_protocol::{attestation::GpuEvidence, now_unix_secs};
    use teeup_verifier::nras::{DEFAULT_NVIDIA_NRAS_ISSUER, NvidiaNrasVerifier};

    let sk = Arc::new(SigningKey::from_bytes(&[0x55u8; 48].into()).unwrap());
    let kid = "nv-eat-kid-e2e-1";

    let pk: PublicKey = sk.verifying_key().into();
    let mut jwk: Value = serde_json::from_str(&pk.to_jwk_string()).unwrap();
    jwk.as_object_mut().unwrap().insert("kid".to_string(), json!(kid));
    jwk.as_object_mut().unwrap().insert("use".to_string(), json!("sig"));
    jwk.as_object_mut().unwrap().insert("alg".to_string(), json!("ES384"));
    let jwks_doc = json!({ "keys": [jwk] });

    let sk_for_attest = Arc::clone(&sk);
    let nras_app = Router::new()
        .route(
            "/.well-known/jwks.json",
            get(move || {
                let doc = jwks_doc.clone();
                async move { Json(doc) }
            }),
        )
        .route(
            "/v4/attest/gpu",
            post(move |Json(req): Json<Value>| {
                let sk = Arc::clone(&sk_for_attest);
                async move {
                    assert_eq!(req["arch"], "HOPPER");
                    assert_eq!(req["claims_version"], "3.0");
                    assert_eq!(req["evidence_list"].as_array().unwrap().len(), 1);
                    let nonce = req["nonce"].as_str().unwrap().to_string();
                    let now = now_unix_secs();

                    let sign_jwt = |claims: Value| -> String {
                        let header = json!({ "alg": "ES384", "typ": "JWT", "kid": kid });
                        let h = B64URL.encode(serde_json::to_vec(&header).unwrap());
                        let p = B64URL.encode(serde_json::to_vec(&claims).unwrap());
                        let input = format!("{h}.{p}");
                        let sig: Signature = sk.sign(input.as_bytes());
                        format!("{input}.{}", B64URL.encode(sig.to_bytes()))
                    };

                    // Emit full NRAS Claims v3.0 schema (nested *-cert-chain objects)
                    let gpu0 = sign_jwt(json!({
                        "iss": DEFAULT_NVIDIA_NRAS_ISSUER,
                        "x-nvidia-version": "3.0",
                        "exp": now + 300,
                        "nbf": now - 5,
                        "eat_nonce": nonce,
                        "hwmodel": "H100-SXM5-80GB",
                        "secboot": true,
                        "dbgstat": "disabled",
                        "measres": "success",
                        "x-nvidia-gpu-attestation-report-parsed": true,
                        "x-nvidia-gpu-attestation-report-signature-verified": true,
                        "x-nvidia-gpu-driver-rim-signature-verified": true,
                        "x-nvidia-gpu-vbios-rim-signature-verified": true,
                        "x-nvidia-gpu-attestation-report-cert-chain": {
                            "x-nvidia-cert-status": "valid",
                            "x-nvidia-cert-ocsp-status": "good"
                        },
                        "x-nvidia-gpu-driver-rim-cert-chain": {
                            "x-nvidia-cert-status": "valid",
                            "x-nvidia-cert-ocsp-status": "good"
                        },
                        "x-nvidia-gpu-vbios-rim-cert-chain": {
                            "x-nvidia-cert-status": "valid",
                            "x-nvidia-cert-ocsp-status": "good"
                        }
                    }));

                    let gpu0_digest = hex::encode(Sha256::digest(gpu0.as_bytes()));
                    let overall = sign_jwt(json!({
                        "iss": DEFAULT_NVIDIA_NRAS_ISSUER,
                        "exp": now + 300,
                        "nbf": now - 5,
                        "eat_nonce": nonce,
                        "x-nvidia-overall-att-result": true,
                        "submods": {
                            "GPU-0": ["DIGEST", ["sha-256", gpu0_digest]]
                        }
                    }));

                    Json(json!([["JWT", overall], { "GPU-0": gpu0 }]))
                }
            }),
        );

    let nras_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let nras_addr = nras_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(nras_listener, nras_app).await.unwrap();
    });

    let gpu_nonce = [0x33u8; 32];
    let gpu_nonce_hex = hex::encode(gpu_nonce);
    let collected_nvattest_json = json!({
        "result_code": 0,
        "result_message": "Ok",
        "evidences": [{
            "arch": "Hopper",
            "evidence": "ZmFrZS1zcGRtLXJlcG9ydA==",
            "certificate": "ZmFrZS1jZXJ0LWNoYWlu"
        }]
    });

    let collector = NvattestCollector::new(
        "nvattest".to_string(),
        format!("http://{nras_addr}/v4/attest/gpu"),
        "3.0".to_string(),
        None,
        None,
    )
    .unwrap();
    let gpu_ev = collector
        .exchange_collected_json_with_nras(&collected_nvattest_json, &gpu_nonce_hex)
        .await
        .unwrap();

    let (nonce_out, evidence_b64) = match gpu_ev {
        GpuEvidence::NvidiaCc {
            gpu_nonce_hex,
            evidence_b64,
        } => (gpu_nonce_hex, evidence_b64),
        _ => panic!("expected GpuEvidence::NvidiaCc"),
    };
    assert_eq!(nonce_out, gpu_nonce_hex);

    let verifier =
        NvidiaNrasVerifier::new(format!("http://{nras_addr}/.well-known/jwks.json")).unwrap();
    let summary = verifier
        .verify_evidence(&evidence_b64, &gpu_nonce)
        .await
        .unwrap();
    assert!(
        summary.contains("H100-SXM5-80GB") && summary.contains("NRAS ES384 verified"),
        "unexpected verified summary: {summary}"
    );
}
