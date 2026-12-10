pub mod azure;
pub mod docker;
pub mod gcp;
pub mod local;
pub mod phala;

use std::{collections::BTreeMap, path::PathBuf};

use anyhow::{Result, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::state::SessionRecord;

/// Declarative deployment specification passed to any [`CloudProvider`].
#[derive(Debug, Clone)]
pub struct DeploySpec {
    pub name: String,
    pub model_id: String,
    pub model_digest: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub gateway_image: String,
    pub vllm_image: String,
    pub workdir: PathBuf,
    pub padding_block: usize,
    pub region_or_zone: Option<String>,
    pub gpu_type: Option<String>,
    /// Used by `local` provider to target an existing upstream (e.g. Ollama/vLLM)
    /// instead of starting the built-in mock SSE server.
    pub local_upstream: Option<String>,
    pub dry_run: bool,
}

/// Information returned after provisioning a confidential inference instance.
#[derive(Debug, Clone)]
pub struct ProvisionedInstance {
    pub instance_id: String,
    pub remote_gateway_url: String,
    pub allow_mock_attestation: bool,
    pub expected_mock_signer_b64: Option<String>,
    pub expected_measurement: Option<String>,
    pub resolved_model_digest: Option<String>,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderStatus {
    pub state: String,
    pub detail: Option<String>,
}

/// Cloud-neutral interface for provisioning, inspecting, and tearing down confidential GPU instances.
#[async_trait]
pub trait CloudProvider: Send + Sync {
    fn name(&self) -> &'static str;
    async fn up(&self, spec: &DeploySpec) -> Result<ProvisionedInstance>;
    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus>;
    async fn down(&self, session: &SessionRecord) -> Result<()>;
}

/// Validates that user-supplied manifest fields contain no control characters (newlines/NULs).
fn reject_control_chars(label: &str, value: &str) -> Result<()> {
    if value.chars().any(|c| c.is_control()) {
        bail!("invalid {label}: control characters are not allowed");
    }
    Ok(())
}

/// Renders a hardened Compose manifest (valid JSON, which Docker Compose / dstack parse natively
/// as YAML 1.2 without any string-interpolation YAML injection surface!).
///
/// Security invariants:
/// - `vllm` disables cross-user prefix caching (`--no-enable-prefix-caching`) and request logs
///   (`--disable-log-requests`) and is NOT exposed to host ports.
/// - When `spec.model_dir` is provided, the exact same read-only volume (`/models:ro`) is mounted
///   into both `vllm` and `teeup-gateway`, and `TEEUP_MODEL_DIR=/models` is set so real weights are
///   measured before startup (never self-comparing a declared digest!).
pub fn render_confidential_compose(spec: &DeploySpec, dstack_tdx: bool) -> Result<String> {
    reject_control_chars("model_id", &spec.model_id)?;
    reject_control_chars("vllm_image", &spec.vllm_image)?;
    reject_control_chars("gateway_image", &spec.gateway_image)?;
    if let Some(d) = &spec.model_digest {
        reject_control_chars("model_digest", d)?;
    }

    let tee_mode = if dstack_tdx { "dstack-tdx" } else { "mock" };
    let gpu_mode = if dstack_tdx { "nvattest" } else { "none" };

    let mut vllm_volumes: Vec<String> = Vec::new();
    let mut gw_volumes: Vec<String> = Vec::new();
    if dstack_tdx {
        gw_volumes.push("/var/run/dstack.sock:/var/run/dstack.sock:ro".to_string());
    }

    let mut gw_env = serde_json::Map::new();
    gw_env.insert("TEEUP_GATEWAY_LISTEN".into(), json!("0.0.0.0:9000"));
    gw_env.insert("TEEUP_UPSTREAM_URL".into(), json!("http://vllm:8000"));
    gw_env.insert("TEEUP_TEE_MODE".into(), json!(tee_mode));
    gw_env.insert("TEEUP_GPU_MODE".into(), json!(gpu_mode));
    gw_env.insert("TEEUP_MODEL_ID".into(), json!(spec.model_id));

    let vllm_model_arg = if let Some(host_model_dir) = &spec.model_dir {
        let host_path = host_model_dir.display().to_string();
        reject_control_chars("model_dir", &host_path)?;
        let mount = format!("{host_path}:/models:ro");
        vllm_volumes.push(mount.clone());
        gw_volumes.push(mount);
        gw_env.insert("TEEUP_MODEL_DIR".into(), json!("/models"));
        if let Some(expected) = &spec.model_digest {
            gw_env.insert("TEEUP_EXPECTED_MODEL_DIGEST".into(), json!(expected));
        }
        "/models".to_string()
    } else {
        if spec.model_digest.is_some() {
            bail!(
                "refusing to render compose with --expected-model-digest but no --model-dir: weights would not be measured inside the enclave (pass --model-dir <path> to share a read-only model volume)"
            );
        }
        spec.model_id.clone()
    };

    let mut vllm_service = json!({
        "image": spec.vllm_image,
        "restart": "unless-stopped",
        "ipc": "host",
        "command": [
            "--model", vllm_model_arg,
            "--host", "0.0.0.0",
            "--port", "8000",
            "--no-enable-prefix-caching",
            "--disable-log-requests"
        ],
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [{
                        "driver": "nvidia",
                        "count": "all",
                        "capabilities": ["gpu"]
                    }]
                }
            }
        },
        "networks": ["enclave-internal"]
    });
    if !vllm_volumes.is_empty() {
        vllm_service["volumes"] = json!(vllm_volumes);
    }

    let mut gw_service = json!({
        "image": spec.gateway_image,
        "restart": "unless-stopped",
        "ports": ["9000:9000"],
        "environment": Value::Object(gw_env),
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [{
                        "driver": "nvidia",
                        "count": "all",
                        "capabilities": ["utility"]
                    }]
                }
            }
        },
        "depends_on": ["vllm"],
        "networks": ["enclave-internal"]
    });
    if !gw_volumes.is_empty() {
        gw_service["volumes"] = json!(gw_volumes);
    }

    let doc = json!({
        "services": {
            "vllm": vllm_service,
            "teeup-gateway": gw_service
        },
        "networks": {
            "enclave-internal": {
                "internal": false
            }
        }
    });

    Ok(serde_json::to_string_pretty(&doc)?)
}

/// Renders a hardened cloud-init preview config for native Confidential VM providers.
/// Uses JSON-encoded Compose payload so user-supplied values can never inject YAML structure.
pub fn render_cvm_cloud_init(spec: &DeploySpec, native_tee_mode: &str) -> Result<String> {
    reject_control_chars("model_id", &spec.model_id)?;
    let compose_json = render_confidential_compose(spec, false)?;
    // Replace placeholder tee/gpu mode cleanly in parsed JSON before writing.
    let mut doc: Value = serde_json::from_str(&compose_json)?;
    if let Some(env) = doc
        .pointer_mut("/services/teeup-gateway/environment")
        .and_then(|v| v.as_object_mut())
    {
        env.insert("TEEUP_TEE_MODE".into(), json!(native_tee_mode));
        env.insert("TEEUP_GPU_MODE".into(), json!("nvattest"));
    }
    let pretty = serde_json::to_string_pretty(&doc)?;
    let indented = pretty
        .lines()
        .map(|l| format!("      {l}"))
        .collect::<Vec<_>>()
        .join("\n");

    Ok(format!(
        r#"#cloud-config
# Generated by teeup (preview template for ephemeral Confidential VM GPU inference)
write_files:
  - path: /opt/teeup/docker-compose.yml
    permissions: '0600'
    content: |
{indented}
runcmd:
  - systemctl disable --now ssh ssh.socket || true
  - cd /opt/teeup && docker compose up -d
"#
    ))
}
