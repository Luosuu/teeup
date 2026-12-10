use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use teeup_protocol::{attestation::GpuEvidence, is_loopback_url};

/// Official NVIDIA Remote Attestation Service (NRAS) v4 GPU endpoint.
pub const DEFAULT_NRAS_ATTEST_GPU_URL: &str = "https://nras.attestation.nvidia.com/v4/attest/gpu";

const GPU_CMD_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_NRAS_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Pluggable GPU Confidential Computing evidence collector executed inside the CVM.
#[async_trait]
pub trait GpuEvidenceCollector: Send + Sync {
    async fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<Option<GpuEvidence>>;
}

/// Disables GPU attestation collection (CPU TEE only).
pub struct NoopGpuCollector;

#[async_trait]
impl GpuEvidenceCollector for NoopGpuCollector {
    async fn collect(&self, _gpu_nonce: &[u8; 32]) -> Result<Option<GpuEvidence>> {
        Ok(None)
    }
}

/// Collects live GPU SPDM attestation evidence via NVIDIA's C++ Attestation SDK CLI (`nvattest`)
/// and exchanges it with NVIDIA NRAS (`/v4/attest/gpu`) for a signed Detached EAT JWT bundle.
pub struct NvattestCollector {
    nvattest_bin: String,
    nras_url: String,
    claims_version: String,
    service_key: Option<String>,
    arch_override: Option<String>,
    http_client: reqwest::Client,
}

impl NvattestCollector {
    pub fn new(
        nvattest_bin: String,
        nras_url: String,
        claims_version: String,
        service_key: Option<String>,
        arch_override: Option<String>,
    ) -> Result<Self> {
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(20));
        if is_loopback_url(&nras_url) {
            builder = builder.no_proxy();
        }
        let http_client = builder
            .build()
            .context("failed to build NRAS HTTP client")?;
        Ok(Self {
            nvattest_bin,
            nras_url,
            claims_version,
            service_key,
            arch_override,
            http_client,
        })
    }

    async fn run_collect_evidence(&self, nonce_hex: &str) -> Result<Value> {
        let fut = tokio::process::Command::new(&self.nvattest_bin)
            .args([
                "--format",
                "json",
                "--log-level",
                "off",
                "collect-evidence",
                "--device",
                "gpu",
                "--nonce",
                nonce_hex,
            ])
            .kill_on_drop(true)
            .output();

        let output = tokio::time::timeout(GPU_CMD_TIMEOUT, fut)
            .await
            .context("nvattest collect-evidence timed out")?
            .with_context(|| {
                format!(
                    "failed to execute '{}' (is NVIDIA Attestation SDK / nvattest installed?)",
                    self.nvattest_bin
                )
            })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "nvattest collect-evidence failed (exit {:?}): {}",
                output.status.code(),
                stderr.trim()
            );
        }

        let parsed: Value = serde_json::from_slice(&output.stdout)
            .context("failed to parse nvattest collect-evidence JSON output")?;

        if let Some(code) = parsed.get("result_code").and_then(|v| v.as_i64()) {
            if code != 0 {
                let msg = parsed
                    .get("result_message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown error");
                bail!("nvattest collect-evidence returned result_code={code}: {msg}");
            }
        }

        Ok(parsed)
    }

    /// Parses `nvattest collect-evidence` JSON output into a valid NRAS `/v4/attest/gpu` request
    /// and posts it to NRAS, returning the raw signed Detached EAT response bytes.
    pub async fn exchange_collected_json_with_nras(
        &self,
        collected_json: &Value,
        nonce_hex: &str,
    ) -> Result<GpuEvidence> {
        let (arch, evidence_list) =
            parse_nvattest_evidence_json(collected_json, self.arch_override.as_deref())?;

        let payload = NrasGpuAttestRequest {
            nonce: nonce_hex.to_string(),
            arch,
            claims_version: self.claims_version.clone(),
            evidence_list,
        };

        let mut req = self
            .http_client
            .post(&self.nras_url)
            .header("accept", "application/json")
            .json(&payload);

        if let Some(key) = &self.service_key {
            req = req.header("authorization", format!("Bearer {key}"));
        }

        let mut resp = req
            .send()
            .await
            .with_context(|| format!("failed to call NVIDIA NRAS endpoint '{}'", self.nras_url))?;

        let status = resp.status();
        let mut body_bytes = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .context("failed reading NVIDIA NRAS response chunk")?
        {
            if body_bytes.len().saturating_add(chunk.len()) > MAX_NRAS_RESPONSE_BYTES {
                bail!("NVIDIA NRAS response exceeds 2 MiB safety limit");
            }
            body_bytes.extend_from_slice(&chunk);
        }

        if !status.is_success() {
            let body_preview = String::from_utf8_lossy(&body_bytes);
            bail!("NVIDIA NRAS returned HTTP {status}: {body_preview}");
        }

        Ok(GpuEvidence::NvidiaCc {
            gpu_nonce_hex: nonce_hex.to_string(),
            evidence_b64: B64.encode(&body_bytes),
        })
    }
}

#[async_trait]
impl GpuEvidenceCollector for NvattestCollector {
    async fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<Option<GpuEvidence>> {
        let nonce_hex = hex::encode(gpu_nonce);
        let collected = self.run_collect_evidence(&nonce_hex).await?;
        let evidence = self
            .exchange_collected_json_with_nras(&collected, &nonce_hex)
            .await?;
        Ok(Some(evidence))
    }
}

/// Generic command-based GPU evidence collector (supports legacy Python `nv-attestation-sdk`
/// scripts such as `deploy/scripts/collect_nvidia_evidence.py`).
pub struct CommandGpuCollector {
    cmd_path: String,
}

impl CommandGpuCollector {
    pub fn new(cmd_path: String) -> Self {
        Self { cmd_path }
    }
}

#[async_trait]
impl GpuEvidenceCollector for CommandGpuCollector {
    async fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<Option<GpuEvidence>> {
        let nonce_hex = hex::encode(gpu_nonce);
        let fut = tokio::process::Command::new(&self.cmd_path)
            .arg("--nonce")
            .arg(&nonce_hex)
            .kill_on_drop(true)
            .output();

        let output = tokio::time::timeout(GPU_CMD_TIMEOUT, fut)
            .await
            .context("GPU evidence collector command timed out")?
            .with_context(|| format!("failed to execute GPU evidence command '{}'", self.cmd_path))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "GPU evidence command '{}' failed: {}",
                self.cmd_path,
                stderr.trim()
            );
        }

        let trimmed = String::from_utf8(output.stdout)
            .context("GPU evidence command output must be valid UTF-8")?
            .trim()
            .to_string();
        if trimmed.is_empty() {
            bail!("GPU evidence command '{}' returned empty output", self.cmd_path);
        }

        Ok(Some(GpuEvidence::NvidiaCc {
            gpu_nonce_hex: nonce_hex,
            evidence_b64: B64.encode(trimmed.as_bytes()),
        }))
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct NrasEvidenceItem {
    pub evidence: String,
    pub certificate: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct NrasGpuAttestRequest {
    nonce: String,
    arch: String,
    claims_version: String,
    evidence_list: Vec<NrasEvidenceItem>,
}

/// Normalizes `nvattest collect-evidence --format json` output into `(arch, Vec<NrasEvidenceItem>)`.
pub fn parse_nvattest_evidence_json(
    doc: &Value,
    arch_override: Option<&str>,
) -> Result<(String, Vec<NrasEvidenceItem>)> {
    let items_slice = if let Some(arr) = doc.get("evidences").and_then(|v| v.as_array()) {
        arr
    } else if let Some(arr) = doc.get("evidence_list").and_then(|v| v.as_array()) {
        arr
    } else if let Some(arr) = doc.as_array() {
        arr
    } else {
        bail!("nvattest JSON output missing 'evidences' / 'evidence_list' array");
    };

    if items_slice.is_empty() {
        bail!("nvattest returned zero GPU evidence entries (is GPU CC-On enabled?)");
    }

    let mut detected_arch: Option<String> = None;
    let mut out = Vec::with_capacity(items_slice.len());

    for item in items_slice {
        let evidence = item
            .get("evidence")
            .or_else(|| item.get("attestation_report"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("GPU evidence entry missing 'evidence' field"))?;
        let certificate = item
            .get("certificate")
            .or_else(|| item.get("cert_chain"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("GPU evidence entry missing 'certificate' field"))?;

        if detected_arch.is_none() {
            if let Some(a) = item.get("arch").and_then(|v| v.as_str()) {
                detected_arch = Some(normalize_nvidia_arch(a));
            }
        }

        out.push(NrasEvidenceItem {
            evidence: evidence.to_string(),
            certificate: certificate.to_string(),
        });
    }

    let arch = arch_override
        .map(normalize_nvidia_arch)
        .or(detected_arch)
        .unwrap_or_else(|| "HOPPER".to_string());

    Ok((arch, out))
}

fn normalize_nvidia_arch(raw: &str) -> String {
    let upper = raw.trim().to_ascii_uppercase();
    if upper.contains("BLACKWELL") || upper.starts_with("GB") || upper.starts_with("B200") {
        "BLACKWELL".to_string()
    } else if upper.contains("HOPPER")
        || upper.starts_with("GH")
        || upper.starts_with("H100")
        || upper.starts_with("H200")
    {
        "HOPPER".to_string()
    } else {
        upper
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvattest_collect_evidence_json() {
        let sample = serde_json::json!({
            "result_code": 0,
            "result_message": "Ok",
            "evidences": [
                {
                    "arch": "Hopper",
                    "evidence": "base64-spdm-report-0",
                    "certificate": "base64-cert-chain-0"
                },
                {
                    "arch": "Hopper",
                    "evidence": "base64-spdm-report-1",
                    "certificate": "base64-cert-chain-1"
                }
            ]
        });

        let (arch, list) = parse_nvattest_evidence_json(&sample, None).unwrap();
        assert_eq!(arch, "HOPPER");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].evidence, "base64-spdm-report-0");
        assert_eq!(list[1].certificate, "base64-cert-chain-1");
    }
}
