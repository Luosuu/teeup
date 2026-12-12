use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use ed25519_dalek::{Signer, SigningKey};
use http::{Request, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use teeup_protocol::{
    PROTOCOL_VERSION,
    attestation::{
        CpuEvidence, GpuEvidence, MockCpuQuotePayload, MockGpuEvidencePayload, TeeType,
    },
    now_unix_secs,
};
use tokio::net::UnixStream;

use crate::gpu_attestation::GpuEvidenceCollector;

const DSTACK_RPC_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_DSTACK_RESPONSE_BYTES: usize = 1024 * 1024;
const TSM_REPORT_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_TSM_QUOTE_BYTES: usize = 1024 * 1024;

/// Default Linux kernel ConfigFS TSM report directory (Linux >= 6.7, GCP Confidential VM TDX, bare-metal TDX).
pub const DEFAULT_TSM_REPORT_DIR: &str = "/sys/kernel/config/tsm/report";

static TSM_REPORT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Remote hardware (or mock) attestation evidence provider executed inside the CVM.
#[async_trait]
pub trait AttestationProvider: Send + Sync {
    async fn generate_evidence(
        &self,
        report_data: &[u8; 64],
        gpu_nonce: &[u8; 32],
    ) -> Result<(TeeType, CpuEvidence, Option<GpuEvidence>)>;
}

/// Software-signed mock attestation provider for local development & CI testing.
pub struct MockAttestationProvider {
    signing_key: SigningKey,
    measurement: String,
    include_gpu: bool,
    gpu_model: String,
    gpu_cc_mode: String,
}

impl MockAttestationProvider {
    pub fn new(
        measurement: String,
        include_gpu: bool,
        gpu_model: String,
        gpu_cc_mode: String,
    ) -> Self {
        let mut rng = OsRng;
        let signing_key = SigningKey::generate(&mut rng);
        Self {
            signing_key,
            measurement,
            include_gpu,
            gpu_model,
            gpu_cc_mode,
        }
    }

    pub fn signer_pubkey_b64(&self) -> String {
        B64.encode(self.signing_key.verifying_key().to_bytes())
    }
}

#[async_trait]
impl AttestationProvider for MockAttestationProvider {
    async fn generate_evidence(
        &self,
        report_data: &[u8; 64],
        gpu_nonce: &[u8; 32],
    ) -> Result<(TeeType, CpuEvidence, Option<GpuEvidence>)> {
        let now = now_unix_secs();
        let signer_pubkey_b64 = self.signer_pubkey_b64();

        let cpu_payload = MockCpuQuotePayload {
            protocol_version: PROTOCOL_VERSION.to_string(),
            report_data_hex: hex::encode(report_data),
            measurement: self.measurement.clone(),
            issued_at_unix: now,
        };
        let cpu_json = serde_json::to_string(&cpu_payload)?;
        let cpu_sig = self.signing_key.sign(cpu_json.as_bytes());
        let cpu_evidence = CpuEvidence::Mock {
            payload_json: cpu_json,
            signature_b64: B64.encode(cpu_sig.to_bytes()),
            signer_pubkey_b64: signer_pubkey_b64.clone(),
        };

        let gpu_evidence = if self.include_gpu {
            let gpu_payload = MockGpuEvidencePayload {
                gpu_nonce_hex: hex::encode(gpu_nonce),
                gpu_model: self.gpu_model.clone(),
                cc_mode: self.gpu_cc_mode.clone(),
                ready_state: true,
                issued_at_unix: now,
            };
            let gpu_json = serde_json::to_string(&gpu_payload)?;
            let gpu_sig = self.signing_key.sign(gpu_json.as_bytes());
            Some(GpuEvidence::Mock {
                payload_json: gpu_json,
                signature_b64: B64.encode(gpu_sig.to_bytes()),
                signer_pubkey_b64,
            })
        } else {
            None
        };

        Ok((TeeType::Mock, cpu_evidence, gpu_evidence))
    }
}

/// Real Intel TDX attestation provider talking to dstack's local guest agent (`/var/run/dstack.sock`
/// or legacy `/var/run/tappd.sock`), paired with a pluggable [`GpuEvidenceCollector`] (e.g. NVIDIA
/// `nvattest` + NRAS).
///
/// Protocol compatibility:
/// 1. Attempts current dstack endpoint `POST /GetQuote` (`{"report_data": "<128-hex>"}`).
/// 2. Automatically falls back to legacy tappd endpoint `POST /prpc/Tappd.TdxQuote?json`
///    (`{"report_data": "<128-hex>", "hash_algorithm": "raw"}`) if `/GetQuote` returns HTTP 404.
pub struct DstackAttestationProvider {
    socket_path: String,
    gpu_collector: Arc<dyn GpuEvidenceCollector>,
}

impl DstackAttestationProvider {
    pub fn new(socket_path: String, gpu_collector: Arc<dyn GpuEvidenceCollector>) -> Self {
        Self {
            socket_path,
            gpu_collector,
        }
    }

    async fn fetch_tdx_quote(&self, report_data: &[u8; 64]) -> Result<DstackQuoteResponse> {
        tokio::time::timeout(DSTACK_RPC_TIMEOUT, self.fetch_tdx_quote_inner(report_data))
            .await
            .context("dstack quote RPC timed out")?
    }

    async fn fetch_tdx_quote_inner(&self, report_data: &[u8; 64]) -> Result<DstackQuoteResponse> {
        let report_data_hex = hex::encode(report_data);

        // 1. Modern dstack guest agent endpoint (`/var/run/dstack.sock` -> `POST /GetQuote`)
        let modern_body = serde_json::to_vec(&DstackGetQuoteRequest {
            report_data: report_data_hex.clone(),
        })?;
        let (status, bytes) = self.post_unix_json("/GetQuote", modern_body).await?;
        if status.is_success() {
            return serde_json::from_slice(&bytes)
                .context("failed to parse dstack /GetQuote response JSON");
        }
        if status != StatusCode::NOT_FOUND {
            bail!("dstack /GetQuote returned HTTP {status}");
        }

        // 2. Legacy tappd endpoint fallback (`POST /prpc/Tappd.TdxQuote?json`)
        tracing::debug!("dstack /GetQuote returned 404; falling back to legacy /prpc/Tappd.TdxQuote");
        let legacy_body = serde_json::to_vec(&LegacyTappdQuoteRequest {
            report_data: report_data_hex,
            hash_algorithm: "raw".to_string(),
        })?;
        let (legacy_status, legacy_bytes) = self
            .post_unix_json("/prpc/Tappd.TdxQuote?json", legacy_body)
            .await?;
        if !legacy_status.is_success() {
            bail!("legacy dstack /prpc/Tappd.TdxQuote returned HTTP {legacy_status}");
        }
        serde_json::from_slice(&legacy_bytes)
            .context("failed to parse legacy Tappd.TdxQuote response JSON")
    }

    async fn post_unix_json(&self, uri: &str, body: Vec<u8>) -> Result<(StatusCode, Bytes)> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .with_context(|| format!("failed to connect to dstack socket {}", self.socket_path))?;

        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .context("dstack unix socket http1 handshake failed")?;

        tokio::spawn(async move {
            let _ = conn.await;
        });

        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("host", "localhost")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))?;

        let resp = sender.send_request(req).await?;
        let status = resp.status();
        let limited = Limited::new(resp.into_body(), MAX_DSTACK_RESPONSE_BYTES);
        let bytes = limited
            .collect()
            .await
            .map_err(|e| anyhow::anyhow!("failed reading dstack response (limit 1 MiB): {e}"))?
            .to_bytes();
        Ok((status, bytes))
    }
}

#[derive(Serialize)]
struct DstackGetQuoteRequest {
    report_data: String,
}

#[derive(Serialize)]
struct LegacyTappdQuoteRequest {
    report_data: String,
    hash_algorithm: String,
}

#[derive(Deserialize)]
struct DstackQuoteResponse {
    quote: String,
    #[serde(default)]
    event_log: Option<String>,
}

#[async_trait]
impl AttestationProvider for DstackAttestationProvider {
    async fn generate_evidence(
        &self,
        report_data: &[u8; 64],
        gpu_nonce: &[u8; 32],
    ) -> Result<(TeeType, CpuEvidence, Option<GpuEvidence>)> {
        let quote_resp = self.fetch_tdx_quote(report_data).await?;
        let quote_bytes = hex::decode(quote_resp.quote.trim_start_matches("0x"))
            .context("dstack returned invalid hex quote")?;

        let cpu_evidence = CpuEvidence::IntelTdx {
            quote_b64: B64.encode(quote_bytes),
            event_log_json: quote_resp.event_log,
        };

        let gpu_evidence = self.gpu_collector.collect(gpu_nonce).await?;
        Ok((TeeType::DstackTdx, cpu_evidence, gpu_evidence))
    }
}

/// Native Linux Intel TDX attestation provider using the kernel ConfigFS TSM interface
/// (`/sys/kernel/config/tsm/report`, Linux >= 6.7), compatible with GCP Confidential VMs
/// (`a3-highgpu-1g` / `c3-standard-*` with `--confidential-compute-type=TDX`) and standard
/// Linux TDX hosts without `dstack`.
pub struct LinuxTsmTdxAttestationProvider {
    tsm_report_dir: PathBuf,
    gpu_collector: Arc<dyn GpuEvidenceCollector>,
}

impl LinuxTsmTdxAttestationProvider {
    pub fn new(tsm_report_dir: PathBuf, gpu_collector: Arc<dyn GpuEvidenceCollector>) -> Self {
        Self {
            tsm_report_dir,
            gpu_collector,
        }
    }

    async fn fetch_tdx_quote(&self, report_data: &[u8; 64]) -> Result<Vec<u8>> {
        let root = self.tsm_report_dir.clone();
        let rd = *report_data;
        let fut = tokio::task::spawn_blocking(move || read_linux_tsm_tdx_quote(&root, &rd));
        tokio::time::timeout(TSM_REPORT_TIMEOUT, fut)
            .await
            .context("Linux ConfigFS TSM quote generation timed out")?
            .context("Linux ConfigFS TSM blocking task panicked")?
    }
}

struct TsmDirGuard(PathBuf);

impl Drop for TsmDirGuard {
    fn drop(&mut self) {
        // ConfigFS report items MUST be removed via rmdir (not recursive deletion).
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn read_linux_tsm_tdx_quote(tsm_root: &Path, report_data: &[u8; 64]) -> Result<Vec<u8>> {
    if !tsm_root.is_dir() {
        bail!(
            "Linux ConfigFS TSM directory '{}' does not exist (ensure configfs is mounted and running on a Linux >= 6.7 Intel TDX Confidential VM)",
            tsm_root.display()
        );
    }

    let seq = TSM_REPORT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let rand_suffix = OsRng.next_u64();
    let report_dir = tsm_root.join(format!(
        "teeup-{}-{seq}-{rand_suffix:016x}",
        std::process::id()
    ));
    std::fs::create_dir(&report_dir).with_context(|| {
        format!(
            "failed to create ConfigFS TSM report item '{}' (need write permission on {})",
            report_dir.display(),
            tsm_root.display()
        )
    })?;
    let _guard = TsmDirGuard(report_dir.clone());
    read_tsm_report_dir(&report_dir, report_data)
}

fn read_tsm_report_dir(report_dir: &Path, report_data: &[u8; 64]) -> Result<Vec<u8>> {
    let provider_path = report_dir.join("provider");
    let provider = std::fs::read_to_string(&provider_path)
        .with_context(|| format!("failed reading TSM provider from '{}'", provider_path.display()))?;
    let provider = provider.trim();
    if !provider.to_ascii_lowercase().starts_with("tdx") {
        bail!(
            "unsupported ConfigFS TSM provider '{provider}' (expected Intel TDX provider such as 'tdx_guest')"
        );
    }

    // ConfigFS binary attributes are pre-created by the kernel; open write-only without O_CREAT/O_TRUNC.
    let inblob_path = report_dir.join("inblob");
    let mut inblob = OpenOptions::new()
        .write(true)
        .open(&inblob_path)
        .with_context(|| format!("failed opening TSM inblob '{}'", inblob_path.display()))?;
    inblob
        .write_all(report_data)
        .context("failed writing 64-byte report_data to TSM inblob")?;
    drop(inblob);

    let outblob_path = report_dir.join("outblob");
    let outblob = std::fs::File::open(&outblob_path)
        .with_context(|| format!("failed opening TSM outblob '{}'", outblob_path.display()))?;
    let mut quote_bytes = Vec::new();
    outblob
        .take((MAX_TSM_QUOTE_BYTES + 1) as u64)
        .read_to_end(&mut quote_bytes)
        .context("failed reading Intel TDX quote from TSM outblob (is host QGS/vsock reachable?)")?;

    if quote_bytes.is_empty() {
        bail!("Linux ConfigFS TSM returned an empty TDX quote");
    }
    if quote_bytes.len() > MAX_TSM_QUOTE_BYTES {
        bail!("Linux ConfigFS TSM quote exceeds 1 MiB safety limit");
    }

    Ok(quote_bytes)
}

#[async_trait]
impl AttestationProvider for LinuxTsmTdxAttestationProvider {
    async fn generate_evidence(
        &self,
        report_data: &[u8; 64],
        gpu_nonce: &[u8; 32],
    ) -> Result<(TeeType, CpuEvidence, Option<GpuEvidence>)> {
        let quote_bytes = self.fetch_tdx_quote(report_data).await?;
        let cpu_evidence = CpuEvidence::IntelTdx {
            quote_b64: B64.encode(quote_bytes),
            event_log_json: None,
        };
        let gpu_evidence = self.gpu_collector.collect(gpu_nonce).await?;
        Ok((TeeType::IntelTdx, cpu_evidence, gpu_evidence))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_attestation::NoopGpuCollector;
    use axum::{Json, Router, routing::post};
    use serde_json::{Value, json};
    use tokio::net::UnixListener;

    async fn run_mock_dstack_unix_server(router: Router, label: &str) -> std::path::PathBuf {
        let sock_path = std::env::temp_dir().join(format!(
            "teeup-dstack-{label}-{}-{}.sock",
            std::process::id(),
            now_unix_secs()
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        sock_path
    }

    #[tokio::test]
    async fn dstack_provider_calls_modern_get_quote_and_falls_back_to_legacy_tappd() {
        let rd = [0x11u8; 64];
        let rd_hex = hex::encode(rd);
        let gpu_nonce = [0x22u8; 32];

        // 1. Modern dstack.sock serving POST /GetQuote
        let expected_rd = rd_hex.clone();
        let modern_app = Router::new().route(
            "/GetQuote",
            post(move |Json(body): Json<Value>| {
                let exp = expected_rd.clone();
                async move {
                    assert_eq!(body["report_data"].as_str(), Some(exp.as_str()));
                    Json(json!({
                        "quote": "0xdeadbeef",
                        "event_log": "[]"
                    }))
                }
            }),
        );
        let modern_sock = run_mock_dstack_unix_server(modern_app, "modern").await;
        let provider = DstackAttestationProvider::new(
            modern_sock.display().to_string(),
            Arc::new(NoopGpuCollector),
        );
        let (tee, cpu_ev, _) = provider.generate_evidence(&rd, &gpu_nonce).await.unwrap();
        assert_eq!(tee, TeeType::DstackTdx);
        assert!(matches!(cpu_ev, CpuEvidence::IntelTdx { .. }));
        let _ = std::fs::remove_file(&modern_sock);

        // 2. Legacy tappd.sock serving only POST /prpc/Tappd.TdxQuote
        let expected_rd2 = rd_hex;
        let legacy_app = Router::new().route(
            "/prpc/Tappd.TdxQuote",
            post(move |Json(body): Json<Value>| {
                let exp = expected_rd2.clone();
                async move {
                    assert_eq!(body["report_data"].as_str(), Some(exp.as_str()));
                    assert_eq!(body["hash_algorithm"].as_str(), Some("raw"));
                    Json(json!({
                        "quote": "cafebabe",
                        "event_log": "[]"
                    }))
                }
            }),
        );
        let legacy_sock = run_mock_dstack_unix_server(legacy_app, "legacy").await;
        let legacy_provider = DstackAttestationProvider::new(
            legacy_sock.display().to_string(),
            Arc::new(NoopGpuCollector),
        );
        let (tee2, cpu_ev2, _) = legacy_provider
            .generate_evidence(&rd, &gpu_nonce)
            .await
            .unwrap();
        assert_eq!(tee2, TeeType::DstackTdx);
        assert!(matches!(cpu_ev2, CpuEvidence::IntelTdx { .. }));
        let _ = std::fs::remove_file(&legacy_sock);
    }

    #[test]
    fn linux_tsm_reads_tdx_quote_and_rejects_non_tdx_provider() {
        let dir = std::env::temp_dir().join(format!("teeup-tsm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rd = [0x42u8; 64];
        std::fs::write(dir.join("provider"), "tdx_guest\n").unwrap();
        std::fs::write(dir.join("inblob"), b"").unwrap();
        std::fs::write(dir.join("outblob"), b"\x04\x00\x02\x00tdx-quote-bytes").unwrap();

        let quote = read_tsm_report_dir(&dir, &rd).unwrap();
        assert_eq!(quote, b"\x04\x00\x02\x00tdx-quote-bytes");
        assert_eq!(std::fs::read(dir.join("inblob")).unwrap(), rd);

        // Fail-closed on non-TDX provider (e.g. sev_guest)
        std::fs::write(dir.join("provider"), "sev_guest\n").unwrap();
        let err = read_tsm_report_dir(&dir, &rd).unwrap_err().to_string();
        assert!(err.contains("unsupported ConfigFS TSM provider"), "got: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
