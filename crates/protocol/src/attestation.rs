use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha512};

use crate::PROTOCOL_VERSION;

/// Supported TEE backends reported by the remote enclave gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeeType {
    /// Local development simulator (MUST be rejected in production unless explicitly allowed).
    Mock,
    /// Intel TDX running via dstack (`tappd` / `/var/run/dstack.sock`).
    DstackTdx,
    /// Native Linux Intel TDX guest (`/dev/tdx_guest` or ConfigFS TSM).
    IntelTdx,
    /// AMD SEV-SNP guest (`/dev/sev-guest`).
    AmdSevSnp,
}

/// Complete attestation bundle returned by `GET /v1/attestation?nonce=<hex>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttestationBundle {
    pub protocol_version: String,
    /// Base64-encoded 32-byte X25519 ephemeral public key held strictly in enclave RAM.
    pub enclave_pubkey_b64: String,
    /// Logical model identifier served by the enclave (e.g. `Qwen/Qwen3-32B`).
    pub model_id: String,
    /// Cryptographic digest of the read-only model weights (e.g. `sha256:...`).
    pub model_digest: String,
    /// Echoed 32-byte client freshness nonce (64 lowercase hex chars).
    pub client_nonce_hex: String,
    /// 64-byte report_data committed into hardware attestation (128 lowercase hex chars).
    pub report_data_hex: String,
    pub tee_type: TeeType,
    pub cpu_evidence: CpuEvidence,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_evidence: Option<GpuEvidence>,
}

/// CPU TEE evidence payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum CpuEvidence {
    /// Software-signed mock evidence for local development/testing.
    Mock {
        /// Canonical JSON payload (signed by the mock root Ed25519 key).
        payload_json: String,
        /// Base64 Ed25519 signature over `payload_json`.
        signature_b64: String,
        /// Base64 Ed25519 public key used to sign this mock quote.
        signer_pubkey_b64: String,
    },
    /// Raw Intel TDX DCAP quote (base64) plus optional dstack event log JSON.
    IntelTdx {
        quote_b64: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        event_log_json: Option<String>,
    },
    /// Raw AMD SEV-SNP attestation report (base64) and VCEK certificate chain (PEM).
    AmdSevSnp {
        report_b64: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cert_chain_pem: Option<String>,
    },
}

/// Signed payload embedded inside `CpuEvidence::Mock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockCpuQuotePayload {
    pub protocol_version: String,
    pub report_data_hex: String,
    pub measurement: String,
    pub issued_at_unix: u64,
}

/// GPU TEE evidence payload (NVIDIA Confidential Computing).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum GpuEvidence {
    /// Software-signed mock GPU evidence for local development.
    Mock {
        payload_json: String,
        signature_b64: String,
        signer_pubkey_b64: String,
    },
    /// NVIDIA Confidential Computing NRAS EAT JWT / Detached EAT bundle bound to `gpu_nonce`.
    NvidiaCc {
        /// 32-byte nonce bound to `report_data` (64 hex chars).
        gpu_nonce_hex: String,
        /// Base64-encoded signed NRAS EAT token or detached EAT JSON bundle.
        evidence_b64: String,
    },
}

/// Signed payload embedded inside `GpuEvidence::Mock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockGpuEvidencePayload {
    pub gpu_nonce_hex: String,
    pub gpu_model: String,
    pub cc_mode: String,
    pub ready_state: bool,
    pub issued_at_unix: u64,
}

/// Deterministically computes the 64-byte `report_data` committed into CPU TEE hardware quotes.
///
/// ```text
/// SHA-512(
///   "teeup-v1:attestation" ||
///   enclave_pubkey (32B) ||
///   len(model_id) (u32 BE) || model_id ||
///   len(model_digest) (u32 BE) || model_digest ||
///   client_nonce (32B)
/// )
/// ```
pub fn compute_report_data(
    enclave_pubkey: &[u8; 32],
    model_id: &str,
    model_digest: &str,
    client_nonce: &[u8; 32],
) -> [u8; 64] {
    let mut hasher = Sha512::new();
    hasher.update(PROTOCOL_VERSION.as_bytes());
    hasher.update(b":attestation");
    hasher.update(enclave_pubkey);
    hasher.update((model_id.len() as u32).to_be_bytes());
    hasher.update(model_id.as_bytes());
    hasher.update((model_digest.len() as u32).to_be_bytes());
    hasher.update(model_digest.as_bytes());
    hasher.update(client_nonce);
    hasher.finalize().into()
}

/// Derives the 32-byte GPU attestation nonce from the 64-byte CPU `report_data`,
/// cryptographically binding GPU CC evidence to the exact CPU enclave public key,
/// model digest, and client freshness nonce (prevents CPU/GPU splicing attacks).
pub fn compute_gpu_nonce(report_data: &[u8; 64]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(PROTOCOL_VERSION.as_bytes());
    hasher.update(b":gpu-nonce");
    hasher.update(report_data);
    hasher.finalize().into()
}
