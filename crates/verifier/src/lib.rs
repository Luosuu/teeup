pub mod error;
pub mod nras;
pub mod tdx;

use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use teeup_protocol::{
    PROTOCOL_VERSION,
    attestation::{
        AttestationBundle, CpuEvidence, GpuEvidence, MockCpuQuotePayload, MockGpuEvidencePayload,
        TeeType, compute_gpu_nonce, compute_report_data,
    },
    now_unix_secs,
};

use crate::{
    error::{Result, VerifyError},
    nras::{DEFAULT_NVIDIA_NRAS_JWKS_URL, NvidiaNrasVerifier},
    tdx::{DEFAULT_PCCS_URL, TdxVerifyConfig, VerifiedTdxQuote, verify_tdx_quote_online},
};

/// Security policy enforced by the local client before trusting any remote enclave.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationPolicy {
    /// MUST remain `false` in production. Only set to `true` for local development with Mock TEE.
    pub allow_mock: bool,
    /// MUST remain `false` in production. Only set to `true` when intentionally bootstrapping
    /// an unpinned enclave (`--insecure-allow-any-measurement`).
    pub allow_any_measurement: bool,
    /// Require cryptographically bound GPU Confidential Computing evidence (prevents CPU/GPU splicing).
    pub require_gpu_attestation: bool,
    /// Allowed canonical enclave measurements (for TDX: `tdx:mrtd=..:rtmr0=..:rtmr1=..:rtmr2=..:compose=..`
    /// or `..:rtmr3=..`; for mock: mock measurement string).
    pub allowed_measurements: Vec<String>,
    /// Optional expected model ID (e.g. `Qwen/Qwen3-32B`).
    pub expected_model_id: Option<String>,
    /// Optional expected read-only model weight digest (prevents silent model downgrades).
    pub expected_model_digest: Option<String>,
    /// Optional allowlist of Ed25519 signer public keys for Mock mode.
    pub trusted_mock_signers_b64: Vec<String>,
    /// Maximum tolerated quote age in seconds (for mock quotes).
    pub max_quote_age_secs: u64,
}

impl Default for VerificationPolicy {
    fn default() -> Self {
        Self {
            allow_mock: false,
            allow_any_measurement: false,
            require_gpu_attestation: true,
            allowed_measurements: Vec::new(),
            expected_model_id: None,
            expected_model_digest: None,
            trusted_mock_signers_b64: Vec::new(),
            max_quote_age_secs: 300,
        }
    }
}

/// Verified cryptographic identity pinned by the local proxy after attestation succeeds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedEnclave {
    pub enclave_pubkey: [u8; 32],
    pub enclave_pubkey_b64: String,
    pub tee_type: TeeType,
    pub measurement: String,
    pub model_id: String,
    pub model_digest: String,
    pub gpu_verified: bool,
    pub gpu_cc_mode: Option<String>,
    pub verified_at_unix: u64,
}

/// Extension trait for plugging in hardware cryptographic quote verifiers.
#[async_trait]
pub trait HardwareEvidenceVerifier: Send + Sync {
    async fn verify_intel_tdx(
        &self,
        quote_b64: &str,
        event_log_json: Option<&str>,
        expected_report_data: &[u8; 64],
    ) -> Result<VerifiedTdxQuote>;

    async fn verify_amd_sev_snp(
        &self,
        report_b64: &str,
        cert_chain_pem: Option<&str>,
        expected_report_data: &[u8; 64],
    ) -> Result<String>;

    async fn verify_nvidia_cc(
        &self,
        evidence_b64: &str,
        expected_gpu_nonce: &[u8; 32],
    ) -> Result<String>;
}

/// Production hardware verifier combining:
/// - **Intel TDX DCAP** cryptographic verification via `dcap-qvl` (Intel PCK Root CA + TCB Info + QE Identity + RTMR3 event-log replay)
/// - **NVIDIA Confidential Computing** verification via NRAS ES384 JWKS JWT / Detached EAT bundles
/// - **AMD SEV-SNP**: fail-closed until VCEK/ARK verifier is added
pub struct ProductionHardwareVerifier {
    tdx_config: TdxVerifyConfig,
    nvidia_nras: NvidiaNrasVerifier,
}

impl ProductionHardwareVerifier {
    pub fn new(tdx_config: TdxVerifyConfig, nras_jwks_url: String) -> Result<Self> {
        Ok(Self {
            tdx_config,
            nvidia_nras: NvidiaNrasVerifier::new(nras_jwks_url)?,
        })
    }

    pub fn with_urls(
        pccs_url: Option<String>,
        nras_jwks_url: Option<String>,
        allow_tcb_out_of_date: bool,
    ) -> Result<Self> {
        let mut tdx_config = TdxVerifyConfig {
            pccs_url: pccs_url.unwrap_or_else(|| DEFAULT_PCCS_URL.to_string()),
            ..TdxVerifyConfig::default()
        };
        if allow_tcb_out_of_date {
            tdx_config.allowed_tcb_statuses.push("OutOfDate".to_string());
            tdx_config
                .allowed_tcb_statuses
                .push("ConfigurationNeeded".to_string());
            tdx_config
                .allowed_tcb_statuses
                .push("ConfigurationAndSWHardeningNeeded".to_string());
            tdx_config
                .allowed_tcb_statuses
                .push("OutOfDateConfigurationNeeded".to_string());
        }
        Self::new(
            tdx_config,
            nras_jwks_url.unwrap_or_else(|| DEFAULT_NVIDIA_NRAS_JWKS_URL.to_string()),
        )
    }
}

#[async_trait]
impl HardwareEvidenceVerifier for ProductionHardwareVerifier {
    async fn verify_intel_tdx(
        &self,
        quote_b64: &str,
        event_log_json: Option<&str>,
        expected_report_data: &[u8; 64],
    ) -> Result<VerifiedTdxQuote> {
        verify_tdx_quote_online(
            quote_b64,
            event_log_json,
            expected_report_data,
            &self.tdx_config,
        )
        .await
    }

    async fn verify_amd_sev_snp(
        &self,
        _report_b64: &str,
        _cert_chain_pem: Option<&str>,
        _expected_report_data: &[u8; 64],
    ) -> Result<String> {
        Err(VerifyError::HardwareVerifierNotConfigured(
            "amd_sev_snp (AMD ARK/ASK/VCEK verifier not yet enabled)".to_string(),
        ))
    }

    async fn verify_nvidia_cc(
        &self,
        evidence_b64: &str,
        expected_gpu_nonce: &[u8; 32],
    ) -> Result<String> {
        self.nvidia_nras
            .verify_evidence(evidence_b64, expected_gpu_nonce)
            .await
    }
}

pub struct AttestationVerifier<H: HardwareEvidenceVerifier = ProductionHardwareVerifier> {
    policy: VerificationPolicy,
    hardware: H,
}

impl<H: HardwareEvidenceVerifier> AttestationVerifier<H> {
    pub fn with_hardware_verifier(policy: VerificationPolicy, hardware: H) -> Self {
        Self { policy, hardware }
    }

    pub async fn verify_bundle(
        &self,
        bundle: &AttestationBundle,
        expected_client_nonce: &[u8; 32],
    ) -> Result<VerifiedEnclave> {
        // 1. Protocol version check
        if bundle.protocol_version != PROTOCOL_VERSION {
            return Err(VerifyError::ProtocolMismatch {
                expected: PROTOCOL_VERSION.to_string(),
                actual: bundle.protocol_version.clone(),
            });
        }

        // 2. Enforce strict non-mock policy unless explicitly enabled for local dev
        if bundle.tee_type == TeeType::Mock && !self.policy.allow_mock {
            return Err(VerifyError::MockNotAllowed);
        }

        // 3. Enforce non-empty measurement allowlist in production unless explicitly overridden
        if !self.policy.allow_mock
            && !self.policy.allow_any_measurement
            && self.policy.allowed_measurements.is_empty()
        {
            return Err(VerifyError::EmptyMeasurementPolicy);
        }

        // 4. Freshness nonce check
        let expected_nonce_hex = hex::encode(expected_client_nonce);
        if bundle.client_nonce_hex != expected_nonce_hex {
            return Err(VerifyError::NonceMismatch);
        }

        // 5. Model ID & weight digest policy check
        if let Some(expected_model) = &self.policy.expected_model_id {
            if &bundle.model_id != expected_model {
                return Err(VerifyError::ModelIdMismatch {
                    expected: expected_model.clone(),
                    actual: bundle.model_id.clone(),
                });
            }
        }
        if let Some(expected_digest) = &self.policy.expected_model_digest {
            if &bundle.model_digest != expected_digest {
                return Err(VerifyError::ModelDigestMismatch {
                    expected: expected_digest.clone(),
                    actual: bundle.model_digest.clone(),
                });
            }
        }

        // 6. Decode enclave X25519 public key and recompute canonical 64-byte report_data
        let pubkey_vec = B64
            .decode(&bundle.enclave_pubkey_b64)
            .map_err(|_| VerifyError::InvalidPublicKey)?;
        let enclave_pubkey: [u8; 32] = pubkey_vec
            .try_into()
            .map_err(|_| VerifyError::InvalidPublicKey)?;

        let expected_report_data = compute_report_data(
            &enclave_pubkey,
            &bundle.model_id,
            &bundle.model_digest,
            expected_client_nonce,
        );
        let expected_report_data_hex = hex::encode(expected_report_data);
        if bundle.report_data_hex != expected_report_data_hex {
            return Err(VerifyError::ReportDataMismatch);
        }

        // 7. Verify CPU TEE evidence & extract hardware-signed composite measurement
        let measurement = match (&bundle.tee_type, &bundle.cpu_evidence) {
            (
                TeeType::Mock,
                CpuEvidence::Mock {
                    payload_json,
                    signature_b64,
                    signer_pubkey_b64,
                },
            ) => self.verify_mock_cpu(
                payload_json,
                signature_b64,
                signer_pubkey_b64,
                &expected_report_data_hex,
            )?,
            (
                TeeType::IntelTdx | TeeType::DstackTdx,
                CpuEvidence::IntelTdx {
                    quote_b64,
                    event_log_json,
                },
            ) => {
                let verified_tdx = self
                    .hardware
                    .verify_intel_tdx(quote_b64, event_log_json.as_deref(), &expected_report_data)
                    .await?;

                let canonical = verified_tdx.canonical_measurement();
                tracing::info!(
                    tcb_status = %verified_tdx.tcb_status,
                    measurement = %canonical,
                    "Intel TDX DCAP quote cryptographically verified"
                );
                canonical
            }
            (
                TeeType::AmdSevSnp,
                CpuEvidence::AmdSevSnp {
                    report_b64,
                    cert_chain_pem,
                },
            ) => {
                self.hardware
                    .verify_amd_sev_snp(report_b64, cert_chain_pem.as_deref(), &expected_report_data)
                    .await?
            }
            _ => {
                return Err(VerifyError::MalformedQuote(
                    "tee_type does not match cpu_evidence format".to_string(),
                ));
            }
        };

        // 8. Measurement allowlist check
        if !self.policy.allowed_measurements.is_empty()
            && !self
                .policy
                .allowed_measurements
                .iter()
                .any(|m| m == &measurement)
        {
            return Err(VerifyError::UntrustedMeasurement {
                actual: measurement,
            });
        }

        // 9. Verify GPU Confidential Computing evidence (cryptographically bound via gpu_nonce)
        let expected_gpu_nonce = compute_gpu_nonce(&expected_report_data);
        let (gpu_verified, gpu_cc_mode) = match &bundle.gpu_evidence {
            None => {
                if self.policy.require_gpu_attestation {
                    return Err(VerifyError::MissingGpuEvidence);
                }
                (false, None)
            }
            Some(GpuEvidence::Mock {
                payload_json,
                signature_b64,
                signer_pubkey_b64,
            }) => {
                if !self.policy.allow_mock {
                    return Err(VerifyError::MockNotAllowed);
                }
                let cc_mode = self.verify_mock_gpu(
                    payload_json,
                    signature_b64,
                    signer_pubkey_b64,
                    &hex::encode(expected_gpu_nonce),
                )?;
                (true, Some(cc_mode))
            }
            Some(GpuEvidence::NvidiaCc {
                gpu_nonce_hex,
                evidence_b64,
            }) => {
                if gpu_nonce_hex != &hex::encode(expected_gpu_nonce) {
                    return Err(VerifyError::GpuVerificationFailed(
                        "gpu_nonce does not match CPU report_data binding".to_string(),
                    ));
                }
                let cc_mode = self
                    .hardware
                    .verify_nvidia_cc(evidence_b64, &expected_gpu_nonce)
                    .await?;
                (true, Some(cc_mode))
            }
        };

        Ok(VerifiedEnclave {
            enclave_pubkey,
            enclave_pubkey_b64: bundle.enclave_pubkey_b64.clone(),
            tee_type: bundle.tee_type,
            measurement,
            model_id: bundle.model_id.clone(),
            model_digest: bundle.model_digest.clone(),
            gpu_verified,
            gpu_cc_mode,
            verified_at_unix: now_unix_secs(),
        })
    }

    fn verify_mock_cpu(
        &self,
        payload_json: &str,
        signature_b64: &str,
        signer_pubkey_b64: &str,
        expected_report_data_hex: &str,
    ) -> Result<String> {
        self.verify_ed25519(payload_json.as_bytes(), signature_b64, signer_pubkey_b64)?;

        let payload: MockCpuQuotePayload =
            serde_json::from_str(payload_json).map_err(|e| VerifyError::Decode(e.to_string()))?;

        if payload.protocol_version != PROTOCOL_VERSION {
            return Err(VerifyError::ProtocolMismatch {
                expected: PROTOCOL_VERSION.to_string(),
                actual: payload.protocol_version,
            });
        }
        if payload.report_data_hex != expected_report_data_hex {
            return Err(VerifyError::QuoteReportDataMismatch);
        }
        self.check_freshness(payload.issued_at_unix)?;

        Ok(payload.measurement)
    }

    fn verify_mock_gpu(
        &self,
        payload_json: &str,
        signature_b64: &str,
        signer_pubkey_b64: &str,
        expected_gpu_nonce_hex: &str,
    ) -> Result<String> {
        self.verify_ed25519(payload_json.as_bytes(), signature_b64, signer_pubkey_b64)?;

        let payload: MockGpuEvidencePayload =
            serde_json::from_str(payload_json).map_err(|e| VerifyError::Decode(e.to_string()))?;

        if payload.gpu_nonce_hex != expected_gpu_nonce_hex {
            return Err(VerifyError::GpuVerificationFailed(
                "mock GPU nonce does not match CPU report_data".to_string(),
            ));
        }
        if !payload.ready_state {
            return Err(VerifyError::GpuVerificationFailed(
                "GPU is not in CC ready_state".to_string(),
            ));
        }
        if payload.cc_mode != "on" && payload.cc_mode != "ppcie" {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "unsupported GPU CC mode '{}'",
                payload.cc_mode
            )));
        }
        self.check_freshness(payload.issued_at_unix)?;

        Ok(format!("{} ({})", payload.gpu_model, payload.cc_mode))
    }

    fn verify_ed25519(
        &self,
        msg: &[u8],
        signature_b64: &str,
        signer_pubkey_b64: &str,
    ) -> Result<()> {
        if !self.policy.trusted_mock_signers_b64.is_empty()
            && !self
                .policy
                .trusted_mock_signers_b64
                .iter()
                .any(|k| k == signer_pubkey_b64)
        {
            return Err(VerifyError::UntrustedMockSigner);
        }

        let pk_bytes = B64
            .decode(signer_pubkey_b64)
            .map_err(|e| VerifyError::InvalidSignature(e.to_string()))?;
        let pk_arr: [u8; 32] = pk_bytes
            .try_into()
            .map_err(|_| VerifyError::InvalidSignature("bad pubkey len".to_string()))?;
        let vk = VerifyingKey::from_bytes(&pk_arr)
            .map_err(|e| VerifyError::InvalidSignature(e.to_string()))?;

        let sig_bytes = B64
            .decode(signature_b64)
            .map_err(|e| VerifyError::InvalidSignature(e.to_string()))?;
        let sig_arr: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| VerifyError::InvalidSignature("bad signature len".to_string()))?;
        let sig = Signature::from_bytes(&sig_arr);

        vk.verify(msg, &sig)
            .map_err(|e| VerifyError::InvalidSignature(e.to_string()))
    }

    fn check_freshness(&self, issued_at_unix: u64) -> Result<()> {
        let now = now_unix_secs();
        if issued_at_unix > now.saturating_add(60) {
            return Err(VerifyError::StaleQuote);
        }
        if now.saturating_sub(issued_at_unix) > self.policy.max_quote_age_secs {
            return Err(VerifyError::StaleQuote);
        }
        Ok(())
    }
}
