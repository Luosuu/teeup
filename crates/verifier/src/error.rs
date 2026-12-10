use thiserror::Error;

#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("protocol version mismatch: expected {expected}, got {actual}")]
    ProtocolMismatch { expected: String, actual: String },

    #[error("mock attestation is rejected by policy (pass --insecure-allow-mock only for local dev)")]
    MockNotAllowed,

    #[error("allowed_measurements policy is empty in production mode (pin expected measurements or pass --insecure-allow-any-measurement)")]
    EmptyMeasurementPolicy,

    #[error("client nonce mismatch (possible replay attack)")]
    NonceMismatch,

    #[error("invalid public key in attestation bundle")]
    InvalidPublicKey,

    #[error("report_data binding mismatch between bundle fields and computed hash")]
    ReportDataMismatch,

    #[error("hardware quote report_data does not match expected binding")]
    QuoteReportDataMismatch,

    #[error("measurement '{actual}' is not in allowed policy list")]
    UntrustedMeasurement { actual: String },

    #[error("model_id mismatch: expected '{expected}', got '{actual}'")]
    ModelIdMismatch { expected: String, actual: String },

    #[error("model_digest mismatch: expected '{expected}', got '{actual}'")]
    ModelDigestMismatch { expected: String, actual: String },

    #[error("attestation quote is expired or has invalid timestamp")]
    StaleQuote,

    #[error("cryptographic signature verification failed: {0}")]
    InvalidSignature(String),

    #[error("untrusted mock signer key")]
    UntrustedMockSigner,

    #[error("gpu attestation is required by policy but missing")]
    MissingGpuEvidence,

    #[error("gpu attestation failed: {0}")]
    GpuVerificationFailed(String),

    #[error("malformed hardware quote: {0}")]
    MalformedQuote(String),

    #[error("hardware signature verifier not configured for TEE type '{0}'; refusing to accept unverified quote (fail-closed)")]
    HardwareVerifierNotConfigured(String),

    #[error("serialization/decoding error: {0}")]
    Decode(String),
}

pub type Result<T> = std::result::Result<T, VerifyError>;
