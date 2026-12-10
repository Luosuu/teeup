use std::{net::SocketAddr, sync::Arc};

use anyhow::Result;
use clap::Parser;
use teeup_proxy::{
    client::{AttestedClient, AttestedClientConfig},
    server::build_router,
};
use teeup_verifier::VerificationPolicy;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "teeup-proxy",
    about = "teeup zero-trust local OpenAI-compatible proxy with hardware attestation and HPKE encryption"
)]
struct Args {
    /// Local loopback address to expose OpenAI-compatible `/v1/*` endpoints.
    #[arg(long, env = "TEEUP_LOCAL_LISTEN", default_value = "127.0.0.1:8080")]
    listen: SocketAddr,

    /// Remote teeup-gateway base URL (e.g. `https://enclave.example.com` or `http://127.0.0.1:9000`).
    #[arg(long, env = "TEEUP_REMOTE_GATEWAY")]
    remote: String,

    /// Allowed enclave measurements (repeatable). In production, always pin your reproducible build hash.
    #[arg(long = "expected-measurement", env = "TEEUP_EXPECTED_MEASUREMENTS", value_delimiter = ',')]
    expected_measurements: Vec<String>,

    /// Expected model ID served by the enclave.
    #[arg(long, env = "TEEUP_EXPECTED_MODEL_ID")]
    expected_model_id: Option<String>,

    /// Expected cryptographic digest of model weights (prevents silent model downgrade).
    #[arg(long, env = "TEEUP_EXPECTED_MODEL_DIGEST")]
    expected_model_digest: Option<String>,

    /// Fixed chunk padding block size requested for encrypted streaming responses (0 = disabled).
    #[arg(long, env = "TEEUP_PADDING_BLOCK", default_value_t = 256)]
    padding_block: usize,

    /// Re-verify remote attestation automatically after this many seconds.
    #[arg(long, env = "TEEUP_REVERIFY_SECS", default_value_t = 600)]
    reverify_secs: u64,

    /// DEVELOPMENT ONLY: Allow connecting to a software-signed Mock TEE gateway.
    /// Production deployments MUST NOT set this flag.
    #[arg(long, default_value_t = false)]
    insecure_allow_mock: bool,

    /// BOOTSTRAP ONLY: Allow accepting any hardware-verified measurement when `--expected-measurement` is empty.
    #[arg(long, default_value_t = false)]
    insecure_allow_any_measurement: bool,

    /// Allow connecting when GPU CC evidence is absent (CPU TEE only).
    #[arg(long, default_value_t = false)]
    allow_no_gpu_attestation: bool,

    /// Optional allowlist of Ed25519 signer public keys (base64) for Mock TEE mode.
    #[arg(long = "trusted-mock-signer", value_delimiter = ',')]
    trusted_mock_signers: Vec<String>,

    /// Intel TDX PCCS / PCS endpoint URL for DCAP collateral verification.
    #[arg(long, env = "TEEUP_PCCS_URL")]
    pccs_url: Option<String>,

    /// NVIDIA NRAS JWKS URL for GPU Confidential Computing EAT JWT verification.
    #[arg(long, env = "TEEUP_NRAS_JWKS_URL")]
    nras_jwks_url: Option<String>,

    /// Allow Intel TDX TCB statuses like OutOfDate / ConfigurationNeeded (strict by default).
    #[arg(long, env = "TEEUP_ALLOW_TCB_OUT_OF_DATE", default_value_t = false)]
    allow_tcb_out_of_date: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();

    if !args.listen.ip().is_loopback() {
        tracing::warn!(
            listen = %args.listen,
            "local-proxy is bound to a non-loopback address; plaintext OpenAI traffic on this interface is unencrypted!"
        );
    }

    if args.insecure_allow_mock {
        tracing::warn!(
            "INSECURE DEV MODE ENABLED (--insecure-allow-mock): accepting software-signed mock TEE quotes!"
        );
    }

    let policy = VerificationPolicy {
        allow_mock: args.insecure_allow_mock,
        allow_any_measurement: args.insecure_allow_any_measurement,
        require_gpu_attestation: !args.allow_no_gpu_attestation,
        allowed_measurements: args.expected_measurements,
        expected_model_id: args.expected_model_id,
        expected_model_digest: args.expected_model_digest,
        trusted_mock_signers_b64: args.trusted_mock_signers,
        max_quote_age_secs: 300,
    };

    let client = Arc::new(AttestedClient::new(AttestedClientConfig {
        remote_gateway_url: args.remote.clone(),
        policy,
        padding_block: args.padding_block,
        reverify_interval_secs: args.reverify_secs,
        pccs_url: args.pccs_url,
        nras_jwks_url: args.nras_jwks_url,
        allow_tcb_out_of_date: args.allow_tcb_out_of_date,
    })?);

    // Fail-fast at startup: verify remote enclave attestation before exposing localhost proxy.
    let verified = client.verify_and_pin().await?;
    tracing::info!(
        listen = %args.listen,
        remote = %args.remote,
        tee = ?verified.tee_type,
        model = %verified.model_id,
        "teeup-proxy ready: point your OpenAI client base_url to http://{}/v1",
        args.listen
    );

    let app = build_router(client);
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
