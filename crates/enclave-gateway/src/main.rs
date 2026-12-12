use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use anyhow::{Result, bail};
use clap::{Parser, ValueEnum};
use teeup_gateway::{
    attestation::{
        AttestationProvider, DEFAULT_TSM_REPORT_DIR, DstackAttestationProvider,
        LinuxTsmTdxAttestationProvider, MockAttestationProvider,
    },
    gpu_attestation::{
        CommandGpuCollector, DEFAULT_NRAS_ATTEST_GPU_URL, GpuEvidenceCollector, NoopGpuCollector,
        NvattestCollector,
    },
    mock_llm::mock_llm_router,
    server::{GatewayConfig, GatewayState, build_router, resolve_and_verify_model_digest},
};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TeeMode {
    Mock,
    DstackTdx,
    LinuxTdx,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum GpuAttestationMode {
    /// Collect GPU SPDM evidence via NVIDIA `nvattest` CLI and exchange with NRAS `/v4/attest/gpu`.
    Nvattest,
    /// Invoke a custom script/binary (e.g. `collect_nvidia_evidence.py`) with `--nonce <hex>`.
    Command,
    /// Disable GPU attestation (CPU TEE only).
    None,
}

#[derive(Debug, Parser)]
#[command(
    name = "teeup-gateway",
    about = "teeup confidential enclave gateway (HPKE + Intel TDX + NVIDIA CC)"
)]
struct Args {
    /// Listen address exposed to the untrusted host/network.
    #[arg(long, env = "TEEUP_GATEWAY_LISTEN", default_value = "0.0.0.0:9000")]
    listen: SocketAddr,

    /// Local upstream OpenAI-compatible inference engine URL (e.g. vLLM / SGLang / Ollama).
    #[arg(long, env = "TEEUP_UPSTREAM_URL", default_value = "http://127.0.0.1:8000")]
    upstream: String,

    /// Start a built-in mock OpenAI SSE server on an ephemeral localhost port (for local testing without a GPU).
    #[arg(long, env = "TEEUP_BUILTIN_MOCK_UPSTREAM", default_value_t = false)]
    builtin_mock_upstream: bool,

    /// Logical model ID bound into hardware attestation.
    #[arg(long, env = "TEEUP_MODEL_ID", default_value = "Qwen/Qwen3-32B")]
    model_id: String,

    /// Cryptographic digest of read-only model weights bound into hardware attestation (fallback if --model-dir is unset).
    #[arg(long, env = "TEEUP_MODEL_DIGEST", default_value = "sha256:dev-unverified-weights")]
    model_digest: String,

    /// Path to mounted read-only model file or directory to measure via streaming SHA-256 at startup.
    #[arg(long, env = "TEEUP_MODEL_DIR")]
    model_dir: Option<PathBuf>,

    /// Path to kernel dm-verity root hash file for instant integrity binding of large model volumes.
    #[arg(long, env = "TEEUP_DM_VERITY_ROOTHASH_FILE")]
    dm_verity_roothash_file: Option<PathBuf>,

    /// Optional expected model digest; if set, teeup-gateway refuses to boot if measured weights differ.
    #[arg(long, env = "TEEUP_EXPECTED_MODEL_DIGEST")]
    expected_model_digest: Option<String>,

    /// TEE attestation backend mode.
    #[arg(long, env = "TEEUP_TEE_MODE", value_enum, default_value_t = TeeMode::Mock)]
    tee_mode: TeeMode,

    /// dstack guest agent Unix socket path (used in dstack-tdx mode).
    #[arg(long, env = "TEEUP_DSTACK_SOCKET", default_value = "/var/run/dstack.sock")]
    dstack_socket: String,

    /// Linux kernel ConfigFS TSM report directory (used in linux-tdx mode on GCP / bare-metal TDX).
    #[arg(long, env = "TEEUP_TSM_REPORT_DIR", default_value = DEFAULT_TSM_REPORT_DIR)]
    tsm_report_dir: PathBuf,

    /// GPU Confidential Computing attestation mode (used in non-mock TEE modes).
    #[arg(long, env = "TEEUP_GPU_MODE", value_enum, default_value_t = GpuAttestationMode::Nvattest)]
    gpu_mode: GpuAttestationMode,

    /// Path to NVIDIA C++ Attestation SDK `nvattest` binary (used in `--gpu-mode nvattest`).
    #[arg(long, env = "TEEUP_NVATTEST_BIN", default_value = "nvattest")]
    nvattest_bin: String,

    /// NVIDIA NRAS v4 GPU attestation endpoint URL.
    #[arg(long, env = "TEEUP_NRAS_URL", default_value = DEFAULT_NRAS_ATTEST_GPU_URL)]
    nras_url: String,

    /// NVIDIA NRAS claims schema version (`4.0` required for modern Hopper/Blackwell drivers).
    #[arg(long, env = "TEEUP_NRAS_CLAIMS_VERSION", default_value = "4.0")]
    nras_claims_version: String,

    /// Optional NVIDIA NGC service key for NRAS API requests.
    #[arg(long, env = "TEEUP_NVIDIA_SERVICE_KEY")]
    nvidia_service_key: Option<String>,

    /// Optional GPU architecture override (`HOPPER` or `BLACKWELL`) for NRAS requests.
    #[arg(long, env = "TEEUP_GPU_ARCH")]
    gpu_arch: Option<String>,

    /// External GPU evidence collector binary/script path (used in `--gpu-mode command`).
    #[arg(long, env = "TEEUP_GPU_EVIDENCE_CMD")]
    gpu_evidence_cmd: Option<String>,

    /// Mock measurement string (used only in mock mode).
    #[arg(long, env = "TEEUP_MOCK_MEASUREMENT", default_value = "mock-enclave-v1")]
    mock_measurement: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();

    let upstream_base_url = if args.builtin_mock_upstream {
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let mock_addr = mock_listener.local_addr()?;
        let model_id = args.model_id.clone();
        tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_llm_router(model_id)).await;
        });
        tracing::info!(addr = %mock_addr, "started built-in mock OpenAI SSE upstream");
        format!("http://{mock_addr}")
    } else {
        args.upstream.clone()
    };

    let attestation: Arc<dyn AttestationProvider> = match args.tee_mode {
        TeeMode::Mock => {
            let mock = MockAttestationProvider::new(
                args.mock_measurement.clone(),
                true,
                "Mock-H100-80GB".to_string(),
                "on".to_string(),
            );
            tracing::warn!(
                signer_pubkey = %mock.signer_pubkey_b64(),
                measurement = %args.mock_measurement,
                "running in MOCK TEE mode (for local development only!)"
            );
            Arc::new(mock)
        }
        TeeMode::DstackTdx => {
            let gpu_collector = build_gpu_collector(&args)?;
            tracing::info!(
                socket = %args.dstack_socket,
                "using dstack Intel TDX attestation provider"
            );
            Arc::new(DstackAttestationProvider::new(
                args.dstack_socket.clone(),
                gpu_collector,
            ))
        }
        TeeMode::LinuxTdx => {
            let gpu_collector = build_gpu_collector(&args)?;
            tracing::info!(
                tsm_report_dir = %args.tsm_report_dir.display(),
                "using native Linux ConfigFS TSM Intel TDX attestation provider"
            );
            Arc::new(LinuxTsmTdxAttestationProvider::new(
                args.tsm_report_dir.clone(),
                gpu_collector,
            ))
        }
    };

    let model_dir = args.model_dir.clone();
    let verity_file = args.dm_verity_roothash_file.clone();
    let declared_digest = args.model_digest.clone();
    let expected_digest = args.expected_model_digest.clone();
    let measured_model_digest = tokio::task::spawn_blocking(move || {
        resolve_and_verify_model_digest(
            model_dir.as_deref(),
            verity_file.as_deref(),
            &declared_digest,
            expected_digest.as_deref(),
        )
    })
    .await??;

    let state = Arc::new(GatewayState::new(
        GatewayConfig {
            upstream_base_url,
            model_id: args.model_id,
            model_digest: measured_model_digest,
        },
        attestation,
    )?);

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    tracing::info!(listen = %args.listen, "teeup-gateway listening (zero-log mode)");
    axum::serve(listener, app).await?;
    Ok(())
}

fn build_gpu_collector(args: &Args) -> Result<Arc<dyn GpuEvidenceCollector>> {
    match args.gpu_mode {
        GpuAttestationMode::Nvattest => {
            tracing::info!(
                nvattest_bin = %args.nvattest_bin,
                nras_url = %args.nras_url,
                "GPU CC attestation enabled via NVIDIA nvattest + NRAS"
            );
            Ok(Arc::new(NvattestCollector::new(
                args.nvattest_bin.clone(),
                args.nras_url.clone(),
                args.nras_claims_version.clone(),
                args.nvidia_service_key.clone(),
                args.gpu_arch.clone(),
            )?))
        }
        GpuAttestationMode::Command => {
            let Some(cmd) = args.gpu_evidence_cmd.clone() else {
                bail!("--gpu-mode command requires --gpu-evidence-cmd <path>");
            };
            tracing::info!(cmd = %cmd, "GPU CC attestation enabled via custom command");
            Ok(Arc::new(CommandGpuCollector::new(cmd)))
        }
        GpuAttestationMode::None => {
            tracing::warn!("GPU CC attestation disabled (--gpu-mode none)");
            Ok(Arc::new(NoopGpuCollector))
        }
    }
}
