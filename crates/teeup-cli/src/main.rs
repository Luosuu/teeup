use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result, bail};
use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
use rand::Rng;
use teeup_cli::{
    build_provider,
    duration::{format_duration_secs, parse_duration_secs},
    provider::{CloudProvider, DeploySpec, ProvisionedInstance},
    state::{SessionRecord, SessionStore, validate_session_name},
    watchdog::wait_for_idle,
};
use teeup_protocol::{
    is_loopback_url,
    model_digest::{compute_model_path_digest, read_dm_verity_roothash_file},
    now_unix_secs,
};
use teeup_proxy::{
    client::{AttestedClient, AttestedClientConfig},
    server::build_router as build_proxy_router,
};
use teeup_verifier::{VerificationPolicy, VerifiedEnclave};
use tokio::{net::TcpListener, sync::watch};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CloudTarget {
    Local,
    Docker,
    Phala,
    Gcp,
    Azure,
}

impl CloudTarget {
    fn as_str(&self) -> &'static str {
        match self {
            CloudTarget::Local => "local",
            CloudTarget::Docker => "docker",
            CloudTarget::Phala => "phala",
            CloudTarget::Gcp => "gcp",
            CloudTarget::Azure => "azure",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "teeup",
    version,
    about = "Open, cloud-neutral zero-trust launcher & proxy for ephemeral confidential LLM inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Provision an ephemeral confidential GPU enclave, verify hardware attestation, and expose a local OpenAI proxy.
    Up(UpArgs),

    /// Tear down a running confidential instance and clean up its session.
    Down {
        /// Session name to destroy (omit with `--all` to destroy every tracked session).
        name: Option<String>,

        /// Destroy all active sessions tracked in `~/.teeup/sessions`.
        #[arg(long, default_value_t = false)]
        all: bool,
    },

    /// List all tracked teeup sessions.
    Ps,

    /// Inspect cloud status and live attestation details of a session.
    Status {
        /// Session name (defaults to the only active session if exactly one exists).
        name: Option<String>,
    },

    /// Compute the deterministic `sha256:...` digest of a local model file/directory (or normalize a dm-verity roothash file).
    Digest {
        /// Path to model directory (HuggingFace safetensors), single `.gguf` file, or dm-verity roothash file.
        path: PathBuf,

        /// Treat `path` as a kernel dm-verity roothash file.
        #[arg(long, default_value_t = false)]
        dm_verity: bool,
    },
}

#[derive(Debug, ClapArgs)]
struct UpArgs {
    /// Logical model ID (e.g. `Qwen/Qwen3-32B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`).
    #[arg(long, default_value = "Qwen/Qwen3-32B")]
    model: String,

    /// Target cloud or local runtime provider.
    #[arg(long, value_enum, default_value_t = CloudTarget::Local)]
    cloud: CloudTarget,

    /// Optional session name (auto-generated if omitted).
    #[arg(long)]
    name: Option<String>,

    /// Local loopback address for the drop-in OpenAI proxy.
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: SocketAddr,

    /// Automatically destroy the remote confidential instance after being idle for this duration (e.g. `15m`, `1h`, `30s`, `0` to disable).
    #[arg(long, default_value = "15m")]
    idle_timeout: String,

    /// Optional mounted model directory/file path (hashed at startup and shared read-only with vLLM).
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Expected cryptographic digest of model weights (`sha256:...` or `dm-verity:sha256:...`).
    #[arg(long)]
    expected_model_digest: Option<String>,

    /// Allowed canonical enclave measurements (repeatable).
    #[arg(long = "expected-measurement", value_delimiter = ',')]
    expected_measurements: Vec<String>,

    /// BOOTSTRAP ONLY: Allow accepting any hardware-verified measurement when `--expected-measurement` is empty.
    #[arg(long, default_value_t = false)]
    insecure_allow_any_measurement: bool,

    /// Allow Intel TDX TCB statuses like OutOfDate / ConfigurationNeeded (strict by default).
    #[arg(long, default_value_t = false)]
    allow_tcb_out_of_date: bool,

    /// Allow connecting when GPU CC evidence is absent (CPU TEE only).
    #[arg(long, default_value_t = false)]
    allow_no_gpu_attestation: bool,

    /// Re-verify remote attestation automatically after this many seconds.
    #[arg(long, default_value_t = 600)]
    reverify_secs: u64,

    /// Fixed padding block size in bytes for encrypted streaming chunks (0 = disabled).
    #[arg(long, default_value_t = 256)]
    padding_block: usize,

    /// Cloud region, zone, or Azure resource group override.
    #[arg(long)]
    region: Option<String>,

    /// Cloud GPU machine type override (e.g. `a3-highgpu-1g`, `Standard_NCC40ads_H100_v5`).
    #[arg(long)]
    gpu_type: Option<String>,

    /// Existing local OpenAI-compatible upstream URL (e.g. `http://127.0.0.1:11434` for Ollama) when using `--cloud local`.
    #[arg(long)]
    local_upstream: Option<String>,

    /// Container image for teeup-gateway when deploying to docker/phala/gcp/azure.
    #[arg(long, default_value = "ghcr.io/luosuu/teeup-gateway:latest")]
    gateway_image: String,

    /// Container image for vLLM when deploying to docker/phala/gcp/azure.
    #[arg(long, default_value = "vllm/vllm-openai:latest")]
    vllm_image: String,

    /// Intel TDX PCCS / PCS URL override.
    #[arg(long)]
    pccs_url: Option<String>,

    /// NVIDIA NRAS JWKS URL override.
    #[arg(long)]
    nras_jwks_url: Option<String>,

    /// Maximum seconds for gateway liveness, attestation and model discovery
    /// (defaults to 600s for cloud providers and 180s for local/docker).
    #[arg(long)]
    ready_timeout_secs: Option<u64>,

    /// Render cloud deployment manifests & commands without provisioning real resources.
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Provision the remote instance and exit without running the foreground proxy/watchdog (cloud providers only).
    #[arg(long, default_value_t = false)]
    detach: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Digest { path, dm_verity } => cmd_digest(path, dm_verity).await,
        Commands::Ps => cmd_ps(&SessionStore::default_home()?),
        Commands::Status { name } => cmd_status(&SessionStore::default_home()?, name).await,
        Commands::Down { name, all } => cmd_down(&SessionStore::default_home()?, name, all).await,
        Commands::Up(args) => cmd_up(args).await,
    }
}

async fn cmd_digest(path: PathBuf, dm_verity: bool) -> Result<()> {
    if dm_verity {
        let digest = read_dm_verity_roothash_file(&path)?;
        println!("{digest}");
    } else {
        let report =
            tokio::task::spawn_blocking(move || compute_model_path_digest(&path)).await??;
        println!("{}", report.digest);
        eprintln!(
            "hashed {} file(s), {} bytes total",
            report.file_count, report.total_bytes
        );
    }
    Ok(())
}

async fn cmd_up(args: UpArgs) -> Result<()> {
    let store = SessionStore::default_home()?;
    let idle_secs = parse_duration_secs(&args.idle_timeout)?;
    if args.detach && matches!(args.cloud, CloudTarget::Local) {
        bail!("--detach is not supported for `--cloud local` (the local enclave runs in-process)");
    }

    let raw_name = args
        .name
        .clone()
        .unwrap_or_else(|| generate_session_name(&args.model));
    let session_name = validate_session_name(&raw_name)?;
    let _owner = store
        .try_lock(&session_name)?
        .with_context(|| format!("session '{session_name}' is busy"))?;
    if store.load(&session_name)?.is_some() {
        bail!(
            "session '{session_name}' already exists; run `teeup down {session_name}` first or choose a different --name"
        );
    }
    if args.expected_model_digest.is_some() && args.model_dir.is_none() {
        bail!("--expected-model-digest requires --model-dir to measure real weights");
    }
    if !args.dry_run && !args.detach {
        if matches!(args.cloud, CloudTarget::Gcp | CloudTarget::Phala)
            && args
                .expected_measurements
                .iter()
                .all(|s| s.trim().is_empty())
            && !args.insecure_allow_any_measurement
        {
            bail!(
                "supply --expected-measurement before launching a cloud VM (bootstrap only: --insecure-allow-any-measurement)"
            );
        }
        if matches!(args.cloud, CloudTarget::Gcp)
            && !args.allow_no_gpu_attestation
            && args
                .gpu_type
                .as_deref()
                .is_some_and(|t| !teeup_cli::provider::gcp::is_gcp_gpu_machine(t))
        {
            bail!("CPU-only GCP smoke tests require --allow-no-gpu-attestation");
        }
        teeup_protocol::inference_read_timeout().map_err(anyhow::Error::msg)?;
    }
    let workdir = store.workdir_for(&session_name)?;

    let spec = DeploySpec {
        name: session_name.clone(),
        model_id: args.model.clone(),
        model_digest: args.expected_model_digest.clone(),
        model_dir: args.model_dir.clone(),
        gateway_image: args.gateway_image.clone(),
        vllm_image: args.vllm_image.clone(),
        workdir,
        padding_block: args.padding_block,
        region_or_zone: args.region.clone(),
        gpu_type: args.gpu_type.clone(),
        local_upstream: args.local_upstream.clone(),
        dry_run: args.dry_run,
    };

    let provider = build_provider(args.cloud.as_str())?;
    tracing::info!(
        session = %session_name,
        cloud = provider.name(),
        model = %args.model,
        idle_timeout = %format_duration_secs(idle_secs),
        "provisioning confidential inference enclave"
    );

    if args.dry_run {
        provider.up(&spec).await?;
        println!(
            "[dry-run] Preview complete for session '{session_name}'. No cloud resources were created."
        );
        return Ok(());
    }

    // Reserve the proxy address before any billable operation, including port 0.
    let listener = if args.detach {
        None
    } else {
        Some(
            TcpListener::bind(args.listen)
                .await
                .with_context(|| format!("cannot bind proxy on {}", args.listen))?,
        )
    };
    let addr = listener.as_ref().map(TcpListener::local_addr).transpose()?;
    let generation = rand::random::<u128>();
    let stop_path = store.stop_path(&session_name, generation)?;
    let stop = async {
        tokio::select! {
            _ = wait_for_termination_signal() => (),
            _ = async {
                while !stop_path.exists() {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            } => (),
        }
    };
    tokio::pin!(stop);
    let created_at_unix = now_unix_secs();
    let record = |instance: &ProvisionedInstance| {
        let mut metadata = instance.metadata.clone();
        metadata.insert("generation".into(), generation.to_string());
        let weights = match (&args.model_dir, &args.expected_model_digest) {
            (None, _) => "unmeasured",
            (Some(_), None) => "measured",
            (Some(_), Some(_)) => "pinned",
        };
        metadata.insert("weights".into(), weights.into());
        SessionRecord {
            name: session_name.clone(),
            cloud: provider.name().into(),
            instance_id: instance.instance_id.clone(),
            model_id: args.model.clone(),
            model_digest: instance
                .resolved_model_digest
                .clone()
                .or_else(|| args.expected_model_digest.clone()),
            remote_gateway_url: instance.remote_gateway_url.clone(),
            local_proxy_addr: addr.map(|a| a.to_string()).unwrap_or_default(),
            idle_timeout_secs: if args.detach { 0 } else { idle_secs },
            created_at_unix,
            metadata,
        }
    };

    // Poll shutdown first to install signal handlers before creating a resource.
    // Never drop a running create command: wait for its identity, then roll back.
    let recovery = std::sync::Mutex::new(None);
    let checkpoint = |instance: &ProvisionedInstance| {
        // Keep the identity even if saving it fails after a successful create.
        let session = record(instance);
        let result = store.save(&session);
        *recovery.lock().unwrap() = Some(session);
        result
    };
    let creating = provider.provision(&spec, &checkpoint);
    tokio::pin!(creating);
    let (result, cancelled) = tokio::select! {
        biased;
        _ = &mut stop => {
            tracing::info!("shutdown requested; waiting for provider to finish");
            (creating.await, true)
        }
        result = &mut creating => (result, false),
    };
    let provisioned = match result {
        Ok(instance) => instance,
        Err(err) => {
            let last = recovery.lock().unwrap().take();
            if let Some(session) = last {
                teardown(&store, provider.as_ref(), &session)
                    .await
                    .with_context(|| format!("provisioning failed: {err:#}"))?;
            }
            return Err(err);
        }
    };
    let session = record(&provisioned);
    let outcome: Result<()> = async {
        store.save(&session)?;
        if cancelled {
            bail!("launch cancelled during provisioning");
        }
        let Some(listener) = listener else {
            println!("Session '{}' provisioned in detached mode.", session.name);
            println!("  Cloud:    {}", session.cloud);
            println!("  Instance: {}", session.instance_id);
            println!("  Gateway:  {}", session.remote_gateway_url);
            println!(
                "  Teardown: teeup down {} (no local watchdog)",
                session.name
            );
            return Ok(());
        };
        let (client, verified) = tokio::select! {
            biased;
            _ = &mut stop => bail!("launch cancelled during startup"),
            result = attach_and_verify(&args, &session, provisioned) => result?,
        };
        run_proxy_until_shutdown(client, verified, listener, &session, &mut stop).await
    }
    .await;
    if !args.detach || outcome.is_err() {
        teardown(&store, provider.as_ref(), &session)
            .await
            .with_context(|| match &outcome {
                Err(err) => format!("startup or serving failed: {err:#}"),
                Ok(_) => "shutdown failed".into(),
            })?;
        println!("Session '{}' torn down and cleaned up.", session.name);
    }
    outcome
}

async fn teardown(
    store: &SessionStore,
    provider: &dyn CloudProvider,
    session: &SessionRecord,
) -> Result<()> {
    if let Err(err) = provider.down(session).await {
        // Also retry persistence if the initial save was itself the startup error.
        let saved = store.save(session);
        let location = if let Err(e) = saved {
            format!("could not save recovery record ({e:#}); check the provider manually")
        } else {
            format!("retry with `teeup down {}`", session.name)
        };
        bail!(
            "cleanup of {} instance {} (project {:?}, zone {:?}) failed: {err:#}; {location}",
            session.cloud,
            session.instance_id,
            session.metadata.get("project"),
            session.metadata.get("zone")
        );
    }
    store.delete(&session.name)
}

async fn attach_and_verify(
    args: &UpArgs,
    session: &SessionRecord,
    provisioned: ProvisionedInstance,
) -> Result<(Arc<AttestedClient>, VerifiedEnclave)> {
    let ready_timeout = args.ready_timeout_secs.unwrap_or(match args.cloud {
        CloudTarget::Local | CloudTarget::Docker => 180,
        CloudTarget::Phala | CloudTarget::Gcp | CloudTarget::Azure => 600,
    });
    tokio::time::timeout(Duration::from_secs(ready_timeout), async {
        wait_for_gateway_ready(&provisioned.remote_gateway_url).await?;
        let mut allowed_measurements = args.expected_measurements.clone();
        if allowed_measurements.is_empty() {
            allowed_measurements.extend(provisioned.expected_measurement);
        }
        let trusted_mock_signers_b64 = provisioned
            .expected_mock_signer_b64
            .into_iter()
            .collect::<Vec<_>>();

        let policy = VerificationPolicy {
            allow_mock: provisioned.allow_mock_attestation,
            allow_any_measurement: args.insecure_allow_any_measurement,
            require_gpu_attestation: !args.allow_no_gpu_attestation,
            allowed_measurements,
            expected_model_id: Some(args.model.clone()),
            expected_model_digest: session.model_digest.clone(),
            trusted_mock_signers_b64,
            max_quote_age_secs: 300,
        };

        let client = Arc::new(AttestedClient::new(AttestedClientConfig {
            remote_gateway_url: provisioned.remote_gateway_url,
            policy,
            padding_block: args.padding_block,
            reverify_interval_secs: args.reverify_secs,
            pccs_url: args.pccs_url.clone(),
            nras_jwks_url: args.nras_jwks_url.clone(),
            allow_tcb_out_of_date: args.allow_tcb_out_of_date,
        })?);

        client.verify_and_pin().await?;
        tracing::info!("gateway verified; waiting for the requested model");
        loop {
            match tokio::time::timeout(Duration::from_secs(5), client.probe_model(&args.model))
                .await
            {
                Ok(Ok(())) => break,
                Ok(Err(e)) => tracing::debug!(error = %e, "model unavailable"),
                Err(_) => tracing::debug!("model probe timed out"),
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let verified = client
            .current_enclave()
            .await
            .context("missing attestation")?;
        client.touch_activity();
        Ok((client, verified))
    })
    .await
    .with_context(|| {
        format!(
            "timed out after {ready_timeout}s waiting for verified gateway and model '{}'",
            args.model
        )
    })?
}

async fn run_proxy_until_shutdown(
    client: Arc<AttestedClient>,
    verified: VerifiedEnclave,
    listener: TcpListener,
    session: &SessionRecord,
    stop: impl Future<Output = ()>,
) -> Result<()> {
    let idle_secs = session.idle_timeout_secs;
    let bound_addr = listener.local_addr()?;

    println!();
    println!("teeup session '{}' is READY", session.name);
    println!("  OpenAI Base URL:  http://{bound_addr}/v1");
    println!("  Status Endpoint:  http://{bound_addr}/_teeup/status");
    println!("  Cloud / Instance: {} / {}", session.cloud, session.instance_id);
    println!(
        "  TEE Verified:     {:?} (GPU: {:?})",
        verified.tee_type, verified.gpu_cc_mode
    );
    println!("  Measurement:      {}", verified.measurement);
    println!(
        "  Model & Digest:   {} ({})",
        verified.model_id, verified.model_digest
    );
    println!("  Weight check:     {}", session.metadata["weights"]);
    if let Some(engine) = session.metadata.get("engine") {
        println!("  Engine:           {engine}");
    }
    if session.cloud == "local" {
        println!(
            "  Local mock attestation. File checks cannot establish what the upstream loaded."
        );
    }
    println!("  Idle Auto-Down:   {}", format_duration_secs(idle_secs));
    println!("  Press Ctrl-C (or send SIGTERM) to tear down immediately.");
    println!();

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let proxy_app = build_proxy_router(Arc::clone(&client));
    let mut proxy_handle = tokio::spawn(async move {
        axum::serve(listener, proxy_app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.changed().await;
            })
            .await
    });

    tokio::select! {
        result = &mut proxy_handle => {
            result??;
            bail!("proxy stopped unexpectedly");
        }
        _ = stop => {
            tracing::info!(session = %session.name, "termination signal received; tearing down instance");
        }
        _ = wait_for_idle(Arc::clone(&client), idle_secs, Duration::from_secs(2)) => {
            tracing::info!(
                session = %session.name,
                idle_timeout = %format_duration_secs(idle_secs),
                "idle timeout reached; destroying remote confidential instance"
            );
        }
    }

    let _ = shutdown_tx.send(true);
    if tokio::time::timeout(Duration::from_secs(5), &mut proxy_handle)
        .await
        .is_err()
    {
        proxy_handle.abort();
        let _ = proxy_handle.await;
    }
    Ok(())
}

async fn wait_for_termination_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn wait_for_gateway_ready(base_url: &str) -> Result<()> {
    let url = format!("{}/healthz", base_url.trim_end_matches('/'));
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(5));
    if is_loopback_url(&url) {
        builder = builder.no_proxy();
    }
    let http = builder.build()?;

    loop {
        if http
            .get(&url)
            .send()
            .await
            .is_ok_and(|resp| resp.status().is_success())
        {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

fn cmd_ps(store: &SessionStore) -> Result<()> {
    let mut errors = Vec::new();
    let sessions = store.list_with_errors(&mut errors)?;
    for err in &errors {
        eprintln!("Warning: {err}");
    }
    if sessions.is_empty() {
        if !errors.is_empty() {
            bail!("no readable session records");
        }
        println!("No active teeup sessions.");
        return Ok(());
    }
    println!(
        "{:<22} {:<8} {:<24} {:<10} PROXY",
        "NAME", "CLOUD", "MODEL", "IDLE"
    );
    for s in sessions {
        println!(
            "{:<22} {:<8} {:<24} {:<10} {}",
            s.name,
            s.cloud,
            truncate(&s.model_id, 22),
            format_duration_secs(s.idle_timeout_secs),
            if s.local_proxy_addr.is_empty() {
                "detached".into()
            } else {
                format!("http://{}/v1", s.local_proxy_addr)
            }
        );
    }
    Ok(())
}

async fn cmd_status(store: &SessionStore, name: Option<String>) -> Result<()> {
    let session = resolve_session(store, name)?;
    let provider = build_provider(&session.cloud)?;
    let mut cloud_status = provider.status(&session).await?;
    if session.cloud == "local" && session.metadata.contains_key("generation") {
        cloud_status.state = if store.try_lock(&session.name)?.is_none() {
            "running"
        } else {
            "stopped"
        }
        .into();
        cloud_status.detail = session.metadata.get("engine").cloned();
    }

    println!("Session:     {}", session.name);
    println!("Cloud:       {} ({})", session.cloud, session.instance_id);
    println!("Cloud State: {} ({:?})", cloud_status.state, cloud_status.detail);
    println!("Model:       {} ({:?})", session.model_id, session.model_digest);
    println!("Gateway URL: {}", session.remote_gateway_url);
    if let Some(weights) = session.metadata.get("weights") {
        println!("Weight policy: {weights}");
    }

    if session.local_proxy_addr.is_empty()
        || store.try_lock(&session.name)?.is_some() && session.metadata.contains_key("generation")
    {
        println!("No local proxy attached.");
        return Ok(());
    }
    let local_status_url = format!("http://{}/_teeup/status", session.local_proxy_addr);
    let http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    match http.get(&local_status_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let body = resp.text().await.unwrap_or_default();
            println!("Local Proxy: READY\n{body}");
        }
        Ok(resp) => println!("Local Proxy: unavailable ({})", resp.status()),
        Err(_) => {
            println!("Local Proxy: not reachable at {local_status_url}");
        }
    }
    Ok(())
}

async fn cmd_down(store: &SessionStore, name: Option<String>, all: bool) -> Result<()> {
    let mut errors = Vec::new();
    let targets = if all {
        store.list_with_errors(&mut errors)?
    } else {
        vec![resolve_session(store, name)?]
    };

    if targets.is_empty() && errors.is_empty() {
        println!("No active teeup sessions to tear down.");
        return Ok(());
    }

    for session in targets {
        if let Err(err) = stop_session(store, &session).await {
            errors.push(format!("{} ({}): {err:#}", session.name, session.cloud));
            continue;
        }
        println!("Destroyed session '{}' ({}).", session.name, session.cloud);
    }

    if !errors.is_empty() {
        bail!("failed to tear down some sessions:\n  - {}", errors.join("\n  - "));
    }
    Ok(())
}

async fn stop_session(store: &SessionStore, session: &SessionRecord) -> Result<()> {
    let generation = session.metadata.get("generation");
    let lock = store.try_lock(&session.name)?;
    if lock.is_none() {
        let id = generation
            .context("session busy; stop it from its original terminal")?
            .parse()?;
        // The owner holds the OS lock through cleanup. Never signal a PID
        // from disk: it could already have been reused by another program.
        std::fs::write(store.stop_path(&session.name, id)?, [])?;
        tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                match store.load(&session.name)? {
                    None => return Ok(()),
                    Some(s) if s.metadata.get("generation") != generation => return Ok(()),
                    _ => {}
                }
                if store.try_lock(&session.name)?.is_some() {
                    if store.load(&session.name)?.is_none() {
                        return Ok(());
                    }
                    bail!("owner exited without confirming cleanup; retry down");
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .context("timed out waiting for shutdown; check status before retrying")?
    } else {
        let Some(current) = store.load(&session.name)? else {
            return Ok(());
        };
        if current.metadata.get("generation") != generation
            || current.instance_id != session.instance_id
        {
            bail!("session changed while waiting for shutdown");
        }
        if current.cloud == "local" && generation.is_none() {
            bail!(
                "legacy local session: stop the original process with Ctrl-C and verify it exited before removing its record"
            );
        }
        let provider = build_provider(&current.cloud)?;
        teardown(store, provider.as_ref(), &current).await
    }
}

fn resolve_session(store: &SessionStore, name: Option<String>) -> Result<SessionRecord> {
    if let Some(n) = name {
        return store
            .load(&n)?
            .ok_or_else(|| anyhow::anyhow!("session '{n}' not found"));
    }
    let mut list = store.list()?;
    match list.len() {
        0 => bail!("no active teeup sessions found"),
        1 => Ok(list.remove(0)),
        n => bail!("{n} active sessions exist; specify a session name or pass --all"),
    }
}

fn generate_session_name(model_id: &str) -> String {
    let short = model_id
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(10)
        .collect::<String>()
        .to_ascii_lowercase();
    let suffix: u16 = rand::thread_rng().r#gen();
    format!("{}-{:04x}", if short.is_empty() { "llm" } else { &short }, suffix)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}..", s.chars().take(max.saturating_sub(2)).collect::<String>())
    }
}
