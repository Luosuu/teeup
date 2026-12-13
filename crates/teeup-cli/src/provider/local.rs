use std::{collections::BTreeMap, sync::Arc};

use anyhow::Result;
use async_trait::async_trait;
use teeup_gateway::{
    attestation::MockAttestationProvider,
    mock_llm::mock_llm_router,
    server::{GatewayConfig, GatewayState, build_router, resolve_and_verify_model_digest},
};
use tokio::{
    net::TcpListener,
    sync::{Mutex, oneshot},
};

use crate::{
    provider::{CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance},
    state::SessionRecord,
};

/// Zero-dependency local in-process provider for instant testing and local Ollama/vLLM wrapping.
/// Spins up `teeup-gateway` (and optionally the built-in mock OpenAI SSE server) inside the CLI
/// process and tears them down cleanly on `down()` or idle timeout.
#[derive(Default)]
pub struct LocalProvider {
    shutdown_handles: Mutex<BTreeMap<String, Vec<oneshot::Sender<()>>>>,
}

impl LocalProvider {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl CloudProvider for LocalProvider {
    fn name(&self) -> &'static str {
        "local"
    }

    async fn provision(
        &self,
        spec: &DeploySpec,
        _checkpoint: &super::Checkpoint<'_>,
    ) -> Result<ProvisionedInstance> {
        let mut shutdowns = Vec::new();

        let upstream_base_url = if let Some(upstream) = &spec.local_upstream {
            upstream.clone()
        } else {
            let llm_listener = TcpListener::bind("127.0.0.1:0").await?;
            let llm_addr = llm_listener.local_addr()?;
            let model_id = spec.model_id.clone();
            let (tx, rx) = oneshot::channel::<()>();
            tokio::spawn(async move {
                let _ = axum::serve(llm_listener, mock_llm_router(model_id))
                    .with_graceful_shutdown(async move {
                        let _ = rx.await;
                    })
                    .await;
            });
            shutdowns.push(tx);
            format!("http://{llm_addr}")
        };

        let declared = spec
            .model_digest
            .as_deref()
            .unwrap_or("sha256:local-dev-weights");
        let model_dir = spec.model_dir.clone();
        let expected_digest = spec.model_digest.clone();
        let declared_owned = declared.to_string();
        let resolved_digest = tokio::task::spawn_blocking(move || {
            resolve_and_verify_model_digest(
                model_dir.as_deref(),
                None,
                &declared_owned,
                expected_digest.as_deref(),
            )
        })
        .await??;

        let measurement = format!("teeup-local-mock:{}", spec.name);
        let mock_att = MockAttestationProvider::new(
            measurement.clone(),
            true,
            "Local-Mock-H100-80GB".to_string(),
            "on".to_string(),
        );
        let signer_pubkey = mock_att.signer_pubkey_b64();

        let gw_state = Arc::new(GatewayState::new(
            GatewayConfig {
                upstream_base_url,
                model_id: spec.model_id.clone(),
                model_digest: resolved_digest.clone(),
            },
            Arc::new(mock_att),
        )?);

        let gw_listener = TcpListener::bind("127.0.0.1:0").await?;
        let gw_addr = gw_listener.local_addr()?;
        let (gw_tx, gw_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(gw_listener, build_router(gw_state))
                .with_graceful_shutdown(async move {
                    let _ = gw_rx.await;
                })
                .await;
        });
        shutdowns.push(gw_tx);

        let instance_id = format!("local-{}", gw_addr.port());
        self.shutdown_handles
            .lock()
            .await
            .insert(instance_id.clone(), shutdowns);

        Ok(ProvisionedInstance {
            instance_id,
            remote_gateway_url: format!("http://{gw_addr}"),
            allow_mock_attestation: true,
            expected_mock_signer_b64: Some(signer_pubkey),
            expected_measurement: Some(measurement),
            resolved_model_digest: Some(resolved_digest),
            metadata: BTreeMap::from([
                ("pid".into(), std::process::id().to_string()),
                (
                    "engine".into(),
                    if spec.local_upstream.is_some() {
                        "external local upstream"
                    } else {
                        "built-in mock echo"
                    }
                    .into(),
                ),
            ]),
        })
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let active = self
            .shutdown_handles
            .lock()
            .await
            .contains_key(&session.instance_id);
        let detail = if active {
            session.remote_gateway_url.clone()
        } else {
            let pid = session
                .metadata
                .get("pid")
                .map(String::as_str)
                .unwrap_or("unknown");
            format!("in-process local session (owner pid={pid}; stop via Ctrl-C in its terminal)")
        };
        Ok(ProviderStatus {
            state: if active { "running" } else { "external-or-stopped" }.to_string(),
            detail: Some(detail),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        if let Some(handles) = self.shutdown_handles.lock().await.remove(&session.instance_id) {
            for tx in handles {
                let _ = tx.send(());
            }
        }
        Ok(())
    }
}
