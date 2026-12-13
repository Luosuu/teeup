use std::{collections::BTreeMap, fs};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;

use crate::{
    provider::{
        CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance,
        render_confidential_compose,
    },
    state::SessionRecord,
};

/// Local or remote Docker Compose provider (`docker compose up -d` / `down -v`).
pub struct DockerProvider;

#[async_trait]
impl CloudProvider for DockerProvider {
    fn name(&self) -> &'static str {
        "docker"
    }

    async fn provision(
        &self,
        spec: &DeploySpec,
        checkpoint: &super::Checkpoint<'_>,
    ) -> Result<ProvisionedInstance> {
        let compose_path = spec.workdir.join("docker-compose.yml");
        let manifest = render_confidential_compose(spec, false)?;
        fs::write(&compose_path, &manifest)?;

        // Partial startup can require a compose down. Keep the project
        // distinct from previously created stacks with the same session name.
        let project = format!(
            "teeup-{}-{:016x}",
            spec.name.to_ascii_lowercase(),
            rand::random::<u64>()
        );
        let instance = ProvisionedInstance {
            instance_id: project.clone(),
            remote_gateway_url: "http://127.0.0.1:9000".to_string(),
            allow_mock_attestation: true,
            expected_mock_signer_b64: None,
            expected_measurement: None,
            resolved_model_digest: spec.model_digest.clone(),
            metadata: BTreeMap::from([(
                "compose_path".to_string(),
                compose_path.display().to_string(),
            )]),
        };
        if spec.dry_run {
            println!("[dry-run] Wrote {}", compose_path.display());
            println!(
                "[dry-run] Would run: docker compose -p {project} -f {} up -d",
                compose_path.display()
            );
        } else {
            checkpoint(&instance)?;
            let output = super::provider_command("docker")
                .args(["compose", "-p", &project, "-f"])
                .arg(&compose_path)
                .args(["up", "-d"])
                .output()
                .await
                .context("failed to execute `docker compose` (is Docker installed?)")?;

            if !output.status.success() {
                bail!(
                    "docker compose up failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                );
            }
        }

        Ok(instance)
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let output = super::provider_command("docker")
            .args([
                "compose",
                "-p",
                &session.instance_id,
                "ps",
                "--format",
                "json",
            ])
            .output()
            .await
            .context("failed to query docker compose status")?;
        let state = if output.status.success() && !output.stdout.is_empty() {
            "running"
        } else {
            "stopped"
        };
        Ok(ProviderStatus {
            state: state.to_string(),
            detail: Some(String::from_utf8_lossy(&output.stdout).trim().to_string()),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        let mut cmd = super::provider_command("docker");
        cmd.args(["compose", "-p", &session.instance_id]);
        if let Some(path) = session.metadata.get("compose_path") {
            cmd.arg("-f").arg(path);
        }
        let output = cmd
            .args(["down", "-v"])
            .output()
            .await
            .context("failed to run docker compose down")?;
        if !output.status.success() {
            bail!(
                "docker compose down failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
    }
}
