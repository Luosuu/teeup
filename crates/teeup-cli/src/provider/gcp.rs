use std::{collections::BTreeMap, fs};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::Value;

use crate::{
    provider::{
        CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance, render_gcp_startup_script,
        validate_cli_arg,
    },
    state::SessionRecord,
};

const GCP_FIREWALL_RULE: &str = "teeup-allow-gateway-9000";
const GCP_NETWORK_TAG: &str = "teeup-gateway";

/// Google Cloud Platform Confidential VM provider (`a3-highgpu-1g`: Intel TDX + NVIDIA H100 CC,
/// billed per-second after 1-minute minimum, ideal for ephemeral idle auto-teardown).
///
/// Also supports CPU-only Intel TDX shapes (e.g. `--gpu-type c3-standard-4`) for low-cost
/// hardware TDX ConfigFS TSM verification.
pub struct GcpProvider;

#[async_trait]
impl CloudProvider for GcpProvider {
    fn name(&self) -> &'static str {
        "gcp"
    }

    async fn provision(
        &self,
        spec: &DeploySpec,
        checkpoint: &super::Checkpoint<'_>,
    ) -> Result<ProvisionedInstance> {
        let zone = spec
            .region_or_zone
            .clone()
            .unwrap_or_else(|| "us-central1-a".to_string());
        validate_cli_arg("GCP zone", &zone)?;
        let machine_type = spec
            .gpu_type
            .clone()
            .unwrap_or_else(|| "a3-highgpu-1g".to_string());
        validate_cli_arg("GCP machine_type", &machine_type)?;
        let enable_gpu = is_gcp_gpu_machine(&machine_type);
        let provisioning_model = resolve_gcp_provisioning_model(&machine_type);
        let boot_disk_size = if enable_gpu { "100GB" } else { "30GB" };
        let (image_family, image_project) = if enable_gpu {
            (
                "ubuntu-accelerator-2404-amd64-with-nvidia-580",
                "ubuntu-os-accelerator-images",
            )
        } else {
            ("ubuntu-2404-lts-amd64", "ubuntu-os-cloud")
        };
        let instance_name = sanitize_gcp_instance_name(&spec.name);
        validate_cli_arg("GCP instance_name", &instance_name)?;

        let startup_script_path = spec.workdir.join("startup-script.sh");
        fs::write(
            &startup_script_path,
            render_gcp_startup_script(spec, enable_gpu)?,
        )?;

        let metadata_arg = format!("startup-script={}", startup_script_path.display());
        let mut create_args = vec![
            "compute".to_string(),
            "instances".to_string(),
            "create".to_string(),
            instance_name.clone(),
            format!("--zone={zone}"),
            format!("--machine-type={machine_type}"),
            format!("--image-family={image_family}"),
            format!("--image-project={image_project}"),
            "--confidential-compute-type=TDX".to_string(),
            "--maintenance-policy=TERMINATE".to_string(),
            format!("--boot-disk-size={boot_disk_size}"),
            "--metadata=block-project-ssh-keys=true,enable-oslogin=false,serial-port-enable=false"
                .to_string(),
            format!("--metadata-from-file={metadata_arg}"),
            format!("--tags={GCP_NETWORK_TAG}"),
            "--format=json".to_string(),
        ];
        if let Some(model) = &provisioning_model {
            validate_cli_arg("GCP provisioning_model", model)?;
            create_args.push(format!("--provisioning-model={model}"));
        }

        if let Ok(duration) = std::env::var("TEEUP_GCP_MAX_RUN_DURATION") {
            let seconds = crate::duration::parse_duration_secs(&duration)?;
            if seconds == 0 {
                bail!("TEEUP_GCP_MAX_RUN_DURATION must be positive");
            }
            create_args.push(format!("--max-run-duration={seconds}s"));
            create_args.push("--instance-termination-action=DELETE".into());
        }

        let mut instance = ProvisionedInstance {
            instance_id: instance_name,
            remote_gateway_url: String::new(),
            allow_mock_attestation: false,
            expected_mock_signer_b64: None,
            expected_measurement: None,
            resolved_model_digest: spec.model_digest.clone(),
            metadata: BTreeMap::from([
                ("zone".to_string(), zone),
                ("machine_type".to_string(), machine_type),
                (
                    "startup_script_path".to_string(),
                    startup_script_path.display().to_string(),
                ),
            ]),
        };
        if spec.dry_run {
            println!(
                "[dry-run] Wrote GCP startup script: {}",
                startup_script_path.display()
            );
            println!(
                "[dry-run] Would run: gcloud {} --project=<active-project> --labels=teeup-session=<unique-id>",
                create_args.join(" ")
            );
            instance.remote_gateway_url = "http://<gcp-external-ip>:9000".into();
            return Ok(instance);
        }
        tracing::warn!(
            "GCP stock Ubuntu startup-script runs after TDX boot and is not measured into MRTD/RTMR0-3; use a measured/dm-verity boot image to defend against malicious GCP project admins"
        );
        let project = active_project().await?;
        ensure_gcp_firewall_rule(&project).await?;
        let label = format!("{:032x}", rand::random::<u128>());
        create_args.push(format!("--project={project}"));
        create_args.push(format!("--labels=teeup-session={label}"));
        instance.metadata.insert("project".into(), project);
        instance.metadata.insert("owner_label".into(), label);
        // A crash or lost create response must leave enough information to
        // distinguish our VM from an unrelated instance with the same name.
        checkpoint(&instance)?;
        let output = super::provider_command("gcloud")
            .args(&create_args)
            .output()
            .await
            .context("failed to run gcloud create")?;
        if !output.status.success() {
            bail!(
                "gcloud compute instances create failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let parsed: Value = serde_json::from_str(&stdout)?;
        let vm = parsed.as_array().and_then(|a| a.first()).unwrap_or(&parsed);
        let id = numeric_id(vm).context("GCP did not return the instance ID")?;
        instance.metadata.insert("gcp_id".into(), id);
        checkpoint(&instance)?;
        let ip = extract_gcp_external_ip(&stdout)
            .context("GCP instance created without external natIP")?;
        instance.remote_gateway_url = format!("http://{ip}:9000");
        Ok(instance)
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let target = Target::from_session(session)?;
        let vm = target.describe(session).await?;
        let state = match vm {
            Some(v) => v["status"].as_str().unwrap_or("unknown").to_string(),
            None => "absent".into(),
        };
        Ok(ProviderStatus {
            state,
            detail: Some(format!("project={} zone={}", target.project, target.zone)),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        let target = Target::from_session(session)?;
        if target.describe(session).await?.is_none() {
            return Ok(());
        }
        let output = target
            .command("delete")
            .arg("--quiet")
            .output()
            .await
            .context("failed to run gcloud compute instances delete")?;
        if !output.status.success() {
            bail!(
                "gcloud delete failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
    }
}

async fn active_project() -> Result<String> {
    let project = match std::env::var("CLOUDSDK_CORE_PROJECT") {
        Ok(project) => project,
        Err(_) => {
            let out = super::provider_command("gcloud")
                .args(["config", "get-value", "project"])
                .output()
                .await?;
            if !out.status.success() {
                bail!("cannot resolve active GCP project");
            }
            String::from_utf8(out.stdout)?.trim().to_owned()
        }
    };
    validate_cli_arg("GCP project", &project)?;
    Ok(project)
}

fn numeric_id(vm: &Value) -> Option<String> {
    vm["id"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| vm["id"].as_u64())
        .map(|n| n.to_string())
}

struct Target<'a> {
    project: &'a str,
    zone: &'a str,
    name: &'a str,
}

impl<'a> Target<'a> {
    fn from_session(session: &'a SessionRecord) -> Result<Self> {
        let project = session.metadata.get("project").context(
            "unscoped GCP record: verify project and numeric gcp_id manually before cleanup",
        )?;
        let zone = session.metadata.get("zone").context("missing GCP zone")?;
        validate_cli_arg("GCP project", project)?;
        validate_cli_arg("GCP zone", zone)?;
        validate_cli_arg("GCP instance", &session.instance_id)?;
        Ok(Self {
            project,
            zone,
            name: &session.instance_id,
        })
    }

    fn command(&self, action: &str) -> tokio::process::Command {
        let mut cmd = super::provider_command("gcloud");
        cmd.args([
            "compute",
            "instances",
            action,
            self.name,
            &format!("--project={}", self.project),
            &format!("--zone={}", self.zone),
        ]);
        cmd
    }

    async fn describe(&self, session: &SessionRecord) -> Result<Option<Value>> {
        let out = self
            .command("describe")
            .arg("--format=json")
            .output()
            .await?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let resource = format!(
                "projects/{}/zones/{}/instances/{}",
                self.project, self.zone, self.name
            );
            if err.contains(&format!("'{resource}' was not found")) {
                return Ok(None);
            }
            bail!("cannot verify GCP instance identity: {err}");
        }
        let vm: Value = serde_json::from_slice(&out.stdout)?;
        let matches = if let Some(id) = session.metadata.get("gcp_id") {
            numeric_id(&vm).as_ref() == Some(id)
        } else {
            // Only a pre-create checkpoint can lack the numeric ID.
            session
                .metadata
                .get("owner_label")
                .is_some_and(|label| vm["labels"]["teeup-session"].as_str() == Some(label.as_str()))
        };
        if !matches {
            bail!(
                "GCP instance identity mismatch for {} in {}/{}; refusing to act",
                self.name,
                self.project,
                self.zone
            );
        }
        Ok(Some(vm))
    }
}

/// Sanitizes a session name into a valid RFC 1035 GCP Compute Engine instance name
/// (`^[a-z]([-a-z0-9]{0,61}[a-z0-9])?$`).
pub fn sanitize_gcp_instance_name(session_name: &str) -> String {
    let mut slug: String = session_name
        .chars()
        .map(|c| {
            let lower = c.to_ascii_lowercase();
            if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
                lower
            } else {
                '-'
            }
        })
        .collect();
    // Collapse runs of '-' and trim leading/trailing '-'.
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let trimmed = slug.trim_matches('-');
    let mut full = if trimmed.is_empty() {
        "teeup-enclave".to_string()
    } else {
        format!("teeup-{trimmed}")
    };
    if full.len() > 63 {
        full.truncate(63);
        while full.ends_with('-') {
            full.pop();
        }
    }
    full
}

/// Returns true for GCP GPU-attached machine types (e.g. `a3-highgpu-1g`, `a3-megagpu-8g`, `g2-*`),
/// and false for CPU-only TDX shapes (e.g. `c3-standard-4`).
pub fn is_gcp_gpu_machine(machine_type: &str) -> bool {
    let lower = machine_type.trim().to_ascii_lowercase();
    lower.starts_with("a3-")
        || lower.starts_with("a2-")
        || lower.starts_with("a4-")
        || lower.starts_with("g2-")
        || lower.contains("gpu")
}

/// Determines the GCP provisioning model (`SPOT` vs `STANDARD`).
/// Respects `TEEUP_GCP_PROVISIONING_MODEL`; defaults to `SPOT` for single/small A3 High GPU VMs
/// (`a3-highgpu-1g`/`2g`/`4g`), where GCP typically requires Spot or Flex-start reservations.
pub fn resolve_gcp_provisioning_model(machine_type: &str) -> Option<String> {
    if let Ok(explicit) = std::env::var("TEEUP_GCP_PROVISIONING_MODEL") {
        let trimmed = explicit.trim().to_ascii_uppercase();
        if trimmed == "STANDARD" || trimmed.is_empty() {
            return None;
        }
        return Some(trimmed);
    }
    let lower = machine_type.trim().to_ascii_lowercase();
    if lower == "a3-highgpu-1g" || lower == "a3-highgpu-2g" || lower == "a3-highgpu-4g" {
        Some("SPOT".to_string())
    } else {
        None
    }
}

async fn ensure_gcp_firewall_rule(project: &str) -> Result<()> {
    let check = super::provider_command("gcloud")
        .arg(format!("--project={project}"))
        .args([
            "compute",
            "firewall-rules",
            "describe",
            GCP_FIREWALL_RULE,
            "--format=value(name)",
        ])
        .output()
        .await
        .context(
            "failed to run `gcloud` (install Google Cloud CLI and run `gcloud auth login && gcloud config set project <PROJECT_ID>`)",
        )?;
    if check.status.success() {
        return Ok(());
    }

    let create = super::provider_command("gcloud")
        .arg(format!("--project={project}"))
        .args([
            "compute",
            "firewall-rules",
            "create",
            GCP_FIREWALL_RULE,
            "--allow=tcp:9000",
            &format!("--target-tags={GCP_NETWORK_TAG}"),
            "--description=Allow encrypted teeup-gateway traffic on port 9000",
        ])
        .output()
        .await
        .context("failed to run `gcloud compute firewall-rules create`")?;
    if !create.status.success() {
        let stderr = String::from_utf8_lossy(&create.stderr);
        if !stderr.contains("already exists") {
            bail!(
                "failed to create GCP firewall rule '{GCP_FIREWALL_RULE}': {}",
                stderr.trim()
            );
        }
    }
    Ok(())
}

/// Extracts the external IPv4 (`natIP`) from `gcloud compute instances create --format=json`.
pub fn extract_gcp_external_ip(json_str: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(json_str).ok()?;
    let instance = parsed.as_array().and_then(|a| a.first()).unwrap_or(&parsed);
    instance
        .pointer("/networkInterfaces/0/accessConfigs/0/natIP")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_gcp_external_ip_from_gcloud_json() {
        let sample = r#"[{
            "name": "teeup-test",
            "status": "RUNNING",
            "networkInterfaces": [{
                "accessConfigs": [{"natIP": "34.123.45.67"}]
            }]
        }]"#;
        assert_eq!(
            extract_gcp_external_ip(sample).as_deref(),
            Some("34.123.45.67")
        );
    }

    #[test]
    fn classifies_gcp_gpu_and_cpu_tdx_shapes() {
        assert!(is_gcp_gpu_machine("a3-highgpu-1g"));
        assert!(!is_gcp_gpu_machine("c3-standard-4"));
    }

    #[test]
    fn sanitizes_gcp_instance_names_to_rfc1035() {
        assert_eq!(sanitize_gcp_instance_name("My_GPU_Test"), "teeup-my-gpu-test");
        assert!(sanitize_gcp_instance_name(&"A".repeat(80)).len() <= 63);
    }
}
