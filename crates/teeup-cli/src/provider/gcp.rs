use std::{collections::BTreeMap, fs};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::Value;
use tokio::process::Command;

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

    async fn up(&self, spec: &DeploySpec) -> Result<ProvisionedInstance> {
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

        let remote_gateway_url = if spec.dry_run {
            println!(
                "[dry-run] Wrote GCP startup script: {}",
                startup_script_path.display()
            );
            println!("[dry-run] Would run: gcloud {}", create_args.join(" "));
            "http://<gcp-external-ip>:9000".to_string()
        } else {
            tracing::warn!(
                "GCP stock Ubuntu startup-script runs after TDX boot and is not measured into MRTD/RTMR0-3; use a measured/dm-verity boot image (e.g. Confidential Space) to defend against malicious GCP project admins"
            );
            ensure_gcp_firewall_rule().await?;

            let output = Command::new("gcloud")
                .args(&create_args)
                .output()
                .await
                .context(
                    "failed to run `gcloud compute instances create` (install Google Cloud CLI and run `gcloud auth login && gcloud config set project <PROJECT_ID>`)",
                )?;

            if !output.status.success() {
                bail!(
                    "gcloud compute instances create failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                );
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            let Some(external_ip) = extract_gcp_external_ip(&stdout) else {
                // Best-effort cleanup so a created H100 VM is never leaked if natIP is missing.
                let _ = Command::new("gcloud")
                    .args([
                        "compute",
                        "instances",
                        "delete",
                        &instance_name,
                        &format!("--zone={zone}"),
                        "--quiet",
                    ])
                    .output()
                    .await;
                bail!(
                    "GCP instance '{instance_name}' created without external natIP; deleted instance to prevent billing leak"
                );
            };
            format!("http://{external_ip}:9000")
        };

        Ok(ProvisionedInstance {
            instance_id: instance_name,
            remote_gateway_url,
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
        })
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        validate_cli_arg("GCP instance_id", &session.instance_id)?;
        let zone = session
            .metadata
            .get("zone")
            .map(String::as_str)
            .unwrap_or("us-central1-a");
        validate_cli_arg("GCP zone", zone)?;
        let output = Command::new("gcloud")
            .args([
                "compute",
                "instances",
                "describe",
                &session.instance_id,
                &format!("--zone={zone}"),
                "--format=value(status)",
            ])
            .output()
            .await
            .context("failed to run `gcloud compute instances describe`")?;
        let state = if output.status.success() {
            String::from_utf8_lossy(&output.stdout).trim().to_string()
        } else {
            "unknown".to_string()
        };
        Ok(ProviderStatus {
            state,
            detail: Some(format!("zone={zone}")),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        validate_cli_arg("GCP instance_id", &session.instance_id)?;
        let zone = session
            .metadata
            .get("zone")
            .map(String::as_str)
            .unwrap_or("us-central1-a");
        validate_cli_arg("GCP zone", zone)?;
        let output = Command::new("gcloud")
            .args([
                "compute",
                "instances",
                "delete",
                &session.instance_id,
                &format!("--zone={zone}"),
                "--quiet",
            ])
            .output()
            .await
            .context("failed to run `gcloud compute instances delete`")?;
        if !output.status.success() {
            bail!(
                "gcloud delete failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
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

async fn ensure_gcp_firewall_rule() -> Result<()> {
    let check = Command::new("gcloud")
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

    let create = Command::new("gcloud")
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
