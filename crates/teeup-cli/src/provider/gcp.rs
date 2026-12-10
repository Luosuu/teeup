use std::{collections::BTreeMap, fs};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use tokio::process::Command;

use crate::{
    provider::{
        CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance, render_cvm_cloud_init,
    },
    state::SessionRecord,
};

/// Google Cloud Platform Confidential VM provider (`a3-highgpu-1g`: Intel TDX + NVIDIA H100 CC).
/// Currently supports `--dry-run` manifest/command generation; live provisioning is gated
/// fail-closed until native Linux ConfigFS TSM (`/sys/kernel/config/tsm/report`) TDX quote
/// collection is added to `teeup-gateway` (preventing accidental billing for unverified VMs).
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
        let machine_type = spec
            .gpu_type
            .clone()
            .unwrap_or_else(|| "a3-highgpu-1g".to_string());
        let instance_name = format!("teeup-{}", spec.name);

        let cloud_init_path = spec.workdir.join("cloud-init.yaml");
        fs::write(&cloud_init_path, render_cvm_cloud_init(spec, "linux-tdx")?)?;

        if !spec.dry_run {
            bail!(
                "GCP live provisioning is fail-closed until native Linux TSM TDX quote collection is implemented in teeup-gateway (use `--cloud phala` for live Intel TDX + H100 CC, or pass `--dry-run` to inspect the generated cloud-init at {})",
                cloud_init_path.display()
            );
        }

        let metadata_arg = format!("user-data={}", cloud_init_path.display());
        println!("[dry-run] Wrote GCP cloud-init: {}", cloud_init_path.display());
        println!(
            "[dry-run] Preview command: gcloud compute instances create {instance_name} \\\n  --zone={zone} \\\n  --machine-type={machine_type} \\\n  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \\\n  --confidential-compute-type=TDX \\\n  --maintenance-policy=TERMINATE \\\n  --metadata-from-file={metadata_arg} \\\n  --tags=teeup-gateway \\\n  --format=json"
        );

        Ok(ProvisionedInstance {
            instance_id: instance_name,
            remote_gateway_url: "http://<gcp-external-ip>:9000".to_string(),
            allow_mock_attestation: false,
            expected_mock_signer_b64: None,
            expected_measurement: None,
            resolved_model_digest: spec.model_digest.clone(),
            metadata: BTreeMap::from([("zone".to_string(), zone)]),
        })
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let zone = session
            .metadata
            .get("zone")
            .map(String::as_str)
            .unwrap_or("us-central1-a");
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
        let zone = session
            .metadata
            .get("zone")
            .map(String::as_str)
            .unwrap_or("us-central1-a");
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
