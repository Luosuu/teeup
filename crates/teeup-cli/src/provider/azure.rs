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

/// Microsoft Azure Confidential GPU VM provider (`Standard_NCC40ads_H100_v5`: AMD SEV-SNP + H100 CC).
/// Currently supports `--dry-run` manifest/command generation; live provisioning is gated
/// fail-closed until AMD SEV-SNP quote collection & ARK/ASK/VCEK verification are implemented
/// (preventing accidental billing for unverified VMs).
pub struct AzureProvider;

#[async_trait]
impl CloudProvider for AzureProvider {
    fn name(&self) -> &'static str {
        "azure"
    }

    async fn provision(
        &self,
        spec: &DeploySpec,
        _checkpoint: &super::Checkpoint<'_>,
    ) -> Result<ProvisionedInstance> {
        let resource_group = spec
            .region_or_zone
            .clone()
            .unwrap_or_else(|| "teeup-rg".to_string());
        let vm_size = spec
            .gpu_type
            .clone()
            .unwrap_or_else(|| "Standard_NCC40ads_H100_v5".to_string());
        let vm_name = format!("teeup-{}", spec.name);

        let cloud_init_path = spec.workdir.join("cloud-init.yaml");
        fs::write(&cloud_init_path, render_cvm_cloud_init(spec, "amd-sev-snp")?)?;

        if !spec.dry_run {
            bail!(
                "Azure live provisioning is fail-closed until AMD SEV-SNP quote collection & VCEK verification are implemented (use `--cloud phala` for live Intel TDX + H100 CC, or pass `--dry-run` to inspect the generated cloud-init at {})",
                cloud_init_path.display()
            );
        }

        println!("[dry-run] Wrote Azure cloud-init: {}", cloud_init_path.display());
        println!(
            "[dry-run] Preview command: az vm create -g {resource_group} -n {vm_name} \\\n  --image Canonical:ubuntu-24_04-lts:cvm:latest \\\n  --size {vm_size} \\\n  --security-type ConfidentialVM \\\n  --os-disk-security-encryption-type VMGuestStateOnly \\\n  --enable-vtpm true --enable-secure-boot true \\\n  --custom-data {} \\\n  --output json",
            cloud_init_path.display()
        );

        Ok(ProvisionedInstance {
            instance_id: vm_name,
            remote_gateway_url: "http://<azure-public-ip>:9000".to_string(),
            allow_mock_attestation: false,
            expected_mock_signer_b64: None,
            expected_measurement: None,
            resolved_model_digest: spec.model_digest.clone(),
            metadata: BTreeMap::from([("resource_group".to_string(), resource_group)]),
        })
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let rg = session
            .metadata
            .get("resource_group")
            .map(String::as_str)
            .unwrap_or("teeup-rg");
        let output = Command::new("az")
            .args([
                "vm",
                "get-instance-view",
                "-g",
                rg,
                "-n",
                &session.instance_id,
                "--query",
                "instanceView.statuses[1].displayStatus",
                "-o",
                "tsv",
            ])
            .output()
            .await
            .context("failed to run `az vm get-instance-view`")?;
        let state = if output.status.success() {
            String::from_utf8_lossy(&output.stdout).trim().to_string()
        } else {
            "unknown".to_string()
        };
        Ok(ProviderStatus {
            state,
            detail: Some(format!("resource_group={rg}")),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        let rg = session
            .metadata
            .get("resource_group")
            .map(String::as_str)
            .unwrap_or("teeup-rg");
        let output = Command::new("az")
            .args(["vm", "delete", "-g", rg, "-n", &session.instance_id, "--yes"])
            .output()
            .await
            .context("failed to run `az vm delete`")?;
        if !output.status.success() {
            bail!(
                "az vm delete failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
    }
}
