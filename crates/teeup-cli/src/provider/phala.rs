use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::Value;
use tokio::process::Command;

use crate::{
    provider::{
        CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance,
        render_confidential_compose, validate_cli_arg,
    },
    state::SessionRecord,
};

const PHALA_KEY_ENV_NAMES: [&str; 3] = [
    "PHALA_CLOUD_API_KEY",
    "PHALA_API_TOKEN",
    "PHALA_API_KEY",
];

/// Phala Cloud (`dstack` Intel TDX + NVIDIA H100/H200 CC) provider.
/// Uses the official `phala` CLI authenticated via `PHALA_CLOUD_API_KEY`, `PHALA_API_KEY`,
/// or `PHALA_API_TOKEN` (auto-loaded from environment or local `.env` file).
pub struct PhalaProvider;

#[async_trait]
impl CloudProvider for PhalaProvider {
    fn name(&self) -> &'static str {
        "phala"
    }

    async fn provision(
        &self,
        spec: &DeploySpec,
        checkpoint: &super::Checkpoint<'_>,
    ) -> Result<ProvisionedInstance> {
        let compose_path = spec.workdir.join("docker-compose.dstack.yml");
        let manifest = render_confidential_compose(spec, true)?;
        fs::write(&compose_path, &manifest)?;

        let cvm_name = format!("teeup-{}", spec.name);
        validate_cli_arg("Phala cvm_name", &cvm_name)?;
        if let Some(t) = &spec.gpu_type {
            validate_cli_arg("Phala instance_type", t)?;
        }
        if let Some(r) = &spec.region_or_zone {
            validate_cli_arg("Phala region", r)?;
        }
        let instance = |instance_id, remote_gateway_url| ProvisionedInstance {
            instance_id,
            remote_gateway_url,
            allow_mock_attestation: false,
            expected_mock_signer_b64: None,
            expected_measurement: None,
            resolved_model_digest: spec.model_digest.clone(),
            metadata: BTreeMap::from([(
                "compose_path".to_string(),
                compose_path.display().to_string(),
            )]),
        };
        let (instance_id, remote_gateway_url) = if spec.dry_run {
            println!("[dry-run] Wrote dstack compose file: {}", compose_path.display());
            let mut preview = format!(
                "phala deploy -c {} -n {cvm_name} --no-public-logs --wait --json",
                compose_path.display()
            );
            if let Some(t) = &spec.gpu_type {
                preview.push_str(&format!(" -t {t}"));
            }
            if let Some(r) = &spec.region_or_zone {
                preview.push_str(&format!(" -r {r}"));
            }
            println!("[dry-run] Would run: {preview}");
            (
                cvm_name.clone(),
                format!("https://{cvm_name}-9000.dstack-prod.phala.network"),
            )
        } else {
            let api_key = resolve_phala_api_key().ok_or_else(|| {
                anyhow::anyhow!(
                    "Phala Cloud API key not found (set PHALA_CLOUD_API_KEY or PHALA_API_KEY in env or .env, or pass --dry-run)"
                )
            })?;

            let mut cmd = super::provider_command("phala");
            apply_phala_auth_env(&mut cmd, &api_key);
            cmd.args(["deploy", "-c"])
                .arg(&compose_path)
                .args(["-n", &cvm_name, "--no-public-logs", "--wait", "--json"]);
            if let Some(t) = &spec.gpu_type {
                cmd.args(["-t", t]);
            }
            if let Some(r) = &spec.region_or_zone {
                cmd.args(["-r", r]);
            }
            let output = cmd
                .output()
                .await
                .context(
                    "failed to run `phala deploy` (install Phala Cloud CLI via `npm i -g phala`)",
                )?;

            if !output.status.success() {
                bail!(
                    "phala deploy failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                );
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            let (id, fallback_url) = parse_phala_deploy_output(&stdout, &cvm_name);
            validate_cli_arg("Phala instance_id", &id)?;
            checkpoint(&instance(id.clone(), fallback_url.clone()))?;
            let resolved_url = fetch_phala_cvm_endpoint(&api_key, &id)
                .await
                .unwrap_or(fallback_url);
            (id, resolved_url)
        };

        Ok(instance(instance_id, remote_gateway_url))
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        validate_cli_arg("Phala instance_id", &session.instance_id)?;
        let mut cmd = super::provider_command("phala");
        if let Some(key) = resolve_phala_api_key() {
            apply_phala_auth_env(&mut cmd, &key);
        }
        let output = cmd
            .args(["cvms", "get", &session.instance_id, "--json"])
            .output()
            .await
            .context("failed to run `phala cvms get`")?;
        if !output.status.success() {
            return Ok(ProviderStatus {
                state: "unknown".to_string(),
                detail: Some(String::from_utf8_lossy(&output.stderr).trim().to_string()),
            });
        }
        let body = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let state = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| v.get("status").and_then(|s| s.as_str()).map(String::from))
            .unwrap_or_else(|| "running".to_string());
        Ok(ProviderStatus {
            state,
            detail: Some(session.remote_gateway_url.clone()),
        })
    }

    async fn down(&self, session: &SessionRecord) -> Result<()> {
        validate_cli_arg("Phala instance_id", &session.instance_id)?;
        let mut cmd = super::provider_command("phala");
        if let Some(key) = resolve_phala_api_key() {
            apply_phala_auth_env(&mut cmd, &key);
        }
        let output = cmd
            .args(["cvms", "delete", &session.instance_id, "--force"])
            .output()
            .await
            .context("failed to run `phala cvms delete`")?;
        if !output.status.success() {
            bail!(
                "phala cvms delete failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Ok(())
    }
}

fn apply_phala_auth_env(cmd: &mut Command, api_key: &str) {
    cmd.env("PHALA_CLOUD_API_KEY", api_key)
        .env("PHALA_API_KEY", api_key);
}

/// Resolves a Phala Cloud API key from process environment first, falling back to `./.env`.
/// Never logs or prints the key value.
fn resolve_phala_api_key() -> Option<String> {
    for name in PHALA_KEY_ENV_NAMES {
        if let Ok(val) = std::env::var(name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    read_key_from_dotenv(Path::new(".env"), &PHALA_KEY_ENV_NAMES)
}

fn read_key_from_dotenv(path: &Path, keys: &[&str]) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let mut found = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if !v.is_empty() {
            found.insert(k.to_string(), v);
        }
    }
    for want in keys {
        if let Some(val) = found.get(*want) {
            return Some(val.clone());
        }
    }
    None
}

async fn fetch_phala_cvm_endpoint(api_key: &str, cvm_id: &str) -> Option<String> {
    let mut cmd = super::provider_command("phala");
    apply_phala_auth_env(&mut cmd, api_key);
    let output = cmd
        .args(["cvms", "get", cvm_id, "--json"])
        .output()
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let body = String::from_utf8_lossy(&output.stdout);
    extract_phala_cvm_endpoint(&body)
}

fn extract_phala_cvm_endpoint(json_str: &str) -> Option<String> {
    let v: Value = serde_json::from_str(json_str).ok()?;
    if let Some(endpoints) = v.get("endpoints").and_then(|e| e.as_array()) {
        for ep in endpoints {
            if let Some(app_url) = ep.get("app").and_then(|s| s.as_str()) {
                if app_url.contains("-9000.") {
                    return Some(app_url.to_string());
                }
            }
        }
        if let Some(first) = endpoints
            .first()
            .and_then(|ep| ep.get("app"))
            .and_then(|s| s.as_str())
        {
            return Some(first.to_string());
        }
    }
    let app_id = v.get("app_id").and_then(|s| s.as_str())?;
    let base_domain = v
        .get("gateway")
        .and_then(|g| g.get("base_domain"))
        .and_then(|s| s.as_str())?;
    Some(format!("https://{app_id}-9000.{base_domain}"))
}

fn parse_phala_deploy_output(stdout: &str, fallback_name: &str) -> (String, String) {
    if let Ok(v) = serde_json::from_str::<Value>(stdout) {
        let id = v
            .get("app_id")
            .or_else(|| v.get("vm_uuid"))
            .or_else(|| v.get("id"))
            .and_then(|s| s.as_str())
            .unwrap_or(fallback_name)
            .to_string();
        let url = v
            .get("endpoint")
            .or_else(|| v.get("url"))
            .and_then(|s| s.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("https://{id}-9000.dstack-prod.phala.network"));
        return (id, url);
    }
    (
        fallback_name.to_string(),
        format!("https://{fallback_name}-9000.dstack-prod.phala.network"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dotenv_key_with_priority_order() {
        let dir = std::env::temp_dir().join(format!("teeup-dotenv-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join(".env");
        fs::write(&p, "# comment\nPHALA_API_TOKEN=\"tok123\"\nPHALA_API_KEY='key456'\n").unwrap();

        let got = read_key_from_dotenv(&p, &PHALA_KEY_ENV_NAMES);
        assert_eq!(got.as_deref(), Some("tok123"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extracts_live_phala_endpoint_from_cvms_get_json() {
        let sample = r#"{
            "app_id": "8be2a7aace2931eb91db9f99aecf9acb4b9689b4",
            "gateway": {"base_domain": "dstack-pha1-prod5.phala.network"},
            "endpoints": [
                {"app": "https://8be2a7aace2931eb91db9f99aecf9acb4b9689b4-9000.dstack-pha1-prod5.phala.network"}
            ]
        }"#;
        assert_eq!(
            extract_phala_cvm_endpoint(sample).as_deref(),
            Some("https://8be2a7aace2931eb91db9f99aecf9acb4b9689b4-9000.dstack-pha1-prod5.phala.network")
        );
    }
}
