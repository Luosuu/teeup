use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::Value;
use tokio::process::Command;

use crate::{
    provider::{
        CloudProvider, DeploySpec, ProviderStatus, ProvisionedInstance,
        render_confidential_compose,
    },
    state::SessionRecord,
};

const PHALA_KEY_ENV_NAMES: [&str; 3] = [
    "PHALA_CLOUD_API_KEY",
    "PHALA_API_KEY",
    "PHALA_API_TOKEN",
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

    async fn up(&self, spec: &DeploySpec) -> Result<ProvisionedInstance> {
        let compose_path = spec.workdir.join("docker-compose.dstack.yml");
        let manifest = render_confidential_compose(spec, true)?;
        fs::write(&compose_path, &manifest)?;

        let cvm_name = format!("teeup-{}", spec.name);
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

            let mut cmd = Command::new("phala");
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
            parse_phala_deploy_output(&stdout, &cvm_name)
        };

        Ok(ProvisionedInstance {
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
        })
    }

    async fn status(&self, session: &SessionRecord) -> Result<ProviderStatus> {
        let mut cmd = Command::new("phala");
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
        let mut cmd = Command::new("phala");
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
        assert_eq!(got.as_deref(), Some("key456"));

        let _ = fs::remove_dir_all(&dir);
    }
}
