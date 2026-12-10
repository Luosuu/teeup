use std::{collections::BTreeMap, fs, path::PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// Persisted session metadata for a provisioned teeup confidential inference instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub name: String,
    pub cloud: String,
    pub instance_id: String,
    pub model_id: String,
    pub model_digest: Option<String>,
    pub remote_gateway_url: String,
    pub local_proxy_addr: String,
    pub idle_timeout_secs: u64,
    pub created_at_unix: u64,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Manages session state files under `~/.teeup/sessions` (or a custom directory for tests).
#[derive(Debug, Clone)]
pub struct SessionStore {
    root_dir: PathBuf,
}

impl SessionStore {
    pub fn default_home() -> Result<Self> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        Self::new(home.join(".teeup"))
    }

    pub fn new(root_dir: PathBuf) -> Result<Self> {
        let sessions_dir = root_dir.join("sessions");
        let workdirs_dir = root_dir.join("workdirs");
        fs::create_dir_all(&sessions_dir)?;
        fs::create_dir_all(&workdirs_dir)?;
        restrict_dir_permissions(&root_dir);
        restrict_dir_permissions(&sessions_dir);
        restrict_dir_permissions(&workdirs_dir);
        Ok(Self { root_dir })
    }

    pub fn workdir_for(&self, name: &str) -> Result<PathBuf> {
        let safe = validate_session_name(name)?;
        let dir = self.root_dir.join("workdirs").join(safe);
        fs::create_dir_all(&dir)?;
        restrict_dir_permissions(&dir);
        Ok(dir)
    }

    fn session_file(&self, name: &str) -> Result<PathBuf> {
        let safe = validate_session_name(name)?;
        Ok(self.root_dir.join("sessions").join(format!("{safe}.json")))
    }

    pub fn save(&self, session: &SessionRecord) -> Result<()> {
        let path = self.session_file(&session.name)?;
        let json = serde_json::to_string_pretty(session)?;
        fs::write(&path, json)
            .with_context(|| format!("failed to write session file '{}'", path.display()))?;
        restrict_file_permissions(&path);
        Ok(())
    }

    pub fn load(&self, name: &str) -> Result<Option<SessionRecord>> {
        let path = self.session_file(name)?;
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read session file '{}'", path.display()))?;
        let rec: SessionRecord = serde_json::from_str(&raw)?;
        Ok(Some(rec))
    }

    pub fn list(&self) -> Result<Vec<SessionRecord>> {
        let dir = self.root_dir.join("sessions");
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path) {
                if let Ok(rec) = serde_json::from_str::<SessionRecord>(&raw) {
                    out.push(rec);
                }
            }
        }
        out.sort_by_key(|r| r.created_at_unix);
        Ok(out)
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        let safe = validate_session_name(name)?;
        let path = self.root_dir.join("sessions").join(format!("{safe}.json"));
        if path.exists() {
            fs::remove_file(&path)?;
        }
        let workdir = self.root_dir.join("workdirs").join(&safe);
        if workdir.exists() {
            let _ = fs::remove_dir_all(&workdir);
        }
        Ok(())
    }
}

/// Validates and sanitizes a session name, strictly rejecting empty or traversal-like names.
pub fn validate_session_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("session name must not be empty");
    }
    let sanitized: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();

    if !sanitized.chars().any(|c| c.is_ascii_alphanumeric()) {
        bail!("session name '{name}' must contain at least one alphanumeric character");
    }
    Ok(sanitized)
}

#[cfg(unix)]
fn restrict_dir_permissions(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
}

#[cfg(not(unix))]
fn restrict_dir_permissions(_path: &std::path::Path) {}

#[cfg(unix)]
fn restrict_file_permissions(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn restrict_file_permissions(_path: &std::path::Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_or_punctuation_only_session_names() {
        assert!(validate_session_name("").is_err());
        assert!(validate_session_name("   ").is_err());
        assert!(validate_session_name("../..").is_err());
        assert_eq!(validate_session_name("qwen3-1234").unwrap(), "qwen3-1234");
    }
}
