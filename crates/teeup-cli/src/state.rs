use std::{collections::BTreeMap, fs, io::Write, path::PathBuf};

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

    /// Retain this handle throughout provisioning, serving and teardown. Never
    /// unlink lock files: replacing the inode could allow a second owner.
    pub fn try_lock(&self, name: &str) -> Result<Option<fs::File>> {
        let safe = validate_session_name(name)?;
        let path = self.root_dir.join("sessions").join(format!("{safe}.lock"));
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(file)),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(err)) => Err(err.into()),
        }
    }

    pub fn stop_path(&self, name: &str, generation: u128) -> Result<PathBuf> {
        Ok(self.workdir_for(name)?.join(format!("stop-{generation}")))
    }

    pub fn save(&self, session: &SessionRecord) -> Result<()> {
        let path = self.session_file(&session.name)?;
        let json = serde_json::to_string_pretty(session)?;
        let tmp = path.with_extension(format!("{}.tmp", rand::random::<u128>()));
        let write = || -> std::io::Result<()> {
            let mut file = fs::File::create_new(&tmp)?;
            restrict_file_permissions(&tmp);
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            fs::rename(&tmp, &path)
        };
        write()
            .inspect_err(|_| {
                let _ = fs::remove_file(&tmp);
            })
            .with_context(|| format!("failed to write session file '{}'", path.display()))
    }

    pub fn load(&self, name: &str) -> Result<Option<SessionRecord>> {
        let path = self.session_file(name)?;
        let raw = match fs::read_to_string(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            result => result.with_context(|| format!("failed to read {}", path.display()))?,
        };
        let rec: SessionRecord = serde_json::from_str(&raw)
            .with_context(|| format!("invalid session file {}", path.display()))?;
        if rec.name != validate_session_name(name)? {
            bail!("session name mismatch in {}", path.display());
        }
        Ok(Some(rec))
    }

    pub fn list(&self) -> Result<Vec<SessionRecord>> {
        let mut errors = Vec::new();
        let records = self.list_with_errors(&mut errors)?;
        if !errors.is_empty() {
            bail!("{}", errors.join("\n"));
        }
        Ok(records)
    }

    pub fn list_with_errors(&self, errors: &mut Vec<String>) -> Result<Vec<SessionRecord>> {
        let dir = self.root_dir.join("sessions");
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Some(name) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|name| validate_session_name(name).as_deref().ok() == Some(*name))
            else {
                errors.push(format!("invalid session filename {}", path.display()));
                continue;
            };
            match self.load(name) {
                Ok(Some(rec)) => out.push(rec),
                Ok(None) => (),
                Err(e) => errors.push(format!("{e:#}")),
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
