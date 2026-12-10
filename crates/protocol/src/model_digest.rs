use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

/// Result of hashing a model weight file or directory deterministically.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDigestReport {
    /// Canonical digest string formatted as `sha256:<64-hex>`.
    pub digest: String,
    pub file_count: usize,
    pub total_bytes: u64,
}

/// Computes a deterministic, streaming SHA-256 digest of a single model file (e.g. `.gguf`)
/// or a model directory (e.g. HuggingFace safetensors + config + tokenizer).
///
/// Design:
/// - Streams files in 64 KiB chunks (safe for 100+ GB model weights without excessive RAM usage).
/// - Ignores volatile VCS/cache/lock artifacts (`.git`, `.cache`, `.DS_Store`, `*.lock`).
/// - For directories: sorts relative POSIX paths lexicographically and hashes:
///   `SHA-256("teeup-model-tree-v1\0" || for each file: rel_path || "\0" || size_u64_be || file_sha256)`
/// - For a single file: hashes `"teeup-model-file-v1\0" || size_u64_be || file_sha256`.
pub fn compute_model_path_digest(path: &Path) -> io::Result<ModelDigestReport> {
    let meta = fs::metadata(path)?;
    if meta.is_file() {
        let (file_hash, size) = hash_single_file(path)?;
        let mut root = Sha256::new();
        root.update(b"teeup-model-file-v1\0");
        root.update(size.to_be_bytes());
        root.update(file_hash);
        let digest_bytes: [u8; 32] = root.finalize().into();
        return Ok(ModelDigestReport {
            digest: format!("sha256:{}", hex::encode(digest_bytes)),
            file_count: 1,
            total_bytes: size,
        });
    }

    if !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("model path '{}' is neither a file nor a directory", path.display()),
        ));
    }

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    collect_files_recursive(path, path, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("model directory '{}' contains no hashable files", path.display()),
        ));
    }

    let mut root = Sha256::new();
    root.update(b"teeup-model-tree-v1\0");
    let mut total_bytes = 0u64;

    for (rel_posix, abs_path) in &files {
        let (file_hash, size) = hash_single_file(abs_path)?;
        total_bytes = total_bytes.saturating_add(size);

        root.update(rel_posix.as_bytes());
        root.update([0u8]);
        root.update(size.to_be_bytes());
        root.update(file_hash);
    }

    let digest_bytes: [u8; 32] = root.finalize().into();
    Ok(ModelDigestReport {
        digest: format!("sha256:{}", hex::encode(digest_bytes)),
        file_count: files.len(),
        total_bytes,
    })
}

/// Reads a kernel `dm-verity` root hash file (64-char hex, with optional `sha256:` or `dm-verity:`
/// prefix) and normalizes it as `dm-verity:sha256:<64-lowercase-hex>`.
///
/// Using `dm-verity` root hashes allows instant startup verification even for 100GB+ read-only
/// model images while enforcing block-level tamper protection in the Linux kernel.
pub fn read_dm_verity_roothash_file(path: &Path) -> io::Result<String> {
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("dm-verity:sha256:")
        .or_else(|| trimmed.strip_prefix("dm-verity:"))
        .or_else(|| trimmed.strip_prefix("sha256:"))
        .unwrap_or(trimmed)
        .trim();

    let decoded = hex::decode(hex_part).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid dm-verity root hash hex in '{}': {e}", path.display()),
        )
    })?;
    if decoded.len() != 32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "dm-verity root hash must be 32 bytes (64 hex chars), got {} bytes",
                decoded.len()
            ),
        ));
    }

    Ok(format!("dm-verity:sha256:{}", hex::encode(decoded)))
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if should_ignore_entry(&name_str) {
            continue;
        }
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "refusing to hash symlink '{}' inside model directory (fail-closed against symlink bypass; resolve or copy weights into a real directory)",
                    path.display()
                ),
            ));
        }
        if file_type.is_dir() {
            collect_files_recursive(root, &path, out)?;
        } else if file_type.is_file() {
            let rel = path.strip_prefix(root).map_err(io::Error::other)?;
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_posix, path));
        }
    }
    Ok(())
}

fn should_ignore_entry(name: &str) -> bool {
    matches!(name, ".git" | ".cache" | ".DS_Store" | ".huggingface")
        || name.ends_with(".lock")
        || name.ends_with(".tmp")
}

fn hash_single_file(path: &Path) -> io::Result<([u8; 32], u64)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }

    Ok((hasher.finalize().into(), total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("teeup-test-{label}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn model_dir_digest_is_deterministic_and_detects_single_byte_tampering() {
        let dir = unique_temp_dir("model-dir");
        fs::write(dir.join("config.json"), br#"{"hidden_size": 4096}"#).unwrap();
        fs::write(dir.join("model-00001.safetensors"), b"weights-shard-1-bytes").unwrap();
        // Volatile files MUST be ignored
        fs::write(dir.join(".DS_Store"), b"ignored").unwrap();
        fs::write(dir.join("download.lock"), b"ignored").unwrap();

        let r1 = compute_model_path_digest(&dir).unwrap();
        assert_eq!(r1.file_count, 2);
        assert!(r1.digest.starts_with("sha256:"));

        let r2 = compute_model_path_digest(&dir).unwrap();
        assert_eq!(r1, r2);

        // Tamper 1 byte in model weights -> digest MUST change
        fs::write(dir.join("model-00001.safetensors"), b"weights-shard-1-byteS").unwrap();
        let r3 = compute_model_path_digest(&dir).unwrap();
        assert_ne!(r1.digest, r3.digest);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_and_normalizes_dm_verity_roothash() {
        let dir = unique_temp_dir("dm-verity");
        let p = dir.join("roothash");
        let raw_hex = "ab".repeat(32);
        fs::write(&p, format!("{raw_hex}\n")).unwrap();

        let normalized = read_dm_verity_roothash_file(&p).unwrap();
        assert_eq!(normalized, format!("dm-verity:sha256:{raw_hex}"));

        let _ = fs::remove_dir_all(&dir);
    }
}
