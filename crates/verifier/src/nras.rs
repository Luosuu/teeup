use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use base64::{
    Engine,
    engine::general_purpose::{STANDARD as B64, URL_SAFE_NO_PAD as B64URL},
};
use p384::{
    PublicKey,
    ecdsa::{Signature, VerifyingKey, signature::Verifier},
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256, Sha384, Sha512};
use teeup_protocol::{is_loopback_url, now_unix_secs};
use tokio::sync::RwLock;

use crate::error::{Result, VerifyError};

/// Official NVIDIA Remote Attestation Service (NRAS) JWKS endpoint.
pub const DEFAULT_NVIDIA_NRAS_JWKS_URL: &str =
    "https://nras.attestation.nvidia.com/.well-known/jwks.json";

/// Expected `iss` claim on production NVIDIA NRAS tokens.
pub const DEFAULT_NVIDIA_NRAS_ISSUER: &str = "https://nras.attestation.nvidia.com";

const JWKS_CACHE_TTL: Duration = Duration::from_secs(3600);
const JWKS_REFETCH_COOLDOWN: Duration = Duration::from_secs(60);
const MAX_DIAG_SUBMODS: usize = 16;
const MAX_JWKS_BODY_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone, Deserialize)]
struct JwksDocument {
    keys: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

struct CachedJwks {
    keys_by_kid: BTreeMap<String, VerifyingKey>,
    fetched_at: Instant,
}

/// Cryptographic verifier for NVIDIA Confidential Computing NRAS EAT JWT / Detached EAT bundles.
///
/// Strictly enforces (fail-closed):
/// 1. JWS `ES384` (ECDSA P-384 + SHA-384) signature against NVIDIA's JWKS.
/// 2. Standard JWT `iss`, `exp`, `nbf` claims (with overflow-safe clock skew).
/// 3. `eat_nonce` cryptographically matches the CPU-bound `gpu_nonce` on BOTH overall and every
///    submodule JWT (prevents CPU/GPU splicing & replay).
/// 4. `x-nvidia-overall-att-result == true`.
/// 5. For Detached EAT bundles: exact 1-to-1 match and cryptographic digest binding between the
///    signed `overall_claims["submods"]` map and the outer detached submodule JWTs.
/// 6. For every GPU submodule: mandatory `secboot == true`, `dbgstat == "disabled"`,
///    `measres == "success"`, and full NVIDIA certificate-chain & RIM checks (both Claims v3.0
///    nested `*-cert-chain` objects and legacy Claims v2.0 boolean flags).
pub struct NvidiaNrasVerifier {
    jwks_url: String,
    expected_issuer: String,
    http_client: reqwest::Client,
    cache: RwLock<Option<CachedJwks>>,
    static_keys: Option<BTreeMap<String, VerifyingKey>>,
}

impl NvidiaNrasVerifier {
    pub fn new(jwks_url: String) -> Result<Self> {
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(15));
        if is_loopback_url(&jwks_url) {
            builder = builder.no_proxy();
        }
        let http_client = builder.build().map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("failed to build NRAS HTTP client: {e}"))
        })?;
        Ok(Self {
            jwks_url,
            expected_issuer: DEFAULT_NVIDIA_NRAS_ISSUER.to_string(),
            http_client,
            cache: RwLock::new(None),
            static_keys: None,
        })
    }

    /// Creates a verifier backed by a static/offline JWKS JSON document (useful for air-gapped
    /// verification or unit tests).
    pub fn from_static_jwks_json(jwks_json: &str) -> Result<Self> {
        let keys = parse_jwks_keys(jwks_json)?;
        Ok(Self {
            jwks_url: String::new(),
            expected_issuer: DEFAULT_NVIDIA_NRAS_ISSUER.to_string(),
            http_client: reqwest::Client::new(),
            cache: RwLock::new(None),
            static_keys: Some(keys),
        })
    }

    /// Verifies base64-encoded NRAS evidence (either a single compact EAT JWT or a Detached EAT
    /// JSON bundle) and returns a human-readable verified GPU summary string.
    pub async fn verify_evidence(
        &self,
        evidence_b64: &str,
        expected_gpu_nonce: &[u8; 32],
    ) -> Result<String> {
        let raw_bytes = B64.decode(evidence_b64).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid base64 GPU evidence: {e}"))
        })?;
        let raw_str = std::str::from_utf8(&raw_bytes)
            .map_err(|e| {
                VerifyError::GpuVerificationFailed(format!("GPU evidence is not UTF-8: {e}"))
            })?
            .trim();

        let now = now_unix_secs();
        let expected_nonce_hex = hex::encode(expected_gpu_nonce);

        let (overall_jwt, submod_jwts) = extract_nras_tokens(raw_str)?;

        // 1. Verify Overall NRAS JWT signature & mandatory claims
        let overall_claims = self.verify_single_jwt(&overall_jwt, now).await?;
        verify_nonce_claim(&overall_claims, &expected_nonce_hex)?;

        let overall_ok = overall_claims
            .get("x-nvidia-overall-att-result")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !overall_ok {
            tracing::warn!(overall_claims = %overall_claims, "NVIDIA NRAS overall attestation result was not true");
            let signed_keys = overall_claims.get("submods").and_then(|v| v.as_object());
            let mut diag_parts = Vec::new();
            for (gpu_id, sub_jwt) in submod_jwts
                .iter()
                .filter(|(k, _)| signed_keys.is_some_and(|m| m.contains_key(*k)))
                .take(MAX_DIAG_SUBMODS)
            {
                if let Ok(sub_claims) = self.verify_single_jwt(sub_jwt, now).await {
                    tracing::warn!(gpu = %gpu_id, sub_claims = %sub_claims, "NVIDIA NRAS GPU submodule claims");
                    let mut failing = Vec::new();
                    if let Some(obj) = sub_claims.as_object() {
                        for (k, v) in obj {
                            let is_interesting = match v {
                                Value::Bool(false) => true,
                                Value::String(s)
                                    if k == "measres"
                                        || k == "dbgstat"
                                        || k.contains("driver-version")
                                        || k.contains("vbios-version")
                                        || k.contains("warning") =>
                                {
                                    true
                                }
                                Value::Object(m) if k.contains("cert-chain") => {
                                    m.get("x-nvidia-cert-status").and_then(|s| s.as_str())
                                        != Some("valid")
                                        || m.get("x-nvidia-cert-ocsp-status")
                                            .and_then(|s| s.as_str())
                                            != Some("good")
                                }
                                _ => false,
                            };
                            if is_interesting {
                                failing.push(format!("{k}={v}"));
                            }
                        }
                    }
                    diag_parts.push(format!("{gpu_id}({})", failing.join(", ")));
                }
            }
            let detail = if diag_parts.is_empty() {
                String::new()
            } else {
                format!(": {}", diag_parts.join("; "))
            };
            return Err(VerifyError::GpuVerificationFailed(format!(
                "x-nvidia-overall-att-result is not true{detail}"
            )));
        }

        // 2. Enforce exact cryptographic binding between signed overall["submods"] and detached JWTs
        let signed_submods = overall_claims
            .get("submods")
            .and_then(|v| v.as_object());

        if submod_jwts.is_empty() {
            if let Some(sm) = signed_submods {
                if !sm.is_empty() {
                    return Err(VerifyError::GpuVerificationFailed(
                        "overall JWT declares submods but detached submodule JWTs are missing"
                            .to_string(),
                    ));
                }
            }
            let model = validate_gpu_device_claims("GPU-0", &overall_claims, &expected_nonce_hex)?;
            return Ok(format!("{model} (NRAS ES384 verified)"));
        }

        let signed_submods = signed_submods.ok_or_else(|| {
            VerifyError::GpuVerificationFailed(
                "detached EAT bundle provided but signed overall JWT is missing 'submods' digest map"
                    .to_string(),
            )
        })?;

        verify_detached_submods_binding(signed_submods, &submod_jwts)?;

        // 3. Verify every detached GPU submodule JWT
        let mut verified_models = Vec::with_capacity(submod_jwts.len());
        for (device_name, jwt) in submod_jwts {
            let claims = self.verify_single_jwt(&jwt, now).await?;
            let model = validate_gpu_device_claims(&device_name, &claims, &expected_nonce_hex)?;
            verified_models.push(format!("{device_name}:{model}"));
        }

        Ok(format!(
            "{} (NRAS ES384 verified)",
            verified_models.join(", ")
        ))
    }

    async fn verify_single_jwt(&self, token: &str, now_secs: u64) -> Result<Value> {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 3 {
            return Err(VerifyError::GpuVerificationFailed(
                "malformed JWT (expected 3 dot-separated segments)".to_string(),
            ));
        }

        let header_bytes = B64URL.decode(parts[0]).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid JWT header base64url: {e}"))
        })?;
        let header: JwtHeader = serde_json::from_slice(&header_bytes).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid JWT header JSON: {e}"))
        })?;

        // Strictly enforce ES384 (prevent alg=none or HMAC confusion attacks).
        if header.alg != "ES384" {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "unsupported NRAS JWT algorithm '{}' (strictly require ES384)",
                header.alg
            )));
        }

        let kid = header.kid.ok_or_else(|| {
            VerifyError::GpuVerificationFailed("NRAS JWT header missing 'kid'".to_string())
        })?;

        let verifying_key = self.resolve_key(&kid).await?;

        let sig_bytes = B64URL.decode(parts[2]).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid JWT signature base64url: {e}"))
        })?;
        let signature = Signature::from_slice(&sig_bytes).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid ES384 signature format: {e}"))
        })?;

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        verifying_key
            .verify(signing_input.as_bytes(), &signature)
            .map_err(|e| {
                VerifyError::GpuVerificationFailed(format!(
                    "NVIDIA NRAS ES384 signature verification failed: {e}"
                ))
            })?;

        let payload_bytes = B64URL.decode(parts[1]).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid JWT payload base64url: {e}"))
        })?;
        let claims: Value = serde_json::from_slice(&payload_bytes).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid JWT payload JSON: {e}"))
        })?;

        // Mandatory issuer check
        let iss = claims
            .get("iss")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                VerifyError::GpuVerificationFailed("NRAS JWT missing mandatory 'iss' claim".to_string())
            })?;
        if iss != self.expected_issuer {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "unexpected NRAS JWT issuer '{iss}' (expected '{}')",
                self.expected_issuer
            )));
        }

        // Standard JWT temporal checks with overflow-safe 60s clock-skew tolerance
        let exp = claims.get("exp").and_then(|v| v.as_u64()).ok_or_else(|| {
            VerifyError::GpuVerificationFailed("NRAS JWT missing mandatory 'exp' claim".to_string())
        })?;
        if now_secs > exp.saturating_add(60) {
            return Err(VerifyError::GpuVerificationFailed(
                "NRAS JWT token has expired".to_string(),
            ));
        }
        if let Some(nbf) = claims.get("nbf").and_then(|v| v.as_u64()) {
            if now_secs.saturating_add(60) < nbf {
                return Err(VerifyError::GpuVerificationFailed(
                    "NRAS JWT token is not yet valid (nbf)".to_string(),
                ));
            }
        }

        Ok(claims)
    }

    async fn resolve_key(&self, kid: &str) -> Result<VerifyingKey> {
        if let Some(static_keys) = &self.static_keys {
            return static_keys.get(kid).copied().ok_or_else(|| {
                VerifyError::GpuVerificationFailed(format!(
                    "kid '{kid}' not found in static NVIDIA JWKS"
                ))
            });
        }

        {
            let guard = self.cache.read().await;
            if let Some(cached) = guard.as_ref() {
                let age = cached.fetched_at.elapsed();
                if age < JWKS_CACHE_TTL {
                    if let Some(key) = cached.keys_by_kid.get(kid) {
                        return Ok(*key);
                    }
                    if age < JWKS_REFETCH_COOLDOWN {
                        return Err(VerifyError::GpuVerificationFailed(format!(
                            "kid '{kid}' not found in cached NVIDIA JWKS (cooldown active)"
                        )));
                    }
                }
            }
        }

        let mut resp = self
            .http_client
            .get(&self.jwks_url)
            .send()
            .await
            .map_err(|e| {
                VerifyError::GpuVerificationFailed(format!(
                    "failed to fetch NVIDIA JWKS from '{}': {e}",
                    self.jwks_url
                ))
            })?;
        if !resp.status().is_success() {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "NVIDIA JWKS endpoint returned HTTP {}",
                resp.status()
            )));
        }
        let mut body_bytes = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("failed reading NVIDIA JWKS chunk: {e}"))
        })? {
            if body_bytes.len().saturating_add(chunk.len()) > MAX_JWKS_BODY_BYTES {
                return Err(VerifyError::GpuVerificationFailed(
                    "NVIDIA JWKS response exceeds 512 KiB safety limit".to_string(),
                ));
            }
            body_bytes.extend_from_slice(&chunk);
        }
        let body = std::str::from_utf8(&body_bytes).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("NVIDIA JWKS is not UTF-8: {e}"))
        })?;

        let keys = parse_jwks_keys(body)?;
        let found = keys.get(kid).copied();
        *self.cache.write().await = Some(CachedJwks {
            keys_by_kid: keys,
            fetched_at: Instant::now(),
        });

        found.ok_or_else(|| {
            VerifyError::GpuVerificationFailed(format!(
                "kid '{kid}' not found in NVIDIA JWKS from '{}'",
                self.jwks_url
            ))
        })
    }
}

/// Verifies that the unsigned detached submodule JWT map matches the cryptographically signed
/// `overall_claims["submods"]` digest commitments (`["DIGEST", ["sha-256"|"sha-384"|"sha-512", "<digest>"]]`)
/// with exact 1-to-1 key equality (prevents dropping or substituting GPUs).
fn verify_detached_submods_binding(
    signed_submods: &serde_json::Map<String, Value>,
    detached_jwts: &BTreeMap<String, String>,
) -> Result<()> {
    if signed_submods.len() != detached_jwts.len() {
        return Err(VerifyError::GpuVerificationFailed(format!(
            "detached submodule count ({}) does not match signed overall submods count ({})",
            detached_jwts.len(),
            signed_submods.len()
        )));
    }

    for (device_name, entry) in signed_submods {
        let jwt = detached_jwts.get(device_name).ok_or_else(|| {
            VerifyError::GpuVerificationFailed(format!(
                "signed overall submod '{device_name}' missing from detached bundle"
            ))
        })?;

        let arr = entry.as_array().ok_or_else(|| {
            VerifyError::GpuVerificationFailed(format!(
                "signed submod '{device_name}' is not a DIGEST array"
            ))
        })?;
        if arr.len() != 2 || arr[0].as_str() != Some("DIGEST") {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "signed submod '{device_name}' must be [\"DIGEST\", [alg, digest]]"
            )));
        }
        let pair = arr[1].as_array().ok_or_else(|| {
            VerifyError::GpuVerificationFailed(format!(
                "signed submod '{device_name}' DIGEST pair malformed"
            ))
        })?;
        if pair.len() != 2 {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "signed submod '{device_name}' DIGEST pair must have [alg, digest]"
            )));
        }

        let alg = pair[0]
            .as_str()
            .ok_or_else(|| VerifyError::GpuVerificationFailed("submod digest alg not string".into()))?
            .to_ascii_lowercase();
        let expected_str = pair[1]
            .as_str()
            .ok_or_else(|| VerifyError::GpuVerificationFailed("submod digest value not string".into()))?;

        let actual_digest: Vec<u8> = match alg.as_str() {
            "sha-256" | "sha256" => Sha256::digest(jwt.as_bytes()).to_vec(),
            "sha-384" | "sha384" => Sha384::digest(jwt.as_bytes()).to_vec(),
            "sha-512" | "sha512" => Sha512::digest(jwt.as_bytes()).to_vec(),
            other => {
                return Err(VerifyError::GpuVerificationFailed(format!(
                    "unsupported submod digest algorithm '{other}'"
                )));
            }
        };

        let matches_hex = hex::decode(expected_str.trim_start_matches("0x"))
            .map(|b| b == actual_digest)
            .unwrap_or(false);
        let matches_b64 = B64URL
            .decode(expected_str)
            .or_else(|_| B64.decode(expected_str))
            .map(|b| b == actual_digest)
            .unwrap_or(false);

        if !matches_hex && !matches_b64 {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "detached JWT for '{device_name}' does not match signed overall submod {alg} digest"
            )));
        }
    }

    Ok(())
}

fn parse_jwks_keys(jwks_json: &str) -> Result<BTreeMap<String, VerifyingKey>> {
    let doc: JwksDocument = serde_json::from_str(jwks_json).map_err(|e| {
        VerifyError::GpuVerificationFailed(format!("invalid JWKS JSON document: {e}"))
    })?;

    let mut map = BTreeMap::new();
    for key_val in doc.keys {
        let Some(kid) = key_val.get("kid").and_then(|v| v.as_str()) else {
            continue;
        };
        let kty = key_val.get("kty").and_then(|v| v.as_str()).unwrap_or("");
        let crv = key_val.get("crv").and_then(|v| v.as_str()).unwrap_or("");
        if kty != "EC" || crv != "P-384" {
            continue;
        }
        let Some(x_b64) = key_val.get("x").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(y_b64) = key_val.get("y").and_then(|v| v.as_str()) else {
            continue;
        };

        let x = B64URL.decode(x_b64).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid P-384 JWK 'x' for kid '{kid}': {e}"))
        })?;
        let y = B64URL.decode(y_b64).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!("invalid P-384 JWK 'y' for kid '{kid}': {e}"))
        })?;
        if x.len() != 48 || y.len() != 48 {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "invalid P-384 JWK coordinate lengths for kid '{kid}': x={}, y={} (expected 48)",
                x.len(),
                y.len()
            )));
        }

        let mut sec1 = [0u8; 97];
        sec1[0] = 0x04;
        sec1[1..49].copy_from_slice(&x);
        sec1[49..97].copy_from_slice(&y);

        let pk = PublicKey::from_sec1_bytes(&sec1).map_err(|e| {
            VerifyError::GpuVerificationFailed(format!(
                "invalid P-384 EC point for kid '{kid}': {e}"
            ))
        })?;
        map.insert(kid.to_string(), VerifyingKey::from(&pk));
    }

    if map.is_empty() {
        return Err(VerifyError::GpuVerificationFailed(
            "JWKS document contains no usable EC P-384 keys".to_string(),
        ));
    }
    Ok(map)
}

fn extract_nras_tokens(raw_str: &str) -> Result<(String, BTreeMap<String, String>)> {
    if !raw_str.starts_with('[') && !raw_str.starts_with('{') {
        return Ok((raw_str.to_string(), BTreeMap::new()));
    }

    let val: Value = serde_json::from_str(raw_str).map_err(|e| {
        VerifyError::GpuVerificationFailed(format!("invalid NRAS EAT JSON bundle: {e}"))
    })?;

    let Some(arr) = val.as_array() else {
        return Err(VerifyError::GpuVerificationFailed(
            "expected NRAS detached EAT JSON array".to_string(),
        ));
    };
    if arr.len() < 2 {
        return Err(VerifyError::GpuVerificationFailed(
            "NRAS detached EAT array too short".to_string(),
        ));
    }

    if let Some(remote_gpu) = arr[1].get("REMOTE_GPU_CLAIMS").and_then(|v| v.as_array()) {
        if remote_gpu.len() >= 2 {
            return parse_detached_pair(&remote_gpu[0], &remote_gpu[1]);
        }
    }

    parse_detached_pair(&arr[0], &arr[1])
}

fn parse_detached_pair(
    head: &Value,
    submods_val: &Value,
) -> Result<(String, BTreeMap<String, String>)> {
    let overall_jwt = head
        .as_array()
        .and_then(|a| {
            if a.len() >= 2 && a[0].as_str() == Some("JWT") {
                a[1].as_str().map(|s| s.to_string())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            VerifyError::GpuVerificationFailed(
                "missing [\"JWT\", \"...\"] overall token in NRAS EAT bundle".to_string(),
            )
        })?;

    let mut submods = BTreeMap::new();
    if let Some(obj) = submods_val.as_object() {
        for (k, v) in obj {
            let jwt = v.as_str().ok_or_else(|| {
                VerifyError::GpuVerificationFailed(format!(
                    "detached submod '{k}' value is not a JWT string"
                ))
            })?;
            submods.insert(k.clone(), jwt.to_string());
        }
    }
    Ok((overall_jwt, submods))
}

fn verify_nonce_claim(claims: &Value, expected_nonce_hex: &str) -> Result<()> {
    let actual = claims
        .get("eat_nonce")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            VerifyError::GpuVerificationFailed("NRAS JWT missing mandatory 'eat_nonce' claim".to_string())
        })?;

    let norm_actual = actual.trim().trim_start_matches("0x").to_ascii_lowercase();
    if norm_actual != expected_nonce_hex {
        return Err(VerifyError::GpuVerificationFailed(format!(
            "NRAS eat_nonce mismatch: expected {expected_nonce_hex}, got {norm_actual}"
        )));
    }
    Ok(())
}

/// Strictly validates GPU security posture & NVIDIA certificate/RIM claims (fail-closed).
/// Supports both NRAS Claims v3.0 (nested `*-cert-chain` objects) and v2.0 (flat boolean flags).
fn validate_gpu_device_claims(
    device_name: &str,
    claims: &Value,
    expected_nonce_hex: &str,
) -> Result<String> {
    // 1. Nonce is MANDATORY on every submodule JWT
    verify_nonce_claim(claims, expected_nonce_hex)?;

    // 2. Core hardware security posture (all MANDATORY)
    if claims.get("secboot").and_then(|v| v.as_bool()) != Some(true) {
        return Err(VerifyError::GpuVerificationFailed(format!(
            "{device_name}: GPU secure boot (secboot) must be true"
        )));
    }

    let dbgstat = claims
        .get("dbgstat")
        .and_then(|v| v.as_str())
        .unwrap_or("missing");
    if dbgstat != "disabled" {
        return Err(VerifyError::GpuVerificationFailed(format!(
            "{device_name}: GPU debug status (dbgstat) must be 'disabled', got '{dbgstat}'"
        )));
    }

    let measres = claims
        .get("measres")
        .and_then(|v| v.as_str())
        .unwrap_or("missing");
    if measres != "success" {
        return Err(VerifyError::GpuVerificationFailed(format!(
            "{device_name}: mandatory GPU measurement result (measres) must be 'success', got '{measres}'"
        )));
    }

    // 3. Certificate chain & RIM verification (strictly require either v3.0 schema OR v2.0 schema)
    let claims_ver = claims
        .get("x-nvidia-version")
        .and_then(|v| v.as_str())
        .unwrap_or("3.0");

    if claims_ver.starts_with("2.") {
        validate_v2_cert_and_rim_claims(device_name, claims)?;
    } else {
        validate_v3_cert_and_rim_claims(device_name, claims)?;
    }

    let hwmodel = claims
        .get("hwmodel")
        .and_then(|v| v.as_str())
        .unwrap_or("NVIDIA-CC-GPU");
    Ok(hwmodel.to_string())
}

fn validate_v3_cert_and_rim_claims(device_name: &str, claims: &Value) -> Result<()> {
    for chain_field in [
        "x-nvidia-gpu-attestation-report-cert-chain",
        "x-nvidia-gpu-driver-rim-cert-chain",
        "x-nvidia-gpu-vbios-rim-cert-chain",
    ] {
        let obj = claims
            .get(chain_field)
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                VerifyError::GpuVerificationFailed(format!(
                    "{device_name}: missing mandatory NRAS v3.0 '{chain_field}' object"
                ))
            })?;

        let status = obj
            .get("x-nvidia-cert-status")
            .and_then(|v| v.as_str())
            .unwrap_or("missing");
        if status != "valid" {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "{device_name}: '{chain_field}.x-nvidia-cert-status' must be 'valid', got '{status}'"
            )));
        }

        let ocsp = obj
            .get("x-nvidia-cert-ocsp-status")
            .and_then(|v| v.as_str())
            .unwrap_or("missing");
        if ocsp != "good" {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "{device_name}: '{chain_field}.x-nvidia-cert-ocsp-status' must be 'good', got '{ocsp}'"
            )));
        }
    }

    for bool_field in [
        "x-nvidia-gpu-attestation-report-parsed",
        "x-nvidia-gpu-attestation-report-signature-verified",
        "x-nvidia-gpu-driver-rim-signature-verified",
        "x-nvidia-gpu-vbios-rim-signature-verified",
    ] {
        if claims.get(bool_field).and_then(|v| v.as_bool()) != Some(true) {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "{device_name}: mandatory NRAS v3.0 claim '{bool_field}' must be true"
            )));
        }
    }

    Ok(())
}

fn validate_v2_cert_and_rim_claims(device_name: &str, claims: &Value) -> Result<()> {
    for flag in [
        "x-nvidia-gpu-attestation-report-cert-chain-validated",
        "x-nvidia-gpu-attestation-report-parsed",
        "x-nvidia-gpu-attestation-report-signature-verified",
        "x-nvidia-gpu-driver-rim-cert-validated",
        "x-nvidia-gpu-driver-rim-signature-verified",
        "x-nvidia-gpu-vbios-rim-cert-validated",
        "x-nvidia-gpu-vbios-rim-signature-verified",
    ] {
        if claims.get(flag).and_then(|v| v.as_bool()) != Some(true) {
            return Err(VerifyError::GpuVerificationFailed(format!(
                "{device_name}: mandatory NRAS v2.0 claim '{flag}' must be true"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use p384::ecdsa::{SigningKey, signature::Signer};

    fn sign_es384_jwt(sk: &SigningKey, kid: &str, claims: &Value) -> String {
        let header = serde_json::json!({ "alg": "ES384", "typ": "JWT", "kid": kid });
        let h_b64 = B64URL.encode(serde_json::to_vec(&header).unwrap());
        let p_b64 = B64URL.encode(serde_json::to_vec(claims).unwrap());
        let input = format!("{h_b64}.{p_b64}");
        let sig: Signature = sk.sign(input.as_bytes());
        let s_b64 = B64URL.encode(sig.to_bytes());
        format!("{input}.{s_b64}")
    }

    fn make_test_jwks(sk: &SigningKey, kid: &str) -> String {
        let pk: PublicKey = sk.verifying_key().into();
        let mut jwk: Value = serde_json::from_str(&pk.to_jwk_string()).unwrap();
        jwk.as_object_mut()
            .unwrap()
            .insert("kid".to_string(), Value::String(kid.to_string()));
        serde_json::json!({ "keys": [jwk] }).to_string()
    }

    fn valid_v3_gpu_claims(now: u64, nonce_hex: &str) -> Value {
        serde_json::json!({
            "iss": DEFAULT_NVIDIA_NRAS_ISSUER,
            "x-nvidia-version": "3.0",
            "exp": now + 300,
            "nbf": now - 10,
            "eat_nonce": nonce_hex,
            "hwmodel": "GH100-A01",
            "secboot": true,
            "dbgstat": "disabled",
            "measres": "success",
            "x-nvidia-gpu-attestation-report-parsed": true,
            "x-nvidia-gpu-attestation-report-signature-verified": true,
            "x-nvidia-gpu-driver-rim-signature-verified": true,
            "x-nvidia-gpu-vbios-rim-signature-verified": true,
            "x-nvidia-gpu-attestation-report-cert-chain": {
                "x-nvidia-cert-status": "valid",
                "x-nvidia-cert-ocsp-status": "good"
            },
            "x-nvidia-gpu-driver-rim-cert-chain": {
                "x-nvidia-cert-status": "valid",
                "x-nvidia-cert-ocsp-status": "good"
            },
            "x-nvidia-gpu-vbios-rim-cert-chain": {
                "x-nvidia-cert-status": "valid",
                "x-nvidia-cert-ocsp-status": "good"
            }
        })
    }

    fn make_overall_for_submods(
        sk: &SigningKey,
        kid: &str,
        now: u64,
        nonce_hex: &str,
        submods: &[(&str, &str)],
    ) -> String {
        let mut submod_digests = serde_json::Map::new();
        for (name, jwt) in submods {
            let digest_hex = hex::encode(Sha256::digest(jwt.as_bytes()));
            submod_digests.insert(
                (*name).to_string(),
                serde_json::json!(["DIGEST", ["sha-256", digest_hex]]),
            );
        }
        sign_es384_jwt(
            sk,
            kid,
            &serde_json::json!({
                "iss": DEFAULT_NVIDIA_NRAS_ISSUER,
                "exp": now + 300,
                "nbf": now - 10,
                "eat_nonce": nonce_hex,
                "x-nvidia-overall-att-result": true,
                "submods": submod_digests
            }),
        )
    }

    #[tokio::test]
    async fn verifies_valid_nras_v3_detached_eat_bundle_and_rejects_p0_attacks() {
        let sk = SigningKey::from_bytes(&[0x42u8; 48].into()).unwrap();
        let kid = "nv-eat-kid-test-1";
        let jwks = make_test_jwks(&sk, kid);
        let verifier = NvidiaNrasVerifier::from_static_jwks_json(&jwks).unwrap();

        let gpu_nonce = [0xABu8; 32];
        let nonce_hex = hex::encode(gpu_nonce);
        let now = now_unix_secs();

        let gpu0 = sign_es384_jwt(&sk, kid, &valid_v3_gpu_claims(now, &nonce_hex));
        let overall = make_overall_for_submods(&sk, kid, now, &nonce_hex, &[("GPU-0", &gpu0)]);

        let bundle = serde_json::json!([["JWT", overall], { "GPU-0": gpu0 }]).to_string();
        let summary = verifier
            .verify_evidence(&B64.encode(bundle.as_bytes()), &gpu_nonce)
            .await
            .unwrap();
        assert!(summary.contains("GH100-A01"));

        // P0-3 Attack A: Missing v3 cert-chain claim MUST fail closed (never skip!)
        let mut missing_cert = valid_v3_gpu_claims(now, &nonce_hex);
        missing_cert
            .as_object_mut()
            .unwrap()
            .remove("x-nvidia-gpu-driver-rim-cert-chain");
        let bad_gpu0 = sign_es384_jwt(&sk, kid, &missing_cert);
        let bad_overall =
            make_overall_for_submods(&sk, kid, now, &nonce_hex, &[("GPU-0", &bad_gpu0)]);
        let bad_bundle =
            serde_json::json!([["JWT", bad_overall], { "GPU-0": bad_gpu0 }]).to_string();
        let err = verifier
            .verify_evidence(&B64.encode(bad_bundle.as_bytes()), &gpu_nonce)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("x-nvidia-gpu-driver-rim-cert-chain"), "got: {err}");

        // P0-3 Attack B: Stripping a GPU from unsigned outer submods map MUST fail
        let gpu1 = sign_es384_jwt(&sk, kid, &valid_v3_gpu_claims(now, &nonce_hex));
        let two_gpu_overall = make_overall_for_submods(
            &sk,
            kid,
            now,
            &nonce_hex,
            &[("GPU-0", &gpu0), ("GPU-1", &gpu1)],
        );
        let stripped_bundle =
            serde_json::json!([["JWT", two_gpu_overall], { "GPU-0": gpu0 }]).to_string();
        let err = verifier
            .verify_evidence(&B64.encode(stripped_bundle.as_bytes()), &gpu_nonce)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("submodule count"), "got: {err}");

        // P0-3 Attack C: Wrong GPU nonce (CPU/GPU splicing) MUST fail
        let wrong_nonce = [0xCDu8; 32];
        assert!(
            verifier
                .verify_evidence(&B64.encode(bundle.as_bytes()), &wrong_nonce)
                .await
                .is_err()
        );

        // P0-3 Attack D: Forged signature by attacker key MUST fail
        let attacker_sk = SigningKey::from_bytes(&[0x99u8; 48].into()).unwrap();
        let forged_overall =
            make_overall_for_submods(&attacker_sk, kid, now, &nonce_hex, &[("GPU-0", &gpu0)]);
        let forged_bundle =
            serde_json::json!([["JWT", forged_overall], { "GPU-0": gpu0 }]).to_string();
        let err = verifier
            .verify_evidence(&B64.encode(forged_bundle.as_bytes()), &gpu_nonce)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("signature verification failed"), "got: {err}");
    }
}
