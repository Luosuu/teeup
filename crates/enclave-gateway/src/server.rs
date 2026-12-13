use std::{collections::BTreeMap, path::Path, sync::Arc, time::Duration};

use anyhow::{Context, bail};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Query, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;
use teeup_protocol::{
    HEADER_ENCAPPED_KEY, HEADER_PROTOCOL, PROTOCOL_VERSION,
    attestation::{AttestationBundle, compute_gpu_nonce, compute_report_data},
    crypto::{EnclaveKeypair, StreamCipher},
    framing::{
        FrameType, InnerHttpRequest, InnerResponseHead, MAX_PADDING_BLOCK,
        MAX_PLAINTEXT_CHUNK_LEN, encode_encrypted_frame,
    },
    is_hop_by_hop_header,
};
use tokio::sync::Semaphore;
use tokio_stream::wrappers::ReceiverStream;
use zeroize::Zeroizing;

use crate::attestation::AttestationProvider;

/// Matches `teeup-proxy`'s 32 MiB plaintext cap after base64 (~43 MiB) + JSON + HPKE overhead.
const MAX_ENCRYPTED_REQUEST_BYTES: usize = 48 * 1024 * 1024;
/// Limit concurrent hardware attestation calls to protect `dstack.sock`, NVML, and NRAS quotas.
const MAX_CONCURRENT_ATTESTATIONS: usize = 4;

#[derive(Clone)]
pub struct GatewayConfig {
    pub upstream_base_url: String,
    pub model_id: String,
    pub model_digest: String,
}

pub struct GatewayState {
    pub keypair: EnclaveKeypair,
    pub attestation: Arc<dyn AttestationProvider>,
    pub config: GatewayConfig,
    pub http_client: reqwest::Client,
    pub attestation_sem: Arc<Semaphore>,
}

impl GatewayState {
    pub fn new(config: GatewayConfig, attestation: Arc<dyn AttestationProvider>) -> anyhow::Result<Self> {
        let http_client = reqwest::Client::builder()
            .no_proxy()
            .read_timeout(teeup_protocol::inference_read_timeout().map_err(anyhow::Error::msg)?)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("failed to build upstream reqwest client")?;
        Ok(Self {
            keypair: EnclaveKeypair::generate(),
            attestation,
            config,
            http_client,
            attestation_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_ATTESTATIONS)),
        })
    }
}

pub fn build_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/attestation", get(get_attestation))
        .route("/v1/encrypted", post(handle_encrypted))
        .layer(DefaultBodyLimit::max(MAX_ENCRYPTED_REQUEST_BYTES))
        .with_state(state)
}

/// Resolves the cryptographic model digest bound into hardware attestation at startup:
/// 1. `--dm-verity-roothash-file`: reads kernel dm-verity root hash (instant for 100GB+ weights;
///    roothash file MUST reside inside TEE-measured read-only rootfs/initrd).
/// 2. `--model-dir`: streams SHA-256 over the mounted read-only model file/directory.
/// 3. Fallback: declared `--model-digest` (dev mode ONLY when `expected_model_digest` is NOT set).
///
/// Security invariant (P0-2): If `expected_model_digest` is set, either `--model-dir` or
/// `--dm-verity-roothash-file` MUST be supplied; self-comparing a declared string is rejected.
pub fn resolve_and_verify_model_digest(
    model_dir: Option<&Path>,
    dm_verity_roothash_file: Option<&Path>,
    declared_model_digest: &str,
    expected_model_digest: Option<&str>,
) -> anyhow::Result<String> {
    let measured = if let Some(verity_path) = dm_verity_roothash_file {
        let digest = teeup_protocol::model_digest::read_dm_verity_roothash_file(verity_path)
            .with_context(|| {
                format!(
                    "failed to read dm-verity root hash from '{}'",
                    verity_path.display()
                )
            })?;
        tracing::info!(
            source = "dm-verity",
            path = %verity_path.display(),
            digest = %digest,
            "loaded dm-verity model root hash"
        );
        digest
    } else if let Some(dir) = model_dir {
        let report = teeup_protocol::model_digest::compute_model_path_digest(dir)
            .with_context(|| format!("failed to hash model weights at '{}'", dir.display()))?;
        tracing::info!(
            source = "filesystem-sha256",
            path = %dir.display(),
            files = report.file_count,
            bytes = report.total_bytes,
            digest = %report.digest,
            "measured mounted model weights SHA-256 digest"
        );
        report.digest
    } else {
        if expected_model_digest.is_some() {
            bail!(
                "MODEL INTEGRITY CONFIG ERROR (fail-closed): --expected-model-digest requires --model-dir or --dm-verity-roothash-file so real weights are actually measured (refusing self-comparison of declared digest)"
            );
        }
        tracing::warn!(
            digest = %declared_model_digest,
            "neither --model-dir nor --dm-verity-roothash-file provided; binding declared --model-digest (dev mode only)"
        );
        declared_model_digest.to_string()
    };

    if let Some(expected) = expected_model_digest {
        if measured != expected {
            bail!(
                "MODEL INTEGRITY CHECK FAILED (fail-closed): measured digest '{}' != expected '{}'",
                measured,
                expected
            );
        }
        tracing::info!(digest = %measured, "startup model weight integrity check PASSED");
    }

    Ok(measured)
}

async fn healthz() -> impl IntoResponse {
    Json(json!({ "status": "ok", "protocol": PROTOCOL_VERSION }))
}

#[derive(Deserialize)]
struct AttestationQuery {
    nonce: String,
}

async fn get_attestation(
    State(state): State<Arc<GatewayState>>,
    Query(query): Query<AttestationQuery>,
) -> Response {
    let mut client_nonce = [0u8; 32];
    if hex::decode_to_slice(&query.nonce, &mut client_nonce).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "nonce must be 64 hex chars (32 bytes)" })),
        )
            .into_response();
    }

    let Ok(_permit) = state.attestation_sem.try_acquire() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "error": "too many concurrent attestation requests" })),
        )
            .into_response();
    };

    let pk = state.keypair.public_key_bytes();
    let report_data = compute_report_data(
        pk,
        &state.config.model_id,
        &state.config.model_digest,
        &client_nonce,
    );
    let gpu_nonce = compute_gpu_nonce(&report_data);

    let result = tokio::time::timeout(
        Duration::from_secs(40),
        state.attestation.generate_evidence(&report_data, &gpu_nonce),
    )
    .await;

    let (tee_type, cpu_evidence, gpu_evidence) = match result {
        Ok(Ok(ev)) => ev,
        Ok(Err(err)) => {
            tracing::error!(error = %err, "failed to generate hardware attestation evidence");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": "attestation generation failed" })),
            )
                .into_response();
        }
        Err(_) => {
            tracing::error!("hardware attestation generation timed out");
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(json!({ "error": "attestation generation timed out" })),
            )
                .into_response();
        }
    };

    let bundle = AttestationBundle {
        protocol_version: PROTOCOL_VERSION.to_string(),
        enclave_pubkey_b64: B64.encode(pk),
        model_id: state.config.model_id.clone(),
        model_digest: state.config.model_digest.clone(),
        client_nonce_hex: hex::encode(client_nonce),
        report_data_hex: hex::encode(report_data),
        tee_type,
        cpu_evidence,
        gpu_evidence,
    };

    Json(bundle).into_response()
}

/// Core encrypted inference endpoint.
/// PRIVACY INVARIANT: Never log decrypted paths, headers, prompts, or generated tokens.
async fn handle_encrypted(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    ciphertext_body: Bytes,
) -> Response {
    let (inner_req, stream_cipher) = match decrypt_outer_request(&state, &headers, &ciphertext_body) {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };

    let padding_block = inner_req.padding_block.min(MAX_PADDING_BLOCK);
    let req_builder = match build_upstream_request(&state, inner_req) {
        Ok(rb) => rb,
        Err(resp) => return resp,
    };

    stream_encrypted_response(req_builder, stream_cipher, padding_block)
}

fn decrypt_outer_request(
    state: &GatewayState,
    headers: &HeaderMap,
    ciphertext_body: &Bytes,
) -> Result<(InnerHttpRequest, StreamCipher), Response> {
    let proto = headers
        .get(HEADER_PROTOCOL)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if proto != PROTOCOL_VERSION {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "unsupported or missing x-teeup-protocol" })),
        )
            .into_response());
    }

    let enc_b64 = headers
        .get(HEADER_ENCAPPED_KEY)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "missing x-teeup-enc header" })),
            )
                .into_response()
        })?;

    let enc_bytes = B64.decode(enc_b64).map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid base64 in x-teeup-enc" })),
        )
            .into_response()
    })?;

    // Returning 401 on HPKE open failure lets teeup-proxy detect enclave key rotation / restart.
    let (plaintext_req, stream_cipher) = state
        .keypair
        .open_request(&enc_bytes, ciphertext_body)
        .map_err(|_| {
            (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": "decryption failed; re-attest enclave public key" })),
            )
                .into_response()
        })?;

    let inner_req: InnerHttpRequest = serde_json::from_slice(&plaintext_req).map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "malformed inner request envelope" })),
        )
            .into_response()
    })?;

    Ok((inner_req, stream_cipher))
}

fn build_upstream_request(
    state: &GatewayState,
    inner_req: InnerHttpRequest,
) -> Result<reqwest::RequestBuilder, Response> {
    if !is_allowed_openai_path(&inner_req.path_and_query) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "inner path must be under /v1/" })),
        )
            .into_response());
    }

    let method = Method::from_bytes(inner_req.method.as_bytes()).map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid inner HTTP method" })),
        )
            .into_response()
    })?;

    let mut raw_body = Zeroizing::new(B64.decode(&inner_req.body_b64).map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid inner body base64" })),
        )
            .into_response()
    })?);

    let upstream_url = format!(
        "{}{}",
        state.config.upstream_base_url.trim_end_matches('/'),
        inner_req.path_and_query
    );

    let mut req_builder = state.http_client.request(method, &upstream_url);
    for (k, v) in &inner_req.headers {
        let lower = k.to_ascii_lowercase();
        if is_hop_by_hop_header(&lower) || lower == "host" || lower == "content-length" {
            continue;
        }
        req_builder = req_builder.header(k.as_str(), v.as_str());
    }

    if !raw_body.is_empty() {
        let owned = std::mem::take(&mut *raw_body);
        req_builder = req_builder.body(owned);
    }

    Ok(req_builder)
}

fn stream_encrypted_response(
    req_builder: reqwest::RequestBuilder,
    mut stream_cipher: StreamCipher,
    padding_block: usize,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);

    tokio::spawn(async move {
        let response = tokio::select! {
            _ = tx.closed() => return,
            result = req_builder.send() => result,
        };
        let upstream_resp = match response {
            Ok(r) => r,
            Err(err) => {
                let msg = format!("upstream inference engine unreachable: {err}");
                let _ = send_frame(&tx, &mut stream_cipher, FrameType::Error, msg.as_bytes(), 0).await;
                let _ = send_frame(&tx, &mut stream_cipher, FrameType::EndOfStream, b"", 0).await;
                return;
            }
        };

        let mut resp_headers = BTreeMap::new();
        for (k, v) in upstream_resp.headers() {
            let lower = k.as_str().to_ascii_lowercase();
            if is_hop_by_hop_header(&lower) || lower == "content-length" {
                continue;
            }
            if let Ok(val_str) = v.to_str() {
                resp_headers.insert(lower, val_str.to_string());
            }
        }

        let head = InnerResponseHead {
            status: upstream_resp.status().as_u16(),
            headers: resp_headers,
            padding_enabled: padding_block > 0,
        };
        let Ok(head_json) = serde_json::to_vec(&head) else {
            return;
        };
        if !send_frame(&tx, &mut stream_cipher, FrameType::ResponseHead, &head_json, 0).await {
            return;
        }

        let mut body_stream = upstream_resp.bytes_stream();
        while let Some(item) = tokio::select! {
            _ = tx.closed() => return,
            item = body_stream.next() => item,
        } {
            match item {
                Ok(chunk) if chunk.is_empty() => continue,
                Ok(chunk) => {
                    // Split oversized upstream chunks so no single frame exceeds MAX_FRAME_LEN.
                    for slice in chunk.chunks(MAX_PLAINTEXT_CHUNK_LEN) {
                        if !send_frame(
                            &tx,
                            &mut stream_cipher,
                            FrameType::DataChunk,
                            slice,
                            padding_block,
                        )
                        .await
                        {
                            return;
                        }
                    }
                }
                Err(err) => {
                    let msg = format!("upstream stream error: {err}");
                    let _ =
                        send_frame(&tx, &mut stream_cipher, FrameType::Error, msg.as_bytes(), 0)
                            .await;
                    break;
                }
            }
        }

        let _ = send_frame(&tx, &mut stream_cipher, FrameType::EndOfStream, b"", 0).await;
    });

    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    response.headers_mut().insert(
        HEADER_PROTOCOL,
        HeaderValue::from_static(PROTOCOL_VERSION),
    );
    response
}

async fn send_frame(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    cipher: &mut StreamCipher,
    frame_type: FrameType,
    payload: &[u8],
    padding_block: usize,
) -> bool {
    match encode_encrypted_frame(cipher, frame_type, payload, padding_block) {
        Ok(frame) => tx.send(Ok(Bytes::from(frame))).await.is_ok(),
        Err(_) => false,
    }
}

/// Strictly confines inner proxy forwarding to OpenAI `/v1` API paths (prevents accessing
/// vLLM internal admin/metrics endpoints such as `/metrics` or `/sleep`, including percent-encoded
/// traversal like `/v1/%2e%2e/metrics` or backslash separators).
fn is_allowed_openai_path(path_and_query: &str) -> bool {
    if path_and_query.chars().any(|c| c.is_control() || c == '\\') {
        return false;
    }
    let path = path_and_query.split('?').next().unwrap_or("");
    if !(path == "/v1" || path.starts_with("/v1/")) {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
        return false;
    }
    !path.split('/').any(|seg| seg == "..")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_v1_path_allowlist_and_blocks_traversal() {
        assert!(is_allowed_openai_path("/v1/chat/completions"));
        assert!(is_allowed_openai_path("/v1/models?foo=bar"));
        assert!(is_allowed_openai_path("/v1"));
        assert!(!is_allowed_openai_path("/metrics"));
        assert!(!is_allowed_openai_path("/v1/../metrics"));
        assert!(!is_allowed_openai_path("/v1/%2e%2e/metrics"));
        assert!(!is_allowed_openai_path("/v1/%2E%2E/metrics"));
        assert!(!is_allowed_openai_path("/v1\\..\\metrics"));
        assert!(!is_allowed_openai_path("//evil.com/v1"));
        assert!(!is_allowed_openai_path("/v1/chat\r\n"));
    }

    #[test]
    fn refuses_expected_model_digest_self_comparison_without_real_source() {
        let err = resolve_and_verify_model_digest(
            None,
            None,
            "sha256:fake",
            Some("sha256:fake"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("MODEL INTEGRITY CONFIG ERROR"), "got: {err}");
    }
}
