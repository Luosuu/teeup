use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use rand::{RngCore, rngs::OsRng};
use teeup_protocol::{
    HEADER_ENCAPPED_KEY, HEADER_PROTOCOL, PROTOCOL_VERSION,
    attestation::AttestationBundle,
    crypto::seal_request,
    framing::{DecodedFrame, InnerHttpRequest, InnerResponseHead, StreamFrameDecoder},
    is_loopback_url,
};
use teeup_verifier::{
    AttestationVerifier, ProductionHardwareVerifier, VerificationPolicy, VerifiedEnclave,
};
use tokio::sync::{Mutex, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use zeroize::Zeroizing;

const ATTESTATION_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_ATTESTATION_BODY_BYTES: usize = 1024 * 1024;

pub struct AttestedClientConfig {
    pub remote_gateway_url: String,
    pub policy: VerificationPolicy,
    pub padding_block: usize,
    pub reverify_interval_secs: u64,
    /// Optional custom Intel PCCS / PCS URL for TDX DCAP collateral.
    pub pccs_url: Option<String>,
    /// Optional custom NVIDIA NRAS JWKS URL for GPU CC verification.
    pub nras_jwks_url: Option<String>,
    /// Allow Intel TDX TCB statuses beyond `UpToDate` / `SWHardeningNeeded`.
    pub allow_tcb_out_of_date: bool,
}

pub struct AttestedClient {
    remote_gateway_url: String,
    verifier: AttestationVerifier<ProductionHardwareVerifier>,
    http_client: reqwest::Client,
    pinned: RwLock<Option<(VerifiedEnclave, Instant)>>,
    reverify_lock: Mutex<()>,
    padding_block: usize,
    reverify_interval_secs: u64,
    started_at: Instant,
    last_activity_ms: Arc<AtomicU64>,
    in_flight_requests: Arc<AtomicUsize>,
}

struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
    last_activity_ms: Arc<AtomicU64>,
    started_at: Instant,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        self.last_activity_ms.store(elapsed_ms, Ordering::Release);
        self.in_flight.fetch_sub(1, Ordering::Release);
    }
}

impl AttestedClient {
    pub fn new(config: AttestedClientConfig) -> Result<Self> {
        let mut builder = reqwest::Client::builder()
            .read_timeout(teeup_protocol::inference_read_timeout().map_err(anyhow::Error::msg)?)
            .connect_timeout(Duration::from_secs(10));
        if is_loopback_url(&config.remote_gateway_url) {
            builder = builder.no_proxy();
        }
        let http_client = builder
            .build()
            .context("failed to build teeup-proxy HTTP client")?;
        let hw_verifier = ProductionHardwareVerifier::with_urls(
            config.pccs_url,
            config.nras_jwks_url,
            config.allow_tcb_out_of_date,
        )
        .context("failed to initialize hardware attestation verifier")?;

        Ok(Self {
            remote_gateway_url: config.remote_gateway_url.trim_end_matches('/').to_string(),
            verifier: AttestationVerifier::with_hardware_verifier(config.policy, hw_verifier),
            http_client,
            pinned: RwLock::new(None),
            reverify_lock: Mutex::new(()),
            padding_block: config.padding_block,
            reverify_interval_secs: config.reverify_interval_secs,
            started_at: Instant::now(),
            last_activity_ms: Arc::new(AtomicU64::new(0)),
            in_flight_requests: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn padding_block(&self) -> usize {
        self.padding_block
    }

    /// Marks the proxy as active right now using a monotonic clock (immune to NTP jumps).
    pub fn touch_activity(&self) {
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        self.last_activity_ms.store(elapsed_ms, Ordering::Release);
    }

    /// Number of currently active inference requests (including open SSE streams).
    pub fn in_flight_requests(&self) -> usize {
        self.in_flight_requests.load(Ordering::Acquire)
    }

    /// Monotonic seconds since last inference activity. Always returns `0` while any request is in flight.
    pub fn idle_seconds(&self) -> u64 {
        if self.in_flight_requests() > 0 {
            return 0;
        }
        let now_ms = self.started_at.elapsed().as_millis() as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        now_ms.saturating_sub(last_ms) / 1000
    }

    pub async fn current_enclave(&self) -> Option<VerifiedEnclave> {
        self.pinned.read().await.as_ref().map(|(e, _)| e.clone())
    }

    /// Performs fresh remote attestation handshake and pins the verified enclave public key.
    /// Clears any previously pinned key on ANY failure (strictly fail-closed).
    pub async fn verify_and_pin(&self) -> Result<VerifiedEnclave> {
        let _guard = self.reverify_lock.lock().await;
        match self.verify_and_pin_locked().await {
            Ok(verified) => {
                *self.pinned.write().await = Some((verified.clone(), Instant::now()));
                Ok(verified)
            }
            Err(err) => {
                *self.pinned.write().await = None;
                Err(err)
            }
        }
    }

    async fn verify_and_pin_locked(&self) -> Result<VerifiedEnclave> {
        let mut nonce = [0u8; 32];
        OsRng.fill_bytes(&mut nonce);
        let nonce_hex = hex::encode(nonce);

        let url = format!("{}/v1/attestation?nonce={}", self.remote_gateway_url, nonce_hex);
        let mut resp = self
            .http_client
            .get(&url)
            .timeout(ATTESTATION_TIMEOUT)
            .send()
            .await
            .with_context(|| format!("failed to fetch attestation from {url}"))?;

        if !resp.status().is_success() {
            bail!("remote attestation endpoint returned HTTP {}", resp.status());
        }

        let mut body_bytes = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .context("failed to read attestation response chunk")?
        {
            if body_bytes.len().saturating_add(chunk.len()) > MAX_ATTESTATION_BODY_BYTES {
                bail!("remote attestation response exceeds 1 MiB limit");
            }
            body_bytes.extend_from_slice(&chunk);
        }

        let bundle: AttestationBundle = serde_json::from_slice(&body_bytes)
            .context("failed to parse attestation bundle JSON")?;

        let verified = self
            .verifier
            .verify_bundle(&bundle, &nonce)
            .await
            .map_err(|err| anyhow!("ATTESTATION VERIFICATION FAILED: {err}"))?;

        tracing::info!(
            tee = ?verified.tee_type,
            measurement = %verified.measurement,
            model = %verified.model_id,
            gpu_verified = verified.gpu_verified,
            gpu_cc_mode = ?verified.gpu_cc_mode,
            pubkey = %verified.enclave_pubkey_b64,
            "remote enclave attestation verified and pinned"
        );
        Ok(verified)
    }

    async fn get_valid_enclave(&self) -> Result<VerifiedEnclave> {
        let max_age = Duration::from_secs(self.reverify_interval_secs);
        if let Some((enclave, pinned_at)) = self.pinned.read().await.as_ref() {
            if pinned_at.elapsed() < max_age {
                return Ok(enclave.clone());
            }
        }

        // Serialize concurrent re-attestations (prevent thundering herd).
        let _guard = self.reverify_lock.lock().await;
        if let Some((enclave, pinned_at)) = self.pinned.read().await.as_ref() {
            if pinned_at.elapsed() < max_age {
                return Ok(enclave.clone());
            }
        }

        match self.verify_and_pin_locked().await {
            Ok(verified) => {
                *self.pinned.write().await = Some((verified.clone(), Instant::now()));
                Ok(verified)
            }
            Err(err) => {
                *self.pinned.write().await = None;
                Err(err)
            }
        }
    }

    /// Query the configured engine through the attested channel. Monitoring must
    /// never reset the user activity clock or prevent idle shutdown.
    pub async fn probe_model(self: &Arc<Self>, model: &str) -> Result<()> {
        let req = InnerHttpRequest {
            method: "GET".into(),
            path_and_query: "/v1/models".into(),
            headers: Default::default(),
            body_b64: String::new(),
            padding_block: self.padding_block,
        };
        let (head, mut stream) = self.forward(&req, None).await?;
        if head.status != 200 {
            bail!("model discovery returned HTTP {}", head.status);
        }
        let mut body = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if body.len() + chunk.len() > 1024 * 1024 {
                bail!("model list exceeds 1 MiB");
            }
            body.extend_from_slice(&chunk);
        }
        let list: serde_json::Value = serde_json::from_slice(&body)?;
        if !list["data"].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry["id"].as_str() == Some(model))
        }) {
            bail!("model '{model}' is missing from /v1/models");
        }
        Ok(())
    }

    /// Encrypts `inner_req` using the verified enclave's X25519 key via HPKE, sends it over
    /// `/v1/encrypted`, and streams back the decrypted HTTP response head + body stream.
    pub async fn forward_encrypted(
        self: &Arc<Self>,
        inner_req: &InnerHttpRequest,
    ) -> Result<(InnerResponseHead, ReceiverStream<Result<Bytes, std::io::Error>>)> {
        self.touch_activity();
        self.in_flight_requests.fetch_add(1, Ordering::AcqRel);
        let guard = InFlightGuard {
            in_flight: Arc::clone(&self.in_flight_requests),
            last_activity_ms: Arc::clone(&self.last_activity_ms),
            started_at: self.started_at,
        };

        self.forward(inner_req, Some(guard)).await
    }

    async fn forward(
        self: &Arc<Self>,
        inner_req: &InnerHttpRequest,
        guard: Option<InFlightGuard>,
    ) -> Result<(
        InnerResponseHead,
        ReceiverStream<Result<Bytes, std::io::Error>>,
    )> {
        let mut req_to_seal = inner_req.clone();
        if req_to_seal.padding_block == 0 && self.padding_block > 0 {
            req_to_seal.padding_block = self.padding_block;
        }
        let plaintext = Zeroizing::new(serde_json::to_vec(&req_to_seal)?);
        drop(req_to_seal);

        // Retry once if the remote enclave rotated its ephemeral key (HTTP 401).
        for attempt in 0..2 {
            let enclave = if attempt == 0 {
                self.get_valid_enclave().await?
            } else {
                tracing::warn!(
                    "enclave rejected HPKE key (likely restarted); re-verifying attestation"
                );
                self.verify_and_pin().await?
            };

            let (encapped_key, ciphertext, resp_cipher) =
                seal_request(&enclave.enclave_pubkey, &plaintext)
                    .map_err(|e| anyhow!("HPKE request seal failed: {e}"))?;

            let url = format!("{}/v1/encrypted", self.remote_gateway_url);
            let resp = self
                .http_client
                .post(&url)
                .header(HEADER_PROTOCOL, PROTOCOL_VERSION)
                .header(HEADER_ENCAPPED_KEY, B64.encode(&encapped_key))
                .header("content-type", "application/octet-stream")
                .body(ciphertext)
                .send()
                .await
                .with_context(|| format!("failed to send encrypted request to {url}"))?;

            if resp.status() == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                continue;
            }
            if !resp.status().is_success() {
                bail!("remote gateway returned HTTP {}", resp.status());
            }

            let mut byte_stream = Box::pin(resp.bytes_stream());
            let mut decoder = StreamFrameDecoder::new(resp_cipher);

            let (response_head, trailing_frames, finished_early) =
                read_authenticated_head(&mut byte_stream, &mut decoder).await?;

            let stream =
                spawn_response_pump(byte_stream, decoder, trailing_frames, finished_early, guard);
            return Ok((response_head, stream));
        }

        bail!("failed to complete encrypted request after attestation refresh");
    }
}

/// Reads strictly until the very first frame is authenticated as `ResponseHead`.
/// `StreamFrameDecoder` guarantees no `DataChunk` can precede `ResponseHead` (prevents OOM DoS)
/// and rejects duplicate `ResponseHead` frames immediately.
async fn read_authenticated_head<S>(
    byte_stream: &mut std::pin::Pin<Box<S>>,
    decoder: &mut StreamFrameDecoder,
) -> Result<(InnerResponseHead, Vec<Bytes>, bool)>
where
    S: Stream<Item = reqwest::Result<Bytes>>,
{
    loop {
        let Some(next) = byte_stream.next().await else {
            bail!("encrypted stream ended before receiving authenticated ResponseHead");
        };
        let chunk = next.context("network error reading encrypted stream")?;
        let frames = decoder
            .push_bytes(&chunk)
            .map_err(|e| anyhow!("stream frame decryption failed: {e}"))?;

        if frames.is_empty() {
            continue;
        }

        let mut iter = frames.into_iter();
        let head = match iter.next() {
            Some(DecodedFrame::ResponseHead(h)) => h,
            Some(DecodedFrame::Error(msg)) => bail!("enclave upstream error: {msg}"),
            Some(_) => bail!("protocol violation: first frame must be ResponseHead or Error"),
            None => continue,
        };

        let mut trailing_chunks = Vec::new();
        let mut finished_early = false;
        for frame in iter {
            match frame {
                DecodedFrame::DataChunk(data) => {
                    if !data.is_empty() {
                        trailing_chunks.push(Bytes::from(data.to_vec()));
                    }
                }
                DecodedFrame::EndOfStream => {
                    finished_early = true;
                }
                DecodedFrame::Error(msg) => bail!("enclave upstream error: {msg}"),
                DecodedFrame::ResponseHead(_) => {
                    bail!("protocol violation: unexpected duplicate ResponseHead frame")
                }
            }
        }
        return Ok((head, trailing_chunks, finished_early));
    }
}

fn spawn_response_pump<S>(
    mut byte_stream: std::pin::Pin<Box<S>>,
    mut decoder: StreamFrameDecoder,
    initial_chunks: Vec<Bytes>,
    finished_early: bool,
    guard: Option<InFlightGuard>,
) -> ReceiverStream<Result<Bytes, std::io::Error>>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);

    tokio::spawn(async move {
        let _in_flight_guard = guard;
        for chunk in initial_chunks {
            if tx.send(Ok(chunk)).await.is_err() {
                return;
            }
        }

        if !finished_early {
            while let Some(item) = tokio::select! {
                _ = tx.closed() => return,
                item = byte_stream.next() => item,
            } {
                match item {
                    Ok(raw_bytes) => match decoder.push_bytes(&raw_bytes) {
                        Ok(frames) => {
                            for frame in frames {
                                match frame {
                                    DecodedFrame::DataChunk(data) => {
                                        if !data.is_empty()
                                            && tx
                                                .send(Ok(Bytes::from(data.to_vec())))
                                                .await
                                                .is_err()
                                        {
                                            return;
                                        }
                                    }
                                    DecodedFrame::EndOfStream => break,
                                    DecodedFrame::Error(msg) => {
                                        let _ = tx.send(Err(std::io::Error::other(msg))).await;
                                        return;
                                    }
                                    DecodedFrame::ResponseHead(_) => {
                                        let _ = tx
                                            .send(Err(std::io::Error::other(
                                                "unexpected duplicate ResponseHead frame",
                                            )))
                                            .await;
                                        return;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::error!(error = %err, "stream authentication/decryption failed");
                            let _ = tx
                                .send(Err(std::io::Error::other(format!(
                                    "encrypted stream integrity failure: {err}"
                                ))))
                                .await;
                            return;
                        }
                    },
                    Err(err) => {
                        let _ = tx
                            .send(Err(std::io::Error::other(format!("transport error: {err}"))))
                            .await;
                        return;
                    }
                }
            }
        }

        if let Err(err) = decoder.finish() {
            tracing::error!(error = %err, "encrypted stream truncated before EndOfStream");
            let _ = tx
                .send(Err(std::io::Error::other(format!(
                    "stream truncation detected: {err}"
                ))))
                .await;
        }
    });

    ReceiverStream::new(rx)
}
