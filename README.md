<div align="center">

<p>
  <img src="assets/logo-banner.png" alt="teeup" width="460" />
</p>

**Ephemeral, zero-trust confidential LLM inference — hardware-attested, end-to-end encrypted, drop-in OpenAI compatible.**

[![Build & Publish Images](https://github.com/Luosuu/teeup/actions/workflows/release-gateway.yml/badge.svg)](https://github.com/Luosuu/teeup/actions/workflows/release-gateway.yml)
[![Container Image](https://img.shields.io/badge/ghcr.io-teeup--gateway-blue?logo=docker)](https://github.com/Luosuu/teeup/pkgs/container/teeup-gateway)
[![Rust](https://img.shields.io/badge/rust-2024%20edition-orange?logo=rust)](https://www.rust-lang.org/)
[![Protocol](https://img.shields.io/badge/protocol-teeup--v1-brightgreen)](#how-it-works)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](Cargo.toml)

<p>
  <a href="#quickstart">Quickstart</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#cloud-providers">Cloud Providers</a> •
  <a href="#security-model">Security Model</a> •
  <a href="#cli-reference">CLI Reference</a> •
  <a href="#architecture--crates">Architecture</a>
</p>

</div>

---

**teeup** is an open, cloud-neutral launcher, local proxy, and cryptographic protocol (`teeup-v1`) for running private LLMs inside hardware Trusted Execution Environments (TEEs).

With a single command, `teeup` provisions an ephemeral confidential enclave, cryptographically verifies both the **CPU TEE (Intel TDX)** and **GPU Confidential Computing (NVIDIA CC)** hardware and optionally checks **mounted model weights**, exposes a standard `http://127.0.0.1:8080/v1` OpenAI-compatible API locally, encrypts every prompt and streamed token end-to-end (**HPKE RFC 9180 + framed AES-256-GCM**), and automatically tears down the remote instance when idle.

The cloud provider, hypervisor, load balancer, and reverse proxy **never see plaintext prompts, responses, or ephemeral decryption keys**.

## Why teeup?

| Capability | Standard Cloud API | Managed Confidential AI | Raw TEE VM | **teeup** |
| :--- | :---: | :---: | :---: | :---: |
| Prompts & tokens hidden from cloud / proxy | ❌ | ⚠️ Provider-locked | 🔧 DIY | ✅ **HPKE + streaming AEAD** |
| Local fail-closed CPU + GPU attestation | ❌ | ⚠️ Proprietary client | 🔧 DIY | ✅ **Intel TDX + NVIDIA NRAS** |
| Measured model weight integrity in quote | ❌ | ❌ | 🔧 DIY | ✅ **SHA-256 / `dm-verity`** |
| Drop-in OpenAI API (`127.0.0.1:8080/v1`) | ✅ | ⚠️ Varies | ❌ | ✅ **Zero code changes** |
| Ephemeral idle auto-teardown | N/A | N/A | ❌ | ✅ **`--idle-timeout 15m`** |
| Open-source & cloud-neutral | ❌ | ❌ | ✅ | ✅ **Apache-2.0, pure Rust** |

### Highlights

- **One-Command Ephemeral Enclaves**: Launch on demand and auto-destroy after inactivity (`--idle-timeout 15m`) or on `Ctrl-C`/`SIGTERM` while the foreground launcher is running. See [session recovery](#session-recovery) for interrupted launches.
- **Drop-In OpenAI Compatibility**: Point Cursor, Open WebUI, LangChain, or any OpenAI SDK at `http://127.0.0.1:8080/v1` — zero application changes required.
- **Fail-Closed Dual Hardware Attestation**: Verifies **Intel TDX DCAP** certificate chains (`dcap-qvl`), full `MRTD`/`RTMR0–2` firmware/kernel measurements, `RTMR3` SHA-384 event-log replay (`compose-hash`), and **NVIDIA Confidential Computing NRAS Claims v3.0 `ES384` JWKS** signatures with 1-to-1 `submods` digest binding before sending a single prompt.
- **Startup Model Weight Verification**: Deterministically hashes read-only mounted weights (`.safetensors` / `.gguf`) via streaming SHA-256 — or reads a kernel `dm-verity` root hash — and binds the measured digest directly into hardware `report_data`. Mismatched weights abort startup before serving traffic.
- **Application-Layer E2E Encryption**: Every request is sealed with HPKE (`X25519HkdfSha256` + `AesGcm256`) to a RAM-only enclave keypair; streaming SSE tokens return as sequence-numbered, fixed-block-padded AES-256-GCM frames with an authenticated `EndOfStream` sentinel to block MITM tampering, reordering, and silent truncation.

---

## Quickstart

### 1. Install the CLI

```bash
# Install directly from GitHub
cargo install --git https://github.com/Luosuu/teeup teeup-cli

# Or from a local checkout
git clone https://github.com/Luosuu/teeup.git && cd teeup
cargo install --path crates/teeup-cli

teeup --version
```

### 2. Try the local echo server (no GPU required)

This uses software mock attestation and echoes the prompt. It exercises the encrypted transport without loading or downloading Qwen. Local Docker also uses mock attestation, with a real vLLM backend.

```bash
teeup up \
  --cloud local \
  --model Qwen/Qwen3-32B \
  --idle-timeout 15m
```

Already running Ollama (`11434`) or local vLLM (`8000`)? Proxy your real local model through the full HPKE + attestation pipeline:

```bash
teeup up \
  --cloud local \
  --model qwen2.5:7b \
  --local-upstream http://127.0.0.1:11434
```

The upstream must list your exact model ID at `/v1/models`. Use that ID in requests too. The examples below use the echo server.

### 3. Call it like standard OpenAI

```bash
# Inspect live attestation status, pinned measurement, and idle timer
curl http://127.0.0.1:8080/_teeup/status

# Send an end-to-end encrypted streaming chat completion
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-32B",
    "stream": true,
    "messages": [{"role": "user", "content": "Summarize this confidential memo."}]
  }'
```

Or with the official Python OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="Qwen/Qwen3-32B",
    messages=[{"role": "user", "content": "Summarize this confidential memo."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Session recovery

- `teeup up` reserves the session name and local port before provisioning. For foreground GCP or Phala sessions, supply a pinned measurement or explicitly opt into bootstrap. Use a different name for dry runs while a session is active.
- READY means the gateway passed verification and encrypted `GET /v1/models` listed the configured model within `--ready-timeout-secs`. This checks discovery. Send a chat request to test generation. Gateway and proxy `/healthz` endpoints report process liveness. `/_teeup/status` checks model availability without extending the idle timeout and returns HTTP 503 when unavailable.
- Run `teeup down NAME` in another terminal with the same home directory. It requests shutdown from the owner and waits up to 60 seconds. Ctrl-C and SIGTERM during startup wait for an in-progress create command to finish before cleanup. If deletion fails, inspect `teeup ps`, confirm the instance in the provider console, then retry `teeup down NAME`. A damaged session file is reported separately by `down --all`.
- GCP stores the project, zone and numeric VM ID. A unique label identifies a pending launch if the create response is lost. For older unscoped records, verify the original project and VM ID manually in Google Cloud before cleanup. TeeUp refuses to guess from your active project. Stop older local sessions in their original terminal.
- `--detach` skips the local proxy, verification and idle watchdog. A machine crash or SIGKILL also stops the watchdog. For a separate GCP lifetime limit, set `TEEUP_GCP_MAX_RUN_DURATION=2h` before launch on supported VM types. GCP deletes the VM at the deadline even during active inference. This limit is opt-in.
- `TEEUP_READ_TIMEOUT_SECS` controls the maximum wait between network reads on the proxy and gateway (default 300 seconds). Increase it for long silent generations. A streaming response can run longer while data continues to arrive.

## How It Works

```mermaid
flowchart LR
    Client["OpenAI Client<br/>(Cursor / SDK / UI)"]
    Proxy["teeup-proxy<br/>127.0.0.1:8080"]
    Edge["Untrusted Network<br/>(Cloud LB / CDN / Gateway)"]
    Gateway["teeup-gateway<br/>(Inside CVM: RAM-only X25519 key)"]
    Engine["vLLM / SGLang<br/>(Internal loopback only,<br/>no prefix cache, no logs)"]

    Client -->|"Plaintext HTTP<br/>(localhost only)"| Proxy
    Proxy -->|"1. GET /v1/attestation?nonce=...<br/>Verify Intel TDX + RTMR3 + NVIDIA NRAS"| Gateway
    Proxy -->|"2. POST /v1/encrypted<br/>HPKE + framed AES-256-GCM + padding"| Edge
    Edge -->|"Ciphertext only"| Gateway
    Gateway -->|"Decrypted inside TEE"| Engine
```

1. **Enclave Boot & Weight Measurement**: Inside the Confidential VM, `teeup-gateway` generates an ephemeral X25519 keypair in encrypted memory (never persisted, never sent to an external KMS) and optionally measures mounted read-only weights (`TEEUP_MODEL_DIR` / `TEEUP_DM_VERITY_ROOTHASH_FILE`).
2. **Cryptographic Attestation Handshake**: Before forwarding any request, `teeup-proxy` sends a fresh 32-byte `client_nonce` to `/v1/attestation`. The enclave binds:
   ```text
   report_data = SHA-512("teeup-v1:attestation" || enclave_pubkey || u32_be(len(model_id)) || model_id || u32_be(len(model_digest)) || model_digest || client_nonce)
   gpu_nonce   = SHA-256("teeup-v1:gpu-nonce"   || report_data)
   ```
   into the hardware Intel TDX Quote (`/var/run/dstack.sock` or Linux ConfigFS TSM `/sys/kernel/config/tsm/report`) and NVIDIA SPDM GPU evidence (`nvattest` → NRAS `/v4/attest/gpu`, Claims v4.0).
3. **Fail-Closed Client Verification**: `teeup-proxy` verifies the Intel TDX DCAP certificate chain & TCB status (`UpToDate` by default), replays `RTMR3` SHA-384 event logs to verify the exact `compose-hash` (on `dstack`), verifies the NVIDIA NRAS Claims v4.0/v3.0 `ES384` JWT, OCSP status, and per-GPU `submods` digests against official JWKS, and checks the canonical measurement and model digest against your pinned policy.
4. **Encrypted Streaming & Idle Watchdog**: Requests are sealed via HPKE (`X25519HkdfSha256` / `HkdfSha256` / `AesGcm256`) and derive a zero-RTT streaming key via HPKE `export()`. Response headers and SSE chunks stream back as authenticated, sequence-bound, block-padded AEAD frames terminated by an encrypted `EndOfStream` frame. When no requests are in flight for `--idle-timeout`, `teeup` automatically destroys the remote CVM.

---

## Cloud Providers

| Provider (`--cloud`) | Confidential Stack | Billing Granularity | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`gcp`** | GCP Confidential VM (`a3-highgpu-1g`, Intel TDX + H100 CC) | **Per-second** (1-min min) | ✅ Live-verified | Verified live on GCP `a3-highgpu-1g` (TDX + H100 CC NRAS v4.0 + vLLM); ideal for ephemeral `--idle-timeout` |
| **`phala`** | Phala Cloud `dstack` (Intel TDX + NVIDIA CC) | CPU hourly / GPU 24h min | ✅ Live-verified | Verified live on Intel TDX (`dstack-0.6.7`); GPU TEE best for always-on nodes (`--idle-timeout 0`) |
| **`local`** | Built-in mock TEE + HPKE | Free | ✅ Ready | Instant local dev & CI, supports `--local-upstream` (Ollama/vLLM) |
| **`docker`** | Local Docker Compose + vLLM | Local hardware | ✅ Ready | Hardened compose stack with GPU passthrough |
| **`azure`** | Azure Confidential VM (`Standard_NCC40ads_H100_v5`, SEV-SNP + H100) | Per-second | 🧪 `--dry-run` preview | Renders hardened cloud-init & compose; live provisioning gated until AMD SEV-SNP verifier lands |

### Prebuilt Container Images (GHCR + SLSA Attestations)

Published automatically via [`.github/workflows/release-gateway.yml`](.github/workflows/release-gateway.yml) with Sigstore SLSA build provenance:

- **`ghcr.io/luosuu/teeup-gateway:latest`** — Ubuntu 24.04 runtime bundling `teeup-gateway` (`linux-tdx` ConfigFS TSM + `dstack-tdx`) + NVIDIA's official signed `nvattest` & `libnvat` packages for GPU Confidential Computing.
- **`ghcr.io/luosuu/teeup-gateway:distroless-latest`** — Minimal `distroless/cc-debian12:nonroot` image for CPU-only Intel TDX deployments (note: set `user: "0:0"` in Compose when mounting Linux ConfigFS TSM `/sys/kernel/config/tsm/report`, which is `root:root 0755`).

### Deploying on GCP Confidential VM (Per-Second Ephemeral H100 CC)

```bash
# 1. Authenticate Google Cloud CLI once
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID

# 2. Preview generated cloud-init & gcloud command (no resources created)
teeup up \
  --cloud gcp \
  --region us-central1-a \
  --gpu-type a3-highgpu-1g \
  --model Qwen/Qwen2.5-7B-Instruct \
  --idle-timeout 15m \
  --dry-run

# 3. Launch live (per-second billing, auto-destroyed after 15m idle or Ctrl-C)
teeup up \
  --cloud gcp \
  --region us-central1-a \
  --gpu-type a3-highgpu-1g \
  --model Qwen/Qwen2.5-7B-Instruct \
  --expected-measurement "tdx:mrtd=...:rtmr0=...:rtmr1=...:rtmr2=...:rtmr3=..." \
  --idle-timeout 15m
```

> **Tip (Low-cost GCP Intel TDX smoke test):** Pass `--gpu-type c3-standard-4 --allow-no-gpu-attestation --insecure-allow-any-measurement` to verify live GCP Intel TDX ConfigFS TSM attestation for pennies before launching an `a3-highgpu-1g` H100 instance.
>
> **Security Note (GCP Stock Ubuntu Images):** `--cloud gcp` disables SSH (`ssh`/`ssh.socket`), project SSH keys, OS Login, and serial port access. However, on stock Ubuntu images the GCE `startup-script` is fetched after boot and is **not** measured into Intel TDX `MRTD`/`RTMR0–3`. To defend against a malicious GCP project administrator (not only the cloud hypervisor/network), deploy `teeup-gateway` inside a measured/dm-verity boot image (e.g., GCP Confidential Space or `dstack`).

### Deploying on Phala Cloud (`dstack`)

```bash
# Authenticate via PHALA_CLOUD_API_KEY / PHALA_API_TOKEN (or ./.env)
export PHALA_CLOUD_API_KEY="your-phala-api-key"

teeup up \
  --cloud phala \
  --model Qwen/Qwen2.5-7B-Instruct \
  --gpu-type h200.small \
  --expected-measurement "tdx:mrtd=...:rtmr0=...:rtmr1=...:rtmr2=...:compose=..." \
  --idle-timeout 0
```

> **Tip (First-time bootstrap):** On your first launch of a new image/compose, pass `--insecure-allow-any-measurement` once to inspect the verified canonical measurement returned by `/_teeup/status`, then pin it with `--expected-measurement` for all subsequent sessions.

### Verifying Model Weights

Hardware attestation and weight verification are separate. The GCP and Phala examples above download by model ID and leave weights **unmeasured**. With `--model-dir`, the gateway hashes the mounted files. Adding `--expected-model-digest` pins the hash and makes a mismatch fatal. The CLI rejects a pin without a directory or file.

For a Docker host with an NVIDIA GPU, stage a complete model directory with real files, including the tokenizer and configuration. Use a trusted copy when computing the digest.

```bash
MODEL_DIR=/absolute/path/to/Qwen3-32B
DIGEST=$(teeup digest "$MODEL_DIR") || exit 1
teeup up --cloud docker --model Qwen/Qwen3-32B \
  --model-dir "$MODEL_DIR" --expected-model-digest "$DIGEST"
```

The gateway and vLLM share the read-only mount at `/models`. The API still uses `Qwen/Qwen3-32B`. On a remote host, arrange for the model volume to be populated and mounted at the specified absolute path **on the VM before Compose starts**. The launcher does not upload files from your laptop. The stock GCP script does not stage a separate volume.

In `--cloud local`, a directory check covers only the files you supplied. It cannot prove which weights a separate Ollama or vLLM process uses. The built-in echo server loads no weights.

---

## Security Model

### Protections and prerequisites

| Threat | Mitigation in `teeup` |
| :--- | :--- |
| Cloud provider / proxy snooping on prompts or tokens | Application-layer HPKE RFC 9180 + AES-256-GCM; private key exists only inside TEE memory and is zeroized on drop |
| Booting modified gateway/compose or untrusted VM | Intel TDX DCAP (`dcap-qvl`) + canonical `mrtd`/`rtmr0–2` anchoring + `RTMR3` SHA-384 event-log replay rejecting duplicate `compose-hash` entries |
| Spoofed or non-CC GPU attached to CVM | NVIDIA NRAS Claims v3.0 `ES384` JWKS verification checking `iss`, `exp`/`nbf`, `eat_nonce`, `secboot=true`, `dbgstat=disabled`, `measres=success`, and 1-to-1 signed `submods` digests |
| Silent model substitution or weight tampering | Requires mounted weights with a trusted digest or a measured `dm-verity` root hash bound into `report_data` |
| Stream truncation, chunk reordering, or length side-channels | Monotonic AEAD sequence nonces, authenticated `EndOfStream` frame, strict pre-head/duplicate-head rejection, and encrypted fixed-block padding (`--padding-block 256`) |
| Cross-user state leakage inside inference engine | Generated manifests enforce `--no-enable-prefix-caching`, `--disable-log-requests`, internal-only networking for vLLM, and `--no-public-logs` on Phala |

### Production Checklist

- Always pin `--expected-measurement` (fail-closed by default when omitted).
- Never pass `--insecure-allow-mock`, `--insecure-allow-any-measurement`, `--allow-tcb-out-of-date`, or `--allow-no-gpu-attestation` in production.
- Pin model weights with `--model-dir` + `--expected-model-digest` (or a `dm-verity` root hash file via `TEEUP_DM_VERITY_ROOTHASH_FILE`).
- Verify container provenance before pinning image digests (`gh attestation verify oci://ghcr.io/luosuu/teeup-gateway:latest --owner Luosuu`).

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `teeup up [OPTIONS]` | Provision an ephemeral confidential instance, verify hardware attestation, start `teeup-proxy`, and run the idle auto-teardown watchdog |
| `teeup down [NAME \| --all]` | Destroy one or all running cloud instances and remove local session metadata |
| `teeup ps` | List tracked sessions in `~/.teeup/sessions` (`0700`/`0600`) |
| `teeup status [NAME]` | Inspect live cloud state and remote attestation status (`/_teeup/status`) |
| `teeup digest <PATH>` | Compute deterministic streaming `sha256:...` digest for a model file/directory (or normalize a `dm-verity` root hash file) |

Run `teeup up --help` for the complete list of flags and environment variables.

---

## Architecture & Crates

```text
crates/
├── protocol/         # teeup-v1 wire types, HPKE RFC 9180, framed AES-256-GCM, padding, model hashing
├── verifier/         # Intel TDX DCAP (dcap-qvl), RTMR3 SHA-384 replay, pure-Rust p384 NVIDIA NRAS JWKS
├── enclave-gateway/  # Remote CVM gateway (dstack.sock, nvattest + NRAS, startup weight verification, zero-log)
├── local-proxy/      # Drop-in localhost OpenAI proxy (127.0.0.1:8080/v1), /_teeup/status, idle clock
└── teeup-cli/        # `teeup` CLI, session store, CloudProvider backends, idle auto-teardown watchdog
```

### Development & Testing

```bash
# Run the workspace tests and Linux CLI checks (Python 3, no cloud credentials)
cargo test --workspace --locked
cargo build --locked --bin teeup
python3 crates/teeup-cli/tests/process.py target/debug/teeup

# Build standalone gateway or proxy binaries
cargo build --release --bin teeup-gateway
cargo build --release --bin teeup-proxy
```

---

## License

Licensed under the [Apache License 2.0](Cargo.toml).
