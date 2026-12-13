# Security and attestation

[Quickstart](../README.md#quickstart) · [Deployment](deployment.md) · [Source layout](development.md#workspace)

## What the proxy protects

Keep the proxy on loopback. Your application sends plaintext HTTP to the local proxy, which encrypts the request for the verified gateway. The gateway decrypts it inside the confidential VM and forwards it to the inference engine. The local machine, gateway and inference engine all handle plaintext and must be trusted.

```mermaid
flowchart LR
    Client["OpenAI client"] -->|Local HTTP| Proxy["Local proxy"]
    Proxy -->|Verify attestation| Gateway["Gateway inside the VM"]
    Proxy -->|Encrypted request| Network["Cloud network"]
    Network -->|Ciphertext| Gateway
    Gateway -->|Internal HTTP| Engine["Inference engine"]
```

Local and Docker modes simulate attestation. They exercise the encrypted transport without proving hardware isolation. On [stock GCP Ubuntu images](deployment.md#gcp), the startup script falls outside the boot measurements.

## Pin a measurement

Use `--expected-measurement` to choose which deployment the proxy will accept. Obtain the value from a trusted build or independently verified deployment. The format depends on the provider.

- GCP uses `tdx:mrtd=...:rtmr0=...:rtmr1=...:rtmr2=...:rtmr3=...`.
- Phala uses `tdx:mrtd=...:rtmr0=...:rtmr1=...:rtmr2=...:compose=...`.

For a first inspection with no sensitive traffic, `--insecure-allow-any-measurement` lets you read the reported measurement from `/_teeup/status`. Compare the value with a trusted reference before pinning it. Accepting the first value you observe can establish trust in the wrong workload.

For production, verify [image provenance](deployment.md#gateway-images), pin the measurement and model digest, and keep the default hardware checks enabled. Avoid `--insecure-allow-any-measurement`, `--allow-tcb-out-of-date`, `--allow-no-gpu-attestation` and the standalone proxy's `--insecure-allow-mock`.

## Verify model weights

Hardware attestation and weight verification are separate. The [GCP and Phala examples](deployment.md) download by model ID and leave weights **unmeasured**. With `--model-dir`, the gateway hashes the mounted files. Adding `--expected-model-digest` pins the hash and makes a mismatch fatal. The CLI rejects a pin without a directory or file.

For a Docker host with an NVIDIA GPU, stage a complete model directory with real files, including the tokenizer and configuration. Use a trusted copy when computing the digest.

```bash
MODEL_DIR=/absolute/path/to/Qwen3-32B
DIGEST=$(teeup digest "$MODEL_DIR") || exit 1
teeup up --cloud docker --model Qwen/Qwen3-32B \
  --model-dir "$MODEL_DIR" --expected-model-digest "$DIGEST"
```

The gateway and vLLM share the read-only mount at `/models`. The API still uses `Qwen/Qwen3-32B`. On a remote host, arrange for the model volume to be populated and mounted at the specified absolute path **on the VM before Compose starts**. The launcher does not upload files from your laptop. The stock GCP script does not stage a separate volume.

In `--cloud local`, a directory check covers only the files you supplied. It cannot prove which weights a separate Ollama or vLLM process uses. The built-in echo server loads no weights.

For a custom gateway deployment, `TEEUP_MODEL_DIR` selects the files to hash. Alternatively, `TEEUP_DM_VERITY_ROOTHASH_FILE` selects a root hash from a trusted, measured boot environment. A declared digest alone provides no measurement of the loaded files.

## How teeup-v1 works

1. **Gateway startup.** The gateway creates an ephemeral X25519 key pair in memory and resolves the model digest. The private key stays inside the gateway.
2. **Attestation.** The proxy sends a fresh 32-byte nonce to `/v1/attestation`. The gateway binds the public key, model ID, digest and nonce to the CPU quote and derives a nonce for GPU evidence.
3. **Verification.** The proxy checks the Intel TDX certificate chain and platform status with `dcap-qvl`. The default accepted statuses are `UpToDate` and `SWHardeningNeeded`. On dstack, the verifier replays the RTMR3 event log and checks the Compose hash. For NVIDIA evidence, it verifies the NRAS signature using NVIDIA's published keys and checks the nonce and per-GPU claims.
4. **Inference.** The proxy seals requests with HPKE (X25519, HKDF-SHA256 and AES-256-GCM) and sends them to `/v1/encrypted`. A key derived with HPKE export authenticates the response headers and numbered streaming frames. An authenticated `EndOfStream` frame lets the receiver detect truncation. Padding reduces length leakage, but observers can still see traffic timing and approximate volume.

The [attestation code](../crates/protocol/src/attestation.rs) uses the following inputs. Lengths are byte counts encoded as big-endian 32-bit integers.

```text
report_data = SHA-512("teeup-v1:attestation" || enclave_pubkey ||
                      u32_be(len(model_id)) || model_id ||
                      u32_be(len(model_digest)) || model_digest || client_nonce)
gpu_nonce   = SHA-256("teeup-v1:gpu-nonce" || report_data)
```

The default gateway uses `nvattest` and NRAS Claims v4.0. See the [verifier](../crates/verifier/src/nras.rs) for the supported claims and checks. The proxy refreshes the pinned evidence on demand after `--reverify-secs` (default 600). Streaming padding defaults to 256-byte blocks and can be adjusted with `--padding-block`.
