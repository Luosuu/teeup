# Deploying teeup

[Quickstart](../README.md#quickstart) · [Session recovery](usage.md#session-recovery) · [Security](security.md)

| `--cloud` | Runtime | Attestation |
| --- | --- | --- |
| `local` | Built-in echo server or [existing OpenAI-compatible server](usage.md#connect-a-local-model) | Mock |
| `docker` | Docker Compose with vLLM and an NVIDIA GPU | Mock |
| `gcp` | Google Cloud Confidential VM | Intel TDX and NVIDIA Confidential Computing on supported GPUs |
| `phala` | Phala Cloud with dstack | Intel TDX and NVIDIA Confidential Computing on supported GPUs |
| `azure` | Cloud-init preview with `--dry-run` only | Live provisioning awaits AMD SEV-SNP verification |

## Before you launch

Check the provider's current rates, minimum billing period and available capacity. **Live cloud commands can incur charges.** Use `--dry-run` to inspect the generated files and commands first. Choose a different session name for a preview if the name is already in use.

Foreground GCP and Phala sessions require a trusted measurement. Set `TEEUP_MEASUREMENT` in your shell to the exact value for the intended deployment before running the live examples. See [how to choose a measurement](security.md#pin-a-measurement).

The examples download models by ID. For [weight verification](security.md#verify-model-weights), arrange a read-only volume on the remote host before Compose starts.

## GCP

Preview a deployment with an Intel TDX VM and an H100. This step works without Google Cloud credentials.

```bash
teeup up --cloud gcp --region us-central1-a \
  --gpu-type a3-highgpu-1g --model Qwen/Qwen2.5-7B-Instruct --dry-run
```

The stock Ubuntu image fetches its startup script after boot. TDX boot measurements omit this script, so you must trust the project administrator. If you need to verify the deployed application against changes by administrators, use a measured boot image or a deployment with a verified dstack Compose hash.

For a live session, install the Google Cloud CLI, sign in and select the project that should pay for the VM. Replace `YOUR_GCP_PROJECT_ID` with its ID.

```bash
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID
```

Optionally run `export TEEUP_GCP_MAX_RUN_DURATION=2h` before launch to set a provider-side deadline on supported VM types. GCP deletes the VM at that deadline even during active inference. The foreground idle timer operates independently.

```bash
teeup up --cloud gcp --name chat --region us-central1-a \
  --gpu-type a3-highgpu-1g --model Qwen/Qwen2.5-7B-Instruct \
  --expected-measurement "${TEEUP_MEASUREMENT:?Set the trusted GCP measurement}" \
  --idle-timeout 15m
```

For a CPU-only TDX test, use `--gpu-type c3-standard-4 --allow-no-gpu-attestation` with the corresponding CPU image measurement. This configuration runs a mock inference server and still incurs VM charges.

## Phala

Install the Phala CLI with `npm install -g phala`. Supply your API key using `PHALA_CLOUD_API_KEY` or `PHALA_API_TOKEN` in the environment or a local `.env` file. Keep credentials out of version control.

```bash
teeup up --cloud phala --name chat --gpu-type h200.small \
  --model Qwen/Qwen2.5-7B-Instruct \
  --expected-measurement "${TEEUP_MEASUREMENT:?Set the trusted dstack measurement}" \
  --idle-timeout 15m
```

See the [reference dstack Compose file](../deploy/docker-compose.dstack.yaml) for a deployment with a shared weight volume.

## Stop a session

Press Ctrl-C in the launching terminal or run `teeup down chat` from another terminal. Check the provider console after any interruption. [Session recovery](usage.md#session-recovery) covers failed deletion and detached sessions.

## Gateway images

The [release workflow](../.github/workflows/release-gateway.yml) publishes [gateway images](https://github.com/Luosuu/teeup/pkgs/container/teeup-gateway) with build provenance.

- `ghcr.io/luosuu/teeup-gateway:latest` includes NVIDIA's `nvattest` and `libnvat` packages on Ubuntu 24.04. It supports Linux TDX and dstack.
- `ghcr.io/luosuu/teeup-gateway:distroless-latest` is a CPU-only image. Its non-root user needs write access to the mounted Linux ConfigFS report directory at `/sys/kernel/config/tsm/report`.

Verify the image with the GitHub CLI and pin the verified digest using `--gateway-image`. Pin the inference image with `--vllm-image` as well.

```bash
gh attestation verify oci://ghcr.io/luosuu/teeup-gateway:latest --owner Luosuu
```
