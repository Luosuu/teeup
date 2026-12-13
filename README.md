<p align="center">
  <img src="assets/logo-banner.png" alt="teeup" width="100%" />
</p>

<p align="center">
  <strong>Run private LLMs on cloud GPUs with your OpenAI client.</strong>
</p>

<p align="center">
  <a href="https://github.com/Luosuu/teeup/actions/workflows/release-gateway.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/Luosuu/teeup/release-gateway.yml?branch=main&amp;label=build&amp;logo=githubactions&amp;logoColor=white&amp;labelColor=192334&amp;color=0b9178" /></a>
  <a href="https://github.com/Luosuu/teeup/pkgs/container/teeup-gateway"><img alt="Gateway image on GHCR" src="https://img.shields.io/badge/ghcr.io-teeup--gateway-087f99?logo=docker&amp;logoColor=white&amp;labelColor=192334" /></a>
  <a href="docs/development.md"><img alt="Rust 2024 edition" src="https://img.shields.io/badge/Rust-2024-b5532e?logo=rust&amp;labelColor=192334" /></a>
  <a href="Cargo.toml"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/license-Apache_2.0-5963b2?labelColor=192334" /></a>
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="docs/usage.md">Usage</a> &nbsp;·&nbsp;
  <a href="docs/deployment.md">Deployment</a> &nbsp;·&nbsp;
  <a href="docs/security.md">Security</a> &nbsp;·&nbsp;
  <a href="docs/development.md">Development</a>
</p>

## Quickstart

**No GPU or cloud account required.** The local demo uses mock attestation and echoes your message without downloading a model.

**1. Install with [Cargo](https://rustup.rs/) and start the demo.**

```bash
cargo install --locked teeup-cli \
  --git https://github.com/Luosuu/teeup
teeup up --model demo --name demo
```

**2. Once you see `READY`, send a message from another terminal.**

```bash
API=http://127.0.0.1:8080/v1
curl "$API/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "demo",
    "messages": [{
      "role": "user",
      "content": "Hello, teeup!"
    }]
  }'
```

You should see `Hello, teeup!` in the reply. Press **Ctrl-C** or run `teeup down demo` to stop.

> [!TIP]
> Already running a model? [Connect Ollama or vLLM](docs/usage.md#connect-a-local-model) and point your OpenAI client at `http://127.0.0.1:8080/v1`.

## How it works

[![Your app talks to a local proxy. The proxy encrypts requests and receives encrypted responses from a verified cloud enclave.](assets/inference-path.svg)](docs/security.md#how-teeup-v1-works)

- **Verify the hardware.** On [GCP or Phala](docs/deployment.md), teeup checks Intel TDX and NVIDIA GPU attestation before sending your first prompt. You can also [pin model weights](docs/security.md#verify-model-weights).
- **Keep prompts private.** The local proxy encrypts requests for the enclave. Streamed tokens stay encrypted on the way back.
- **Stop idle GPUs.** The foreground launcher shuts down the instance after 15 idle minutes by default. [Configure timeouts and recovery](docs/usage.md#session-recovery).
