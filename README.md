<p align="center">
  <img src="assets/logo-banner.png" alt="teeup" width="380" />
</p>

**teeup runs an OpenAI-compatible API on your machine for private LLM inference.** On GCP and Phala, it verifies the remote hardware, encrypts requests and streamed responses, and shuts down the instance after 15 minutes of inactivity by default.

## Quickstart

Install with [Rust and Cargo](https://rustup.rs/), then start a local demo.

```bash
cargo install --locked --git https://github.com/Luosuu/teeup teeup-cli
teeup up --cloud local --model demo --name demo
```

The demo uses mock attestation and echoes your message. It needs no GPU, model download, or cloud account.

When you see `READY`, send a request from another terminal.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo","messages":[{"role":"user","content":"Hello, teeup!"}]}'
```

Look for `Hello, teeup!` in the reply. Press **Ctrl-C** in the first terminal or run `teeup down demo` to stop.

## Documentation

- [Use Ollama, vLLM, or the OpenAI SDK](docs/usage.md)
- [Deploy on GCP or Phala](docs/deployment.md)
- [Manage sessions and recover from failed shutdowns](docs/usage.md#session-recovery)
- [Understand attestation and verify model weights](docs/security.md)
- [Build and test teeup](docs/development.md)

[Apache 2.0](Cargo.toml)
