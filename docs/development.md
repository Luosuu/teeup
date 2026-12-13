# Developing teeup

[Quickstart](../README.md#quickstart) · [Protocol and security](security.md)

## Build from a checkout

Install [Rust and Cargo](https://rustup.rs/) and use a current stable toolchain.

```bash
git clone https://github.com/Luosuu/teeup.git
cd teeup
cargo install --locked --path crates/teeup-cli
teeup --version
```

## Run the tests

Run these from the repository root on Linux with Python 3. The process checks use temporary home directories, local HTTP servers and a simulated Google Cloud CLI. Keep loopback port 9000 free for the GCP checks. No cloud account or GPU is required.

```bash
cargo test --workspace --locked
cargo build --locked --bin teeup
python3 crates/teeup-cli/tests/process.py target/debug/teeup
```

The [GitHub Actions workflow](../.github/workflows/release-gateway.yml) runs these checks on pull requests and before publishing gateway images.

## Workspace

| Crate | Responsibility |
| --- | --- |
| [teeup-cli](../crates/teeup-cli) | Provider commands, session records and idle shutdown |
| [local-proxy](../crates/local-proxy) | Local OpenAI routes, verification and encrypted forwarding |
| [enclave-gateway](../crates/enclave-gateway) | Attestation evidence, startup weight checks and upstream requests |
| [protocol](../crates/protocol) | Wire types, encryption, streaming frames and model hashing |
| [verifier](../crates/verifier) | Intel TDX quote and NVIDIA NRAS evidence verification |

To build the standalone services, run the following from the repository root.

```bash
cargo build --release --locked --bin teeup-gateway
cargo build --release --locked --bin teeup-proxy
```
