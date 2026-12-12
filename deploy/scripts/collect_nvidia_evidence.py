#!/usr/bin/env python3
"""
Fallback NVIDIA GPU Confidential Computing evidence collector using `nv-attestation-sdk`.

Prefer NVIDIA's C++ Attestation SDK (`nvattest`, `--gpu-mode nvattest`) for new deployments.
Use this script with `--gpu-mode command --gpu-evidence-cmd /usr/local/bin/collect_nvidia_evidence.py`
when running in environments where only the legacy Python `nv-attestation-sdk` package is installed.

Protocol:
  - Accepts `--nonce <64-hex-chars>` (derived from CPU TEE report_data).
  - Writes the raw signed NVIDIA NRAS Detached EAT JSON / JWT token to stdout.
  - Exits non-zero on any attestation failure.
"""

import argparse
import json
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect signed NVIDIA NRAS GPU EAT token")
    parser.add_argument("--nonce", required=True, help="64-char hex gpu_nonce bound to CPU report_data")
    parser.add_argument(
        "--nras-url",
        default=os.environ.get("TEEUP_NRAS_URL", "https://nras.attestation.nvidia.com/v4/attest/gpu"),
        help="NVIDIA NRAS v4 GPU endpoint URL",
    )
    parser.add_argument(
        "--claims-version",
        default=os.environ.get("TEEUP_NRAS_CLAIMS_VERSION", "4.0"),
        help="NRAS EAT claims version (default: 4.0)",
    )
    args = parser.parse_args()

    nonce = args.nonce.strip().removeprefix("0x").lower()
    try:
        nonce_bytes = bytes.fromhex(nonce)
    except ValueError:
        print("error: nonce must be valid hexadecimal", file=sys.stderr)
        return 2
    if len(nonce_bytes) != 32:
        print(f"error: nonce must be 32 bytes (64 hex chars), got {len(nonce_bytes)} bytes", file=sys.stderr)
        return 2

    try:
        from nv_attestation_sdk import attestation
    except ImportError as exc:
        print(f"error: nv_attestation_sdk not installed: {exc}", file=sys.stderr)
        return 3

    client = attestation.Attestation()
    client.set_name("teeup-enclave")
    client.set_nonce(nonce)
    client.set_claims_version(args.claims_version)

    service_key = os.environ.get("TEEUP_NVIDIA_SERVICE_KEY")
    if service_key:
        client.set_service_key(service_key)

    client.add_verifier(
        attestation.Devices.GPU,
        attestation.Environment.REMOTE,
        args.nras_url,
        "",
    )

    evidence_list = client.get_evidence()
    if not evidence_list:
        print("error: no GPU CC evidence collected from local NVML", file=sys.stderr)
        return 4

    ok = client.attest(evidence_list)
    if not ok:
        print("error: NVIDIA NRAS remote attestation returned false", file=sys.stderr)
        return 5

    token = client.get_token()
    if not token:
        print("error: NVIDIA NRAS returned empty token", file=sys.stderr)
        return 6

    # Emit valid JSON or raw compact JWT string to stdout for teeup-gateway.
    serialized = token if isinstance(token, str) else json.dumps(token)
    sys.stdout.write(serialized)
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
