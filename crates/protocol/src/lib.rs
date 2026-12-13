pub mod attestation;
pub mod crypto;
pub mod error;
pub mod framing;
pub mod model_digest;

use std::time::{SystemTime, UNIX_EPOCH};

/// Current wire protocol version string.
pub const PROTOCOL_VERSION: &str = "teeup-v1";

/// HTTP headers used on the outer encrypted transport (`/v1/encrypted`).
/// NOTE: Padding granularity is intentionally carried INSIDE the encrypted `InnerHttpRequest`
/// and `InnerResponseHead` (never as an unauthenticated outer header).
pub const HEADER_PROTOCOL: &str = "x-teeup-protocol";
pub const HEADER_ENCAPPED_KEY: &str = "x-teeup-enc";

/// Maximum time without a read on either inference hop. Active streams can run longer.
pub fn inference_read_timeout() -> Result<std::time::Duration, &'static str> {
    let secs = std::env::var("TEEUP_READ_TIMEOUT_SECS").unwrap_or_else(|_| "300".into());
    secs.parse::<u32>()
        .ok()
        .filter(|n| *n > 0)
        .map(|n| std::time::Duration::from_secs(n.into()))
        .ok_or("TEEUP_READ_TIMEOUT_SECS must be a positive integer")
}

/// Returns current Unix epoch timestamp in seconds.
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Returns true if `header_lower` is an RFC 9110 hop-by-hop HTTP header that must not be forwarded.
pub fn is_hop_by_hop_header(header_lower: &str) -> bool {
    matches!(
        header_lower,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

/// Returns true if `url` targets a local loopback address (where HTTP proxies should be bypassed).
pub fn is_loopback_url(url: &str) -> bool {
    url.starts_with("http://127.0.0.1")
        || url.starts_with("https://127.0.0.1")
        || url.starts_with("http://localhost")
        || url.starts_with("https://localhost")
        || url.starts_with("http://[::1]")
        || url.starts_with("https://[::1]")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::{
        attestation::{compute_gpu_nonce, compute_report_data},
        crypto::{EnclaveKeypair, seal_request},
        framing::{
            DecodedFrame, FrameType, InnerResponseHead, StreamFrameDecoder, encode_encrypted_frame,
        },
    };

    #[test]
    fn hpke_request_and_streaming_response_roundtrip() {
        let keypair = EnclaveKeypair::generate();
        let req_plain =
            br#"{"model":"qwen3","messages":[{"role":"user","content":"secret prompt"}]}"#;

        let (enc, ct, client_cipher) = seal_request(keypair.public_key_bytes(), req_plain).unwrap();
        let (opened, mut server_cipher) = keypair.open_request(&enc, &ct).unwrap();
        assert_eq!(&opened[..], req_plain);

        let head = InnerResponseHead {
            status: 200,
            headers: BTreeMap::new(),
            padding_enabled: true,
        };
        let head_json = serde_json::to_vec(&head).unwrap();

        let mut wire = Vec::new();
        wire.extend(
            encode_encrypted_frame(&mut server_cipher, FrameType::ResponseHead, &head_json, 0)
                .unwrap(),
        );
        wire.extend(
            encode_encrypted_frame(
                &mut server_cipher,
                FrameType::DataChunk,
                b"data: hello\n\n",
                256,
            )
            .unwrap(),
        );
        wire.extend(
            encode_encrypted_frame(
                &mut server_cipher,
                FrameType::DataChunk,
                b"data: world\n\n",
                256,
            )
            .unwrap(),
        );
        wire.extend(
            encode_encrypted_frame(&mut server_cipher, FrameType::EndOfStream, b"", 0).unwrap(),
        );

        let mut decoder = StreamFrameDecoder::new(client_cipher);
        let mut decoded = Vec::new();
        for piece in wire.chunks(7) {
            decoded.extend(decoder.push_bytes(piece).unwrap());
        }
        decoder.finish().unwrap();

        assert_eq!(decoded.len(), 4);
        assert!(matches!(decoded[0], DecodedFrame::ResponseHead(ref h) if h.status == 200 && h.padding_enabled));
        assert!(matches!(decoded[1], DecodedFrame::DataChunk(ref b) if &b[..] == b"data: hello\n\n"));
        assert!(matches!(decoded[2], DecodedFrame::DataChunk(ref b) if &b[..] == b"data: world\n\n"));
        assert!(matches!(decoded[3], DecodedFrame::EndOfStream));
    }

    #[test]
    fn rejects_data_chunk_before_response_head_and_duplicate_head() {
        let keypair = EnclaveKeypair::generate();
        let (enc, ct, client_cipher) = seal_request(keypair.public_key_bytes(), b"hi").unwrap();
        let (_opened, mut server_cipher) = keypair.open_request(&enc, &ct).unwrap();

        let bad_first =
            encode_encrypted_frame(&mut server_cipher, FrameType::DataChunk, b"sneaky", 0).unwrap();
        let mut decoder = StreamFrameDecoder::new(client_cipher);
        assert!(decoder.push_bytes(&bad_first).is_err());

        // Also reject duplicate ResponseHead
        let (enc2, ct2, client_cipher2) = seal_request(keypair.public_key_bytes(), b"hi").unwrap();
        let (_opened2, mut server_cipher2) = keypair.open_request(&enc2, &ct2).unwrap();
        let head_json = serde_json::to_vec(&InnerResponseHead {
            status: 200,
            headers: BTreeMap::new(),
            padding_enabled: false,
        })
        .unwrap();
        let mut wire = encode_encrypted_frame(
            &mut server_cipher2,
            FrameType::ResponseHead,
            &head_json,
            0,
        )
        .unwrap();
        wire.extend(
            encode_encrypted_frame(
                &mut server_cipher2,
                FrameType::ResponseHead,
                &head_json,
                0,
            )
            .unwrap(),
        );
        let mut dec2 = StreamFrameDecoder::new(client_cipher2);
        assert!(dec2.push_bytes(&wire).is_err());
    }

    #[test]
    fn detects_truncated_stream() {
        let keypair = EnclaveKeypair::generate();
        let (enc, ct, client_cipher) = seal_request(keypair.public_key_bytes(), b"hi").unwrap();
        let (_opened, mut server_cipher) = keypair.open_request(&enc, &ct).unwrap();

        let head_json = serde_json::to_vec(&InnerResponseHead {
            status: 200,
            headers: BTreeMap::new(),
            padding_enabled: true,
        })
        .unwrap();
        let mut wire = encode_encrypted_frame(
            &mut server_cipher,
            FrameType::ResponseHead,
            &head_json,
            0,
        )
        .unwrap();
        wire.extend(
            encode_encrypted_frame(&mut server_cipher, FrameType::DataChunk, b"partial", 256)
                .unwrap(),
        );
        let mut decoder = StreamFrameDecoder::new(client_cipher);
        decoder.push_bytes(&wire).unwrap();
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn detects_reordered_or_tampered_frames() {
        let keypair = EnclaveKeypair::generate();
        let (enc, ct, client_cipher) = seal_request(keypair.public_key_bytes(), b"hi").unwrap();
        let (_opened, mut server_cipher) = keypair.open_request(&enc, &ct).unwrap();

        let head_json = serde_json::to_vec(&InnerResponseHead {
            status: 200,
            headers: BTreeMap::new(),
            padding_enabled: false,
        })
        .unwrap();
        let f0 = encode_encrypted_frame(
            &mut server_cipher,
            FrameType::ResponseHead,
            &head_json,
            0,
        )
        .unwrap();
        let f1 =
            encode_encrypted_frame(&mut server_cipher, FrameType::DataChunk, b"first", 0).unwrap();
        let f2 =
            encode_encrypted_frame(&mut server_cipher, FrameType::DataChunk, b"second", 0).unwrap();

        let mut decoder = StreamFrameDecoder::new(client_cipher);
        decoder.push_bytes(&f0).unwrap();
        // Reordering f2 before f1 MUST fail AEAD decryption due to seq nonce/AAD mismatch
        assert!(decoder.push_bytes(&f2).is_err());
        assert!(!f1.is_empty());
    }

    #[test]
    fn report_data_and_gpu_nonce_binding_is_deterministic() {
        let pk = [7u8; 32];
        let nonce = [9u8; 32];
        let rd1 = compute_report_data(&pk, "Qwen/Qwen3-32B", "sha256:abc", &nonce);
        let rd2 = compute_report_data(&pk, "Qwen/Qwen3-32B", "sha256:abc", &nonce);
        let rd3 = compute_report_data(&pk, "Qwen/Qwen3-32B", "sha256:def", &nonce);
        assert_eq!(rd1, rd2);
        assert_ne!(rd1, rd3);
        assert_ne!(compute_gpu_nonce(&rd1), compute_gpu_nonce(&rd3));
    }
}
