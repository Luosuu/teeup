use std::collections::BTreeMap;

use bytes::{Buf, BufMut, BytesMut};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, Zeroizing};

use crate::{
    crypto::StreamCipher,
    error::{ProtocolError, Result},
};

/// Upper bound on a single encrypted frame ciphertext to guard against memory exhaustion DoS (16 MiB).
pub const MAX_FRAME_LEN: usize = 16 * 1024 * 1024;

/// Safe maximum plaintext chunk size per `DataChunk` frame so padding + 16B GCM tag never exceed `MAX_FRAME_LEN`.
pub const MAX_PLAINTEXT_CHUNK_LEN: usize = 1024 * 1024;

/// Maximum allowed padding block granularity (64 KiB).
pub const MAX_PADDING_BLOCK: usize = 64 * 1024;

/// Inner HTTP request encrypted inside the HPKE request body.
/// Hides endpoint path, prompt payload, sensitive headers, and requested padding granularity
/// from any intermediary (MITM cannot strip padding via unauthenticated outer HTTP headers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerHttpRequest {
    pub method: String,
    pub path_and_query: String,
    pub headers: BTreeMap<String, String>,
    /// Base64-encoded raw request body bytes.
    pub body_b64: String,
    /// Authenticated chunk padding block size requested for encrypted response frames (0 = disabled).
    #[serde(default)]
    pub padding_block: usize,
}

impl Zeroize for InnerHttpRequest {
    fn zeroize(&mut self) {
        self.method.zeroize();
        self.path_and_query.zeroize();
        for (mut key, mut val) in std::mem::take(&mut self.headers) {
            key.zeroize();
            val.zeroize();
        }
        self.body_b64.zeroize();
        self.padding_block.zeroize();
    }
}

impl Drop for InnerHttpRequest {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// First encrypted frame (`seq == 0`) returned by the enclave gateway describing upstream HTTP
/// status, headers, and authenticated padding mode for subsequent `DataChunk` frames.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerResponseHead {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub padding_enabled: bool,
}

/// Authenticated frame types carried over the encrypted response stream.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    ResponseHead = 0x01,
    DataChunk = 0x02,
    EndOfStream = 0x03,
    Error = 0x04,
}

impl TryFrom<u8> for FrameType {
    type Error = ProtocolError;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0x01 => Ok(Self::ResponseHead),
            0x02 => Ok(Self::DataChunk),
            0x03 => Ok(Self::EndOfStream),
            0x04 => Ok(Self::Error),
            other => Err(ProtocolError::InvalidFrameType(other)),
        }
    }
}

/// Pads arbitrary bytes to a multiple of `block_size` (if `block_size > 1`) to mitigate
/// token-length / packet-size traffic analysis side channels.
///
/// Format: `[orig_len: u32 BE][raw bytes][zero padding]`
pub fn pad_payload(data: &[u8], block_size: usize) -> Vec<u8> {
    let orig_len = data.len();
    let base_len = 4 + orig_len;
    let total_len = if block_size > 1 {
        let rem = base_len % block_size;
        if rem == 0 {
            base_len
        } else {
            base_len + (block_size - rem)
        }
    } else {
        base_len
    };

    let mut out = vec![0u8; total_len];
    out[..4].copy_from_slice(&(orig_len as u32).to_be_bytes());
    out[4..4 + orig_len].copy_from_slice(data);
    out
}

/// Removes padding applied by [`pad_payload`].
pub fn unpad_payload(padded: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
    if padded.len() < 4 {
        return Err(ProtocolError::MalformedPadding);
    }
    let orig_len = u32::from_be_bytes([padded[0], padded[1], padded[2], padded[3]]) as usize;
    if 4 + orig_len > padded.len() {
        return Err(ProtocolError::MalformedPadding);
    }
    Ok(Zeroizing::new(padded[4..4 + orig_len].to_vec()))
}

/// Wire format of each frame:
/// `[frame_type: u8][ciphertext_len: u32 BE][ciphertext: ciphertext_len bytes]`
///
/// `frame_type` is also authenticated in the AES-GCM AAD together with `seq`.
pub fn encode_encrypted_frame(
    cipher: &mut StreamCipher,
    frame_type: FrameType,
    plaintext: &[u8],
    padding_block_size: usize,
) -> Result<Vec<u8>> {
    let capped_block = padding_block_size.min(MAX_PADDING_BLOCK);
    // Pre-check bounds before allocating padding or encrypting.
    let estimated_max = plaintext.len().saturating_add(4 + capped_block + 16);
    if estimated_max > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge {
            size: estimated_max,
            max: MAX_FRAME_LEN,
        });
    }

    let body = if matches!(frame_type, FrameType::DataChunk) && capped_block > 0 {
        Zeroizing::new(pad_payload(plaintext, capped_block))
    } else {
        Zeroizing::new(plaintext.to_vec())
    };

    let ciphertext = cipher.encrypt_frame_payload(frame_type as u8, &body)?;
    if ciphertext.len() > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge {
            size: ciphertext.len(),
            max: MAX_FRAME_LEN,
        });
    }

    let mut wire = Vec::with_capacity(1 + 4 + ciphertext.len());
    wire.put_u8(frame_type as u8);
    wire.put_u32(ciphertext.len() as u32);
    wire.extend_from_slice(&ciphertext);
    Ok(wire)
}

#[derive(Debug)]
pub enum DecodedFrame {
    ResponseHead(InnerResponseHead),
    DataChunk(Zeroizing<Vec<u8>>),
    EndOfStream,
    Error(String),
}

/// Stateful incremental decoder for encrypted response streams.
///
/// Enforces strict frame state machine:
/// - First frame MUST be `ResponseHead` (which authenticates `padding_enabled`) or `Error`.
/// - Duplicate `ResponseHead` or pre-head `DataChunk` is rejected immediately (prevents OOM DoS).
/// - Authenticated `EndOfStream` is mandatory before EOF (prevents truncation attacks).
pub struct StreamFrameDecoder {
    cipher: StreamCipher,
    buf: BytesMut,
    head_seen: bool,
    padding_enabled: bool,
    eos_seen: bool,
}

impl StreamFrameDecoder {
    pub fn new(cipher: StreamCipher) -> Self {
        Self {
            cipher,
            buf: BytesMut::new(),
            head_seen: false,
            padding_enabled: false,
            eos_seen: false,
        }
    }

    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<DecodedFrame>> {
        if self.eos_seen && !chunk.is_empty() {
            return Err(ProtocolError::TrailingDataAfterEos);
        }
        self.buf.extend_from_slice(chunk);

        let mut frames = Vec::new();
        loop {
            if self.buf.len() < 5 {
                break;
            }
            let frame_type_raw = self.buf[0];
            let ct_len =
                u32::from_be_bytes([self.buf[1], self.buf[2], self.buf[3], self.buf[4]]) as usize;

            if ct_len > MAX_FRAME_LEN {
                return Err(ProtocolError::FrameTooLarge {
                    size: ct_len,
                    max: MAX_FRAME_LEN,
                });
            }

            if self.buf.len() < 5 + ct_len {
                break;
            }

            let frame_type = FrameType::try_from(frame_type_raw)?;
            self.buf.advance(5);
            let ct = self.buf.split_to(ct_len);

            let decrypted = self.cipher.decrypt_frame_payload(frame_type as u8, &ct)?;

            match frame_type {
                FrameType::ResponseHead => {
                    if self.head_seen {
                        return Err(ProtocolError::UnexpectedFrameOrder(
                            "duplicate ResponseHead frame",
                        ));
                    }
                    let head: InnerResponseHead = serde_json::from_slice(&decrypted)?;
                    self.head_seen = true;
                    self.padding_enabled = head.padding_enabled;
                    frames.push(DecodedFrame::ResponseHead(head));
                }
                FrameType::DataChunk => {
                    if !self.head_seen {
                        return Err(ProtocolError::UnexpectedFrameOrder(
                            "DataChunk received before ResponseHead",
                        ));
                    }
                    let payload = if self.padding_enabled {
                        unpad_payload(&decrypted)?
                    } else {
                        decrypted
                    };
                    frames.push(DecodedFrame::DataChunk(payload));
                }
                FrameType::Error => {
                    let msg = String::from_utf8_lossy(&decrypted).to_string();
                    frames.push(DecodedFrame::Error(msg));
                }
                FrameType::EndOfStream => {
                    self.eos_seen = true;
                    frames.push(DecodedFrame::EndOfStream);
                    if !self.buf.is_empty() {
                        return Err(ProtocolError::TrailingDataAfterEos);
                    }
                    break;
                }
            }
        }

        Ok(frames)
    }

    /// Must be called when the underlying HTTP body ends to detect truncation attacks.
    pub fn finish(&self) -> Result<()> {
        if !self.eos_seen || !self.buf.is_empty() {
            return Err(ProtocolError::TruncatedStream);
        }
        Ok(())
    }
}
