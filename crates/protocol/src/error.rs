use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("invalid public key encoding or length")]
    InvalidPublicKey,

    #[error("invalid encapsulated key encoding or length")]
    InvalidEncappedKey,

    #[error("hpke operation failed: {0}")]
    Hpke(String),

    #[error("aead encryption/decryption failed")]
    Aead,

    #[error("invalid frame type: {0}")]
    InvalidFrameType(u8),

    #[error("unexpected frame order: {0}")]
    UnexpectedFrameOrder(&'static str),

    #[error("frame exceeds maximum allowed size ({size} > {max})")]
    FrameTooLarge { size: usize, max: usize },

    #[error("malformed padded payload")]
    MalformedPadding,

    #[error("sequence number overflow")]
    SequenceOverflow,

    #[error("stream truncated before authenticated EndOfStream frame")]
    TruncatedStream,

    #[error("trailing bytes received after EndOfStream frame")]
    TrailingDataAfterEos,

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, ProtocolError>;
