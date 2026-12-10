use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use hpke::{
    Deserializable, Kem as KemTrait, OpModeR, OpModeS, Serializable, aead::AesGcm256,
    kdf::HkdfSha256, kem::X25519HkdfSha256, setup_receiver, setup_sender,
};
use rand::rngs::OsRng;
use zeroize::{Zeroize, Zeroizing};

use crate::{
    PROTOCOL_VERSION,
    error::{ProtocolError, Result},
};

const HPKE_INFO_CONTEXT: &[u8] = b"teeup-v1:hpke-channel";
const EXPORT_RESP_KEY_LABEL: &[u8] = b"teeup-v1:resp-key";
const EXPORT_RESP_NONCE_LABEL: &[u8] = b"teeup-v1:resp-nonce";

/// Ephemeral X25519 keypair generated in enclave RAM at startup.
/// Private key bytes are zeroized on drop.
pub struct EnclaveKeypair {
    sk_bytes: Zeroizing<[u8; 32]>,
    pk_bytes: [u8; 32],
}

impl EnclaveKeypair {
    pub fn generate() -> Self {
        let mut rng = OsRng;
        let (sk, pk) = X25519HkdfSha256::gen_keypair(&mut rng);
        let mut sk_raw = sk.to_bytes();
        let pk_raw = pk.to_bytes();

        let mut sk_arr = Zeroizing::new([0u8; 32]);
        sk_arr.copy_from_slice(&sk_raw);
        sk_raw.as_mut_slice().zeroize();

        let mut pk_arr = [0u8; 32];
        pk_arr.copy_from_slice(&pk_raw);

        Self {
            sk_bytes: sk_arr,
            pk_bytes: pk_arr,
        }
    }

    pub fn public_key_bytes(&self) -> &[u8; 32] {
        &self.pk_bytes
    }

    /// Decrypts a client HPKE request and derives the paired response streaming cipher.
    pub fn open_request(
        &self,
        encapped_key_bytes: &[u8],
        ciphertext: &[u8],
    ) -> Result<(Zeroizing<Vec<u8>>, StreamCipher)> {
        let sk = <X25519HkdfSha256 as KemTrait>::PrivateKey::from_bytes(&*self.sk_bytes)
            .map_err(|e| ProtocolError::Hpke(e.to_string()))?;
        let encapped_key = <X25519HkdfSha256 as KemTrait>::EncappedKey::from_bytes(encapped_key_bytes)
            .map_err(|_| ProtocolError::InvalidEncappedKey)?;

        let mut receiver_ctx = setup_receiver::<AesGcm256, HkdfSha256, X25519HkdfSha256>(
            &OpModeR::Base,
            &sk,
            &encapped_key,
            HPKE_INFO_CONTEXT,
        )
        .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

        let aad = request_aad(&self.pk_bytes);
        let plaintext = receiver_ctx
            .open(ciphertext, &aad)
            .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

        let mut resp_key = Zeroizing::new([0u8; 32]);
        let mut base_nonce = Zeroizing::new([0u8; 12]);
        receiver_ctx
            .export(EXPORT_RESP_KEY_LABEL, &mut *resp_key)
            .map_err(|e| ProtocolError::Hpke(e.to_string()))?;
        receiver_ctx
            .export(EXPORT_RESP_NONCE_LABEL, &mut *base_nonce)
            .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

        Ok((
            Zeroizing::new(plaintext),
            StreamCipher::new(&resp_key, base_nonce)?,
        ))
    }
}

/// Encrypts a single HTTP request envelope to an attested enclave public key
/// and returns `(encapped_key, ciphertext, response_stream_cipher)`.
pub fn seal_request(
    enclave_pubkey: &[u8; 32],
    plaintext: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, StreamCipher)> {
    let pk = <X25519HkdfSha256 as KemTrait>::PublicKey::from_bytes(enclave_pubkey)
        .map_err(|_| ProtocolError::InvalidPublicKey)?;

    let mut rng = OsRng;
    let (encapped_key, mut sender_ctx) =
        setup_sender::<AesGcm256, HkdfSha256, X25519HkdfSha256, _>(
            &OpModeS::Base,
            &pk,
            HPKE_INFO_CONTEXT,
            &mut rng,
        )
        .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

    let aad = request_aad(enclave_pubkey);
    let ciphertext = sender_ctx
        .seal(plaintext, &aad)
        .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

    let mut resp_key = Zeroizing::new([0u8; 32]);
    let mut base_nonce = Zeroizing::new([0u8; 12]);
    sender_ctx
        .export(EXPORT_RESP_KEY_LABEL, &mut *resp_key)
        .map_err(|e| ProtocolError::Hpke(e.to_string()))?;
    sender_ctx
        .export(EXPORT_RESP_NONCE_LABEL, &mut *base_nonce)
        .map_err(|e| ProtocolError::Hpke(e.to_string()))?;

    Ok((
        encapped_key.to_bytes().to_vec(),
        ciphertext,
        StreamCipher::new(&resp_key, base_nonce)?,
    ))
}

fn request_aad(enclave_pubkey: &[u8; 32]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(PROTOCOL_VERSION.len() + 8 + 32);
    aad.extend_from_slice(PROTOCOL_VERSION.as_bytes());
    aad.extend_from_slice(b":request");
    aad.extend_from_slice(enclave_pubkey);
    aad
}

/// Symmetric AES-256-GCM streaming cipher exported from the HPKE request context.
/// Caches the expanded AES-256-GCM key schedule (zeroized on drop via `aes-gcm/zeroize`),
/// uses monotonically increasing sequence numbers XORed into the 96-bit base nonce,
/// and binds `(seq, frame_type)` into AAD to prevent reordering, replay, or type confusion.
pub struct StreamCipher {
    cipher: Aes256Gcm,
    base_nonce: Zeroizing<[u8; 12]>,
    seq: u64,
}

impl StreamCipher {
    pub fn new(key: &[u8; 32], base_nonce: Zeroizing<[u8; 12]>) -> Result<Self> {
        let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| ProtocolError::Aead)?;
        Ok(Self {
            cipher,
            base_nonce,
            seq: 0,
        })
    }

    fn next_nonce_and_aad(&mut self, frame_type: u8) -> Result<([u8; 12], [u8; 9])> {
        let seq = self.seq;
        self.seq = self
            .seq
            .checked_add(1)
            .ok_or(ProtocolError::SequenceOverflow)?;

        let mut nonce = *self.base_nonce;
        let seq_bytes = seq.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= seq_bytes[i];
        }

        let mut aad = [0u8; 9];
        aad[..8].copy_from_slice(&seq_bytes);
        aad[8] = frame_type;

        Ok((nonce, aad))
    }

    pub fn encrypt_frame_payload(&mut self, frame_type: u8, plaintext: &[u8]) -> Result<Vec<u8>> {
        let (mut nonce_bytes, aad) = self.next_nonce_and_aad(frame_type)?;
        let ciphertext = self
            .cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|_| ProtocolError::Aead)?;
        nonce_bytes.zeroize();
        Ok(ciphertext)
    }

    pub fn decrypt_frame_payload(
        &mut self,
        frame_type: u8,
        ciphertext: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>> {
        let (mut nonce_bytes, aad) = self.next_nonce_and_aad(frame_type)?;
        let plaintext = self
            .cipher
            .decrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: ciphertext,
                    aad: &aad,
                },
            )
            .map_err(|_| ProtocolError::Aead)?;
        nonce_bytes.zeroize();
        Ok(Zeroizing::new(plaintext))
    }
}
