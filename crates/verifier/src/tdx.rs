use base64::{Engine, engine::general_purpose::STANDARD as B64};
use dcap_qvl::{
    QuoteCollateralV3,
    collateral::CollateralClient,
    configs::DefaultConfig,
    verify::{QuoteVerifier, VerifiedReport},
};
use serde::Deserialize;
use sha2::{Digest, Sha384};
use teeup_protocol::now_unix_secs;

use crate::error::{Result, VerifyError};

/// Default PCCS endpoint used for Intel TDX DCAP collateral retrieval.
pub const DEFAULT_PCCS_URL: &str = dcap_qvl::PHALA_PCCS_URL;

/// Verified Intel TDX measurements extracted strictly from a cryptographically verified quote.
#[derive(Debug, Clone)]
pub struct VerifiedTdxQuote {
    pub tcb_status: String,
    pub advisory_ids: Vec<String>,
    pub mrtd_hex: String,
    pub rtmr0_hex: String,
    pub rtmr1_hex: String,
    pub rtmr2_hex: String,
    pub rtmr3_hex: String,
    pub report_data: [u8; 64],
    /// If a dstack event log was supplied and its SHA-384 replay matched hardware `rtmr3`,
    /// this holds the verified, normalized lowercase `compose-hash` event payload.
    pub verified_compose_hash: Option<String>,
}

impl VerifiedTdxQuote {
    /// Canonical composite measurement ALWAYS anchored to firmware/kernel/OS boot registers
    /// (`mrtd`, `rtmr0`, `rtmr1`, `rtmr2`) in addition to `rtmr3` / verified `compose-hash`.
    ///
    /// Anchoring all boot registers prevents an attacker running a self-controlled TDX VM
    /// (with root/SSH access) from forging an arbitrary `RTMR3` `compose-hash` extension.
    pub fn canonical_measurement(&self) -> String {
        match &self.verified_compose_hash {
            Some(compose) => format!(
                "tdx:mrtd={}:rtmr0={}:rtmr1={}:rtmr2={}:compose={}",
                self.mrtd_hex, self.rtmr0_hex, self.rtmr1_hex, self.rtmr2_hex, compose
            ),
            None => format!(
                "tdx:mrtd={}:rtmr0={}:rtmr1={}:rtmr2={}:rtmr3={}",
                self.mrtd_hex, self.rtmr0_hex, self.rtmr1_hex, self.rtmr2_hex, self.rtmr3_hex
            ),
        }
    }
}

/// Policy knobs for Intel TDX DCAP quote verification.
#[derive(Debug, Clone)]
pub struct TdxVerifyConfig {
    /// PCCS / Intel PCS URL for fetching PCK CRLs, TCB Info, and QE Identity.
    pub pccs_url: String,
    /// Allowed Intel TCB status strings (default: `UpToDate`, `SWHardeningNeeded`).
    pub allowed_tcb_statuses: Vec<String>,
    /// Reject quotes with TD DEBUG attribute set (MUST stay `false` in production).
    pub allow_debug_td: bool,
}

impl Default for TdxVerifyConfig {
    fn default() -> Self {
        Self {
            pccs_url: DEFAULT_PCCS_URL.to_string(),
            allowed_tcb_statuses: vec![
                "UpToDate".to_string(),
                "SWHardeningNeeded".to_string(),
            ],
            allow_debug_td: false,
        }
    }
}

/// Verifies an Intel TDX DCAP quote (v4/v5) against Intel's root CA trust chain using `dcap-qvl`,
/// fetching collateral online from PCCS / Intel PCS.
pub async fn verify_tdx_quote_online(
    quote_b64: &str,
    event_log_json: Option<&str>,
    expected_report_data: &[u8; 64],
    config: &TdxVerifyConfig,
) -> Result<VerifiedTdxQuote> {
    let raw_quote = B64
        .decode(quote_b64)
        .map_err(|e| VerifyError::MalformedQuote(format!("invalid base64 TDX quote: {e}")))?;

    let client = CollateralClient::with_default_http(config.pccs_url.clone()).map_err(|e| {
        VerifyError::InvalidSignature(format!("failed to initialize PCCS collateral client: {e}"))
    })?;
    let collateral = client.fetch(&raw_quote).await.map_err(|e| {
        VerifyError::InvalidSignature(format!(
            "failed to fetch Intel DCAP collateral from '{}': {e}",
            config.pccs_url
        ))
    })?;

    verify_tdx_quote_with_collateral(
        &raw_quote,
        &collateral,
        now_unix_secs(),
        event_log_json,
        expected_report_data,
        config,
    )
}

/// Offline-capable Intel TDX DCAP cryptographic verification (usable with cached collateral or unit tests).
pub fn verify_tdx_quote_with_collateral(
    raw_quote: &[u8],
    collateral: &QuoteCollateralV3,
    now_secs: u64,
    event_log_json: Option<&str>,
    expected_report_data: &[u8; 64],
    config: &TdxVerifyConfig,
) -> Result<VerifiedTdxQuote> {
    let verified: VerifiedReport = QuoteVerifier::<DefaultConfig>::new_prod()
        .allow_debug(config.allow_debug_td)
        .verify(raw_quote, collateral, now_secs)
        .map_err(|e| VerifyError::InvalidSignature(format!("Intel TDX DCAP verification failed: {e}")))?;

    if !config
        .allowed_tcb_statuses
        .iter()
        .any(|s| s == &verified.status)
    {
        return Err(VerifyError::InvalidSignature(format!(
            "Intel TDX TCB status '{}' rejected by policy (allowed: {:?}, advisories: {:?})",
            verified.status, config.allowed_tcb_statuses, verified.advisory_ids
        )));
    }

    let td10 = verified.report.as_td10().ok_or_else(|| {
        VerifyError::MalformedQuote(
            "verified DCAP quote is not an Intel TDX report (SGX quote rejected)".to_string(),
        )
    })?;

    if &td10.report_data != expected_report_data {
        return Err(VerifyError::QuoteReportDataMismatch);
    }

    let verified_compose_hash = match event_log_json {
        Some(raw_log) if !raw_log.trim().is_empty() => {
            verify_dstack_rtmr3_event_log(raw_log, &td10.rt_mr3)?
        }
        _ => None,
    };

    Ok(VerifiedTdxQuote {
        tcb_status: verified.status,
        advisory_ids: verified.advisory_ids,
        mrtd_hex: hex::encode(td10.mr_td),
        rtmr0_hex: hex::encode(td10.rt_mr0),
        rtmr1_hex: hex::encode(td10.rt_mr1),
        rtmr2_hex: hex::encode(td10.rt_mr2),
        rtmr3_hex: hex::encode(td10.rt_mr3),
        report_data: td10.report_data,
        verified_compose_hash,
    })
}

/// dstack / Intel TDX RTMR event log entry.
#[derive(Debug, Deserialize)]
pub struct RtmrEventEntry {
    pub imr: u32,
    pub event_type: u32,
    pub digest: String,
    pub event: String,
    #[serde(default)]
    pub event_payload: String,
}

/// Cryptographically replays `imr == 3` events from a dstack event log using SHA-384 RTMR
/// extension (`mr_next = SHA384(mr_prev || digest_48B)`) and verifies the final value matches
/// the hardware-signed `rtmr3` register byte-for-byte.
///
/// Security invariants:
/// - Every `imr == 3` event digest MUST be strictly 48 bytes (SHA-384).
/// - Duplicate `compose-hash` events are rejected (prevents runtime overwrite attacks).
/// - `compose-hash` payload MUST match `SHA-384(event_type_le4 || ":" || "compose-hash" || ":" || payload_bytes)`.
pub fn verify_dstack_rtmr3_event_log(
    event_log_json: &str,
    hardware_rtmr3: &[u8; 48],
) -> Result<Option<String>> {
    let entries: Vec<RtmrEventEntry> = serde_json::from_str(event_log_json)
        .map_err(|e| VerifyError::MalformedQuote(format!("invalid TDX event_log JSON: {e}")))?;

    let mut mr = [0u8; 48];
    let mut compose_hash: Option<String> = None;

    for entry in entries.into_iter().filter(|e| e.imr == 3) {
        let digest_bytes = hex::decode(entry.digest.trim_start_matches("0x"))
            .map_err(|e| VerifyError::MalformedQuote(format!("invalid event_log digest hex: {e}")))?;
        let digest_arr: [u8; 48] = digest_bytes.try_into().map_err(|v: Vec<u8>| {
            VerifyError::MalformedQuote(format!(
                "RTMR3 event_log digest must be strictly 48 bytes (SHA-384), got {} bytes",
                v.len()
            ))
        })?;

        if entry.event == "compose-hash" {
            if compose_hash.is_some() {
                return Err(VerifyError::MalformedQuote(
                    "duplicate compose-hash event in RTMR3 event_log (possible overwrite attack)"
                        .to_string(),
                ));
            }
            let lower_payload = entry.event_payload.trim().to_ascii_lowercase();
            let normalized_payload = lower_payload
                .strip_prefix("0x")
                .unwrap_or(&lower_payload)
                .to_string();
            let payload_bytes = hex::decode(&normalized_payload).map_err(|e| {
                VerifyError::MalformedQuote(format!(
                    "compose-hash event_payload must be valid hex: {e}"
                ))
            })?;

            let mut ev_hasher = Sha384::new();
            ev_hasher.update(entry.event_type.to_le_bytes());
            ev_hasher.update(b":");
            ev_hasher.update(entry.event.as_bytes());
            ev_hasher.update(b":");
            ev_hasher.update(&payload_bytes);
            let computed_digest: [u8; 48] = ev_hasher.finalize().into();

            if computed_digest != digest_arr {
                // Fail-closed: payload commitment does not match its recorded SHA-384 digest.
                return Err(VerifyError::MalformedQuote(
                    "dstack compose-hash event_payload does not match its SHA-384 digest"
                        .to_string(),
                ));
            }
            compose_hash = Some(normalized_payload);
        }

        let mut ext = Sha384::new();
        ext.update(mr);
        ext.update(digest_arr);
        mr = ext.finalize().into();
    }

    if &mr != hardware_rtmr3 {
        return Err(VerifyError::MalformedQuote(format!(
            "RTMR3 event_log replay mismatch: replayed={}, hardware={}",
            hex::encode(mr),
            hex::encode(hardware_rtmr3)
        )));
    }

    Ok(compose_hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compose_event_digest(event_type: u32, payload_hex: &str) -> [u8; 48] {
        let payload_bytes = hex::decode(payload_hex).unwrap();
        let mut h = Sha384::new();
        h.update(event_type.to_le_bytes());
        h.update(b":");
        h.update(b"compose-hash");
        h.update(b":");
        h.update(&payload_bytes);
        h.finalize().into()
    }

    fn extend(prev: [u8; 48], digest: [u8; 48]) -> [u8; 48] {
        let mut ext = Sha384::new();
        ext.update(prev);
        ext.update(digest);
        ext.finalize().into()
    }

    #[test]
    fn rtmr3_event_log_replay_verifies_dstack_compose_hash_and_blocks_overwrites() {
        let compose_hash_hex = "aabbccddeeff00112233445566778899";
        let event_type: u32 = 0x0800_0001;
        let ev_digest = compose_event_digest(event_type, compose_hash_hex);
        let expected_rtmr3 = extend([0u8; 48], ev_digest);

        let log_json = serde_json::json!([
            {
                "imr": 3,
                "event_type": event_type,
                "digest": hex::encode(ev_digest),
                "event": "compose-hash",
                "event_payload": format!("0x{}", compose_hash_hex.to_uppercase())
            }
        ])
        .to_string();

        let verified = verify_dstack_rtmr3_event_log(&log_json, &expected_rtmr3).unwrap();
        assert_eq!(verified.as_deref(), Some(compose_hash_hex));

        // P0-1 regression: Duplicate compose-hash overwrite attack MUST be rejected
        let second_hash = "11223344556677889900aabbccddeeff";
        let ev_digest2 = compose_event_digest(event_type, second_hash);
        let rtmr3_dup = extend(expected_rtmr3, ev_digest2);
        let dup_log = serde_json::json!([
            {
                "imr": 3,
                "event_type": event_type,
                "digest": hex::encode(ev_digest),
                "event": "compose-hash",
                "event_payload": compose_hash_hex
            },
            {
                "imr": 3,
                "event_type": event_type,
                "digest": hex::encode(ev_digest2),
                "event": "compose-hash",
                "event_payload": second_hash
            }
        ])
        .to_string();
        let err = verify_dstack_rtmr3_event_log(&dup_log, &rtmr3_dup)
            .unwrap_err()
            .to_string();
        assert!(err.contains("duplicate compose-hash"), "got: {err}");

        // Short (<48B) digest MUST be rejected
        let short_log = serde_json::json!([
            {
                "imr": 3,
                "event_type": event_type,
                "digest": "deadbeef",
                "event": "other",
                "event_payload": ""
            }
        ])
        .to_string();
        assert!(verify_dstack_rtmr3_event_log(&short_log, &expected_rtmr3).is_err());

        // Tampered hardware RTMR3 MUST be rejected
        let mut bad_rtmr3 = expected_rtmr3;
        bad_rtmr3[0] ^= 0x01;
        assert!(verify_dstack_rtmr3_event_log(&log_json, &bad_rtmr3).is_err());
    }

    #[test]
    fn canonical_measurement_always_anchors_mrtd_and_rtmr0_to_2() {
        let q1 = VerifiedTdxQuote {
            tcb_status: "UpToDate".into(),
            advisory_ids: vec![],
            mrtd_hex: "aa".repeat(48),
            rtmr0_hex: "00".repeat(48),
            rtmr1_hex: "11".repeat(48),
            rtmr2_hex: "22".repeat(48),
            rtmr3_hex: "33".repeat(48),
            report_data: [0u8; 64],
            verified_compose_hash: Some("deadbeef".into()),
        };
        let mut q2 = q1.clone();
        q2.mrtd_hex = "bb".repeat(48); // Attacker's rogue TDX VM with same forged compose-hash

        assert_ne!(q1.canonical_measurement(), q2.canonical_measurement());
        assert!(q1.canonical_measurement().contains("mrtd="));
        assert!(q1.canonical_measurement().contains("rtmr2="));
        assert!(q1.canonical_measurement().contains("compose=deadbeef"));
    }
}
