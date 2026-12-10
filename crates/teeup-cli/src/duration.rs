use anyhow::{Result, bail};

/// Parses a human-friendly duration string into seconds.
/// Examples: `"0"` -> 0, `"30s"` -> 30, `"15m"` -> 900, `"2h"` -> 7200, `"1h30m"` -> 5400, `"90"` -> 90.
pub fn parse_duration_secs(input: &str) -> Result<u64> {
    let s = input.trim();
    if s.is_empty() {
        bail!("empty duration string");
    }
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return Ok(0);
    }
    if let Ok(raw) = s.parse::<u64>() {
        return Ok(raw);
    }

    let mut total: u64 = 0;
    let mut num_buf = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            num_buf.push(ch);
            continue;
        }
        if num_buf.is_empty() {
            bail!("invalid duration '{input}': unexpected '{ch}'");
        }
        let val: u64 = num_buf
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid number in duration '{input}'"))?;
        num_buf.clear();

        let mult: u64 = match ch {
            's' | 'S' => 1,
            'm' | 'M' => 60,
            'h' | 'H' => 3600,
            'd' | 'D' => 86400,
            _ => bail!("unsupported duration unit '{ch}' in '{input}' (use s, m, h, d)"),
        };
        total = total
            .checked_add(val.saturating_mul(mult))
            .ok_or_else(|| anyhow::anyhow!("duration overflow in '{input}'"))?;
    }

    if !num_buf.is_empty() {
        bail!("trailing number without unit in duration '{input}'");
    }

    Ok(total)
}

pub fn format_duration_secs(secs: u64) -> String {
    if secs == 0 {
        return "disabled".to_string();
    }
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    let mut out = String::new();
    if h > 0 {
        out.push_str(&format!("{h}h"));
    }
    if m > 0 {
        out.push_str(&format!("{m}m"));
    }
    if s > 0 || out.is_empty() {
        out.push_str(&format!("{s}s"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_human_durations() {
        assert_eq!(parse_duration_secs("0").unwrap(), 0);
        assert_eq!(parse_duration_secs("off").unwrap(), 0);
        assert_eq!(parse_duration_secs("45s").unwrap(), 45);
        assert_eq!(parse_duration_secs("15m").unwrap(), 900);
        assert_eq!(parse_duration_secs("1h30m").unwrap(), 5400);
        assert_eq!(parse_duration_secs("2h").unwrap(), 7200);
        assert!(parse_duration_secs("15x").is_err());
    }
}
