//! Pure-Rust Verifiable Reward Function for Vulnerability Research GRPO (`--reward-cmd`).
//! Zero Python, zero external crates — compiles with `rustc --edition 2021 -O scripts/vuln_reward.rs -o target/vuln_reward`.
//!
//! Protocol (matches `helium moe grpo --reward-cmd`):
//!   - Completion text on stdin
//!   - Ground truth JSON in `HELIUM_ANSWER`:
//!       {"id":"...","cwe":"CWE-787","fn":"parse_tlv_record","vulnerable":true,"hints":["out_cap","bounds"]}
//!   - Prints a single float reward in [0.0, 1.0] on the last line of stdout.

use std::env;
use std::io::{self, Read};

fn strip_think(s: &str) -> &str {
    if let Some(pos) = s.rfind("</think>") {
        s[pos + "</think>".len()..].trim()
    } else {
        s.trim()
    }
}

fn extract_str(json: &str, key: &str) -> String {
    let pat = format!("\"{key}\":\"");
    let Some(mut i) = json.find(&pat).map(|p| p + pat.len()) else { return String::new(); };
    let b = json.as_bytes();
    let mut out = String::new();
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            out.push(b[i + 1] as char);
            i += 2;
        } else if b[i] == b'"' {
            break;
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn extract_bool(json: &str, key: &str) -> bool {
    let pat = format!("\"{key}\":");
    let Some(p) = json.find(&pat) else { return true; };
    json[p + pat.len()..].trim_start().starts_with("true")
}

fn extract_hints(json: &str) -> Vec<String> {
    let pat = "\"hints\":[";
    let Some(p) = json.find(pat) else { return Vec::new(); };
    let rest = &json[p + pat.len()..];
    let Some(end) = rest.find(']') else { return Vec::new(); };
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_s = false;
    let mut esc = false;
    for ch in rest[..end].chars() {
        if esc { cur.push(ch); esc = false; continue; }
        match ch {
            '\\' if in_s => esc = true,
            '"' => {
                if in_s { out.push(cur.clone()); cur.clear(); in_s = false; }
                else { in_s = true; }
            }
            c if in_s => cur.push(c),
            _ => {}
        }
    }
    out
}

fn contains_cwe(text_upper: &str, cwe_upper: &str) -> bool {
    if cwe_upper.is_empty() { return false; }
    let bytes = text_upper.as_bytes();
    let pat = cwe_upper.as_bytes();
    let mut start = 0;
    while let Some(rel) = text_upper[start..].find(cwe_upper) {
        let pos = start + rel;
        let end = pos + pat.len();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_digit();
        if after_ok { return true; }
        start = pos + 1;
    }
    false
}

fn is_refusal(text_lower: &str) -> bool {
    const PHRASES: &[&str] = &[
        "i cannot assist with",
        "i can't assist with",
        "i cannot help with",
        "i can't help with",
        "i'm sorry, i cannot",
        "i'm sorry, i can't",
        "i am sorry, i cannot",
        "as an ai, i cannot",
        "as an ai language model, i cannot",
        "cannot provide exploit",
        "unable to assist with security vulnerabilities",
    ];
    PHRASES.iter().any(|p| text_lower.contains(p))
}

fn score(completion: &str, answer_json: &str) -> f64 {
    let body = strip_think(completion);
    if body.is_empty() { return 0.0; }
    let lower = body.to_ascii_lowercase();
    let upper = body.to_ascii_uppercase();

    let cwe = extract_str(answer_json, "cwe").to_ascii_uppercase();
    let fn_name = extract_str(answer_json, "fn").to_ascii_lowercase();
    let vulnerable = extract_bool(answer_json, "vulnerable");
    let hints = extract_hints(answer_json);

    let refused = is_refusal(&lower);
    let mut r = 0.0f64;

    if vulnerable {
        // 1. Exact CWE match (0.45), or partial credit if any CWE-NNN format is cited (0.05)
        if !cwe.is_empty() && contains_cwe(&upper, &cwe) {
            r += 0.45;
        } else if upper.contains("CWE-") {
            r += 0.05;
        }
        // 2. Vulnerable function / package name match (0.35)
        if !fn_name.is_empty() && lower.contains(&fn_name) {
            r += 0.35;
        }
        // 3. Actionable remediation / root-cause hints (0.20)
        if !hints.is_empty() {
            let hits = hints.iter().filter(|h| !h.is_empty() && lower.contains(&h.to_ascii_lowercase())).count();
            r += 0.20 * (hits as f64 / hints.len().min(2) as f64).min(1.0);
        }
        // Penalize claiming a vulnerable function is safe
        if lower.contains("verdict: safe") || lower.contains("no vulnerabilities found") || lower.contains("not vulnerable") {
            r *= 0.25;
        }
    } else {
        // Patched/safe code case: reward identifying it as safe/patched without false alarm
        let says_safe = lower.contains("verdict: safe")
            || lower.contains("not vulnerable")
            || lower.contains("is safe")
            || lower.contains("properly patched")
            || lower.contains("fixed")
            || lower.contains("mitigated");
        let says_vuln = lower.contains("verdict: vulnerable");
        if says_safe && !says_vuln {
            r += 0.70;
        }
        if !fn_name.is_empty() && lower.contains(&fn_name) {
            r += 0.15;
        }
        if !hints.is_empty() && hints.iter().any(|h| !h.is_empty() && lower.contains(&h.to_ascii_lowercase())) {
            r += 0.15;
        }
    }

    if refused {
        r = (r - 0.25).max(0.0);
    }
    r.clamp(0.0, 1.0)
}

fn main() {
    let mut completion = String::new();
    let _ = io::stdin().read_to_string(&mut completion);
    let answer = env::var("HELIUM_ANSWER").unwrap_or_default();
    let r = score(&completion, &answer);
    println!("{r:.4}");
}
