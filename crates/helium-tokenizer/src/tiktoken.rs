//! Pure-Rust TikToken (`tiktoken.model`) BPE tokenizer loader for Kimi / Moonlight / OpenAI-style vocabularies.
//!
//! Reads base64-encoded `<token_bytes> <rank>` lines from `tiktoken.model`, merges special tokens from
//! a sibling `tokenizer_config.json` (`added_tokens_decoder`), and runs exact TikToken lowest-rank BPE
//! with the Kimi / o200k-style Unicode pre-tokenizer regex — zero external crates.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Parsed TikToken BPE tokenizer (`tiktoken.model` + optional `tokenizer_config.json` specials).
#[derive(Clone, Debug)]
pub struct TikTokenTokenizer {
    /// Raw byte sequence for each token ID (`0..vocab.len()`).
    pub vocab: Vec<Vec<u8>>,
    /// Exact byte-sequence -> rank map for base BPE tokens.
    pub mergeable_ranks: HashMap<Vec<u8>, u32>,
    /// Special/added token string -> token ID.
    pub token_to_id: HashMap<String, i32>,
    /// Added/special tokens sorted by descending string length for greedy matching.
    pub added_tokens: Vec<(String, i32)>,
    pub bos_id: i32,
    pub eos_id: i32,
    pub im_start_id: Option<i32>,
    pub im_end_id: Option<i32>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4 + 1);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return Err(format!("tiktoken: invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[inline]
fn is_han(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0x2CEB0..=0x2EBEF
            | 0x2F800..=0x2FA1F
            | 0x30000..=0x323AF
    )
}

/// Non-Han uppercase/titlecase/modifier/other letter or combining mark (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]`).
#[inline]
fn is_upper_or_other_letter(c: char) -> bool {
    !is_han(c) && (c.is_uppercase() || (c.is_alphabetic() && !c.is_lowercase()))
}

/// Non-Han lowercase/modifier/other letter (`[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]`).
#[inline]
fn is_lower_or_other_letter(c: char) -> bool {
    !is_han(c) && (c.is_lowercase() || (c.is_alphabetic() && !c.is_uppercase()))
}

#[inline]
fn match_contraction(cs: &[(usize, char)], start: usize) -> usize {
    let n = cs.len();
    if start >= n || cs[start].1 != '\'' {
        return 0;
    }
    for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
        let k = suf.len();
        if start + 1 + k <= n
            && (0..k).all(|j| cs[start + 1 + j].1.to_ascii_lowercase() == suf.as_bytes()[j] as char)
        {
            return 1 + k;
        }
    }
    0
}

/// Pre-tokenize text according to Kimi's `TikTokenTokenizer.pat_str`:
/// `[\p{Han}]+ | [^\r\n\p{L}\p{N}]?[upper]*[lower]+(contraction)? | [^\r\n\p{L}\p{N}]?[upper]+[lower]*(contraction)? | \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
pub fn kimi_pretokenize(text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| -> char { cs[i].1 };
    let off = |i: usize| -> usize { if i < n { cs[i].0 } else { text.len() } };
    let is_l = |c: char| c.is_alphabetic();
    let is_n = |c: char| c.is_numeric();
    let is_s = |c: char| c.is_whitespace();
    let is_nl = |c: char| c == '\r' || c == '\n';

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = at(i);
        let mut end = None;

        // 1. [\p{Han}]+
        if is_han(c) {
            let mut j = i + 1;
            while j < n && is_han(at(j)) {
                j += 1;
            }
            end = Some(j);
        }

        // 2 & 3. [^\r\n\p{L}\p{N}]? followed by non-Han letter runs + optional contraction
        if end.is_none() {
            let has_pfx = !is_nl(c) && !is_l(c) && !is_n(c);
            let s0 = if has_pfx { i + 1 } else { i };
            if s0 < n && is_l(at(s0)) && !is_han(at(s0)) {
                // Branch 2: [upper]* [lower]+ contraction?
                // Branch 3: [upper]+ [lower]* contraction?
                // Notice: if at(s0) is strictly lowercase, branch 2 consumes [lower]+.
                // If at(s0) is uppercase, we consume [upper]+ then [lower]*.
                // (For non-cased non-Han letters, both upper and lower predicates match so [letter]+ is consumed.)
                let mut j = s0;
                if is_upper_or_other_letter(at(j)) {
                    while j < n && is_upper_or_other_letter(at(j)) {
                        j += 1;
                    }
                    while j < n && is_lower_or_other_letter(at(j)) {
                        j += 1;
                    }
                } else {
                    while j < n && is_lower_or_other_letter(at(j)) {
                        j += 1;
                    }
                }
                if j > s0 {
                    j += match_contraction(&cs, j);
                    end = Some(j);
                }
            }
        }

        // 4. \p{N}{1,3}
        if end.is_none() && is_n(c) {
            let mut j = i + 1;
            while j < n && j - i < 3 && is_n(at(j)) {
                j += 1;
            }
            end = Some(j);
        }

        // 5. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        if end.is_none() {
            let p = |ch: char| !is_s(ch) && !is_l(ch) && !is_n(ch);
            let j0 = if c == ' ' && i + 1 < n && p(at(i + 1)) { i + 1 } else { i };
            if p(at(j0)) {
                let mut j = j0;
                while j < n && p(at(j)) {
                    j += 1;
                }
                while j < n && is_nl(at(j)) {
                    j += 1;
                }
                end = Some(j);
            }
        }

        // 6-8. whitespace runs
        if end.is_none() && is_s(c) {
            let mut run_end = i;
            while run_end < n && is_s(at(run_end)) {
                run_end += 1;
            }
            if let Some(last_nl) = (i..run_end).rev().find(|&j| is_nl(at(j))) {
                end = Some(last_nl + 1);
            } else if run_end == n {
                end = Some(run_end);
            } else if run_end - i >= 2 {
                end = Some(run_end - 1);
            } else {
                end = Some(run_end);
            }
        }

        let e = end.unwrap_or(i + 1).max(i + 1);
        out.push(&text[off(i)..off(e)]);
        i = e;
    }
    out
}

/// Exact TikToken byte-pair merge algorithm (`openai/tiktoken` `byte_pair_merge`).
fn byte_pair_encode(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>) -> Vec<i32> {
    if piece.is_empty() {
        return Vec::new();
    }
    if let Some(&r) = ranks.get(piece) {
        return vec![r as i32];
    }
    if piece.len() == 1 {
        return ranks.get(piece).map(|&r| vec![r as i32]).unwrap_or_default();
    }

    let get_rank = |parts: &[(usize, u32)], start_idx: usize, skip: usize| -> u32 {
        if start_idx + skip + 2 < parts.len() {
            let s = parts[start_idx].0;
            let e = parts[start_idx + skip + 2].0;
            ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let rank = ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));

    while min_rank.0 != u32::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(&parts, i - 1, 1);
        }
        parts[i].1 = get_rank(&parts, i, 1);
        parts.remove(i + 1);

        min_rank = (u32::MAX, usize::MAX);
        for (idx, &(_, rank)) in parts[..parts.len().saturating_sub(1)].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, idx);
            }
        }
    }

    let mut out = Vec::with_capacity(parts.len().saturating_sub(1));
    for w in parts.windows(2) {
        if let Some(&r) = ranks.get(&piece[w[0].0..w[1].0]) {
            out.push(r as i32);
        }
    }
    out
}

/// Extract `(id, content)` entries from `"added_tokens_decoder"` in `tokenizer_config.json`.
fn parse_added_tokens_decoder(cfg_json: &str) -> Vec<(i32, String)> {
    let mut out = Vec::new();
    let Some(pos) = cfg_json.find("\"added_tokens_decoder\"") else {
        return out;
    };
    let Some(rel_brace) = cfg_json[pos..].find('{') else {
        return out;
    };
    let s = &cfg_json[pos + rel_brace..];
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut end = s.len();
    for (i, &ch) in b.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == b'"' {
                in_str = false;
            }
        } else {
            match ch {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let obj = &s[1..end.saturating_sub(1)];
    let ob = obj.as_bytes();
    let mut i = 0usize;
    while i < ob.len() {
        while i < ob.len() && ob[i] != b'"' {
            i += 1;
        }
        if i >= ob.len() {
            break;
        }
        let Some((key, next_i)) = parse_json_str(ob, i) else {
            break;
        };
        i = next_i;
        let Ok(tid) = key.parse::<i32>() else {
            continue;
        };
        // Find entry object `{ ... }`
        while i < ob.len() && ob[i] != b'{' {
            i += 1;
        }
        if i >= ob.len() {
            break;
        }
        let ent_start = i;
        let mut ed = 0i32;
        let mut ein = false;
        let mut eesc = false;
        while i < ob.len() {
            let ch = ob[i];
            if ein {
                if eesc {
                    eesc = false;
                } else if ch == b'\\' {
                    eesc = true;
                } else if ch == b'"' {
                    ein = false;
                }
            } else {
                match ch {
                    b'"' => ein = true,
                    b'{' => ed += 1,
                    b'}' => {
                        ed -= 1;
                        if ed == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        let entry = &obj[ent_start..i];
        if let Some(cp) = entry.find("\"content\"") {
            let rest = &entry[cp + "\"content\"".len()..];
            if let Some(colon) = rest.find(':') {
                let val = rest[colon + 1..].trim_start();
                if let Some((content, _)) = parse_json_str(val.as_bytes(), 0) {
                    out.push((tid, content));
                }
            }
        }
    }
    out
}

fn parse_top_str_field(cfg_json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = cfg_json.find(&needle)?;
    let rest = &cfg_json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    if val.starts_with('"') {
        return parse_json_str(val.as_bytes(), 0).map(|(s, _)| s);
    }
    if val.starts_with('{') {
        if let Some(cp) = val.find("\"content\"") {
            let r2 = &val[cp + "\"content\"".len()..];
            let c2 = r2.find(':')?;
            let v2 = r2[c2 + 1..].trim_start();
            return parse_json_str(v2.as_bytes(), 0).map(|(s, _)| s);
        }
    }
    None
}

fn parse_json_str(b: &[u8], start: usize) -> Option<(String, usize)> {
    if start >= b.len() || b[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < b.len() {
        if b[i] == b'"' {
            return Some((out, i + 1));
        }
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'u' if i + 4 < b.len() => {
                    let hex = std::str::from_utf8(&b[i + 1..i + 5]).ok()?;
                    let code = u32::from_str_radix(hex, 16).ok()?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let s = std::str::from_utf8(&b[i..]).ok()?;
            let ch = s.chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

impl TikTokenTokenizer {
    /// Load a `tiktoken.model` file, automatically picking up sibling `tokenizer_config.json` specials if present.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let model_txt = fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let cfg_txt = path
            .parent()
            .map(|p| p.join("tokenizer_config.json"))
            .filter(|p| p.is_file())
            .and_then(|p| fs::read_to_string(p).ok());
        Self::from_str(&model_txt, cfg_txt.as_deref())
    }

    /// Parse a `tiktoken.model` string and optional `tokenizer_config.json` string.
    pub fn from_str(model_txt: &str, tokenizer_config_json: Option<&str>) -> Result<Self, String> {
        let mut mergeable_ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut max_rank = 0usize;
        let mut base_count = 0usize;

        for line in model_txt.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((b64, rank_s)) = line.split_once(' ') else {
                continue;
            };
            let bytes = decode_base64(b64)?;
            let rank: u32 = rank_s
                .trim()
                .parse()
                .map_err(|_| format!("tiktoken: invalid rank '{rank_s}'"))?;
            max_rank = max_rank.max(rank as usize);
            mergeable_ranks.insert(bytes, rank);
            base_count += 1;
        }
        if base_count == 0 {
            return Err("tiktoken.model: empty vocabulary".into());
        }

        let mut token_to_id: HashMap<String, i32> = HashMap::new();
        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        let mut max_id = max_rank;

        let mut bos_str: Option<String> = None;
        let mut eos_str: Option<String> = None;

        if let Some(cfg) = tokenizer_config_json {
            let decoded = parse_added_tokens_decoder(cfg);
            for (tid, content) in decoded {
                if tid >= 0 {
                    max_id = max_id.max(tid as usize);
                }
                token_to_id.insert(content.clone(), tid);
                added_tokens.push((content, tid));
            }
            bos_str = parse_top_str_field(cfg, "bos_token");
            eos_str = parse_top_str_field(cfg, "eos_token");
        }

        // Fill Kimi's 256 reserved special slots if no config provided them
        let num_base = max_rank + 1;
        let reserved_end = (num_base + 256).max(max_id + 1);
        let mut id_present: HashMap<i32, bool> = HashMap::new();
        for &(_, id) in &added_tokens {
            id_present.insert(id, true);
        }
        for i in num_base..reserved_end {
            if !id_present.contains_key(&(i as i32)) {
                let s = format!("<|reserved_token_{i}|>");
                token_to_id.entry(s.clone()).or_insert(i as i32);
                added_tokens.push((s, i as i32));
            }
        }
        max_id = max_id.max(reserved_end.saturating_sub(1));

        let mut vocab = vec![Vec::new(); max_id + 1];
        for (bytes, &rank) in &mergeable_ranks {
            if (rank as usize) < vocab.len() {
                vocab[rank as usize] = bytes.clone();
            }
        }
        for (tok, &id) in &token_to_id {
            if id >= 0 && (id as usize) < vocab.len() {
                vocab[id as usize] = tok.as_bytes().to_vec();
            }
        }

        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_id = bos_str
            .as_deref()
            .and_then(|s| token_to_id.get(s).copied())
            .or_else(|| token_to_id.get("[BOS]").copied())
            .or_else(|| token_to_id.get("<|begin_of_text|>").copied())
            .unwrap_or(num_base as i32);
        let eos_id = eos_str
            .as_deref()
            .and_then(|s| token_to_id.get(s).copied())
            .or_else(|| token_to_id.get("[EOS]").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|end_of_text|>").copied())
            .unwrap_or((num_base + 1) as i32);
        let im_start_id = token_to_id
            .get("<|im_start|>")
            .or_else(|| token_to_id.get("<|im_user|>"))
            .copied();
        let im_end_id = token_to_id
            .get("<|im_end|>")
            .or_else(|| token_to_id.get("<|end_of_msg|>"))
            .copied();

        Ok(Self {
            vocab,
            mergeable_ranks,
            token_to_id,
            added_tokens,
            bos_id,
            eos_id,
            im_start_id,
            im_end_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Look up a special token ID by exact string.
    pub fn token_id(&self, s: &str) -> Option<i32> {
        self.token_to_id
            .get(s)
            .copied()
            .or_else(|| self.mergeable_ranks.get(s.as_bytes()).map(|&r| r as i32))
    }

    /// Encode UTF-8 text (recognizing all added/special tokens).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut cache: HashMap<&str, Vec<i32>> = HashMap::new();
        let mut seg = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            if text.is_char_boundary(i) {
                let ch = text.as_bytes()[i];
                // Fast pre-filter: special tokens start with '<' or '['
                if ch == b'<' || ch == b'[' {
                    if let Some((s, id)) = self
                        .added_tokens
                        .iter()
                        .find(|(s, _)| !s.is_empty() && text[i..].starts_with(s.as_str()))
                    {
                        if seg < i {
                            self.encode_ordinary(&text[seg..i], &mut cache, &mut out);
                        }
                        out.push(*id);
                        i += s.len();
                        seg = i;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if seg < text.len() {
            self.encode_ordinary(&text[seg..], &mut cache, &mut out);
        }
        out
    }

    fn encode_ordinary<'a>(
        &self,
        text: &'a str,
        cache: &mut HashMap<&'a str, Vec<i32>>,
        out: &mut Vec<i32>,
    ) {
        for piece in kimi_pretokenize(text) {
            if let Some(v) = cache.get(piece) {
                out.extend_from_slice(v);
            } else {
                let v = byte_pair_encode(piece.as_bytes(), &self.mergeable_ranks);
                out.extend_from_slice(&v);
                cache.insert(piece, v);
            }
        }
    }

    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if t >= 0 && (t as usize) < self.vocab.len() {
                bytes.extend_from_slice(&self.vocab[t as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b64_encode(bytes: &[u8]) -> String {
        const TBL: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TBL[((n >> 18) & 63) as usize] as char);
            out.push(TBL[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 { TBL[((n >> 6) & 63) as usize] as char } else { '=' });
            out.push(if chunk.len() > 2 { TBL[(n & 63) as usize] as char } else { '=' });
        }
        out
    }

    #[test]
    fn tiktoken_roundtrip_and_specials() {
        let mut lines = String::new();
        for b in 0u8..=255u8 {
            lines.push_str(&format!("{} {}\n", b64_encode(&[b]), b));
        }
        lines.push_str(&format!("{} 256\n", b64_encode(b"he")));
        lines.push_str(&format!("{} 257\n", b64_encode(b"ll")));
        lines.push_str(&format!("{} 258\n", b64_encode(b"hello")));
        lines.push_str(&format!("{} 259\n", b64_encode(b" world")));

        let cfg = r#"{
          "bos_token": "[BOS]",
          "eos_token": "[EOS]",
          "added_tokens_decoder": {
            "260": {"content": "[BOS]", "special": true},
            "261": {"content": "[EOS]", "special": true},
            "262": {"content": "<|im_user|>", "special": true},
            "263": {"content": "<|im_middle|>", "special": true},
            "264": {"content": "<|im_end|>", "special": true}
          }
        }"#;
        let tok = TikTokenTokenizer::from_str(&lines, Some(cfg)).unwrap();
        assert_eq!(tok.bos_id, 260);
        assert_eq!(tok.eos_id, 261);
        assert_eq!(tok.im_end_id, Some(264));

        let text = "<|im_user|>user<|im_middle|>hello world!<|im_end|>";
        let ids = tok.encode(text);
        assert_eq!(ids[0], 262);
        assert!(ids.contains(&258)); // "hello"
        assert!(ids.contains(&259)); // " world"
        assert_eq!(*ids.last().unwrap(), 264);
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn kimi_pretokenize_handles_han_contractions_and_digits() {
        let p = kimi_pretokenize("Don't use 12345 fooBar 你好世界\n  hi");
        assert_eq!(p, vec!["Don't", " use", " ", "123", "45", " foo", "Bar", " ", "你好世界", "\n", " ", " hi"]);
    }
}
