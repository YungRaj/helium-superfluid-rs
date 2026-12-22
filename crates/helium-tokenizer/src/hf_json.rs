//! HuggingFace `tokenizer.json` BPE loader supporting:
//! - GPT-2 / Qwen2 / Qwen2.5 / Qwen3 / Llama-3 ByteLevel BPE (`Ġ` byte map)
//! - Gemma / Gemma 2 / SentencePiece Metaspace BPE (`▁` space + `<0xXX>` byte fallback)
//! - Both legacy `"a b"` string merges and `tokenizers >= 0.20` `["a", "b"]` tuple merges.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Parsed HuggingFace `tokenizer.json` supporting ByteLevel BPE and Metaspace vocabularies.
#[derive(Clone, Debug)]
pub struct HfTokenizer {
    /// Raw byte representation for each token ID.
    pub vocab: Vec<Vec<u8>>,
    /// Reverse lookup from token string to token ID.
    pub token_to_id: HashMap<String, i32>,
    /// BPE merge priority table mapping `(left_id, right_id)` to `(rank, merged_id)`.
    pub merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    /// Added/special token strings sorted by descending length for greedy matching.
    pub added_tokens: Vec<(String, i32)>,
    /// GPT-2 byte-to-Unicode lookup table.
    pub byte_to_unicode: [char; 256],
    /// Reverse GPT-2 Unicode-to-byte lookup table.
    pub unicode_to_byte: HashMap<char, u8>,
    /// True when the tokenizer uses SentencePiece `▁` metaspace encoding (e.g. Gemma).
    pub is_metaspace: bool,
    /// End-of-sequence token ID.
    pub eos_id: i32,
    /// Beginning-of-sequence token ID.
    pub bos_id: i32,
    /// Optional `<|im_start|>` token ID for ChatML models.
    pub im_start_id: Option<i32>,
    /// Optional `<|im_end|>` token ID for ChatML models.
    pub im_end_id: Option<i32>,
}

fn build_gpt2_byte_map() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xa1u8..=0xacu8);
    bs.extend(0xaeu8..=0xffu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or(' ');
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

impl HfTokenizer {
    /// Load a HuggingFace `tokenizer.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json_str(&text)
    }

    /// Parse a HuggingFace `tokenizer.json` payload from an in-memory string.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let (b2u, u2b) = build_gpt2_byte_map();

        let mut token_to_id: HashMap<String, i32> = HashMap::new();
        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        let mut merge_pairs: Vec<(String, String)> = Vec::new();

        // Extract "added_tokens" array entries: {"id": N, "content": "..."}
        if let Some(at_pos) = text.find("\"added_tokens\"") {
            if let Some(arr_start) = text[at_pos..].find('[') {
                let slice = &text[at_pos + arr_start..];
                let mut idx = 0;
                let bytes = slice.as_bytes();
                let mut depth = 0i32;
                let mut end = slice.len();
                for (i, &b) in bytes.iter().enumerate() {
                    if b == b'[' {
                        depth += 1;
                    } else if b == b']' {
                        depth -= 1;
                        if depth == 0 {
                            end = i + 1;
                            break;
                        }
                    }
                }
                let arr_str = &slice[..end];
                while let Some(id_pos) = arr_str[idx..].find("\"id\"") {
                    let sub = &arr_str[idx + id_pos..];
                    let id = parse_int_after_colon(sub);
                    if let Some(c_pos) = sub.find("\"content\"") {
                        if let Some((content, _)) = parse_str_after_colon(&sub[c_pos..]) {
                            if let Some(tid) = id {
                                token_to_id.insert(content.clone(), tid);
                                added_tokens.push((content, tid));
                            }
                        }
                    }
                    idx += id_pos + 4;
                }
            }
        }

        // Extract "vocab": { "tok": id, ... } (search inside "model" first if present)
        let model_scope = text.find("\"model\"").map(|p| &text[p..]).unwrap_or(text);
        if let Some(v_pos) = model_scope.find("\"vocab\"") {
            if let Some(obj_start) = model_scope[v_pos..].find('{') {
                let slice = &model_scope[v_pos + obj_start + 1..];
                let mut i = 0;
                let b = slice.as_bytes();
                while i < b.len() {
                    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
                        i += 1;
                    }
                    if i >= b.len() || b[i] == b'}' {
                        break;
                    }
                    if b[i] == b'"' {
                        if let Some((tok, next_i)) = parse_json_str(b, i) {
                            i = next_i;
                            while i < b.len() && b[i] != b':' {
                                i += 1;
                            }
                            if i < b.len() {
                                i += 1;
                                while i < b.len() && b[i].is_ascii_whitespace() {
                                    i += 1;
                                }
                                let start_n = i;
                                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'-') {
                                    i += 1;
                                }
                                if let Ok(id) = std::str::from_utf8(&b[start_n..i]).unwrap_or("").parse::<i32>() {
                                    token_to_id.entry(tok).or_insert(id);
                                }
                            }
                        } else {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
        }

        // Extract "merges": supports both ["a b", ...] and [["a", "b"], ...]
        if let Some(m_pos) = model_scope.find("\"merges\"") {
            if let Some(arr_start) = model_scope[m_pos..].find('[') {
                let slice = &model_scope[m_pos + arr_start + 1..];
                let b = slice.as_bytes();
                let mut i = 0;
                while i < b.len() {
                    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
                        i += 1;
                    }
                    if i >= b.len() || b[i] == b']' {
                        break;
                    }
                    if b[i] == b'[' {
                        // Tuple format: ["left", "right"]
                        i += 1;
                        while i < b.len() && b[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        if let Some((left, ni)) = parse_json_str(b, i) {
                            i = ni;
                            while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') {
                                i += 1;
                            }
                            if let Some((right, ni2)) = parse_json_str(b, i) {
                                merge_pairs.push((left, right));
                                i = ni2;
                            }
                        }
                        while i < b.len() && b[i] != b']' {
                            i += 1;
                        }
                        if i < b.len() {
                            i += 1;
                        }
                    } else if b[i] == b'"' {
                        if let Some((m, next_i)) = parse_json_str(b, i) {
                            if let Some((left, right)) = m.split_once(' ') {
                                merge_pairs.push((left.to_string(), right.to_string()));
                            }
                            i = next_i;
                        } else {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
        }

        // Auto-detect SentencePiece / Metaspace (Gemma 1/2/3/4, Llama 1/2) vs GPT-2 ByteLevel (Qwen / Llama-3).
        // NOTE: Large multilingual SentencePiece vocabs (e.g. Gemma 3/4 262k) contain the literal Maltese letter
        // `Ġ` (U+0120), so checking `token_to_id.contains_key("\u{0120}")` alone misclassifies Gemma as ByteLevel.
        let json_has_byte_level = text.contains("\"ByteLevel\"");
        let json_has_metaspace = text.contains("\"Metaspace\"")
            || text.contains("\"ByteFallback\"")
            || text.contains("\"content\":\"\u{2581}\"")
            || text.contains("\"content\": \"\u{2581}\"")
            || text.contains("\"String\":\"\u{2581}\"")
            || text.contains("\"String\": \"\u{2581}\"");
        let metaspace_count = token_to_id.keys().filter(|k| k.starts_with('\u{2581}')).count();
        let gpt2_count = token_to_id.keys().filter(|k| k.starts_with('\u{0120}')).count();
        let has_metaspace = metaspace_count > 0 || token_to_id.contains_key("<0x20>");
        let is_metaspace = if json_has_metaspace && !json_has_byte_level {
            true
        } else if json_has_byte_level && !json_has_metaspace {
            false
        } else {
            has_metaspace && metaspace_count >= gpt2_count
        };

        let added_ids: std::collections::HashSet<i32> = added_tokens.iter().map(|(_, aid)| *aid).collect();
        let max_id = token_to_id.values().copied().max().unwrap_or(0).max(0) as usize;
        let mut vocab = vec![Vec::new(); max_id + 1];
        for (tok, &id) in &token_to_id {
            if id >= 0 && (id as usize) < vocab.len() {
                if added_ids.contains(&id) {
                    vocab[id as usize] = tok.as_bytes().to_vec();
                } else if is_metaspace {
                    if let Some(byte) = parse_hex_byte_token(tok) {
                        vocab[id as usize] = vec![byte];
                    } else {
                        vocab[id as usize] = tok.replace('\u{2581}', " ").into_bytes();
                    }
                } else {
                    let bytes: Vec<u8> = tok
                        .chars()
                        .map(|c| u2b.get(&c).copied().unwrap_or(b'?'))
                        .collect();
                    vocab[id as usize] = bytes;
                }
            }
        }

        let mut merge_ranks = HashMap::with_capacity(merge_pairs.len());
        for (rank, (a, b)) in merge_pairs.iter().enumerate() {
            if let (Some(&ida), Some(&idb)) = (token_to_id.get(a), token_to_id.get(b)) {
                let merged = format!("{a}{b}");
                if let Some(&id_out) = token_to_id.get(&merged) {
                    merge_ranks.insert((ida as u32, idb as u32), (rank, id_out as u32));
                }
            }
        }

        // Sort added_tokens longest-first for greedy special token matching on ties
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let eos_id = token_to_id
            .get("<|endoftext|>")
            .or_else(|| token_to_id.get("<eos>"))
            .or_else(|| token_to_id.get("<|eos|>"))
            .or_else(|| token_to_id.get("</s>"))
            .copied()
            .unwrap_or(2);
        let bos_id = token_to_id
            .get("<|begin_of_text|>")
            .or_else(|| token_to_id.get("<bos>"))
            .or_else(|| token_to_id.get("<s>"))
            .copied()
            .unwrap_or(1);
        let im_start_id = token_to_id
            .get("<|im_start|>")
            .or_else(|| token_to_id.get("<|turn>"))
            .or_else(|| token_to_id.get("<start_of_turn>"))
            .copied();
        let im_end_id = token_to_id
            .get("<|im_end|>")
            .or_else(|| token_to_id.get("<turn|>"))
            .or_else(|| token_to_id.get("<end_of_turn>"))
            .copied();

        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            added_tokens,
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
            is_metaspace,
            eos_id,
            bos_id,
            im_start_id,
            im_end_id,
        })
    }

    /// Return the total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode UTF-8 text into HuggingFace token IDs (splitting on added/special tokens first).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let is_llama3 = !self.is_metaspace
            && self.added_tokens.iter().any(|(s, _)| s == "<|begin_of_text|>");
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, i32)> = None;
            for (sp, id) in &self.added_tokens {
                if sp.is_empty() {
                    continue;
                }
                if let Some(pos) = rest.find(sp.as_str()) {
                    match earliest {
                        None => earliest = Some((pos, sp.len(), *id)),
                        Some((bp, blen, _)) if pos < bp || (pos == bp && sp.len() > blen) => {
                            earliest = Some((pos, sp.len(), *id));
                        }
                        _ => {}
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_text_segment(&rest[..pos], is_llama3, &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_text_segment(rest, is_llama3, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_text_segment(&self, seg: &str, is_llama3: bool, out: &mut Vec<i32>) {
        if is_llama3 {
            for piece in llama3_pretokenize(seg) {
                out.extend(self.encode_bpe_segment(piece));
            }
        } else {
            out.extend(self.encode_bpe_segment(seg));
        }
    }

    fn encode_bpe_segment(&self, text: &str) -> Vec<i32> {
        let mut ids: Vec<u32> = if self.is_metaspace {
            let normalized = text.replace(' ', "\u{2581}");
            let mut v = Vec::with_capacity(normalized.len());
            let mut buf = [0u8; 4];
            for ch in normalized.chars() {
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    v.push(id as u32);
                } else {
                    for &b in s.as_bytes() {
                        let hex_up = format!("<0x{b:02X}>");
                        let hex_lo = format!("<0x{b:02x}>");
                        if let Some(&id) = self
                            .token_to_id
                            .get(&hex_up)
                            .or_else(|| self.token_to_id.get(&hex_lo))
                        {
                            v.push(id as u32);
                        }
                    }
                }
            }
            v
        } else {
            text.as_bytes()
                .iter()
                .filter_map(|&b| {
                    let ch = self.byte_to_unicode[b as usize];
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    self.token_to_id.get(s).map(|&id| id as u32)
                })
                .collect()
        };

        if ids.len() < 2 {
            return ids.into_iter().map(|x| x as i32).collect();
        }
        // O(N log N) exact rank-ordered BPE merge using an intrusive doubly-linked list + min-heap.
        // Produces bit-for-bit identical token IDs to the naive O(N^2) scan (tie-broken by left index),
        // reducing 50-150 KB prompt tokenization from ~15-120s down to a few milliseconds.
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        const NONE: usize = usize::MAX;
        let n = ids.len();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { NONE } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, usize, u32, u32)>> =
            BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            if let Some(&(rank, nid)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i, 0, i + 1, 0, nid)));
            }
        }

        while let Some(Reverse((_rank, l, lv, r, rv, nid))) = heap.pop() {
            if !alive[l] || !alive[r] || ver[l] != lv || ver[r] != rv || next[l] != r {
                continue;
            }
            ids[l] = nid;
            ver[l] = ver[l].wrapping_add(1);
            alive[r] = false;
            let rr = next[r];
            next[l] = rr;
            if rr != NONE {
                prev[rr] = l;
            }
            let ll = prev[l];
            if ll != NONE {
                if let Some(&(rank, mnid)) = self.merge_ranks.get(&(ids[ll], ids[l])) {
                    heap.push(Reverse((rank, ll, ver[ll], l, ver[l], mnid)));
                }
            }
            if rr != NONE {
                if let Some(&(rank, mnid)) = self.merge_ranks.get(&(ids[l], ids[rr])) {
                    heap.push(Reverse((rank, l, ver[l], rr, ver[rr], mnid)));
                }
            }
        }

        let mut out = Vec::with_capacity(n / 2 + 1);
        let mut cur = 0usize;
        while cur != NONE {
            if alive[cur] {
                out.push(ids[cur] as i32);
            }
            cur = next[cur];
        }
        out
    }

    /// Decode token IDs back into UTF-8 text using GPT-2 byte or SentencePiece metaspace decoding.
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

fn parse_int_after_colon(s: &str) -> Option<i32> {
    let c = s.find(':')?;
    let rest = s[c + 1..].trim_start();
    let end = rest.find(|ch: char| !ch.is_ascii_digit() && ch != '-').unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn parse_str_after_colon(s: &str) -> Option<(String, usize)> {
    let c = s.find(':')?;
    let rest = &s[c + 1..];
    let q = rest.find('"')?;
    parse_json_str(rest.as_bytes(), q)
}

fn parse_json_str(b: &[u8], mut i: usize) -> Option<(String, usize)> {
    if b.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Some((out, i + 1));
        }
        if c == b'\\' {
            i += 1;
            if i >= b.len() {
                return None;
            }
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 < b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 5]) {
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let start = i;
            while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                i += 1;
            }
            if let Ok(s) = std::str::from_utf8(&b[start..i]) {
                out.push_str(s);
            }
        }
    }
    None
}

/// Llama-3 pre-tokenizer regex (GPT-4 / tiktoken `cl100k` variant with `\p{N}{1,3}` digit runs).
/// Matches `helium-cli`'s `MoeTokenizer::llama3_pretokenize` so `helium serve --gguf` and `helium moe`
/// produce identical token IDs on Llama-3 / 3.1 / 3.2 / 3.3 checkpoints.
fn llama3_pretokenize(text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| -> char { cs[i].1 };
    let off = |i: usize| -> usize { if i < n { cs[i].0 } else { text.len() } };
    let is_l = |c: char| c.is_alphabetic();
    let is_n = |c: char| c.is_numeric();
    let is_s = |c: char| c.is_whitespace();
    let is_nl = |c: char| c == '\r' || c == '\n';
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = at(i);
        let mut end = None;
        if c == '\'' {
            for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
                let k = suf.len();
                let ok = (0..k).all(|j| {
                    i + 1 + j < n && at(i + 1 + j).to_ascii_lowercase() == suf.as_bytes()[j] as char
                });
                if ok {
                    end = Some(i + 1 + k);
                    break;
                }
            }
        }
        if end.is_none() {
            let start_letters = if is_l(c) {
                Some(i)
            } else if !is_nl(c) && !is_n(c) && i + 1 < n && is_l(at(i + 1)) {
                Some(i + 1)
            } else {
                None
            };
            if let Some(mut j) = start_letters {
                while j < n && is_l(at(j)) {
                    j += 1;
                }
                end = Some(j);
            }
        }
        if end.is_none() && is_n(c) {
            let mut j = i + 1;
            while j < n && j - i < 3 && is_n(at(j)) {
                j += 1;
            }
            end = Some(j);
        }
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
