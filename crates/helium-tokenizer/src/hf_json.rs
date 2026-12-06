//! HuggingFace `tokenizer.json` BPE loader (Qwen2 / Llama-3 / GPT-2 byte-level BPE).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct HfTokenizer {
    pub vocab: Vec<Vec<u8>>,
    pub token_to_id: HashMap<String, i32>,
    pub merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    pub added_tokens: Vec<(String, i32)>,
    pub byte_to_unicode: [char; 256],
    pub unicode_to_byte: HashMap<char, u8>,
    pub eos_id: i32,
    pub bos_id: i32,
    pub im_start_id: Option<i32>,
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

impl HfTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let (b2u, u2b) = build_gpt2_byte_map();

        let mut token_to_id: HashMap<String, i32> = HashMap::new();
        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        let mut merges_raw: Vec<String> = Vec::new();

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

        // Extract "vocab": { "tok": id, ... }
        if let Some(v_pos) = text.find("\"vocab\"") {
            if let Some(obj_start) = text[v_pos..].find('{') {
                let slice = &text[v_pos + obj_start + 1..];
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

        // Extract "merges": [ "a b", ... ]
        if let Some(m_pos) = text.find("\"merges\"") {
            if let Some(arr_start) = text[m_pos..].find('[') {
                let slice = &text[m_pos + arr_start + 1..];
                let b = slice.as_bytes();
                let mut i = 0;
                while i < b.len() {
                    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
                        i += 1;
                    }
                    if i >= b.len() || b[i] == b']' {
                        break;
                    }
                    if b[i] == b'"' {
                        if let Some((m, next_i)) = parse_json_str(b, i) {
                            merges_raw.push(m);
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

        let max_id = token_to_id.values().copied().max().unwrap_or(0).max(0) as usize;
        let mut vocab = vec![Vec::new(); max_id + 1];
        for (tok, &id) in &token_to_id {
            if id >= 0 && (id as usize) < vocab.len() {
                let is_added = added_tokens.iter().any(|(_, aid)| *aid == id);
                if is_added {
                    vocab[id as usize] = tok.as_bytes().to_vec();
                } else {
                    let bytes: Vec<u8> = tok
                        .chars()
                        .map(|c| u2b.get(&c).copied().unwrap_or(b'?'))
                        .collect();
                    vocab[id as usize] = bytes;
                }
            }
        }

        let mut merge_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&ida), Some(&idb)) = (token_to_id.get(a), token_to_id.get(b)) {
                    let merged = format!("{a}{b}");
                    if let Some(&id_out) = token_to_id.get(&merged) {
                        merge_ranks.insert((ida as u32, idb as u32), (rank, id_out as u32));
                    }
                }
            }
        }

        let eos_id = token_to_id
            .get("<|endoftext|>")
            .or_else(|| token_to_id.get("<|eos|>"))
            .or_else(|| token_to_id.get("</s>"))
            .copied()
            .unwrap_or(2);
        let bos_id = token_to_id
            .get("<|begin_of_text|>")
            .or_else(|| token_to_id.get("<s>"))
            .copied()
            .unwrap_or(1);
        let im_start_id = token_to_id.get("<|im_start|>").copied();
        let im_end_id = token_to_id.get("<|im_end|>").copied();

        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            added_tokens,
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
            eos_id,
            bos_id,
            im_start_id,
            im_end_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, i32)> = None;
            for (sp, id) in &self.added_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    match earliest {
                        None => earliest = Some((pos, sp.len(), *id)),
                        Some((bp, _, _)) if pos < bp => earliest = Some((pos, sp.len(), *id)),
                        _ => {}
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        out.extend(self.encode_bpe_segment(&rest[..pos]));
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    out.extend(self.encode_bpe_segment(rest));
                    break;
                }
            }
        }
        out
    }

    fn encode_bpe_segment(&self, text: &str) -> Vec<i32> {
        let mut ids: Vec<u32> = text
            .as_bytes()
            .iter()
            .filter_map(|&b| {
                let ch = self.byte_to_unicode[b as usize];
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                self.token_to_id.get(s).map(|&id| id as u32)
            })
            .collect();

        if ids.len() < 2 {
            return ids.into_iter().map(|x| x as i32).collect();
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            let mut best_new = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, nid)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                        best_new = nid;
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            ids[idx] = best_new;
            ids.remove(idx + 1);
            if ids.len() < 2 {
                break;
            }
        }
        ids.into_iter().map(|x| x as i32).collect()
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
