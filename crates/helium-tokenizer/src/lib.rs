//! From-scratch Byte-Level BPE Tokenizer for Helium Superfluid.
//! Supports ChatML, Reasoning (`<|thought|>`), Agentic Tool Calls (`<|tool_call|>`),
//! and Fill-In-the-Middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`).

pub mod hf_json;
pub use hf_json::HfTokenizer;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Padding token ID.
pub const PAD_ID: i32 = 0;
/// Beginning-of-sequence token ID.
pub const BOS_ID: i32 = 1;
/// End-of-sequence token ID.
pub const EOS_ID: i32 = 2;
/// ChatML turn-start token ID (`<|im_start|>`).
pub const IM_START_ID: i32 = 3;
/// ChatML turn-end token ID (`<|im_end|>`).
pub const IM_END_ID: i32 = 4;
/// Reasoning block start token ID (`<|thought|>`).
pub const THOUGHT_START_ID: i32 = 5;
/// Reasoning block end token ID (`<|/thought|>`).
pub const THOUGHT_END_ID: i32 = 6;
/// Agent tool-call start token ID (`<|tool_call|>`).
pub const TOOL_CALL_START_ID: i32 = 7;
/// Agent tool-call end token ID (`<|/tool_call|>`).
pub const TOOL_CALL_END_ID: i32 = 8;
/// Tool execution result start token ID (`<|tool_result|>`).
pub const TOOL_RESULT_START_ID: i32 = 9;
/// Tool execution result end token ID (`<|/tool_result|>`).
pub const TOOL_RESULT_END_ID: i32 = 10;
/// Fill-In-the-Middle prefix token ID (`<|fim_prefix|>`).
pub const FIM_PREFIX_ID: i32 = 11;
/// Fill-In-the-Middle middle token ID (`<|fim_middle|>`).
pub const FIM_MIDDLE_ID: i32 = 12;
/// Fill-In-the-Middle suffix token ID (`<|fim_suffix|>`).
pub const FIM_SUFFIX_ID: i32 = 13;

/// Ordered table of built-in Helium Superfluid special control tokens.
pub const SPECIAL_TOKENS: [&str; 14] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|thought|>",
    "<|/thought|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
];

const BYTE_OFFSET: usize = SPECIAL_TOKENS.len(); // 14
const BASE_VOCAB: usize = BYTE_OFFSET + 256;    // 270

/// Unified tokenizer supporting native `.hsftok` BPE and HuggingFace `tokenizer.json`.
#[derive(Clone, Debug)]
pub enum Tokenizer {
    /// Native Helium Byte-Level BPE tokenizer (`.hsftok`).
    Helium(BpeTokenizer),
    /// HuggingFace `tokenizer.json` BPE / Metaspace tokenizer.
    Hf(HfTokenizer),
}

impl Tokenizer {
    /// Auto-detect and load a `.hsftok` file, `tokenizer.json`, or HF model directory.
    pub fn load_auto(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            let tj = path.join("tokenizer.json");
            if tj.is_file() {
                return Ok(Self::Hf(HfTokenizer::from_file(&tj)?));
            }
            return Err(format!("No tokenizer.json found inside {}", path.display()));
        }
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            Ok(Self::Hf(HfTokenizer::from_file(path)?))
        } else {
            Ok(Self::Helium(BpeTokenizer::load(path)?))
        }
    }

    /// Return the beginning-of-sequence token ID.
    pub fn bos_id(&self) -> i32 {
        match self {
            Self::Helium(_) => BOS_ID,
            Self::Hf(t) => t.bos_id,
        }
    }

    /// Return the `<|im_start|>` token ID if defined by this tokenizer.
    pub fn im_start_id(&self) -> Option<i32> {
        match self {
            Self::Helium(_) => Some(IM_START_ID),
            Self::Hf(t) => t.im_start_id,
        }
    }

    /// Return the total vocabulary size including special tokens.
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Helium(t) => t.vocab_size(),
            Self::Hf(t) => t.vocab_size(),
        }
    }

    /// Encode UTF-8 text into a sequence of token IDs.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        match self {
            Self::Helium(t) => t.encode(text),
            Self::Hf(t) => t.encode(text),
        }
    }

    /// Decode a slice of token IDs back into a UTF-8 string.
    pub fn decode(&self, tokens: &[i32]) -> String {
        match self {
            Self::Helium(t) => t.decode(tokens),
            Self::Hf(t) => t.decode(tokens),
        }
    }

    /// Return the end-of-sequence token ID.
    pub fn eos_id(&self) -> i32 {
        match self {
            Self::Helium(_) => EOS_ID,
            Self::Hf(t) => t.eos_id,
        }
    }

    /// Return the ChatML turn-end (`<|im_end|>`) token ID, falling back to `eos_id`.
    pub fn im_end_id(&self) -> i32 {
        match self {
            Self::Helium(_) => IM_END_ID,
            Self::Hf(t) => t.im_end_id.unwrap_or(t.eos_id),
        }
    }
}

/// Native byte-level BPE tokenizer with fast rank-ordered merges and `.hsftok` serialization.
#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    /// Learned BPE merge rules as `(left_id, right_id, merged_id)` triples.
    pub merges: Vec<(u32, u32, u32)>, // (left, right, new_id)
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    vocab: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    /// Create a base byte-level tokenizer with no merges (vocab size = 270).
    pub fn byte_level() -> Self {
        let mut vocab = Vec::with_capacity(BASE_VOCAB);
        for s in SPECIAL_TOKENS {
            vocab.push(s.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            vocab.push(vec![b]);
        }
        Self {
            merges: Vec::new(),
            merge_ranks: HashMap::new(),
            vocab,
        }
    }

    /// Return the total vocabulary size including special tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Pre-tokenize text into code/prose-aware byte chunks (identifiers, numbers, spaces, newlines, symbols).
    fn pre_tokenize(text: &str) -> Vec<&[u8]> {
        let bytes = text.as_bytes();
        let mut chunks = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' || b == b'\r' {
                let start = i;
                while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                chunks.push(&bytes[start..i]);
            } else if b == b' ' || b == b'\t' {
                let start = i;
                while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                    i += 1;
                }
                chunks.push(&bytes[start..i]);
            } else if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                chunks.push(&bytes[start..i]);
            } else if b.is_ascii_digit() {
                let start = i;
                // Group up to 3 digits at a time (like GPT-4/Llama-3)
                let mut count = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() && count < 3 {
                    i += 1;
                    count += 1;
                }
                chunks.push(&bytes[start..i]);
            } else if b >= 0x80 {
                // UTF-8 multibyte character
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                    i += 1;
                }
                chunks.push(&bytes[start..i]);
            } else {
                // Single punctuation/symbol
                chunks.push(&bytes[i..i + 1]);
                i += 1;
            }
        }
        chunks
    }

    /// Train BPE merges from a corpus up to `target_vocab_size`.
    /// Train a Byte-Level BPE tokenizer on `corpus` up to `target_vocab_size`.
    pub fn train(corpus: &str, target_vocab_size: usize) -> Self {
        let mut tok = Self::byte_level();
        if target_vocab_size <= BASE_VOCAB {
            return tok;
        }
        let num_merges = target_vocab_size - BASE_VOCAB;

        // Count chunk frequencies
        let mut word_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for chunk in Self::pre_tokenize(corpus) {
            if chunk.len() < 2 {
                continue;
            }
            let ids: Vec<u32> = chunk.iter().map(|&b| (BYTE_OFFSET + b as usize) as u32).collect();
            *word_counts.entry(ids).or_insert(0) += 1;
        }

        let mut words: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();

        for step in 0..num_merges {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (w, count) in &words {
                for win in w.windows(2) {
                    *pair_counts.entry((win[0], win[1])).or_insert(0) += *count;
                }
            }

            let best = pair_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));

            let Some(((left, right), freq)) = best else {
                break;
            };
            if freq < 2 {
                break;
            }

            let new_id = (BASE_VOCAB + step) as u32;
            let mut merged_bytes = tok.vocab[left as usize].clone();
            merged_bytes.extend_from_slice(&tok.vocab[right as usize]);
            tok.vocab.push(merged_bytes);
            tok.merges.push((left, right, new_id));
            tok.merge_ranks.insert((left, right), (step, new_id));

            // Apply merge to all words
            for (w, _) in &mut words {
                if w.len() < 2 {
                    continue;
                }
                let mut i = 0;
                let mut next = Vec::with_capacity(w.len());
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == left && w[i + 1] == right {
                        next.push(new_id);
                        i += 2;
                    } else {
                        next.push(w[i]);
                        i += 1;
                    }
                }
                *w = next;
            }
        }

        tok
    }

    fn encode_chunk(&self, chunk: &[u8]) -> Vec<i32> {
        let mut ids: Vec<u32> = chunk.iter().map(|&b| (BYTE_OFFSET + b as usize) as u32).collect();
        if ids.len() < 2 || self.merges.is_empty() {
            return ids.into_iter().map(|x| x as i32).collect();
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            let mut best_new_id = 0u32;

            for i in 0..ids.len() - 1 {
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                        best_new_id = new_id;
                    }
                }
            }

            let Some(idx) = best_idx else {
                break;
            };
            ids[idx] = best_new_id;
            ids.remove(idx + 1);
            if ids.len() < 2 {
                break;
            }
        }

        ids.into_iter().map(|x| x as i32).collect()
    }

    /// Encode text into token IDs, recognizing special tokens.
    /// Encode UTF-8 text into a sequence of token IDs.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token
            let mut earliest: Option<(usize, usize, i32)> = None;
            for (id, &sp) in SPECIAL_TOKENS.iter().enumerate() {
                if let Some(pos) = rest.find(sp) {
                    match earliest {
                        None => earliest = Some((pos, sp.len(), id as i32)),
                        Some((best_pos, _, _)) if pos < best_pos => {
                            earliest = Some((pos, sp.len(), id as i32));
                        }
                        _ => {}
                    }
                }
            }

            match earliest {
                Some((pos, len, sp_id)) => {
                    if pos > 0 {
                        for chunk in Self::pre_tokenize(&rest[..pos]) {
                            out.extend(self.encode_chunk(chunk));
                        }
                    }
                    out.push(sp_id);
                    rest = &rest[pos + len..];
                }
                None => {
                    for chunk in Self::pre_tokenize(rest) {
                        out.extend(self.encode_chunk(chunk));
                    }
                    break;
                }
            }
        }
        out
    }

    /// Decode a slice of token IDs back into a UTF-8 string.
    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if t >= 0 && (t as usize) < self.vocab.len() {
                bytes.extend_from_slice(&self.vocab[t as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode only non-special tokens (or include special tokens if `include_special` is true).
    /// Decode token IDs, optionally omitting control/special tokens.
    pub fn decode_clean(&self, tokens: &[i32], include_special: bool) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if t < 0 || (t as usize) >= self.vocab.len() {
                continue;
            }
            if !include_special && (t as usize) < BYTE_OFFSET {
                continue;
            }
            bytes.extend_from_slice(&self.vocab[t as usize]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Save the trained BPE vocabulary and merges in binary `.hsftok` format.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        writeln!(w, "HSFTOK1 {}", self.merges.len()).map_err(|e| e.to_string())?;
        for &(l, r, nid) in &self.merges {
            writeln!(w, "{l} {r} {nid}").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load a `.hsftok` tokenizer from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::new(f);
        let mut header = String::new();
        r.read_line(&mut header).map_err(|e| e.to_string())?;
        let parts: Vec<&str> = header.split_whitespace().collect();
        if parts.len() != 2 || parts[0] != "HSFTOK1" {
            return Err("Invalid tokenizer file header".into());
        }
        let n_merges: usize = parts[1].parse().map_err(|e| format!("{e}"))?;
        let mut tok = Self::byte_level();

        for (step, line) in r.lines().take(n_merges).enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            let nums: Vec<u32> = line
                .split_whitespace()
                .map(|s| s.parse::<u32>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("{e}"))?;
            if nums.len() != 3 {
                return Err("Invalid merge line".into());
            }
            let (l, r_id, nid) = (nums[0], nums[1], nums[2]);
            let mut merged = tok.vocab[l as usize].clone();
            merged.extend_from_slice(&tok.vocab[r_id as usize]);
            tok.vocab.push(merged);
            tok.merges.push((l, r_id, nid));
            tok.merge_ranks.insert((l, r_id), (step, nid));
        }
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_train_and_roundtrip() {
        let corpus = "fn main() {\n    println!(\"hello helium superfluid\");\n}\n".repeat(10);
        let tok = BpeTokenizer::train(&corpus, 320);
        assert!(tok.vocab_size() > BASE_VOCAB);
        let sample = "<|im_start|>assistant\n<|thought|>thinking<|/thought|>fn main() {}<|im_end|>";
        let ids = tok.encode(sample);
        assert_eq!(ids[0], IM_START_ID);
        assert!(ids.contains(&THOUGHT_START_ID));
        assert!(ids.contains(&IM_END_ID));
        assert_eq!(tok.decode(&ids), sample);
    }

    #[test]
    fn test_hf_metaspace_gemma_and_tuple_merges() {
        let gemma_json = r#"{
          "added_tokens": [
            {"id": 0, "content": "<pad>"},
            {"id": 1, "content": "<eos>"},
            {"id": 2, "content": "<bos>"},
            {"id": 3, "content": "<start_of_turn>"},
            {"id": 4, "content": "<end_of_turn>"}
          ],
          "model": {
            "type": "BPE",
            "vocab": {
              "<pad>": 0, "<eos>": 1, "<bos>": 2, "<start_of_turn>": 3, "<end_of_turn>": 4,
              "<0x0A>": 5, "▁": 6, "f": 7, "n": 8, "m": 9, "a": 10, "i": 11,
              "fn": 12, "▁m": 13, "▁ma": 14, "in": 15, "▁main": 16
            },
            "merges": [
              ["f", "n"],
              ["▁", "m"],
              ["▁m", "a"],
              ["i", "n"],
              ["▁ma", "in"]
            ]
          }
        }"#;
        let hf = HfTokenizer::from_json_str(gemma_json).unwrap();
        assert!(hf.is_metaspace);
        assert_eq!(hf.eos_id, 1);
        assert_eq!(hf.bos_id, 2);
        assert_eq!(hf.im_start_id, Some(3));
        assert_eq!(hf.im_end_id, Some(4));

        let text = "<start_of_turn>fn main\n<end_of_turn>";
        let ids = hf.encode(text);
        assert_eq!(ids, vec![3, 12, 16, 5, 4]);
        assert_eq!(hf.decode(&ids), text);
    }
}
