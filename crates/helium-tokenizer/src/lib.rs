//! From-scratch Byte-Level BPE Tokenizer for Helium Superfluid.
//! Supports ChatML, Reasoning (`<|thought|>`), Agentic Tool Calls (`<|tool_call|>`),
//! and Fill-In-the-Middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`).

pub mod hf_json;
pub mod tiktoken;
pub use hf_json::HfTokenizer;
pub use tiktoken::TikTokenTokenizer;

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

/// Unified tokenizer supporting native `.hsftok` BPE, HuggingFace `tokenizer.json`, and TikToken `tiktoken.model`.
#[derive(Clone, Debug)]
pub enum Tokenizer {
    /// Native Helium Byte-Level BPE tokenizer (`.hsftok`).
    Helium(BpeTokenizer),
    /// HuggingFace `tokenizer.json` BPE / Metaspace tokenizer.
    Hf(HfTokenizer),
    /// TikToken `tiktoken.model` BPE tokenizer (Kimi / Moonlight / OpenAI).
    TikToken(TikTokenTokenizer),
}

impl Tokenizer {
    /// Auto-detect and load a `.hsftok` file, `tokenizer.json`, `tiktoken.model`, or HF model directory.
    pub fn load_auto(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            let tj = path.join("tokenizer.json");
            if tj.is_file() {
                return Ok(Self::Hf(HfTokenizer::from_file(&tj)?));
            }
            let tt = path.join("tiktoken.model");
            if tt.is_file() {
                return Ok(Self::TikToken(TikTokenTokenizer::from_file(&tt)?));
            }
            return Err(format!("No tokenizer.json or tiktoken.model found inside {}", path.display()));
        }
        if path.file_name().and_then(|n| n.to_str()) == Some("tiktoken.model")
            || path.extension().and_then(|e| e.to_str()) == Some("model")
        {
            return Ok(Self::TikToken(TikTokenTokenizer::from_file(path)?));
        }
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let is_hsftok = std::fs::File::open(path)
                .and_then(|mut f| {
                    use std::io::Read;
                    let mut buf = [0u8; 7];
                    f.read_exact(&mut buf).map(|_| &buf == b"HSFTOK1")
                })
                .unwrap_or(false);
            if is_hsftok {
                return Ok(Self::Helium(BpeTokenizer::load(path)?));
            }
            Ok(Self::Hf(HfTokenizer::from_file(path)?))
        } else {
            Ok(Self::Helium(BpeTokenizer::load(path)?))
        }
    }

    /// Construct a [`Tokenizer`] from GGUF embedded vocabulary metadata (`tokenizer.ggml.*`).
    ///
    /// Supports both GPT-2 ByteLevel BPE (`"gpt2"`) and SentencePiece Metaspace (`"llama"`)
    /// vocabularies, with or without explicit BPE merges.
    pub fn from_gguf_parts(
        model: &str,
        tokens: &[String],
        token_types: &[i32],
        merges: &[String],
        bos_id: u32,
        eos_id: u32,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("GGUF tokenizer has empty vocabulary".into());
        }

        // Build GPT-2 byte <-> Unicode lookup tables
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
        let mut byte_to_unicode = ['\0'; 256];
        let mut unicode_to_byte = HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            let ch = char::from_u32(c).unwrap_or(' ');
            byte_to_unicode[b as usize] = ch;
            unicode_to_byte.insert(ch, b);
        }

        let mut token_to_id: HashMap<String, i32> = HashMap::with_capacity(tokens.len());
        let mut added_tokens: Vec<(String, i32)> = Vec::new();
        let mut is_control = vec![false; tokens.len()];

        for (id, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id as i32);
            let ctrl = match token_types.get(id).copied() {
                Some(3 | 4) => true, // GGUF CONTROL (3) or USER_DEFINED (4)
                Some(_) => false,
                None => {
                    (tok.starts_with("<|") && tok.ends_with("|>"))
                        || matches!(
                            tok.as_str(),
                            "<s>"
                                | "</s>"
                                | "<bos>"
                                | "<eos>"
                                | "<pad>"
                                | "<unk>"
                                | "<start_of_turn>"
                                | "<end_of_turn>"
                        )
                }
            };
            if ctrl && !tok.is_empty() {
                is_control[id] = true;
                added_tokens.push((tok.clone(), id as i32));
            }
        }

        let metaspace_count = tokens.iter().filter(|k| k.starts_with('\u{2581}')).count();
        let gpt2_count = tokens.iter().filter(|k| k.starts_with('\u{0120}')).count();
        let has_metaspace = metaspace_count > 0 || token_to_id.contains_key("<0x20>");
        let is_metaspace = model.eq_ignore_ascii_case("llama")
            || model.eq_ignore_ascii_case("spm")
            || (has_metaspace && metaspace_count >= gpt2_count);

        let mut vocab = Vec::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            if is_control[id] {
                vocab.push(tok.as_bytes().to_vec());
            } else if is_metaspace {
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        vocab.push(vec![b]);
                        continue;
                    }
                }
                vocab.push(tok.replace('\u{2581}', " ").into_bytes());
            } else if tok.chars().all(|c| unicode_to_byte.contains_key(&c)) {
                vocab.push(tok.chars().map(|c| unicode_to_byte[&c]).collect());
            } else {
                vocab.push(tok.as_bytes().to_vec());
            }
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&ida), Some(&idb)) = (token_to_id.get(a), token_to_id.get(b)) {
                    let merged = format!("{a}{b}");
                    if let Some(&id_out) = token_to_id.get(&merged) {
                        if ida >= 0 && idb >= 0 && id_out >= 0 {
                            merge_ranks.insert((ida as u32, idb as u32), (rank, id_out as u32));
                        }
                    }
                }
            }
        }

        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let im_start_id = token_to_id
            .get("<|im_start|>")
            .or_else(|| token_to_id.get("<start_of_turn>"))
            .copied();
        let im_end_id = token_to_id
            .get("<|im_end|>")
            .or_else(|| token_to_id.get("<end_of_turn>"))
            .copied();

        Ok(Self::Hf(HfTokenizer {
            vocab,
            token_to_id,
            merge_ranks,
            added_tokens,
            byte_to_unicode,
            unicode_to_byte,
            is_metaspace,
            eos_id: eos_id as i32,
            bos_id: bos_id as i32,
            im_start_id,
            im_end_id,
        }))
    }

    /// Return the beginning-of-sequence token ID.
    pub fn bos_id(&self) -> i32 {
        match self {
            Self::Helium(_) => BOS_ID,
            Self::Hf(t) => t.bos_id,
            Self::TikToken(t) => t.bos_id,
        }
    }

    /// Return the `<|im_start|>` token ID if defined by this tokenizer.
    pub fn im_start_id(&self) -> Option<i32> {
        match self {
            Self::Helium(_) => Some(IM_START_ID),
            Self::Hf(t) => t.im_start_id,
            Self::TikToken(t) => t.im_start_id,
        }
    }

    /// Return the total vocabulary size including special tokens.
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Helium(t) => t.vocab_size(),
            Self::Hf(t) => t.vocab_size(),
            Self::TikToken(t) => t.vocab_size(),
        }
    }

    /// Encode UTF-8 text into a sequence of token IDs.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        match self {
            Self::Helium(t) => t.encode(text),
            Self::Hf(t) => t.encode(text),
            Self::TikToken(t) => t.encode(text),
        }
    }

    /// Encode a large text with multiple threads (identical output to [`Tokenizer::encode`]).
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Vec<i32> {
        match self {
            Self::Helium(t) => t.encode_parallel(text, threads),
            Self::Hf(t) => t.encode(text),
            Self::TikToken(t) => t.encode(text),
        }
    }

    /// Decode a slice of token IDs back into a UTF-8 string.
    pub fn decode(&self, tokens: &[i32]) -> String {
        match self {
            Self::Helium(t) => t.decode(tokens),
            Self::Hf(t) => t.decode(tokens),
            Self::TikToken(t) => t.decode(tokens),
        }
    }

    /// Return the end-of-sequence token ID.
    pub fn eos_id(&self) -> i32 {
        match self {
            Self::Helium(_) => EOS_ID,
            Self::Hf(t) => t.eos_id,
            Self::TikToken(t) => t.eos_id,
        }
    }

    /// Return the ChatML turn-end (`<|im_end|>`) token ID, falling back to `eos_id`.
    pub fn im_end_id(&self) -> i32 {
        match self {
            Self::Helium(_) => IM_END_ID,
            Self::Hf(t) => t.im_end_id.unwrap_or(t.eos_id),
            Self::TikToken(t) => t.im_end_id.unwrap_or(t.eos_id),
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

        let words_counts: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();
        let mut counts: Vec<i64> = words_counts.iter().map(|(_, c)| *c as i64).collect();
        let mut words: Vec<Vec<u32>> = words_counts.into_iter().map(|(w, _)| w).collect();
        // Sort for deterministic iteration order independent of HashMap seeding.
        {
            let mut idx: Vec<usize> = (0..words.len()).collect();
            idx.sort_by(|&a, &b| words[a].cmp(&words[b]));
            words = idx.iter().map(|&i| std::mem::take(&mut words[i])).collect();
            counts = idx.iter().map(|&i| counts[i]).collect();
        }

        // Incremental BPE: maintain global pair counts plus an index of which words contain each
        // pair, so each merge only touches the words it affects (instead of rescanning the corpus).
        let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut where_: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (wi, w) in words.iter().enumerate() {
            for win in w.windows(2) {
                let p = (win[0], win[1]);
                *pair_counts.entry(p).or_insert(0) += counts[wi];
                let list = where_.entry(p).or_default();
                if list.last() != Some(&wi) {
                    list.push(wi);
                }
            }
        }
        // Max-heap of (count, smallest-pair-first); stale entries are skipped lazily.
        let mut heap: std::collections::BinaryHeap<(i64, std::cmp::Reverse<(u32, u32)>)> = pair_counts
            .iter()
            .map(|(&p, &c)| (c, std::cmp::Reverse(p)))
            .collect();

        for step in 0..num_merges {
            let mut best = None;
            while let Some((c, std::cmp::Reverse(p))) = heap.pop() {
                if pair_counts.get(&p).copied() == Some(c) && c > 0 {
                    best = Some((p, c));
                    break;
                }
            }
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

            let affected = where_.remove(&(left, right)).unwrap_or_default();
            let mut changed: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
            for wi in affected {
                let w = &words[wi];
                if w.len() < 2 || !w.windows(2).any(|x| x[0] == left && x[1] == right) {
                    continue;
                }
                let c = counts[wi];
                for win in w.windows(2) {
                    let p = (win[0], win[1]);
                    if let Some(v) = pair_counts.get_mut(&p) {
                        *v -= c;
                    }
                    changed.insert(p);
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
                for win in next.windows(2) {
                    let p = (win[0], win[1]);
                    *pair_counts.entry(p).or_insert(0) += c;
                    changed.insert(p);
                    if p.0 == new_id || p.1 == new_id {
                        let list = where_.entry(p).or_default();
                        if list.last() != Some(&wi) {
                            list.push(wi);
                        }
                    }
                }
                words[wi] = next;
            }
            pair_counts.remove(&(left, right));
            changed.remove(&(left, right));
            for p in changed {
                match pair_counts.get(&p).copied() {
                    Some(c) if c > 0 => heap.push((c, std::cmp::Reverse(p))),
                    _ => {
                        pair_counts.remove(&p);
                    }
                }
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
    ///
    /// Runs in a single linear pass: special tokens are located by scanning for the `<|` prefix
    /// (rather than re-searching the remaining text for every special token after each match,
    /// which was quadratic on large corpora), and repeated pre-tokenized chunks are memoized.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let mut cache: HashMap<&[u8], Vec<i32>> = HashMap::new();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while let Some(off) = text[i..].find("<|") {
            let pos = i + off;
            let rest = &text[pos..];
            if let Some((id, sp)) = SPECIAL_TOKENS.iter().enumerate().find(|(_, sp)| rest.starts_with(**sp)) {
                self.encode_plain(&text[seg_start..pos], &mut out, &mut cache);
                out.push(id as i32);
                i = pos + sp.len();
                seg_start = i;
            } else {
                i = pos + 2;
            }
        }
        self.encode_plain(&text[seg_start..], &mut out, &mut cache);
        out
    }

    fn encode_plain<'a>(&self, text: &'a str, out: &mut Vec<i32>, cache: &mut HashMap<&'a [u8], Vec<i32>>) {
        for chunk in Self::pre_tokenize(text) {
            if chunk.len() < 2 {
                out.push((BYTE_OFFSET + chunk[0] as usize) as i32);
                continue;
            }
            if let Some(ids) = cache.get(chunk) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.encode_chunk(chunk);
            out.extend_from_slice(&ids);
            if cache.len() > 4_000_000 {
                cache.clear();
            }
            cache.insert(chunk, ids);
        }
    }

    /// Encode a large text using `threads` worker threads.
    ///
    /// The text is split only at positions that immediately follow a newline run (where
    /// pre-tokenization always starts a new chunk), so the result is identical to [`Self::encode`].
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Vec<i32> {
        let threads = threads.max(1);
        if threads == 1 || text.len() < (4 << 20) {
            return self.encode(text);
        }
        let bytes = text.as_bytes();
        let pieces = threads * 4;
        let mut cuts = vec![0usize];
        for k in 1..pieces {
            let mut p = (text.len() * k / pieces).max(*cuts.last().unwrap());
            // Advance to the first byte after a newline run that is not itself a newline.
            while p < bytes.len() && !(p > 0 && bytes[p - 1] == b'\n' && bytes[p] != b'\n' && bytes[p] != b'\r') {
                p += 1;
            }
            if p < bytes.len() && p > *cuts.last().unwrap() {
                cuts.push(p);
            }
        }
        cuts.push(text.len());
        let ranges: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut results: Vec<Vec<i32>> = vec![Vec::new(); ranges.len()];
        let slots: Vec<std::sync::Mutex<&mut Vec<i32>>> = results.iter_mut().map(std::sync::Mutex::new).collect();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= ranges.len() {
                        break;
                    }
                    let (a, b) = ranges[idx];
                    let ids = self.encode(&text[a..b]);
                    **slots[idx].lock().unwrap() = ids;
                });
            }
        });
        drop(slots);
        let total: usize = results.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for r in results {
            out.extend(r);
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
    fn test_encode_parallel_matches_sequential() {
        let doc = "fn main() {\n    let x = 42; // answer\n}\n\n<|eos|>\nThe quick brown fox — jumps 1234567 times.\r\n\n<|im_start|>user hi<|im_end|>\n";
        let corpus = doc.repeat(40_000); // > 4 MB so the parallel path is taken
        let tok = BpeTokenizer::train(&corpus[..200_000], 600);
        let seq = tok.encode(&corpus);
        let par = tok.encode_parallel(&corpus, 8);
        assert_eq!(seq, par);
        assert_eq!(tok.decode(&seq), corpus);
    }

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

    #[test]
    fn test_hf_gemma4_metaspace_with_maltese_g_dot_in_vocab() {
        // Gemma 3/4 multilingual vocab includes literal U+0120 (`Ġ`) alongside SentencePiece `▁`.
        let gemma4_json = r#"{
          "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
          "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"}
          ]},
          "added_tokens": [
            {"id": 0, "content": "<pad>"},
            {"id": 1, "content": "<eos>"},
            {"id": 2, "content": "<bos>"},
            {"id": 100, "content": "<|channel>"},
            {"id": 101, "content": "<channel|>"},
            {"id": 105, "content": "<|turn>"},
            {"id": 106, "content": "<turn|>"}
          ],
          "model": {
            "type": "BPE",
            "vocab": {
              "<pad>": 0, "<eos>": 1, "<bos>": 2,
              "<0x0A>": 5, "▁": 6, "Ġ": 7, "H": 8, "i": 9, "▁P": 10, "a": 11, "r": 12, "s": 13,
              "Hi": 14, "▁Paris": 15, "thought": 16,
              "<|channel>": 100, "<channel|>": 101, "<|turn>": 105, "<turn|>": 106
            },
            "merges": [
              ["H", "i"],
              ["▁", "P"],
              ["▁P", "a"],
              ["▁Pa", "r"],
              ["▁Par", "i"],
              ["▁Pari", "s"]
            ]
          }
        }"#;
        let hf = HfTokenizer::from_json_str(gemma4_json).unwrap();
        assert!(hf.is_metaspace, "Gemma 4 with literal Ġ in vocab must still be detected as metaspace");
        assert_eq!(hf.im_start_id, Some(105));
        assert_eq!(hf.im_end_id, Some(106));
        let prompt = "<bos><|turn>model\n<|channel>thought\n<channel|>Hi Paris<turn|>";
        let ids = hf.encode(prompt);
        assert!(ids.contains(&100) && ids.contains(&101) && ids.contains(&105) && ids.contains(&106));
        assert_eq!(hf.decode(&[14, 15]), "Hi Paris");
    }

    #[test]
    fn test_hsftok_save_load_roundtrip_ascii_code_utf8() {
        let dir = std::env::temp_dir().join(format!(
            "helium_tok_test_{}_hsftok_roundtrip",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("model.hsftok");

        let corpus = concat!(
            "fn compute(x: usize) -> usize { x * 2 + 1 }\n",
            "The quick brown fox jumps over the lazy dog 1234567890.\n",
            "UTF-8 test: café — naïve, 日本語テスト, 中文测试, 🚀🧪🔥✨\n",
        )
        .repeat(12);

        let trained = BpeTokenizer::train(&corpus, 360);
        assert!(trained.vocab_size() > BASE_VOCAB);
        assert!(!trained.merges.is_empty());

        trained.save(&tok_path).unwrap();
        let loaded = BpeTokenizer::load(&tok_path).unwrap();

        assert_eq!(trained.vocab_size(), loaded.vocab_size());
        assert_eq!(trained.merges, loaded.merges);
        assert_eq!(trained.vocab, loaded.vocab);

        let samples = [
            "",
            "Hello, Helium Superfluid! 42 + 1337 = 1379.",
            "pub fn main() {\n    let v: Vec<i32> = (0..10).collect();\n}\n",
            "Emojis 🚀🧪🔥 and CJK 日本語テスト / 中文测试 / café — naïve",
            "<|im_start|>user\nExplain 🚀 in 日本語<|im_end|>\n<|im_start|>assistant\n<|thought|>ok<|/thought|>done<|im_end|>",
        ];

        for s in samples {
            let ids_orig = trained.encode(s);
            let ids_load = loaded.encode(s);
            assert_eq!(ids_orig, ids_load, "token IDs diverged for sample: {s:?}");
            assert_eq!(loaded.decode(&ids_load), s, "roundtrip decode failed for: {s:?}");
        }

        // Also verify Tokenizer::load_auto picks up .hsftok
        let auto = Tokenizer::load_auto(&tok_path).unwrap();
        assert_eq!(auto.vocab_size(), trained.vocab_size());
        let probe = "fn main() { /* 🚀 日本語 */ }";
        assert_eq!(auto.encode(probe), trained.encode(probe));
        assert_eq!(auto.decode(&auto.encode(probe)), probe);

        // Error path: invalid header and malformed merge line
        let bad_hdr = dir.join("bad_hdr.hsftok");
        std::fs::write(&bad_hdr, "NOT_HSFTOK 1\n0 1 2\n").unwrap();
        assert!(BpeTokenizer::load(&bad_hdr).is_err());

        let bad_merge = dir.join("bad_merge.hsftok");
        std::fs::write(&bad_merge, "HSFTOK1 1\n14 15\n").unwrap();
        assert!(BpeTokenizer::load(&bad_merge).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_special_token_atomicity_and_decode_clean() {
        let corpus = "<|im_start|>user\n<|thought|>plan<|/thought|><|tool_call|>{}<|/tool_call|><|fim_prefix|>fn<|im_end|>\n".repeat(10);
        let tok = BpeTokenizer::train(&corpus, 320);

        let expected_specials = [
            ("<|pad|>", PAD_ID),
            ("<|bos|>", BOS_ID),
            ("<|eos|>", EOS_ID),
            ("<|im_start|>", IM_START_ID),
            ("<|im_end|>", IM_END_ID),
            ("<|thought|>", THOUGHT_START_ID),
            ("<|/thought|>", THOUGHT_END_ID),
            ("<|tool_call|>", TOOL_CALL_START_ID),
            ("<|/tool_call|>", TOOL_CALL_END_ID),
            ("<|tool_result|>", TOOL_RESULT_START_ID),
            ("<|/tool_result|>", TOOL_RESULT_END_ID),
            ("<|fim_prefix|>", FIM_PREFIX_ID),
            ("<|fim_middle|>", FIM_MIDDLE_ID),
            ("<|fim_suffix|>", FIM_SUFFIX_ID),
        ];

        // Each special token standalone must encode to exactly 1 atomic ID
        for (sp, expected_id) in expected_specials {
            let ids = tok.encode(sp);
            assert_eq!(ids, vec![expected_id], "special token {sp} was split or mis-mapped");
            assert_eq!(tok.decode(&ids), sp);
        }

        // Embedded tightly without whitespace must remain atomic
        let packed = "a<|im_start|>b<|thought|>c<|tool_call|>d<|fim_prefix|>e<|im_end|>f";
        let ids = tok.encode(packed);
        assert!(ids.contains(&IM_START_ID));
        assert!(ids.contains(&THOUGHT_START_ID));
        assert!(ids.contains(&TOOL_CALL_START_ID));
        assert!(ids.contains(&FIM_PREFIX_ID));
        assert!(ids.contains(&IM_END_ID));
        assert_eq!(tok.decode(&ids), packed);
        assert_eq!(tok.decode_clean(&ids, false), "abcdef");
        assert_eq!(tok.decode_clean(&ids, true), packed);

        // Unknown <|...|> sequence must NOT be treated as a special token ID
        let fake = "<|not_a_special|>";
        let fake_ids = tok.encode(fake);
        assert!(fake_ids.len() > 1);
        assert!(fake_ids.iter().all(|&id| (id as usize) >= BYTE_OFFSET));
        assert_eq!(tok.decode(&fake_ids), fake);
    }

    #[test]
    fn test_from_gguf_parts_gpt2_and_llama() {
        // Empty vocabulary must error
        assert!(Tokenizer::from_gguf_parts("gpt2", &[], &[], &[], 0, 1).is_err());

        // 1. GPT-2 ByteLevel ("gpt2")
        let gpt2_tokens: Vec<String> = vec![
            "<|endoftext|>", // 0 (eos, control)
            "<|im_start|>",  // 1 (control)
            "<|im_end|>",    // 2 (control)
            "\u{0120}",      // 3 (' ' in GPT-2 byte map)
            "\u{010A}",      // 4 ('\n' in GPT-2 byte map)
            "h", "e", "l", "o", "w", "r", "d", "!", // 5..=12
            "he",            // 13
            "hel",           // 14
            "lo",            // 15
            "hello",         // 16
            "\u{0120}w",     // 17
            "\u{0120}world", // 18 (unreachable without intermediate merges unless merged directly)
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let gpt2_types = vec![
            3, 3, 3, // control tokens
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let gpt2_merges: Vec<String> = vec![
            "h e",
            "he l",
            "l o",
            "hel lo",
            "\u{0120} w",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let gpt2 = Tokenizer::from_gguf_parts("gpt2", &gpt2_tokens, &gpt2_types, &gpt2_merges, 0, 0).unwrap();
        assert_eq!(gpt2.vocab_size(), gpt2_tokens.len());
        assert_eq!(gpt2.bos_id(), 0);
        assert_eq!(gpt2.eos_id(), 0);
        assert_eq!(gpt2.im_start_id(), Some(1));
        assert_eq!(gpt2.im_end_id(), 2);
        assert!(gpt2.encode("").is_empty());

        let gpt2_text = "<|im_start|>hello world!\n<|im_end|>";
        let gpt2_ids = gpt2.encode(gpt2_text);
        assert_eq!(gpt2_ids[0], 1); // <|im_start|>
        assert_eq!(gpt2_ids[1], 16); // merged "hello"
        assert_eq!(gpt2_ids[2], 17); // merged " w"
        assert_eq!(*gpt2_ids.last().unwrap(), 2); // <|im_end|>
        assert_eq!(gpt2.decode(&gpt2_ids), gpt2_text);

        // 2. SentencePiece Metaspace ("llama")
        let llama_tokens: Vec<String> = vec![
            "<s>",           // 0 (bos, control)
            "</s>",          // 1 (eos, control)
            "<|im_start|>",  // 2 (user-defined special)
            "<|im_end|>",    // 3 (user-defined special)
            "<0x0A>",        // 4 ('\n' byte fallback)
            "\u{2581}",      // 5 (' ' metaspace)
            "f", "n", "m", "a", "i", // 6..=10
            "fn",            // 11
            "\u{2581}m",     // 12
            "a",             // duplicate ignored safely
            "\u{2581}ma",    // 14
            "in",            // 15
            "\u{2581}main",  // 16
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let llama_types = vec![
            3, 3, 4, 4, // control / user-defined
            6,          // byte fallback
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let llama_merges: Vec<String> = vec![
            "f n",
            "\u{2581} m",
            "\u{2581}m a",
            "i n",
            "\u{2581}ma in",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let llama = Tokenizer::from_gguf_parts("llama", &llama_tokens, &llama_types, &llama_merges, 0, 1).unwrap();
        assert_eq!(llama.bos_id(), 0);
        assert_eq!(llama.eos_id(), 1);
        assert_eq!(llama.im_start_id(), Some(2));
        assert_eq!(llama.im_end_id(), 3);
        assert!(llama.encode("").is_empty());

        let llama_text = "<|im_start|>fn main\n<|im_end|>";
        let llama_ids = llama.encode(llama_text);
        assert_eq!(llama_ids, vec![2, 11, 16, 4, 3]);
        assert_eq!(llama.decode(&llama_ids), llama_text);
    }
}
