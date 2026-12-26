//! Pretraining, sharded memory-mapped, and loss-masked SFT datasets.

use helium_core::{compute_doc_ids, compute_doc_ids_batch, Rng};
use helium_tokenizer::{
    BpeTokenizer, Tokenizer, BOS_ID, EOS_ID, IM_END_ID, IM_START_ID, TOOL_RESULT_END_ID,
    TOOL_RESULT_START_ID,
};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub use helium_core::{compute_doc_ids as doc_ids_from_tokens, compute_doc_ids_batch as doc_ids_from_batch};

/// Cross-entropy target sentinel indicating masked tokens excluded from loss.
pub const IGNORE_INDEX: i32 = -100;

/// Extract the exact internal 64-bit xorshift64 state of `rng` without mutating it.
pub fn snapshot_rng_state(rng: &Rng) -> u64 {
    let mut peek = rng.clone();
    let y = peek.next_u64();
    // Invert x ^= x << 17
    let mut x = y ^ (y << 17);
    x ^= x << 34;
    // Invert x ^= x >> 7
    x ^= x >> 7;
    x ^= x >> 14;
    x ^= x >> 28;
    x ^= x >> 56;
    // Invert x ^= x << 13
    x ^= x << 13;
    x ^= x << 26;
    x ^= x << 52;
    x
}

/// Reconstruct an `Rng` at the exact internal state returned by [`snapshot_rng_state`].
pub fn restore_rng_state(state: u64) -> Rng {
    Rng::new(state)
}

/// Serializable deterministic data-stream cursor for exact checkpoint resume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetCursor {
    /// Completed optimizer step at the time of snapshot.
    pub step: usize,
    /// Exact internal 64-bit state of the batch-sampling `Rng`.
    pub rng_state: u64,
    /// Per-shard window cursor offsets (`ShardedMmapDataset::cursors`).
    pub shard_offsets: Vec<usize>,
    /// Current epoch counter across active training shards.
    pub epoch: usize,
}

impl DatasetCursor {
    /// Serialize this cursor as a compact JSON object (encoding `rng_state` as a string to
    /// preserve all 64 bits with zero floating-point precision loss).
    pub fn to_json(&self) -> String {
        let offsets: Vec<String> = self.shard_offsets.iter().map(|o| o.to_string()).collect();
        format!(
            "{{\"step\":{},\"rng_state\":\"{}\",\"shard_offsets\":[{}],\"epoch\":{}}}",
            self.step,
            self.rng_state,
            offsets.join(","),
            self.epoch
        )
    }

    /// Deserialize a [`DatasetCursor`] from JSON text produced by [`DatasetCursor::to_json`].
    pub fn from_json(s: &str) -> Result<Self, String> {
        let val = helium_core::json::parse_json(s)?;
        let step = val
            .get("step")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| "DatasetCursor JSON missing numeric 'step'".to_string())?
            as usize;
        let rng_val = val
            .get("rng_state")
            .ok_or_else(|| "DatasetCursor JSON missing 'rng_state'".to_string())?;
        let rng_state = if let Some(s) = rng_val.as_str() {
            s.parse::<u64>()
                .map_err(|e| format!("Invalid rng_state '{s}': {e}"))?
        } else if let Some(n) = rng_val.as_f64() {
            n as u64
        } else {
            return Err("DatasetCursor JSON 'rng_state' must be string or number".into());
        };
        let shard_offsets = match val.get("shard_offsets").and_then(|v| v.as_arr()) {
            Some(arr) => arr
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(|n| n as usize)
                        .ok_or_else(|| "DatasetCursor 'shard_offsets' must contain numbers".to_string())
                })
                .collect::<Result<Vec<usize>, String>>()?,
            None => Vec::new(),
        };
        let epoch = val
            .get("epoch")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as usize;
        Ok(Self {
            step,
            rng_state,
            shard_offsets,
            epoch,
        })
    }

    /// Write this cursor as JSON to `path`, creating parent directories if needed.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("Failed to create cursor dir: {e}"))?;
            }
        }
        fs::write(path, self.to_json())
            .map_err(|e| format!("Failed to write cursor {}: {e}", path.display()))
    }

    /// Load a [`DatasetCursor`] from a JSON file at `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read cursor {}: {e}", path.display()))?;
        Self::from_json(&raw)
    }
}

/// Re-export [`compute_doc_ids`] and [`compute_doc_ids_batch`] for convenience.
#[inline]
pub fn batch_doc_ids(tokens: &[i32], batch: usize, seq_len: usize, eos_id: i32) -> Vec<u32> {
    let _ = compute_doc_ids as fn(&[usize], usize) -> Vec<u32>;
    compute_doc_ids_batch(tokens, batch, seq_len, eos_id)
}

/// Memory-mapped binary token dataset (`i32` little-endian tokens) for multi-GB pretraining.
/// Zero-copy memory-mapped `i32` token dataset for large pretraining shards.
pub struct MmapTokenDataset {
    ptr: *const i32,
    byte_len: usize,
    /// Total number of `i32` tokens in the mapped file.
    pub len: usize,
}

unsafe impl Send for MmapTokenDataset {}
unsafe impl Sync for MmapTokenDataset {}

impl MmapTokenDataset {
    /// Memory-map a raw little-endian `i32` `.bin` token file read-only.
    pub fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path).map_err(|e| e.to_string())?;
        let byte_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if byte_len < 8 {
            return Err("Token bin file too small".into());
        }
        unsafe extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err("mmap failed".into());
        }
        Ok(Self {
            ptr: ptr as *const i32,
            byte_len,
            len: byte_len / std::mem::size_of::<i32>(),
        })
    }

    /// Return a read-only slice over all memory-mapped token IDs.
    pub fn tokens(&self) -> &[i32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Sample `(inputs, targets)` of shape `[batch_size, seq_len]` from the training split.
    pub fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let toks = self.tokens();
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        let max_start = toks.len().saturating_sub(seq_len + 1);
        for _ in 0..batch_size {
            let start = if max_start == 0 { 0 } else { (rng.next_u64() as usize) % max_start };
            for i in 0..seq_len {
                let idx = (start + i).min(toks.len().saturating_sub(2));
                inputs.push(toks[idx]);
                targets.push(toks[idx + 1]);
            }
        }
        (inputs, targets)
    }
}

impl Drop for MmapTokenDataset {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        unsafe {
            munmap(self.ptr as *mut std::ffi::c_void, self.byte_len);
        }
    }
}

/// Recursively collect text/code files from a path (file or directory).
///
/// Directory entries are visited in sorted order (deterministic shards). Source/config files get a
/// `// file: <path relative to the root>` header and an `<|eos|>` separator; prose `.md`/`.txt`
/// files are appended verbatim (they may already contain `<|eos|>`-separated documents). Generated,
/// minified or vendored-data code files (> 1 MB, or any line > 1,000 chars) are skipped.
pub fn collect_corpus_text(path: &Path, max_bytes: usize) -> Result<String, String> {
    let mut buf = String::new();
    collect_recursive(path, path, &mut buf, max_bytes)?;
    if buf.is_empty() {
        return Err(format!("No readable text/code found at {}", path.display()));
    }
    Ok(buf)
}

fn is_text_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_lowercase().as_str(),
        "rs" | "cpp" | "cc" | "c" | "h" | "hpp" | "py" | "js" | "ts" | "tsx"
            | "go" | "java" | "md" | "txt" | "toml" | "json" | "yaml" | "yml" | "sh"
    )
}

fn is_prose_ext(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(),
        Some("md") | Some("txt")
    )
}

/// Heuristic filter for machine-generated / minified / data-dump source files.
fn is_low_quality_code(content: &str) -> bool {
    content.len() > 1_000_000 || content.lines().any(|l| l.len() > 1_000)
}

fn collect_recursive(root: &Path, path: &Path, buf: &mut String, max_bytes: usize) -> Result<(), String> {
    if buf.len() >= max_bytes {
        return Ok(());
    }
    if path.is_file() {
        if let Ok(content) = fs::read_to_string(path) {
            buf.push_str(&content);
            buf.push('\n');
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.') || name == "target" || name == "node_modules" {
                continue;
            }
            if p.is_dir() {
                collect_recursive(root, &p, buf, max_bytes)?;
            } else if is_text_ext(&p) {
                if let Ok(content) = fs::read_to_string(&p) {
                    if is_prose_ext(&p) {
                        buf.push_str(&content);
                        if !content.trim_end().ends_with("<|eos|>") {
                            buf.push_str("\n<|eos|>\n");
                        }
                    } else if !is_low_quality_code(&content) {
                        let rel = p.strip_prefix(root).unwrap_or(&p);
                        buf.push_str(&format!("// file: {}\n", rel.display()));
                        buf.push_str(&content);
                        buf.push_str("\n<|eos|>\n");
                    }
                }
            }
            if buf.len() >= max_bytes {
                break;
            }
        }
    }
    Ok(())
}

fn list_text_files(path: &Path, out: &mut Vec<(PathBuf, u64)>) {
    if path.is_file() {
        if let Ok(m) = fs::metadata(path) {
            out.push((path.to_path_buf(), m.len()));
        }
        return;
    }
    let Ok(entries) = fs::read_dir(path) else { return };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for p in children {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if p.is_dir() {
            list_text_files(&p, out);
        } else if is_text_ext(&p) {
            if let Ok(m) = fs::metadata(&p) {
                out.push((p, m.len()));
            }
        }
    }
}

/// Collect a **representative** sample of up to `max_bytes` of text from every file under `path`.
///
/// Unlike [`collect_corpus_text`] (which stops after the first `max_bytes` in directory order and
/// therefore over-represents whichever source happens to come first), this samples every source
/// proportionally: small files are kept or skipped deterministically with probability
/// `max_bytes / total_bytes`, and large files contribute a proportional prefix. Use it to train
/// tokenizers on mixed corpora (web text + code + math) so merges reflect the full data mix.
pub fn collect_corpus_text_balanced(path: &Path, max_bytes: usize) -> Result<String, String> {
    let mut files = Vec::new();
    list_text_files(path, &mut files);
    let total: u64 = files.iter().map(|(_, s)| *s).sum();
    if total == 0 {
        return Err(format!("No readable text/code found at {}", path.display()));
    }
    if total as usize <= max_bytes {
        return collect_corpus_text(path, max_bytes);
    }
    let ratio = max_bytes as f64 / total as f64;
    let mut buf = String::with_capacity(max_bytes + 4096);
    for (p, size) in &files {
        if *size <= 64 * 1024 {
            // Deterministic FNV-1a hash of the path decides inclusion.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in p.to_string_lossy().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            if (h % 1_000_000) as f64 / 1_000_000.0 >= ratio {
                continue;
            }
            if let Ok(content) = fs::read_to_string(p) {
                buf.push_str(&content);
                buf.push_str("\n<|eos|>\n");
            }
        } else if let Ok(content) = fs::read_to_string(p) {
            let mut take = ((*size as f64) * ratio) as usize;
            take = take.min(content.len());
            while take > 0 && !content.is_char_boundary(take) {
                take -= 1;
            }
            buf.push_str(&content[..take]);
            buf.push_str("\n<|eos|>\n");
        }
    }
    if buf.is_empty() {
        return collect_corpus_text(path, max_bytes);
    }
    Ok(buf)
}

/// Flat token dataset for causal LM pretraining.
pub struct TokenDataset {
    /// Contiguous sequence of encoded token IDs.
    pub tokens: Vec<i32>,
}

impl TokenDataset {
    /// Encode `text` with `tok` wrapped in `BOS_ID` and `EOS_ID`.
    pub fn from_text(text: &str, tok: &BpeTokenizer) -> Self {
        let mut tokens = vec![BOS_ID];
        tokens.extend(tok.encode(text));
        tokens.push(EOS_ID);
        Self { tokens }
    }

    /// Write raw little-endian `i32` tokens to a binary `.bin` file.
    pub fn save_bin(&self, path: &Path) -> Result<(), String> {
        let f = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.tokens.as_ptr() as *const u8,
                self.tokens.len() * std::mem::size_of::<i32>(),
            )
        };
        w.write_all(bytes).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load raw little-endian `i32` tokens from a binary `.bin` file.
    pub fn load_bin(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        let len = bytes.len() / std::mem::size_of::<i32>();
        let mut tokens = vec![0i32; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                tokens.as_mut_ptr() as *mut u8,
                len * std::mem::size_of::<i32>(),
            );
        }
        Ok(Self { tokens })
    }

    /// Sample random contiguous `(inputs, targets)` windows of length `seq_len`.
    pub fn sample_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut Rng,
    ) -> (Vec<i32>, Vec<i32>) {
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        let max_start = self.tokens.len().saturating_sub(seq_len + 1);
        for _ in 0..batch_size {
            let start = if max_start == 0 {
                0
            } else {
                (rng.next_u64() as usize) % max_start
            };
            for i in 0..seq_len {
                let idx = (start + i).min(self.tokens.len().saturating_sub(2));
                inputs.push(self.tokens[idx]);
                targets.push(self.tokens[idx + 1]);
            }
        }
        (inputs, targets)
    }
}

/// Agentic SFT example with loss masking:
/// Only assistant tokens (excluding `<|tool_result|>...<|/tool_result|>`) contribute to loss.
#[derive(Clone, Debug)]
pub struct SftExample {
    /// Input token IDs.
    pub tokens: Vec<i32>,
    /// Next-token targets (`IGNORE_INDEX` on system, user, and `<|tool_result|>` spans).
    pub targets: Vec<i32>,
}

/// Collection of loss-masked SFT training trajectories.
pub struct SftDataset {
    /// Parsed and masked SFT examples.
    pub examples: Vec<SftExample>,
}

impl SftDataset {
    /// Parse a file of trajectories separated by `\n---\n` or one ChatML trajectory per line (JSONL `{"text": "..."}` or raw).
    pub fn from_chatml_records(records: &[String], tok: &BpeTokenizer, max_seq_len: usize) -> Self {
        let mut examples = Vec::new();
        let assistant_prefix = tok.encode("assistant\n");

        for rec in records {
            let ids = tok.encode(rec);
            if ids.len() < 4 {
                continue;
            }
            let len = ids.len().min(max_seq_len + 1);
            let seq = &ids[..len];
            let mut inputs = Vec::with_capacity(seq.len() - 1);
            let mut targets = Vec::with_capacity(seq.len() - 1);

            // Build mask: true when inside an assistant turn and NOT inside <|tool_result|>
            let mut train_mask = vec![false; seq.len()];
            let mut in_assistant = false;
            let mut in_tool_result = false;
            let mut i = 0;
            while i < seq.len() {
                if seq[i] == IM_START_ID {
                    in_tool_result = false;
                    if i + 1 + assistant_prefix.len() <= seq.len()
                        && seq[i + 1..i + 1 + assistant_prefix.len()] == assistant_prefix[..]
                    {
                        in_assistant = true;
                        i += 1 + assistant_prefix.len();
                        continue;
                    } else {
                        in_assistant = false;
                    }
                } else if seq[i] == IM_END_ID {
                    if in_assistant {
                        train_mask[i] = true; // train to emit <|im_end|>
                    }
                    in_assistant = false;
                    in_tool_result = false;
                } else if seq[i] == TOOL_RESULT_START_ID {
                    if in_assistant {
                        in_tool_result = true;
                    }
                } else if seq[i] == TOOL_RESULT_END_ID {
                    in_tool_result = false;
                } else if in_assistant && !in_tool_result {
                    train_mask[i] = true;
                }
                i += 1;
            }

            for t in 0..seq.len() - 1 {
                inputs.push(seq[t]);
                if train_mask[t + 1] {
                    targets.push(seq[t + 1]);
                } else {
                    targets.push(IGNORE_INDEX);
                }
            }

            if targets.iter().any(|&t| t != IGNORE_INDEX) {
                examples.push(SftExample {
                    tokens: inputs,
                    targets,
                });
            }
        }
        Self { examples }
    }

    /// Load and mask SFT trajectories from a file using a native `BpeTokenizer`.
    pub fn from_file(path: &Path, tok: &BpeTokenizer, max_seq_len: usize) -> Result<Self, String> {
        let records = Self::read_record_chunks(path)?;
        Ok(Self::from_chatml_records(&records, tok, max_seq_len))
    }

    /// Universal ChatML / Gemma-turn SFT loader supporting both `.hsftok` and HuggingFace `tokenizer.json` (Qwen / Gemma).
    pub fn from_file_any(path: &Path, tok: &Tokenizer, max_seq_len: usize) -> Result<Self, String> {
        let records = Self::read_record_chunks(path)?;
        Ok(Self::from_records_any(&records, tok, max_seq_len))
    }

    /// Build masked SFT examples from pre-split records for either `.hsftok` or HF tokenizers.
    pub fn from_records_any(records: &[String], tok: &Tokenizer, max_seq_len: usize) -> Self {
        match tok {
            Tokenizer::Helium(bt) => Self::from_chatml_records(records, bt, max_seq_len),
            Tokenizer::Hf(_) | Tokenizer::TikToken(_) => {
                let mut examples = Vec::new();
                let chatml_asst = tok.encode("<|im_start|>assistant\n");
                let gemma_asst = tok.encode("<start_of_turn>model\n");
                let gemma4_asst = tok.encode("<|turn>model\n");
                let gemma_end = tok.encode("<end_of_turn>");
                let gemma4_end = tok.encode("<turn|>");
                let tr_start = tok.encode("<|tool_result|>");
                let tr_end = tok.encode("<|/tool_result|>");
                let im_end = tok.im_end_id();

                for rec in records {
                    let ids = tok.encode(rec);
                    if ids.len() < 4 {
                        continue;
                    }
                    let len = ids.len().min(max_seq_len + 1);
                    let seq = &ids[..len];
                    let mut train_mask = vec![false; seq.len()];
                    let mut in_assistant = false;
                    let mut in_tool_result = false;
                    let mut i = 0usize;

                    while i < seq.len() {
                        if !chatml_asst.is_empty()
                            && i + chatml_asst.len() <= seq.len()
                            && seq[i..i + chatml_asst.len()] == chatml_asst[..]
                        {
                            in_assistant = true;
                            in_tool_result = false;
                            i += chatml_asst.len();
                            continue;
                        }
                        if !gemma_asst.is_empty()
                            && i + gemma_asst.len() <= seq.len()
                            && seq[i..i + gemma_asst.len()] == gemma_asst[..]
                        {
                            in_assistant = true;
                            in_tool_result = false;
                            i += gemma_asst.len();
                            continue;
                        }
                        if !gemma4_asst.is_empty()
                            && i + gemma4_asst.len() <= seq.len()
                            && seq[i..i + gemma4_asst.len()] == gemma4_asst[..]
                        {
                            in_assistant = true;
                            in_tool_result = false;
                            i += gemma4_asst.len();
                            continue;
                        }
                        if !gemma_end.is_empty()
                            && i + gemma_end.len() <= seq.len()
                            && seq[i..i + gemma_end.len()] == gemma_end[..]
                        {
                            if in_assistant {
                                for k in 0..gemma_end.len() {
                                    train_mask[i + k] = true;
                                }
                            }
                            in_assistant = false;
                            in_tool_result = false;
                            i += gemma_end.len();
                            continue;
                        }
                        if !gemma4_end.is_empty()
                            && i + gemma4_end.len() <= seq.len()
                            && seq[i..i + gemma4_end.len()] == gemma4_end[..]
                        {
                            if in_assistant {
                                for k in 0..gemma4_end.len() {
                                    train_mask[i + k] = true;
                                }
                            }
                            in_assistant = false;
                            in_tool_result = false;
                            i += gemma4_end.len();
                            continue;
                        }
                        if Some(seq[i]) == tok.im_start_id() {
                            in_assistant = false;
                            in_tool_result = false;
                            i += 1;
                            continue;
                        }
                        if seq[i] == im_end {
                            if in_assistant {
                                train_mask[i] = true;
                            }
                            in_assistant = false;
                            in_tool_result = false;
                            i += 1;
                            continue;
                        }
                        if !tr_start.is_empty()
                            && i + tr_start.len() <= seq.len()
                            && seq[i..i + tr_start.len()] == tr_start[..]
                        {
                            if in_assistant {
                                in_tool_result = true;
                            }
                            i += tr_start.len();
                            continue;
                        }
                        if !tr_end.is_empty()
                            && i + tr_end.len() <= seq.len()
                            && seq[i..i + tr_end.len()] == tr_end[..]
                        {
                            in_tool_result = false;
                            i += tr_end.len();
                            continue;
                        }
                        if in_assistant && !in_tool_result {
                            train_mask[i] = true;
                        }
                        i += 1;
                    }

                    let mut inputs = Vec::with_capacity(seq.len() - 1);
                    let mut targets = Vec::with_capacity(seq.len() - 1);
                    for t in 0..seq.len() - 1 {
                        inputs.push(seq[t]);
                        targets.push(if train_mask[t + 1] { seq[t + 1] } else { IGNORE_INDEX });
                    }
                    if targets.iter().any(|&t| t != IGNORE_INDEX) {
                        examples.push(SftExample { tokens: inputs, targets });
                    }
                }
                Self { examples }
            }
        }
    }

    fn read_record_chunks(path: &Path) -> Result<Vec<String>, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let r = BufReader::new(f);
        let mut records = Vec::new();
        let mut cur = String::new();
        for line in r.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let trimmed = line.trim();
            if trimmed == "---" {
                if !cur.trim().is_empty() {
                    records.push(std::mem::take(&mut cur));
                }
                continue;
            }
            // Native OpenAI/SmolTalk JSONL support (`{"messages":[...]}`, `{"text":...}`, `{"prompt":...,"response":...}`).
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(j) = helium_core::json::parse_json(trimmed) {
                    if let Some(msgs) = j.get("messages").and_then(helium_core::json::JsonValue::as_arr) {
                        if !cur.trim().is_empty() {
                            records.push(std::mem::take(&mut cur));
                        }
                        let mut chatml = String::new();
                        for m in msgs {
                            let role = m.get("role").and_then(helium_core::json::JsonValue::as_str).unwrap_or("");
                            let content = m.get("content").and_then(helium_core::json::JsonValue::as_str).unwrap_or("");
                            if !role.is_empty() && !content.is_empty() {
                                chatml.push_str("<|im_start|>");
                                chatml.push_str(role);
                                chatml.push('\n');
                                chatml.push_str(content);
                                chatml.push_str("<|im_end|>\n");
                            }
                        }
                        if !chatml.is_empty() {
                            records.push(chatml);
                        }
                        continue;
                    }
                    if let Some(text) = j.get("text").and_then(helium_core::json::JsonValue::as_str) {
                        if !cur.trim().is_empty() {
                            records.push(std::mem::take(&mut cur));
                        }
                        if !text.trim().is_empty() {
                            records.push(text.to_string());
                        }
                        continue;
                    }
                    let prompt = j
                        .get("prompt")
                        .or_else(|| j.get("instruction"))
                        .and_then(helium_core::json::JsonValue::as_str);
                    let resp = j
                        .get("response")
                        .or_else(|| j.get("output"))
                        .and_then(helium_core::json::JsonValue::as_str);
                    if let (Some(p), Some(a)) = (prompt, resp) {
                        if !cur.trim().is_empty() {
                            records.push(std::mem::take(&mut cur));
                        }
                        records.push(format!(
                            "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
                        ));
                        continue;
                    }
                }
            }
            cur.push_str(&line);
            cur.push('\n');
        }
        if !cur.trim().is_empty() {
            records.push(cur);
        }
        Ok(records)
    }

    /// Sample random contiguous `(inputs, targets)` windows of length `seq_len`.
    pub fn sample_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut Rng,
    ) -> (Vec<i32>, Vec<i32>) {
        let mut inputs = vec![0i32; batch_size * seq_len];
        let mut targets = vec![IGNORE_INDEX; batch_size * seq_len];
        for b in 0..batch_size {
            let ex = &self.examples[(rng.next_u64() as usize) % self.examples.len()];
            let copy_len = ex.tokens.len().min(seq_len);
            let off = b * seq_len;
            inputs[off..off + copy_len].copy_from_slice(&ex.tokens[..copy_len]);
            targets[off..off + copy_len].copy_from_slice(&ex.targets[..copy_len]);
        }
        (inputs, targets)
    }
}

/// Abstract source of `(inputs, targets)` batches for pretraining and CPT loops.
pub trait BatchSource {
    /// Sample a training batch of shape `[batch_size, seq_len]`.
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>);
    /// Sample a held-out validation batch (defaults to `sample_batch`).
    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        self.sample_batch(batch_size, seq_len, rng)
    }
    /// Names of the held-out validation domains reported separately during evaluation.
    fn val_domains(&self) -> Vec<String> {
        vec!["val".to_string()]
    }
    /// Sample a validation batch from domain `domain` (index into [`BatchSource::val_domains`]).
    fn sample_domain_val_batch(
        &self,
        _domain: usize,
        batch_size: usize,
        seq_len: usize,
        rng: &mut Rng,
    ) -> (Vec<i32>, Vec<i32>) {
        self.sample_val_batch(batch_size, seq_len, rng)
    }
    /// Snapshot deterministic stream state for exact checkpoint resume.
    fn snapshot_cursor(&self, step: usize, rng: &Rng) -> Option<DatasetCursor> {
        Some(DatasetCursor {
            step,
            rng_state: snapshot_rng_state(rng),
            shard_offsets: Vec::new(),
            epoch: 0,
        })
    }
    /// Restore deterministic stream state from a previously saved [`DatasetCursor`].
    fn restore_cursor(&self, _cursor: &DatasetCursor) {}
}

fn sample_slice_range(toks: &[i32], start_lo: usize, start_hi: usize, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
    let mut inputs = Vec::with_capacity(batch_size * seq_len);
    let mut targets = Vec::with_capacity(batch_size * seq_len);
    let max_start = start_hi.saturating_sub(seq_len + 1).max(start_lo + 1);
    let span = max_start.saturating_sub(start_lo).max(1);
    for _ in 0..batch_size {
        let start = start_lo + ((rng.next_u64() as usize) % span);
        for i in 0..seq_len {
            let idx = (start + i).min(toks.len().saturating_sub(2));
            inputs.push(toks[idx]);
            targets.push(toks[idx + 1]);
        }
    }
    (inputs, targets)
}

impl BatchSource for MmapTokenDataset {
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let toks = self.tokens();
        let train_end = (toks.len() * 19 / 20).max(seq_len + 2).min(toks.len());
        sample_slice_range(toks, 0, train_end, batch_size, seq_len, rng)
    }
    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let toks = self.tokens();
        let val_start = (toks.len() * 19 / 20).min(toks.len().saturating_sub(seq_len + 2));
        sample_slice_range(toks, val_start, toks.len(), batch_size, seq_len, rng)
    }
}

impl BatchSource for TokenDataset {
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let train_end = (self.tokens.len() * 19 / 20).max(seq_len + 2).min(self.tokens.len());
        sample_slice_range(&self.tokens, 0, train_end, batch_size, seq_len, rng)
    }
    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let val_start = (self.tokens.len() * 19 / 20).min(self.tokens.len().saturating_sub(seq_len + 2));
        sample_slice_range(&self.tokens, val_start, self.tokens.len(), batch_size, seq_len, rng)
    }
}

/// Fraction of each training shard held out (at its tail) as a per-domain validation split
/// when explicit validation shard(s) are also present.
const SHARD_HOLDOUT_FRAC: f64 = 0.01;
/// Minimum number of held-out tokens per training shard when explicit validation shard(s) exist.
const SHARD_MIN_HOLDOUT: usize = 16_384;
/// Fraction of each shard reserved as a clean tail validation slice when NO explicit `val*.bin` shard exists.
const TAIL_VAL_FRAC: f64 = 0.02;
/// Maximum number of tail tokens reserved per shard when NO explicit `val*.bin` shard exists.
const TAIL_VAL_MAX: usize = 4_000_000;
/// Minimum tail tokens reserved per shard (capped to `len / 5`) so at least 1 window is available.
const TAIL_VAL_MIN: usize = 1024;

/// A held-out validation range inside one shard.
#[derive(Clone, Debug)]
struct ValDomain {
    name: String,
    shard: usize,
    lo: usize,
    hi: usize,
}

/// Multi-shard memory-mapped dataset for terabyte-scale pretraining corpora.
///
/// * Shards whose file stem is `val`, starts with `val_`/`val-`, ends in `_val`, or contains
///   `_val_` are **validation-only**.
/// * If no explicit validation shard exists, **100% of domain shards remain active in training**,
///   and each shard reserves a clean tail slice (2% of tokens, capped at 4M tokens, min 1 window)
///   for strictly disjoint per-domain validation.
/// * Training batches are drawn from shards **proportionally to their training token count**
///   (optionally multiplied by per-shard mixture weights), so small shards are not massively
///   over-sampled (repeated) relative to large ones.
pub struct ShardedMmapDataset {
    /// Memory-mapped shard handles in sorted filename order.
    pub shards: Vec<MmapTokenDataset>,
    /// Shard file stems aligned with `shards`.
    pub names: Vec<String>,
    /// Whether each shard is used exclusively for validation.
    pub val_only: Vec<bool>,
    holdout: Vec<usize>,
    train_idx: Vec<usize>,
    cum_weights: Vec<f64>,
    domains: Vec<ValDomain>,
    /// Per-shard count of training windows drawn so far (drives without-replacement sampling).
    cursors: Vec<std::sync::atomic::AtomicUsize>,
    /// Highest epoch observed/restored across training shards.
    epoch: std::sync::atomic::AtomicUsize,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn is_val_shard_name(stem: &str) -> bool {
    stem == "val"
        || stem.starts_with("val_")
        || stem.starts_with("val-")
        || stem.ends_with("_val")
        || stem.contains("_val_")
}

impl ShardedMmapDataset {
    /// Open all `.bin` shards inside `dir` sorted lexicographically, sampling proportionally to size.
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        Self::open_dir_weighted(dir, &[])
    }

    /// Open all `.bin` shards in `dir`, multiplying the sampling weight of every shard whose file
    /// stem contains `pattern` by `multiplier` (first matching pattern wins).
    pub fn open_dir_weighted(dir: &Path, weights: &[(String, f64)]) -> Result<Self, String> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("bin") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("No .bin shards found in {}", dir.display()));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut names = Vec::with_capacity(paths.len());
        for p in &paths {
            shards.push(MmapTokenDataset::open(p)?);
            names.push(p.file_stem().and_then(|s| s.to_str()).unwrap_or("shard").to_string());
        }
        Self::from_shards(shards, names, weights)
    }

    /// Build the dataset from already-opened shards (see [`ShardedMmapDataset::open_dir_weighted`]).
    pub fn from_shards(
        shards: Vec<MmapTokenDataset>,
        names: Vec<String>,
        weights: &[(String, f64)],
    ) -> Result<Self, String> {
        let n = shards.len();
        let mut val_only: Vec<bool> = names.iter().map(|s| is_val_shard_name(s)).collect();
        if val_only.iter().all(|&v| v) {
            // Never leave zero training shards.
            val_only.iter_mut().for_each(|v| *v = false);
        }
        let has_explicit_val = val_only.iter().any(|&v| v);

        let mut holdout = vec![0usize; n];
        for i in 0..n {
            if val_only[i] {
                continue;
            }
            let len = shards[i].len;
            if has_explicit_val {
                if len >= 20 * SHARD_MIN_HOLDOUT {
                    holdout[i] = ((len as f64 * SHARD_HOLDOUT_FRAC) as usize).max(SHARD_MIN_HOLDOUT);
                }
            } else {
                // No explicit val*.bin shard: keep 100% of domain shards active in training and
                // reserve a clean tail slice (2%, capped at 4M tokens, min 1 window) per shard.
                let two_pct = (len as f64 * TAIL_VAL_FRAC) as usize;
                let h = two_pct
                    .min(TAIL_VAL_MAX)
                    .max(TAIL_VAL_MIN.min(len / 5))
                    .min(len / 2);
                holdout[i] = h;
            }
        }

        let mut domains = Vec::new();
        for i in 0..n {
            let len = shards[i].len;
            if val_only[i] {
                domains.push(ValDomain { name: names[i].clone(), shard: i, lo: 0, hi: len });
            } else if holdout[i] > 0 {
                domains.push(ValDomain { name: names[i].clone(), shard: i, lo: len - holdout[i], hi: len });
            }
        }
        if domains.is_empty() {
            // Tiny corpora: fall back to a 5% tail holdout on every shard.
            for i in 0..n {
                let len = shards[i].len;
                holdout[i] = len / 20;
                domains.push(ValDomain { name: names[i].clone(), shard: i, lo: len - holdout[i], hi: len });
            }
        }

        let mut train_idx = Vec::new();
        let mut cum_weights = Vec::new();
        let mut acc = 0.0f64;
        for i in 0..n {
            if val_only[i] {
                continue;
            }
            let mult = weights
                .iter()
                .find(|(pat, _)| names[i].contains(pat.as_str()))
                .map(|(_, w)| *w)
                .unwrap_or(1.0);
            if mult <= 0.0 {
                continue;
            }
            let train_tokens = shards[i].len.saturating_sub(holdout[i]);
            acc += train_tokens as f64 * mult;
            train_idx.push(i);
            cum_weights.push(acc);
        }
        if train_idx.is_empty() || acc <= 0.0 {
            return Err("No trainable shards (all shards are validation-only or weighted to zero)".into());
        }
        let cursors = (0..n).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        let epoch = std::sync::atomic::AtomicUsize::new(0);
        Ok(Self { shards, names, val_only, holdout, train_idx, cum_weights, domains, cursors, epoch })
    }

    /// Snapshot the exact deterministic stream cursor (step, RNG state, per-shard offsets, epoch).
    pub fn snapshot_cursor(&self, step: usize, rng: &Rng) -> DatasetCursor {
        let shard_offsets = self
            .cursors
            .iter()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .collect();
        DatasetCursor {
            step,
            rng_state: snapshot_rng_state(rng),
            shard_offsets,
            epoch: self.epoch.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Restore per-shard window offsets and epoch from a previously saved [`DatasetCursor`].
    pub fn restore_cursor(&self, cursor: &DatasetCursor) {
        for (c, &off) in self.cursors.iter().zip(cursor.shard_offsets.iter()) {
            c.store(off, std::sync::atomic::Ordering::Relaxed);
        }
        self.epoch
            .store(cursor.epoch, std::sync::atomic::Ordering::Relaxed);
    }

    /// Number of training tokens in shard `i` (excluding its held-out tail).
    pub fn train_tokens(&self, i: usize) -> usize {
        if self.val_only[i] {
            0
        } else {
            self.shards[i].len.saturating_sub(self.holdout[i])
        }
    }

    /// Sampling probability of shard `i` for training batches.
    pub fn sample_prob(&self, i: usize) -> f64 {
        let total = *self.cum_weights.last().unwrap_or(&1.0);
        match self.train_idx.iter().position(|&s| s == i) {
            Some(k) => {
                let prev = if k == 0 { 0.0 } else { self.cum_weights[k - 1] };
                (self.cum_weights[k] - prev) / total
            }
            None => 0.0,
        }
    }

    /// Print a per-shard mixture table with the expected number of epochs over each shard for a
    /// run that consumes `planned_tokens` training tokens, warning about heavy repetition.
    pub fn describe(&self, planned_tokens: usize) {
        println!("[Helium Data] {:<28} {:>13} {:>8} {:>9} {:>8}", "shard", "train_tokens", "mix %", "epochs", "role");
        let mut worst = 0.0f64;
        for i in 0..self.shards.len() {
            let tt = self.train_tokens(i);
            let p = self.sample_prob(i);
            let epochs = if tt > 0 { planned_tokens as f64 * p / tt as f64 } else { 0.0 };
            worst = worst.max(epochs);
            let role = if self.val_only[i] {
                "val"
            } else if self.holdout[i] > 0 {
                "train+val"
            } else {
                "train"
            };
            println!(
                "[Helium Data] {:<28} {:>13} {:>7.2}% {:>9.2} {:>8}",
                self.names[i],
                if self.val_only[i] { self.shards[i].len } else { tt },
                100.0 * p,
                epochs,
                role
            );
        }
        if worst > 4.0 {
            println!(
                "[Helium Data] WARNING: a shard will be repeated {worst:.1}x; beyond ~4 epochs repeated data yields sharply diminishing returns and encourages memorization. Add data or down-weight it with --mix-weights."
            );
        }
    }
}

impl BatchSource for ShardedMmapDataset {
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let total = *self.cum_weights.last().unwrap_or(&1.0);
        let r = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
        let k = self.cum_weights.partition_point(|&c| c <= r).min(self.train_idx.len() - 1);
        let s = self.train_idx[k];
        let toks = self.shards[s].tokens();
        let hi = toks.len().saturating_sub(self.holdout[s]).max(seq_len + 2).min(toks.len());
        // Without-replacement sampling: each shard is cut into non-overlapping `seq_len` windows that
        // are visited in a pseudo-random permutation, re-shuffled every epoch. Uniform random starts
        // (with replacement) re-show ~21% overlapping tokens in a half-epoch run and leave others unseen.
        let n_win = (hi - 1) / seq_len;
        if n_win < 2 {
            return sample_slice_range(toks, 0, hi, batch_size, seq_len, rng);
        }
        let mut mult = ((n_win as f64 * 0.618_033_988_7) as usize) | 1;
        while gcd(mult, n_win) != 1 {
            mult += 2;
        }
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for _ in 0..batch_size {
            let c = self.cursors[s].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (epoch, j) = (c / n_win, c % n_win);
            self.epoch
                .fetch_max(epoch, std::sync::atomic::Ordering::Relaxed);
            let mut h = (s as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (epoch as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
            h ^= h >> 29;
            let offset = (h % n_win as u64) as usize;
            let w = ((mult as u128 * j as u128 + offset as u128) % n_win as u128) as usize;
            let start = w * seq_len;
            inputs.extend_from_slice(&toks[start..start + seq_len]);
            targets.extend_from_slice(&toks[start + 1..start + seq_len + 1]);
        }
        (inputs, targets)
    }
    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let d = (rng.next_u64() as usize) % self.domains.len();
        self.sample_domain_val_batch(d, batch_size, seq_len, rng)
    }
    fn val_domains(&self) -> Vec<String> {
        self.domains.iter().map(|d| d.name.clone()).collect()
    }
    fn sample_domain_val_batch(
        &self,
        domain: usize,
        batch_size: usize,
        seq_len: usize,
        rng: &mut Rng,
    ) -> (Vec<i32>, Vec<i32>) {
        let d = &self.domains[domain.min(self.domains.len() - 1)];
        let toks = self.shards[d.shard].tokens();
        let lo = d.lo.min(toks.len().saturating_sub(seq_len + 2));
        sample_slice_range(toks, lo, d.hi, batch_size, seq_len, rng)
    }
    fn snapshot_cursor(&self, step: usize, rng: &Rng) -> Option<DatasetCursor> {
        Some(ShardedMmapDataset::snapshot_cursor(self, step, rng))
    }
    fn restore_cursor(&self, cursor: &DatasetCursor) {
        ShardedMmapDataset::restore_cursor(self, cursor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helium_tokenizer::{THOUGHT_START_ID, TOOL_CALL_START_ID};

    #[test]
    fn test_sharded_dataset_proportional_mix_and_disjoint_val() {
        let dir = std::env::temp_dir().join(format!("hsf_shard_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // Shard values encode their identity: big=1, small=2, val=3; big also marks its tail with 7.
        let big_len = 400_000usize;
        let mut big: Vec<i32> = vec![1; big_len];
        let holdout = ((big_len as f64 * SHARD_HOLDOUT_FRAC) as usize).max(SHARD_MIN_HOLDOUT);
        for t in big.iter_mut().skip(big_len - holdout) {
            *t = 7;
        }
        TokenDataset { tokens: big }.save_bin(&dir.join("shard_00_big.bin")).unwrap();
        TokenDataset { tokens: vec![2; 40_000] }.save_bin(&dir.join("shard_01_small.bin")).unwrap();
        TokenDataset { tokens: vec![3; 50_000] }.save_bin(&dir.join("shard_02_docs_val.bin")).unwrap();

        let ds = ShardedMmapDataset::open_dir(&dir).unwrap();
        assert!(ds.val_only[2] && !ds.val_only[0] && !ds.val_only[1]);
        assert_eq!(ds.val_domains(), vec!["shard_00_big".to_string(), "shard_02_docs_val".to_string()]);

        let mut rng = Rng::new(7);
        let (mut n_big, mut n_small) = (0usize, 0usize);
        for _ in 0..4000 {
            let (inp, _) = ds.sample_batch(1, 64, &mut rng);
            assert!(!inp.contains(&3), "validation-only shard leaked into training");
            assert!(!inp.contains(&7), "held-out tail leaked into training");
            if inp[0] == 1 { n_big += 1 } else if inp[0] == 2 { n_small += 1 }
        }
        // Expected small share = 40k / (40k + 400k - holdout) ~= 9.4%; uniform-by-shard would be 50%.
        let frac_small = n_small as f64 / (n_big + n_small) as f64;
        assert!(frac_small > 0.06 && frac_small < 0.13, "small shard share {frac_small}");

        for _ in 0..50 {
            let (inp, _) = ds.sample_domain_val_batch(0, 1, 64, &mut rng);
            assert!(inp.iter().all(|&t| t == 7), "per-domain val must come from the held-out tail");
            let (inp, _) = ds.sample_domain_val_batch(1, 1, 64, &mut rng);
            assert!(inp.iter().all(|&t| t == 3));
        }
        let weighted = ShardedMmapDataset::open_dir_weighted(&dir, &[("small".to_string(), 0.0)]).unwrap();
        assert_eq!(weighted.sample_prob(1), 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sharded_sampling_is_without_replacement() {
        let dir = std::env::temp_dir().join(format!("hsf_shard_perm_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TokenDataset { tokens: (0..100_000).collect() }.save_bin(&dir.join("shard_00_seq.bin")).unwrap();
        let ds = ShardedMmapDataset::open_dir(&dir).unwrap();
        let seq = 64usize;
        let hi = 100_000 - ds.holdout[0];
        let n_win = (hi - 1) / seq;
        let mut rng = Rng::new(3);
        let mut starts = std::collections::HashSet::new();
        for _ in 0..n_win {
            let (inp, tgt) = ds.sample_batch(1, seq, &mut rng);
            assert_eq!(inp[0] as usize % seq, 0, "windows must be aligned and non-overlapping");
            assert_eq!(tgt[seq - 1], inp[seq - 1] + 1);
            assert!((inp[seq - 1] as usize) < hi, "window crossed into held-out tail");
            assert!(starts.insert(inp[0]), "window repeated within one epoch");
        }
        assert_eq!(starts.len(), n_win, "one epoch must cover every window exactly once");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sft_dataset_masking_and_file() {
        let tok = BpeTokenizer::byte_level();
        let rec = "<|im_start|>system\nWait for <|tool_result|> before answering.<|im_end|>\n<|im_start|>user\nList files.<|im_end|>\n<|im_start|>assistant\n<|thought|>Listing.<|/thought|>\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\n<|tool_result|>\nCargo.toml\n<|/tool_result|>\nFound Cargo.toml.<|im_end|>";
        let ds = SftDataset::from_chatml_records(&[rec.to_string()], &tok, 512);
        assert_eq!(ds.examples.len(), 1);
        let unmasked: Vec<i32> = ds.examples[0].targets.iter().copied().filter(|&t| t != IGNORE_INDEX).collect();
        let decoded = tok.decode(&unmasked);
        assert!(unmasked.contains(&THOUGHT_START_ID), "Missing THOUGHT_START_ID: {decoded}");
        assert!(unmasked.contains(&TOOL_CALL_START_ID), "Missing TOOL_CALL_START_ID: {decoded}");
        assert!(!decoded.contains("Cargo.toml\n<|/tool_result|>"), "Tool result leaked into loss");
        assert!(decoded.contains("Found Cargo.toml."));
    }

    #[test]
    fn test_sharded_dataset_no_val_shard_keeps_all_domains_active_and_disjoint() {
        let dir = std::env::temp_dir().join(format!("hsf_shard_noval_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 3 domain shards, NO explicit val*.bin shard.
        // Mark each shard's body with (10, 20, 30) and its tail 2% (min 1024) with (100, 200, 300).
        let specs = [
            ("alpha.bin", 60_000usize, 10i32, 100i32),
            ("beta.bin", 80_000usize, 20i32, 200i32),
            ("gamma.bin", 70_000usize, 30i32, 300i32),
        ];
        for &(name, len, body_tok, tail_tok) in &specs {
            let hold = ((len as f64 * TAIL_VAL_FRAC) as usize)
                .min(TAIL_VAL_MAX)
                .max(TAIL_VAL_MIN.min(len / 5))
                .min(len / 2);
            let mut toks = vec![body_tok; len];
            for t in toks.iter_mut().skip(len - hold) {
                *t = tail_tok;
            }
            TokenDataset { tokens: toks }.save_bin(&dir.join(name)).unwrap();
        }

        let ds = ShardedMmapDataset::open_dir(&dir).unwrap();
        assert_eq!(ds.val_only, vec![false, false, false], "No domain shard should be dropped to val-only");
        for i in 0..3 {
            assert!(ds.train_tokens(i) > 0, "Shard {i} must remain active in training");
            assert!(ds.sample_prob(i) > 0.1, "Shard {i} must have non-zero train sampling prob");
        }
        assert_eq!(ds.val_domains(), vec!["alpha", "beta", "gamma"]);

        let mut rng = Rng::new(42);
        let mut counts = [0usize; 3];
        for _ in 0..1500 {
            let (inp, tgt) = ds.sample_batch(1, 64, &mut rng);
            for &t in inp.iter().chain(tgt.iter()) {
                assert!(
                    t != 100 && t != 200 && t != 300,
                    "Tail validation token {t} leaked into training batch!"
                );
            }
            match inp[0] {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                other => panic!("Unexpected train token {other}"),
            }
        }
        assert!(
            counts[0] > 100 && counts[1] > 100 && counts[2] > 100,
            "All 3 domain shards must be actively sampled in training, got {counts:?}"
        );

        // Verify each domain's validation batches come STRICTLY from its disjoint tail slice.
        let expected_tail = [100i32, 200, 300];
        for (d, &exp) in expected_tail.iter().enumerate() {
            for _ in 0..40 {
                let (vi, vt) = ds.sample_domain_val_batch(d, 1, 64, &mut rng);
                assert!(
                    vi.iter().all(|&t| t == exp) && vt.iter().all(|&t| t == exp),
                    "Val domain {d} leaked non-tail tokens"
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dataset_cursor_snapshot_restore_exact_replay() {
        let dir = std::env::temp_dir().join(format!("hsf_cursor_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        TokenDataset { tokens: (0..25_000).collect() }
            .save_bin(&dir.join("domain_a.bin"))
            .unwrap();
        TokenDataset { tokens: (100_000..130_000).collect() }
            .save_bin(&dir.join("domain_b.bin"))
            .unwrap();

        let ds1 = ShardedMmapDataset::open_dir(&dir).unwrap();
        let mut rng1 = Rng::new(123456789);

        // Advance 37 batches
        for _ in 0..37 {
            let _ = ds1.sample_batch(2, 32, &mut rng1);
        }

        // Snapshot cursor, roundtrip through JSON file on disk
        let cursor = ds1.snapshot_cursor(37, &rng1);
        let cursor_file = dir.join("run.cursor.json");
        cursor.save(&cursor_file).unwrap();
        let reloaded = DatasetCursor::load(&cursor_file).unwrap();
        assert_eq!(cursor, reloaded);

        // Record the next 25 batches from the uninterrupted run
        let mut expected_batches = Vec::new();
        for _ in 0..25 {
            expected_batches.push(ds1.sample_batch(2, 32, &mut rng1));
        }

        // Open a fresh dataset instance, restore cursor + RNG state, and verify exact bit-for-bit match
        let ds2 = ShardedMmapDataset::open_dir(&dir).unwrap();
        ds2.restore_cursor(&reloaded);
        let mut rng2 = restore_rng_state(reloaded.rng_state);
        for (idx, exp) in expected_batches.iter().enumerate() {
            let got = ds2.sample_batch(2, 32, &mut rng2);
            assert_eq!(got, *exp, "Restored cursor batch {idx} diverged from uninterrupted run");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
