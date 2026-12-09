//! Pretraining, Continual Pre-Training (CPT), & Agentic Supervised Fine-Tuning (SFT) pipeline for Helium Superfluid.

pub mod cpt;
pub use cpt::{
    format_causal_jsonl_record, mask_eos_boundaries, normalize_hex_runs, pack_cpt_corpus,
    train_cpt, BoundaryMaskedSource, CptConfig, CptPackConfig, MixtureComponent, MixtureDataset,
};

use helium_core::checkpoint::{load_checkpoint, save_checkpoint};
use helium_core::lora::{LoraAdapter, LoraConfig};
use helium_core::{layer_param_indices, AdamW, AdamWConfig, LrSchedule, ModelConfig, Rng, Transformer};
use helium_tokenizer::{
    BpeTokenizer, Tokenizer, BOS_ID, EOS_ID, IM_END_ID, IM_START_ID, TOOL_RESULT_END_ID,
    TOOL_RESULT_START_ID,
};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Cross-entropy target sentinel indicating masked tokens excluded from loss.
pub const IGNORE_INDEX: i32 = -100;

/// Hyperparameters and I/O configuration shared across pretraining, SFT, and LoRA runs.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Micro-batch size per forward/backward pass.
    pub batch_size: usize,
    /// Sequence length in tokens.
    pub seq_len: usize,
    /// Number of micro-batches accumulated before each optimizer step.
    pub grad_accum_steps: usize,
    /// Total optimizer steps to execute.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Minimum cosine/WSD decay learning rate.
    pub min_lr: f32,
    /// Linear warmup steps before decay.
    pub warmup_steps: usize,
    /// AdamW decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Global gradient norm clipping threshold.
    pub grad_clip: f32,
    /// Step interval for console loss/speed logging.
    pub log_every: usize,
    /// Step interval for validation evaluation (0 disables).
    pub eval_every: usize,
    /// Step interval for intermediate checkpoint saves (0 saves only at end).
    pub save_every: usize,
    /// Output `.hsf` checkpoint path.
    pub checkpoint_out: PathBuf,
    /// Optional checkpoint path to resume weights and step counter from.
    pub resume_from: Option<PathBuf>,
    /// Recompute layer activations during backward to reduce memory usage.
    pub grad_checkpoint: bool,
    /// Deterministic PRNG seed for batch sampling and initialization.
    pub seed: u64,
    /// Number of validation batches averaged per validation domain at each evaluation.
    pub eval_batches: usize,
    /// Learning-rate schedule used by pretraining (`Cosine` or `Wsd`).
    pub schedule: LrSchedule,
    /// CUDA device IDs to train on (default: `[0]`; multiple IDs enable multi-GPU DDP).
    pub devices: Vec<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            seq_len: 128,
            grad_accum_steps: 1,
            steps: 200,
            lr: 6e-4,
            min_lr: 6e-5,
            warmup_steps: 20,
            weight_decay: 0.1,
            grad_clip: 1.0,
            log_every: 10,
            eval_every: 50,
            save_every: 100,
            checkpoint_out: PathBuf::from("checkpoints/helium_latest.hsf"),
            resume_from: None,
            grad_checkpoint: false,
            seed: 42,
            eval_batches: 4,
            schedule: LrSchedule::Cosine,
            devices: vec![0],
        }
    }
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
            Tokenizer::Hf(ht) => {
                let mut examples = Vec::new();
                let chatml_asst = ht.encode("<|im_start|>assistant\n");
                let gemma_asst = ht.encode("<start_of_turn>model\n");
                let tr_start = ht.encode("<|tool_result|>");
                let tr_end = ht.encode("<|/tool_result|>");
                let im_end = ht.im_end_id.unwrap_or(ht.eos_id);

                for rec in records {
                    let ids = ht.encode(rec);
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
                        if Some(seq[i]) == ht.im_start_id {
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
            if line.trim() == "---" {
                if !cur.trim().is_empty() {
                    records.push(std::mem::take(&mut cur));
                }
            } else {
                cur.push_str(&line);
                cur.push('\n');
            }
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

/// Fraction of each training shard held out (at its tail) as a per-domain validation split.
const SHARD_HOLDOUT_FRAC: f64 = 0.01;
/// Minimum number of held-out tokens per training shard when a holdout is taken.
const SHARD_MIN_HOLDOUT: usize = 16_384;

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
/// * Shards whose file stem ends in `_val` (or contains `_val_`) are **validation-only**. For
///   backward compatibility, if no shard is tagged and there are several shards, the last shard
///   (sorted by name) is validation-only.
/// * Every training shard large enough holds out its final ~1% as a per-domain validation split,
///   so evaluation reports loss on *every* data domain, not just one.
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
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn is_val_shard_name(stem: &str) -> bool {
    stem.ends_with("_val") || stem.contains("_val_")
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
        if n > 1 && !val_only.iter().any(|&v| v) {
            val_only[n - 1] = true;
        }
        if val_only.iter().all(|&v| v) {
            // Never leave zero training shards.
            val_only.iter_mut().for_each(|v| *v = false);
        }

        let mut holdout = vec![0usize; n];
        for i in 0..n {
            if val_only[i] {
                continue;
            }
            let len = shards[i].len;
            if len >= 20 * SHARD_MIN_HOLDOUT {
                holdout[i] = ((len as f64 * SHARD_HOLDOUT_FRAC) as usize).max(SHARD_MIN_HOLDOUT);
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
        Ok(Self { shards, names, val_only, holdout, train_idx, cum_weights, domains, cursors })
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
}

/// Run causal language-model pretraining using `CudaDeviceTrainer` (when available) or host `AdamW`.
pub fn train_pretrain<D: BatchSource>(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset: &D,
) -> Result<Transformer, String> {
    let mut opt_cfg = AdamWConfig {
        lr: train_cfg.lr,
        min_lr: train_cfg.min_lr,
        weight_decay: train_cfg.weight_decay,
        grad_clip: train_cfg.grad_clip,
        warmup_steps: train_cfg.warmup_steps,
        total_steps: train_cfg.steps,
        schedule: train_cfg.schedule,
        ..Default::default()
    };

    let (mut model, mut opt) = if let Some(ref resume) = train_cfg.resume_from {
        let (m, _) = load_checkpoint(resume, None)?;
        let mut o = AdamW::new(&m, opt_cfg.clone());
        let (m2, step) = load_checkpoint(resume, Some(&mut o))?;
        o.step = step;
        opt_cfg.total_steps = train_cfg.steps.max(step + 1);
        o.config = opt_cfg;
        (m2, o)
    } else {
        let m = Transformer::new(model_cfg, train_cfg.seed)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    };

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x5555_aaaa);
    let devices = if train_cfg.devices.is_empty() {
        vec![0usize]
    } else {
        train_cfg.devices.clone()
    };

    let mut cuda_trainers: Vec<helium_kernels::CudaDeviceTrainer> = Vec::new();
    if helium_kernels::cuda_available() && model.config.is_cuda_trainer_compatible() {
        for &dev_id in &devices {
            match create_cuda_trainer_on_device(
                &model,
                &opt,
                train_cfg.batch_size * train_cfg.seq_len,
                dev_id as i32,
                train_cfg.grad_checkpoint,
            ) {
                Some(ct) => cuda_trainers.push(ct),
                None => {
                    if devices.len() > 1 {
                        return Err(format!("Failed to initialize CUDA trainer on device {dev_id}"));
                    }
                    break;
                }
            }
        }
    }
    if cuda_trainers.len() > 1 {
        println!(
            "[Helium Pretrain] Multi-GPU DDP active on {} devices {:?} (grad_checkpoint={})",
            cuda_trainers.len(),
            devices,
            train_cfg.grad_checkpoint
        );
    } else if cuda_trainers.len() == 1 {
        println!(
            "[Helium Pretrain] GPU-resident CUDA trainer active on device {} (zero per-op PCIe copies, grad_checkpoint={})",
            cuda_trainers[0].device_id(),
            train_cfg.grad_checkpoint
        );
    }

    let n_dev = cuda_trainers.len().max(1);
    let per_dev_accum = (train_cfg.grad_accum_steps + n_dev - 1) / n_dev;
    let total_micro_batches = if cuda_trainers.len() > 1 {
        per_dev_accum * n_dev
    } else {
        train_cfg.grad_accum_steps
    };
    let tokens_per_step = train_cfg.batch_size * train_cfg.seq_len * total_micro_batches;

    println!(
        "[Helium Pretrain] params={} | steps={} | tok/step={} | seq_len={}",
        model.config.param_count(),
        train_cfg.steps,
        tokens_per_step,
        train_cfg.seq_len
    );

    let start_step = opt.step;
    if start_step > 0 {
        // Replay the data stream so a resumed run continues where it stopped instead of re-reading
        // the beginning of every shard's permutation (which would silently repeat data).
        let t_ff = Instant::now();
        for _ in 0..start_step * total_micro_batches {
            let _ = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
        }
        println!(
            "[Helium Pretrain] resumed at step {start_step}: fast-forwarded data stream in {:.1}s",
            t_ff.elapsed().as_secs_f32()
        );
    }
    let mut best_val_loss = f32::INFINITY;
    let metrics_path = train_cfg.checkpoint_out.with_extension("metrics.jsonl");
    let best_path = train_cfg.checkpoint_out.with_extension("best.hsf");

    for step in (start_step + 1)..=train_cfg.steps {
        let t0 = Instant::now();
        let mut total_loss = 0.0f32;
        if cuda_trainers.len() == 1 {
            // Single-GPU fast path (zero thread/allreduce overhead).
            let ct = &cuda_trainers[0];
            ct.zero_grad();
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = ct.forward_backward(
                    &inputs,
                    &targets,
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    IGNORE_INDEX,
                );
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
        } else if cuda_trainers.len() > 1 {
            // Multi-GPU DDP: shard micro-batches across devices in parallel, then allreduce gradients.
            let mut dev_batches: Vec<Vec<(Vec<i32>, Vec<i32>)>> = Vec::with_capacity(n_dev);
            for _ in 0..n_dev {
                let mut b = Vec::with_capacity(per_dev_accum);
                for _ in 0..per_dev_accum {
                    b.push(dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng));
                }
                dev_batches.push(b);
            }
            let mut dev_losses = vec![0.0f32; n_dev];
            let bs = train_cfg.batch_size;
            let sl = train_cfg.seq_len;
            std::thread::scope(|s| {
                for ((ct, batches), loss_slot) in cuda_trainers
                    .iter()
                    .zip(dev_batches.iter())
                    .zip(dev_losses.iter_mut())
                {
                    s.spawn(move || {
                        ct.zero_grad();
                        let mut acc = 0.0f32;
                        for (inputs, targets) in batches {
                            let (loss, _) = ct.forward_backward(inputs, targets, bs, sl, IGNORE_INDEX);
                            acc += loss / per_dev_accum as f32;
                        }
                        *loss_slot = acc;
                    });
                }
            });
            total_loss = dev_losses.iter().sum::<f32>() / n_dev as f32;
            if !helium_kernels::CudaDeviceTrainer::allreduce_grads(&cuda_trainers) {
                return Err("Multi-GPU gradient allreduce failed".into());
            }
        } else {
            for g in &mut grads {
                g.zero_grad();
            }
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = if train_cfg.grad_checkpoint {
                    model.forward_backward_checkpointed(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        &mut grads,
                    )
                } else {
                    model.forward_backward(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        &mut grads,
                    )
                };
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
            if train_cfg.grad_accum_steps > 1 {
                let inv = 1.0 / train_cfg.grad_accum_steps as f32;
                for g in &mut grads {
                    for v in &mut g.data {
                        *v *= inv;
                    }
                }
            }
        }

        let (grad_norm, lr) = if cuda_trainers.len() == 1 {
            opt.step += 1;
            let lr = opt.current_lr();
            let inv = 1.0 / train_cfg.grad_accum_steps as f32;
            let gn = cuda_trainers[0].adamw_step(
                inv,
                lr,
                opt.config.beta1,
                opt.config.beta2,
                opt.config.eps,
                opt.config.weight_decay,
                opt.config.grad_clip,
                opt.step,
            );
            (gn, lr)
        } else if cuda_trainers.len() > 1 {
            opt.step += 1;
            let lr = opt.current_lr();
            let inv = 1.0 / per_dev_accum as f32;
            let (b1, b2, eps, wd, clip, step_num) = (
                opt.config.beta1,
                opt.config.beta2,
                opt.config.eps,
                opt.config.weight_decay,
                opt.config.grad_clip,
                opt.step,
            );
            let mut gnorms = vec![0.0f32; n_dev];
            std::thread::scope(|s| {
                for (ct, gn_slot) in cuda_trainers.iter().zip(gnorms.iter_mut()) {
                    s.spawn(move || {
                        *gn_slot = ct.adamw_step(inv, lr, b1, b2, eps, wd, clip, step_num);
                    });
                }
            });
            (gnorms[0], lr)
        } else {
            opt.step(&mut model, &grads)
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-6);
        let tok_s = tokens_per_step as f32 / dt;

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!(
                "step {:>5}/{} | loss {:.4} | ppl {:>7.2} | gnorm {:.3} | lr {:.2e} | {:.0} tok/s",
                step,
                train_cfg.steps,
                total_loss,
                total_loss.exp().min(99999.9),
                grad_norm,
                lr,
                tok_s
            );
        }

        if train_cfg.eval_every > 0 && (step % train_cfg.eval_every == 0 || step == train_cfg.steps) {
            // Fixed seed => identical validation windows at every evaluation (low-noise comparisons).
            let mut erng = Rng::new(train_cfg.seed ^ 0x00E7_A11D);
            let domains = dataset.val_domains();
            let mut per_domain: Vec<(String, f32)> = Vec::with_capacity(domains.len());
            for (d, name) in domains.iter().enumerate() {
                let (mut sum, mut cnt) = (0.0f64, 0usize);
                for _ in 0..train_cfg.eval_batches.max(1) {
                    let (vi, vt) =
                        dataset.sample_domain_val_batch(d, train_cfg.batch_size, train_cfg.seq_len, &mut erng);
                    let (l, v) = if let Some(ct) = cuda_trainers.first() {
                        ct.eval_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
                    } else {
                        model.forward_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
                    };
                    sum += l as f64 * v as f64;
                    cnt += v;
                }
                per_domain.push((name.clone(), (sum / cnt.max(1) as f64) as f32));
            }
            // Macro-average over domains so each data domain counts equally.
            let vloss = per_domain.iter().map(|(_, l)| *l).sum::<f32>() / per_domain.len().max(1) as f32;
            let vppl = vloss.exp().min(99999.9);
            println!("  [eval] step {} | val_loss {:.4} | val_ppl {:.2}", step, vloss, vppl);
            if per_domain.len() > 1 {
                let detail: Vec<String> = per_domain.iter().map(|(n, l)| format!("{n}={l:.3}")).collect();
                println!("  [eval]   domains: {}", detail.join(" "));
            }
            if let Ok(mut mf) = std::fs::OpenOptions::new().create(true).append(true).open(&metrics_path) {
                let dj: Vec<String> = per_domain
                    .iter()
                    .map(|(n, l)| format!("\"{}\":{:.4}", n.replace('"', ""), l))
                    .collect();
                let _ = writeln!(
                    mf,
                    "{{\"step\":{step},\"train_loss\":{total_loss:.4},\"val_loss\":{vloss:.4},\"val_ppl\":{vppl:.2},\"lr\":{lr:.6},\"tok_s\":{tok_s:.1},\"tokens_seen\":{},\"domains\":{{{}}}}}",
                    step * tokens_per_step,
                    dj.join(",")
                );
            }
            if vloss < best_val_loss {
                best_val_loss = vloss;
                if let Some(ct) = cuda_trainers.first() {
                    sync_cuda_trainer(ct, &mut model, &mut opt);
                }
                let _ = save_checkpoint(&best_path, &model, Some(&opt));
            }
        }

        if train_cfg.save_every > 0 && step % train_cfg.save_every == 0 {
            if let Some(ct) = cuda_trainers.first() {
                sync_cuda_trainer(ct, &mut model, &mut opt);
            }
            save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
            println!("  -> saved checkpoint to {}", train_cfg.checkpoint_out.display());
        }
    }

    if let Some(ct) = cuda_trainers.first() {
        sync_cuda_trainer(ct, &mut model, &mut opt);
    }
    save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

fn create_cuda_trainer_on_device(
    model: &Transformer,
    opt: &AdamW,
    max_rows: usize,
    device_id: i32,
    grad_checkpoint: bool,
) -> Option<helium_kernels::CudaDeviceTrainer> {
    if !helium_kernels::cuda_available() || !model.config.is_cuda_trainer_compatible() {
        return None;
    }
    let params = model.params();
    let param_ptrs: Vec<*const f32> = params.iter().map(|p| p.data.as_ptr()).collect();
    let param_sizes: Vec<i64> = params.iter().map(|p| p.data.len() as i64).collect();
    let m_ptrs: Vec<*const f32> = opt.m.iter().map(|v| v.as_ptr()).collect();
    let v_ptrs: Vec<*const f32> = opt.v.iter().map(|v| v.as_ptr()).collect();
    let c = &model.config;
    unsafe {
        helium_kernels::CudaDeviceTrainer::new_on_device(
            c.vocab_size,
            c.dim,
            c.hidden_dim,
            c.n_layers,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.rope_theta,
            c.rms_norm_eps,
            c.qk_norm,
            c.qkv_bias,
            c.tie_word_embeddings,
            max_rows,
            &param_ptrs,
            &param_sizes,
            &m_ptrs,
            &v_ptrs,
            device_id,
            grad_checkpoint,
        )
    }
}

fn create_cuda_trainer(
    model: &Transformer,
    opt: &AdamW,
    max_rows: usize,
) -> Option<helium_kernels::CudaDeviceTrainer> {
    create_cuda_trainer_on_device(model, opt, max_rows, 0, false)
}

fn sync_cuda_trainer(ct: &helium_kernels::CudaDeviceTrainer, model: &mut Transformer, opt: &mut AdamW) {
    let mut params = model.params_mut();
    let mut param_ptrs: Vec<*mut f32> = params.iter_mut().map(|p| p.data.as_mut_ptr()).collect();
    let mut m_ptrs: Vec<*mut f32> = opt.m.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let mut v_ptrs: Vec<*mut f32> = opt.v.iter_mut().map(|v| v.as_mut_ptr()).collect();
    unsafe {
        ct.sync_to_host(&mut param_ptrs, &mut m_ptrs, &mut v_ptrs);
    }
}

/// Numerically cross-check the GPU-resident CUDA trainer against the host reference implementation.
///
/// Builds a tiny model, then runs the same batches through (a) the CPU `Transformer` +
/// host `AdamW` and (b) `CudaDeviceTrainer`, comparing the forward loss and a short training
/// trajectory. Intended to run on a GPU pod **before** an expensive training run so kernel bugs
/// fail fast. Returns a human-readable report, or `Err` if CUDA is unavailable or results diverge.
pub fn cuda_selftest(qk_norm: bool, qkv_bias: bool, tie: bool, head_dim: usize) -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    let mut cfg = ModelConfig::nano(512);
    cfg.dim = 128;
    cfg.hidden_dim = 352;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = head_dim;
    cfg.max_seq_len = 128;
    cfg.qk_norm = qk_norm;
    cfg.qkv_bias = qkv_bias;
    cfg.tie_word_embeddings = tie;
    if !cfg.is_cuda_trainer_compatible() {
        return Err("selftest config is not CUDA-trainer compatible".into());
    }
    // The reference must use the independent host kernels, not the standalone CUDA op path.
    let prev_backend = helium_kernels::get_backend();
    helium_kernels::set_backend(helium_kernels::DeviceBackend::Cpu);
    let result = cuda_selftest_inner(cfg);
    helium_kernels::set_backend(prev_backend);
    result
}

/// Cross-check the tensor-core (mma, BF16) CUDA attention kernels against the FP32 tiled kernels
/// on random inputs (forward output + LSE and accumulated dQ/dK/dV), over head_dim 64/128, GQA
/// group sizes 1/2/4 and sequence lengths that are not multiples of the 64-row tile. Returns a
/// report, or `Err` if any error exceeds the BF16 tolerance. Skips (Ok) if mma is unsupported.
pub fn cuda_attn_selftest() -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    // (batch, seq, n_heads, n_kv_heads, head_dim)
    let cases = [
        (3usize, 72usize, 4usize, 2usize, 64usize),
        (2, 130, 8, 2, 64),
        (2, 256, 4, 4, 64),
        (1, 200, 4, 1, 128),
        (3, 72, 4, 2, 128),
        (2, 512, 8, 2, 64),
    ];
    // Relative to the max |reference| (gradients: of the accumulated delta). BF16 inputs with FP32
    // accumulation give ~0.5% on these inputs; 3% leaves margin while catching indexing bugs.
    const REL_TOL: f32 = 0.03;
    const LSE_TOL: f32 = 0.03;
    let mut report = String::new();
    let mut failed = false;
    for (i, &(b, t, h, kvh, hd)) in cases.iter().enumerate() {
        match helium_kernels::cuda_attn_selftest(b, t, h, kvh, hd, 1000 + i as u64)? {
            None => {
                report.push_str(&format!("attn mma vs tiled B={b} T={t} H={h} KVH={kvh} hd={hd}: SKIP (mma unsupported on this GPU)\n"));
            }
            Some(e) => {
                let ok = e.iter().all(|x| x.is_finite())
                    && e[0] <= REL_TOL
                    && e[1] <= LSE_TOL
                    && e[2] <= REL_TOL
                    && e[3] <= REL_TOL
                    && e[4] <= REL_TOL;
                failed |= !ok;
                report.push_str(&format!(
                    "attn mma vs tiled B={b} T={t} H={h} KVH={kvh} hd={hd}: out {:.2e} lse {:.2e} dq {:.2e} dk {:.2e} dv {:.2e} {}\n",
                    e[0],
                    e[1],
                    e[2],
                    e[3],
                    e[4],
                    if ok { "OK" } else { "FAIL" }
                ));
            }
        }
    }
    if failed {
        return Err(format!("{report}FAIL: mma attention kernels disagree with the FP32 tiled kernels (tol rel {REL_TOL}, lse {LSE_TOL})"));
    }
    report.push_str("PASS (attention kernels)\n");
    Ok(report)
}

/// Benchmark CUDA training attention (fwd + bwd) for each kernel family at the given shape and
/// return a human-readable table (ms per call, speed-up of mma over tiled).
pub fn cuda_attn_bench(
    batch: usize,
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    iters: usize,
    include_naive: bool,
) -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err("n_heads must be a multiple of n_kv_heads".into());
    }
    let res = helium_kernels::cuda_attn_bench(batch, seq, n_heads, n_kv_heads, head_dim, iters, include_naive)?;
    let names = ["naive", "tiled", "mma"];
    let mut out = format!("attention B={batch} T={seq} H={n_heads} KVH={n_kv_heads} hd={head_dim} (ms per layer call, avg of {iters})\n");
    for (name, r) in names.iter().zip(res.iter()) {
        match r {
            Some((f, b)) => out.push_str(&format!("  {name:<6} fwd {f:>9.3}  bwd {b:>9.3}  total {:>9.3}\n", f + b)),
            None => out.push_str(&format!("  {name:<6} (skipped / unsupported)\n")),
        }
    }
    if let (Some((tf, tb)), Some((mf, mb))) = (res[1], res[2]) {
        out.push_str(&format!(
            "  mma speed-up vs tiled: fwd {:.2}x  bwd {:.2}x  total {:.2}x\n",
            tf / mf.max(1e-6),
            tb / mb.max(1e-6),
            (tf + tb) / (mf + mb).max(1e-6)
        ));
    }
    Ok(out)
}

fn cuda_selftest_inner(cfg: ModelConfig) -> Result<String, String> {
    // Odd batch and a sequence length that is not a multiple of the 32-key attention tile.
    let (batch, seq) = (3usize, 72usize);
    let opt_cfg = AdamWConfig { lr: 3e-3, min_lr: 3e-3, warmup_steps: 0, total_steps: 100, weight_decay: 0.1, ..Default::default() };
    let mut cpu_model = Transformer::new(cfg.clone(), 1234)?;
    let gpu_model = cpu_model.clone();
    let mut cpu_opt = AdamW::new(&cpu_model, opt_cfg.clone());
    let mut gpu_opt = AdamW::new(&gpu_model, opt_cfg);
    let ct = create_cuda_trainer(&gpu_model, &gpu_opt, batch * seq).ok_or("failed to create CUDA trainer")?;
    let mut grads = cpu_model.alloc_grads();

    // Structured (learnable) data: noisy repeating sequences, so losses fall measurably in 8 steps.
    let mut rng = Rng::new(99);
    let make_batch = |rng: &mut Rng| {
        let mut toks = Vec::with_capacity(batch * (seq + 1));
        for _ in 0..batch {
            let start = (rng.next_u64() % 400) as i32;
            for i in 0..=seq {
                let noise = (rng.next_u64() % 10 == 0) as i32 * 7;
                toks.push((start + (i as i32 % 13) * 5 + noise) % 512);
            }
        }
        let mut inputs = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for b in 0..batch {
            let row = &toks[b * (seq + 1)..(b + 1) * (seq + 1)];
            inputs.extend_from_slice(&row[..seq]);
            targets.extend_from_slice(&row[1..]);
        }
        // Exercise ignore_index handling.
        targets[3] = IGNORE_INDEX;
        (inputs, targets)
    };

    let mut report = String::new();
    let (vi, vt) = make_batch(&mut rng);
    let (cpu_l0, _) = cpu_model.forward_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    let (gpu_l0, _) = ct.eval_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    report.push_str(&format!("forward: cpu={cpu_l0:.5} gpu={gpu_l0:.5}\n"));
    let mut worst = (cpu_l0 - gpu_l0).abs();

    // Train on one fixed batch: an overfitting target that must make the loss fall on both
    // backends within 8 steps (fresh random batches of this toy data are not learnable that fast).
    let (inp, tgt) = make_batch(&mut rng);
    let mut first_train = (0.0f32, 0.0f32);
    let mut last_train = (0.0f32, 0.0f32);
    for step in 1..=8 {
        for g in &mut grads {
            g.zero_grad();
        }
        let (cl, _) = cpu_model.forward_backward(&inp, &tgt, batch, seq, IGNORE_INDEX, &mut grads);
        let (cgn, _) = cpu_opt.step(&mut cpu_model, &grads);
        ct.zero_grad();
        let (gl, _) = ct.forward_backward(&inp, &tgt, batch, seq, IGNORE_INDEX);
        gpu_opt.step += 1;
        let lr = gpu_opt.current_lr();
        let c = &gpu_opt.config;
        let ggn = ct.adamw_step(1.0, lr, c.beta1, c.beta2, c.eps, c.weight_decay, c.grad_clip, gpu_opt.step);
        report.push_str(&format!(
            "step {step}: loss cpu={cl:.5} gpu={gl:.5} | grad_norm cpu={cgn:.4} gpu={ggn:.4}\n"
        ));
        worst = worst.max((cl - gl).abs());
        if step == 1 {
            first_train = (cl, gl);
        }
        last_train = (cl, gl);
        // BF16 tensor-core GEMMs make gradient norms drift a few percent as weights diverge.
        let gn_rel = (cgn - ggn).abs() / cgn.max(1e-6);
        if gn_rel > 0.10 {
            return Err(format!("{report}FAIL: gradient norm mismatch {:.2}% at step {step}", 100.0 * gn_rel));
        }
    }
    let (cpu_l1, _) = cpu_model.forward_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    let (gpu_l1, _) = ct.eval_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    report.push_str(&format!("after 8 steps: cpu={cpu_l1:.5} gpu={gpu_l1:.5}\n"));
    worst = worst.max((cpu_l1 - gpu_l1).abs());
    if !(last_train.0 < first_train.0 - 0.05 && last_train.1 < first_train.1 - 0.05) {
        return Err(format!("{report}FAIL: training loss on the fixed batch did not decrease"));
    }
    // GPU GEMMs run in BF16 tensor-core mode, so allow small absolute drift.
    if worst > 0.05 {
        return Err(format!("{report}FAIL: max |cpu-gpu| loss difference {worst:.4} > 0.05"));
    }
    report.push_str(&format!("PASS (max |cpu-gpu| loss difference {worst:.4})\n"));
    Ok(report)
}

/// Run loss-masked Supervised Fine-Tuning (SFT) over ChatML/agentic trajectories.
pub fn train_sft(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<Transformer, String> {
    if dataset.examples.is_empty() {
        return Err("SFT dataset has 0 valid examples".into());
    }
    let opt_cfg = AdamWConfig {
        lr: train_cfg.lr,
        min_lr: train_cfg.min_lr,
        weight_decay: train_cfg.weight_decay,
        grad_clip: train_cfg.grad_clip,
        warmup_steps: train_cfg.warmup_steps,
        total_steps: train_cfg.steps,
        schedule: train_cfg.schedule,
        ..Default::default()
    };

    let (mut model, mut opt) = if let Some(ref resume) = train_cfg.resume_from {
        let (m, _) = load_checkpoint(resume, None)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    } else {
        let m = Transformer::new(model_cfg, train_cfg.seed)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    };

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x1234_5678);
    let cuda_trainer = create_cuda_trainer_on_device(
        &model,
        &opt,
        train_cfg.batch_size * train_cfg.seq_len,
        train_cfg.devices.first().copied().unwrap_or(0) as i32,
        train_cfg.grad_checkpoint,
    );
    if cuda_trainer.is_some() {
        println!("[Helium Agentic SFT] GPU-resident CUDA trainer active");
    }

    println!(
        "[Helium Agentic SFT] params={} | examples={} | steps={}",
        model.config.param_count(),
        dataset.examples.len(),
        train_cfg.steps
    );

    for step in 1..=train_cfg.steps {
        let t0 = Instant::now();
        let mut total_loss = 0.0f32;
        if let Some(ref ct) = cuda_trainer {
            ct.zero_grad();
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = ct.forward_backward(
                    &inputs,
                    &targets,
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    IGNORE_INDEX,
                );
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
        } else {
            for g in &mut grads {
                g.zero_grad();
            }
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = if train_cfg.grad_checkpoint {
                    model.forward_backward_checkpointed(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        &mut grads,
                    )
                } else {
                    model.forward_backward(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        &mut grads,
                    )
                };
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
            if train_cfg.grad_accum_steps > 1 {
                let inv = 1.0 / train_cfg.grad_accum_steps as f32;
                for g in &mut grads {
                    for v in &mut g.data {
                        *v *= inv;
                    }
                }
            }
        }
        let (grad_norm, lr) = if let Some(ref ct) = cuda_trainer {
            opt.step += 1;
            let lr = opt.current_lr();
            let inv = 1.0 / train_cfg.grad_accum_steps as f32;
            let gn = ct.adamw_step(
                inv,
                lr,
                opt.config.beta1,
                opt.config.beta2,
                opt.config.eps,
                opt.config.weight_decay,
                opt.config.grad_clip,
                opt.step,
            );
            (gn, lr)
        } else {
            opt.step(&mut model, &grads)
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-6);

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!(
                "sft step {:>5}/{} | loss {:.4} | gnorm {:.3} | lr {:.2e} | {:.1} ms/step",
                step,
                train_cfg.steps,
                total_loss,
                grad_norm,
                lr,
                dt * 1000.0
            );
        }

        if train_cfg.eval_every > 0 && step % train_cfg.eval_every == 0 {
            let (vi, vt) = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
            let (vloss, _) = if let Some(ref ct) = cuda_trainer {
                ct.eval_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
            } else {
                model.forward_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
            };
            let vppl = vloss.exp().min(99999.9);
            println!("  [eval] step {} | val_loss {:.4} | val_ppl {:.2}", step, vloss, vppl);
        }

        if train_cfg.save_every > 0 && step % train_cfg.save_every == 0 {
            if let Some(ref ct) = cuda_trainer {
                sync_cuda_trainer(ct, &mut model, &mut opt);
            }
            save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
        }
    }

    if let Some(ref ct) = cuda_trainer {
        sync_cuda_trainer(ct, &mut model, &mut opt);
    }
    save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

/// Group Relative Policy Optimization (GRPO) for verifiable coding RL.
/// Each prompt generates `group_size` rollouts, scored by `reward_fn(prompt, completion) -> f32`.
/// Optional `anchor_sft` mixes an SFT anchor gradient (`anchor_weight`) to prevent language collapse.
pub fn train_grpo<F>(
    mut model: Transformer,
    tok: &helium_tokenizer::Tokenizer,
    prompts: &[String],
    group_size: usize,
    max_new_tokens: usize,
    steps: usize,
    lr: f32,
    anchor_sft: Option<(&SftDataset, f32)>,
    checkpoint_out: &Path,
    mut reward_fn: F,
) -> Result<Transformer, String>
where
    F: FnMut(&str, &str) -> f32,
{
    use helium_core::{sample_token, KvCache, SamplerConfig};

    let opt_cfg = AdamWConfig {
        lr,
        min_lr: lr * 0.1,
        warmup_steps: 5,
        total_steps: steps.max(10),
        ..Default::default()
    };
    let mut opt = AdamW::new(&model, opt_cfg);
    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(777);
    let sampler = SamplerConfig::default();

    for step in 1..=steps {
        let prompt = &prompts[(step - 1) % prompts.len()];
        let prompt_ids = tok.encode(prompt);
        let mut rollouts: Vec<(Vec<i32>, f32)> = Vec::with_capacity(group_size);

        for _ in 0..group_size {
            let mut kv = KvCache::new(&model.config);
            let mut history = prompt_ids.clone();
            let mut logits = model.forward_infer(&history, &mut kv)?;
            let mut gen_toks = Vec::new();
            for _ in 0..max_new_tokens {
                if kv.len >= model.config.max_seq_len {
                    break;
                }
                let next_tok = sample_token(&logits, &history, &sampler, &mut rng);
                if next_tok == tok.eos_id() || next_tok == tok.im_end_id() {
                    break;
                }
                history.push(next_tok);
                gen_toks.push(next_tok);
                logits = model.forward_infer(&[next_tok], &mut kv)?;
            }
            let completion = tok.decode(&gen_toks);
            let r = reward_fn(prompt, &completion);
            rollouts.push((history, r));
        }

        let mean_r: f32 = rollouts.iter().map(|x| x.1).sum::<f32>() / group_size.max(1) as f32;
        let var_r: f32 = rollouts
            .iter()
            .map(|x| (x.1 - mean_r) * (x.1 - mean_r))
            .sum::<f32>()
            / group_size.max(1) as f32;
        let std_r = var_r.sqrt().max(1e-4);

        for g in &mut grads {
            g.zero_grad();
        }
        let mut step_grads = model.alloc_grads();
        for (seq, r) in &rollouts {
            let adv = (r - mean_r) / std_r;
            if adv.abs() < 1e-5 || seq.len() <= prompt_ids.len() + 1 {
                continue;
            }
            let len = seq.len() - 1;
            let inputs = &seq[..len];
            let mut targets = vec![IGNORE_INDEX; len];
            for t in (prompt_ids.len() - 1)..len {
                targets[t] = seq[t + 1];
            }
            for g in &mut step_grads {
                g.zero_grad();
            }
            let _ = model.forward_backward_checkpointed(inputs, &targets, 1, len, IGNORE_INDEX, &mut step_grads);
            let scale = adv / group_size.max(1) as f32;
            for (dst, src) in grads.iter_mut().zip(step_grads.iter()) {
                helium_kernels::vec_axpy(scale, &src.data, &mut dst.data);
            }
        }

        if let Some((sft_ds, anchor_w)) = anchor_sft {
            if !sft_ds.examples.is_empty() && anchor_w > 0.0 {
                let (ai, at) = sft_ds.sample_batch(1, model.config.max_seq_len.min(384), &mut rng);
                for g in &mut step_grads {
                    g.zero_grad();
                }
                let _ = model.forward_backward_checkpointed(&ai, &at, 1, ai.len(), IGNORE_INDEX, &mut step_grads);
                for (dst, src) in grads.iter_mut().zip(step_grads.iter()) {
                    helium_kernels::vec_axpy(anchor_w, &src.data, &mut dst.data);
                }
            }
        }

        let (gnorm, cur_lr) = opt.step(&mut model, &grads);
        println!(
            "grpo step {:>4}/{} | mean_reward {:.3} | gnorm {:.3} | lr {:.2e}",
            step, steps, mean_r, gnorm, cur_lr
        );
    }

    save_checkpoint(checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

/// LoRA fine-tuning: freezes base model weights, computes exact low-rank gradients
/// `dB = s * dW @ A^T` and `dA = s * B^T @ dW` on `wq, wv, wo`, updates A/B with AdamW,
/// and merges the adapted LoRA weights into the returned model.
/// Train a LoRA adapter and return both the merged model and standalone `LoraAdapter`.
pub fn train_lora_adapter(
    mut model: Transformer,
    lora_cfg: LoraConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<(Transformer, LoraAdapter), String> {
    if dataset.examples.is_empty() {
        return Err("LoRA SFT dataset has 0 valid examples".into());
    }
    let mut lora = LoraAdapter::new(&model, lora_cfg, train_cfg.seed);
    let scale = lora.scale();
    let n_layers = model.config.n_layers;

    // Snapshot frozen base weights for wq, wv, wo
    let base_w: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = model
        .layers
        .iter()
        .map(|l| (l.wq.data.clone(), l.wv.data.clone(), l.wo.data.clone()))
        .collect();

    // AdamW moments for (A, B) of wq, wv, wo per layer
    let mut m_bufs: Vec<[Vec<f32>; 6]> = lora
        .layers
        .iter()
        .map(|l| {
            [
                vec![0.0; l.wq.a.numel()],
                vec![0.0; l.wq.b.numel()],
                vec![0.0; l.wv.a.numel()],
                vec![0.0; l.wv.b.numel()],
                vec![0.0; l.wo.a.numel()],
                vec![0.0; l.wo.b.numel()],
            ]
        })
        .collect();
    let mut v_bufs = m_bufs.clone();

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x9999_1111);

    println!(
        "[Helium LoRA] base_params={} | lora_trainable={} | rank={} | steps={}",
        model.config.param_count(),
        lora.param_count(),
        lora.config.rank,
        train_cfg.steps
    );

    for step in 1..=train_cfg.steps {
        // Materialize W_eff = W_base + scale * B @ A for forward/backward
        for i in 0..n_layers {
            model.layers[i].wq.data.copy_from_slice(&base_w[i].0);
            model.layers[i].wv.data.copy_from_slice(&base_w[i].1);
            model.layers[i].wo.data.copy_from_slice(&base_w[i].2);
            lora.layers[i].wq.merge_into(&mut model.layers[i].wq.data, scale);
            lora.layers[i].wv.merge_into(&mut model.layers[i].wv.data, scale);
            lora.layers[i].wo.merge_into(&mut model.layers[i].wo.data, scale);
        }
        helium_kernels::invalidate_weights();

        for g in &mut grads {
            g.zero_grad();
        }
        let (inputs, targets) = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
        let (loss, _) = if train_cfg.grad_checkpoint {
            model.forward_backward_checkpointed(&inputs, &targets, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX, &mut grads)
        } else {
            model.forward_backward(&inputs, &targets, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX, &mut grads)
        };

        let lr = train_cfg.lr;
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);

        let mut step_updates: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_layers * 3);
        let mut norm_sq = 0.0f64;
        for i in 0..n_layers {
            let p_idx = layer_param_indices(&model.config, i);
            let layer_lora = &lora.layers[i];
            let pairs = [
                (p_idx.wq, &layer_lora.wq, 0usize),
                (p_idx.wv, &layer_lora.wv, 2usize),
                (p_idx.wo, &layer_lora.wo, 4usize),
            ];
            for (g_idx, pair, mv_off) in pairs {
                let out_dim = pair.b.shape[0];
                let rank = pair.a.shape[0];
                let in_dim = pair.a.shape[1];
                let dw = &grads[g_idx].data;

                // dB = scale * dW @ A^T  ([out_dim, in_dim] @ [in_dim, rank])
                let mut db = vec![0.0f32; out_dim * rank];
                helium_kernels::sgemm(false, true, out_dim, rank, in_dim, scale, dw, &pair.a.data, 0.0, &mut db);

                // dA = scale * B^T @ dW  ([rank, out_dim] @ [out_dim, in_dim])
                let mut da = vec![0.0f32; rank * in_dim];
                helium_kernels::sgemm(true, false, rank, in_dim, out_dim, scale, &pair.b.data, dw, 0.0, &mut da);

                norm_sq += da.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                norm_sq += db.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                step_updates.push((i, mv_off, da, db));
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        let grad_scale = if gnorm > 1.0 && gnorm.is_finite() { 1.0 / gnorm } else { 1.0 };
        for (i, mv_off, da, db) in step_updates {
            let layer_lora = &mut lora.layers[i];
            let pair = match mv_off {
                0 => &mut layer_lora.wq,
                2 => &mut layer_lora.wv,
                _ => &mut layer_lora.wo,
            };
            helium_kernels::adamw_step(&mut pair.a.data, &da, &mut m_bufs[i][mv_off], &mut v_bufs[i][mv_off], lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, grad_scale);
            helium_kernels::adamw_step(&mut pair.b.data, &db, &mut m_bufs[i][mv_off + 1], &mut v_bufs[i][mv_off + 1], lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, grad_scale);
        }

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!("lora step {:>4}/{} | loss {:.4}", step, train_cfg.steps, loss);
        }
    }

    // Finalize merged weights
    for i in 0..n_layers {
        model.layers[i].wq.data.copy_from_slice(&base_w[i].0);
        model.layers[i].wv.data.copy_from_slice(&base_w[i].1);
        model.layers[i].wo.data.copy_from_slice(&base_w[i].2);
    }
    lora.merge_into(&mut model);
    helium_kernels::invalidate_weights();
    save_checkpoint(&train_cfg.checkpoint_out, &model, None)?;
    Ok((model, lora))
}

/// Train a LoRA adapter and return the merged `Transformer`.
pub fn train_lora(
    model: Transformer,
    lora_cfg: LoraConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<Transformer, String> {
    let (m, _) = train_lora_adapter(model, lora_cfg, train_cfg, dataset)?;
    Ok(m)
}

/// Direct Preference Optimization (SimPO-style margin alignment) over `(prompt, chosen, rejected)` triples.
pub fn train_dpo(
    mut model: Transformer,
    tok: &helium_tokenizer::Tokenizer,
    pairs: &[(String, String, String)],
    beta: f32,
    steps: usize,
    lr: f32,
    checkpoint_out: &Path,
) -> Result<Transformer, String> {
    if pairs.is_empty() {
        return Err("DPO dataset is empty".into());
    }
    let opt_cfg = AdamWConfig {
        lr,
        min_lr: lr * 0.1,
        warmup_steps: 5,
        total_steps: steps.max(10),
        ..Default::default()
    };
    let mut opt = AdamW::new(&model, opt_cfg);
    let mut grads = model.alloc_grads();
    let mut step_grads = model.alloc_grads();

    for step in 1..=steps {
        let (prompt, chosen, rejected) = &pairs[(step - 1) % pairs.len()];
        let p_ids = tok.encode(prompt);
        let mut c_ids = p_ids.clone();
        c_ids.extend(tok.encode(chosen));
        let mut r_ids = p_ids.clone();
        r_ids.extend(tok.encode(rejected));

        let c_len = (c_ids.len() - 1).min(model.config.max_seq_len);
        let r_len = (r_ids.len() - 1).min(model.config.max_seq_len);
        let mut c_tgt = vec![IGNORE_INDEX; c_len];
        for t in (p_ids.len().saturating_sub(1))..c_len {
            c_tgt[t] = c_ids[t + 1];
        }
        let mut r_tgt = vec![IGNORE_INDEX; r_len];
        for t in (p_ids.len().saturating_sub(1))..r_len {
            r_tgt[t] = r_ids[t + 1];
        }

        for g in &mut grads {
            g.zero_grad();
        }
        let (loss_c, _) = model.forward_backward_checkpointed(&c_ids[..c_len], &c_tgt, 1, c_len, IGNORE_INDEX, &mut grads);
        for g in &mut step_grads {
            g.zero_grad();
        }
        let (loss_r, _) = model.forward_backward_checkpointed(&r_ids[..r_len], &r_tgt, 1, r_len, IGNORE_INDEX, &mut step_grads);

        // SimPO margin gradient: sigmoid(beta * (loss_c - loss_r)) * (grad_c - grad_r)
        let margin = beta * (loss_c - loss_r);
        let weight = 1.0 / (1.0 + (-margin).exp());
        for (dc, dr) in grads.iter_mut().zip(step_grads.iter()) {
            for i in 0..dc.data.len() {
                dc.data[i] = weight * (dc.data[i] - 0.5 * dr.data[i]);
            }
        }
        let (gnorm, cur_lr) = opt.step(&mut model, &grads);
        if step % 5 == 0 || step == 1 || step == steps {
            println!("dpo step {:>4}/{} | loss_c {:.4} | loss_r {:.4} | gnorm {:.3} | lr {:.2e}", step, steps, loss_c, loss_r, gnorm, cur_lr);
        }
    }

    save_checkpoint(checkpoint_out, &model, Some(&opt))?;
    Ok(model)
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
    fn test_cpt_mixture_wsd_freeze_and_causal_packer() {
        use helium_core::LrSchedule;

        // 1. Symbolic hex run normalizer
        let raw_hex = "payload = \"\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\"";
        let norm_hex = normalize_hex_runs(raw_hex);
        assert!(norm_hex.contains("(b\"\\x41\" * 0xa)"), "Got: {norm_hex}");

        // 2. Causal JSONL pack ordering: Context -> Diagnostics -> Root-Cause -> Verification -> Resolution
        let rec = helium_core::json::parse_json(
            r#"{"id":"bug_42","fix_diff":"- len + 4\n+ len.checked_add(4)","pre_code":"uint32_t total = len + 4;","diagnostics":"ASAN: heap-buffer-overflow","analysis":"32-bit wraparound when len >= 0xfffffffc","trigger":"struct.pack('<I', 0xfffffffd)"}"#,
        )
        .unwrap();
        let (_, body) = format_causal_jsonl_record(&rec, true).unwrap();
        let p_ctx = body.find("### Context").unwrap();
        let p_diag = body.find("### Diagnostics").unwrap();
        let p_ana = body.find("### Root-Cause Analysis").unwrap();
        let p_trig = body.find("### Verification Test").unwrap();
        let p_res = body.find("### Resolution").unwrap();
        assert!(p_ctx < p_diag && p_diag < p_ana && p_ana < p_trig && p_trig < p_res);

        // 3. EOS boundary masking + MixtureDataset + CPT with frozen embeddings & L2-SP
        let mut t_in = vec![10, EOS_ID, 20, 21];
        let mut t_tg = vec![EOS_ID, 20, 21, 22];
        mask_eos_boundaries(&t_in, &mut t_tg, EOS_ID);
        assert_eq!(t_tg, vec![EOS_ID, IGNORE_INDEX, 21, 22]);
        t_in.clear();

        let ds_domain = TokenDataset { tokens: vec![5, 6, 7, 8, EOS_ID, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] };
        let ds_replay = TokenDataset { tokens: vec![11, 12, 13, 14, EOS_ID, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30] };
        let mix = MixtureDataset::new(
            vec![
                MixtureComponent { name: "domain".into(), weight: 0.7, source: Box::new(ds_domain) },
                MixtureComponent { name: "replay".into(), weight: 0.3, source: Box::new(ds_replay) },
            ],
            Some(EOS_ID),
        )
        .unwrap();

        let mut cfg = ModelConfig::gemma_small(32);
        cfg.dim = 16;
        cfg.hidden_dim = 32;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 4;
        cfg.max_seq_len = 16;
        cfg.tie_word_embeddings = false; // test freezing input embeddings independently
        let base_model = Transformer::new(cfg, 99).unwrap();
        let orig_emb = base_model.tok_embeddings.data.clone();

        let ckpt_tmp = std::env::temp_dir().join("helium_test_cpt_out.hsf");
        let tcfg = TrainConfig {
            batch_size: 2,
            seq_len: 8,
            steps: 12,
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 2,
            eval_every: 6,
            save_every: 0,
            checkpoint_out: ckpt_tmp.clone(),
            ..Default::default()
        };
        let ccfg = CptConfig {
            schedule: LrSchedule::Wsd { decay_fraction: 0.25 },
            freeze_embeddings: true,
            l2sp_alpha: 1e-3,
            eos_id: Some(EOS_ID),
        };

        let adapted = train_cpt(base_model, tcfg, ccfg, &mix, Some(&mix)).unwrap();
        assert_eq!(adapted.tok_embeddings.data, orig_emb, "Embeddings should remain frozen");
        let _ = std::fs::remove_file(&ckpt_tmp);
        let _ = std::fs::remove_file(ckpt_tmp.with_extension("best.hsf"));
        let _ = std::fs::remove_file(ckpt_tmp.with_extension("cpt_metrics.jsonl"));
    }
}
