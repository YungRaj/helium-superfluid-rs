//! Continual Pre-Training (CPT) / Mid-Training Engine & Causal Corpus Packer.
//!
//! Designed for adapting pretrained open-weights models (Qwen2.5/Qwen3, Gemma/Gemma2)
//! and Helium base checkpoints without catastrophic forgetting:
//! - Multi-domain replay mixtures (`MixtureDataset`) with per-domain validation perplexity
//! - `<|eos|>` document-boundary target masking (`BoundaryMaskedSource`)
//! - Warmup-Stable-Decay (`LrSchedule::Wsd`), `--freeze-embeddings`, and `L2-SP` weight anchoring
//! - Causal CPT corpus packer (`pack_cpt_corpus`): header-first code ordering, forward-causal
//!   commit/diagnostic/reasoning/test JSONL packs, symbolic hex normalization, RAG context
//!   injection (RA-CPT), and nearest-neighbor In-Context Pretraining (`--ic-cpt`).

use crate::{BatchSource, MmapTokenDataset, ShardedMmapDataset, TokenDataset, TrainConfig, IGNORE_INDEX};
use helium_core::checkpoint::save_checkpoint;
use helium_core::json::{parse_json, JsonValue};
use helium_core::rag::{order_documents_by_similarity, verify_within_root, RagIndex};
use helium_core::{AdamW, AdamWConfig, LrSchedule, Rng, Transformer};
use helium_tokenizer::Tokenizer;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_CPT_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Masks cross-document transitions: whenever `inputs[i] == eos_id`, `targets[i]` becomes `IGNORE_INDEX`
/// so `<|eos|>` is never trained to predict the first token of an unrelated next document.
pub fn mask_eos_boundaries(inputs: &[i32], targets: &mut [i32], eos_id: i32) {
    for (inp, tgt) in inputs.iter().zip(targets.iter_mut()) {
        if *inp == eos_id {
            *tgt = IGNORE_INDEX;
        }
    }
}

/// Wrapper around a `BatchSource` that masks cross-EOS token transitions with `IGNORE_INDEX`.
pub struct BoundaryMaskedSource<D: BatchSource> {
    /// Wrapped batch source.
    pub inner: D,
    /// End-of-sequence token ID whose next-token target should be masked.
    pub eos_id: i32,
}

impl<D: BatchSource> BatchSource for BoundaryMaskedSource<D> {
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let (inputs, mut targets) = self.inner.sample_batch(batch_size, seq_len, rng);
        mask_eos_boundaries(&inputs, &mut targets, self.eos_id);
        (inputs, targets)
    }

    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let (inputs, mut targets) = self.inner.sample_val_batch(batch_size, seq_len, rng);
        mask_eos_boundaries(&inputs, &mut targets, self.eos_id);
        (inputs, targets)
    }
}

/// Single weighted stream inside a `MixtureDataset`.
pub struct MixtureComponent {
    /// Human-readable stream name (for logging and validation).
    pub name: String,
    /// Sampling weight relative to other streams.
    pub weight: f32,
    /// Underlying batch source for this stream.
    pub source: Box<dyn BatchSource>,
}

/// Multi-domain token stream mixture (e.g. `domain:0.50,code_replay:0.30,math_replay:0.20`).
pub struct MixtureDataset {
    /// Ordered list of weighted mixture streams.
    pub components: Vec<MixtureComponent>,
    cdf: Vec<f32>,
    /// Optional EOS ID for cross-document loss masking.
    pub eos_id: Option<i32>,
}

impl MixtureDataset {
    /// Construct a normalized cumulative sampling distribution over `components`.
    pub fn new(mut components: Vec<MixtureComponent>, eos_id: Option<i32>) -> Result<Self, String> {
        if components.is_empty() {
            return Err("MixtureDataset requires at least 1 component".into());
        }
        let sum: f32 = components.iter().map(|c| c.weight.max(0.0)).sum();
        if sum <= 0.0 {
            return Err("MixtureDataset total weight must be > 0".into());
        }
        let mut acc = 0.0f32;
        let mut cdf = Vec::with_capacity(components.len());
        for c in &mut components {
            c.weight = c.weight.max(0.0) / sum;
            acc += c.weight;
            cdf.push(acc.min(1.0));
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        Ok(Self {
            components,
            cdf,
            eos_id,
        })
    }

    /// Parse CLI mixture specification: `"domain.bin:0.5,code_replay.bin:0.3,math.bin:0.2"`
    /// or named `"security=domain.bin:0.5,replay=code.bin:0.5"`.
    pub fn from_spec(spec: &str, eos_id: Option<i32>) -> Result<Self, String> {
        let mut comps = Vec::new();
        for raw_part in spec.split(',') {
            let part = raw_part.trim();
            if part.is_empty() {
                continue;
            }
            let (path_part, weight) = match part.rsplit_once(':') {
                Some((p, w)) => (
                    p.trim(),
                    w.trim()
                        .parse::<f32>()
                        .map_err(|e| format!("Invalid mixture weight in '{part}': {e}"))?,
                ),
                None => (part, 1.0f32),
            };
            let (name, path_str) = match path_part.split_once('=') {
                Some((n, p)) => (n.trim().to_string(), p.trim()),
                None => {
                    let p = Path::new(path_part);
                    let stem = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("stream")
                        .to_string();
                    (stem, path_part)
                }
            };
            let path = PathBuf::from(path_str);
            let source: Box<dyn BatchSource> = if path.is_dir() {
                Box::new(ShardedMmapDataset::open_dir(&path)?)
            } else {
                Box::new(MmapTokenDataset::open(&path)?)
            };
            comps.push(MixtureComponent { name, weight, source });
        }
        Self::new(comps, eos_id)
    }

    fn pick_component(&self, rng: &mut Rng) -> usize {
        let u = rng.next_f32();
        for (i, &thresh) in self.cdf.iter().enumerate() {
            if u <= thresh {
                return i;
            }
        }
        self.components.len() - 1
    }

    /// Evaluate validation loss and perplexity individually on every domain in the mixture.
    pub fn eval_per_domain(
        &self,
        model: &Transformer,
        batch_size: usize,
        seq_len: usize,
        rng: &mut Rng,
    ) -> Vec<(String, f32, f32)> {
        let mut results = Vec::with_capacity(self.components.len());
        for comp in &self.components {
            let (vi, mut vt) = comp.source.sample_val_batch(batch_size, seq_len, rng);
            if let Some(eos) = self.eos_id {
                mask_eos_boundaries(&vi, &mut vt, eos);
            }
            let (vloss, _) = model.forward_loss(&vi, &vt, batch_size, seq_len, IGNORE_INDEX);
            let vppl = vloss.exp().min(99999.9);
            results.push((comp.name.clone(), vloss, vppl));
        }
        results
    }
}

impl BatchSource for MixtureDataset {
    fn sample_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for _ in 0..batch_size {
            let idx = self.pick_component(rng);
            let (bi, mut bt) = self.components[idx].source.sample_batch(1, seq_len, rng);
            if let Some(eos) = self.eos_id {
                mask_eos_boundaries(&bi, &mut bt, eos);
            }
            inputs.extend_from_slice(&bi);
            targets.extend_from_slice(&bt);
        }
        (inputs, targets)
    }

    fn sample_val_batch(&self, batch_size: usize, seq_len: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for b in 0..batch_size {
            let idx = b % self.components.len();
            let (bi, mut bt) = self.components[idx].source.sample_val_batch(1, seq_len, rng);
            if let Some(eos) = self.eos_id {
                mask_eos_boundaries(&bi, &mut bt, eos);
            }
            inputs.extend_from_slice(&bi);
            targets.extend_from_slice(&bt);
        }
        (inputs, targets)
    }
}

/// Configuration for Continual Pre-Training (WSD schedule, frozen embeddings, L2-SP anchor).
#[derive(Clone, Debug)]
pub struct CptConfig {
    /// Learning rate schedule (`Wsd` or `Cosine`).
    pub schedule: LrSchedule,
    /// Freeze `tok_embeddings` (and `lm_head` if tied) to prevent rare-token drift on large vocabs (Qwen/Gemma).
    pub freeze_embeddings: bool,
    /// L2-SP regularization strength (`alpha * (W - W_base)`) anchoring adapted weights toward the base model.
    pub l2sp_alpha: f32,
    /// Optional EOS token ID for cross-document boundary masking.
    pub eos_id: Option<i32>,
}

impl Default for CptConfig {
    fn default() -> Self {
        Self {
            schedule: LrSchedule::Wsd { decay_fraction: 0.20 },
            freeze_embeddings: false,
            l2sp_alpha: 0.0,
            eos_id: None,
        }
    }
}

/// Continual Pre-Training (`CPT`) starting from an existing pretrained `Transformer`
/// (e.g. Qwen2.5, Qwen3, Gemma, or a Helium `.hsf` base model).
pub fn train_cpt<D: BatchSource>(
    mut model: Transformer,
    train_cfg: TrainConfig,
    cpt_cfg: CptConfig,
    dataset: &D,
    mixture_for_eval: Option<&MixtureDataset>,
) -> Result<Transformer, String> {
    let opt_cfg = AdamWConfig {
        lr: train_cfg.lr,
        min_lr: train_cfg.min_lr,
        weight_decay: train_cfg.weight_decay,
        grad_clip: train_cfg.grad_clip,
        warmup_steps: train_cfg.warmup_steps,
        total_steps: train_cfg.steps.max(1),
        schedule: cpt_cfg.schedule,
        ..Default::default()
    };
    let mut opt = AdamW::new(&model, opt_cfg);
    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x7777_cccc);

    // Snapshot frozen embeddings so AdamW decoupled weight_decay cannot decay them toward zero
    let frozen_emb: Option<Vec<f32>> = if cpt_cfg.freeze_embeddings {
        Some(model.tok_embeddings.data.clone())
    } else {
        None
    };

    // Optional snapshot of initial pretrained weights for L2-SP anchoring
    let base_snapshot: Option<Vec<Vec<f32>>> = if cpt_cfg.l2sp_alpha > 0.0 {
        Some(model.params().into_iter().map(|p| p.data.clone()).collect())
    } else {
        None
    };

    let tokens_per_step = train_cfg.batch_size * train_cfg.seq_len * train_cfg.grad_accum_steps;
    let metrics_path = train_cfg.checkpoint_out.with_extension("cpt_metrics.jsonl");
    let best_path = train_cfg.checkpoint_out.with_extension("best.hsf");
    let mut best_val_loss = f32::INFINITY;

    println!(
        "[Helium CPT] params={} | steps={} | tok/step={} | seq_len={} | lr={:.2e} | schedule={:?} | freeze_emb={} | l2sp={}",
        model.config.param_count(),
        train_cfg.steps,
        tokens_per_step,
        train_cfg.seq_len,
        train_cfg.lr,
        cpt_cfg.schedule,
        cpt_cfg.freeze_embeddings,
        cpt_cfg.l2sp_alpha
    );

    for step in 1..=train_cfg.steps {
        let t0 = Instant::now();
        for g in &mut grads {
            g.zero_grad();
        }
        let mut total_loss = 0.0f32;
        for _ in 0..train_cfg.grad_accum_steps {
            let (inputs, mut targets) =
                dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
            if let Some(eos) = cpt_cfg.eos_id {
                mask_eos_boundaries(&inputs, &mut targets, eos);
            }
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

        if cpt_cfg.freeze_embeddings {
            grads[0].zero_grad();
        }

        // L2-SP regularization toward pretrained starting point (applied to 2D projection matrices)
        if let Some(ref base_w) = base_snapshot {
            let alpha = cpt_cfg.l2sp_alpha;
            let cur_params = model.params();
            for (i, p) in cur_params.iter().enumerate() {
                if i == 0 && cpt_cfg.freeze_embeddings {
                    continue;
                }
                if p.shape.len() >= 2 {
                    let g_slice = &mut grads[i].data;
                    let b_slice = &base_w[i];
                    for k in 0..p.data.len() {
                        g_slice[k] += alpha * (p.data[k] - b_slice[k]);
                    }
                }
            }
        }

        let (grad_norm, lr) = opt.step(&mut model, &grads);
        if let Some(ref emb) = frozen_emb {
            model.tok_embeddings.data.copy_from_slice(emb);
            helium_kernels::invalidate_weights();
        }
        let dt = t0.elapsed().as_secs_f32().max(1e-6);
        let tok_s = tokens_per_step as f32 / dt;

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!(
                "cpt step {:>5}/{} | loss {:.4} | ppl {:>7.2} | gnorm {:.3} | lr {:.2e} | {:.0} tok/s",
                step,
                train_cfg.steps,
                total_loss,
                total_loss.exp().min(99999.9),
                grad_norm,
                lr,
                tok_s
            );
        }

        if train_cfg.eval_every > 0 && step % train_cfg.eval_every == 0 {
            let (vi, mut vt) =
                dataset.sample_val_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
            if let Some(eos) = cpt_cfg.eos_id {
                mask_eos_boundaries(&vi, &mut vt, eos);
            }
            let (vloss, _) =
                model.forward_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX);
            let vppl = vloss.exp().min(99999.9);

            let mut domain_summary = String::new();
            if let Some(mix) = mixture_for_eval {
                let per_dom = mix.eval_per_domain(&model, train_cfg.batch_size.max(1), train_cfg.seq_len, &mut rng);
                let parts: Vec<String> = per_dom
                    .iter()
                    .map(|(n, l, p)| format!("{n}:{l:.3}(ppl {p:.1})"))
                    .collect();
                domain_summary = format!(" | domains=[{}]", parts.join(", "));
            }
            println!(
                "  [cpt-eval] step {} | val_loss {:.4} | val_ppl {:.2}{}",
                step, vloss, vppl, domain_summary
            );

            if let Ok(mut mf) = OpenOptions::new().create(true).append(true).open(&metrics_path) {
                let _ = writeln!(
                    mf,
                    "{{\"step\":{step},\"train_loss\":{total_loss:.4},\"val_loss\":{vloss:.4},\"val_ppl\":{vppl:.2},\"lr\":{lr:.6},\"tok_s\":{tok_s:.1}}}"
                );
            }
            if vloss < best_val_loss {
                best_val_loss = vloss;
                let _ = save_checkpoint(&best_path, &model, Some(&opt));
            }
        }

        if train_cfg.save_every > 0 && step % train_cfg.save_every == 0 {
            save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
        }
    }

    save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

/// Options for packing source code, causal JSONL, and RAG context into `.bin` CPT shards.
#[derive(Clone, Debug)]
pub struct CptPackConfig {
    /// Optional directory of source/documentation files to pack.
    pub code_dir: Option<PathBuf>,
    /// Optional JSONL file of pre-formatted causal documents (`{"text": "..."}`).
    pub packs_jsonl: Option<PathBuf>,
    /// Optional `.hsfrag` hybrid RAG index used to prepend retrieved context per document.
    pub rag_index: Option<PathBuf>,
    /// Number of top RAG chunks to prepend per packed document.
    pub rag_top_k: usize,
    /// Enable In-Context CPT (IC-CPT) similarity ordering so related files appear consecutively.
    pub ic_cpt_order: bool,
    /// Normalize long hex/hash constants to prevent tokenizer fragmentation.
    pub normalize_hex: bool,
    /// Maximum corpus bytes to read from `code_dir`.
    pub max_bytes: usize,
}

impl Default for CptPackConfig {
    fn default() -> Self {
        Self {
            code_dir: None,
            packs_jsonl: None,
            rag_index: None,
            rag_top_k: 2,
            ic_cpt_order: true,
            normalize_hex: true,
            max_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Rewrite long repetitive raw hex escape runs (`\x41\x41...`, >= 8 repeats) into compact
/// algebraic Python byte expressions (`b"\x41" * 0x10`) so BPE learns offset math rather than counting tokens.
pub fn normalize_hex_runs(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 4 <= bytes.len()
            && bytes[i] == b'\\'
            && bytes[i + 1] == b'x'
            && bytes[i + 2].is_ascii_hexdigit()
            && bytes[i + 3].is_ascii_hexdigit()
        {
            let unit = &input[i..i + 4];
            let mut count = 1usize;
            let mut j = i + 4;
            while j + 4 <= bytes.len() && &input[j..j + 4] == unit {
                count += 1;
                j += 4;
            }
            if count >= 8 {
                out.push_str(&format!("(b\"{unit}\" * 0x{count:x})"));
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn file_priority_rank(path: &Path) -> u8 {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_lowercase();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    // Place headers, schemas, type definitions, and module interfaces BEFORE implementations
    if matches!(ext.as_str(), "h" | "hpp" | "hh" | "proto" | "toml") {
        0
    } else if name.contains("config")
        || name.contains("type")
        || name.contains("header")
        || name == "mod.rs"
        || name == "lib.rs"
    {
        1
    } else if matches!(ext.as_str(), "c" | "cc" | "cpp" | "rs" | "py" | "go") {
        2
    } else {
        3
    }
}

fn is_pack_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_lowercase().as_str(),
        "h" | "hpp" | "hh" | "c" | "cc" | "cpp" | "rs" | "py" | "go" | "s" | "asm" | "md" | "txt" | "toml"
    )
}

fn collect_ordered_code_docs(
    dir: &Path,
    canon_root: &Path,
    docs: &mut Vec<(String, String)>,
    used_bytes: &mut usize,
    max_bytes: usize,
) -> Result<(), String> {
    if *used_bytes >= max_bytes {
        return Ok(());
    }
    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || matches!(name, "target" | "node_modules" | "checkpoints" | "artifacts") {
            continue;
        }
        let Ok(canon_p) = verify_within_root(canon_root, &p) else {
            continue;
        };
        if canon_p.is_dir() {
            subdirs.push(canon_p);
        } else if is_pack_ext(&canon_p) {
            files.push(canon_p);
        }
    }

    // Sort headers/interfaces before implementation files within the same module directory
    files.sort_by(|a, b| {
        file_priority_rank(a)
            .cmp(&file_priority_rank(b))
            .then_with(|| a.file_name().cmp(&b.file_name()))
    });
    subdirs.sort();

    for f in files {
        if *used_bytes >= max_bytes {
            break;
        }
        let Ok(meta) = fs::metadata(&f) else { continue };
        if meta.len() == 0 || meta.len() > MAX_CPT_FILE_BYTES {
            continue;
        }
        if let Ok(content) = fs::read_to_string(&f) {
            let rel = f.strip_prefix(canon_root).unwrap_or(&f).display().to_string();
            let doc = format!("// file: {rel}\n{content}\n");
            *used_bytes += doc.len();
            docs.push((rel, doc));
        }
    }

    for sub in subdirs {
        if *used_bytes >= max_bytes {
            break;
        }
        collect_ordered_code_docs(&sub, canon_root, docs, used_bytes, max_bytes)?;
    }
    Ok(())
}

/// Format a structured commit/triage/decompile JSONL object in strictly forward causal order:
/// `[Unpatched Code / Disassembly] -> [Diagnostics / Sanitizer Trace] -> [Root-Cause Derivation] -> [Trigger / Test] -> [Fix Diff]`
pub fn format_causal_jsonl_record(j: &JsonValue, normalize_hex: bool) -> Option<(String, String)> {
    let pick = |keys: &[&str]| -> Option<String> {
        for k in keys {
            if let Some(s) = j.get(k).and_then(JsonValue::as_str) {
                if !s.trim().is_empty() {
                    return Some(if normalize_hex {
                        normalize_hex_runs(s)
                    } else {
                        s.to_string()
                    });
                }
            }
        }
        None
    };

    let title = pick(&["title", "id", "commit", "symbol"]).unwrap_or_else(|| "causal_pack".into());
    let pre_code = pick(&["pre_code", "unpatched_code", "disassembly", "context", "code"]);
    let diagnostics = pick(&["diagnostics", "crash_trace", "sanitizer", "stderr"]);
    let analysis = pick(&["analysis", "reasoning", "root_cause", "commit_message"]);
    let trigger = pick(&["trigger", "regression_test", "test_script", "input_generator"]);
    let fix_diff = pick(&["fix_diff", "patch", "diff", "source"]);

    let mut sections = Vec::new();
    if let Some(c) = pre_code {
        sections.push(format!("### Context\n{c}"));
    }
    if let Some(d) = diagnostics {
        sections.push(format!("### Diagnostics\n{d}"));
    }
    if let Some(a) = analysis {
        sections.push(format!("### Root-Cause Analysis\n{a}"));
    }
    if let Some(t) = trigger {
        sections.push(format!("### Verification Test\n{t}"));
    }
    if let Some(p) = fix_diff {
        sections.push(format!("### Resolution\n{p}"));
    }

    if sections.is_empty() {
        return None;
    }
    let body = format!("// pack: {title}\n{}\n", sections.join("\n\n"));
    Some((title, body))
}

/// Build a causally ordered CPT token dataset from source directories and/or structured JSONL packs,
/// optionally enriching documents with RAG context (RA-CPT) and similarity ordering (`--ic-cpt`).
pub fn pack_cpt_corpus(cfg: &CptPackConfig, tok: &Tokenizer) -> Result<(TokenDataset, usize), String> {
    let rag = match &cfg.rag_index {
        Some(p) => Some(RagIndex::load(p)?),
        None => None,
    };

    let mut docs: Vec<(String, String)> = Vec::new();
    let mut used_bytes = 0usize;

    if let Some(ref code_path) = cfg.code_dir {
        let canon = fs::canonicalize(code_path)
            .map_err(|e| format!("Invalid code_dir {}: {e}", code_path.display()))?;
        if canon.is_file() {
            let text = fs::read_to_string(&canon).map_err(|e| e.to_string())?;
            let body = if cfg.normalize_hex {
                normalize_hex_runs(&text)
            } else {
                text
            };
            docs.push((canon.display().to_string(), body));
        } else {
            collect_ordered_code_docs(&canon, &canon, &mut docs, &mut used_bytes, cfg.max_bytes)?;
        }
    }

    if let Some(ref jsonl_path) = cfg.packs_jsonl {
        let raw = fs::read_to_string(jsonl_path)
            .map_err(|e| format!("Failed to read {}: {e}", jsonl_path.display()))?;
        for line in raw.lines() {
            if used_bytes >= cfg.max_bytes {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(j) = parse_json(trimmed) {
                if let Some((title, mut body)) = format_causal_jsonl_record(&j, cfg.normalize_hex) {
                    if let Some(ref idx) = rag {
                        let ctx = idx.format_context(&format!("{title}\n{body}"), cfg.rag_top_k, 1200);
                        if !ctx.is_empty() {
                            body = format!("{ctx}\n{body}");
                        }
                    }
                    used_bytes += body.len();
                    docs.push((title, body));
                }
            }
        }
    }

    if docs.is_empty() {
        return Err("No CPT documents collected (provide --data and/or --packs)".into());
    }

    let order = if cfg.ic_cpt_order && docs.len() > 2 {
        order_documents_by_similarity(&docs)
    } else {
        (0..docs.len()).collect()
    };

    let eos_id = tok.eos_id();
    let mut all_tokens: Vec<i32> = Vec::new();
    for idx in order {
        let (_, ref body) = docs[idx];
        let encoded = tok.encode(body);
        if !encoded.is_empty() {
            all_tokens.extend_from_slice(&encoded);
            if *all_tokens.last().unwrap_or(&-1) != eos_id {
                all_tokens.push(eos_id);
            }
        }
    }

    let doc_count = docs.len();
    Ok((TokenDataset { tokens: all_tokens }, doc_count))
}
