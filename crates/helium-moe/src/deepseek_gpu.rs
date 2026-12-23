//! Quantized `.hsfq` (NF4 & MXFP4) conversion, inspection, and `Backend`-generic GPU/CPU execution
//! (inference + QLoRA SFT) for DeepSeek-V3/V2 and DeepSeek-V4.
//!
//! Every quantized 2D linear projection executes through `B::nf4_fwd` / `B::nf4_bwd` or
//! `B::mxfp4_fwd` / `B::mxfp4_bwd`, so the exact same code runs on `HostBackend` (macOS/CPU)
//! and `CudaBackend` (NVIDIA/Blackwell GPUs).
//!
//! Pure Rust, zero external crates.

use crate::deepseek::{
    route_group_limited, DeepSeekFfn, DeepSeekLoraSet, DeepSeekV3Config, DeepSeekV3Model,
    MlaKvCache, MlaLoraLayer, MlaQProj, RouteResult, ScoringFunc,
};
use crate::deepseek_v4::{
    fake_quant_fp4_e2m1_ue8m0, fake_quant_fp8_e4m3_ue8m0, hadamard_transform,
    rope_apply_interleaved, rope_apply_interleaved_bwd, rope_cs, sigmoid, silu,
    sqrtsoftplus, sqrtsoftplus_grad, v4_apply_attn_sink_fwd, v4_build_window_indices, v4_pick_name,
    v4_rope_inv_freq_layer, v4_select_indexer_topk, v4_select_indexer_topk_from_scores, v4_select_indexer_topk_prefill, CsaKvCache, CsaLoraLayer, DeepSeekV4Config,
    DeepSeekV4Lora, DeepSeekV4Model, HcHead, HcHeadSaved, HcSaved, HyperConnection, V4Compressor,
    V4CompressorSaved, V4ScoringFunc,
};
use crate::gpu::backend::{download, upload, Backend, BResult, DPtr, Pod};
use crate::lora::LoraAdapter;
use crate::model::{cross_entropy, rmsnorm_rows, rmsnorm_rows_bwd};
use crate::mxfp4::{MxFp4Tensor, MXFP4_BLOCK};
use crate::nf4::{Nf4Tensor, NF4_BLOCK};
use crate::st::{bytes_to_bf16, bytes_to_f32, f32_to_bf16, Dtype, StCollection, StFile, StWriter};
use crate::weights::{Linear, LinearFormat, WeightStore};
use helium_core::{Rng, SamplerConfig};
use helium_kernels::sgemm;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

pub const HSFQ_DEEPSEEK_V3_FORMAT: &str = "helium-deepseek-v3-hsfq";
pub const HSFQ_DEEPSEEK_V4_FORMAT: &str = "helium-deepseek-v4-hsfq";

const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 64;
const DEFAULT_PREFIX_CACHE_MB: usize = 256;

// ----------------------------------------------------------------------------------------------- Prefix KV Cache

/// Cached KV-state payload for either DeepSeek-V3 MLA (`MlaKvCache`) or DeepSeek-V4 CSA + Engram (`CsaKvCache`).
#[derive(Clone, Debug)]
pub enum DeepSeekPrefixState {
    V3(MlaKvCache),
    V4(CsaKvCache),
}

impl DeepSeekPrefixState {
    /// Logical cached prefix length in tokens.
    pub fn seq_len(&self) -> usize {
        match self {
            Self::V3(c) => c.seq_len,
            Self::V4(c) => c.seq_len,
        }
    }

    /// Estimated memory footprint in bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Self::V3(c) => c.bytes_f32(),
            Self::V4(c) => {
                let kv_bytes: usize = c.bytes_bf16() * 2;
                let engram_bytes = if c.engram_state.is_some() { 4096 } else { 0 };
                kv_bytes + engram_bytes
            }
        }
    }

    /// Whether this cached state can be safely truncated to a shorter prefix length `k < seq_len`.
    pub fn can_truncate(&self) -> bool {
        match self {
            Self::V3(_) => true,
            Self::V4(c) => c.engram_state.is_none() && !c.has_compression && c.seq_len <= c.window_size,
        }
    }

    /// Clone this state truncated to `new_len` tokens (or `None` if `new_len > seq_len` or non-truncatable).
    pub fn truncate_clone(&self, new_len: usize) -> Option<Self> {
        let cur = self.seq_len();
        if new_len == cur {
            return Some(self.clone());
        }
        if new_len > cur || !self.can_truncate() {
            return None;
        }
        match self {
            Self::V3(c) => {
                let mut out = c.clone();
                let d = out.entry_dim();
                for layer in &mut out.layers {
                    layer.truncate(new_len * d);
                }
                out.seq_len = new_len;
                Some(Self::V3(out))
            }
            Self::V4(c) => {
                let mut out = c.clone();
                let hd = out.head_dim;
                for layer in &mut out.layers {
                    for v in &mut layer.win_kv[new_len * hd..] {
                        *v = 0.0;
                    }
                }
                out.seq_len = new_len;
                Some(Self::V4(out))
            }
        }
    }
}

/// Statistics for [`DeepSeekPrefixCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepSeekPrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub entries: usize,
    pub bytes: usize,
    pub max_bytes: usize,
    pub max_entries: usize,
}

#[derive(Clone, Debug)]
struct PrefixCacheEntry {
    adapter_id: u64,
    tokens: Vec<u32>,
    state: DeepSeekPrefixState,
    last_logits: Vec<f32>,
    bytes: usize,
    last_used: u64,
}

/// LRU prefix KV-cache for DeepSeek-V3 MLA (`MlaKvCache`) and DeepSeek-V4 CSA + Engram (`CsaKvCache`).
///
/// Stores snapshots of `(prompt_tokens, kv_state, last_logits)` under a configurable entry count and
/// byte budget, evicting the least-recently-used entries when full.
#[derive(Clone, Debug)]
pub struct DeepSeekPrefixCache {
    entries: Vec<PrefixCacheEntry>,
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    saved_prefill_tokens: u64,
}

impl DeepSeekPrefixCache {
    /// Create a prefix cache with explicit `max_entries` and `max_bytes` limits.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes,
            cur_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            saved_prefill_tokens: 0,
        }
    }

    /// Create a prefix cache with a memory budget specified in MiB.
    pub fn with_budget_mb(max_entries: usize, max_mb: usize) -> Self {
        Self::new(max_entries, max_mb.saturating_mul(1024 * 1024))
    }

    /// Update the memory budget in MiB, evicting LRU entries if needed (`0` disables caching).
    pub fn set_budget_mb(&mut self, max_mb: usize) {
        self.max_bytes = max_mb.saturating_mul(1024 * 1024);
        self.evict_if_needed();
    }

    /// Update the maximum number of cached entries, evicting LRU entries if needed.
    pub fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries;
        self.evict_if_needed();
    }

    /// Clear all cached KV entries (preserving cumulative stats).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.cur_bytes = 0;
    }

    /// Snapshot current cache statistics.
    pub fn stats(&self) -> DeepSeekPrefixCacheStats {
        DeepSeekPrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            saved_prefill_tokens: self.saved_prefill_tokens,
            entries: self.entries.len(),
            bytes: self.cur_bytes,
            max_bytes: self.max_bytes,
            max_entries: self.max_entries,
        }
    }

    fn evict_if_needed(&mut self) {
        if self.max_bytes == 0 || self.max_entries == 0 {
            self.entries.clear();
            self.cur_bytes = 0;
            return;
        }
        while self.entries.len() > self.max_entries || self.cur_bytes > self.max_bytes {
            let Some((lru_idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            let removed = self.entries.swap_remove(lru_idx);
            self.cur_bytes = self.cur_bytes.saturating_sub(removed.bytes);
        }
    }

    /// Find the longest usable cached prefix for `prompt` (adapter_id = 0 / base).
    ///
    /// Returns `Some((matched_len, restored_state, exact_last_logits))` on a hit (updating LRU recency
    /// and `hits` / `saved_prefill_tokens`), or `None` on a miss (incrementing `misses`).
    pub fn longest_prefix_match(
        &mut self,
        prompt: &[u32],
    ) -> Option<(usize, DeepSeekPrefixState, Option<Vec<f32>>)> {
        self.longest_prefix_match_for(0, prompt)
    }

    /// Find the longest usable cached prefix for `prompt` scoped to `adapter_id` so KV states never
    /// cross-contaminate across LoRA adapters.
    pub fn longest_prefix_match_for(
        &mut self,
        adapter_id: u64,
        prompt: &[u32],
    ) -> Option<(usize, DeepSeekPrefixState, Option<Vec<f32>>)> {
        if self.max_bytes == 0 || self.max_entries == 0 || prompt.is_empty() {
            self.misses += 1;
            return None;
        }

        let mut best: Option<(usize, usize, bool, u64)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.adapter_id != adapter_id {
                continue;
            }
            let lcp = e
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp == 0 {
                continue;
            }
            let (usable_len, exact_logits) = if lcp == e.tokens.len() {
                (lcp, lcp == prompt.len() && !e.last_logits.is_empty())
            } else {
                if !e.state.can_truncate() {
                    continue;
                }
                if lcp == prompt.len() {
                    if lcp <= 1 {
                        continue;
                    }
                    (lcp - 1, false)
                } else {
                    (lcp, false)
                }
            };
            let cand = (idx, usable_len, exact_logits, e.last_used);
            let better = match best {
                None => true,
                Some((_, b_len, b_exact, b_used)) => {
                    usable_len > b_len
                        || (usable_len == b_len && exact_logits && !b_exact)
                        || (usable_len == b_len && exact_logits == b_exact && e.last_used > b_used)
                }
            };
            if better {
                best = Some(cand);
            }
        }

        if let Some((best_idx, usable_len, exact_logits, _)) = best {
            self.tick += 1;
            self.entries[best_idx].last_used = self.tick;
            let state = self.entries[best_idx].state.truncate_clone(usable_len)?;
            let logits = if exact_logits {
                Some(self.entries[best_idx].last_logits.clone())
            } else {
                None
            };
            self.hits += 1;
            self.saved_prefill_tokens += usable_len as u64;
            Some((usable_len, state, logits))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert (or refresh) a cached prefix snapshot under the configured LRU budget (adapter_id = 0 / base).
    pub fn insert(&mut self, tokens: Vec<u32>, state: DeepSeekPrefixState, last_logits: Vec<f32>) {
        self.insert_for(0, tokens, state, last_logits);
    }

    /// Insert (or refresh) a cached prefix snapshot tagged with `adapter_id` under the configured LRU budget.
    pub fn insert_for(
        &mut self,
        adapter_id: u64,
        tokens: Vec<u32>,
        state: DeepSeekPrefixState,
        last_logits: Vec<f32>,
    ) {
        if self.max_bytes == 0 || self.max_entries == 0 || tokens.is_empty() {
            return;
        }
        debug_assert_eq!(tokens.len(), state.seq_len());
        let bytes = state.bytes() + last_logits.len() * 4 + tokens.len() * 4;
        if bytes > self.max_bytes {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.adapter_id == adapter_id && e.tokens == tokens)
        {
            self.cur_bytes = self.cur_bytes.saturating_sub(existing.bytes);
            existing.state = state;
            existing.last_logits = last_logits;
            existing.bytes = bytes;
            existing.last_used = self.tick;
            self.cur_bytes += bytes;
        } else {
            self.entries.push(PrefixCacheEntry {
                adapter_id,
                tokens,
                state,
                last_logits,
                bytes,
                last_used: self.tick,
            });
            self.cur_bytes += bytes;
        }
        self.evict_if_needed();
    }
}

// ----------------------------------------------------------------------------------------------- Multi-LoRA Registry

/// In-memory Multi-LoRA registry for DeepSeek-V3 and DeepSeek-V4 runners.
///
/// Assigns each registered adapter a unique non-zero `adapter_id: u64` (`0` is reserved for the
/// frozen base model / LoRA disabled) so prefix KV-cache entries stay isolated per adapter while
/// hot-swapping adapters in memory with zero base-weight reload.
#[derive(Clone, Debug)]
pub struct DsLoraRegistry<T> {
    adapters: BTreeMap<String, (u64, T)>,
    next_id: u64,
    active_id: u64,
    active_name: Option<String>,
}

impl<T> Default for DsLoraRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DsLoraRegistry<T> {
    pub fn new() -> Self {
        Self {
            adapters: BTreeMap::new(),
            next_id: 1,
            active_id: 0,
            active_name: None,
        }
    }

    pub fn register(&mut self, name: &str, adapter: T) -> Result<u64, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("register_lora_adapter: empty adapter name".into());
        }
        if name == "base" {
            return Err("register_lora_adapter: 'base' is reserved for the frozen base model".into());
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.adapters.insert(name.to_string(), (id, adapter));
        Ok(id)
    }

    pub fn get(&self, name: &str) -> Option<(u64, &T)> {
        self.adapters.get(name).map(|(id, a)| (*id, a))
    }

    pub fn registered_names(&self) -> Vec<String> {
        self.adapters.keys().cloned().collect()
    }

    pub fn active_id(&self) -> u64 {
        self.active_id
    }

    pub fn active_name(&self) -> Option<&str> {
        self.active_name.as_deref()
    }

    pub fn set_active(&mut self, id: u64, name: Option<String>) {
        self.active_id = id;
        self.active_name = name;
    }

    pub fn allocate_ephemeral_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

fn resolve_lora_safetensors_path(path: &Path) -> std::path::PathBuf {
    if path.is_dir() {
        let peft = path.join("adapter_model.safetensors");
        if peft.is_file() {
            return peft;
        }
    }
    path.to_path_buf()
}

pub(crate) fn mean_pool_l2_normalize(x_norm: &[f32], n_tok: usize, h: usize) -> Vec<f32> {
    let mut pooled = vec![0.0f32; h];
    let inv_n = 1.0 / (n_tok.max(1) as f32);
    for t in 0..n_tok {
        let row = &x_norm[t * h..(t + 1) * h];
        for d in 0..h {
            pooled[d] += row[d] * inv_n;
        }
    }
    let norm = pooled
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for v in &mut pooled {
            *v *= inv;
        }
    }
    pooled
}

// ----------------------------------------------------------------------------------------------- Inspection

/// Architecture parsed from a DeepSeek `.hsfq` file header.
#[derive(Clone, Debug)]
pub enum DeepSeekHsfqKind {
    V3(DeepSeekV3Config),
    V4(DeepSeekV4Config),
}

/// Summary metadata of a DeepSeek-V3 or DeepSeek-V4 `.hsfq` checkpoint.
#[derive(Clone, Debug)]
pub struct DeepSeekHsfqInfo {
    pub format: String,
    pub version: String,
    pub linear_format: LinearFormat,
    pub kind: DeepSeekHsfqKind,
    pub num_tensors: usize,
    pub file_bytes: u64,
}

/// Fast header-only check of an `.hsfq` file's `model_type` metadata (returns `None` if not an `.hsfq`).
pub fn detect_hsfq_model_type(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let f = StFile::open(path).ok()?;
    if let Some(mt) = f.metadata.get("model_type") {
        return Some(mt.clone());
    }
    match f.metadata.get("format").map(|s| s.as_str()) {
        Some(HSFQ_DEEPSEEK_V3_FORMAT) => Some("deepseek_v3".into()),
        Some(HSFQ_DEEPSEEK_V4_FORMAT) => Some("deepseek_v4".into()),
        _ => None,
    }
}

/// Inspect a DeepSeek-V3 or DeepSeek-V4 `.hsfq` header without reading tensor payloads.
pub fn inspect_deepseek_hsfq(path: &Path) -> Result<DeepSeekHsfqInfo, String> {
    let f = StFile::open(path)?;
    let format = f.metadata.get("format").cloned().unwrap_or_default();
    let version = f.metadata.get("version").cloned().unwrap_or_else(|| "1".into());
    let linear_format = LinearFormat::parse(
        f.metadata
            .get("linear_format")
            .map(|s| s.as_str())
            .unwrap_or("?"),
    )?;
    let cfg_json = f
        .metadata
        .get("config_json")
        .ok_or("hsfq: missing config_json")?;
    let kind = match format.as_str() {
        HSFQ_DEEPSEEK_V3_FORMAT => DeepSeekHsfqKind::V3(DeepSeekV3Config::from_json(cfg_json)?),
        HSFQ_DEEPSEEK_V4_FORMAT => DeepSeekHsfqKind::V4(DeepSeekV4Config::from_json_str(cfg_json)?),
        other => {
            return Err(format!(
                "{}: not a DeepSeek hsfq file (format='{other}')",
                path.display()
            ))
        }
    };
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok(DeepSeekHsfqInfo {
        format,
        version,
        linear_format,
        kind,
        num_tensors: f.tensors.len(),
        file_bytes,
    })
}

// ----------------------------------------------------------------------------------------------- .hsfq Conversion

fn to_bf16_vec(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// Quantize a 2D DeepSeek linear weight `[out, inp]`, falling back to BF16 when either dimension
/// is not a multiple of the GPU kernel tile size (64 for NF4, 32 for MXFP4).
fn quantize_deepseek_linear(w: &[f32], out: usize, inp: usize, fmt: LinearFormat) -> Result<Linear, String> {
    let eff = match fmt {
        LinearFormat::Nf4 if out % NF4_BLOCK == 0 && inp % NF4_BLOCK == 0 => LinearFormat::Nf4,
        LinearFormat::MxFp4 if out > 0 && inp > 0 && out % MXFP4_BLOCK == 0 && inp % MXFP4_BLOCK == 0 => {
            LinearFormat::MxFp4
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 => LinearFormat::Bf16,
        other => other,
    };
    Linear::from_f32(w, out, inp, eff)
}

/// Convert a HuggingFace MLA+MoE checkpoint directory (DeepSeek-V2/V3/R1, GLM-4.7-Flash, GLM-5/5.3,
/// Kimi-K2, Kimi-K2.5, Moonlight-16B) to a quantized `.hsfq` file (NF4 or MXFP4).
///
/// Streams tensor-by-tensor directly from safetensors (peak RAM is one tensor) so 30B–1T checkpoints
/// convert cleanly without materializing FP32 weights in host RAM. Transparently handles BF16/F16/F32,
/// FP8 E4M3FN block-128 (`weight_scale_inv`), `compressed-tensors` INT4 (`weight_packed` + `weight_scale`),
/// native MXFP4 lossless raw copy, and multimodal `language_model.` tensor prefixes (`kimi_k25`).
pub fn convert_deepseek_v3_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = DeepSeekV3Config::from_file(&src_dir.join("config.json"))?;
    let st = StCollection::open_dir(src_dir)?;
    let root_pfx = if st.has("language_model.model.embed_tokens.weight") {
        "language_model."
    } else {
        ""
    };
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;

    enum Task {
        Linear { dst: String, src: String, out: usize, inp: usize, eff: LinearFormat },
        F32 { dst: String, src: String },
        F32Vec { dst: String, data: Vec<f32> },
        Bf16 { dst: String, src: String },
    }

    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut tasks: Vec<Task> = Vec::new();

    let push_lin = |plan: &mut Vec<(String, Dtype, Vec<usize>)>,
                    tasks: &mut Vec<Task>,
                    dst: String,
                    src: String,
                    out_d: usize,
                    in_d: usize,
                    req_fmt: LinearFormat| {
        let eff = effective_v4_linear_fmt(out_d, in_d, req_fmt);
        match eff {
            LinearFormat::Nf4 => {
                plan.push((format!("{dst}.nf4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.absmax"), Dtype::F32, vec![out_d, in_d / NF4_BLOCK]));
            }
            LinearFormat::MxFp4 => {
                plan.push((format!("{dst}.mxfp4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.e8m0"), Dtype::U8, vec![out_d, in_d / MXFP4_BLOCK]));
            }
            LinearFormat::Bf16 => plan.push((dst.clone(), Dtype::BF16, vec![out_d, in_d])),
            LinearFormat::F32 => plan.push((dst.clone(), Dtype::F32, vec![out_d, in_d])),
        }
        tasks.push(Task::Linear { dst, src, out: out_d, inp: in_d, eff });
    };
    let push_f32 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::F32, shape));
        tasks.push(Task::F32 { dst, src });
    };
    let push_bf16 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::BF16, shape));
        tasks.push(Task::Bf16 { dst, src });
    };

    push_bf16(
        &mut plan,
        &mut tasks,
        "model.embed_tokens.weight".into(),
        format!("{root_pfx}model.embed_tokens.weight"),
        vec![cfg.vocab_size, h],
    );

    for li in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{li}");
        let sp = format!("{root_pfx}model.layers.{li}");

        push_f32(&mut plan, &mut tasks, format!("{p}.input_layernorm.weight"), format!("{sp}.input_layernorm.weight"), vec![h]);
        if let Some(qr) = cfg.q_lora_rank {
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_proj.weight"), format!("{sp}.self_attn.q_a_proj.weight"), qr, h, fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_layernorm.weight"), format!("{sp}.self_attn.q_a_layernorm.weight"), vec![qr]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_b_proj.weight"), format!("{sp}.self_attn.q_b_proj.weight"), nh * qk_d, qr, fmt);
        } else {
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_proj.weight"), format!("{sp}.self_attn.q_proj.weight"), nh * qk_d, h, fmt);
        }
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), format!("{sp}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h, fmt);
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_layernorm.weight"), format!("{sp}.self_attn.kv_a_layernorm.weight"), vec![cfg.kv_lora_rank]);
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_b_proj.weight"), format!("{sp}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank, fmt);
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_proj.weight"), format!("{sp}.self_attn.o_proj.weight"), h, o_in, fmt);
        push_f32(&mut plan, &mut tasks, format!("{p}.post_attention_layernorm.weight"), format!("{sp}.post_attention_layernorm.weight"), vec![h]);

        if !cfg.is_moe_layer(li) {
            let im = cfg.intermediate_size;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.gate_proj.weight"), format!("{sp}.mlp.gate_proj.weight"), im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.up_proj.weight"), format!("{sp}.mlp.up_proj.weight"), im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.down_proj.weight"), format!("{sp}.mlp.down_proj.weight"), h, im, fmt);
        } else {
            let n_exp = cfg.n_routed_experts;
            let im = cfg.moe_intermediate_size;
            push_bf16(&mut plan, &mut tasks, format!("{p}.mlp.gate.weight"), format!("{sp}.mlp.gate.weight"), vec![n_exp, h]);
            let bias_src = format!("{sp}.mlp.gate.e_score_correction_bias");
            if st.has(&bias_src) {
                push_f32(&mut plan, &mut tasks, format!("{p}.mlp.gate.e_score_correction_bias"), bias_src, vec![n_exp]);
            } else {
                let dst = format!("{p}.mlp.gate.e_score_correction_bias");
                plan.push((dst.clone(), Dtype::F32, vec![n_exp]));
                tasks.push(Task::F32Vec { dst, data: vec![0.0; n_exp] });
            }
            if cfg.n_shared_experts > 0 {
                let sim = cfg.n_shared_experts * im;
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.gate_proj.weight"), format!("{sp}.mlp.shared_experts.gate_proj.weight"), sim, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.up_proj.weight"), format!("{sp}.mlp.shared_experts.up_proj.weight"), sim, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.down_proj.weight"), format!("{sp}.mlp.shared_experts.down_proj.weight"), h, sim, fmt);
            }
            for ei in 0..n_exp {
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.gate_proj.weight"), format!("{sp}.mlp.experts.{ei}.gate_proj.weight"), im, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.up_proj.weight"), format!("{sp}.mlp.experts.{ei}.up_proj.weight"), im, h, fmt);
                push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.down_proj.weight"), format!("{sp}.mlp.experts.{ei}.down_proj.weight"), h, im, fmt);
            }
        }
    }

    push_f32(&mut plan, &mut tasks, "model.norm.weight".into(), format!("{root_pfx}model.norm.weight"), vec![h]);
    if !cfg.tie_word_embeddings {
        let head_src = if st.has(&format!("{root_pfx}lm_head.weight")) {
            format!("{root_pfx}lm_head.weight")
        } else {
            "lm_head.weight".into()
        };
        push_bf16(&mut plan, &mut tasks, "lm_head.weight".into(), head_src, vec![cfg.vocab_size, h]);
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V3_FORMAT.into());
    meta.insert("version".into(), "1".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json());
    let mut w = StWriter::create(out, plan, &meta)?;

    let mut raw_copied = 0usize;
    let total_tasks = tasks.len();
    for (ti, task) in tasks.into_iter().enumerate() {
        if ti > 0 && ti % 4000 == 0 {
            eprintln!("[convert-v3] {ti}/{total_tasks} tensors written ({raw_copied} raw MXFP4)...");
        }
        match task {
            Task::Linear { dst, src, out: out_d, inp: in_d, eff } => {
                if eff == LinearFormat::MxFp4 {
                    if let Some((codes, scales)) = st.read_mxfp4_raw(&src, out_d, in_d)? {
                        w.write(&format!("{dst}.mxfp4"), &codes)?;
                        w.write(&format!("{dst}.e8m0"), &scales)?;
                        raw_copied += 1;
                        continue;
                    }
                }
                let data = st.read_f32_linear(&src, out_d, in_d)?;
                let lin = Linear::from_f32(&data, out_d, in_d, eff)?;
                match lin.w {
                    WeightStore::Nf4(q) => {
                        w.write(&format!("{dst}.nf4"), &q.codes)?;
                        w.write_f32(&format!("{dst}.absmax"), &q.absmax)?;
                    }
                    WeightStore::MxFp4(q) => {
                        w.write(&format!("{dst}.mxfp4"), &q.codes)?;
                        w.write(&format!("{dst}.e8m0"), &q.scales)?;
                    }
                    WeightStore::Bf16(b) => w.write_u16(&dst, &b)?,
                    WeightStore::F32(f) => w.write_f32(&dst, &f)?,
                }
            }
            Task::F32 { dst, src } => {
                let v = st.file_of(&src)?.read_f32(&src)?;
                w.write_f32(&dst, &v)?;
            }
            Task::F32Vec { dst, data } => {
                w.write_f32(&dst, &data)?;
            }
            Task::Bf16 { dst, src } => {
                let f = st.file_of(&src)?;
                let info = f.info(&src).unwrap().clone();
                if info.dtype == Dtype::BF16 {
                    let raw = f.read_bytes(&src)?;
                    w.write(&dst, &raw)?;
                } else {
                    let v = f.read_f32(&src)?;
                    w.write_u16(&dst, &to_bf16_vec(&v))?;
                }
            }
        }
    }
    w.finish()?;
    if total_tasks > 1000 {
        eprintln!("[convert-v3] done: {total_tasks} tensors ({raw_copied} raw MXFP4 lossless copies)");
    }
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}

fn effective_v4_linear_fmt(out: usize, inp: usize, fmt: LinearFormat) -> LinearFormat {
    match fmt {
        LinearFormat::Nf4 if out % NF4_BLOCK == 0 && inp % NF4_BLOCK == 0 => LinearFormat::Nf4,
        LinearFormat::MxFp4 if out > 0 && inp > 0 && out % MXFP4_BLOCK == 0 && inp % MXFP4_BLOCK == 0 => {
            LinearFormat::MxFp4
        }
        LinearFormat::Nf4 | LinearFormat::MxFp4 => LinearFormat::Bf16,
        other => other,
    }
}

/// Convert a HuggingFace DeepSeek-V4 checkpoint directory to a quantized `.hsfq` file (NF4 or MXFP4).
///
/// Streams tensor-by-tensor (peak RAM is one tensor) and performs a lossless raw-byte copy for
/// native packed MXFP4 (`I8` + `F8_E8M0`) experts when `fmt == LinearFormat::MxFp4`.
pub fn convert_deepseek_v4_to_hsfq(src_dir: &Path, out: &Path, fmt: LinearFormat) -> Result<u64, String> {
    let cfg = DeepSeekV4Config::from_file(&src_dir.join("config.json"))?;
    let st = StCollection::open_dir(src_dir)?;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let hpg = nh / cfg.o_groups;
    let o_in = cfg.o_inner_dim();
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);

    enum Task {
        Linear { dst: String, src: String, out: usize, inp: usize, eff: LinearFormat },
        F32 { dst: String, src: String },
        F32Vec { dst: String, data: Vec<f32> },
        Bf16 { dst: String, src: String },
        I64 { dst: String, src: String },
    }

    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut tasks: Vec<Task> = Vec::new();

    let push_lin = |plan: &mut Vec<(String, Dtype, Vec<usize>)>,
                    tasks: &mut Vec<Task>,
                    dst: String,
                    src: String,
                    out_d: usize,
                    in_d: usize,
                    req_fmt: LinearFormat| {
        let eff = effective_v4_linear_fmt(out_d, in_d, req_fmt);
        match eff {
            LinearFormat::Nf4 => {
                plan.push((format!("{dst}.nf4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.absmax"), Dtype::F32, vec![out_d, in_d / NF4_BLOCK]));
            }
            LinearFormat::MxFp4 => {
                plan.push((format!("{dst}.mxfp4"), Dtype::U8, vec![out_d, in_d / 2]));
                plan.push((format!("{dst}.e8m0"), Dtype::U8, vec![out_d, in_d / MXFP4_BLOCK]));
            }
            LinearFormat::Bf16 => plan.push((dst.clone(), Dtype::BF16, vec![out_d, in_d])),
            LinearFormat::F32 => plan.push((dst.clone(), Dtype::F32, vec![out_d, in_d])),
        }
        tasks.push(Task::Linear { dst, src, out: out_d, inp: in_d, eff });
    };
    let push_f32 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::F32, shape));
        tasks.push(Task::F32 { dst, src });
    };
    let push_bf16 = |plan: &mut Vec<(String, Dtype, Vec<usize>)>, tasks: &mut Vec<Task>, dst: String, src: String, shape: Vec<usize>| {
        plan.push((dst.clone(), Dtype::BF16, shape));
        tasks.push(Task::Bf16 { dst, src });
    };

    let emb_src = v4_pick_name(&st, &["embed.weight".into(), "model.embed_tokens.weight".into()])?;
    push_bf16(&mut plan, &mut tasks, "model.embed_tokens.weight".into(), emb_src, vec![cfg.vocab_size, h]);

    let mut has_tid = vec![false; cfg.num_hidden_layers];
    for li in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{li}");
        let sp = format!("layers.{li}");

        for kind in ["attn", "ffn"] {
            let bn = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_base"), format!("{p}.hc_{kind}_base"), format!("{p}.{kind}_hc.base")])?;
            let fn_n = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_fn"), format!("{p}.hc_{kind}_fn"), format!("{p}.{kind}_hc.fn")])?;
            let sn = v4_pick_name(&st, &[format!("{sp}.hc_{kind}_scale"), format!("{p}.hc_{kind}_scale"), format!("{p}.{kind}_hc.scale")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.base"), bn, vec![pdim]);
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.fn"), fn_n, vec![pdim, hc_dim]);
            push_f32(&mut plan, &mut tasks, format!("{p}.{kind}_hc.scale"), sn, vec![3]);
        }

        let in_n = v4_pick_name(&st, &[format!("{sp}.attn_norm.weight"), format!("{p}.input_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.input_layernorm.weight"), in_n, vec![h]);
        let post_n = v4_pick_name(&st, &[format!("{sp}.ffn_norm.weight"), format!("{p}.post_attention_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.post_attention_layernorm.weight"), post_n, vec![h]);

        let sink_n = v4_pick_name(&st, &[format!("{sp}.attn.attn_sink"), format!("{p}.self_attn.attn_sink")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.attn_sink"), sink_n, vec![nh]);

        let wqa = v4_pick_name(&st, &[format!("{sp}.attn.wq_a.weight"), format!("{p}.self_attn.q_a_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_proj.weight"), wqa, qr, h, fmt);
        let qn = v4_pick_name(&st, &[format!("{sp}.attn.q_norm.weight"), format!("{p}.self_attn.q_a_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.q_a_layernorm.weight"), qn, vec![qr]);
        let wqb = v4_pick_name(&st, &[format!("{sp}.attn.wq_b.weight"), format!("{p}.self_attn.q_b_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.q_b_proj.weight"), wqb, nh * hd, qr, fmt);
        let wkv = v4_pick_name(&st, &[format!("{sp}.attn.wkv.weight"), format!("{p}.self_attn.kv_a_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_proj.weight"), wkv, hd, h, fmt);
        let kvn = v4_pick_name(&st, &[format!("{sp}.attn.kv_norm.weight"), format!("{p}.self_attn.kv_a_layernorm.weight")])?;
        push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.kv_a_layernorm.weight"), kvn, vec![hd]);
        let woa = v4_pick_name(&st, &[format!("{sp}.attn.wo_a.weight"), format!("{p}.self_attn.o_a_proj.weight")])?;
        let woa_fmt = if matches!(fmt, LinearFormat::F32) { LinearFormat::F32 } else { LinearFormat::Bf16 };
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_a_proj.weight"), woa, o_in, hpg * hd, woa_fmt);
        let wob = v4_pick_name(&st, &[format!("{sp}.attn.wo_b.weight"), format!("{p}.self_attn.o_b_proj.weight")])?;
        push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.o_b_proj.weight"), wob, h, o_in, fmt);

        let cr = cfg.compress_ratio(li);
        if cr > 0 {
            let cd = if cr == 4 { 2 * hd } else { hd };
            let ape = v4_pick_name(&st, &[format!("{sp}.attn.compressor.ape"), format!("{p}.self_attn.compressor.ape")])?;
            let cwkv = v4_pick_name(&st, &[format!("{sp}.attn.compressor.wkv.weight"), format!("{p}.self_attn.compressor.wkv.weight")])?;
            let cwgate = v4_pick_name(&st, &[format!("{sp}.attn.compressor.wgate.weight"), format!("{p}.self_attn.compressor.wgate.weight")])?;
            let cnorm = v4_pick_name(&st, &[format!("{sp}.attn.compressor.norm.weight"), format!("{p}.self_attn.compressor.norm.weight")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.ape"), ape, vec![cr, cd]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.wkv.weight"), cwkv, cd, h, woa_fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.wgate.weight"), cwgate, cd, h, woa_fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.compressor.norm.weight"), cnorm, vec![hd]);
        }
        if cr == 4 {
            let id = cfg.index_head_dim;
            let ih = cfg.index_n_heads;
            let cd = 2 * id;
            let iwq = v4_pick_name(&st, &[format!("{sp}.attn.indexer.wq_b.weight"), format!("{p}.self_attn.indexer.wq_b.weight")])?;
            let iwp = v4_pick_name(&st, &[format!("{sp}.attn.indexer.weights_proj.weight"), format!("{p}.self_attn.indexer.weights_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.wq_b.weight"), iwq, ih * id, qr, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.weights_proj.weight"), iwp, ih, h, woa_fmt);
            let ape = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.ape"), format!("{p}.self_attn.indexer.compressor.ape")])?;
            let cwkv = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.wkv.weight"), format!("{p}.self_attn.indexer.compressor.wkv.weight")])?;
            let cwgate = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.wgate.weight"), format!("{p}.self_attn.indexer.compressor.wgate.weight")])?;
            let cnorm = v4_pick_name(&st, &[format!("{sp}.attn.indexer.compressor.norm.weight"), format!("{p}.self_attn.indexer.compressor.norm.weight")])?;
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.ape"), ape, vec![cr, cd]);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.wkv.weight"), cwkv, cd, h, woa_fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.wgate.weight"), cwgate, cd, h, woa_fmt);
            push_f32(&mut plan, &mut tasks, format!("{p}.self_attn.indexer.compressor.norm.weight"), cnorm, vec![id]);
        }

        let gate_n = v4_pick_name(&st, &[format!("{sp}.ffn.gate.weight"), format!("{p}.mlp.gate.weight")])?;
        push_bf16(&mut plan, &mut tasks, format!("{p}.mlp.gate.weight"), gate_n, vec![cfg.n_routed_experts, h]);
        if let Ok(bn) = v4_pick_name(&st, &[format!("{sp}.ffn.gate.bias"), format!("{p}.mlp.gate.e_score_correction_bias")]) {
            push_f32(&mut plan, &mut tasks, format!("{p}.mlp.gate.e_score_correction_bias"), bn, vec![cfg.n_routed_experts]);
        } else {
            let dst = format!("{p}.mlp.gate.e_score_correction_bias");
            plan.push((dst.clone(), Dtype::F32, vec![cfg.n_routed_experts]));
            tasks.push(Task::F32Vec { dst, data: vec![0.0; cfg.n_routed_experts] });
        }
        if let Ok(tn) = v4_pick_name(&st, &[format!("{sp}.ffn.gate.tid2eid"), format!("{p}.mlp.tid2eid")]) {
            has_tid[li] = true;
            let dst = format!("{p}.mlp.tid2eid");
            plan.push((dst.clone(), Dtype::I64, vec![cfg.vocab_size, cfg.num_experts_per_tok]));
            tasks.push(Task::I64 { dst, src: tn });
        } else if cfg.is_hash_layer(li) {
            return Err(format!("deepseek_v4 convert: hash layer {li} missing tid2eid"));
        }

        if cfg.n_shared_experts > 0 {
            let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
            let w1 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w1.weight"), format!("{p}.mlp.shared_experts.gate_proj.weight")])?;
            let w3 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w3.weight"), format!("{p}.mlp.shared_experts.up_proj.weight")])?;
            let w2 = v4_pick_name(&st, &[format!("{sp}.ffn.shared_experts.w2.weight"), format!("{p}.mlp.shared_experts.down_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.gate_proj.weight"), w1, sim, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.up_proj.weight"), w3, sim, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.shared_experts.down_proj.weight"), w2, h, sim, fmt);
        }
        let im = cfg.moe_intermediate_size;
        for ei in 0..cfg.n_routed_experts {
            let w1 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w1.weight"), format!("{p}.mlp.experts.{ei}.gate_proj.weight")])?;
            let w3 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w3.weight"), format!("{p}.mlp.experts.{ei}.up_proj.weight")])?;
            let w2 = v4_pick_name(&st, &[format!("{sp}.ffn.experts.{ei}.w2.weight"), format!("{p}.mlp.experts.{ei}.down_proj.weight")])?;
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.gate_proj.weight"), w1, im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.up_proj.weight"), w3, im, h, fmt);
            push_lin(&mut plan, &mut tasks, format!("{p}.mlp.experts.{ei}.down_proj.weight"), w2, h, im, fmt);
        }
    }

    let norm_src = v4_pick_name(&st, &["norm.weight".into(), "model.norm.weight".into()])?;
    push_f32(&mut plan, &mut tasks, "model.norm.weight".into(), norm_src, vec![h]);
    let hcfn = v4_pick_name(&st, &["hc_head_fn".into(), "model.hc_head_fn".into()])?;
    let hcbase = v4_pick_name(&st, &["hc_head_base".into(), "model.hc_head_base".into()])?;
    let hcscale = v4_pick_name(&st, &["hc_head_scale".into(), "model.hc_head_scale".into()])?;
    push_f32(&mut plan, &mut tasks, "hc_head_fn".into(), hcfn, vec![m, hc_dim]);
    push_f32(&mut plan, &mut tasks, "hc_head_base".into(), hcbase, vec![m]);
    push_f32(&mut plan, &mut tasks, "hc_head_scale".into(), hcscale, vec![1]);
    if !cfg.tie_word_embeddings {
        let head_src = v4_pick_name(&st, &["head.weight".into(), "lm_head.weight".into()])?;
        push_bf16(&mut plan, &mut tasks, "lm_head.weight".into(), head_src, vec![cfg.vocab_size, h]);
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), HSFQ_DEEPSEEK_V4_FORMAT.into());
    meta.insert("version".into(), "2".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("linear_format".into(), fmt.name().into());
    meta.insert("config_json".into(), cfg.to_json_string());
    let mut w = StWriter::create(out, plan, &meta)?;

    let mut raw_copied = 0usize;
    let total_tasks = tasks.len();
    for (ti, task) in tasks.into_iter().enumerate() {
        if ti > 0 && ti % 4000 == 0 {
            eprintln!("[convert-v4] {ti}/{total_tasks} tensors written ({raw_copied} raw MXFP4)...");
        }
        match task {
            Task::Linear { dst, src, out: out_d, inp: in_d, eff } => {
                if eff == LinearFormat::MxFp4 {
                    if let Some((codes, scales)) = st.read_mxfp4_raw(&src, out_d, in_d)? {
                        w.write(&format!("{dst}.mxfp4"), &codes)?;
                        w.write(&format!("{dst}.e8m0"), &scales)?;
                        raw_copied += 1;
                        continue;
                    }
                }
                let data = st.read_f32_linear(&src, out_d, in_d)?;
                let lin = Linear::from_f32(&data, out_d, in_d, eff)?;
                match lin.w {
                    WeightStore::Nf4(q) => {
                        w.write(&format!("{dst}.nf4"), &q.codes)?;
                        w.write_f32(&format!("{dst}.absmax"), &q.absmax)?;
                    }
                    WeightStore::MxFp4(q) => {
                        w.write(&format!("{dst}.mxfp4"), &q.codes)?;
                        w.write(&format!("{dst}.e8m0"), &q.scales)?;
                    }
                    WeightStore::Bf16(b) => w.write_u16(&dst, &b)?,
                    WeightStore::F32(f) => w.write_f32(&dst, &f)?,
                }
            }
            Task::F32 { dst, src } => {
                let v = st.file_of(&src)?.read_f32(&src)?;
                w.write_f32(&dst, &v)?;
            }
            Task::F32Vec { dst, data } => {
                w.write_f32(&dst, &data)?;
            }
            Task::Bf16 { dst, src } => {
                let f = st.file_of(&src)?;
                let info = f.info(&src).unwrap().clone();
                if info.dtype == Dtype::BF16 {
                    let raw = f.read_bytes(&src)?;
                    w.write(&dst, &raw)?;
                } else {
                    let v = f.read_f32(&src)?;
                    w.write_u16(&dst, &to_bf16_vec(&v))?;
                }
            }
            Task::I64 { dst, src } => {
                let v = st.file_of(&src)?.read_i64(&src)?;
                w.write_i64(&dst, &v)?;
            }
        }
    }
    w.finish()?;
    if total_tasks > 1000 {
        eprintln!("[convert-v4] done: {total_tasks} tensors ({raw_copied} raw MXFP4 lossless copies)");
    }
    Ok(std::fs::metadata(out).map_err(|e| e.to_string())?.len())
}

// ----------------------------------------------------------------------------------------------- Device Linear + Scratch

pub(crate) fn read_hsfq_linear(f: &StFile, name: &str, out: usize, inp: usize) -> Result<Linear, String> {
    let nf = format!("{name}.nf4");
    if let Some(info) = f.info(&nf) {
        if info.shape != [out, inp / 2] {
            return Err(format!("hsfq {nf}: bad shape {:?}", info.shape));
        }
        let codes = f.read_bytes(&nf)?;
        let absmax = f.read_f32(&format!("{name}.absmax"))?;
        return Ok(Linear {
            out_dim: out,
            in_dim: inp,
            w: WeightStore::Nf4(Nf4Tensor {
                out_dim: out,
                in_dim: inp,
                codes,
                absmax,
            }),
            bias: None,
        });
    }
    let mx = format!("{name}.mxfp4");
    if let Some(info) = f.info(&mx) {
        if info.shape != [out, inp / 2] {
            return Err(format!("hsfq {mx}: bad shape {:?}", info.shape));
        }
        let codes = f.read_bytes(&mx)?;
        let scales = f.read_bytes(&format!("{name}.e8m0"))?;
        return Ok(Linear {
            out_dim: out,
            in_dim: inp,
            w: WeightStore::MxFp4(MxFp4Tensor {
                out_dim: out,
                in_dim: inp,
                codes,
                scales,
            }),
            bias: None,
        });
    }
    let info = f
        .info(name)
        .ok_or_else(|| format!("hsfq: missing tensor {name}"))?
        .clone();
    if info.shape != [out, inp] {
        return Err(format!("hsfq {name}: bad shape {:?}, expected [{out}, {inp}]", info.shape));
    }
    let raw = f.read_bytes(name)?;
    let w = match info.dtype {
        Dtype::BF16 => WeightStore::Bf16(bytes_to_bf16(&raw, Dtype::BF16)?),
        Dtype::F32 => WeightStore::F32(bytes_to_f32(&raw, Dtype::F32)?),
        d => return Err(format!("hsfq {name}: unexpected dtype {d:?}")),
    };
    Ok(Linear {
        out_dim: out,
        in_dim: inp,
        w,
        bias: None,
    })
}

enum DevStorage {
    Nf4 { codes: DPtr, scales: DPtr },
    MxFp4 { codes: DPtr, scales: DPtr },
    Bf16 { w: DPtr },
    F32(Vec<f32>),
}

/// Device-resident linear layer: executes NF4/MXFP4/BF16 via `Backend` and falls back to host `sgemm` for F32.
pub(crate) struct DevLinear {
    pub(crate) out_dim: usize,
    pub(crate) in_dim: usize,
    storage: DevStorage,
}

impl DevLinear {
    pub(crate) fn is_device(&self) -> bool {
        !matches!(self.storage, DevStorage::F32(_))
    }

    pub(crate) fn mxfp4_ptrs(&self) -> Option<(DPtr, DPtr)> {
        match self.storage {
            DevStorage::MxFp4 { codes, scales } => Some((codes, scales)),
            _ => None,
        }
    }

    /// Construct a non-owning MXFP4 view pointing into a contiguous packed expert buffer.
    pub(crate) fn from_mxfp4_view(codes: DPtr, scales: DPtr, out_dim: usize, in_dim: usize) -> Self {
        Self { storage: DevStorage::MxFp4 { codes, scales }, out_dim, in_dim }
    }

    pub(crate) fn upload<B: Backend>(be: &B, lin: &Linear, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        let storage = match &lin.w {
            WeightStore::Nf4(q) if q.out_dim % NF4_BLOCK == 0 && q.in_dim % NF4_BLOCK == 0 => {
                let codes = be.alloc(q.codes.len())?;
                allocs.push(codes);
                be.h2d(codes, &q.codes)?;
                let scales = be.alloc(q.absmax.len() * 4)?;
                allocs.push(scales);
                upload(be, scales, &q.absmax)?;
                DevStorage::Nf4 { codes, scales }
            }
            WeightStore::MxFp4(q) if q.out_dim % MXFP4_BLOCK == 0 && q.in_dim % MXFP4_BLOCK == 0 => {
                let codes = be.alloc(q.codes.len())?;
                allocs.push(codes);
                be.h2d(codes, &q.codes)?;
                let scales = be.alloc(q.scales.len())?;
                allocs.push(scales);
                be.h2d(scales, &q.scales)?;
                DevStorage::MxFp4 { codes, scales }
            }
            WeightStore::Bf16(b) if !be.is_exact() && b.len() == lin.out_dim * lin.in_dim => {
                let w = be.alloc(b.len() * 2)?;
                allocs.push(w);
                upload(be, w, b)?;
                DevStorage::Bf16 { w }
            }
            WeightStore::Nf4(_) | WeightStore::MxFp4(_) | WeightStore::Bf16(_) | WeightStore::F32(_) => {
                DevStorage::F32(lin.to_f32())
            }
        };
        Ok(Self {
            out_dim: lin.out_dim,
            in_dim: lin.in_dim,
            storage,
        })
    }

    pub(crate) fn from_bf16_slice<B: Backend>(be: &B, b: &[u16], out: usize, inp: usize, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        let storage = if !be.is_exact() && b.len() == out * inp {
            let w = be.alloc(b.len() * 2)?;
            allocs.push(w);
            upload(be, w, b)?;
            DevStorage::Bf16 { w }
        } else {
            let f: Vec<f32> = b.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
            DevStorage::F32(f)
        };
        Ok(Self { out_dim: out, in_dim: inp, storage })
    }

    pub(crate) fn from_f32<B: Backend>(
        be: &B,
        w: &[f32],
        out: usize,
        inp: usize,
        fmt: LinearFormat,
        allocs: &mut Vec<DPtr>,
    ) -> BResult<Self> {
        let lin = quantize_deepseek_linear(w, out, inp, fmt)?;
        Self::upload(be, &lin, allocs)
    }

    pub(crate) fn from_f32_dense<B: Backend>(be: &B, w: &[f32], out: usize, inp: usize, prefer_bf16: bool, allocs: &mut Vec<DPtr>) -> BResult<Self> {
        if prefer_bf16 && !be.is_exact() && w.len() == out * inp {
            let b: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
            Self::from_bf16_slice(be, &b, out, inp, allocs)
        } else {
            Ok(Self { out_dim: out, in_dim: inp, storage: DevStorage::F32(w[..out * inp].to_vec()) })
        }
    }

    pub(crate) fn forward_dev<B: Backend>(&self, be: &B, bf16_sc: DPtr, dx: DPtr, dy: DPtr, m: usize) -> BResult {
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => be.nf4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false),
            DevStorage::MxFp4 { codes, scales } => be.mxfp4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false),
            DevStorage::Bf16 { w } => be.lm_logits(dx, *w, dy, bf16_sc, m, self.in_dim, self.out_dim),
            DevStorage::F32(w) => {
                let x: Vec<f32> = download(be, dx, m * self.in_dim)?;
                let mut y = vec![0.0f32; m * self.out_dim];
                sgemm(false, true, m, self.out_dim, self.in_dim, 1.0, &x, w, 0.0, &mut y);
                upload(be, dy, &y)
            }
        }
    }

    pub(crate) fn backward_dx_dev<B: Backend>(&self, be: &B, bf16_sc: DPtr, d_dy: DPtr, d_dx: DPtr, m: usize, acc: bool) -> BResult {
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => be.nf4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, acc),
            DevStorage::MxFp4 { codes, scales } => be.mxfp4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, acc),
            DevStorage::Bf16 { w } => be.lm_dx(d_dy, *w, d_dx, bf16_sc, m, self.in_dim, self.out_dim, acc),
            DevStorage::F32(w) => {
                let dy_h: Vec<f32> = download(be, d_dy, m * self.out_dim)?;
                let mut dx_h = if acc {
                    download(be, d_dx, m * self.in_dim)?
                } else {
                    vec![0.0f32; m * self.in_dim]
                };
                sgemm(false, false, m, self.in_dim, self.out_dim, 1.0, &dy_h, w, if acc { 1.0 } else { 0.0 }, &mut dx_h);
                upload(be, d_dx, &dx_h)
            }
        }
    }

    pub(crate) fn forward<B: Backend>(&self, be: &B, scratch: &mut DevScratch, x: &[f32], m: usize) -> BResult<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.nf4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::MxFp4 { codes, scales } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.mxfp4_fwd(dx, *codes, *scales, dy, m, self.in_dim, self.out_dim, false)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::Bf16 { w } => {
                let (dx, dy) = scratch.ensure(be, m * self.in_dim * 4, m * self.out_dim * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
                upload(be, dx, &x[..m * self.in_dim])?;
                be.lm_logits(dx, *w, dy, bf16_sc, m, self.in_dim, self.out_dim)?;
                download(be, dy, m * self.out_dim)
            }
            DevStorage::F32(w) => {
                let mut y = vec![0.0f32; m * self.out_dim];
                sgemm(false, true, m, self.out_dim, self.in_dim, 1.0, &x[..m * self.in_dim], w, 0.0, &mut y);
                Ok(y)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_lora_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dx: DPtr,
        dy: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.forward_dev(be, bf16_sc, dx, dy, m)?;
        if let Some(ad) = adapter {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            be.lora_fwd(dx, d_a, d_b, d_tmp, dy, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_lora_dev_tmp<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dx: DPtr,
        dy: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.forward_dev(be, bf16_sc, dx, dy, m)?;
        if let Some(ad) = adapter {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            be.lora_fwd(dx, d_a, d_b, d_tmp, dy, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            return download(be, d_tmp, m * ad.r);
        }
        Ok(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_lora_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        d_dy: DPtr,
        d_dx: DPtr,
        m: usize,
        tmp_host: &[f32],
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        acc: bool,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.backward_dx_dev(be, bf16_sc, d_dy, d_dx, m, acc)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.upload_slot(be, 62, &tmp_host[..m * ad.r])?;
            let d_dtmp = scratch.slot(be, 64, m * ad.r * 4)?;
            let d_da = scratch.upload_slot(be, 65, &g.a)?;
            let d_db = scratch.upload_slot(be, 66, &g.b)?;
            be.lora_bwd(d_x, d_a, d_b, d_tmp, d_dy, d_dtmp, d_dx, d_da, d_db, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            g.a = download(be, d_da, g.a.len())?;
            g.b = download(be, d_db, g.b.len())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_lora_recompute_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        d_dy: DPtr,
        d_dx: DPtr,
        m: usize,
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        acc: bool,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
        self.backward_dx_dev(be, bf16_sc, d_dy, d_dx, m, acc)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let d_a = scratch.upload_slot(be, 60, &ad.a)?;
            let d_b = scratch.upload_slot(be, 61, &ad.b)?;
            let d_tmp = scratch.slot(be, 62, m * ad.r * 4)?;
            let d_dummy = scratch.zero_slot(be, 67, m * ad.out_dim * 4)?;
            be.lora_fwd(d_x, d_a, d_b, d_tmp, d_dummy, m, ad.in_dim, ad.out_dim, ad.r, 1.0)?;
            let d_dtmp = scratch.slot(be, 64, m * ad.r * 4)?;
            let d_da = scratch.upload_slot(be, 65, &g.a)?;
            let d_db = scratch.upload_slot(be, 66, &g.b)?;
            be.lora_bwd(d_x, d_a, d_b, d_tmp, d_dy, d_dtmp, d_dx, d_da, d_db, m, ad.in_dim, ad.out_dim, ad.r, scale)?;
            g.a = download(be, d_da, g.a.len())?;
            g.b = download(be, d_db, g.b.len())?;
        }
        Ok(())
    }

    fn forward_lora<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        m: usize,
        adapter: Option<&LoraAdapter>,
        scale: f32,
    ) -> BResult<Vec<f32>> {
        let mut y = self.forward(be, scratch, x, m)?;
        if let Some(ad) = adapter {
            let mut h = vec![0.0f32; m * ad.r];
            sgemm(false, true, m, ad.r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut h);
            sgemm(false, true, m, ad.out_dim, ad.r, scale, &h, &ad.b, 1.0, &mut y);
        }
        Ok(y)
    }

    pub(crate) fn backward_dx<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        dy: &[f32],
        m: usize,
        dx: &mut [f32],
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        match &self.storage {
            DevStorage::Nf4 { codes, scales } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.nf4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::MxFp4 { codes, scales } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.mxfp4_bwd(d_dy, *codes, *scales, d_dx, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::Bf16 { w } => {
                let (d_dy, d_dx) = scratch.ensure(be, m * self.out_dim * 4, m * self.in_dim * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, m * self.in_dim.max(self.out_dim) * 2)?;
                upload(be, d_dy, &dy[..m * self.out_dim])?;
                be.lm_dx(d_dy, *w, d_dx, bf16_sc, m, self.in_dim, self.out_dim, false)?;
                let tmp: Vec<f32> = download(be, d_dx, m * self.in_dim)?;
                for (a, b) in dx[..m * self.in_dim].iter_mut().zip(tmp.iter()) {
                    *a += b;
                }
                Ok(())
            }
            DevStorage::F32(w) => {
                sgemm(false, false, m, self.in_dim, self.out_dim, 1.0, &dy[..m * self.out_dim], w, 1.0, &mut dx[..m * self.in_dim]);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_lora<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        dy: &[f32],
        m: usize,
        adapter: Option<&LoraAdapter>,
        grad: Option<&mut LoraAdapter>,
        scale: f32,
        dx: &mut [f32],
    ) -> BResult {
        self.backward_dx(be, scratch, dy, m, dx)?;
        if let (Some(ad), Some(g)) = (adapter, grad) {
            let r = ad.r;
            let mut h = vec![0.0f32; m * r];
            sgemm(false, true, m, r, ad.in_dim, 1.0, x, &ad.a, 0.0, &mut h);
            sgemm(true, false, ad.out_dim, r, m, scale, dy, &h, 1.0, &mut g.b);
            let mut dh = vec![0.0f32; m * r];
            sgemm(false, false, m, r, ad.out_dim, scale, dy, &ad.b, 0.0, &mut dh);
            sgemm(true, false, r, ad.in_dim, m, 1.0, &dh, x, 1.0, &mut g.a);
            sgemm(false, false, m, ad.in_dim, r, 1.0, &dh, &ad.a, 1.0, dx);
        }
        Ok(())
    }
}

pub(crate) struct DevScratch {
    a: DPtr,
    a_cap: usize,
    b: DPtr,
    b_cap: usize,
    bf16: DPtr,
    bf16_cap: usize,
    ones_cap: usize,
    slots: Vec<(DPtr, usize)>,
    alloc_epoch: u64,
}

impl DevScratch {
    pub(crate) fn new() -> Self {
        Self { a: 0, a_cap: 0, b: 0, b_cap: 0, bf16: 0, bf16_cap: 0, ones_cap: 0, slots: Vec::new(), alloc_epoch: 0 }
    }

    pub(crate) fn alloc_epoch(&self) -> u64 {
        self.alloc_epoch
    }

    pub(crate) fn ones<B: Backend>(&mut self, be: &B, n: usize) -> BResult<DPtr> {
        if n == 0 {
            return self.slot(be, 63, 4);
        }
        if n > self.ones_cap {
            let v = vec![1.0f32; n];
            self.upload_slot(be, 63, &v)?;
            self.ones_cap = n;
        }
        Ok(self.slots[63].0)
    }

    pub(crate) fn ensure_bf16<B: Backend>(&mut self, be: &B, bytes: usize) -> BResult<DPtr> {
        if bytes > self.bf16_cap {
            if self.bf16 != 0 {
                be.free(self.bf16);
            }
            let cap = bytes.max(1024);
            self.bf16 = be.alloc(cap)?;
            self.bf16_cap = cap;
            self.alloc_epoch += 1;
        }
        Ok(self.bf16)
    }

    pub(crate) fn slot<B: Backend>(&mut self, be: &B, idx: usize, bytes: usize) -> BResult<DPtr> {
        if idx >= self.slots.len() {
            self.slots.resize(idx + 1, (0, 0));
        }
        let need = bytes.max(4);
        if need > self.slots[idx].1 {
            if self.slots[idx].0 != 0 {
                be.free(self.slots[idx].0);
            }
            let p = be.alloc(need)?;
            self.slots[idx] = (p, need);
            self.alloc_epoch += 1;
        }
        Ok(self.slots[idx].0)
    }

    pub(crate) fn upload_slot<B: Backend, T: Pod>(&mut self, be: &B, idx: usize, data: &[T]) -> BResult<DPtr> {
        let p = self.slot(be, idx, std::mem::size_of_val(data))?;
        if !data.is_empty() {
            upload(be, p, data)?;
        }
        Ok(p)
    }

    pub(crate) fn zero_slot<B: Backend>(&mut self, be: &B, idx: usize, bytes: usize) -> BResult<DPtr> {
        let p = self.slot(be, idx, bytes)?;
        if bytes > 0 {
            be.memset0(p, bytes)?;
        }
        Ok(p)
    }

    fn ensure<B: Backend>(&mut self, be: &B, a_bytes: usize, b_bytes: usize) -> BResult<(DPtr, DPtr)> {
        if a_bytes > self.a_cap {
            if self.a != 0 {
                be.free(self.a);
            }
            let cap = a_bytes.max(1024);
            self.a = be.alloc(cap)?;
            self.a_cap = cap;
        }
        if b_bytes > self.b_cap {
            if self.b != 0 {
                be.free(self.b);
            }
            let cap = b_bytes.max(1024);
            self.b = be.alloc(cap)?;
            self.b_cap = cap;
        }
        Ok((self.a, self.b))
    }

    pub(crate) fn free_all<B: Backend>(&mut self, be: &B) {
        if self.a != 0 {
            be.free(self.a);
            self.a = 0;
            self.a_cap = 0;
        }
        if self.b != 0 {
            be.free(self.b);
            self.b = 0;
            self.b_cap = 0;
        }
        if self.bf16 != 0 {
            be.free(self.bf16);
            self.bf16 = 0;
            self.bf16_cap = 0;
        }
        self.ones_cap = 0;
        for &(p, _) in &self.slots {
            if p != 0 {
                be.free(p);
            }
        }
        self.slots.clear();
    }
}

/// RAII temporary device buffer pool for dispatching fused DeepSeek kernels through `Backend`.
struct DevArena<'a, B: Backend> {
    be: &'a B,
    ptrs: Vec<DPtr>,
}

impl<'a, B: Backend> DevArena<'a, B> {
    fn new(be: &'a B) -> Self {
        Self { be, ptrs: Vec::new() }
    }
    fn alloc_typed<T: Pod>(&mut self, n: usize) -> BResult<DPtr> {
        let p = self.be.alloc((n * std::mem::size_of::<T>()).max(4))?;
        self.ptrs.push(p);
        Ok(p)
    }
    fn upload_slice<T: Pod>(&mut self, data: &[T]) -> BResult<DPtr> {
        let p = self.alloc_typed::<T>(data.len())?;
        if !data.is_empty() {
            upload(self.be, p, data)?;
        }
        Ok(p)
    }
}

impl<B: Backend> Drop for DevArena<'_, B> {
    fn drop(&mut self) {
        for p in self.ptrs.drain(..) {
            self.be.free(p);
        }
    }
}

/// Dispatch DeepSeek-V4 mHC `pre_forward` (Sinkhorn–Knopp `H_res` + `H_pre` stream collapse) via `Backend`.
#[allow(dead_code)]
fn hc_pre_forward_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    streams: &[f32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let pdim = HyperConnection::param_dim(m);
    let inv_m = 1.0 / m as f32;

    let mut mean_x = vec![0.0f32; n_tok * h];
    for t in 0..n_tok {
        for s in 0..m {
            let src = &streams[(t * m + s) * h..(t * m + s + 1) * h];
            let dst = &mut mean_x[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] += src[d] * inv_m;
            }
        }
    }
    let ones = vec![1.0f32; h];
    let mut norm_x = vec![0.0f32; n_tok * h];
    let mut mean_inv = vec![0.0f32; n_tok];
    rmsnorm_rows(&mean_x, &ones, n_tok, h, hc.hc_eps, &mut norm_x, &mut mean_inv);

    let mut proj = vec![0.0f32; n_tok * pdim];
    sgemm(false, true, n_tok, pdim, h, 1.0, &norm_x, &hc.fn_weight, 0.0, &mut proj);

    let mut arena = DevArena::new(be);
    let d_streams = arena.upload_slice(streams)?;
    let d_proj = arena.upload_slice(&proj)?;
    let d_base = arena.upload_slice(&hc.base)?;
    let d_sub_in = arena.alloc_typed::<f32>(n_tok * h)?;
    let d_h_pre = arena.alloc_typed::<f32>(n_tok * m)?;
    let d_h_post = arena.alloc_typed::<f32>(n_tok * m)?;
    let d_h_res = arena.alloc_typed::<f32>(n_tok * m * m)?;

    be.ds_sinkhorn_mhc_fwd(
        d_streams,
        d_proj,
        d_base,
        hc.scale,
        0,
        d_sub_in,
        0,
        d_h_pre,
        d_h_post,
        d_h_res,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    let sub_in = download::<B, f32>(be, d_sub_in, n_tok * h)?;
    let h_pre = download::<B, f32>(be, d_h_pre, n_tok * m)?;
    let h_post = download::<B, f32>(be, d_h_post, n_tok * m)?;
    let h_res = download::<B, f32>(be, d_h_res, n_tok * m * m)?;
    Ok((sub_in, h_pre, h_post, h_res))
}

/// Dispatch DeepSeek-V4 mHC `post_forward` (`H_res` stream mix + `H_post` scatter) via `Backend`.
#[allow(dead_code)]
fn hc_post_forward_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    streams: &[f32],
    y: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_streams = arena.upload_slice(streams)?;
    let d_y = arena.upload_slice(y)?;
    let d_h_post = arena.upload_slice(h_post)?;
    let d_h_res = arena.upload_slice(h_res)?;
    let d_out = arena.alloc_typed::<f32>(n_tok * m * h)?;

    be.ds_sinkhorn_mhc_fwd(
        d_streams,
        0,
        0,
        hc.scale,
        d_y,
        0,
        d_out,
        0,
        d_h_post,
        d_h_res,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_out, n_tok * m * h)
}

/// Dispatch DeepSeek-V4 mHC backward `dsub_out` (`sum_i H_post[t, i] * dstreams[t, i]`) via `Backend`.
#[allow(dead_code)]
fn hc_post_backward_dsub_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    dstreams: &[f32],
    h_post: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_dstreams = arena.upload_slice(dstreams)?;
    let d_h_post = arena.upload_slice(h_post)?;
    let d_dsub_out = arena.alloc_typed::<f32>(n_tok * h)?;

    be.ds_sinkhorn_mhc_bwd(
        0,
        0,
        0,
        0,
        hc.scale,
        0,
        d_dstreams,
        0,
        0,
        d_h_post,
        0,
        0,
        d_dsub_out,
        0,
        0,
        0,
        0,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_dsub_out, n_tok * h)
}

/// Dispatch DeepSeek-V4 mHC backward `dx_streams` (`H_pre * dsub_in + H_res^T * dstreams`) via `Backend`.
#[allow(dead_code)]
fn hc_stream_backward_dx_be<B: Backend>(
    be: &B,
    hc: &HyperConnection,
    dstreams: &[f32],
    dsub_in: &[f32],
    h_pre: &[f32],
    h_res: &[f32],
    n_tok: usize,
) -> BResult<Vec<f32>> {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let mut arena = DevArena::new(be);
    let d_dstreams = arena.upload_slice(dstreams)?;
    let d_dsub_in = arena.upload_slice(dsub_in)?;
    let d_h_pre = arena.upload_slice(h_pre)?;
    let d_h_res = arena.upload_slice(h_res)?;
    let d_dx = arena.alloc_typed::<f32>(n_tok * m * h)?;

    be.ds_sinkhorn_mhc_bwd(
        0,
        0,
        0,
        0,
        hc.scale,
        0,
        d_dstreams,
        d_dsub_in,
        d_h_pre,
        0,
        d_h_res,
        d_dx,
        0,
        0,
        0,
        0,
        0,
        n_tok,
        m,
        h,
        hc.hc_sinkhorn_iters,
        hc.hc_eps,
    )?;

    download::<B, f32>(be, d_dx, n_tok * m * h)
}

struct DevMlp {
    gate_proj: DevLinear,
    up_proj: DevLinear,
    down_proj: DevLinear,
}

impl DevMlp {
    fn is_device(&self) -> bool {
        self.gate_proj.is_device() && self.up_proj.is_device() && self.down_proj.is_device()
    }

    /// Fully on-device SwiGLU MLP forward: `d_y = down(swiglu_clamped(gate(d_x), up(d_x), lim))`.
    #[allow(clippy::too_many_arguments)]
    fn forward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_g: DPtr, d_u: DPtr, d_y: DPtr, n_tok: usize, lim: f32,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        be.ds_swiglu_clamped_fwd(d_g, d_u, d_g, n_tok * im, lim)?;
        self.down_proj.forward_dev(be, bf16_sc, d_g, d_y, n_tok)
    }

    /// Fully on-device SwiGLU MLP backward writing or accumulating `d_dx (+)= dL/dx`.
    #[allow(clippy::too_many_arguments)]
    fn backward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_dout: DPtr, d_g: DPtr, d_u: DPtr, d_dact: DPtr, d_dg: DPtr, d_du: DPtr,
        d_dx: DPtr, n_tok: usize, lim: f32, acc: bool,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_dact, n_tok, false)?;
        be.ds_swiglu_clamped_bwd(d_dact, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
        self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, acc)?;
        self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)
    }

    /// Fully on-device combined forward + backward reusing `d_g` and `d_u`.
    #[allow(clippy::too_many_arguments)]
    fn forward_and_backward_clamped_dev<B: Backend>(
        &self, be: &B, bf16_sc: DPtr, d_x: DPtr, d_dout: DPtr, d_g: DPtr, d_u: DPtr, d_act: DPtr,
        d_y: DPtr, d_dg: DPtr, d_du: DPtr, d_dx: DPtr, n_tok: usize, lim: f32,
    ) -> BResult {
        let im = self.gate_proj.out_dim;
        self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
        self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
        be.ds_swiglu_clamped_fwd(d_g, d_u, d_act, n_tok * im, lim)?;
        self.down_proj.forward_dev(be, bf16_sc, d_act, d_y, n_tok)?;
        self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_act, n_tok, false)?;
        be.ds_swiglu_clamped_bwd(d_act, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
        self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, false)?;
        self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)
    }

    /// Combined forward + backward reusing `d_g` and `d_u` (avoids recomputing gate/up and re-uploading `x`).
    /// Returns `(y, dx)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_and_backward_clamped<B: Backend>(
        &self, be: &B, sc: &mut DevScratch, x: &[f32], dout: &[f32], n_tok: usize, lim: f32,
    ) -> BResult<(Vec<f32>, Vec<f32>)> {
        let h = self.gate_proj.in_dim;
        if n_tok == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.is_device() {
            let im = self.gate_proj.out_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_dout = sc.upload_slot(be, 21, &dout[..n_tok * h])?;
            let d_g = sc.slot(be, 22, n_tok * im * 4)?;
            let d_u = sc.slot(be, 23, n_tok * im * 4)?;
            let d_act = sc.slot(be, 24, n_tok * im * 4)?;
            let d_y = sc.slot(be, 25, n_tok * h * 4)?;
            let d_dg = sc.slot(be, 26, n_tok * im * 4)?;
            let d_du = sc.slot(be, 27, n_tok * im * 4)?;
            let d_dx = sc.slot(be, 28, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.gate_proj.forward_dev(be, bf16_sc, d_x, d_g, n_tok)?;
            self.up_proj.forward_dev(be, bf16_sc, d_x, d_u, n_tok)?;
            be.ds_swiglu_clamped_fwd(d_g, d_u, d_act, n_tok * im, lim)?;
            self.down_proj.forward_dev(be, bf16_sc, d_act, d_y, n_tok)?;
            self.down_proj.backward_dx_dev(be, bf16_sc, d_dout, d_act, n_tok, false)?;
            be.ds_swiglu_clamped_bwd(d_act, d_g, d_u, d_dg, d_du, n_tok * im, lim)?;
            self.gate_proj.backward_dx_dev(be, bf16_sc, d_dg, d_dx, n_tok, false)?;
            self.up_proj.backward_dx_dev(be, bf16_sc, d_du, d_dx, n_tok, true)?;
            let y: Vec<f32> = download(be, d_y, n_tok * h)?;
            let dx: Vec<f32> = download(be, d_dx, n_tok * h)?;
            return Ok((y, dx));
        }
        let y = self.forward_clamped(be, sc, x, n_tok, lim)?;
        let mut dx = vec![0.0f32; n_tok * h];
        self.backward_clamped(be, sc, x, dout, n_tok, lim, &mut dx)?;
        Ok((y, dx))
    }

    fn forward_clamped<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], n_tok: usize, lim: f32) -> BResult<Vec<f32>> {
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if self.is_device() {
            let h = self.gate_proj.in_dim;
            let im = self.gate_proj.out_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_g = sc.slot(be, 21, n_tok * im * 4)?;
            let d_u = sc.slot(be, 22, n_tok * im * 4)?;
            let d_y = sc.slot(be, 23, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, n_tok, lim)?;
            return download(be, d_y, n_tok * h);
        }
        let mut g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        if lim > 0.0 {
            for (gv, uv) in g.iter_mut().zip(u.iter()) {
                *gv = silu((*gv).min(lim)) * (*uv).clamp(-lim, lim);
            }
        } else {
            for (gv, uv) in g.iter_mut().zip(u.iter()) {
                *gv = silu(*gv) * *uv;
            }
        }
        self.down_proj.forward(be, sc, &g, n_tok)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_clamped<B: Backend>(&self, be: &B, sc: &mut DevScratch, x: &[f32], dout: &[f32], n_tok: usize, lim: f32, dx: &mut [f32]) -> BResult {
        if n_tok == 0 {
            return Ok(());
        }
        let im = self.gate_proj.out_dim;
        if self.is_device() {
            let h = self.gate_proj.in_dim;
            let d_x = sc.upload_slot(be, 20, &x[..n_tok * h])?;
            let d_dout = sc.upload_slot(be, 21, &dout[..n_tok * h])?;
            let d_g = sc.slot(be, 22, n_tok * im * 4)?;
            let d_u = sc.slot(be, 23, n_tok * im * 4)?;
            let d_dact = sc.slot(be, 24, n_tok * im * 4)?;
            let d_dg = sc.slot(be, 25, n_tok * im * 4)?;
            let d_du = sc.slot(be, 26, n_tok * im * 4)?;
            let d_dx = sc.slot(be, 27, n_tok * h * 4)?;
            let bf16_sc = sc.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            self.backward_clamped_dev(be, bf16_sc, d_x, d_dout, d_g, d_u, d_dact, d_dg, d_du, d_dx, n_tok, lim, false)?;
            let tmp: Vec<f32> = download(be, d_dx, n_tok * h)?;
            for (a, b) in dx[..n_tok * h].iter_mut().zip(tmp.iter()) {
                *a += b;
            }
            return Ok(());
        }
        let g = self.gate_proj.forward(be, sc, x, n_tok)?;
        let u = self.up_proj.forward(be, sc, x, n_tok)?;
        let mut dact = vec![0.0f32; n_tok * im];
        self.down_proj.backward_dx(be, sc, dout, n_tok, &mut dact)?;
        let mut dg = vec![0.0f32; n_tok * im];
        let mut du = vec![0.0f32; n_tok * im];
        for i in 0..n_tok * im {
            let (gv, g_ok) = if lim > 0.0 { (g[i].min(lim), g[i] <= lim) } else { (g[i], true) };
            let (uv, u_ok) = if lim > 0.0 { (u[i].clamp(-lim, lim), u[i] >= -lim && u[i] <= lim) } else { (u[i], true) };
            let s = sigmoid(gv);
            let si = gv * s;
            let dsi = s * (1.0 + gv * (1.0 - s));
            du[i] = if u_ok { dact[i] * si } else { 0.0 };
            dg[i] = if g_ok { dact[i] * uv * dsi } else { 0.0 };
        }
        self.gate_proj.backward_dx(be, sc, &dg, n_tok, dx)?;
        self.up_proj.backward_dx(be, sc, &du, n_tok, dx)?;
        Ok(())
    }
}

// Minimal AdamW state for QLoRA adapters
struct AdamState {
    step: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    fn new(n: usize) -> Self {
        Self { step: 0, m: vec![0.0; n], v: vec![0.0; n] }
    }

    fn update_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        for i in 0..p.len() {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = m[i] / bc1;
            let vh = v[i] / bc2;
            p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
        }
    }
}

// ----------------------------------------------------------------------------------------------- Shared DPO / GRPO / GPipe Helpers

/// Result of one Bradley-Terry DPO optimization step.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeepSeekDpoStats {
    pub loss: f64,
    pub margin: f64,
    pub accuracy: f64,
    pub chosen_reward: f64,
    pub rejected_reward: f64,
}

/// One rollout sample for `grpo_step`.
/// `targets` uses `-100` to mask prompt / tool-feedback tokens.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeekGrpoSample<'a> {
    pub tokens: &'a [u32],
    pub targets: &'a [i32],
    pub advantage: f32,
    pub old_logprobs: Option<&'a [f32]>,
    pub ref_logprobs: Option<&'a [f32]>,
}

/// Result of one clipped GRPO optimization step.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeepSeekGrpoStats {
    pub loss: f64,
    pub kl_mean: f64,
    pub clipped: usize,
    pub tokens: usize,
}

fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact Bradley-Terry DPO loss + gradients w.r.t. `(pi_c, pi_r)` (with optional cDPO label smoothing).
pub(crate) fn dpo_pair_loss(
    pi_c: f64,
    pi_r: f64,
    ref_c: f64,
    ref_r: f64,
    beta: f64,
    label_smoothing: f64,
) -> (f64, f64, f64) {
    let z = beta * ((pi_c - ref_c) - (pi_r - ref_r));
    let eps = label_smoothing;
    let loss = -(1.0 - eps) * log_sigmoid_f64(z) - eps * log_sigmoid_f64(-z);
    let dz = -(1.0 - eps) * sigmoid_f64(-z) + eps * sigmoid_f64(z);
    (loss, beta * dz, -beta * dz)
}

/// Schulman's unbiased k3 KL estimator `exp(ref - logp) - (ref - logp) - 1` and its derivative w.r.t. `logp`.
fn kl_k3_f64(logp: f64, ref_logp: f64) -> (f64, f64) {
    let d = (ref_logp - logp).clamp(-30.0, 30.0);
    let e = d.exp();
    (e - d - 1.0, 1.0 - e)
}

/// Clipped PPO/GRPO per-token surrogate objective and derivative w.r.t. `logp`.
fn clipped_surrogate_f64(
    logp: f64,
    old_logp: f64,
    adv: f64,
    eps_lo: f64,
    eps_hi: f64,
) -> (f64, f64, bool) {
    let rho = (logp - old_logp).clamp(-30.0, 30.0).exp();
    let unclipped = rho * adv;
    let rc = rho.clamp(1.0 - eps_lo, 1.0 + eps_hi);
    let clipped = rc * adv;
    if clipped < unclipped {
        (clipped, 0.0, true)
    } else {
        (unclipped, unclipped, false)
    }
}

/// Compute per-token log-probabilities for `targets` (returns `0.0` at ignored `-100` positions).
pub(crate) fn logprobs_from_logits(logits: &[f32], targets: &[i32], vocab: usize) -> Vec<f32> {
    let n = targets.len();
    let mut out = vec![0.0f32; n];
    for t in 0..n {
        let tg = targets[t];
        if tg < 0 || (tg as usize) >= vocab {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &x in row {
            sum_e += ((x - mx) as f64).exp();
        }
        let lse = mx as f64 + sum_e.ln();
        out[t] = (row[tg as usize] as f64 - lse) as f32;
    }
    out
}

/// Backpropagate per-token `dloss/dlogp` to `dloss/dlogits` (`[n_tok, vocab]`).
/// Ignored targets (`-100`) or zero `dlogp` produce zero rows.
/// Group active GRPO sample indices that share identical `(tokens, targets)` so each unique
/// rollout sequence runs only one forward and backward pass (since `dlogits_from_dlogp` and
/// backward are linear in `dlogp`).
fn group_grpo_sample_indices(samples: &[DeepSeekGrpoSample<'_>], beta: f64) -> Vec<Vec<usize>> {
    let mut by_key: std::collections::HashMap<(&[u32], &[i32]), usize> = std::collections::HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (idx, s) in samples.iter().enumerate() {
        if !s.targets.iter().any(|&t| t != -100 && t >= 0) {
            continue;
        }
        if beta == 0.0 && s.advantage == 0.0 {
            continue;
        }
        let key = (s.tokens, s.targets);
        if let Some(&gi) = by_key.get(&key) {
            groups[gi].push(idx);
        } else {
            let gi = groups.len();
            by_key.insert(key, gi);
            groups.push(vec![idx]);
        }
    }
    groups
}

pub(crate) fn dlogits_from_dlogp(logits: &[f32], targets: &[i32], dlogp: &[f32], vocab: usize) -> Vec<f32> {
    let n = targets.len();
    let mut dlogits = vec![0.0f32; n * vocab];
    for t in 0..n {
        let tg = targets[t];
        let g = dlogp[t];
        if tg < 0 || (tg as usize) >= vocab || g == 0.0 {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let dst = &mut dlogits[t * vocab..(t + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        for &x in row {
            sum_e += ((x - mx) as f64).exp();
        }
        let inv_sum = 1.0 / sum_e;
        let gf = g as f64;
        for j in 0..vocab {
            let p = ((row[j] - mx) as f64).exp() * inv_sum;
            let ind = if j == tg as usize { 1.0 } else { 0.0 };
            dst[j] = (gf * (ind - p)) as f32;
        }
    }
    dlogits
}

/// Compute masked GRPO loss, KL sum, clip count, token count, and per-token `dloss/dlogp` for one sequence.
#[allow(clippy::too_many_arguments)]
fn grpo_sample_loss(
    targets: &[i32],
    adv: f32,
    logp: &[f32],
    old_logp: &[f32],
    ref_logp: &[f32],
    eps_lo: f64,
    eps_hi: f64,
    beta: f64,
    token_norm: bool,
    denom: f64,
) -> (f64, f64, usize, usize, Vec<f32>) {
    let n = targets.len().min(logp.len());
    let mut dlogp = vec![0.0f32; n];
    let n_valid = targets[..n].iter().filter(|&&t| t != -100 && t >= 0).count();
    if n_valid == 0 {
        return (0.0, 0.0, 0, 0, dlogp);
    }
    let w = if token_norm { 1.0 } else { 1.0 / n_valid as f64 } / denom;
    let mut loss = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut clipped = 0usize;
    for t in 0..n {
        if targets[t] == -100 || targets[t] < 0 {
            continue;
        }
        let (obj, dobj, is_clip) =
            clipped_surrogate_f64(logp[t] as f64, old_logp[t] as f64, adv as f64, eps_lo, eps_hi);
        let (mut k, mut dk) = (0.0, 0.0);
        if beta != 0.0 && t < ref_logp.len() {
            (k, dk) = kl_k3_f64(logp[t] as f64, ref_logp[t] as f64);
        }
        loss -= w * (obj - beta * k);
        dlogp[t] = (-w * (dobj - beta * dk)) as f32;
        kl_sum += k;
        clipped += usize::from(is_clip);
    }
    (loss, kl_sum, clipped, n_valid, dlogp)
}

/// Auto-balance `num_layers` evenly across `num_stages` GPipe stages.
pub fn balanced_layer_split(num_layers: usize, num_stages: usize) -> Result<Vec<Range<usize>>, String> {
    if num_stages == 0 {
        return Err("gpipe: need at least 1 backend stage".into());
    }
    let base = num_layers / num_stages;
    let rem = num_layers % num_stages;
    let mut ranges = Vec::with_capacity(num_stages);
    let mut start = 0usize;
    for i in 0..num_stages {
        let count = base + usize::from(i < rem);
        ranges.push(start..start + count);
        start += count;
    }
    Ok(ranges)
}

pub(crate) fn ranges_from_split(
    num_layers: usize,
    num_stages: usize,
    split: Option<&[usize]>,
) -> Result<Vec<Range<usize>>, String> {
    match split {
        None => balanced_layer_split(num_layers, num_stages),
        Some(counts) => {
            if counts.len() != num_stages {
                return Err(format!(
                    "gpipe: --split has {} entries but {} devices were provided",
                    counts.len(),
                    num_stages
                ));
            }
            let sum: usize = counts.iter().sum();
            if sum != num_layers {
                return Err(format!(
                    "gpipe: --split sums to {sum} layers, expected {num_layers}"
                ));
            }
            let mut ranges = Vec::with_capacity(num_stages);
            let mut start = 0usize;
            for &c in counts {
                ranges.push(start..start + c);
                start += c;
            }
            Ok(ranges)
        }
    }
}

fn v3_lora_layers_numel(layers: &[MlaLoraLayer]) -> usize {
    let mut n = 0;
    for l in layers {
        for ad in [&l.q_a, &l.q_b, &l.q_proj, &l.kv_a, &l.kv_b, &l.o_proj]
            .into_iter()
            .flatten()
        {
            n += ad.a.len() + ad.b.len();
        }
    }
    n
}

fn v3_lora_layers_zeros_like(layers: &[MlaLoraLayer]) -> Vec<MlaLoraLayer> {
    let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
    layers
        .iter()
        .map(|l| MlaLoraLayer {
            q_a: z(&l.q_a),
            q_b: z(&l.q_b),
            q_proj: z(&l.q_proj),
            kv_a: z(&l.kv_a),
            kv_b: z(&l.kv_b),
            o_proj: z(&l.o_proj),
        })
        .collect()
}

fn v3_adam_update_layers(
    layers: &mut [MlaLoraLayer],
    grads: &[MlaLoraLayer],
    adam: &mut AdamState,
    lr: f32,
    weight_decay: f32,
) {
    adam.step += 1;
    let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
    let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
    let mut off = 0usize;
    for (lp, lg) in layers.iter_mut().zip(grads.iter()) {
        let pairs = [
            (&mut lp.q_a, &lg.q_a),
            (&mut lp.q_b, &lg.q_b),
            (&mut lp.q_proj, &lg.q_proj),
            (&mut lp.kv_a, &lg.kv_a),
            (&mut lp.kv_b, &lg.kv_b),
            (&mut lp.o_proj, &lg.o_proj),
        ];
        for (ap, ag) in pairs {
            if let (Some(p), Some(g)) = (ap.as_mut(), ag.as_ref()) {
                let na = p.a.len();
                AdamState::update_slice(
                    &mut p.a,
                    &g.a,
                    &mut adam.m[off..off + na],
                    &mut adam.v[off..off + na],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += na;
                let nb = p.b.len();
                AdamState::update_slice(
                    &mut p.b,
                    &g.b,
                    &mut adam.m[off..off + nb],
                    &mut adam.v[off..off + nb],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += nb;
            }
        }
    }
}

fn save_v3_lora_file(
    path: &Path,
    cfg: &DeepSeekV3Config,
    r: usize,
    alpha: f32,
    layers: &[MlaLoraLayer],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut data: Vec<(String, Vec<f32>)> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &l.q_a),
            ("q_b_proj", &l.q_b),
            ("q_proj", &l.q_proj),
            ("kv_a_proj_with_mqa", &l.kv_a),
            ("kv_b_proj", &l.kv_b),
            ("o_proj", &l.o_proj),
        ] {
            if let Some(ad) = opt {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                plan.push((na.clone(), Dtype::F32, vec![ad.r, ad.in_dim]));
                plan.push((nb.clone(), Dtype::F32, vec![ad.out_dim, ad.r]));
                data.push((na, ad.a.clone()));
                data.push((nb, ad.b.clone()));
            }
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "helium-deepseek-v3-lora".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("r".into(), r.to_string());
    meta.insert("alpha".into(), format!("{alpha}"));
    meta.insert("num_hidden_layers".into(), cfg.num_hidden_layers.to_string());
    let mut w = StWriter::create(path, plan, &meta)?;
    for (name, vals) in &data {
        w.write_f32(name, vals)?;
    }
    w.finish()?;
    Ok(())
}

fn load_v3_lora_file(path: &Path, cfg: &DeepSeekV3Config) -> Result<DeepSeekLoraSet, String> {
    let resolved = resolve_lora_safetensors_path(path);
    let f = StFile::open(&resolved)?;
    let r: usize = f
        .metadata
        .get("r")
        .ok_or("lora: missing metadata 'r'")?
        .parse()
        .map_err(|_| "lora: bad 'r'")?;
    let alpha: f32 = f
        .metadata
        .get("alpha")
        .ok_or("lora: missing metadata 'alpha'")?
        .parse()
        .map_err(|_| "lora: bad 'alpha'")?;
    let mut rng = Rng::new(0);
    let mut set = DeepSeekLoraSet::init(cfg, r, alpha, &mut rng);
    for (li, l) in set.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &mut l.q_a),
            ("q_b_proj", &mut l.q_b),
            ("q_proj", &mut l.q_proj),
            ("kv_a_proj_with_mqa", &mut l.kv_a),
            ("kv_b_proj", &mut l.kv_b),
            ("o_proj", &mut l.o_proj),
        ] {
            if let Some(ad) = opt.as_mut() {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                ad.a = f.read_f32(&na)?;
                ad.b = f.read_f32(&nb)?;
            }
        }
    }
    Ok(set)
}

fn v4_lora_layers_numel(layers: &[CsaLoraLayer]) -> usize {
    let mut n = 0;
    for l in layers {
        for ad in [&l.q_a, &l.q_b, &l.kv_a, &l.o_b].into_iter().flatten() {
            n += ad.a.len() + ad.b.len();
        }
    }
    n
}

fn v4_lora_layers_zeros_like(layers: &[CsaLoraLayer]) -> Vec<CsaLoraLayer> {
    let z = |opt: &Option<LoraAdapter>| opt.as_ref().map(|a| LoraAdapter::zeros(a.r, a.in_dim, a.out_dim));
    layers
        .iter()
        .map(|l| CsaLoraLayer {
            q_a: z(&l.q_a),
            q_b: z(&l.q_b),
            kv_a: z(&l.kv_a),
            o_b: z(&l.o_b),
        })
        .collect()
}

fn v4_adam_update_layers(
    layers: &mut [CsaLoraLayer],
    grads: &[CsaLoraLayer],
    adam: &mut AdamState,
    lr: f32,
    weight_decay: f32,
) {
    adam.step += 1;
    let bc1 = 1.0 - 0.9f32.powi(adam.step as i32);
    let bc2 = 1.0 - 0.999f32.powi(adam.step as i32);
    let mut off = 0usize;
    for (lp, lg) in layers.iter_mut().zip(grads.iter()) {
        for (ap, ag) in [
            (&mut lp.q_a, &lg.q_a),
            (&mut lp.q_b, &lg.q_b),
            (&mut lp.kv_a, &lg.kv_a),
            (&mut lp.o_b, &lg.o_b),
        ] {
            if let (Some(p), Some(g)) = (ap.as_mut(), ag.as_ref()) {
                let na = p.a.len();
                AdamState::update_slice(
                    &mut p.a,
                    &g.a,
                    &mut adam.m[off..off + na],
                    &mut adam.v[off..off + na],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += na;
                let nb = p.b.len();
                AdamState::update_slice(
                    &mut p.b,
                    &g.b,
                    &mut adam.m[off..off + nb],
                    &mut adam.v[off..off + nb],
                    lr,
                    weight_decay,
                    bc1,
                    bc2,
                );
                off += nb;
            }
        }
    }
}

fn save_v4_lora_file(
    path: &Path,
    cfg: &DeepSeekV4Config,
    r: usize,
    alpha: f32,
    layers: &[CsaLoraLayer],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut plan: Vec<(String, Dtype, Vec<usize>)> = Vec::new();
    let mut data: Vec<(String, Vec<f32>)> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &l.q_a),
            ("q_b_proj", &l.q_b),
            ("kv_a_proj", &l.kv_a),
            ("o_b_proj", &l.o_b),
        ] {
            if let Some(ad) = opt {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                plan.push((na.clone(), Dtype::F32, vec![ad.r, ad.in_dim]));
                plan.push((nb.clone(), Dtype::F32, vec![ad.out_dim, ad.r]));
                data.push((na, ad.a.clone()));
                data.push((nb, ad.b.clone()));
            }
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "helium-deepseek-v4-lora".into());
    meta.insert("model_type".into(), cfg.model_type.clone());
    meta.insert("r".into(), r.to_string());
    meta.insert("alpha".into(), format!("{alpha}"));
    meta.insert("num_hidden_layers".into(), cfg.num_hidden_layers.to_string());
    let mut w = StWriter::create(path, plan, &meta)?;
    for (name, vals) in &data {
        w.write_f32(name, vals)?;
    }
    w.finish()?;
    Ok(())
}

fn load_v4_lora_file(path: &Path, cfg: &DeepSeekV4Config) -> Result<DeepSeekV4Lora, String> {
    let resolved = resolve_lora_safetensors_path(path);
    let f = StFile::open(&resolved)?;
    let r: usize = f
        .metadata
        .get("r")
        .ok_or("lora: missing metadata 'r'")?
        .parse()
        .map_err(|_| "lora: bad 'r'")?;
    let alpha: f32 = f
        .metadata
        .get("alpha")
        .ok_or("lora: missing metadata 'alpha'")?
        .parse()
        .map_err(|_| "lora: bad 'alpha'")?;
    let mut rng = Rng::new(0);
    let mut set = DeepSeekV4Lora::init(cfg, r, alpha, &mut rng);
    for (li, l) in set.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{li}.self_attn");
        for (sub, opt) in [
            ("q_a_proj", &mut l.q_a),
            ("q_b_proj", &mut l.q_b),
            ("kv_a_proj", &mut l.kv_a),
            ("o_b_proj", &mut l.o_b),
        ] {
            if let Some(ad) = opt.as_mut() {
                let na = format!("{p}.{sub}.lora_A.weight");
                let nb = format!("{p}.{sub}.lora_B.weight");
                ad.a = f.read_f32(&na)?;
                ad.b = f.read_f32(&nb)?;
            }
        }
    }
    Ok(set)
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V3 Backend Runner

enum DevMlaQ {
    Lora {
        q_a: DevLinear,
        d_q_a_norm: DPtr,
        q_b: DevLinear,
        q_lora_rank: usize,
    },
    Direct {
        q_proj: DevLinear,
    },
}

enum DevV3Ffn {
    Dense(DevMlp),
    Moe {
        gate_weight: DevLinear,
        e_score_correction_bias: Option<Vec<f32>>,
        shared_experts: Option<DevMlp>,
        experts: Vec<DevMlp>,
    },
}

struct DevV3Layer {
    d_input_ln: DPtr,
    q_path: DevMlaQ,
    kv_a_proj: DevLinear,
    d_kv_a_norm: DPtr,
    kv_b_proj: DevLinear,
    o_proj: DevLinear,
    d_post_ln: DPtr,
    ffn: DevV3Ffn,
}

/// GPU-resident expanded MLA KV cache per local layer (`[cap, nh * nope]`, `[cap, rd]`, `[cap, nh * vd]`)
/// so autoregressive decode projects ONLY the 1 new token through `kv_b_proj` (O(1) instead of O(seq))
/// with zero PCIe roundtrips per decode step.
struct V3GpuKvLayer {
    d_k_nope: DPtr,
    d_k_pe: DPtr,
    d_v: DPtr,
    cap: usize,
}

struct V3GpuKvCache {
    layers: Vec<V3GpuKvLayer>,
    seq_len: usize,
    /// Fingerprint of `(adapter_id, host_prefix_hash)` to detect prefix-cache swaps cleanly.
    sync_tag: u64,
}

impl V3GpuKvCache {
    fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| V3GpuKvLayer { d_k_nope: 0, d_k_pe: 0, d_v: 0, cap: 0 })
                .collect(),
            seq_len: 0,
            sync_tag: 0,
        }
    }

    fn reset(&mut self) {
        self.seq_len = 0;
        self.sync_tag = 0;
    }

    pub(crate) fn free_all<B: Backend>(&mut self, be: &B) {
        for l in &mut self.layers {
            if l.d_k_nope != 0 { be.free(l.d_k_nope); l.d_k_nope = 0; }
            if l.d_k_pe != 0 { be.free(l.d_k_pe); l.d_k_pe = 0; }
            if l.d_v != 0 { be.free(l.d_v); l.d_v = 0; }
            l.cap = 0;
        }
        self.seq_len = 0;
        self.sync_tag = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_layer_cap<B: Backend>(
        &mut self,
        be: &B,
        local_li: usize,
        need_len: usize,
        valid_len: usize,
        nh: usize,
        nope: usize,
        rd: usize,
        vd: usize,
    ) -> BResult<(DPtr, DPtr, DPtr)> {
        let l = &mut self.layers[local_li];
        if need_len > l.cap {
            let new_cap = need_len.max(512).next_power_of_two();
            let kn_row = nh * nope * 4;
            let kp_row = rd * 4;
            let v_row = nh * vd * 4;
            let new_kn = be.alloc(new_cap * kn_row)?;
            let new_kp = if rd > 0 { be.alloc(new_cap * kp_row)? } else { 0 };
            let new_v = be.alloc(new_cap * v_row)?;
            if valid_len > 0 && l.cap > 0 {
                let copy_n = valid_len.min(l.cap);
                be.copy_d2d(new_kn, l.d_k_nope, copy_n * kn_row)?;
                if rd > 0 && l.d_k_pe != 0 {
                    be.copy_d2d(new_kp, l.d_k_pe, copy_n * kp_row)?;
                }
                be.copy_d2d(new_v, l.d_v, copy_n * v_row)?;
            }
            if l.d_k_nope != 0 { be.free(l.d_k_nope); }
            if l.d_k_pe != 0 { be.free(l.d_k_pe); }
            if l.d_v != 0 { be.free(l.d_v); }
            l.d_k_nope = new_kn;
            l.d_k_pe = new_kp;
            l.d_v = new_v;
            l.cap = new_cap;
        }
        Ok((l.d_k_nope, l.d_k_pe, l.d_v))
    }
}

fn v3_host_cache_tag(cache: &MlaKvCache, first_global_li: usize, adapter_id: u64) -> u64 {
    let mut h = adapter_id ^ 0x9e37_79b9_7f4a_7c15u64;
    if cache.seq_len == 0 {
        return h;
    }
    let buf = &cache.layers[first_global_li];
    let ed = cache.entry_dim();
    let sample_idxs = [0usize, (cache.seq_len - 1) * ed, buf.len().saturating_sub(1)];
    for idx in sample_idxs {
        if let Some(&v) = buf.get(idx) {
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(v.to_bits() as u64);
        }
    }
    h
}

fn alloc_upload_f32<B: Backend>(be: &B, data: &[f32], allocs: &mut Vec<DPtr>) -> BResult<DPtr> {
    if data.is_empty() {
        return Ok(0);
    }
    let p = be.alloc(data.len() * 4)?;
    allocs.push(p);
    upload(be, p, data)?;
    Ok(p)
}

fn load_v3_layer_hsfq<B: Backend>(
    be: &B,
    f: &StFile,
    cfg: &DeepSeekV3Config,
    li: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV3Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;
    let p = format!("model.layers.{li}");
    let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
    let d_input_ln = alloc_upload_f32(be, &input_layernorm, allocs)?;
    let q_path = if let Some(qr) = cfg.q_lora_rank {
        let q_a = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, allocs)?;
        let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
        let d_q_a_norm = alloc_upload_f32(be, &q_a_norm, allocs)?;
        let q_b = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_b_proj.weight"), nh * qk_d, qr)?, allocs)?;
        DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank: qr }
    } else {
        let q_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_proj.weight"), nh * qk_d, h)?, allocs)?;
        DevMlaQ::Direct { q_proj }
    };
    let kv_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), kv_a_out, h)?, allocs)?;
    let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
    let d_kv_a_norm = alloc_upload_f32(be, &kv_a_norm, allocs)?;
    let kv_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_b_proj.weight"), kv_b_out, cfg.kv_lora_rank)?, allocs)?;
    let o_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.o_proj.weight"), h, o_in)?, allocs)?;
    let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
    let d_post_ln = alloc_upload_f32(be, &post_attention_layernorm, allocs)?;

    let ffn = if cfg.is_moe_layer(li) {
        let gw_f32 = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
        let gate_weight = DevLinear::from_f32_dense(be, &gw_f32, cfg.n_routed_experts, h, true, allocs)?;
        let bias_name = format!("{p}.mlp.gate.e_score_correction_bias");
        let e_score_correction_bias = if f.info(&bias_name).is_some() {
            Some(f.read_f32(&bias_name)?)
        } else {
            None
        };
        let shared_experts = if cfg.n_shared_experts > 0 {
            let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
            Some(DevMlp {
                gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, allocs)?,
                up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, allocs)?,
                down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, allocs)?,
            })
        } else {
            None
        };
        let im = cfg.moe_intermediate_size;
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for ei in 0..cfg.n_routed_experts {
            experts.push(DevMlp {
                gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?, allocs)?,
                up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?, allocs)?,
                down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?, allocs)?,
            });
        }
        DevV3Ffn::Moe { gate_weight, e_score_correction_bias, shared_experts, experts }
    } else {
        let im = cfg.intermediate_size;
        DevV3Ffn::Dense(DevMlp {
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.gate_proj.weight"), im, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.up_proj.weight"), im, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.down_proj.weight"), h, im)?, allocs)?,
        })
    };

    Ok(DevV3Layer {
        d_input_ln,
        q_path,
        kv_a_proj,
        d_kv_a_norm,
        kv_b_proj,
        o_proj,
        d_post_ln,
        ffn,
    })
}

fn load_v3_layer_model<B: Backend>(
    be: &B,
    cfg: &DeepSeekV3Config,
    layer: &crate::deepseek::DeepSeekDecoderLayer,
    fmt: LinearFormat,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV3Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let kv_b_out = nh * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let o_in = nh * cfg.v_head_dim;
    let d_input_ln = alloc_upload_f32(be, &layer.input_layernorm, allocs)?;
    let q_path = match &layer.self_attn.q_path {
        MlaQProj::Lora { q_a_proj, q_a_layernorm, q_b_proj, q_lora_rank } => DevMlaQ::Lora {
            q_a: DevLinear::from_f32(be, q_a_proj, *q_lora_rank, h, fmt, allocs)?,
            d_q_a_norm: alloc_upload_f32(be, q_a_layernorm, allocs)?,
            q_b: DevLinear::from_f32(be, q_b_proj, nh * qk_d, *q_lora_rank, fmt, allocs)?,
            q_lora_rank: *q_lora_rank,
        },
        MlaQProj::Direct { q_proj } => DevMlaQ::Direct {
            q_proj: DevLinear::from_f32(be, q_proj, nh * qk_d, h, fmt, allocs)?,
        },
    };
    let d_kv_a_norm = alloc_upload_f32(be, &layer.self_attn.kv_a_layernorm, allocs)?;
    let d_post_ln = alloc_upload_f32(be, &layer.post_attention_layernorm, allocs)?;
    let ffn = match &layer.ffn {
        DeepSeekFfn::Dense(m) => DevV3Ffn::Dense(DevMlp {
            gate_proj: DevLinear::from_f32(be, &m.gate_proj, m.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &m.up_proj, m.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &m.down_proj, h, m.intermediate_size, fmt, allocs)?,
        }),
        DeepSeekFfn::Moe(moe) => {
            let shared_experts = match &moe.shared_experts {
                Some(sh) => Some(DevMlp {
                    gate_proj: DevLinear::from_f32(be, &sh.gate_proj, sh.intermediate_size, h, fmt, allocs)?,
                    up_proj: DevLinear::from_f32(be, &sh.up_proj, sh.intermediate_size, h, fmt, allocs)?,
                    down_proj: DevLinear::from_f32(be, &sh.down_proj, h, sh.intermediate_size, fmt, allocs)?,
                }),
                None => None,
            };
            let mut experts = Vec::with_capacity(moe.experts.len());
            for ex in &moe.experts {
                experts.push(DevMlp {
                    gate_proj: DevLinear::from_f32(be, &ex.gate_proj, ex.intermediate_size, h, fmt, allocs)?,
                    up_proj: DevLinear::from_f32(be, &ex.up_proj, ex.intermediate_size, h, fmt, allocs)?,
                    down_proj: DevLinear::from_f32(be, &ex.down_proj, h, ex.intermediate_size, fmt, allocs)?,
                });
            }
            let gate_weight = DevLinear::from_f32_dense(be, &moe.gate_weight, cfg.n_routed_experts, h, true, allocs)?;
            DevV3Ffn::Moe {
                gate_weight,
                e_score_correction_bias: moe.e_score_correction_bias.clone(),
                shared_experts,
                experts,
            }
        }
    };
    Ok(DevV3Layer {
        d_input_ln,
        q_path,
        kv_a_proj: DevLinear::from_f32(be, &layer.self_attn.kv_a_proj_with_mqa, kv_a_out, h, fmt, allocs)?,
        d_kv_a_norm,
        kv_b_proj: DevLinear::from_f32(be, &layer.self_attn.kv_b_proj, kv_b_out, cfg.kv_lora_rank, fmt, allocs)?,
        o_proj: DevLinear::from_f32(be, &layer.self_attn.o_proj, h, o_in, fmt, allocs)?,
        d_post_ln,
        ffn,
    })
}

fn count_v3_quantized_layers(layers: &[DevV3Layer]) -> usize {
    let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
    let mut n = 0;
    for l in layers {
        match &l.q_path {
            DevMlaQ::Lora { q_a, q_b, .. } => {
                n += usize::from(is_q(q_a)) + usize::from(is_q(q_b));
            }
            DevMlaQ::Direct { q_proj } => n += usize::from(is_q(q_proj)),
        }
        n += usize::from(is_q(&l.kv_a_proj)) + usize::from(is_q(&l.kv_b_proj)) + usize::from(is_q(&l.o_proj));
        match &l.ffn {
            DevV3Ffn::Dense(m) => {
                n += usize::from(is_q(&m.gate_proj)) + usize::from(is_q(&m.up_proj)) + usize::from(is_q(&m.down_proj));
            }
            DevV3Ffn::Moe { shared_experts, experts, .. } => {
                if let Some(sh) = shared_experts {
                    n += usize::from(is_q(&sh.gate_proj)) + usize::from(is_q(&sh.up_proj)) + usize::from(is_q(&sh.down_proj));
                }
                for ex in experts {
                    n += usize::from(is_q(&ex.gate_proj)) + usize::from(is_q(&ex.up_proj)) + usize::from(is_q(&ex.down_proj));
                }
            }
        }
    }
    n
}

struct V3Saved {
    h_in: Vec<f32>,
    h_mid: Vec<f32>,
    lse: Vec<f32>,
    ctx: Vec<f32>,
    route: Option<RouteResult>,
    tmp_qa: Vec<f32>,
    tmp_qb: Vec<f32>,
    tmp_qp: Vec<f32>,
    tmp_kva: Vec<f32>,
    tmp_kvb: Vec<f32>,
    tmp_o: Vec<f32>,
}

/// GPU-resident V3 FFN / MoE forward (`d_x [n_tok, h]` -> `d_out [n_tok, h]`).
/// Uses single-token fused `ds_axpy` accumulation for `n_tok == 1` decode and expert-grouped
/// `ds_gather_rows` + batched Tensor-Core GEMMs + `ds_scatter_add_rows` for `n_tok > 1` prefill/training.
#[allow(clippy::too_many_arguments)]
fn v3_ffn_forward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    layer: &DevV3Layer,
    d_x: DPtr,
    d_out: DPtr,
    n_tok: usize,
) -> BResult<Option<RouteResult>> {
    let h = cfg.hidden_size;
    match &layer.ffn {
        DevV3Ffn::Dense(m) => {
            let im = m.gate_proj.out_dim;
            let d_g = scratch.slot(be, 22, n_tok * im * 4)?;
            let d_u = scratch.slot(be, 23, n_tok * im * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(im) * 2)?;
            m.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, 0.0)?;
            Ok(None)
        }
        DevV3Ffn::Moe { gate_weight, e_score_correction_bias, shared_experts, experts } => {
            let e = cfg.n_routed_experts;
            let k = cfg.num_experts_per_tok;
            let logits = if gate_weight.is_device() {
                let d_logits = scratch.slot(be, 33, n_tok * e * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
                gate_weight.forward_dev(be, bf16_sc, d_x, d_logits, n_tok)?;
                download(be, d_logits, n_tok * e)?
            } else {
                let x_host: Vec<f32> = download(be, d_x, n_tok * h)?;
                gate_weight.forward(be, scratch, &x_host, n_tok)?
            };
            let route = route_group_limited(
                &logits,
                n_tok,
                e,
                k,
                cfg.n_group,
                cfg.topk_group,
                cfg.scoring_func,
                e_score_correction_bias.as_deref(),
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
            );
            let max_im = shared_experts
                .as_ref()
                .map_or(0, |s| s.gate_proj.out_dim)
                .max(experts[0].gate_proj.out_dim);

            if n_tok == 1 {
                let d_g = scratch.slot(be, 22, max_im * 4)?;
                let d_u = scratch.slot(be, 23, max_im * 4)?;
                let d_y = scratch.slot(be, 27, h * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, h.max(max_im) * 2)?;
                if let Some(sh) = shared_experts {
                    sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, 1, 0.0)?;
                } else {
                    be.memset0(d_out, h * 4)?;
                }
                for j in 0..k {
                    let eid = route.indices[j];
                    let w = route.weights[j];
                    experts[eid].forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, 1, 0.0)?;
                    be.ds_axpy(d_y, d_out, h, w)?;
                }
                return Ok(Some(route));
            }

            // Batched expert-grouped path for n_tok > 1 (prefill & training)
            let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
            for t in 0..n_tok {
                for j in 0..k {
                    buckets[route.indices[t * k + j]].push((t, route.weights[t * k + j]));
                }
            }
            let mut flat_idx: Vec<i32> = Vec::with_capacity(n_tok * k);
            let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut max_m_b = 0usize;
            for (eid, items) in buckets.iter().enumerate() {
                if items.is_empty() {
                    continue;
                }
                let start = flat_idx.len();
                max_m_b = max_m_b.max(items.len());
                for &(t, w) in items {
                    flat_idx.push(t as i32);
                    flat_w.push(w);
                }
                spans.push((eid, start, items.len()));
            }
            let total_routed = flat_idx.len();
            let work_m = n_tok.max(max_m_b);
            let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
            let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
            if let Some(sh) = shared_experts {
                sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, 0.0)?;
            } else {
                be.memset0(d_out, n_tok * h * 4)?;
            }
            if total_routed > 0 {
                let d_tok_idx = scratch.upload_slot(be, 37, &flat_idx)?;
                let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
                let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
                let d_y_pack = scratch.slot(be, 51, total_routed * h * 4)?;
                be.ds_gather_rows(d_x, d_tok_idx, 0, d_x_pack, total_routed, h)?;
                for (eid, start, m_b) in spans {
                    let off = (start * h * 4) as u64;
                    experts[eid].forward_clamped_dev(
                        be, bf16_sc, d_x_pack + off, d_g, d_u, d_y_pack + off, m_b, 0.0,
                    )?;
                }
                be.ds_scatter_add_rows(d_y_pack, d_tok_idx, d_tok_w, d_out, total_routed, h)?;
            }
            Ok(Some(route))
        }
    }
}

/// GPU-resident V3 MLA forward (`d_x [n_tok, h]` -> `d_out [n_tok, h]`).
/// When `gpu_kv` is provided, maintains an O(1)-append expanded KV cache on GPU so each decode
/// token projects ONLY `n_tok = 1` row through `kv_b_proj` with zero CPU copies.
#[allow(clippy::too_many_arguments)]
fn v3_mla_forward_infer_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layer: &DevV3Layer,
    local_li: usize,
    global_li: usize,
    d_x: DPtr,
    d_out: DPtr,
    n_tok: usize,
    start_pos: usize,
    lora: Option<&MlaLoraLayer>,
    lscale: f32,
    gpu_kv: Option<&mut V3GpuKvCache>,
    host_cache: Option<&mut MlaKvCache>,
    need_repopulate_gpu_kv: bool,
) -> BResult {
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    // 1. Q path on GPU
    let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
    match &layer.q_path {
        DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
            let qr = *q_lora_rank;
            let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
            let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
            q_a.forward_lora_dev(be, scratch, d_x, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
            be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
            q_b.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        }
        DevMlaQ::Direct { q_proj } => {
            q_proj.forward_lora_dev(be, scratch, d_x, d_q_full, n_tok, lora.and_then(|l| l.q_proj.as_ref()), lscale)?;
        }
    }
    let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, start_pos)?;
    if rd > 0 && cs_scale != 1.0 {
        be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
    }

    // 2. KV latent compression + RoPE on k_pe + RMSNorm on c_kv (100% GPU)
    let kv_out = kvr + rd;
    let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
    layer.kv_a_proj.forward_lora_dev(be, scratch, d_x, d_kv_a, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
    let d_k_pe_new = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe_new, n_tok, 1, kvr, rd, start_pos)?;
    if rd > 0 && cs_scale != 1.0 {
        be.ds_axpy(d_k_pe_new, d_k_pe_new, n_tok * rd, cs_scale - 1.0)?;
    }
    let d_c_kv_new = scratch.slot(be, 8, n_tok * kvr * 4)?;
    be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv_new, n_tok, kvr, cfg.rms_norm_eps)?;

    // 3. Expand K/V & update cache
    let total_kv = start_pos + n_tok;
    let kv_b_stride = nope + vd;
    let kvb_ad = lora.and_then(|l| l.kv_b.as_ref());

    let (d_kn_all, d_kp_all, d_v_all) = if let Some(gkv) = gpu_kv {
        // Optional host MlaKvCache sync (needed for prefix cache / forward_with_cache callers)
        if let Some(hc) = host_cache {
            if need_repopulate_gpu_kv && start_pos > 0 {
                // One-time GPU batch expansion of restored prefix [0..start_pos]
                let ed = hc.entry_dim();
                let buf = &hc.layers[global_li];
                let mut ck_pre = vec![0.0f32; start_pos * kvr];
                let mut kp_pre = vec![0.0f32; start_pos * rd];
                for s in 0..start_pos {
                    ck_pre[s * kvr..(s + 1) * kvr].copy_from_slice(&buf[s * ed..s * ed + kvr]);
                    if rd > 0 {
                        kp_pre[s * rd..(s + 1) * rd].copy_from_slice(&buf[s * ed + kvr..(s + 1) * ed]);
                    }
                }
                let (d_kn_buf, d_kp_buf, d_v_buf) =
                    gkv.ensure_layer_cap(be, local_li, total_kv, 0, nh, nope, rd, vd)?;
                let d_ck_pre = scratch.upload_slot(be, 10, &ck_pre)?;
                let d_kvb_pre = scratch.slot(be, 9, start_pos * nh * kv_b_stride * 4)?;
                layer.kv_b_proj.forward_lora_dev(be, scratch, d_ck_pre, d_kvb_pre, start_pos, kvb_ad, lscale)?;
                be.ds_rope_interleaved_split(d_kvb_pre, 0, d_kn_buf, d_v_buf, start_pos, nh, nope, vd, 0)?;
                if rd > 0 {
                    upload(be, d_kp_buf, &kp_pre)?;
                }
            }
            // Append only the n_tok new compressed rows to host MlaKvCache
            let c_new_h: Vec<f32> = download(be, d_c_kv_new, n_tok * kvr)?;
            let kp_new_h: Vec<f32> = if rd > 0 { download(be, d_k_pe_new, n_tok * rd)? } else { Vec::new() };
            let ed = hc.entry_dim();
            let mut packed = vec![0.0f32; n_tok * ed];
            for t in 0..n_tok {
                packed[t * ed..t * ed + kvr].copy_from_slice(&c_new_h[t * kvr..(t + 1) * kvr]);
                if rd > 0 {
                    packed[t * ed + kvr..(t + 1) * ed].copy_from_slice(&kp_new_h[t * rd..(t + 1) * rd]);
                }
            }
            hc.append(global_li, &packed);
        }
        let valid_before = if need_repopulate_gpu_kv { start_pos } else { gkv.seq_len.min(start_pos) };
        let (d_kn_buf, d_kp_buf, d_v_buf) =
            gkv.ensure_layer_cap(be, local_li, total_kv, valid_before, nh, nope, rd, vd)?;
        // Project ONLY the n_tok new tokens through kv_b_proj and write directly into GPU KV cache at offset start_pos!
        let d_kvb_new = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv_new, d_kvb_new, n_tok, kvb_ad, lscale)?;
        let kn_dst = d_kn_buf + (start_pos * nh * nope * 4) as u64;
        let v_dst = d_v_buf + (start_pos * nh * vd * 4) as u64;
        be.ds_rope_interleaved_split(d_kvb_new, 0, kn_dst, v_dst, n_tok, nh, nope, vd, 0)?;
        if rd > 0 {
            let kp_dst = d_kp_buf + (start_pos * rd * 4) as u64;
            be.copy_d2d(kp_dst, d_k_pe_new, n_tok * rd * 4)?;
        }
        (d_kn_buf, d_kp_buf, d_v_buf)
    } else {
        // Non-cached full forward pass (n_tok == total_kv, start_pos == 0)
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv_new, d_kv_b, n_tok, kvb_ad, lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;
        (d_kn, d_k_pe_new, d_v)
    };

    // 4. Causal attention + output projection (100% GPU)
    let d_ctx = scratch.slot(be, 12, n_tok * nh * vd * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn_all, d_kp_all, d_v_all, 0, 0, d_ctx, 0,
        n_tok, total_kv, start_pos, nh, nh, nope, rd, vd, 0, attn_scale,
    )?;
    layer.o_proj.forward_lora_dev(be, scratch, d_ctx, d_out, n_tok, lora.and_then(|l| l.o_proj.as_ref()), lscale)
}

/// Run a contiguous slice of V3 layers 100% GPU-resident (`d_hidden` stays in slot `70` across all layers).
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_infer_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    global_start: usize,
    hidden_in: &[f32],
    n_tok: usize,
    start_pos: usize,
    lora: Option<&[MlaLoraLayer]>,
    lscale: f32,
    mut gpu_kv: Option<&mut V3GpuKvCache>,
    mut host_cache: Option<&mut MlaKvCache>,
    need_repopulate_gpu_kv: bool,
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;

    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = global_start + local_i;
        let lora_l = lora.map(|s| &s[local_i]);
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        v3_mla_forward_infer_dev(
            be,
            scratch,
            cfg,
            d_inv_freq,
            layer,
            local_i,
            global_li,
            d_x_norm,
            d_sub_out,
            n_tok,
            start_pos,
            lora_l,
            lscale,
            gpu_kv.as_deref_mut(),
            host_cache.as_deref_mut(),
            need_repopulate_gpu_kv,
        )?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        v3_ffn_forward_dev(be, scratch, cfg, layer, d_x_norm, d_sub_out, n_tok)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;
    }
    if let Some(gkv) = gpu_kv {
        gkv.seq_len = start_pos + n_tok;
    }
    Ok(d_hidden)
}

/// GPU-resident final RMSNorm + `lm_head` projection (`last_only` computes only the final row).
#[allow(clippy::too_many_arguments)]
fn v3_head_forward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_hidden: DPtr,
    d_norm: DPtr,
    d_lm_head: &DevLinear,
    n_tok: usize,
    last_only: bool,
    h: usize,
    vocab: usize,
    eps: f32,
) -> BResult<Vec<f32>> {
    let (d_in, m_out) = if last_only {
        (d_hidden + ((n_tok - 1) * h * 4) as u64, 1usize)
    } else {
        (d_hidden, n_tok)
    };
    let d_x_norm = scratch.slot(be, 71, m_out * h * 4)?;
    be.rmsnorm_fwd(d_in, d_norm, d_x_norm, m_out, h, eps)?;
    if d_lm_head.is_device() {
        let d_logits = scratch.slot(be, 55, m_out * vocab * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, m_out * h.max(vocab) * 2)?;
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm, d_logits, m_out)?;
        download(be, d_logits, m_out * vocab)
    } else {
        let x_norm: Vec<f32> = download(be, d_x_norm, m_out * h)?;
        d_lm_head.forward(be, scratch, &x_norm, m_out)
    }
}

/// Chunked GPU-resident `lm_head` + `ce_rows` returning only per-token target log-probabilities
/// (`[targets.len()]`, `4 B/tok`) without downloading `[n_tok, vocab]` logits to CPU.
#[allow(clippy::too_many_arguments)]
fn head_logprobs_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    n_tok: usize,
    h: usize,
    vocab: usize,
) -> BResult<Vec<f32>> {
    let m_tg = targets.len().min(n_tok);
    if m_tg == 0 {
        return Ok(vec![0.0f32; targets.len()]);
    }
    let chunk_rows = (64 * 1024 * 1024 / vocab.max(1)).clamp(1, m_tg);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..m_tg])?;
    let d_logp = scratch.slot(be, 97, m_tg * 4)?;
    for c0 in (0..m_tg).step_by(chunk_rows) {
        let m = (m_tg - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
        be.ce_rows(
            d_logits,
            d_targets + (c0 * 4) as u64,
            0,
            0,
            d_logp + (c0 * 4) as u64,
            m,
            vocab,
            false,
        )?;
    }
    let mut lp: Vec<f32> = download(be, d_logp, m_tg)?;
    lp.resize(targets.len(), 0.0);
    Ok(lp)
}

/// Chunked GPU-resident `lm_head` forward + in-place `ce_rows` gradient + `lm_head` backward.
/// Computes `d_dh_final = dlogits @ W_lm_head` directly on GPU (bounded to <= 256 MiB logits scratch)
/// and returns per-token target `logp` (`[n_tok]`).
/// Sign convention matches `be.ce_rows`: `dlogits[r, j] = weights[r] * (1_{j==t} - softmax(logits)[r, j])`.
#[allow(clippy::too_many_arguments)]
fn head_weighted_ce_bwd_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    d_x_norm: DPtr,
    d_lm_head: &DevLinear,
    targets: &[i32],
    weights: &[f32],
    n_tok: usize,
    h: usize,
    vocab: usize,
    d_dh_final: DPtr,
) -> BResult<Vec<f32>> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let chunk_rows = (64 * 1024 * 1024 / vocab.max(1)).clamp(1, n_tok);
    let d_logits = scratch.slot(be, 55, chunk_rows * vocab * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, chunk_rows * h.max(vocab) * 2)?;
    let d_targets = scratch.upload_slot(be, 95, &targets[..n_tok])?;
    let d_weights = scratch.upload_slot(be, 96, &weights[..n_tok])?;
    let d_logp = scratch.slot(be, 97, n_tok * 4)?;
    for c0 in (0..n_tok).step_by(chunk_rows) {
        let m = (n_tok - c0).min(chunk_rows);
        d_lm_head.forward_dev(be, bf16_sc, d_x_norm + (c0 * h * 4) as u64, d_logits, m)?;
        be.ce_rows(
            d_logits,
            d_targets + (c0 * 4) as u64,
            d_weights + (c0 * 4) as u64,
            0,
            d_logp + (c0 * 4) as u64,
            m,
            vocab,
            true,
        )?;
        d_lm_head.backward_dx_dev(
            be,
            bf16_sc,
            d_logits,
            d_dh_final + (c0 * h * 4) as u64,
            m,
            false,
        )?;
    }
    download(be, d_logp, n_tok)
}

/// GPU-resident V3 training forward pass across a contiguous slice of layers.
/// Saves only compact `V3Saved` (`h_in`, `h_mid`, `lse`, `ctx`, `route`, tiny `[n_tok, r]` LoRA intermediates)
/// and recomputes Q/K/V/norm intermediates on GPU during backward to slash PCIe traffic.
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    hidden_in: &[f32],
    n_tok: usize,
    lora: Option<&[MlaLoraLayer]>,
    lscale: f32,
) -> BResult<(DPtr, Vec<V3Saved>)> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let kv_b_stride = nope + vd;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    let d_hidden = scratch.upload_slot(be, 70, &hidden_in[..n_tok * h])?;
    let d_x_norm = scratch.slot(be, 71, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 72, n_tok * h * 4)?;
    let mut saved = Vec::with_capacity(layers.len());

    for (local_i, layer) in layers.iter().enumerate() {
        let lora_l = lora.map(|s| &s[local_i]);
        let h_in: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        be.rmsnorm_fwd(d_hidden, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;

        // 1. Q path + save tiny LoRA tmp
        let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
        let (tmp_qa, tmp_qb, tmp_qp) = match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                let tqa = q_a.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_lat, n_tok, lora_l.and_then(|l| l.q_a.as_ref()), lscale)?;
                be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
                let tqb = q_b.forward_lora_dev_tmp(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_b.as_ref()), lscale)?;
                (tqa, tqb, Vec::new())
            }
            DevMlaQ::Direct { q_proj } => {
                let tqp = q_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_proj.as_ref()), lscale)?;
                (Vec::new(), Vec::new(), tqp)
            }
        };
        let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
        }

        // 2. KV path
        let kv_out = kvr + rd;
        let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
        let tmp_kva = layer.kv_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_kv_a, n_tok, lora_l.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
        let d_k_pe = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe, n_tok, 1, kvr, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_k_pe, d_k_pe, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_c_kv = scratch.slot(be, 8, n_tok * kvr * 4)?;
        be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv, n_tok, kvr, cfg.rms_norm_eps)?;
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        let tmp_kvb = layer.kv_b_proj.forward_lora_dev_tmp(be, scratch, d_c_kv, d_kv_b, n_tok, lora_l.and_then(|l| l.kv_b.as_ref()), lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;

        // 3. Causal attention + o_proj
        let d_ctx = scratch.slot(be, 12, n_tok * nh * vd * 4)?;
        let d_lse = scratch.slot(be, 13, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_k_pe, d_v, 0, 0, d_ctx, d_lse,
            n_tok, n_tok, 0, nh, nh, nope, rd, vd, 0, attn_scale,
        )?;
        let ctx: Vec<f32> = download(be, d_ctx, n_tok * nh * vd)?;
        let lse: Vec<f32> = download(be, d_lse, n_tok * nh)?;
        let tmp_o = layer.o_proj.forward_lora_dev_tmp(be, scratch, d_ctx, d_sub_out, n_tok, lora_l.and_then(|l| l.o_proj.as_ref()), lscale)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        // 4. FFN / MoE on GPU
        let h_mid: Vec<f32> = download(be, d_hidden, n_tok * h)?;
        be.rmsnorm_fwd(d_hidden, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
        let route = v3_ffn_forward_dev(be, scratch, cfg, layer, d_x_norm, d_sub_out, n_tok)?;
        be.ds_axpy(d_sub_out, d_hidden, n_tok * h, 1.0)?;

        saved.push(V3Saved { h_in, h_mid, lse, ctx, route, tmp_qa, tmp_qb, tmp_qp, tmp_kva, tmp_kvb, tmp_o });
    }
    Ok((d_hidden, saved))
}

/// GPU-resident V3 training backward pass across a contiguous slice of layers (`d_dh` stays on GPU in slot `70`).
#[allow(clippy::too_many_arguments)]
fn v3_run_layers_backward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV3Config,
    d_inv_freq: DPtr,
    layers: &[DevV3Layer],
    saved: &[V3Saved],
    d_dh: DPtr,
    n_tok: usize,
    lora: Option<&[MlaLoraLayer]>,
    mut grads: Option<&mut [MlaLoraLayer]>,
    lscale: f32,
) -> BResult<DPtr> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nope = cfg.qk_nope_head_dim;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qk_d = nope + rd;
    let kvr = cfg.kv_lora_rank;
    let kv_b_stride = nope + vd;
    let cs_scale = cfg.rope_cos_sin_scale();
    let attn_scale = cfg.attn_scale();

    for local_i in (0..layers.len()).rev() {
        let layer = &layers[local_i];
        let s = &saved[local_i];
        let lora_l = lora.map(|sl| &sl[local_i]);
        let mut grad_l = grads.as_deref_mut().map(|g| &mut g[local_i]);

        // 1. FFN / MoE backward on GPU (batched expert-grouped!)
        let d_h_mid = scratch.upload_slot(be, 73, &s.h_mid)?;
        let d_x_norm2 = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_h_mid, layer.d_post_ln, d_x_norm2, n_tok, h, cfg.rms_norm_eps)?;
        let d_dx_norm2 = scratch.slot(be, 34, n_tok * h * 4)?;

        match &layer.ffn {
            DevV3Ffn::Dense(mlp) => {
                let im = mlp.gate_proj.out_dim;
                let d_g = scratch.slot(be, 22, n_tok * im * 4)?;
                let d_u = scratch.slot(be, 23, n_tok * im * 4)?;
                let d_act = scratch.slot(be, 24, n_tok * im * 4)?;
                let d_dg = scratch.slot(be, 25, n_tok * im * 4)?;
                let d_du = scratch.slot(be, 26, n_tok * im * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(im) * 2)?;
                mlp.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dh, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, 0.0, false)?;
            }
            DevV3Ffn::Moe { gate_weight, shared_experts, experts, .. } => {
                let route = s.route.as_ref().unwrap();
                let e = cfg.n_routed_experts;
                let k = cfg.num_experts_per_tok;
                let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
                for t in 0..n_tok {
                    for j in 0..k {
                        buckets[route.indices[t * k + j]].push((t, j, route.weights[t * k + j]));
                    }
                }
                let mut flat_tok: Vec<i32> = Vec::with_capacity(n_tok * k);
                let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
                let mut flat_slot: Vec<usize> = Vec::with_capacity(n_tok * k);
                let mut spans: Vec<(usize, usize, usize)> = Vec::new();
                let mut max_m_b = 0usize;
                for (eid, items) in buckets.iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let start = flat_tok.len();
                    max_m_b = max_m_b.max(items.len());
                    for &(t, j, w) in items {
                        flat_tok.push(t as i32);
                        flat_w.push(w);
                        flat_slot.push(t * k + j);
                    }
                    spans.push((eid, start, items.len()));
                }
                let total_routed = flat_tok.len();
                let max_im = shared_experts.as_ref().map_or(0, |sh| sh.gate_proj.out_dim).max(experts[0].gate_proj.out_dim);
                let work_m = n_tok.max(max_m_b);
                let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
                let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
                let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
                let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
                let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
                let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
                if let Some(sh) = shared_experts {
                    sh.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dh, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, 0.0, false)?;
                } else {
                    be.memset0(d_dx_norm2, n_tok * h * 4)?;
                }
                let mut dw_all = vec![0.0f32; n_tok * k];
                if total_routed > 0 {
                    let d_tok_idx = scratch.upload_slot(be, 37, &flat_tok)?;
                    let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
                    let d_dw = scratch.slot(be, 39, total_routed * 4)?;
                    let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
                    let d_sd_pack = scratch.slot(be, 51, total_routed * h * 4)?;
                    let d_y_tmp = scratch.slot(be, 27, max_m_b * h * 4)?;
                    let d_dx_tmp = scratch.slot(be, 28, max_m_b * h * 4)?;
                    be.ds_gather_rows(d_x_norm2, d_tok_idx, 0, d_x_pack, total_routed, h)?;
                    be.ds_gather_rows(d_dh, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
                    for (eid, start, m_b) in spans {
                        let row_off = (start * h * 4) as u64;
                        let idx_off = (start * 4) as u64;
                        experts[eid].forward_and_backward_clamped_dev(
                            be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                            d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, 0.0,
                        )?;
                        be.ds_row_dot_gather(d_dh, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
                        be.ds_scatter_add_rows(d_dx_tmp, d_tok_idx + idx_off, 0, d_dx_norm2, m_b, h)?;
                    }
                    let dw_flat: Vec<f32> = download(be, d_dw, total_routed)?;
                    for (i, &slot) in flat_slot.iter().enumerate() {
                        dw_all[slot] = dw_flat[i];
                    }
                }
                let mut dgate_l = vec![0.0f32; n_tok * e];
                let mut dsc = vec![0.0f32; k];
                for t in 0..n_tok {
                    let dw = &dw_all[t * k..(t + 1) * k];
                    let sc_row = &route.scores[t * e..(t + 1) * e];
                    if cfg.norm_topk_prob && k > 1 {
                        let sum_s: f32 = (0..k).map(|j| sc_row[route.indices[t * k + j]]).sum();
                        let denom = sum_s + 1e-20;
                        let dot_ws: f32 = (0..k)
                            .map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[route.indices[t * k + j]] / denom))
                            .sum();
                        for j in 0..k {
                            dsc[j] = (dw[j] * cfg.routed_scaling_factor - dot_ws) / denom;
                        }
                    } else {
                        for j in 0..k {
                            dsc[j] = dw[j] * cfg.routed_scaling_factor;
                        }
                    }
                    let dl = &mut dgate_l[t * e..(t + 1) * e];
                    match cfg.scoring_func {
                        ScoringFunc::Sigmoid => {
                            for j in 0..k {
                                let eid = route.indices[t * k + j];
                                let sv = sc_row[eid];
                                dl[eid] += dsc[j] * sv * (1.0 - sv);
                            }
                        }
                        ScoringFunc::Softmax => {
                            let dot_p: f32 = (0..k).map(|j| sc_row[route.indices[t * k + j]] * dsc[j]).sum();
                            for j in 0..k {
                                let eid = route.indices[t * k + j];
                                dl[eid] += sc_row[eid] * dsc[j];
                            }
                            for eid in 0..e {
                                dl[eid] -= sc_row[eid] * dot_p;
                            }
                        }
                    }
                }
                if gate_weight.is_device() {
                    let d_dgl = scratch.upload_slot(be, 33, &dgate_l)?;
                    let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
                    gate_weight.backward_dx_dev(be, bf16_sc, d_dgl, d_dx_norm2, n_tok, true)?;
                } else {
                    let mut dx_gate = vec![0.0f32; n_tok * h];
                    gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx_gate)?;
                    let d_dxg = scratch.upload_slot(be, 33, &dx_gate)?;
                    be.ds_axpy(d_dxg, d_dx_norm2, n_tok * h, 1.0)?;
                }
            }
        }
        // Residual + post_attention_layernorm backward: d_dh += rmsnorm_bwd(h_mid, post_ln, dx_norm2)
        be.rmsnorm_bwd(d_h_mid, layer.d_post_ln, d_dx_norm2, d_dh, n_tok, h, cfg.rms_norm_eps, true)?;

        // 2. o_proj backward on GPU
        let d_ctx = scratch.upload_slot(be, 12, &s.ctx)?;
        let d_dctx = scratch.slot(be, 14, n_tok * nh * vd * 4)?;
        layer.o_proj.backward_lora_dev(
            be, scratch, d_ctx, d_dh, d_dctx, n_tok, &s.tmp_o,
            lora_l.and_then(|l| l.o_proj.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.o_proj.as_mut()),
            lscale, false,
        )?;

        // 3. Recompute MLA Q/K/V intermediates on GPU from h_in (eliminating large PCIe transfers!)
        let d_h_in = scratch.upload_slot(be, 73, &s.h_in)?;
        let d_x_norm1 = scratch.slot(be, 71, n_tok * h * 4)?;
        be.rmsnorm_fwd(d_h_in, layer.d_input_ln, d_x_norm1, n_tok, h, cfg.rms_norm_eps)?;

        let d_q_full = scratch.slot(be, 2, n_tok * nh * qk_d * 4)?;
        match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                q_a.forward_lora_dev(be, scratch, d_x_norm1, d_q_lat, n_tok, lora_l.and_then(|l| l.q_a.as_ref()), lscale)?;
                be.rmsnorm_fwd(d_q_lat, *d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
                q_b.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_full, n_tok, lora_l.and_then(|l| l.q_b.as_ref()), lscale)?;
            }
            DevMlaQ::Direct { q_proj } => {
                q_proj.forward_lora_dev(be, scratch, d_x_norm1, d_q_full, n_tok, lora_l.and_then(|l| l.q_proj.as_ref()), lscale)?;
            }
        }
        let d_qn = scratch.slot(be, 3, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 4, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_full, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_qr, d_qr, n_tok * nh * rd, cs_scale - 1.0)?;
        }

        let kv_out = kvr + rd;
        let d_kv_a = scratch.slot(be, 5, n_tok * kv_out * 4)?;
        layer.kv_a_proj.forward_lora_dev(be, scratch, d_x_norm1, d_kv_a, n_tok, lora_l.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let d_c_kv_raw = scratch.slot(be, 6, n_tok * kvr * 4)?;
        let d_k_pe = if rd > 0 { scratch.slot(be, 7, n_tok * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_a, d_inv_freq, d_c_kv_raw, d_k_pe, n_tok, 1, kvr, rd, 0)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_k_pe, d_k_pe, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_c_kv = scratch.slot(be, 8, n_tok * kvr * 4)?;
        be.rmsnorm_fwd(d_c_kv_raw, layer.d_kv_a_norm, d_c_kv, n_tok, kvr, cfg.rms_norm_eps)?;
        let d_kv_b = scratch.slot(be, 9, n_tok * nh * kv_b_stride * 4)?;
        layer.kv_b_proj.forward_lora_dev(be, scratch, d_c_kv, d_kv_b, n_tok, lora_l.and_then(|l| l.kv_b.as_ref()), lscale)?;
        let d_kn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_v = scratch.slot(be, 11, n_tok * nh * vd * 4)?;
        be.ds_rope_interleaved_split(d_kv_b, 0, d_kn, d_v, n_tok, nh, nope, vd, 0)?;

        // 4. Attention backward on GPU
        let d_lse = scratch.upload_slot(be, 13, &s.lse)?;
        let d_dqn = scratch.slot(be, 15, n_tok * nh * nope * 4)?;
        let d_dqr = if rd > 0 { scratch.slot(be, 16, n_tok * nh * rd * 4)? } else { 0 };
        let d_dkn = scratch.slot(be, 17, n_tok * nh * nope * 4)?;
        let d_dkp = if rd > 0 { scratch.slot(be, 18, n_tok * rd * 4)? } else { 0 };
        let d_dv = scratch.slot(be, 19, n_tok * nh * vd * 4)?;
        be.memset0(d_dkn, n_tok * nh * nope * 4)?;
        if rd > 0 {
            be.memset0(d_dkp, n_tok * rd * 4)?;
        }
        be.memset0(d_dv, n_tok * nh * vd * 4)?;
        be.ds_csa_attn_bwd(
            d_qn, d_qr, d_kn, d_k_pe, d_v, d_ctx, d_lse, d_dctx, 0, 0,
            d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
            n_tok, n_tok, 0, nh, nh, nope, rd, vd, 0, attn_scale,
        )?;

        // 5. Pack [dk_nope, dv] -> dkv_b -> kv_b backward -> kv_a_norm bwd -> pack [dc_kv_raw, inv_rope(dk_pe)] -> kv_a backward
        let d_dkv_b = scratch.slot(be, 20, n_tok * nh * kv_b_stride * 4)?;
        be.ds_rope_interleaved_merge(d_dkn, d_dv, 0, d_dkv_b, n_tok, nh, nope, vd, 0, false, false)?;
        let d_dc_kv = scratch.slot(be, 21, n_tok * kvr * 4)?;
        layer.kv_b_proj.backward_lora_dev(
            be, scratch, d_c_kv, d_dkv_b, d_dc_kv, n_tok, &s.tmp_kvb,
            lora_l.and_then(|l| l.kv_b.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.kv_b.as_mut()),
            lscale, false,
        )?;
        let d_dc_kv_raw = scratch.slot(be, 17, n_tok * kvr * 4)?;
        be.rmsnorm_bwd(d_c_kv_raw, layer.d_kv_a_norm, d_dc_kv, d_dc_kv_raw, n_tok, kvr, cfg.rms_norm_eps, false)?;
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_dkp, d_dkp, n_tok * rd, cs_scale - 1.0)?;
        }
        let d_dkv_a = scratch.slot(be, 20, n_tok * kv_out * 4)?;
        be.ds_rope_interleaved_merge(d_dc_kv_raw, d_dkp, d_inv_freq, d_dkv_a, n_tok, 1, kvr, rd, 0, true, false)?;
        let d_dx_norm1 = scratch.slot(be, 29, n_tok * h * 4)?;
        layer.kv_a_proj.backward_lora_dev(
            be, scratch, d_x_norm1, d_dkv_a, d_dx_norm1, n_tok, &s.tmp_kva,
            lora_l.and_then(|l| l.kv_a.as_ref()),
            grad_l.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
            lscale, false,
        )?;

        // 6. Pack [dq_nope, inv_rope(dq_rope)] -> dq_full -> Q path backward (accumulating into d_dx_norm1)
        if rd > 0 && cs_scale != 1.0 {
            be.ds_axpy(d_dqr, d_dqr, n_tok * nh * rd, cs_scale - 1.0)?;
        }
        let d_dq_full = scratch.slot(be, 20, n_tok * nh * qk_d * 4)?;
        be.ds_rope_interleaved_merge(d_dqn, d_dqr, d_inv_freq, d_dq_full, n_tok, nh, nope, rd, 0, true, false)?;
        match &layer.q_path {
            DevMlaQ::Lora { q_a, d_q_a_norm, q_b, q_lora_rank, .. } => {
                let qr = *q_lora_rank;
                let d_q_lat = scratch.slot(be, 0, n_tok * qr * 4)?;
                let d_q_lat_norm = scratch.slot(be, 1, n_tok * qr * 4)?;
                let d_dq_lat_norm = scratch.slot(be, 21, n_tok * qr * 4)?;
                q_b.backward_lora_dev(
                    be, scratch, d_q_lat_norm, d_dq_full, d_dq_lat_norm, n_tok, &s.tmp_qb,
                    lora_l.and_then(|l| l.q_b.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_b.as_mut()),
                    lscale, false,
                )?;
                let d_dq_lat = scratch.slot(be, 17, n_tok * qr * 4)?;
                be.rmsnorm_bwd(d_q_lat, *d_q_a_norm, d_dq_lat_norm, d_dq_lat, n_tok, qr, cfg.rms_norm_eps, false)?;
                q_a.backward_lora_dev(
                    be, scratch, d_x_norm1, d_dq_lat, d_dx_norm1, n_tok, &s.tmp_qa,
                    lora_l.and_then(|l| l.q_a.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_a.as_mut()),
                    lscale, true,
                )?;
            }
            DevMlaQ::Direct { q_proj } => {
                q_proj.backward_lora_dev(
                    be, scratch, d_x_norm1, d_dq_full, d_dx_norm1, n_tok, &s.tmp_qp,
                    lora_l.and_then(|l| l.q_proj.as_ref()),
                    grad_l.as_deref_mut().and_then(|g| g.q_proj.as_mut()),
                    lscale, true,
                )?;
            }
        }

        // 7. Residual + input_layernorm backward: d_dh += rmsnorm_bwd(h_in, input_ln, dx_norm1)
        be.rmsnorm_bwd(d_h_in, layer.d_input_ln, d_dx_norm1, d_dh, n_tok, h, cfg.rms_norm_eps, true)?;
    }
    Ok(d_dh)
}

/// Quantized DeepSeek-V3 / V2 / GLM / Kimi runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
pub struct DeepSeekV3BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV3Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV3Layer>,
    d_norm: DPtr,
    d_lm_head: DevLinear,
    d_rope_inv_freq: DPtr,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: V3GpuKvCache,
    pub lora: Option<DeepSeekLoraSet>,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekLoraSet>,
    adam: Option<AdamState>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> Drop for DeepSeekV3BackendRunner<B> {
    fn drop(&mut self) {
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> DeepSeekV3BackendRunner<B> {
    /// Load a DeepSeek-V3/V2/GLM/Kimi `.hsfq` file onto `be` (device 0).
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V3_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V3 hsfq file", path.display()));
        }
        let cfg = DeepSeekV3Config::from_json(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head_f32 = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let mut allocs = Vec::new();
        let d_norm = alloc_upload_f32(&be, &norm, &mut allocs)?;
        let d_lm_head = DevLinear::from_f32_dense(&be, &lm_head_f32, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            layers.push(load_v3_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
        }

        let rope_inv_freq = cfg.rope_inv_freq();
        let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
        let n_layers = cfg.num_hidden_layers;
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            d_norm,
            d_lm_head,
            d_rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: V3GpuKvCache::new(n_layers),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Load a DeepSeek-V3/V2/GLM/Kimi HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = DeepSeekV3Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let mut allocs = Vec::new();
        let d_norm = alloc_upload_f32(&be, &model.norm, &mut allocs)?;
        let d_lm_head = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in &model.layers {
            layers.push(load_v3_layer_model(&be, &cfg, layer, fmt, &mut allocs)?);
        }
        let rope_inv_freq = cfg.rope_inv_freq();
        let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
        let n_layers = cfg.num_hidden_layers;
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            layers,
            d_norm,
            d_lm_head,
            d_rope_inv_freq,
            allocs,
            scratch: DevScratch::new(),
            gpu_kv: V3GpuKvCache::new(n_layers),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        count_v3_quantized_layers(&self.layers)
    }

    /// Initialize QLoRA adapters + AdamW optimizer state.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekLoraSet::init(&self.cfg, r, alpha, &mut rng);
        let total = v3_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
        self.gpu_kv.reset();
    }

    /// Temporarily enable or disable LoRA adapters (e.g. for frozen base reference logprobs).
    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            self.gpu_kv.reset();
        }
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory (`None` or `Some("base")` disables LoRA with `adapter_id = 0`).
    /// Preserves prefix KV-cache entries across adapters via `adapter_id` tagging.
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                if self.lora_enabled || self.lora_registry.active_id() != 0 {
                    self.gpu_kv.reset();
                }
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V3 LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora.is_some() {
                    return Ok(id);
                }
                let cloned = adapter.clone();
                self.lora = Some(cloned);
                self.lora_enabled = true;
                self.lora_registry.set_active(id, Some(n.to_string()));
                self.gpu_kv.reset();
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        self.gpu_kv.reset();
    }

    /// Save LoRA adapters to a safetensors file.
    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let lora = self.lora.as_ref().ok_or("save_lora: LoRA not initialized")?;
        save_v3_lora_file(path, &self.cfg, lora.r, lora.alpha, &lora.layers)
    }

    /// Load LoRA adapters from a safetensors file and reset AdamW state.
    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        let total = v3_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
        self.gpu_kv.reset();
        Ok(())
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            out[t * h..(t + 1) * h].copy_from_slice(&self.embed_tokens[id * h..(id + 1) * h]);
        }
        out
    }

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
        )?;
        v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
        )
    }

    /// Mean-pooled, L2-normalized final hidden states before `lm_head` (`[hidden_size]`).
    pub fn forward_hidden_pooled(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("deepseek_v3 forward_hidden_pooled: empty tokens".into());
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let mut scratch = DevScratch::new();
        let x_norm_res: BResult<Vec<f32>> = (|| {
            let d_hidden = v3_run_layers_infer_dev(
                &self.be, &mut scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            let d_x_norm = scratch.slot(&self.be, 71, n_tok * h * 4)?;
            self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
            download(&self.be, d_x_norm, n_tok * h)
        })();
        scratch.free_all(&self.be);
        let x_norm = x_norm_res?;
        Ok(mean_pool_l2_normalize(&x_norm, n_tok, h))
    }

    /// Forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if !self.d_lm_head.is_device() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
        )?;
        let d_x_norm = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
        self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
        head_logprobs_dev(&self.be, &mut self.scratch, d_x_norm, &self.d_lm_head, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental quantized forward pass with compressed `MlaKvCache` + O(1) GPU KV cache.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut MlaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut MlaKvCache>,
        gpu_only_start_pos: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let hidden = self.embed(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let adapter_id = self.active_adapter_id();
        let (start_pos, need_repopulate) = match cache.as_deref() {
            Some(c) => {
                let tag = v3_host_cache_tag(c, 0, adapter_id);
                let repop = c.seq_len > 0 && (self.gpu_kv.seq_len != c.seq_len || self.gpu_kv.sync_tag != tag);
                if c.seq_len == 0 {
                    self.gpu_kv.reset();
                }
                (c.seq_len, repop)
            }
            None => {
                if gpu_only_start_pos == 0 {
                    self.gpu_kv.reset();
                }
                (gpu_only_start_pos, false)
            }
        };
        let d_hidden = v3_run_layers_infer_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers, 0,
            &hidden, n_tok, start_pos, lora_sl, lscale, Some(&mut self.gpu_kv), cache.as_deref_mut(), need_repopulate,
        )?;
        if let Some(c) = cache {
            c.advance(n_tok);
            self.gpu_kv.sync_tag = v3_host_cache_tag(c, 0, adapter_id);
        } else {
            self.gpu_kv.sync_tag = adapter_id ^ 0x517c_c1b7_2722_0a95u64;
        }
        v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
        )
    }

    /// Autoregressive quantized generation with optional logits processor (e.g. JSON schema constraint).
    /// Runs 100% GPU-resident with O(1) GPU KV cache and single-row `lm_head` projection.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v3 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = 0usize;
        let mut logits = self.forward_with_cache_inner(prompt, None, pos, true)?;
        pos += prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(&mut logits);
            }
            let next = helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    /// Autoregressive quantized generation with LRU prefix KV-cache reuse: restores the longest
    /// matching cached `MlaKvCache` prefix and only prefills new suffix tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v3 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V3(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = MlaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V3(cache.clone()),
            prompt_last_logits,
        );

        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], Some(&mut cache), 0, true)?;
            }
        }
        if cache.seq_len > prompt.len() {
            let extra = cache.seq_len - prompt.len();
            let mut full_tokens = Vec::with_capacity(cache.seq_len);
            full_tokens.extend_from_slice(prompt);
            full_tokens.extend_from_slice(&generated[..extra]);
            let end_last_logits = logits[logits.len() - v..].to_vec();
            self.prefix_cache.insert_for(
                adapter_id,
                full_tokens,
                DeepSeekPrefixState::V3(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    fn forward_train(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<V3Saved>)> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let hidden_in = self.embed(tokens);
        let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
        let (d_hidden, saved) = v3_run_layers_train_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
            &hidden_in, n_tok, lora_sl, lscale,
        )?;
        let hidden_out: Vec<f32> = download(&self.be, d_hidden, n_tok * h)?;
        let logits = v3_head_forward_dev(
            &self.be, &mut self.scratch, d_hidden, self.d_norm, &self.d_lm_head,
            n_tok, false, h, v, self.cfg.rms_norm_eps,
        )?;
        Ok((logits, hidden_out, saved))
    }

    fn backward_from_dlogits(
        &mut self,
        hidden: &[f32],
        saved: &[V3Saved],
        dlogits: &[f32],
        n_tok: usize,
        grads: &mut [MlaLoraLayer],
    ) -> BResult {
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();

        let d_dlogits = self.scratch.upload_slot(&self.be, 55, &dlogits[..n_tok * v])?;
        let d_dh_final = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
        let bf16_sc = self.scratch.ensure_bf16(&self.be, n_tok * h.max(v) * 2)?;
        self.d_lm_head.backward_dx_dev(&self.be, bf16_sc, d_dlogits, d_dh_final, n_tok, false)?;
        let d_hidden = self.scratch.upload_slot(&self.be, 73, &hidden[..n_tok * h])?;
        let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
        self.be.rmsnorm_bwd(d_hidden, self.d_norm, d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;

        let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
        v3_run_layers_backward_train_dev(
            &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
            saved, d_dh, n_tok, lora_sl, Some(grads), lscale,
        )?;
        Ok(())
    }

    /// Run one QLoRA SFT step (forward + quantized backward through `nf4_bwd`/`mxfp4_bwd` + AdamW update).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one QLoRA SFT step accumulating gradients across a micro-batch of `(tokens, targets)` sequences.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if self.lora.is_none() {
            return Err("sft_step: call init_lora first".into());
        }
        if batch.is_empty() {
            return Err("sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.d_lm_head.is_device();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                self.be.set_device(0)?;
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let hidden = self.embed(tokens);
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
                let (d_hidden, saved) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &hidden, n_tok, lora_sl, lscale,
                )?;
                let d_hidden_copy = self.scratch.slot(&self.be, 73, n_tok * h * 4)?;
                self.be.copy_d2d(d_hidden_copy, d_hidden, n_tok * h * 4)?;
                let d_x_norm = self.scratch.slot(&self.be, 71, n_tok * h * 4)?;
                self.be.rmsnorm_fwd(d_hidden, self.d_norm, d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                let d_dh_final = self.scratch.slot(&self.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &self.be, &mut self.scratch, d_x_norm, &self.d_lm_head,
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let d_dh = self.scratch.slot(&self.be, 70, n_tok * h * 4)?;
                self.be.rmsnorm_bwd(d_hidden_copy, self.d_norm, d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved, d_dh, n_tok, lora_sl, Some(&mut grads), lscale,
                )?;
            } else {
                let (logits, hidden, saved) = self.forward_train(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_from_dlogits(&hidden, &saved, &dlogits, tokens.len(), &mut grads)?;
            }
        }
        v3_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        self.gpu_kv.reset();
        Ok(loss_sum)
    }

    /// Exact Bradley-Terry DPO step on one `(chosen, rejected)` pair with frozen reference log-probs.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Exact Bradley-Terry DPO step accumulating gradients over a batch of `(chosen, rejected, ref_c, ref_r)` tuples.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if self.lora.is_none() {
            return Err("dpo_step: call init_lora first".into());
        }
        if pairs.is_empty() {
            return Err("dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.d_lm_head.is_device();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                self.be.set_device(0)?;
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());

                let nc = c_toks.len();
                let emb_c = self.embed(c_toks);
                let (d_hc, saved_c) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &emb_c, nc, lora_sl, lscale,
                )?;
                let hidden_c: Vec<f32> = download(&self.be, d_hc, nc * h)?;
                let d_xnc = self.scratch.slot(&self.be, 71, nc * h * 4)?;
                self.be.rmsnorm_fwd(d_hc, self.d_norm, d_xnc, nc, h, self.cfg.rms_norm_eps)?;
                let lp_c = head_logprobs_dev(&self.be, &mut self.scratch, d_xnc, &self.d_lm_head, c_tgs, nc, h, v)?;
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let nr = r_toks.len();
                let emb_r = self.embed(r_toks);
                let (d_hr, saved_r) = v3_run_layers_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &emb_r, nr, lora_sl, lscale,
                )?;
                let hidden_r: Vec<f32> = download(&self.be, d_hr, nr * h)?;
                let d_xnr = self.scratch.slot(&self.be, 71, nr * h * 4)?;
                self.be.rmsnorm_fwd(d_hr, self.d_norm, d_xnr, nr, h, self.cfg.rms_norm_eps)?;
                let lp_r = head_logprobs_dev(&self.be, &mut self.scratch, d_xnr, &self.d_lm_head, r_tgs, nr, h, v)?;
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                // Backward chosen
                let d_hc_b = self.scratch.upload_slot(&self.be, 73, &hidden_c)?;
                let d_xnc_b = self.scratch.slot(&self.be, 71, nc * h * 4)?;
                self.be.rmsnorm_fwd(d_hc_b, self.d_norm, d_xnc_b, nc, h, self.cfg.rms_norm_eps)?;
                let d_dhfc = self.scratch.slot(&self.be, 72, nc * h * 4)?;
                head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xnc_b, &self.d_lm_head, c_tgs, &w_c, nc, h, v, d_dhfc)?;
                let d_dhc = self.scratch.slot(&self.be, 70, nc * h * 4)?;
                self.be.rmsnorm_bwd(d_hc_b, self.d_norm, d_dhfc, d_dhc, nc, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved_c, d_dhc, nc, lora_sl, Some(&mut grads), lscale,
                )?;

                // Backward rejected
                let d_hr_b = self.scratch.upload_slot(&self.be, 73, &hidden_r)?;
                let d_xnr_b = self.scratch.slot(&self.be, 71, nr * h * 4)?;
                self.be.rmsnorm_fwd(d_hr_b, self.d_norm, d_xnr_b, nr, h, self.cfg.rms_norm_eps)?;
                let d_dhfr = self.scratch.slot(&self.be, 72, nr * h * 4)?;
                head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xnr_b, &self.d_lm_head, r_tgs, &w_r, nr, h, v, d_dhfr)?;
                let d_dhr = self.scratch.slot(&self.be, 70, nr * h * 4)?;
                self.be.rmsnorm_bwd(d_hr_b, self.d_norm, d_dhfr, d_dhr, nr, h, self.cfg.rms_norm_eps, false)?;
                v3_run_layers_backward_train_dev(
                    &self.be, &mut self.scratch, &self.cfg, self.d_rope_inv_freq, &self.layers,
                    &saved_r, d_dhr, nr, lora_sl, Some(&mut grads), lscale,
                )?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, saved_c) = self.forward_train(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, saved_r) = self.forward_train(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_from_dlogits(&hidden_c, &saved_c, &dlogits_c, c_toks.len(), &mut grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_from_dlogits(&hidden_r, &saved_r, &dlogits_r, r_toks.len(), &mut grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        v3_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        self.gpu_kv.reset();
        Ok(st)
    }

    /// Exact clipped GRPO / masked policy-gradient step over grouped completions with `-100` prompt/tool masking.
    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        if self.lora.is_none() {
            return Err("grpo_step: call init_lora first".into());
        }
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut grads = v3_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, saved) = self.forward_train(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_from_dlogits(&hidden, &saved, &dlogits, s0.tokens.len(), &mut grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            v3_adam_update_layers(
                &mut self.lora.as_mut().unwrap().layers,
                &grads,
                self.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V3 Multi-GPU GPipe Runner

struct DeepSeekV3Stage<B: Backend> {
    be: B,
    device_id: usize,
    range: Range<usize>,
    layers: Vec<DevV3Layer>,
    d_rope_inv_freq: DPtr,
    d_norm: Option<DPtr>,
    d_lm_head: Option<DevLinear>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    gpu_kv: V3GpuKvCache,
    lora: Option<Vec<MlaLoraLayer>>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV3Stage<B> {
    fn drop(&mut self) {
        let _ = self.be.set_device(self.device_id);
        self.gpu_kv.free_all(&self.be);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

/// Multi-GPU GPipe layer-sharded runner for DeepSeek-V3 / R1 / V2-Lite / GLM / Kimi.
/// Each pipeline stage owns only its slice of quantized NF4/MXFP4 layers and LoRA weights on its assigned `Backend`.
pub struct DeepSeekV3PipeRunner<B: Backend> {
    pub cfg: DeepSeekV3Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    stages: Vec<DeepSeekV3Stage<B>>,
    lora_r: usize,
    lora_alpha: f32,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekLoraSet>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> DeepSeekV3PipeRunner<B> {
    /// Load a DeepSeek-V3/V2 `.hsfq` sharded evenly across `backends` (one backend per GPipe stage).
    pub fn from_hsfq_sharded(
        path: &Path,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hsfq_sharded_with_devices(path, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V3/V2 `.hsfq` sharded across explicit `devices` and optional `split` layer counts.
    pub fn from_hsfq_sharded_with_devices(
        path: &Path,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v3: backends and devices must be non-empty and equal length".into());
        }
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V3_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V3 hsfq file", path.display()));
        }
        let cfg = DeepSeekV3Config::from_json(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let lm_head = if f.info("lm_head.weight").is_some() {
            f.read_f32("lm_head.weight")?
        } else {
            embed_tokens.clone()
        };

        let rope_inv_freq = cfg.rope_inv_freq();
        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let n_loc = range.len();
            let mut layers = Vec::with_capacity(n_loc);
            for li in range.clone() {
                layers.push(load_v3_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
            }
            let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = alloc_upload_f32(&be, &norm, &mut allocs)?;
                let dl = DevLinear::from_f32_dense(&be, &lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
                (Some(dn), Some(dl))
            } else {
                (None, None)
            };
            stages.push(DeepSeekV3Stage {
                be,
                device_id: dev,
                range,
                layers,
                d_rope_inv_freq,
                d_norm,
                d_lm_head,
                allocs,
                scratch: DevScratch::new(),
                gpu_kv: V3GpuKvCache::new(n_loc),
                lora: None,
                adam: None,
            });
        }

        let mut runner = Self {
            cfg,
            linear_format,
            embed_tokens,
            stages,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Load a DeepSeek-V3/V2 HF directory directly, quantizing and sharding evenly across `backends`.
    pub fn from_hf_dir_sharded(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hf_dir_sharded_with_devices(dir, fmt, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V3/V2 HF directory sharded across explicit `devices` and optional `split` layer counts.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_dir_sharded_with_devices(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v3: backends and devices must be non-empty and equal length".into());
        }
        let model = DeepSeekV3Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let rope_inv_freq = cfg.rope_inv_freq();
        let n_stages = backends.len();
        let mut stages = Vec::with_capacity(n_stages);
        for (si, ((be, &dev), range)) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()).enumerate() {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let n_loc = range.len();
            let mut layers = Vec::with_capacity(n_loc);
            for li in range.clone() {
                layers.push(load_v3_layer_model(&be, &cfg, &model.layers[li], fmt, &mut allocs)?);
            }
            let d_rope_inv_freq = alloc_upload_f32(&be, &rope_inv_freq, &mut allocs)?;
            let (d_norm, d_lm_head) = if si + 1 == n_stages {
                let dn = alloc_upload_f32(&be, &model.norm, &mut allocs)?;
                let dl = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
                (Some(dn), Some(dl))
            } else {
                (None, None)
            };
            stages.push(DeepSeekV3Stage {
                be,
                device_id: dev,
                range,
                layers,
                d_rope_inv_freq,
                d_norm,
                d_lm_head,
                allocs,
                scratch: DevScratch::new(),
                gpu_kv: V3GpuKvCache::new(n_loc),
                lora: None,
                adam: None,
            });
        }

        let mut runner = Self {
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            stages,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Return the layer range owned by each pipeline stage.
    pub fn stage_ranges(&self) -> Vec<Range<usize>> {
        self.stages.iter().map(|s| s.range.clone()).collect()
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        for st in &mut self.stages {
            st.gpu_kv.reset();
        }
    }

    /// Total quantized linear layers across all stages.
    pub fn quantized_linear_count(&self) -> usize {
        self.stages.iter().map(|s| count_v3_quantized_layers(&s.layers)).sum()
    }

    /// Initialize QLoRA adapters + per-stage AdamW state (identical RNG order to single-device runner).
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let full = DeepSeekLoraSet::init(&self.cfg, r, alpha, &mut rng);
        self.lora_r = r;
        self.lora_alpha = alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = full.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if self.lora_enabled != enabled {
            self.lora_enabled = enabled;
            for st in &mut self.stages {
                st.gpu_kv.reset();
            }
        }
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping across all GPipe stages.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory across all GPipe stages (`None` / `"base"` disables LoRA with `adapter_id = 0`).
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                if self.lora_enabled || self.lora_registry.active_id() != 0 {
                    for st in &mut self.stages {
                        st.gpu_kv.reset();
                    }
                }
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V3 pipe LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora_r > 0 {
                    return Ok(id);
                }
                let r = adapter.r;
                let alpha = adapter.alpha;
                let stage_slices: Vec<Vec<MlaLoraLayer>> = self
                    .stages
                    .iter()
                    .map(|st| adapter.layers[st.range.clone()].to_vec())
                    .collect();
                self.lora_r = r;
                self.lora_alpha = alpha;
                self.lora_enabled = true;
                for (st, slice) in self.stages.iter_mut().zip(stage_slices.into_iter()) {
                    st.lora = Some(slice);
                    st.gpu_kv.reset();
                }
                self.lora_registry.set_active(id, Some(n.to_string()));
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    pub fn lora_snapshot(&self) -> Option<DeepSeekLoraSet> {
        if self.lora_r == 0 || self.stages.iter().any(|s| s.lora.is_none()) {
            return None;
        }
        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for st in &self.stages {
            layers.extend_from_slice(st.lora.as_ref().unwrap());
        }
        Some(DeepSeekLoraSet { r: self.lora_r, alpha: self.lora_alpha, layers })
    }

    pub fn set_lora_snapshot(&mut self, set: &DeepSeekLoraSet) -> Result<(), String> {
        if set.layers.len() != self.cfg.num_hidden_layers {
            return Err("gpipe v3: lora snapshot layer count mismatch".into());
        }
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            if st.adam.as_ref().map_or(true, |a| a.m.len() != total) {
                st.adam = Some(AdamState::new(total));
            }
            st.lora = Some(slice);
            st.gpu_kv.reset();
        }
        Ok(())
    }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let snap = self.lora_snapshot().ok_or("save_lora: LoRA not initialized")?;
        save_v3_lora_file(path, &self.cfg, snap.r, snap.alpha, &snap.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v3_lora_file(path, &self.cfg)?;
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v3_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
            st.gpu_kv.reset();
        }
        self.prefix_cache.clear();
        Ok(())
    }

    fn lora_scale(&self) -> f32 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_alpha / self.lora_r as f32
        } else {
            0.0
        }
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = tok as usize;
            out[t * h..(t + 1) * h].copy_from_slice(&self.embed_tokens[id * h..(id + 1) * h]);
        }
        out
    }

    /// Full-sequence sharded forward pass across all GPipe stages (100% GPU-resident within each stage).
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            if si + 1 == n_stages {
                return v3_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, false, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
    }

    /// Sharded forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Sharded forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        let gpu_head = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        if !gpu_head {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, 0, lora_sl, lscale, None, None, false,
            )?;
            if si + 1 == n_stages {
                let d_x_norm = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                return head_logprobs_dev(
                    &st.be, &mut st.scratch, d_x_norm, st.d_lm_head.as_ref().unwrap(),
                    targets, n_tok, h, self.cfg.vocab_size,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
    }

    /// Incremental sharded forward pass with compressed `MlaKvCache` + per-stage O(1) GPU KV cache.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut MlaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, Some(cache), 0, false)
    }

    fn forward_with_cache_inner(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut MlaKvCache>,
        gpu_only_start_pos: usize,
        last_only: bool,
    ) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut hidden = self.embed(tokens);
        let lscale = self.lora_scale();
        let adapter_id = self.active_adapter_id();
        let n_stages = self.stages.len();
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            let (start_pos, need_repop) = match cache.as_deref() {
                Some(c) => {
                    let tag = v3_host_cache_tag(c, st.range.start, adapter_id);
                    let repop = c.seq_len > 0 && (st.gpu_kv.seq_len != c.seq_len || st.gpu_kv.sync_tag != tag);
                    if c.seq_len == 0 {
                        st.gpu_kv.reset();
                    }
                    (c.seq_len, repop)
                }
                None => {
                    if gpu_only_start_pos == 0 {
                        st.gpu_kv.reset();
                    }
                    (gpu_only_start_pos, false)
                }
            };
            let d_h = v3_run_layers_infer_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers, st.range.start,
                &hidden, n_tok, start_pos, lora_sl, lscale, Some(&mut st.gpu_kv), cache.as_deref_mut(), need_repop,
            )?;
            if si + 1 == n_stages {
                if let Some(c) = cache.as_deref_mut() {
                    c.advance(n_tok);
                }
                for st_u in &mut self.stages {
                    if let Some(c) = cache.as_deref() {
                        st_u.gpu_kv.sync_tag = v3_host_cache_tag(c, st_u.range.start, adapter_id);
                    } else {
                        st_u.gpu_kv.sync_tag = adapter_id ^ 0x517c_c1b7_2722_0a95u64;
                    }
                }
                let last = &mut self.stages[n_stages - 1];
                return v3_head_forward_dev(
                    &last.be, &mut last.scratch, d_h, last.d_norm.unwrap(), last.d_lm_head.as_ref().unwrap(),
                    n_tok, last_only, h, self.cfg.vocab_size, self.cfg.rms_norm_eps,
                );
            }
            hidden = download(&st.be, d_h, n_tok * h)?;
        }
        Err("gpipe v3: no stages".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v3 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut pos = 0usize;
        let mut logits = self.forward_with_cache_inner(prompt, None, pos, true)?;
        pos += prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(&mut logits);
            }
            let next = helium_core::sample_token(&logits, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], None, pos, true)?;
                pos += 1;
            }
        }
        Ok(generated)
    }

    /// Autoregressive multi-stage generation with LRU prefix KV-cache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v3 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V3(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], Some(&mut cached), 0, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], Some(&mut cached), 0, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = MlaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, Some(&mut fresh), 0, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V3(cache.clone()),
            prompt_last_logits,
        );

        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache_inner(&[next], Some(&mut cache), 0, true)?;
            }
        }
        if cache.seq_len > prompt.len() {
            let extra = cache.seq_len - prompt.len();
            let mut full_tokens = Vec::with_capacity(cache.seq_len);
            full_tokens.extend_from_slice(prompt);
            full_tokens.extend_from_slice(&generated[..extra]);
            let end_last_logits = logits[logits.len() - v..].to_vec();
            self.prefix_cache.insert_for(
                adapter_id,
                full_tokens,
                DeepSeekPrefixState::V3(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    fn forward_train_stages(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<Vec<V3Saved>>)> {
        if self.lora_r == 0 {
            return Err("gpipe v3: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut hidden = self.embed(tokens);
        let n_stages = self.stages.len();
        let mut stage_saved = Vec::with_capacity(n_stages);
        for (si, st) in self.stages.iter_mut().enumerate() {
            st.be.set_device(st.device_id)?;
            let lora_sl = st.lora.as_deref();
            let (d_h, saved) = v3_run_layers_train_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                &hidden, n_tok, lora_sl, lscale,
            )?;
            hidden = download(&st.be, d_h, n_tok * h)?;
            stage_saved.push(saved);
            if si + 1 == n_stages {
                let logits = v3_head_forward_dev(
                    &st.be, &mut st.scratch, d_h, st.d_norm.unwrap(), st.d_lm_head.as_ref().unwrap(),
                    n_tok, false, h, v, self.cfg.rms_norm_eps,
                )?;
                return Ok((logits, hidden, stage_saved));
            }
        }
        Err("gpipe v3: no stages".into())
    }

    fn backward_train_stages(
        &mut self,
        hidden: &[f32],
        stage_saved: &[Vec<V3Saved>],
        dlogits: &[f32],
        n_tok: usize,
        stage_grads: &mut [Vec<MlaLoraLayer>],
    ) -> BResult {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let n_stages = self.stages.len();
        let mut dh_host: Vec<f32> = Vec::new();

        for si in (0..n_stages).rev() {
            let st = &mut self.stages[si];
            st.be.set_device(st.device_id)?;
            let d_dh = if si + 1 == n_stages {
                let d_dl = st.scratch.upload_slot(&st.be, 55, &dlogits[..n_tok * v])?;
                let d_dh_final = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                let bf16_sc = st.scratch.ensure_bf16(&st.be, n_tok * h.max(v) * 2)?;
                st.d_lm_head.as_ref().unwrap().backward_dx_dev(&st.be, bf16_sc, d_dl, d_dh_final, n_tok, false)?;
                let d_h = st.scratch.upload_slot(&st.be, 73, &hidden[..n_tok * h])?;
                let d_out = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                st.be.rmsnorm_bwd(d_h, st.d_norm.unwrap(), d_dh_final, d_out, n_tok, h, self.cfg.rms_norm_eps, false)?;
                d_out
            } else {
                st.scratch.upload_slot(&st.be, 70, &dh_host)?
            };
            let lora_sl = st.lora.as_deref();
            let d_dh_out = v3_run_layers_backward_train_dev(
                &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                &stage_saved[si], d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
            )?;
            if si > 0 {
                dh_host = download(&st.be, d_dh_out, n_tok * h)?;
            }
        }
        Ok(())
    }

    fn zero_stage_grads(&self) -> Result<Vec<Vec<MlaLoraLayer>>, String> {
        let mut out = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let l = st.lora.as_ref().ok_or("gpipe v3: call init_lora first")?;
            out.push(v3_lora_layers_zeros_like(l));
        }
        Ok(out)
    }

    fn apply_stage_adam(&mut self, stage_grads: &[Vec<MlaLoraLayer>], lr: f32, weight_decay: f32) {
        for (st, g) in self.stages.iter_mut().zip(stage_grads.iter()) {
            v3_adam_update_layers(
                st.lora.as_mut().unwrap(),
                g,
                st.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
            st.gpu_kv.reset();
        }
    }

    /// Run one GPipe sharded SFT step.
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one GPipe sharded SFT step with micro-batch gradient accumulation across stages.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if batch.is_empty() {
            return Err("gpipe v3 sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let mut hidden = self.embed(tokens);
                let mut stage_saved = Vec::with_capacity(n_stages);
                let mut dh_host: Vec<f32> = Vec::new();
                for (si, st) in self.stages.iter_mut().enumerate() {
                    st.be.set_device(st.device_id)?;
                    let lora_sl = st.lora.as_deref();
                    let (d_h, saved) = v3_run_layers_train_dev(
                        &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                        &hidden, n_tok, lora_sl, lscale,
                    )?;
                    if si + 1 == n_stages {
                        let d_h_copy = st.scratch.slot(&st.be, 73, n_tok * h * 4)?;
                        st.be.copy_d2d(d_h_copy, d_h, n_tok * h * 4)?;
                        let d_x_norm = st.scratch.slot(&st.be, 71, n_tok * h * 4)?;
                        st.be.rmsnorm_fwd(d_h, st.d_norm.unwrap(), d_x_norm, n_tok, h, self.cfg.rms_norm_eps)?;
                        let d_dh_final = st.scratch.slot(&st.be, 72, n_tok * h * 4)?;
                        let w = -scale / (n_valid as f32);
                        let weights = vec![w; n_tok];
                        let logp = head_weighted_ce_bwd_dev(
                            &st.be, &mut st.scratch, d_x_norm, st.d_lm_head.as_ref().unwrap(),
                            targets, &weights, n_tok, h, v, d_dh_final,
                        )?;
                        let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                        loss_sum += loss * scale;
                        let d_dh = st.scratch.slot(&st.be, 70, n_tok * h * 4)?;
                        st.be.rmsnorm_bwd(d_h_copy, st.d_norm.unwrap(), d_dh_final, d_dh, n_tok, h, self.cfg.rms_norm_eps, false)?;
                        let d_dh_out = v3_run_layers_backward_train_dev(
                            &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                            &saved, d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
                        )?;
                        if si > 0 {
                            dh_host = download(&st.be, d_dh_out, n_tok * h)?;
                        }
                    } else {
                        hidden = download(&st.be, d_h, n_tok * h)?;
                        stage_saved.push(saved);
                    }
                }
                for si in (0..n_stages.saturating_sub(1)).rev() {
                    let st = &mut self.stages[si];
                    st.be.set_device(st.device_id)?;
                    let d_dh = st.scratch.upload_slot(&st.be, 70, &dh_host)?;
                    let lora_sl = st.lora.as_deref();
                    let d_dh_out = v3_run_layers_backward_train_dev(
                        &st.be, &mut st.scratch, &self.cfg, st.d_rope_inv_freq, &st.layers,
                        &stage_saved[si], d_dh, n_tok, lora_sl, Some(&mut stage_grads[si]), lscale,
                    )?;
                    if si > 0 {
                        dh_host = download(&st.be, d_dh_out, n_tok * h)?;
                    }
                }
            } else {
                let (logits, hidden, stage_saved) = self.forward_train_stages(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_train_stages(&hidden, &stage_saved, &dlogits, tokens.len(), &mut stage_grads)?;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(loss_sum)
    }

    /// Run one GPipe sharded Bradley-Terry DPO step.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Run one GPipe sharded Bradley-Terry DPO step with micro-batch gradient accumulation across stages.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if pairs.is_empty() {
            return Err("gpipe v3 dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let n_stages = self.stages.len();
        let gpu_ce = self.stages.last().and_then(|s| s.d_lm_head.as_ref()).is_some_and(|l| l.is_device());
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                // Forward chosen (logp only, no logits D2H)
                let nc = c_toks.len();
                let mut hidden_c = self.embed(c_toks);
                let mut saved_c = Vec::with_capacity(n_stages);
                let mut lp_c = Vec::new();
                for (si, stg) in self.stages.iter_mut().enumerate() {
                    stg.be.set_device(stg.device_id)?;
                    let (d_h, sv) = v3_run_layers_train_dev(
                        &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                        &hidden_c, nc, stg.lora.as_deref(), lscale,
                    )?;
                    hidden_c = download(&stg.be, d_h, nc * h)?;
                    saved_c.push(sv);
                    if si + 1 == n_stages {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nc * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nc, h, self.cfg.rms_norm_eps)?;
                        lp_c = head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), c_tgs, nc, h, v)?;
                    }
                }
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected (logp only, no logits D2H)
                let nr = r_toks.len();
                let mut hidden_r = self.embed(r_toks);
                let mut saved_r = Vec::with_capacity(n_stages);
                let mut lp_r = Vec::new();
                for (si, stg) in self.stages.iter_mut().enumerate() {
                    stg.be.set_device(stg.device_id)?;
                    let (d_h, sv) = v3_run_layers_train_dev(
                        &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                        &hidden_r, nr, stg.lora.as_deref(), lscale,
                    )?;
                    hidden_r = download(&stg.be, d_h, nr * h)?;
                    saved_r.push(sv);
                    if si + 1 == n_stages {
                        let d_xn = stg.scratch.slot(&stg.be, 71, nr * h * 4)?;
                        stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nr, h, self.cfg.rms_norm_eps)?;
                        lp_r = head_logprobs_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), r_tgs, nr, h, v)?;
                    }
                }
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                // Backward chosen & rejected using GPU head_weighted_ce_bwd_dev
                for (hid, sv_all, tgs, wts, nt) in [
                    (&hidden_c, &saved_c, c_tgs, &w_c, nc),
                    (&hidden_r, &saved_r, r_tgs, &w_r, nr),
                ] {
                    let mut dh_host: Vec<f32> = Vec::new();
                    for si in (0..n_stages).rev() {
                        let stg = &mut self.stages[si];
                        stg.be.set_device(stg.device_id)?;
                        let d_dh = if si + 1 == n_stages {
                            let d_h = stg.scratch.upload_slot(&stg.be, 73, &hid[..nt * h])?;
                            let d_xn = stg.scratch.slot(&stg.be, 71, nt * h * 4)?;
                            stg.be.rmsnorm_fwd(d_h, stg.d_norm.unwrap(), d_xn, nt, h, self.cfg.rms_norm_eps)?;
                            let d_dhf = stg.scratch.slot(&stg.be, 72, nt * h * 4)?;
                            head_weighted_ce_bwd_dev(&stg.be, &mut stg.scratch, d_xn, stg.d_lm_head.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                            let d_out = stg.scratch.slot(&stg.be, 70, nt * h * 4)?;
                            stg.be.rmsnorm_bwd(d_h, stg.d_norm.unwrap(), d_dhf, d_out, nt, h, self.cfg.rms_norm_eps, false)?;
                            d_out
                        } else {
                            stg.scratch.upload_slot(&stg.be, 70, &dh_host)?
                        };
                        let d_dh_out = v3_run_layers_backward_train_dev(
                            &stg.be, &mut stg.scratch, &self.cfg, stg.d_rope_inv_freq, &stg.layers,
                            &sv_all[si], d_dh, nt, stg.lora.as_deref(), Some(&mut stage_grads[si]), lscale,
                        )?;
                        if si > 0 {
                            dh_host = download(&stg.be, d_dh_out, nt * h)?;
                        }
                    }
                }

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, saved_c) = self.forward_train_stages(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, saved_r) = self.forward_train_stages(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_train_stages(&hidden_c, &saved_c, &dlogits_c, c_toks.len(), &mut stage_grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_train_stages(&hidden_r, &saved_r, &dlogits_r, r_toks.len(), &mut stage_grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(st)
    }

    /// Run one GPipe sharded clipped GRPO step across grouped completions.
    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut stage_grads = self.zero_stage_grads()?;
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, saved) = self.forward_train_stages(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_train_stages(&hidden, &saved, &dlogits, s0.tokens.len(), &mut stage_grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            self.apply_stage_adam(&stage_grads, lr, weight_decay);
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V4 Backend Runner

struct DevV4Compressor {
    comp: V4Compressor,
    wkv: DevLinear,
    wgate: DevLinear,
}

impl DevV4Compressor {
    fn from_model<B: Backend>(be: &B, comp: V4Compressor, prefer_bf16: bool, allocs: &mut Vec<DPtr>) -> Result<Self, String> {
        let out_d = if comp.overlap { 2 * comp.head_dim } else { comp.head_dim };
        let wkv = DevLinear::from_f32_dense(be, &comp.wkv, out_d, comp.dim, prefer_bf16, allocs)?;
        let wgate = DevLinear::from_f32_dense(be, &comp.wgate, out_d, comp.dim, prefer_bf16, allocs)?;
        Ok(Self { comp, wkv, wgate })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        x_host: &[f32],
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        state: Option<&mut crate::deepseek_v4::V4CompressorState>,
        save: bool,
    ) -> BResult<(Vec<f32>, usize, Option<V4CompressorSaved>)> {
        if self.wkv.is_device() && self.wgate.is_device() && d_x != 0 {
            let out_d = self.wkv.out_dim;
            let d_kv = scratch.slot(be, 41, n_tok * out_d * 4)?;
            let d_sc = scratch.slot(be, 42, n_tok * out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, n_tok)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, n_tok)?;
            let kv_raw: Vec<f32> = download(be, d_kv, n_tok * out_d)?;
            let score_raw: Vec<f32> = download(be, d_sc, n_tok * out_d)?;
            return Ok(self.comp.forward_prefill_with_proj(kv_raw, score_raw, n_tok, rope_inv, quant_sim, state, save));
        }
        if x_host.is_empty() && d_x != 0 {
            let xh: Vec<f32> = download(be, d_x, n_tok * self.wkv.in_dim)?;
            return self.forward_prefill(be, scratch, &xh, n_tok, rope_inv, quant_sim, state, save);
        }
        self.forward_prefill(be, scratch, x_host, n_tok, rope_inv, quant_sim, state, save)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        d_x: DPtr,
        x_row: &[f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut crate::deepseek_v4::V4CompressorState,
    ) -> BResult<Option<Vec<f32>>> {
        if self.wkv.is_device() && self.wgate.is_device() && d_x != 0 {
            let out_d = self.wkv.out_dim;
            let d_kv = scratch.slot(be, 41, out_d * 4)?;
            let d_sc = scratch.slot(be, 42, out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, 1)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, 1)?;
            let kv: Vec<f32> = download(be, d_kv, out_d)?;
            let mut sc: Vec<f32> = download(be, d_sc, out_d)?;
            return Ok(self.comp.forward_step_with_proj(&kv, &mut sc, pos, rope_inv, quant_sim, st));
        }
        if x_row.is_empty() && d_x != 0 {
            let xh: Vec<f32> = download(be, d_x, self.wkv.in_dim)?;
            return self.forward_step(be, scratch, &xh, pos, rope_inv, quant_sim, st);
        }
        self.forward_step(be, scratch, x_row, pos, rope_inv, quant_sim, st)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x: &[f32],
        n_tok: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        state: Option<&mut crate::deepseek_v4::V4CompressorState>,
        save: bool,
    ) -> BResult<(Vec<f32>, usize, Option<V4CompressorSaved>)> {
        if self.wkv.is_device() && self.wgate.is_device() {
            let kv_raw = self.wkv.forward(be, scratch, x, n_tok)?;
            let score_raw = self.wgate.forward(be, scratch, x, n_tok)?;
            return Ok(self.comp.forward_prefill_with_proj(kv_raw, score_raw, n_tok, rope_inv, quant_sim, state, save));
        }
        Ok(self.comp.forward_prefill(x, n_tok, rope_inv, quant_sim, state, save))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        x_row: &[f32],
        pos: usize,
        rope_inv: &[f32],
        quant_sim: bool,
        st: &mut crate::deepseek_v4::V4CompressorState,
    ) -> BResult<Option<Vec<f32>>> {
        if self.wkv.is_device() && self.wgate.is_device() {
            let out_d = self.wkv.out_dim;
            let d_x = scratch.upload_slot(be, 40, &x_row[..self.wkv.in_dim])?;
            let d_kv = scratch.slot(be, 41, out_d * 4)?;
            let d_sc = scratch.slot(be, 42, out_d * 4)?;
            let bf16_sc = scratch.ensure_bf16(be, self.wkv.in_dim.max(out_d) * 2)?;
            self.wkv.forward_dev(be, bf16_sc, d_x, d_kv, 1)?;
            self.wgate.forward_dev(be, bf16_sc, d_x, d_sc, 1)?;
            let kv: Vec<f32> = download(be, d_kv, out_d)?;
            let mut sc: Vec<f32> = download(be, d_sc, out_d)?;
            return Ok(self.comp.forward_step_with_proj(&kv, &mut sc, pos, rope_inv, quant_sim, st));
        }
        Ok(self.comp.forward_step(x_row, pos, rope_inv, quant_sim, st))
    }

    fn backward<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        saved: &V4CompressorSaved,
        dout: &[f32],
        rope_inv: &[f32],
        dx: &mut [f32],
    ) -> BResult {
        if let Some((dkv_raw, dscore_raw)) = self.comp.backward_to_proj(saved, dout, rope_inv) {
            if self.wkv.is_device() && self.wgate.is_device() {
                self.wkv.backward_dx(be, scratch, &dkv_raw, saved.n_tok, dx)?;
                self.wgate.backward_dx(be, scratch, &dscore_raw, saved.n_tok, dx)?;
            } else {
                let out_d = self.wkv.out_dim;
                sgemm(false, false, saved.n_tok, self.comp.dim, out_d, 1.0, &dkv_raw, &self.comp.wkv, 1.0, dx);
                sgemm(false, false, saved.n_tok, self.comp.dim, out_d, 1.0, &dscore_raw, &self.comp.wgate, 1.0, dx);
            }
        }
        Ok(())
    }

    fn backward_dev<B: Backend>(
        &self,
        be: &B,
        scratch: &mut DevScratch,
        saved: &V4CompressorSaved,
        dout: &[f32],
        rope_inv: &[f32],
        d_dx: DPtr,
        acc: bool,
    ) -> BResult {
        let n_tok = saved.n_tok;
        if let Some((dkv_raw, dscore_raw)) = self.comp.backward_to_proj(saved, dout, rope_inv) {
            if self.wkv.is_device() && self.wgate.is_device() {
                let out_d = self.wkv.out_dim;
                let d_dkv = scratch.upload_slot(be, 40, &dkv_raw)?;
                let d_dsc = scratch.upload_slot(be, 41, &dscore_raw)?;
                let bf16_sc = scratch.ensure_bf16(be, n_tok * self.comp.dim.max(out_d) * 2)?;
                self.wkv.backward_dx_dev(be, bf16_sc, d_dkv, d_dx, n_tok, acc)?;
                self.wgate.backward_dx_dev(be, bf16_sc, d_dsc, d_dx, n_tok, true)?;
                return Ok(());
            }
            let mut dx = if acc { download(be, d_dx, n_tok * self.comp.dim)? } else { vec![0.0f32; n_tok * self.comp.dim] };
            let out_d = self.wkv.out_dim;
            sgemm(false, false, n_tok, self.comp.dim, out_d, 1.0, &dkv_raw, &self.comp.wkv, 1.0, &mut dx);
            sgemm(false, false, n_tok, self.comp.dim, out_d, 1.0, &dscore_raw, &self.comp.wgate, 1.0, &mut dx);
            upload(be, d_dx, &dx)?;
            return Ok(());
        }
        if !acc {
            be.memset0(d_dx, n_tok * self.comp.dim * 4)?;
        }
        Ok(())
    }
}

struct DevV4Layer {
    compress_ratio: usize,
    attn_hc: HyperConnection,
    attn_hc_fn: DevLinear,
    input_layernorm: Vec<f32>,
    d_input_ln: DPtr,
    attn_sink: Vec<f32>,
    d_attn_sink: DPtr,
    q_a_proj: DevLinear,
    q_a_norm: Vec<f32>,
    d_q_a_norm: DPtr,
    q_b_proj: DevLinear,
    kv_a_proj: DevLinear,
    kv_a_norm: Vec<f32>,
    d_kv_a_norm: DPtr,
    o_a_proj: Vec<DevLinear>, // `o_groups` blocks of `[o_lora_rank, (nh / o_groups) * hd]`
    o_b_proj: DevLinear,
    compressor: Option<DevV4Compressor>,
    idx_wq: Option<DevLinear>,
    idx_weights: Option<DevLinear>,
    idx_compressor: Option<DevV4Compressor>,
    ffn_hc: HyperConnection,
    ffn_hc_fn: DevLinear,
    post_attention_layernorm: Vec<f32>,
    d_post_ln: DPtr,
    gate_weight: DevLinear,
    e_score_correction_bias: Vec<f32>,
    tid2eid: Option<Vec<i64>>,
    shared_experts: Option<DevMlp>,
    experts: Vec<DevMlp>,
}

impl DevV4Layer {
    fn is_full_dev(&self) -> bool {
        self.attn_hc_fn.is_device()
            && self.ffn_hc_fn.is_device()
            && self.q_a_proj.is_device()
            && self.q_b_proj.is_device()
            && self.kv_a_proj.is_device()
            && self.o_a_proj.iter().all(|l| l.is_device())
            && self.o_b_proj.is_device()
            && !self.experts.is_empty()
            && self.experts[0].is_device()
            && self.shared_experts.as_ref().is_none_or(|s| s.is_device())
    }
}

fn read_hsfq_hc_head(f: &StFile, cfg: &DeepSeekV4Config) -> Result<HcHead, String> {
    let sc = f.read_f32("hc_head_scale")?;
    Ok(HcHead {
        hc_mult: cfg.hc_mult,
        hidden_size: cfg.hidden_size,
        norm_eps: cfg.rms_norm_eps,
        hc_eps: cfg.hc_eps,
        fn_weight: f.read_f32("hc_head_fn")?,
        base: f.read_f32("hc_head_base")?,
        scale: sc[0],
    })
}

fn read_hsfq_compressor<B: Backend>(
    be: &B,
    f: &StFile,
    prefix: &str,
    cfg: &DeepSeekV4Config,
    compress_ratio: usize,
    head_dim: usize,
    rotate: bool,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Compressor, String> {
    let overlap = compress_ratio == 4;
    let cd = if overlap { 2 * head_dim } else { head_dim };
    let wkv_lin = read_hsfq_linear(f, &format!("{prefix}.wkv.weight"), cd, cfg.hidden_size)?;
    let wgate_lin = read_hsfq_linear(f, &format!("{prefix}.wgate.weight"), cd, cfg.hidden_size)?;
    let wkv = DevLinear::upload(be, &wkv_lin, allocs)?;
    let wgate = DevLinear::upload(be, &wgate_lin, allocs)?;
    let comp = V4Compressor {
        dim: cfg.hidden_size,
        head_dim,
        rope_head_dim: cfg.qk_rope_head_dim,
        compress_ratio,
        overlap,
        rotate,
        norm_eps: cfg.rms_norm_eps,
        ape: f.read_f32(&format!("{prefix}.ape"))?,
        wkv: if wkv.is_device() { Vec::new() } else { wkv_lin.to_f32() },
        wgate: if wgate.is_device() { Vec::new() } else { wgate_lin.to_f32() },
        norm: f.read_f32(&format!("{prefix}.norm.weight"))?,
    };
    Ok(DevV4Compressor { comp, wkv, wgate })
}

fn load_v4_layer_hsfq<B: Backend>(
    be: &B,
    f: &StFile,
    cfg: &DeepSeekV4Config,
    li: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let hpg = nh / cfg.o_groups;
    let o_in = cfg.o_inner_dim();
    let cr = cfg.compress_ratio(li);
    let p = format!("model.layers.{li}");
    let read_hc = |sub: &str| -> Result<HyperConnection, String> {
        let sc = f.read_f32(&format!("{p}.{sub}.scale"))?;
        Ok(HyperConnection {
            hc_mult: cfg.hc_mult,
            hidden_size: h,
            norm_eps: cfg.rms_norm_eps,
            hc_eps: cfg.hc_eps,
            hc_sinkhorn_iters: cfg.hc_sinkhorn_iters,
            base: f.read_f32(&format!("{p}.{sub}.base"))?,
            fn_weight: f.read_f32(&format!("{p}.{sub}.fn"))?,
            scale: [sc[0], sc[1], sc[2]],
        })
    };
    let attn_hc = read_hc("attn_hc")?;
    let input_layernorm = f.read_f32(&format!("{p}.input_layernorm.weight"))?;
    let attn_sink = f.read_f32(&format!("{p}.self_attn.attn_sink"))?;
    let q_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_a_proj.weight"), qr, h)?, allocs)?;
    let q_a_norm = f.read_f32(&format!("{p}.self_attn.q_a_layernorm.weight"))?;
    let q_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.q_b_proj.weight"), nh * hd, qr)?, allocs)?;
    let kv_a_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.kv_a_proj.weight"), hd, h)?, allocs)?;
    let kv_a_norm = f.read_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"))?;
    let o_a_raw = read_hsfq_linear(f, &format!("{p}.self_attn.o_a_proj.weight"), o_in, hpg * hd)?;
    let o_a_proj = split_o_a_proj(be, &o_a_raw, cfg.o_groups, cfg.o_lora_rank, hpg * hd, allocs)?;
    let o_b_proj = DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.o_b_proj.weight"), h, o_in)?, allocs)?;
    let compressor = if cr > 0 {
        Some(read_hsfq_compressor(be, f, &format!("{p}.self_attn.compressor"), cfg, cr, hd, false, allocs)?)
    } else {
        None
    };
    let (idx_wq, idx_weights, idx_compressor) = if cr == 4 {
        (
            Some(DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.indexer.wq_b.weight"), cfg.index_n_heads * cfg.index_head_dim, qr)?, allocs)?),
            Some(DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.self_attn.indexer.weights_proj.weight"), cfg.index_n_heads, h)?, allocs)?),
            Some(read_hsfq_compressor(be, f, &format!("{p}.self_attn.indexer.compressor"), cfg, cr, cfg.index_head_dim, true, allocs)?),
        )
    } else {
        (None, None, None)
    };
    let ffn_hc = read_hc("ffn_hc")?;
    let post_attention_layernorm = f.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
    let gate_f32 = f.read_f32(&format!("{p}.mlp.gate.weight"))?;
    let gate_is_f32 = f.metadata.get("linear_format").map(|s| s.as_str()) == Some("f32");
    let gate_weight = DevLinear::from_f32_dense(be, &gate_f32, cfg.n_routed_experts, h, !gate_is_f32, allocs)?;
    let e_score_correction_bias = f.read_f32(&format!("{p}.mlp.gate.e_score_correction_bias"))?;
    let tid_name = format!("{p}.mlp.tid2eid");
    let tid2eid = if f.info(&tid_name).is_some() {
        Some(f.read_i64(&tid_name)?)
    } else {
        None
    };
    let shared_experts = if cfg.n_shared_experts > 0 {
        let sim = cfg.n_shared_experts * cfg.moe_intermediate_size;
        Some(DevMlp {
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.gate_proj.weight"), sim, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.up_proj.weight"), sim, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.shared_experts.down_proj.weight"), h, sim)?, allocs)?,
        })
    } else {
        None
    };
    let im = cfg.moe_intermediate_size;
    let mut experts = Vec::with_capacity(cfg.n_routed_experts);
    for ei in 0..cfg.n_routed_experts {
        experts.push(DevMlp {
            gate_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.gate_proj.weight"), im, h)?, allocs)?,
            up_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.up_proj.weight"), im, h)?, allocs)?,
            down_proj: DevLinear::upload(be, &read_hsfq_linear(f, &format!("{p}.mlp.experts.{ei}.down_proj.weight"), h, im)?, allocs)?,
        });
    }
    let upload_vec = |v: &[f32], allocs: &mut Vec<DPtr>| -> Result<DPtr, String> {
        let ptr = be.alloc((v.len() * 4).max(4))?;
        allocs.push(ptr);
        if !v.is_empty() {
            upload(be, ptr, v)?;
        }
        Ok(ptr)
    };
    let d_attn_sink = upload_vec(&attn_sink, allocs)?;
    let d_q_a_norm = upload_vec(&q_a_norm, allocs)?;
    let d_kv_a_norm = upload_vec(&kv_a_norm, allocs)?;
    let d_input_ln = upload_vec(&input_layernorm, allocs)?;
    let d_post_ln = upload_vec(&post_attention_layernorm, allocs)?;
    let hc_pdim = HyperConnection::param_dim(cfg.hc_mult);
    let hc_dim = cfg.hc_mult * h;
    let attn_hc_fn = DevLinear::from_f32_dense(be, &attn_hc.fn_weight, hc_pdim, hc_dim, !be.is_exact(), allocs)?;
    let ffn_hc_fn = DevLinear::from_f32_dense(be, &ffn_hc.fn_weight, hc_pdim, hc_dim, !be.is_exact(), allocs)?;
    Ok(DevV4Layer {
        compress_ratio: cr,
        attn_hc, attn_hc_fn, input_layernorm, d_input_ln, attn_sink, d_attn_sink, q_a_proj, q_a_norm, d_q_a_norm, q_b_proj, kv_a_proj, kv_a_norm, d_kv_a_norm,
        o_a_proj, o_b_proj, compressor, idx_wq, idx_weights, idx_compressor,
        ffn_hc, ffn_hc_fn, post_attention_layernorm, d_post_ln, gate_weight, e_score_correction_bias, tid2eid,
        shared_experts, experts,
    })
}

fn load_v4_layer_model<B: Backend>(
    be: &B,
    cfg: &DeepSeekV4Config,
    layer: &crate::deepseek_v4::DeepSeekV4DecoderLayer,
    fmt: LinearFormat,
    allocs: &mut Vec<DPtr>,
) -> Result<DevV4Layer, String> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let qr = cfg.q_lora_rank;
    let o_in = cfg.o_inner_dim();
    let a = &layer.self_attn;
    let m = &layer.mlp;
    let shared_experts = match &m.shared_experts {
        Some(sh) => Some(DevMlp {
            gate_proj: DevLinear::from_f32(be, &sh.gate_proj, sh.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &sh.up_proj, sh.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &sh.down_proj, h, sh.intermediate_size, fmt, allocs)?,
        }),
        None => None,
    };
    let mut experts = Vec::with_capacity(m.experts.len());
    for ex in &m.experts {
        experts.push(DevMlp {
            gate_proj: DevLinear::from_f32(be, &ex.gate_proj, ex.intermediate_size, h, fmt, allocs)?,
            up_proj: DevLinear::from_f32(be, &ex.up_proj, ex.intermediate_size, h, fmt, allocs)?,
            down_proj: DevLinear::from_f32(be, &ex.down_proj, h, ex.intermediate_size, fmt, allocs)?,
        });
    }
    let idx_wq = match &a.idx_wq {
        Some(w) => Some(DevLinear::from_f32(be, w, cfg.index_n_heads * cfg.index_head_dim, qr, fmt, allocs)?),
        None => None,
    };
    let idx_weights = match &a.idx_weights {
        Some(w) => Some(DevLinear::from_f32(be, w, cfg.index_n_heads, h, LinearFormat::F32, allocs)?),
        None => None,
    };
    let prefer_bf16 = !be.is_exact() && fmt != LinearFormat::F32;
    let hpg = nh / cfg.o_groups;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let mut o_a_proj = Vec::with_capacity(cfg.o_groups);
    for grp in 0..cfg.o_groups {
        let sl = &a.o_a_proj[grp * g_rank * g_in..(grp + 1) * g_rank * g_in];
        o_a_proj.push(DevLinear::from_f32_dense(be, sl, g_rank, g_in, prefer_bf16, allocs)?);
    }
    let gate_weight = DevLinear::from_f32_dense(be, &m.gate_weight, cfg.n_routed_experts, h, prefer_bf16, allocs)?;
    let compressor = match &a.compressor {
        Some(c) => Some(DevV4Compressor::from_model(be, c.clone(), prefer_bf16, allocs)?),
        None => None,
    };
    let idx_compressor = match &a.idx_compressor {
        Some(c) => Some(DevV4Compressor::from_model(be, c.clone(), prefer_bf16, allocs)?),
        None => None,
    };
    let upload_vec = |v: &[f32], allocs: &mut Vec<DPtr>| -> Result<DPtr, String> {
        let ptr = be.alloc((v.len() * 4).max(4))?;
        allocs.push(ptr);
        if !v.is_empty() {
            upload(be, ptr, v)?;
        }
        Ok(ptr)
    };
    let d_attn_sink = upload_vec(&a.attn_sink, allocs)?;
    let d_q_a_norm = upload_vec(&a.q_a_layernorm, allocs)?;
    let d_kv_a_norm = upload_vec(&a.kv_a_layernorm, allocs)?;
    let d_input_ln = upload_vec(&layer.input_layernorm, allocs)?;
    let d_post_ln = upload_vec(&layer.post_attention_layernorm, allocs)?;
    let hc_pdim = HyperConnection::param_dim(cfg.hc_mult);
    let hc_dim = cfg.hc_mult * h;
    let attn_hc_fn = DevLinear::from_f32_dense(be, &layer.attn_hc.fn_weight, hc_pdim, hc_dim, prefer_bf16, allocs)?;
    let ffn_hc_fn = DevLinear::from_f32_dense(be, &layer.ffn_hc.fn_weight, hc_pdim, hc_dim, prefer_bf16, allocs)?;
    Ok(DevV4Layer {
        compress_ratio: a.compress_ratio,
        attn_hc: layer.attn_hc.clone(),
        attn_hc_fn,
        input_layernorm: layer.input_layernorm.clone(),
        d_input_ln,
        attn_sink: a.attn_sink.clone(),
        d_attn_sink,
        q_a_proj: DevLinear::from_f32(be, &a.q_a_proj, qr, h, fmt, allocs)?,
        q_a_norm: a.q_a_layernorm.clone(),
        d_q_a_norm,
        q_b_proj: DevLinear::from_f32(be, &a.q_b_proj, nh * hd, qr, fmt, allocs)?,
        kv_a_proj: DevLinear::from_f32(be, &a.kv_a_proj, hd, h, fmt, allocs)?,
        kv_a_norm: a.kv_a_layernorm.clone(),
        d_kv_a_norm,
        o_a_proj,
        o_b_proj: DevLinear::from_f32(be, &a.o_b_proj, h, o_in, fmt, allocs)?,
        compressor,
        idx_wq,
        idx_weights,
        idx_compressor,
        ffn_hc: layer.ffn_hc.clone(),
        ffn_hc_fn,
        post_attention_layernorm: layer.post_attention_layernorm.clone(),
        d_post_ln,
        gate_weight,
        e_score_correction_bias: m.e_score_correction_bias.clone(),
        tid2eid: m.tid2eid.clone(),
        shared_experts,
        experts,
    })
}

fn count_v4_quantized_layers(layers: &[DevV4Layer]) -> usize {
    let is_q = |l: &DevLinear| matches!(l.storage, DevStorage::Nf4 { .. } | DevStorage::MxFp4 { .. });
    let mut n = 0;
    for l in layers {
        n += usize::from(is_q(&l.q_a_proj))
            + usize::from(is_q(&l.q_b_proj))
            + usize::from(is_q(&l.kv_a_proj))
            + usize::from(is_q(&l.o_b_proj));
        if let Some(ref w) = l.idx_wq {
            n += usize::from(is_q(w));
        }
        if let Some(ref w) = l.idx_weights {
            n += usize::from(is_q(w));
        }
        if let Some(ref sh) = l.shared_experts {
            n += usize::from(is_q(&sh.gate_proj)) + usize::from(is_q(&sh.up_proj)) + usize::from(is_q(&sh.down_proj));
        }
        for ex in &l.experts {
            n += usize::from(is_q(&ex.gate_proj)) + usize::from(is_q(&ex.up_proj)) + usize::from(is_q(&ex.down_proj));
        }
    }
    n
}

fn pack_v4_sparse_indices(sels: &[Vec<usize>]) -> (Vec<i32>, Vec<i32>, usize) {
    let max_k = sels.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
    let mut sidx = vec![-1i32; sels.len() * max_k];
    let mut slen = vec![0i32; sels.len()];
    for (t, sel) in sels.iter().enumerate() {
        slen[t] = sel.len() as i32;
        for (j, &s) in sel.iter().enumerate() {
            sidx[t * max_k + j] = s as i32;
        }
    }
    (sidx, slen, max_k)
}

#[allow(clippy::too_many_arguments)]
fn split_o_a_proj<B: Backend>(
    be: &B,
    lin: &Linear,
    o_groups: usize,
    g_rank: usize,
    g_in: usize,
    allocs: &mut Vec<DPtr>,
) -> Result<Vec<DevLinear>, String> {
    let mut out = Vec::with_capacity(o_groups);
    let stride = g_rank * g_in;
    match &lin.w {
        WeightStore::Bf16(b) if !be.is_exact() => {
            for grp in 0..o_groups {
                out.push(DevLinear::from_bf16_slice(be, &b[grp * stride..(grp + 1) * stride], g_rank, g_in, allocs)?);
            }
        }
        _ => {
            let f = lin.to_f32();
            for grp in 0..o_groups {
                out.push(DevLinear::from_f32_dense(be, &f[grp * stride..(grp + 1) * stride], g_rank, g_in, false, allocs)?);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_attn_be_fwd<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    q_rot: &[f32],
    kv_all: &[f32],
    attn_sink: &[f32],
    sidx: &[i32],
    slen: &[i32],
    max_k: usize,
    n_tok: usize,
    total_kv: usize,
    nh: usize,
    hd: usize,
    rd: usize,
    attn_scale: f32,
) -> BResult<(Vec<f32>, Vec<f32>)> {
    let nope = hd - rd;
    let mut q_nope = vec![0.0f32; n_tok * nh * nope];
    let mut q_rope = vec![0.0f32; n_tok * nh * rd];
    for row in 0..n_tok * nh {
        q_nope[row * nope..(row + 1) * nope].copy_from_slice(&q_rot[row * hd..row * hd + nope]);
        if rd > 0 {
            q_rope[row * rd..(row + 1) * rd].copy_from_slice(&q_rot[row * hd + nope..(row + 1) * hd]);
        }
    }
    let mut k_nope = vec![0.0f32; total_kv * nope];
    let mut k_pe = vec![0.0f32; total_kv * rd];
    for s in 0..total_kv {
        k_nope[s * nope..(s + 1) * nope].copy_from_slice(&kv_all[s * hd..s * hd + nope]);
        if rd > 0 {
            k_pe[s * rd..(s + 1) * rd].copy_from_slice(&kv_all[s * hd + nope..(s + 1) * hd]);
        }
    }
    let (mut ctx, mut lse) = {
        let d_qn = scratch.upload_slot(be, 0, &q_nope)?;
        let d_qr = if rd > 0 { scratch.upload_slot(be, 1, &q_rope)? } else { 0 };
        let d_kn = scratch.upload_slot(be, 2, &k_nope)?;
        let d_kp = if rd > 0 { scratch.upload_slot(be, 3, &k_pe)? } else { 0 };
        let d_v = scratch.upload_slot(be, 4, kv_all)?;
        let d_si = scratch.upload_slot(be, 5, sidx)?;
        let d_sl = scratch.upload_slot(be, 6, slen)?;
        let d_out = scratch.slot(be, 7, n_tok * nh * hd * 4)?;
        let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_kp, d_v, d_si, d_sl, d_out, d_lse,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
        )?;
        (
            download::<B, f32>(be, d_out, n_tok * nh * hd)?,
            download::<B, f32>(be, d_lse, n_tok * nh)?,
        )
    };
    v4_apply_attn_sink_fwd(&mut ctx, &mut lse, attn_sink, n_tok, nh, hd);
    Ok((ctx, lse))
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_forward_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    x: &[f32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    v4_csa_forward_infer_inner(be, scratch, cfg, rope_inv_freq, layer, global_li, x, 0, 0, n_tok, lora, lscale, cache)
}

#[allow(clippy::too_many_arguments)]
fn v4_csa_forward_infer_inner<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    x: &[f32],
    d_x_in: DPtr,
    d_out_dst: DPtr,
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    mut cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);
    let is_decode = start_pos > 0;
    let qsim = cfg.quant_act_sim;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let all_csa_dev = layer.q_a_proj.is_device()
        && layer.q_b_proj.is_device()
        && layer.kv_a_proj.is_device()
        && layer.o_a_proj.iter().all(|l| l.is_device())
        && layer.o_b_proj.is_device();

    let (d_x, d_q_lat_norm, d_qn, d_qr, d_inv_freq, q_rot_host, q_lat_norm_host, mut kv_new) = if all_csa_dev {
        let d_x = if d_x_in != 0 { d_x_in } else { scratch.upload_slot(be, 52, &x[..n_tok * h])? };
        let d_inv_freq = if rd > 0 {
            scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])?
        } else {
            0
        };
        let d_q_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
        let d_q_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
        layer.q_a_proj.forward_lora_dev(be, scratch, d_x, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
        be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;

        let d_q_raw = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
        let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
        layer.q_b_proj.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        let d_ones = scratch.ones(be, hd)?;
        be.rmsnorm_fwd(d_q_raw, d_ones, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
        let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
        let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, start_pos)?;

        let d_kv_raw = scratch.slot(be, 55, n_tok * hd * 4)?;
        let d_kv_norm = scratch.slot(be, 57, n_tok * hd * 4)?;
        layer.kv_a_proj.forward_lora_dev(be, scratch, d_x, d_kv_raw, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
        be.rmsnorm_fwd(d_kv_raw, layer.d_kv_a_norm, d_kv_norm, n_tok, hd, cfg.rms_norm_eps)?;
        let kv_new: Vec<f32> = download(be, d_kv_norm, n_tok * hd)?;
        (d_x, d_q_lat_norm, d_qn, d_qr, d_inv_freq, Vec::new(), Vec::new(), kv_new)
    } else {
        let q_lat = layer.q_a_proj.forward_lora(be, scratch, x, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
        let mut q_lat_norm = vec![0.0f32; n_tok * qr];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&q_lat, &layer.q_a_norm, n_tok, qr, cfg.rms_norm_eps, &mut q_lat_norm, &mut inv);
        let q_raw = layer.q_b_proj.forward_lora(be, scratch, &q_lat_norm, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
        let ones_hd = vec![1.0f32; hd];
        let mut q_rot = vec![0.0f32; n_tok * nh * hd];
        let mut q_inv = vec![0.0f32; n_tok * nh];
        rmsnorm_rows(&q_raw, &ones_hd, n_tok * nh, hd, cfg.rms_norm_eps, &mut q_rot, &mut q_inv);
        for t in 0..n_tok {
            rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
            for head in 0..nh {
                rope_apply_interleaved(&mut q_rot[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
            }
        }
        let kv_raw = layer.kv_a_proj.forward_lora(be, scratch, x, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
        let mut kv_new = vec![0.0f32; n_tok * hd];
        rmsnorm_rows(&kv_raw, &layer.kv_a_norm, n_tok, hd, cfg.rms_norm_eps, &mut kv_new, &mut inv);
        (0, 0, 0, 0, 0, q_rot, q_lat_norm, kv_new)
    };
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
        rope_apply_interleaved(&mut kv_new[t * hd + nope..(t + 1) * hd], &cos, &sin);
        if qsim && nope % 64 == 0 {
            fake_quant_fp8_e4m3_ue8m0(&mut kv_new[t * hd..t * hd + nope], 64);
        }
    }

    let (kv_all, sels) = if !is_decode {
        let kv_comp = if let Some(ref comp) = layer.compressor {
            let st = cache.as_deref_mut().and_then(|c| c.layers[global_li].comp_state.as_mut());
            comp.forward_prefill_dev(be, scratch, d_x, x, n_tok, rope_inv_freq, qsim, st, false)?.0
        } else {
            Vec::new()
        };
        let (q_idx, w_idx, gpu_scores, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
            (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
        {
            let ih = cfg.index_n_heads;
            let id = cfg.index_head_dim;
            let ist = cache.as_deref_mut().and_then(|c| c.layers[global_li].idx_comp_state.as_mut());
            let (ki, n_ic, _) = icomp.forward_prefill_dev(be, scratch, d_x, x, n_tok, rope_inv_freq, qsim, ist, false)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            if cfg.index_topk > 0 && n_ic > cfg.index_topk {
                let t_start = (cfg.index_topk + 1).saturating_mul(cr).saturating_sub(1).min(n_tok);
                let n_active = n_tok - t_start;
                if all_csa_dev && wq.is_device() && wp.is_device() && id.is_power_of_two() && id <= 1024 && n_active > 0 {
                    let d_qi = scratch.slot(be, 51, n_active * ih * id * 4)?;
                    let bf16_sc = scratch.ensure_bf16(be, n_active * qr.max(ih * id).max(h) * 2)?;
                    wq.forward_dev(be, bf16_sc, d_q_lat_norm + (t_start * qr * 4) as u64, d_qi, n_active)?;
                    be.ds_indexer_q_prep(d_qi, d_inv_freq, n_active, ih, id, rd, t_start, qsim)?;
                    let d_wi = scratch.slot(be, 57, n_active * ih * 4)?;
                    wp.forward_dev(be, bf16_sc, d_x + (t_start * h * 4) as u64, d_wi, n_active)?;
                    let d_ki = scratch.upload_slot(be, 43, &ki[..n_ic * id])?;
                    let d_sc = scratch.slot(be, 44, n_active * n_ic * 4)?;
                    be.ds_indexer_scores(d_qi, d_wi, d_ki, d_sc, t_start, n_tok, cr, ih, id, n_ic, wscale)?;
                    let sc: Vec<f32> = download(be, d_sc, n_active * n_ic)?;
                    (None, None, Some((sc, t_start, n_ic)), ki)
                } else {
                    let mut qi = if all_csa_dev && wq.is_device() {
                        let d_qi = scratch.slot(be, 51, n_tok * ih * id * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, n_tok * qr.max(ih * id) * 2)?;
                        wq.forward_dev(be, bf16_sc, d_q_lat_norm, d_qi, n_tok)?;
                        download(be, d_qi, n_tok * ih * id)?
                    } else if all_csa_dev {
                        let qln: Vec<f32> = download(be, d_q_lat_norm, n_tok * qr)?;
                        wq.forward(be, scratch, &qln, n_tok)?
                    } else {
                        wq.forward(be, scratch, &q_lat_norm_host, n_tok)?
                    };
                    for t in 0..n_tok {
                        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                        for head in 0..ih {
                            let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                            rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                            hadamard_transform(row);
                        }
                    }
                    if qsim && id % 32 == 0 {
                        fake_quant_fp4_e2m1_ue8m0(&mut qi);
                    }
                    let mut wi = if all_csa_dev && wp.is_device() {
                        let d_wi = scratch.slot(be, 57, n_tok * ih * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(ih) * 2)?;
                        wp.forward_dev(be, bf16_sc, d_x, d_wi, n_tok)?;
                        download(be, d_wi, n_tok * ih)?
                    } else if x.is_empty() && d_x != 0 {
                        let xh: Vec<f32> = download(be, d_x, n_tok * h)?;
                        wp.forward(be, scratch, &xh, n_tok)?
                    } else {
                        wp.forward(be, scratch, x, n_tok)?
                    };
                    for v in &mut wi {
                        *v *= wscale;
                    }
                    (Some(qi), Some(wi), None, ki)
                }
            } else {
                (None, None, None, ki)
            }
        } else {
            (None, None, None, Vec::new())
        };
        if let Some(ref mut c) = cache {
            let lc = &mut c.layers[global_li];
            let keep = n_tok.saturating_sub(win);
            for t in keep..n_tok {
                let slot = t % win;
                lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[t * hd..(t + 1) * hd]);
            }
            lc.compress_kv = kv_comp.clone();
            if layer.idx_compressor.is_some() {
                lc.idx_kv = k_idx_all.clone();
            }
        }
        let off = n_tok;
        let mut kv_cat = kv_new;
        kv_cat.extend_from_slice(&kv_comp);
        let has_idx = gpu_scores.is_some() || (q_idx.is_some() && w_idx.is_some());
        let mut sels = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let mut sel = Vec::new();
            v4_build_window_indices(win, t, false, &mut sel);
            if cr > 0 && !has_idx {
                let avail = (t + 1) / cr;
                sel.extend(off..off + avail);
            }
            sels.push(sel);
        }
        if cr > 0 {
            if let Some((ref sc, t_start, max_comp)) = gpu_scores {
                v4_select_indexer_topk_from_scores(sc, t_start, cr, max_comp, cfg.index_topk, off, &mut sels);
            } else if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
                v4_select_indexer_topk_prefill(
                    qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels,
                );
            }
        }
        (kv_cat, sels)
    } else {
        debug_assert_eq!(n_tok, 1);
        let pos = start_pos;
        let c = cache.ok_or("v4 decode requires CsaKvCache")?;
        let lc = &mut c.layers[global_li];
        let slot = pos % win;
        lc.win_kv[slot * hd..(slot + 1) * hd].copy_from_slice(&kv_new[..hd]);
        if let Some(ref comp) = layer.compressor {
            if let Some(nc) = comp.forward_step_dev(be, scratch, d_x, x, pos, rope_inv_freq, qsim, lc.comp_state.as_mut().unwrap())? {
                lc.compress_kv.extend_from_slice(&nc);
            }
        }
        let avail = if cr > 0 { (pos + 1) / cr } else { 0 };
        let mut sel = Vec::new();
        v4_build_window_indices(win, pos, true, &mut sel);
        let off = win;
        if cr > 0 {
            if let (Some(wq), Some(wp), Some(icomp)) =
                (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
            {
                let ih = cfg.index_n_heads;
                let id = cfg.index_head_dim;
                if let Some(nic) = icomp.forward_step_dev(be, scratch, d_x, x, pos, rope_inv_freq, qsim, lc.idx_comp_state.as_mut().unwrap())? {
                    lc.idx_kv.extend_from_slice(&nic);
                }
                if cfg.index_topk > 0 && avail > cfg.index_topk {
                    let mut qi = if all_csa_dev && wq.is_device() {
                        let d_qi = scratch.slot(be, 51, ih * id * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, qr.max(ih * id) * 2)?;
                        wq.forward_dev(be, bf16_sc, d_q_lat_norm, d_qi, 1)?;
                        download(be, d_qi, ih * id)?
                    } else if all_csa_dev {
                        let qln: Vec<f32> = download(be, d_q_lat_norm, qr)?;
                        wq.forward(be, scratch, &qln, 1)?
                    } else {
                        wq.forward(be, scratch, &q_lat_norm_host, 1)?
                    };
                    rope_cs(rope_inv_freq, pos, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[head * id..(head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                    if qsim && id % 32 == 0 {
                        fake_quant_fp4_e2m1_ue8m0(&mut qi);
                    }
                    let mut wi = if all_csa_dev && wp.is_device() {
                        let d_wi = scratch.slot(be, 57, ih * 4)?;
                        let bf16_sc = scratch.ensure_bf16(be, h.max(ih) * 2)?;
                        wp.forward_dev(be, bf16_sc, d_x, d_wi, 1)?;
                        download(be, d_wi, ih)?
                    } else if x.is_empty() && d_x != 0 {
                        let xh: Vec<f32> = download(be, d_x, h)?;
                        wp.forward(be, scratch, &xh, 1)?
                    } else {
                        wp.forward(be, scratch, x, 1)?
                    };
                    let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
                    for v in &mut wi {
                        *v *= wscale;
                    }
                    v4_select_indexer_topk(&qi, &wi, &lc.idx_kv, avail, ih, id, cfg.index_topk, off, &mut sel);
                } else {
                    for c_i in 0..avail {
                        sel.push(off + c_i);
                    }
                }
            } else {
                for c_i in 0..avail {
                    sel.push(off + c_i);
                }
            }
        }
        let mut kv_cat = lc.win_kv.clone();
        kv_cat.extend_from_slice(&lc.compress_kv[..avail * hd]);
        (kv_cat, vec![sel])
    };

    let total_kv = kv_all.len() / hd;
    let (sidx, slen, max_k) = pack_v4_sparse_indices(&sels);
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;

    if all_csa_dev {
        let d_kv_all = scratch.upload_slot(be, 4, &kv_all)?;
        let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
        let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
        be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
        let d_si = scratch.upload_slot(be, 5, &sidx)?;
        let d_sl = scratch.upload_slot(be, 6, &slen)?;
        let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
        let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
        be.ds_csa_attn_fwd(
            d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx, d_lse,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
        )?;
        be.ds_attn_sink_rope_bwd(d_ctx, d_lse, layer.d_attn_sink, d_inv_freq, n_tok, nh, nope, rd, start_pos)?;
        let d_o_lat = scratch.slot(be, 56, n_tok * o_in * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
        if n_tok == 1 || g == 1 {
            for grp in 0..g {
                layer.o_a_proj[grp].forward_dev(
                    be,
                    bf16_sc,
                    d_ctx + (grp * g_in * 4) as u64,
                    d_o_lat + (grp * g_rank * 4) as u64,
                    n_tok,
                )?;
            }
        } else {
            let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
            let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
            for grp in 0..g {
                be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
                layer.o_a_proj[grp].forward_dev(be, bf16_sc, d_x_grp, d_y_grp, n_tok)?;
                be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
            }
        }
        let d_attn_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 58, n_tok * h * 4)? };
        layer.o_b_proj.forward_lora_dev(be, scratch, d_o_lat, d_attn_out, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
        return if d_out_dst != 0 { Ok(Vec::new()) } else { download(be, d_attn_out, n_tok * h) };
    }

    let (mut ctx, _lse) = v4_csa_attn_be_fwd(
        be, scratch, &q_rot_host, &kv_all, &layer.attn_sink, &sidx, &slen, max_k, n_tok, total_kv, nh, hd, rd, attn_scale,
    )?;
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, start_pos + t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved_bwd(&mut ctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }
    let mut o_lat = vec![0.0f32; n_tok * o_in];
    for grp in 0..g {
        let mut x_grp = vec![0.0f32; n_tok * g_in];
        for t in 0..n_tok {
            x_grp[t * g_in..(t + 1) * g_in]
                .copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
        }
        let y_grp = layer.o_a_proj[grp].forward(be, scratch, &x_grp, n_tok)?;
        for t in 0..n_tok {
            o_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]
                .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
        }
    }
    layer.o_b_proj.forward_lora(be, scratch, &o_lat, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)
}

#[allow(clippy::type_complexity)]
fn v4_moe_forward<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    layer: &DevV4Layer,
    x: &[f32],
    tokens: &[u32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    v4_moe_forward_inner(be, scratch, cfg, layer, x, 0, 0, tokens, n_tok)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn v4_moe_forward_inner<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    layer: &DevV4Layer,
    x: &[f32],
    d_x_in: DPtr,
    d_out_dst: DPtr,
    tokens: &[u32],
    n_tok: usize,
) -> BResult<(Vec<f32>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    if n_tok == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    let h = cfg.hidden_size;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let all_dev = !layer.experts.is_empty()
        && layer.experts[0].is_device()
        && layer.shared_experts.as_ref().is_none_or(|s| s.is_device());
    let d_x_pre = if d_x_in != 0 {
        d_x_in
    } else if all_dev && layer.gate_weight.is_device() {
        scratch.upload_slot(be, 30, &x[..n_tok * h])?
    } else {
        0
    };
    let raw_logits = if d_x_pre != 0 && layer.gate_weight.is_device() {
        let d_logits = scratch.slot(be, 33, n_tok * e * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
        layer.gate_weight.forward_dev(be, bf16_sc, d_x_pre, d_logits, n_tok)?;
        download(be, d_logits, n_tok * e)?
    } else if x.is_empty() && d_x_pre != 0 {
        let xh: Vec<f32> = download(be, d_x_pre, n_tok * h)?;
        layer.gate_weight.forward(be, scratch, &xh, n_tok)?
    } else {
        layer.gate_weight.forward(be, scratch, x, n_tok)?
    };

    // Route on CPU (no per-layer cudaMalloc or 6.2 MB tid2eid H2D upload); e=256 takes <1 us/tok.
    let mut scores = vec![0.0f32; n_tok * e];
    for t in 0..n_tok {
        let lr = &raw_logits[t * e..(t + 1) * e];
        let sr = &mut scores[t * e..(t + 1) * e];
        match cfg.scoring_func {
            V4ScoringFunc::SqrtSoftplus => {
                for i in 0..e {
                    sr[i] = sqrtsoftplus(lr[i]);
                }
            }
            V4ScoringFunc::Sigmoid => {
                for i in 0..e {
                    sr[i] = sigmoid(lr[i]);
                }
            }
            V4ScoringFunc::Softmax => {
                let mx = lr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut se = 0.0f32;
                for i in 0..e {
                    sr[i] = (lr[i] - mx).exp();
                    se += sr[i];
                }
                let inv = 1.0 / se;
                for v in sr.iter_mut() {
                    *v *= inv;
                }
            }
        }
    }
    let mut indices = vec![0usize; n_tok * k];
    let mut weights = vec![0.0f32; n_tok * k];
    for t in 0..n_tok {
        let sr = &scores[t * e..(t + 1) * e];
        if let Some(ref tbl) = layer.tid2eid {
            let tid = tokens[t] as usize;
            for j in 0..k {
                let eid = (tbl[tid * k + j].rem_euclid(e as i64)) as usize;
                indices[t * k + j] = eid;
                weights[t * k + j] = sr[eid];
            }
        } else {
            let mut cands: Vec<(usize, f32)> = (0..e)
                .map(|i| (i, sr[i] + layer.e_score_correction_bias[i]))
                .collect();
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
            for j in 0..k {
                let eid = cands[j].0;
                indices[t * k + j] = eid;
                weights[t * k + j] = sr[eid];
            }
        }
        if cfg.norm_topk_prob && k > 1 {
            let sum: f32 = weights[t * k..(t + 1) * k].iter().sum();
            let denom = sum + 1e-20;
            for j in 0..k {
                weights[t * k + j] = (weights[t * k + j] / denom) * cfg.routed_scaling_factor;
            }
        } else {
            for j in 0..k {
                weights[t * k + j] *= cfg.routed_scaling_factor;
            }
        }
    }

    if n_tok == 1 && all_dev {
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |s| s.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = if d_x_pre != 0 { d_x_pre } else { scratch.upload_slot(be, 30, &x[..h])? };
        let d_g = scratch.slot(be, 31, max_im * 4)?;
        let d_u = scratch.slot(be, 32, max_im * 4)?;
        let d_y = scratch.slot(be, 33, h * 4)?;
        let d_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 34, h * 4)? };
        let bf16_sc = scratch.ensure_bf16(be, h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, 1, cfg.swiglu_limit)?;
        } else {
            be.memset0(d_out, h * 4)?;
        }
        for j in 0..k {
            let eid = indices[j];
            let w = weights[j];
            layer.experts[eid].forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_y, 1, cfg.swiglu_limit)?;
            be.ds_axpy(d_y, d_out, h, w)?;
        }
        if d_out_dst != 0 {
            return Ok((Vec::new(), indices, weights, raw_logits, scores));
        }
        let out = download(be, d_out, h)?;
        return Ok((out, indices, weights, raw_logits, scores));
    }

    if n_tok > 1 && all_dev {
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
        for t in 0..n_tok {
            for j in 0..k {
                buckets[indices[t * k + j]].push((t, weights[t * k + j]));
            }
        }
        let mut flat_idx: Vec<i32> = Vec::with_capacity(n_tok * k);
        let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut max_m_b = 0usize;
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let start = flat_idx.len();
            max_m_b = max_m_b.max(items.len());
            for &(t, w) in items {
                flat_idx.push(t as i32);
                flat_w.push(w);
            }
            spans.push((eid, start, items.len()));
        }
        let total_routed = flat_idx.len();
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |s| s.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = if d_x_pre != 0 { d_x_pre } else { scratch.upload_slot(be, 30, &x[..n_tok * h])? };
        let d_out = if d_out_dst != 0 { d_out_dst } else { scratch.slot(be, 34, n_tok * h * 4)? };
        let d_g = scratch.slot(be, 31, n_tok.max(max_m_b) * max_im * 4)?;
        let d_u = scratch.slot(be, 32, n_tok.max(max_m_b) * max_im * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, n_tok.max(max_m_b) * h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.forward_clamped_dev(be, bf16_sc, d_x, d_g, d_u, d_out, n_tok, cfg.swiglu_limit)?;
        } else {
            be.memset0(d_out, n_tok * h * 4)?;
        }
        if total_routed > 0 {
            let d_tok_idx = scratch.upload_slot(be, 37, &flat_idx)?;
            let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
            let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
            let d_y_pack = scratch.slot(be, 51, total_routed * h * 4)?;
            be.ds_gather_rows(d_x, d_tok_idx, 0, d_x_pack, total_routed, h)?;
            for (eid, start, m_b) in spans {
                let off = (start * h * 4) as u64;
                layer.experts[eid].forward_clamped_dev(
                    be, bf16_sc, d_x_pack + off, d_g, d_u, d_y_pack + off, m_b, cfg.swiglu_limit,
                )?;
            }
            be.ds_scatter_add_rows(d_y_pack, d_tok_idx, d_tok_w, d_out, total_routed, h)?;
        }
        if d_out_dst != 0 {
            return Ok((Vec::new(), indices, weights, raw_logits, scores));
        }
        let out = download(be, d_out, n_tok * h)?;
        return Ok((out, indices, weights, raw_logits, scores));
    }

    let mut out = if let Some(ref sh) = layer.shared_experts {
        sh.forward_clamped(be, scratch, x, n_tok, cfg.swiglu_limit)?
    } else {
        vec![0.0f32; n_tok * h]
    };
    if n_tok == 1 {
        let xt = &x[..h];
        for j in 0..k {
            let eid = indices[j];
            let w = weights[j];
            let y = layer.experts[eid].forward_clamped(be, scratch, xt, 1, cfg.swiglu_limit)?;
            for d in 0..h {
                out[d] += w * y[d];
            }
        }
    } else {
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
        for t in 0..n_tok {
            for j in 0..k {
                buckets[indices[t * k + j]].push((t, weights[t * k + j]));
            }
        }
        let mut x_pack = Vec::new();
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let m_b = items.len();
            x_pack.clear();
            x_pack.reserve(m_b * h);
            for &(t, _) in items {
                x_pack.extend_from_slice(&x[t * h..(t + 1) * h]);
            }
            let y_pack = layer.experts[eid].forward_clamped(be, scratch, &x_pack, m_b, cfg.swiglu_limit)?;
            for (bi, &(t, w)) in items.iter().enumerate() {
                let yr = &y_pack[bi * h..(bi + 1) * h];
                let or = &mut out[t * h..(t + 1) * h];
                for d in 0..h {
                    or[d] += w * yr[d];
                }
            }
        }
    }
    Ok((out, indices, weights, raw_logits, scores))
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    mut streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    lscale: f32,
    mut cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    if n_tok == 0 || layers.is_empty() {
        return Ok(streams);
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let h = cfg.hidden_size;
        let m = cfg.hc_mult;
        let hc_dim = m * h;
        let pdim = HyperConnection::param_dim(m);
        let mut d_cur = scratch.upload_slot(be, 70, &streams[..n_tok * hc_dim])?;
        let mut d_nxt = scratch.slot(be, 71, n_tok * hc_dim * 4)?;
        let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
        let d_x_norm = scratch.slot(be, 52, n_tok * h * 4)?;
        let d_sub_out = scratch.slot(be, 58, n_tok * h * 4)?;
        let d_proj = scratch.slot(be, 73, n_tok * pdim * 4)?;
        for (local_i, layer) in layers.iter().enumerate() {
            let global_li = range_start + local_i;
            let lora_l = lora.map(|v| &v[local_i]);

            // Attention mHC + RMSNorm + CSA
            let d_ones_hc = scratch.ones(be, hc_dim)?;
            be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.attn_hc.norm_eps)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
            layer.attn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
            let proj: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
            let (h_pre, h_post, h_res) = layer.attn_hc.compute_gates(&proj, n_tok);
            let d_h_pre = scratch.upload_slot(be, 74, &h_pre)?;
            let d_h_post = scratch.upload_slot(be, 75, &h_post)?;
            let d_h_res = scratch.upload_slot(be, 76, &h_res)?;
            be.ds_mhc_mix(d_cur, d_h_pre, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
            be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
            v4_csa_forward_infer_inner(
                be, scratch, cfg, &rope_inv_freqs[global_li], layer, global_li,
                &[], d_x_norm, d_sub_out, n_tok, lora_l, lscale, cache.as_deref_mut(),
            )?;
            be.ds_mhc_mix(d_cur, 0, d_h_post, d_h_res, d_sub_out, 0, d_nxt, n_tok, m, h)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);

            // FFN mHC + RMSNorm + MoE
            let d_ones_hc = scratch.ones(be, hc_dim)?;
            be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.ffn_hc.norm_eps)?;
            let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
            layer.ffn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
            let proj: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
            let (h_pre, h_post, h_res) = layer.ffn_hc.compute_gates(&proj, n_tok);
            let d_h_pre = scratch.upload_slot(be, 74, &h_pre)?;
            let d_h_post = scratch.upload_slot(be, 75, &h_post)?;
            let d_h_res = scratch.upload_slot(be, 76, &h_res)?;
            be.ds_mhc_mix(d_cur, d_h_pre, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
            be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
            v4_moe_forward_inner(be, scratch, cfg, layer, &[], d_x_norm, d_sub_out, tokens, n_tok)?;
            be.ds_mhc_mix(d_cur, 0, d_h_post, d_h_res, d_sub_out, 0, d_nxt, n_tok, m, h)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);
        }
        return download(be, d_cur, n_tok * hc_dim);
    }
    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = range_start + local_i;
        streams = v4_layer_forward_infer(
            be, scratch, cfg, &rope_inv_freqs[global_li], layer, global_li,
            streams, tokens, n_tok, lora.map(|v| &v[local_i]), lscale, cache.as_deref_mut(),
        )?;
    }
    Ok(streams)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_infer<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    global_li: usize,
    streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
    cache: Option<&mut CsaKvCache>,
) -> BResult<Vec<f32>> {
    let h = cfg.hidden_size;
    let mut x_norm = vec![0.0f32; n_tok * h];
    let mut inv = vec![0.0f32; n_tok];

    let (attn_in, _, h_post1, h_res1) = layer.attn_hc.pre_forward(&streams, n_tok);
    rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm, &mut inv);
    let attn_out = v4_csa_forward_infer(be, scratch, cfg, rope_inv_freq, layer, global_li, &x_norm, n_tok, lora, lscale, cache)?;
    let streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

    let (ffn_in, _, h_post2, h_res2) = layer.ffn_hc.pre_forward(&streams, n_tok);
    rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm, &mut inv);
    let (ffn_out, _, _, _, _) = v4_moe_forward(be, scratch, cfg, layer, &x_norm, tokens, n_tok)?;
    Ok(layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok))
}

struct V4Saved {
    attn_hc: HcSaved,
    attn_in: Vec<f32>,
    inv1: Vec<f32>,
    x_norm1: Vec<f32>,
    q_lat: Vec<f32>,
    q_lat_inv: Vec<f32>,
    q_lat_norm: Vec<f32>,
    q_raw: Vec<f32>,
    q_head_inv: Vec<f32>,
    q_rot: Vec<f32>,
    kv_raw: Vec<f32>,
    kv_inv: Vec<f32>,
    kv_all: Vec<f32>,
    n_comp: usize,
    comp_saved: Option<V4CompressorSaved>,
    sparse_idx: Vec<i32>,
    sparse_len: Vec<i32>,
    max_k: usize,
    ctx_sink: Vec<f32>,
    lse_sink: Vec<f32>,
    o_lat: Vec<f32>,
    ffn_hc: HcSaved,
    ffn_in: Vec<f32>,
    inv2: Vec<f32>,
    x_norm2: Vec<f32>,
    indices: Vec<usize>,
    weights: Vec<f32>,
    raw_logits: Vec<f32>,
    scores: Vec<f32>,
    lora_tmp_qa: Vec<f32>,
    lora_tmp_qb: Vec<f32>,
    lora_tmp_kva: Vec<f32>,
    lora_tmp_ob: Vec<f32>,
}

struct V4TrainSaved {
    hc_head: HcHeadSaved,
    layers: Vec<V4Saved>,
}

struct V4PipeSaved {
    hc_head: HcHeadSaved,
    stages: Vec<Vec<V4Saved>>,
}

#[inline]
fn v4_logaddexp_f32(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[allow(clippy::too_many_arguments)]
fn v4_hc_backward_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    hc: &HyperConnection,
    fn_dev: &DevLinear,
    saved: &HcSaved,
    d_streams_in: DPtr,
    d_y: DPtr,
    d_dstreams_out: DPtr,
    d_dsub_in: DPtr,
    d_dstreams_in: DPtr,
    n_tok: usize,
) -> BResult {
    let m = hc.hc_mult;
    let h = hc.hidden_size;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);
    let d_h_pre = scratch.upload_slot(be, 74, &saved.h_pre)?;
    let d_h_res = scratch.upload_slot(be, 76, &saved.h_res)?;
    let d_dh_pre = scratch.slot(be, 77, n_tok * m * 4)?;
    let d_dh_post = scratch.slot(be, 78, n_tok * m * 4)?;
    let d_dh_res = scratch.slot(be, 79, n_tok * m * m * 4)?;
    be.ds_mhc_bwd_mix(
        d_streams_in, d_y, d_dstreams_out, d_dsub_in, d_h_pre, d_h_res, d_dstreams_in,
        d_dh_pre, d_dh_post, d_dh_res, n_tok, m, h,
    )?;
    let dh_pre: Vec<f32> = download(be, d_dh_pre, n_tok * m)?;
    let dh_post: Vec<f32> = download(be, d_dh_post, n_tok * m)?;
    let dh_res: Vec<f32> = download(be, d_dh_res, n_tok * m * m)?;
    let dproj = hc.compute_dproj(saved, &dh_pre, &dh_post, &dh_res, n_tok);
    let d_dproj = scratch.upload_slot(be, 73, &dproj)?;
    let d_dnorm_x = scratch.slot(be, 95, n_tok * hc_dim * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    fn_dev.backward_dx_dev(be, bf16_sc, d_dproj, d_dnorm_x, n_tok, false)?;
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_bwd(d_streams_in, d_ones_hc, d_dnorm_x, d_dstreams_in, n_tok, hc_dim, hc.norm_eps, true)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    d_cur: DPtr,
    d_nxt: DPtr,
    streams_in_host: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
) -> BResult<V4Saved> {
    let h = cfg.hidden_size;
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let pdim = HyperConnection::param_dim(m);
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;

    let d_mid = scratch.slot(be, 96, n_tok * hc_dim * 4)?;
    let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
    let d_x_norm = scratch.slot(be, 52, n_tok * h * 4)?;
    let d_sub_out = scratch.slot(be, 58, n_tok * h * 4)?;
    let d_proj = scratch.slot(be, 73, n_tok * pdim * 4)?;
    let d_inv_freq = if rd > 0 { scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])? } else { 0 };

    // 1. Attention mHC pre + RMSNorm
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_fwd(d_cur, d_ones_hc, d_nxt, n_tok, hc_dim, layer.attn_hc.norm_eps)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    layer.attn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
    let proj1: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
    let (h_pre1, h_post1, h_res1, tr1) = layer.attn_hc.compute_gates_with_trace(&proj1, n_tok);
    let d_h_pre1 = scratch.upload_slot(be, 74, &h_pre1)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &h_post1)?;
    let d_h_res1 = scratch.upload_slot(be, 76, &h_res1)?;
    be.ds_mhc_mix(d_cur, d_h_pre1, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;

    // 2. Q / KV projections + RMSNorm + RoPE on GPU
    let d_q_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
    let d_q_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
    let lora_tmp_qa = layer.q_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_q_lat, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
    let q_lat: Vec<f32> = download(be, d_q_lat, n_tok * qr)?;
    be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;

    let d_q_raw = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    let lora_tmp_qb = layer.q_b_proj.forward_lora_dev_tmp(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_fwd(d_q_raw, d_ones_hd, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
    let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;

    let d_kv_raw = scratch.slot(be, 55, n_tok * hd * 4)?;
    let d_kv_norm = scratch.slot(be, 57, n_tok * hd * 4)?;
    let lora_tmp_kva = layer.kv_a_proj.forward_lora_dev_tmp(be, scratch, d_x_norm, d_kv_raw, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let kv_raw: Vec<f32> = download(be, d_kv_raw, n_tok * hd)?;
    be.rmsnorm_fwd(d_kv_raw, layer.d_kv_a_norm, d_kv_norm, n_tok, hd, cfg.rms_norm_eps)?;
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_kv_norm, n_tok, 1, nope, rd, 0, false, false)?;
    let kv_new: Vec<f32> = download(be, d_kv_norm, n_tok * hd)?;

    // 3. Compressor + Lightning Indexer
    let (kv_comp, n_comp, comp_saved) = if let Some(ref comp) = layer.compressor {
        let xh = if comp.wkv.is_device() && comp.wgate.is_device() { Vec::new() } else { download(be, d_x_norm, n_tok * h)? };
        comp.forward_prefill_dev(be, scratch, d_x_norm, &xh, n_tok, rope_inv_freq, false, None, true)?
    } else {
        (Vec::new(), 0, None)
    };
    let (q_idx, w_idx, gpu_scores, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
        (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
    {
        let ih = cfg.index_n_heads;
        let id = cfg.index_head_dim;
        if cfg.index_topk > 0 && n_comp > cfg.index_topk {
            let xh = if icomp.wkv.is_device() && icomp.wgate.is_device() { Vec::new() } else { download(be, d_x_norm, n_tok * h)? };
            let (ki, n_ic, _) = icomp.forward_prefill_dev(be, scratch, d_x_norm, &xh, n_tok, rope_inv_freq, false, None, false)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            let t_start = (cfg.index_topk + 1).saturating_mul(cr).saturating_sub(1).min(n_tok);
            let n_active = n_tok - t_start;
            if wq.is_device() && wp.is_device() && id.is_power_of_two() && id <= 1024 && n_active > 0 {
                let d_qi = scratch.slot(be, 51, n_active * ih * id * 4)?;
                let bf16_i = scratch.ensure_bf16(be, n_active * qr.max(ih * id).max(h) * 2)?;
                wq.forward_dev(be, bf16_i, d_q_lat_norm + (t_start * qr * 4) as u64, d_qi, n_active)?;
                be.ds_indexer_q_prep(d_qi, d_inv_freq, n_active, ih, id, rd, t_start, false)?;
                let d_wi = scratch.slot(be, 57, n_active * ih * 4)?;
                wp.forward_dev(be, bf16_i, d_x_norm + (t_start * h * 4) as u64, d_wi, n_active)?;
                let d_ki = scratch.upload_slot(be, 43, &ki[..n_ic * id])?;
                let d_sc = scratch.slot(be, 44, n_active * n_ic * 4)?;
                be.ds_indexer_scores(d_qi, d_wi, d_ki, d_sc, t_start, n_tok, cr, ih, id, n_ic, wscale)?;
                let sc: Vec<f32> = download(be, d_sc, n_active * n_ic)?;
                (None, None, Some((sc, t_start, n_ic)), ki)
            } else {
                let qln: Vec<f32> = download(be, d_q_lat_norm, n_tok * qr)?;
                let mut qi = wq.forward(be, scratch, &qln, n_tok)?;
                let (mut cos, mut sin) = (vec![0.0f32; rd / 2], vec![0.0f32; rd / 2]);
                for t in 0..n_tok {
                    rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                    for head in 0..ih {
                        let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                        rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                        hadamard_transform(row);
                    }
                }
                let xh = if xh.is_empty() { download(be, d_x_norm, n_tok * h)? } else { xh };
                let mut wi = wp.forward(be, scratch, &xh, n_tok)?;
                for v in &mut wi {
                    *v *= wscale;
                }
                (Some(qi), Some(wi), None, ki)
            }
        } else {
            (None, None, None, Vec::new())
        }
    } else {
        (None, None, None, Vec::new())
    };
    let off = n_tok;
    let mut kv_all = kv_new;
    kv_all.extend_from_slice(&kv_comp);
    let has_idx = gpu_scores.is_some() || (q_idx.is_some() && w_idx.is_some());
    let mut sels = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut sel = Vec::new();
        v4_build_window_indices(win, t, false, &mut sel);
        if cr > 0 && !has_idx {
            let avail = (t + 1) / cr;
            sel.extend(off..off + avail);
        }
        sels.push(sel);
    }
    if cr > 0 {
        if let Some((ref sc, t_start, max_comp)) = gpu_scores {
            v4_select_indexer_topk_from_scores(sc, t_start, cr, max_comp, cfg.index_topk, off, &mut sels);
        } else if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
            v4_select_indexer_topk_prefill(qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels);
        }
    }
    let (sparse_idx, sparse_len, max_k) = pack_v4_sparse_indices(&sels);
    let total_kv = n_tok + n_comp;

    // 4. CSA attention + sink + inv RoPE + O proj on GPU
    let d_kv_all = scratch.upload_slot(be, 4, &kv_all)?;
    let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
    let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
    let d_si = scratch.upload_slot(be, 5, &sparse_idx)?;
    let d_sl = scratch.upload_slot(be, 6, &sparse_len)?;
    let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_lse = scratch.slot(be, 8, n_tok * nh * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx, d_lse,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, max_k, attn_scale,
    )?;
    be.ds_attn_sink_rope_bwd(d_ctx, d_lse, layer.d_attn_sink, d_inv_freq, n_tok, nh, nope, rd, 0)?;
    let mut lse_sink: Vec<f32> = download(be, d_lse, n_tok * nh)?;
    for t in 0..n_tok {
        for head in 0..nh {
            lse_sink[t * nh + head] = v4_logaddexp_f32(lse_sink[t * nh + head], layer.attn_sink[head]);
        }
    }
    let d_o_lat = scratch.slot(be, 56, n_tok * o_in * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_ctx + (grp * g_in * 4) as u64, d_o_lat + (grp * g_rank * 4) as u64, n_tok)?;
        }
    } else {
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_x_grp, d_y_grp, n_tok)?;
            be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
        }
    }
    let lora_tmp_ob = layer.o_b_proj.forward_lora_dev_tmp(be, scratch, d_o_lat, d_sub_out, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
    let attn_out_host: Vec<f32> = download(be, d_sub_out, n_tok * h)?;
    be.ds_mhc_mix(d_cur, 0, d_h_post1, d_h_res1, d_sub_out, 0, d_mid, n_tok, m, h)?;
    let attn_hc_saved = HcSaved::from_gpu(streams_in_host, h_pre1, h_post1, h_res1, tr1, attn_out_host);

    // 5. FFN mHC pre + RMSNorm + MoE + post on GPU
    let d_ones_hc = scratch.ones(be, hc_dim)?;
    be.rmsnorm_fwd(d_mid, d_ones_hc, d_nxt, n_tok, hc_dim, layer.ffn_hc.norm_eps)?;
    let bf16_sc = scratch.ensure_bf16(be, n_tok * hc_dim.max(pdim) * 2)?;
    layer.ffn_hc_fn.forward_dev(be, bf16_sc, d_nxt, d_proj, n_tok)?;
    let proj2: Vec<f32> = download(be, d_proj, n_tok * pdim)?;
    let (h_pre2, h_post2, h_res2, tr2) = layer.ffn_hc.compute_gates_with_trace(&proj2, n_tok);
    let d_h_pre2 = scratch.upload_slot(be, 74, &h_pre2)?;
    let d_h_post2 = scratch.upload_slot(be, 75, &h_post2)?;
    let d_h_res2 = scratch.upload_slot(be, 76, &h_res2)?;
    be.ds_mhc_mix(d_mid, d_h_pre2, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm, n_tok, h, cfg.rms_norm_eps)?;
    let (_, indices, weights, raw_logits, scores) = v4_moe_forward_inner(be, scratch, cfg, layer, &[], d_x_norm, d_sub_out, tokens, n_tok)?;
    let ffn_out_host: Vec<f32> = download(be, d_sub_out, n_tok * h)?;
    be.ds_mhc_mix(d_mid, 0, d_h_post2, d_h_res2, d_sub_out, 0, d_nxt, n_tok, m, h)?;
    // Leave large/cheap-to-recompute tensors empty; backward recomputes them on GPU.
    let ffn_hc_saved = HcSaved::from_gpu(Vec::new(), h_pre2, h_post2, h_res2, tr2, ffn_out_host);

    Ok(V4Saved {
        attn_hc: attn_hc_saved,
        attn_in: Vec::new(), inv1: Vec::new(), x_norm1: Vec::new(),
        q_lat, q_lat_inv: Vec::new(), q_lat_norm: Vec::new(),
        q_raw: Vec::new(), q_head_inv: Vec::new(), q_rot: Vec::new(),
        kv_raw, kv_inv: Vec::new(), kv_all, n_comp, comp_saved,
        sparse_idx, sparse_len, max_k, ctx_sink: Vec::new(), lse_sink, o_lat: Vec::new(),
        ffn_hc: ffn_hc_saved,
        ffn_in: Vec::new(), inv2: Vec::new(), x_norm2: Vec::new(),
        indices, weights, raw_logits, scores,
        lora_tmp_qa, lora_tmp_qb, lora_tmp_kva, lora_tmp_ob,
    })
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_backward_train_dev<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    s: &V4Saved,
    d_dstreams_out: DPtr,
    d_dstreams_in: DPtr,
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    mut grad: Option<&mut CsaLoraLayer>,
    lscale: f32,
) -> BResult {
    let h = cfg.hidden_size;
    let m = cfg.hc_mult;
    let hc_dim = m * h;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let total_kv = n_tok + s.n_comp;

    let d_inv_freq = if rd > 0 { scratch.upload_slot(be, 59, &rope_inv_freq[..rd / 2])? } else { 0 };
    let d_st1 = scratch.upload_slot(be, 80, &s.attn_hc.streams_in)?;
    let d_attn_out = scratch.upload_slot(be, 83, &s.attn_hc.sublayer_out)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &s.attn_hc.h_post)?;
    let d_h_res1 = scratch.upload_slot(be, 76, &s.attn_hc.h_res)?;
    let d_st2 = scratch.slot(be, 70, n_tok * hc_dim * 4)?;
    be.ds_mhc_mix(d_st1, 0, d_h_post1, d_h_res1, d_attn_out, 0, d_st2, n_tok, m, h)?;

    // 1. FFN / MoE backward on GPU
    let d_h_pre2 = scratch.upload_slot(be, 74, &s.ffn_hc.h_pre)?;
    let d_h_post2 = scratch.upload_slot(be, 75, &s.ffn_hc.h_post)?;
    let d_ffn_out = scratch.upload_slot(be, 71, &s.ffn_hc.sublayer_out)?;
    let d_dsub_out = scratch.slot(be, 85, n_tok * h * 4)?;
    let d_sub_in = scratch.slot(be, 72, n_tok * h * 4)?;
    let d_x_norm2 = scratch.slot(be, 52, n_tok * h * 4)?;
    be.ds_mhc_mix(d_dstreams_out, d_h_post2, 0, 0, 0, d_dsub_out, 0, n_tok, m, h)?;
    be.ds_mhc_mix(d_st2, d_h_pre2, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_post_ln, d_x_norm2, n_tok, h, cfg.rms_norm_eps)?;

    let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
    for t in 0..n_tok {
        for j in 0..k {
            buckets[s.indices[t * k + j]].push((t, j, s.weights[t * k + j]));
        }
    }
    let mut flat_tok: Vec<i32> = Vec::with_capacity(n_tok * k);
    let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
    let mut flat_slot: Vec<usize> = Vec::with_capacity(n_tok * k);
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut max_m_b = 0usize;
    for (eid, items) in buckets.iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let start = flat_tok.len();
        max_m_b = max_m_b.max(items.len());
        for &(t, j, w) in items {
            flat_tok.push(t as i32);
            flat_w.push(w);
            flat_slot.push(t * k + j);
        }
        spans.push((eid, start, items.len()));
    }
    let total_routed = flat_tok.len();
    let max_im = layer.shared_experts.as_ref().map_or(0, |sh| sh.gate_proj.out_dim).max(layer.experts[0].gate_proj.out_dim);
    let d_dx_norm2 = scratch.slot(be, 34, n_tok * h * 4)?;
    let work_m = n_tok.max(max_m_b);
    let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
    let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
    let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
    let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
    let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
    let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
    if let Some(ref sh) = layer.shared_experts {
        sh.backward_clamped_dev(be, bf16_sc, d_x_norm2, d_dsub_out, d_g, d_u, d_act, d_dg, d_du, d_dx_norm2, n_tok, cfg.swiglu_limit, false)?;
    } else {
        be.memset0(d_dx_norm2, n_tok * h * 4)?;
    }
    let mut dw_all = vec![0.0f32; n_tok * k];
    if total_routed > 0 {
        let d_tok_idx = scratch.upload_slot(be, 37, &flat_tok)?;
        let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
        let d_dw = scratch.slot(be, 39, total_routed * 4)?;
        let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
        let d_sd_pack = scratch.slot(be, 51, total_routed * h * 4)?;
        let d_y_tmp = scratch.slot(be, 27, max_m_b * h * 4)?;
        let d_dx_tmp = scratch.slot(be, 28, max_m_b * h * 4)?;
        be.ds_gather_rows(d_x_norm2, d_tok_idx, 0, d_x_pack, total_routed, h)?;
        be.ds_gather_rows(d_dsub_out, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
        for (eid, start, m_b) in spans {
            let row_off = (start * h * 4) as u64;
            let idx_off = (start * 4) as u64;
            layer.experts[eid].forward_and_backward_clamped_dev(
                be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, cfg.swiglu_limit,
            )?;
            be.ds_row_dot_gather(d_dsub_out, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
            be.ds_scatter_add_rows(d_dx_tmp, d_tok_idx + idx_off, 0, d_dx_norm2, m_b, h)?;
        }
        let dw_flat: Vec<f32> = download(be, d_dw, total_routed)?;
        for (i, &slot) in flat_slot.iter().enumerate() {
            dw_all[slot] = dw_flat[i];
        }
    }
    let mut dgate_l = vec![0.0f32; n_tok * e];
    let mut dsc = vec![0.0f32; k];
    for t in 0..n_tok {
        let dw = &dw_all[t * k..(t + 1) * k];
        let sc_row = &s.scores[t * e..(t + 1) * e];
        let lr_row = &s.raw_logits[t * e..(t + 1) * e];
        if cfg.norm_topk_prob && k > 1 {
            let sum_s: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]]).sum();
            let denom = sum_s + 1e-20;
            let dot_ws: f32 = (0..k).map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[s.indices[t * k + j]] / denom)).sum();
            for j in 0..k {
                dsc[j] = (dw[j] * cfg.routed_scaling_factor - dot_ws) / denom;
            }
        } else {
            for j in 0..k {
                dsc[j] = dw[j] * cfg.routed_scaling_factor;
            }
        }
        let dl = &mut dgate_l[t * e..(t + 1) * e];
        match cfg.scoring_func {
            V4ScoringFunc::SqrtSoftplus => {
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    dl[eid] += dsc[j] * sqrtsoftplus_grad(lr_row[eid]);
                }
            }
            V4ScoringFunc::Sigmoid => {
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    let sv = sc_row[eid];
                    dl[eid] += dsc[j] * sv * (1.0 - sv);
                }
            }
            V4ScoringFunc::Softmax => {
                let dot_p: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]] * dsc[j]).sum();
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    dl[eid] += sc_row[eid] * dsc[j];
                }
                for eid in 0..e {
                    dl[eid] -= sc_row[eid] * dot_p;
                }
            }
        }
    }
    if layer.gate_weight.is_device() {
        let d_dgate_l = scratch.upload_slot(be, 94, &dgate_l)?;
        let bf16_g = scratch.ensure_bf16(be, n_tok * h.max(e) * 2)?;
        layer.gate_weight.backward_dx_dev(be, bf16_g, d_dgate_l, d_dx_norm2, n_tok, true)?;
    } else {
        let mut dx2: Vec<f32> = download(be, d_dx_norm2, n_tok * h)?;
        layer.gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx2)?;
        upload(be, d_dx_norm2, &dx2)?;
    }
    let d_dsub_in = scratch.slot(be, 84, n_tok * h * 4)?;
    be.rmsnorm_bwd(d_sub_in, layer.d_post_ln, d_dx_norm2, d_dsub_in, n_tok, h, cfg.rms_norm_eps, false)?;
    let d_dstreams_mid = scratch.slot(be, 82, n_tok * hc_dim * 4)?;
    v4_hc_backward_dev(be, scratch, &layer.ffn_hc, &layer.ffn_hc_fn, &s.ffn_hc, d_st2, d_ffn_out, d_dstreams_out, d_dsub_in, d_dstreams_mid, n_tok)?;

    // 2. Recompute CSA activations on GPU (avoids saving/transferring multi-GB q_raw/q_rot/ctx_sink/o_lat)
    let d_h_pre1 = scratch.upload_slot(be, 74, &s.attn_hc.h_pre)?;
    let d_h_post1 = scratch.upload_slot(be, 75, &s.attn_hc.h_post)?;
    be.ds_mhc_mix(d_dstreams_mid, d_h_post1, 0, 0, 0, d_dsub_out, 0, n_tok, m, h)?;
    be.ds_mhc_mix(d_st1, d_h_pre1, 0, 0, 0, d_sub_in, 0, n_tok, m, h)?;
    let d_x_norm1 = scratch.slot(be, 86, n_tok * h * 4)?;
    be.rmsnorm_fwd(d_sub_in, layer.d_input_ln, d_x_norm1, n_tok, h, cfg.rms_norm_eps)?;
    let d_q_lat = scratch.upload_slot(be, 87, &s.q_lat)?;
    let d_q_lat_norm = scratch.slot(be, 88, n_tok * qr * 4)?;
    be.rmsnorm_fwd(d_q_lat, layer.d_q_a_norm, d_q_lat_norm, n_tok, qr, cfg.rms_norm_eps)?;
    let d_q_raw = scratch.slot(be, 89, n_tok * nh * hd * 4)?;
    layer.q_b_proj.forward_lora_dev(be, scratch, d_q_lat_norm, d_q_raw, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let d_q_norm = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_fwd(d_q_raw, d_ones_hd, d_q_norm, n_tok * nh, hd, cfg.rms_norm_eps)?;
    let d_qn = scratch.slot(be, 0, n_tok * nh * nope * 4)?;
    let d_qr = if rd > 0 { scratch.slot(be, 1, n_tok * nh * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_q_norm, d_inv_freq, d_qn, d_qr, n_tok, nh, nope, rd, 0)?;

    let d_kv_all = scratch.upload_slot(be, 4, &s.kv_all)?;
    let d_kn = scratch.slot(be, 2, total_kv * nope * 4)?;
    let d_kp = if rd > 0 { scratch.slot(be, 3, total_kv * rd * 4)? } else { 0 };
    be.ds_rope_interleaved_split(d_kv_all, 0, d_kn, d_kp, total_kv, 1, nope, rd, 0)?;
    let d_si = scratch.upload_slot(be, 8, &s.sparse_idx)?;
    let d_sl = scratch.upload_slot(be, 9, &s.sparse_len)?;
    let d_ctx_sink = scratch.slot(be, 15, n_tok * nh * hd * 4)?;
    let d_lse_raw = scratch.slot(be, 5, n_tok * nh * 4)?;
    be.ds_csa_attn_fwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_si, d_sl, d_ctx_sink, d_lse_raw,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
    )?;
    be.ds_attn_sink_rope_bwd(d_ctx_sink, d_lse_raw, layer.d_attn_sink, 0, n_tok, nh, nope, rd, 0)?;
    let d_ctx = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    be.ds_copy_2d(d_ctx_sink, d_ctx, n_tok * nh, hd, hd, hd)?;
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_ctx, n_tok, nh, nope, rd, 0, true, false)?;
    let d_o_lat = scratch.slot(be, 93, n_tok * o_in * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_ctx + (grp * g_in * 4) as u64, d_o_lat + (grp * g_rank * 4) as u64, n_tok)?;
        }
    } else {
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_ctx + (grp * g_in * 4) as u64, d_x_grp, n_tok, g_in, nh * hd, g_in)?;
            layer.o_a_proj[grp].forward_dev(be, bf16_o, d_x_grp, d_y_grp, n_tok)?;
            be.ds_copy_2d(d_y_grp, d_o_lat + (grp * g_rank * 4) as u64, n_tok, g_rank, g_rank, o_in)?;
        }
    }

    // 3. O proj + CSA attention + KV/Q proj backward on GPU
    let d_do_lat = scratch.slot(be, 92, n_tok * o_in * 4)?;
    layer.o_b_proj.backward_lora_dev(
        be, scratch, d_o_lat, d_dsub_out, d_do_lat, n_tok, &s.lora_tmp_ob,
        lora.and_then(|l| l.o_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.o_b.as_mut()),
        lscale, false,
    )?;
    let d_dctx = scratch.slot(be, 91, n_tok * nh * hd * 4)?;
    let bf16_o = scratch.ensure_bf16(be, n_tok * g_in.max(g_rank) * 2)?;
    if n_tok == 1 || g == 1 {
        for grp in 0..g {
            layer.o_a_proj[grp].backward_dx_dev(be, bf16_o, d_do_lat + (grp * g_rank * 4) as u64, d_dctx + (grp * g_in * 4) as u64, n_tok, false)?;
        }
    } else {
        let d_y_grp = scratch.slot(be, 57, n_tok * g_rank * 4)?;
        let d_x_grp = scratch.slot(be, 51, n_tok * g_in * 4)?;
        for grp in 0..g {
            be.ds_copy_2d(d_do_lat + (grp * g_rank * 4) as u64, d_y_grp, n_tok, g_rank, o_in, g_rank)?;
            layer.o_a_proj[grp].backward_dx_dev(be, bf16_o, d_y_grp, d_x_grp, n_tok, false)?;
            be.ds_copy_2d(d_x_grp, d_dctx + (grp * g_in * 4) as u64, n_tok, g_in, g_in, nh * hd)?;
        }
    }
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_dctx, n_tok, nh, nope, rd, 0, false, false)?;

    let d_lse_sink = scratch.upload_slot(be, 6, &s.lse_sink)?;
    let d_dqn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
    let d_dqr = if rd > 0 { scratch.slot(be, 11, n_tok * nh * rd * 4)? } else { 0 };
    let d_dkn = scratch.zero_slot(be, 12, total_kv * nope * 4)?;
    let d_dkp = if rd > 0 { scratch.zero_slot(be, 13, total_kv * rd * 4)? } else { 0 };
    let d_dv = scratch.zero_slot(be, 14, total_kv * hd * 4)?;
    be.ds_csa_attn_bwd(
        d_qn, d_qr, d_kn, d_kp, d_kv_all, d_ctx_sink, d_lse_sink, d_dctx, d_si, d_sl,
        d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
        n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
    )?;
    be.ds_rope_interleaved_merge(d_dkn, d_dkp, 0, d_dv, total_kv, 1, nope, rd, 0, false, true)?;

    let d_dx_norm1 = scratch.slot(be, 90, n_tok * h * 4)?;
    if let (Some(comp), Some(cs)) = (&layer.compressor, &s.comp_saved) {
        let dkv_comp: Vec<f32> = if s.n_comp > 0 {
            download(be, d_dv + (n_tok * hd * 4) as u64, s.n_comp * hd)?
        } else {
            Vec::new()
        };
        comp.backward_dev(be, scratch, cs, &dkv_comp, rope_inv_freq, d_dx_norm1, false)?;
    } else {
        be.memset0(d_dx_norm1, n_tok * h * 4)?;
    }
    be.ds_rope_interleaved_merge(0, 0, d_inv_freq, d_dv, n_tok, 1, nope, rd, 0, true, false)?;
    let d_kv_raw = scratch.upload_slot(be, 55, &s.kv_raw)?;
    let d_dkv_raw = scratch.slot(be, 57, n_tok * hd * 4)?;
    be.rmsnorm_bwd(d_kv_raw, layer.d_kv_a_norm, d_dv, d_dkv_raw, n_tok, hd, cfg.rms_norm_eps, false)?;
    layer.kv_a_proj.backward_lora_dev(
        be, scratch, d_x_norm1, d_dkv_raw, d_dx_norm1, n_tok, &s.lora_tmp_kva,
        lora.and_then(|l| l.kv_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
        lscale, true,
    )?;

    let d_dq_rot = scratch.slot(be, 50, n_tok * nh * hd * 4)?;
    let d_dq_raw = scratch.slot(be, 51, n_tok * nh * hd * 4)?;
    be.ds_rope_interleaved_merge(d_dqn, d_dqr, d_inv_freq, d_dq_rot, n_tok, nh, nope, rd, 0, true, false)?;
    let d_ones_hd = scratch.ones(be, hd)?;
    be.rmsnorm_bwd(d_q_raw, d_ones_hd, d_dq_rot, d_dq_raw, n_tok * nh, hd, cfg.rms_norm_eps, false)?;
    let d_dq_lat_norm = scratch.slot(be, 54, n_tok * qr * 4)?;
    layer.q_b_proj.backward_lora_dev(
        be, scratch, d_q_lat_norm, d_dq_raw, d_dq_lat_norm, n_tok, &s.lora_tmp_qb,
        lora.and_then(|l| l.q_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_b.as_mut()),
        lscale, false,
    )?;
    let d_dq_lat = scratch.slot(be, 53, n_tok * qr * 4)?;
    be.rmsnorm_bwd(d_q_lat, layer.d_q_a_norm, d_dq_lat_norm, d_dq_lat, n_tok, qr, cfg.rms_norm_eps, false)?;
    layer.q_a_proj.backward_lora_dev(
        be, scratch, d_x_norm1, d_dq_lat, d_dx_norm1, n_tok, &s.lora_tmp_qa,
        lora.and_then(|l| l.q_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_a.as_mut()),
        lscale, true,
    )?;

    be.rmsnorm_bwd(d_sub_in, layer.d_input_ln, d_dx_norm1, d_dsub_in, n_tok, h, cfg.rms_norm_eps, false)?;
    v4_hc_backward_dev(be, scratch, &layer.attn_hc, &layer.attn_hc_fn, &s.attn_hc, d_st1, d_attn_out, d_dstreams_mid, d_dsub_in, d_dstreams_in, n_tok)
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    mut streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    lscale: f32,
) -> BResult<(Vec<f32>, Vec<V4Saved>)> {
    let mut saved = Vec::with_capacity(layers.len());
    if n_tok == 0 || layers.is_empty() {
        return Ok((streams, saved));
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        let mut d_cur = scratch.upload_slot(be, 70, &streams[..n_tok * hc_dim])?;
        let mut d_nxt = scratch.slot(be, 71, n_tok * hc_dim * 4)?;
        let mut cur_host = streams;
        for (local_i, layer) in layers.iter().enumerate() {
            let global_li = range_start + local_i;
            let s = v4_layer_forward_train_dev(
                be, scratch, cfg, &rope_inv_freqs[global_li], layer,
                d_cur, d_nxt, cur_host, tokens, n_tok, lora.map(|v| &v[local_i]), lscale,
            )?;
            saved.push(s);
            cur_host = download(be, d_nxt, n_tok * hc_dim)?;
            std::mem::swap(&mut d_cur, &mut d_nxt);
        }
        return Ok((cur_host, saved));
    }
    for (local_i, layer) in layers.iter().enumerate() {
        let global_li = range_start + local_i;
        let (st_out, s) = v4_layer_forward_train(
            be, scratch, cfg, &rope_inv_freqs[global_li], layer,
            streams, tokens, n_tok, lora.map(|v| &v[local_i]), lscale,
        )?;
        streams = st_out;
        saved.push(s);
    }
    Ok((streams, saved))
}

#[allow(clippy::too_many_arguments)]
fn v4_run_layers_backward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freqs: &[Vec<f32>],
    layers: &[DevV4Layer],
    range_start: usize,
    saved: &[V4Saved],
    mut dstreams: Vec<f32>,
    n_tok: usize,
    lora: Option<&[CsaLoraLayer]>,
    grads: &mut [CsaLoraLayer],
    lscale: f32,
    need_out: bool,
) -> BResult<Vec<f32>> {
    if n_tok == 0 || layers.is_empty() {
        return Ok(dstreams);
    }
    if layers.iter().all(|l| l.is_full_dev()) {
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        let d_ds = scratch.upload_slot(be, 81, &dstreams[..n_tok * hc_dim])?;
        for local_i in (0..layers.len()).rev() {
            let global_li = range_start + local_i;
            v4_layer_backward_train_dev(
                be, scratch, cfg, &rope_inv_freqs[global_li], &layers[local_i],
                &saved[local_i], d_ds, d_ds, n_tok,
                lora.map(|v| &v[local_i]), Some(&mut grads[local_i]), lscale,
            )?;
        }
        return if need_out { download(be, d_ds, n_tok * hc_dim) } else { Ok(Vec::new()) };
    }
    for local_i in (0..layers.len()).rev() {
        let global_li = range_start + local_i;
        dstreams = v4_layer_backward_train(
            be, scratch, cfg, &rope_inv_freqs[global_li], &layers[local_i],
            &saved[local_i], &dstreams, n_tok,
            lora.map(|v| &v[local_i]), Some(&mut grads[local_i]), lscale,
        )?;
    }
    Ok(dstreams)
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_forward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    streams: Vec<f32>,
    tokens: &[u32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    lscale: f32,
) -> BResult<(Vec<f32>, V4Saved)> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let win = cfg.sliding_window;
    let cr = layer.compress_ratio;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let (attn_in, _, h_post1, h_res1, attn_hc_opt) = layer.attn_hc.pre_forward_inner(&streams, n_tok, true);
    let mut attn_hc_saved = attn_hc_opt.unwrap();
    let mut x_norm1 = vec![0.0f32; n_tok * h];
    let mut inv1 = vec![0.0f32; n_tok];
    rmsnorm_rows(&attn_in, &layer.input_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm1, &mut inv1);

    let q_lat = layer.q_a_proj.forward_lora(be, scratch, &x_norm1, n_tok, lora.and_then(|l| l.q_a.as_ref()), lscale)?;
    let mut q_lat_norm = vec![0.0f32; n_tok * qr];
    let mut q_lat_inv = vec![0.0f32; n_tok];
    rmsnorm_rows(&q_lat, &layer.q_a_norm, n_tok, qr, cfg.rms_norm_eps, &mut q_lat_norm, &mut q_lat_inv);
    let q_raw = layer.q_b_proj.forward_lora(be, scratch, &q_lat_norm, n_tok, lora.and_then(|l| l.q_b.as_ref()), lscale)?;
    let ones_hd = vec![1.0f32; hd];
    let mut q_rot = vec![0.0f32; n_tok * nh * hd];
    let mut q_head_inv = vec![0.0f32; n_tok * nh];
    rmsnorm_rows(&q_raw, &ones_hd, n_tok * nh, hd, cfg.rms_norm_eps, &mut q_rot, &mut q_head_inv);
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved(&mut q_rot[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let kv_raw = layer.kv_a_proj.forward_lora(be, scratch, &x_norm1, n_tok, lora.and_then(|l| l.kv_a.as_ref()), lscale)?;
    let mut kv_new = vec![0.0f32; n_tok * hd];
    let mut kv_inv = vec![0.0f32; n_tok];
    rmsnorm_rows(&kv_raw, &layer.kv_a_norm, n_tok, hd, cfg.rms_norm_eps, &mut kv_new, &mut kv_inv);
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        rope_apply_interleaved(&mut kv_new[t * hd + nope..(t + 1) * hd], &cos, &sin);
    }

    let (kv_comp, n_comp, comp_saved) = if let Some(ref comp) = layer.compressor {
        comp.forward_prefill(be, scratch, &x_norm1, n_tok, rope_inv_freq, false, None, true)?
    } else {
        (Vec::new(), 0, None)
    };
    let (q_idx, w_idx, k_idx_all) = if let (Some(wq), Some(wp), Some(icomp)) =
        (&layer.idx_wq, &layer.idx_weights, &layer.idx_compressor)
    {
        let ih = cfg.index_n_heads;
        let id = cfg.index_head_dim;
        if cfg.index_topk > 0 && n_comp > cfg.index_topk {
            let mut qi = wq.forward(be, scratch, &q_lat_norm, n_tok)?;
            for t in 0..n_tok {
                rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
                for head in 0..ih {
                    let row = &mut qi[(t * ih + head) * id..(t * ih + head + 1) * id];
                    rope_apply_interleaved(&mut row[id - rd..], &cos, &sin);
                    hadamard_transform(row);
                }
            }
            let (ki, _, _) = icomp.forward_prefill(be, scratch, &x_norm1, n_tok, rope_inv_freq, false, None, false)?;
            let mut wi = wp.forward(be, scratch, &x_norm1, n_tok)?;
            let wscale = (id as f32).sqrt().recip() * (ih as f32).sqrt().recip();
            for v in &mut wi {
                *v *= wscale;
            }
            (Some(qi), Some(wi), ki)
        } else {
            (None, None, Vec::new())
        }
    } else {
        (None, None, Vec::new())
    };
    let off = n_tok;
    let mut kv_all = kv_new;
    kv_all.extend_from_slice(&kv_comp);
    let mut sels = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut sel = Vec::new();
        v4_build_window_indices(win, t, false, &mut sel);
        if cr > 0 && (q_idx.is_none() || w_idx.is_none()) {
            let avail = (t + 1) / cr;
            sel.extend(off..off + avail);
        }
        sels.push(sel);
    }
    if cr > 0 {
        if let (Some(qi), Some(wi)) = (&q_idx, &w_idx) {
            v4_select_indexer_topk_prefill(
                qi, wi, &k_idx_all, cr, cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk, off, &mut sels,
            );
        }
    }
    let (sparse_idx, sparse_len, max_k) = pack_v4_sparse_indices(&sels);
    let total_kv = n_tok + n_comp;
    let (ctx_sink, lse_sink) = v4_csa_attn_be_fwd(
        be, scratch, &q_rot, &kv_all, &layer.attn_sink, &sparse_idx, &sparse_len, max_k, n_tok, total_kv, nh, hd, rd, attn_scale,
    )?;
    let mut ctx = ctx_sink.clone();
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved_bwd(&mut ctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let mut o_lat = vec![0.0f32; n_tok * o_in];
    for grp in 0..g {
        let mut x_grp = vec![0.0f32; n_tok * g_in];
        for t in 0..n_tok {
            x_grp[t * g_in..(t + 1) * g_in].copy_from_slice(&ctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in]);
        }
        let y_grp = layer.o_a_proj[grp].forward(be, scratch, &x_grp, n_tok)?;
        for t in 0..n_tok {
            o_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]
                .copy_from_slice(&y_grp[t * g_rank..(t + 1) * g_rank]);
        }
    }
    let attn_out = layer.o_b_proj.forward_lora(be, scratch, &o_lat, n_tok, lora.and_then(|l| l.o_b.as_ref()), lscale)?;
    attn_hc_saved.sublayer_out = attn_out.clone();
    let streams = layer.attn_hc.post_forward(&streams, &attn_out, &h_post1, &h_res1, n_tok);

    let (ffn_in, _, h_post2, h_res2, ffn_hc_opt) = layer.ffn_hc.pre_forward_inner(&streams, n_tok, true);
    let mut ffn_hc_saved = ffn_hc_opt.unwrap();
    let mut x_norm2 = vec![0.0f32; n_tok * h];
    let mut inv2 = vec![0.0f32; n_tok];
    rmsnorm_rows(&ffn_in, &layer.post_attention_layernorm, n_tok, h, cfg.rms_norm_eps, &mut x_norm2, &mut inv2);
    let (ffn_out, indices, weights, raw_logits, scores) = v4_moe_forward(be, scratch, cfg, layer, &x_norm2, tokens, n_tok)?;
    ffn_hc_saved.sublayer_out = ffn_out.clone();
    let streams_out = layer.ffn_hc.post_forward(&streams, &ffn_out, &h_post2, &h_res2, n_tok);

    Ok((streams_out, V4Saved {
        attn_hc: attn_hc_saved, attn_in, inv1, x_norm1,
        q_lat, q_lat_inv, q_lat_norm, q_raw, q_head_inv, q_rot,
        kv_raw, kv_inv, kv_all, n_comp, comp_saved,
        sparse_idx, sparse_len, max_k, ctx_sink, lse_sink, o_lat,
        ffn_hc: ffn_hc_saved, ffn_in, inv2, x_norm2,
        indices, weights, raw_logits, scores,
        lora_tmp_qa: Vec::new(), lora_tmp_qb: Vec::new(), lora_tmp_kva: Vec::new(), lora_tmp_ob: Vec::new(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn v4_layer_backward_train<B: Backend>(
    be: &B,
    scratch: &mut DevScratch,
    cfg: &DeepSeekV4Config,
    rope_inv_freq: &[f32],
    layer: &DevV4Layer,
    s: &V4Saved,
    dstreams: &[f32],
    n_tok: usize,
    lora: Option<&CsaLoraLayer>,
    mut grad: Option<&mut CsaLoraLayer>,
    lscale: f32,
) -> BResult<Vec<f32>> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let rd = cfg.qk_rope_head_dim;
    let nope = hd - rd;
    let qr = cfg.q_lora_rank;
    let e = cfg.n_routed_experts;
    let k = cfg.num_experts_per_tok;
    let attn_scale = 1.0 / (hd as f32).sqrt();
    let g = cfg.o_groups;
    let hpg = nh / g;
    let g_in = hpg * hd;
    let g_rank = cfg.o_lora_rank;
    let o_in = g * g_rank;
    let total_kv = n_tok + s.n_comp;
    let mut cos = vec![0.0f32; rd / 2];
    let mut sin = vec![0.0f32; rd / 2];

    let dffn_out = layer.ffn_hc.post_backward_dy(&s.ffn_hc, dstreams, n_tok);
    let mut dgate_l = vec![0.0f32; n_tok * e];
    let mut dw_all = vec![0.0f32; n_tok * k];
    let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); e];
    for t in 0..n_tok {
        for j in 0..k {
            buckets[s.indices[t * k + j]].push((t, j, s.weights[t * k + j]));
        }
    }
    let all_moe_dev = !layer.experts.is_empty()
        && layer.experts[0].is_device()
        && layer.shared_experts.as_ref().is_none_or(|sh| sh.is_device());
    let mut dx_norm2 = if all_moe_dev && n_tok > 0 {
        let mut flat_tok: Vec<i32> = Vec::with_capacity(n_tok * k);
        let mut flat_w: Vec<f32> = Vec::with_capacity(n_tok * k);
        let mut flat_slot: Vec<usize> = Vec::with_capacity(n_tok * k);
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut max_m_b = 0usize;
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let start = flat_tok.len();
            max_m_b = max_m_b.max(items.len());
            for &(t, j, w) in items {
                flat_tok.push(t as i32);
                flat_w.push(w);
                flat_slot.push(t * k + j);
            }
            spans.push((eid, start, items.len()));
        }
        let total_routed = flat_tok.len();
        let max_im = layer
            .shared_experts
            .as_ref()
            .map_or(0, |sh| sh.gate_proj.out_dim)
            .max(layer.experts[0].gate_proj.out_dim);
        let d_x = scratch.upload_slot(be, 30, &s.x_norm2[..n_tok * h])?;
        let d_dout = scratch.upload_slot(be, 33, &dffn_out[..n_tok * h])?;
        let d_dx = scratch.slot(be, 34, n_tok * h * 4)?;
        let work_m = n_tok.max(max_m_b);
        let d_g = scratch.slot(be, 22, work_m * max_im * 4)?;
        let d_u = scratch.slot(be, 23, work_m * max_im * 4)?;
        let d_act = scratch.slot(be, 24, work_m * max_im * 4)?;
        let d_dg = scratch.slot(be, 25, work_m * max_im * 4)?;
        let d_du = scratch.slot(be, 26, work_m * max_im * 4)?;
        let bf16_sc = scratch.ensure_bf16(be, work_m * h.max(max_im) * 2)?;
        if let Some(ref sh) = layer.shared_experts {
            sh.backward_clamped_dev(be, bf16_sc, d_x, d_dout, d_g, d_u, d_act, d_dg, d_du, d_dx, n_tok, cfg.swiglu_limit, false)?;
        } else {
            be.memset0(d_dx, n_tok * h * 4)?;
        }
        if total_routed > 0 {
            let d_tok_idx = scratch.upload_slot(be, 37, &flat_tok)?;
            let d_tok_w = scratch.upload_slot(be, 38, &flat_w)?;
            let d_dw = scratch.slot(be, 39, total_routed * 4)?;
            let d_x_pack = scratch.slot(be, 50, total_routed * h * 4)?;
            let d_sd_pack = scratch.slot(be, 51, total_routed * h * 4)?;
            let d_y_tmp = scratch.slot(be, 27, max_m_b * h * 4)?;
            let d_dx_tmp = scratch.slot(be, 28, max_m_b * h * 4)?;
            be.ds_gather_rows(d_x, d_tok_idx, 0, d_x_pack, total_routed, h)?;
            be.ds_gather_rows(d_dout, d_tok_idx, d_tok_w, d_sd_pack, total_routed, h)?;
            for (eid, start, m_b) in spans {
                let row_off = (start * h * 4) as u64;
                let idx_off = (start * 4) as u64;
                layer.experts[eid].forward_and_backward_clamped_dev(
                    be, bf16_sc, d_x_pack + row_off, d_sd_pack + row_off,
                    d_g, d_u, d_act, d_y_tmp, d_dg, d_du, d_dx_tmp, m_b, cfg.swiglu_limit,
                )?;
                be.ds_row_dot_gather(d_dout, d_tok_idx + idx_off, d_y_tmp, d_dw + idx_off, m_b, h)?;
                be.ds_scatter_add_rows(d_dx_tmp, d_tok_idx + idx_off, 0, d_dx, m_b, h)?;
            }
            let dw_flat: Vec<f32> = download(be, d_dw, total_routed)?;
            for (i, &slot) in flat_slot.iter().enumerate() {
                dw_all[slot] = dw_flat[i];
            }
        }
        download(be, d_dx, n_tok * h)?
    } else {
        let mut dx_norm2 = vec![0.0f32; n_tok * h];
        if let Some(ref sh) = layer.shared_experts {
            sh.backward_clamped(be, scratch, &s.x_norm2, &dffn_out, n_tok, cfg.swiglu_limit, &mut dx_norm2)?;
        }
        let mut x_pack = Vec::new();
        let mut sd_pack = Vec::new();
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let m_b = items.len();
            x_pack.clear();
            sd_pack.clear();
            x_pack.reserve(m_b * h);
            sd_pack.reserve(m_b * h);
            for &(t, _, w) in items {
                x_pack.extend_from_slice(&s.x_norm2[t * h..(t + 1) * h]);
                let dt = &dffn_out[t * h..(t + 1) * h];
                for i in 0..h {
                    sd_pack.push(dt[i] * w);
                }
            }
            let (y_pack, dx_pack) = layer.experts[eid].forward_and_backward_clamped(be, scratch, &x_pack, &sd_pack, m_b, cfg.swiglu_limit)?;
            for (bi, &(t, j, _)) in items.iter().enumerate() {
                let dt = &dffn_out[t * h..(t + 1) * h];
                let yr = &y_pack[bi * h..(bi + 1) * h];
                let mut d = 0.0f32;
                for i in 0..h {
                    d += dt[i] * yr[i];
                }
                dw_all[t * k + j] = d;
                let dxr = &dx_pack[bi * h..(bi + 1) * h];
                let dxt = &mut dx_norm2[t * h..(t + 1) * h];
                for i in 0..h {
                    dxt[i] += dxr[i];
                }
            }
        }
        dx_norm2
    };
    let mut dsc = vec![0.0f32; k];
    for t in 0..n_tok {
        let dw = &dw_all[t * k..(t + 1) * k];
        let sc_row = &s.scores[t * e..(t + 1) * e];
        let lr_row = &s.raw_logits[t * e..(t + 1) * e];
        if cfg.norm_topk_prob && k > 1 {
            let sum_s: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]]).sum();
            let denom = sum_s + 1e-20;
            let dot_ws: f32 = (0..k)
                .map(|j| dw[j] * cfg.routed_scaling_factor * (sc_row[s.indices[t * k + j]] / denom))
                .sum();
            for j in 0..k {
                dsc[j] = (dw[j] * cfg.routed_scaling_factor - dot_ws) / denom;
            }
        } else {
            for j in 0..k {
                dsc[j] = dw[j] * cfg.routed_scaling_factor;
            }
        }
        let dl = &mut dgate_l[t * e..(t + 1) * e];
        match cfg.scoring_func {
            V4ScoringFunc::SqrtSoftplus => {
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    dl[eid] += dsc[j] * sqrtsoftplus_grad(lr_row[eid]);
                }
            }
            V4ScoringFunc::Sigmoid => {
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    let sv = sc_row[eid];
                    dl[eid] += dsc[j] * sv * (1.0 - sv);
                }
            }
            V4ScoringFunc::Softmax => {
                let dot_p: f32 = (0..k).map(|j| sc_row[s.indices[t * k + j]] * dsc[j]).sum();
                for j in 0..k {
                    let eid = s.indices[t * k + j];
                    dl[eid] += sc_row[eid] * dsc[j];
                }
                for eid in 0..e {
                    dl[eid] -= sc_row[eid] * dot_p;
                }
            }
        }
    }
    layer.gate_weight.backward_dx(be, scratch, &dgate_l, n_tok, &mut dx_norm2)?;
    let mut dffn_in = vec![0.0f32; n_tok * h];
    rmsnorm_rows_bwd(&s.ffn_in, &layer.post_attention_layernorm, &s.inv2, &dx_norm2, n_tok, h, &mut dffn_in);

    let dstreams_mid = layer.ffn_hc.backward(&s.ffn_hc, dstreams, &dffn_in, n_tok);
    let dattn_out = layer.attn_hc.post_backward_dy(&s.attn_hc, &dstreams_mid, n_tok);

    let mut do_lat = vec![0.0f32; n_tok * o_in];
    layer.o_b_proj.backward_lora(
        be, scratch, &s.o_lat, &dattn_out, n_tok,
        lora.and_then(|l| l.o_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.o_b.as_mut()),
        lscale, &mut do_lat,
    )?;

    let mut dctx = vec![0.0f32; n_tok * nh * hd];
    for grp in 0..g {
        let mut dy_grp = vec![0.0f32; n_tok * g_rank];
        for t in 0..n_tok {
            dy_grp[t * g_rank..(t + 1) * g_rank]
                .copy_from_slice(&do_lat[t * o_in + grp * g_rank..t * o_in + (grp + 1) * g_rank]);
        }
        let mut dx_grp = vec![0.0f32; n_tok * g_in];
        layer.o_a_proj[grp].backward_dx(be, scratch, &dy_grp, n_tok, &mut dx_grp)?;
        for t in 0..n_tok {
            dctx[t * nh * hd + grp * g_in..t * nh * hd + (grp + 1) * g_in].copy_from_slice(&dx_grp[t * g_in..(t + 1) * g_in]);
        }
    }
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            rope_apply_interleaved(&mut dctx[(t * nh + head) * hd + nope..(t * nh + head + 1) * hd], &cos, &sin);
        }
    }

    let mut q_nope = vec![0.0f32; n_tok * nh * nope];
    let mut q_rope = vec![0.0f32; n_tok * nh * rd];
    for row in 0..n_tok * nh {
        q_nope[row * nope..(row + 1) * nope].copy_from_slice(&s.q_rot[row * hd..row * hd + nope]);
        if rd > 0 {
            q_rope[row * rd..(row + 1) * rd].copy_from_slice(&s.q_rot[row * hd + nope..(row + 1) * hd]);
        }
    }
    let mut k_nope = vec![0.0f32; total_kv * nope];
    let mut k_pe = vec![0.0f32; total_kv * rd];
    for idx in 0..total_kv {
        k_nope[idx * nope..(idx + 1) * nope].copy_from_slice(&s.kv_all[idx * hd..idx * hd + nope]);
        if rd > 0 {
            k_pe[idx * rd..(idx + 1) * rd].copy_from_slice(&s.kv_all[idx * hd + nope..(idx + 1) * hd]);
        }
    }

    let (dq_nope, dq_rope, dk_nope, dk_pe, mut dkv_all) = {
        let d_qn = scratch.upload_slot(be, 0, &q_nope)?;
        let d_qr = if rd > 0 { scratch.upload_slot(be, 1, &q_rope)? } else { 0 };
        let d_kn = scratch.upload_slot(be, 2, &k_nope)?;
        let d_kp = if rd > 0 { scratch.upload_slot(be, 3, &k_pe)? } else { 0 };
        let d_v = scratch.upload_slot(be, 4, &s.kv_all)?;
        let d_out = scratch.upload_slot(be, 5, &s.ctx_sink)?;
        let d_lse = scratch.upload_slot(be, 6, &s.lse_sink)?;
        let d_dout = scratch.upload_slot(be, 7, &dctx)?;
        let d_si = scratch.upload_slot(be, 8, &s.sparse_idx)?;
        let d_sl = scratch.upload_slot(be, 9, &s.sparse_len)?;
        let d_dqn = scratch.slot(be, 10, n_tok * nh * nope * 4)?;
        let d_dqr = if rd > 0 { scratch.slot(be, 11, n_tok * nh * rd * 4)? } else { 0 };
        let d_dkn = scratch.zero_slot(be, 12, total_kv * nope * 4)?;
        let d_dkp = if rd > 0 { scratch.zero_slot(be, 13, total_kv * rd * 4)? } else { 0 };
        let d_dv = scratch.zero_slot(be, 14, total_kv * hd * 4)?;
        be.ds_csa_attn_bwd(
            d_qn, d_qr, d_kn, d_kp, d_v, d_out, d_lse, d_dout, d_si, d_sl,
            d_dqn, d_dqr, d_dkn, d_dkp, d_dv,
            n_tok, total_kv, 0, nh, 1, nope, rd, hd, s.max_k, attn_scale,
        )?;
        (
            download::<B, f32>(be, d_dqn, n_tok * nh * nope)?,
            if rd > 0 { download::<B, f32>(be, d_dqr, n_tok * nh * rd)? } else { Vec::new() },
            download::<B, f32>(be, d_dkn, total_kv * nope)?,
            if rd > 0 { download::<B, f32>(be, d_dkp, total_kv * rd)? } else { Vec::new() },
            download::<B, f32>(be, d_dv, total_kv * hd)?,
        )
    };
    for idx in 0..total_kv {
        for d in 0..nope {
            dkv_all[idx * hd + d] += dk_nope[idx * nope + d];
        }
        for d in 0..rd {
            dkv_all[idx * hd + nope + d] += dk_pe[idx * rd + d];
        }
    }

    let mut dx_norm1 = vec![0.0f32; n_tok * h];
    if let (Some(comp), Some(cs)) = (&layer.compressor, &s.comp_saved) {
        comp.backward(be, scratch, cs, &dkv_all[n_tok * hd..], rope_inv_freq, &mut dx_norm1)?;
    }
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        rope_apply_interleaved_bwd(&mut dkv_all[t * hd + nope..(t + 1) * hd], &cos, &sin);
    }
    let mut dkv_raw = vec![0.0f32; n_tok * hd];
    rmsnorm_rows_bwd(&s.kv_raw, &layer.kv_a_norm, &s.kv_inv, &dkv_all[..n_tok * hd], n_tok, hd, &mut dkv_raw);
    layer.kv_a_proj.backward_lora(
        be, scratch, &s.x_norm1, &dkv_raw, n_tok,
        lora.and_then(|l| l.kv_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.kv_a.as_mut()),
        lscale, &mut dx_norm1,
    )?;

    let mut dq_rot = vec![0.0f32; n_tok * nh * hd];
    for t in 0..n_tok {
        rope_cs(rope_inv_freq, t, &mut cos, &mut sin);
        for head in 0..nh {
            let row_i = t * nh + head;
            let dst = &mut dq_rot[row_i * hd..(row_i + 1) * hd];
            dst[..nope].copy_from_slice(&dq_nope[row_i * nope..(row_i + 1) * nope]);
            if rd > 0 {
                dst[nope..].copy_from_slice(&dq_rope[row_i * rd..(row_i + 1) * rd]);
                rope_apply_interleaved_bwd(&mut dst[nope..], &cos, &sin);
            }
        }
    }
    let ones_hd = vec![1.0f32; hd];
    let mut dq_raw = vec![0.0f32; n_tok * nh * hd];
    rmsnorm_rows_bwd(&s.q_raw, &ones_hd, &s.q_head_inv, &dq_rot, n_tok * nh, hd, &mut dq_raw);
    let mut dq_lat_norm = vec![0.0f32; n_tok * qr];
    layer.q_b_proj.backward_lora(
        be, scratch, &s.q_lat_norm, &dq_raw, n_tok,
        lora.and_then(|l| l.q_b.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_b.as_mut()),
        lscale, &mut dq_lat_norm,
    )?;
    let mut dq_lat = vec![0.0f32; n_tok * qr];
    rmsnorm_rows_bwd(&s.q_lat, &layer.q_a_norm, &s.q_lat_inv, &dq_lat_norm, n_tok, qr, &mut dq_lat);
    layer.q_a_proj.backward_lora(
        be, scratch, &s.x_norm1, &dq_lat, n_tok,
        lora.and_then(|l| l.q_a.as_ref()),
        grad.as_deref_mut().and_then(|g| g.q_a.as_mut()),
        lscale, &mut dx_norm1,
    )?;

    let mut dattn_in = vec![0.0f32; n_tok * h];
    rmsnorm_rows_bwd(&s.attn_in, &layer.input_layernorm, &s.inv1, &dx_norm1, n_tok, h, &mut dattn_in);

    Ok(layer.attn_hc.backward(&s.attn_hc, &dstreams_mid, &dattn_in, n_tok))
}

/// Quantized DeepSeek-V4 runner generic over any `Backend` (`HostBackend` or `CudaBackend`).
pub struct DeepSeekV4BackendRunner<B: Backend> {
    pub be: B,
    pub cfg: DeepSeekV4Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    layers: Vec<DevV4Layer>,
    norm: Vec<f32>,
    hc_head: HcHead,
    lm_head: Vec<f32>,
    lm_head_dev: Option<DevLinear>,
    rope_inv_freqs: Vec<Vec<f32>>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    pub lora: Option<DeepSeekV4Lora>,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekV4Lora>,
    adam: Option<AdamState>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> Drop for DeepSeekV4BackendRunner<B> {
    fn drop(&mut self) {
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

impl<B: Backend> DeepSeekV4BackendRunner<B> {
    /// Load a DeepSeek-V4 `.hsfq` file onto `be` (device 0).
    pub fn load_hsfq(be: B, path: &Path) -> Result<Self, String> {
        be.set_device(0)?;
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V4_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V4 hsfq file", path.display()));
        }
        let cfg = DeepSeekV4Config::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let hc_head = read_hsfq_hc_head(&f, &cfg)?;

        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            layers.push(load_v4_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
        }
        let (lm_head, lm_head_dev) = if f.info("lm_head.weight").is_some() {
            if !be.is_exact() && linear_format != LinearFormat::F32 {
                let lin = read_hsfq_linear(&f, "lm_head.weight", cfg.vocab_size, cfg.hidden_size)?;
                let dev = DevLinear::upload(&be, &lin, &mut allocs)?;
                if dev.is_device() {
                    (Vec::new(), Some(dev))
                } else {
                    (lin.to_f32(), None)
                }
            } else {
                (f.read_f32("lm_head.weight")?, None)
            }
        } else if !be.is_exact() && linear_format != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&be, &embed_tokens, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (embed_tokens.clone(), None)
        };

        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        Ok(Self {
            be,
            cfg,
            linear_format,
            embed_tokens,
            layers,
            norm,
            hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Load a DeepSeek-V4 HF directory directly onto `be`, quantizing linears on the fly.
    pub fn load_hf_dir(be: B, dir: &Path, fmt: LinearFormat) -> Result<Self, String> {
        be.set_device(0)?;
        let model = DeepSeekV4Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let mut allocs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in &model.layers {
            layers.push(load_v4_layer_model(&be, &cfg, layer, fmt, &mut allocs)?);
        }
        let (lm_head, lm_head_dev) = if !be.is_exact() && fmt != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (model.lm_head, None)
        };
        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        Ok(Self {
            be,
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            layers,
            norm: model.norm,
            hc_head: model.hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            allocs,
            scratch: DevScratch::new(),
            lora: None,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            adam: None,
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        })
    }

    /// Number of quantized (NF4 or MXFP4) device-resident linear layers currently loaded.
    pub fn quantized_linear_count(&self) -> usize {
        count_v4_quantized_layers(&self.layers)
    }

    /// Initialize QLoRA adapters + AdamW optimizer state for DeepSeek-V4.
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let set = DeepSeekV4Lora::init(&self.cfg, r, alpha, &mut rng);
        let total = v4_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
    }

    /// Temporarily enable or disable LoRA adapters (e.g. for frozen base reference logprobs).
    pub fn set_lora_enabled(&mut self, enabled: bool) {
        self.lora_enabled = enabled;
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory (`None` or `Some("base")` disables LoRA with `adapter_id = 0`).
    /// Preserves prefix KV-cache entries across adapters via `adapter_id` tagging.
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V4 LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora.is_some() {
                    return Ok(id);
                }
                let cloned = adapter.clone();
                self.lora = Some(cloned);
                self.lora_enabled = true;
                self.lora_registry.set_active(id, Some(n.to_string()));
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora.is_some() {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
    }

    /// Save LoRA adapters to a safetensors file.
    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let lora = self.lora.as_ref().ok_or("save_lora: LoRA not initialized")?;
        save_v4_lora_file(path, &self.cfg, lora.r, lora.alpha, &lora.layers)
    }

    /// Load LoRA adapters from a safetensors file and reset AdamW state.
    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        let total = v4_lora_layers_numel(&set.layers);
        self.lora = Some(set);
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        self.adam = Some(AdamState::new(total));
        self.prefix_cache.clear();
        Ok(())
    }

    fn embed_streams(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let mut out = vec![0.0f32; tokens.len() * m * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = &self.embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            for s in 0..m {
                out[(t * m + s) * h..(t * m + s + 1) * h].copy_from_slice(emb);
            }
        }
        out
    }

    fn collapse_streams(&self, streams: &[f32], n_tok: usize) -> Vec<f32> {
        self.hc_head.forward(streams, n_tok)
    }

    fn lm_head_fwd(&mut self, x_norm: &[f32], m: usize) -> BResult<Vec<f32>> {
        if let Some(ref dev) = self.lm_head_dev {
            self.be.set_device(0)?;
            return dev.forward(&self.be, &mut self.scratch, x_norm, m);
        }
        let mut logits = vec![0.0f32; m * self.cfg.vocab_size];
        sgemm(false, true, m, self.cfg.vocab_size, self.cfg.hidden_size, 1.0, x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    fn lm_head_bwd(&mut self, dlogits: &[f32], m: usize) -> BResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let mut dh = vec![0.0f32; m * h];
        if let Some(ref dev) = self.lm_head_dev {
            self.be.set_device(0)?;
            dev.backward_dx(&self.be, &mut self.scratch, dlogits, m, &mut dh)?;
            return Ok(dh);
        }
        sgemm(false, false, m, h, self.cfg.vocab_size, 1.0, dlogits, &self.lm_head, 0.0, &mut dh);
        Ok(dh)
    }

    /// Full-sequence quantized forward pass returning logits `[tokens.len(), vocab_size]`.
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        )?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        self.lm_head_fwd(&x_norm, n_tok)
    }

    /// Mean-pooled, L2-normalized final hidden states before `lm_head` (`[hidden_size]`).
    pub fn forward_hidden_pooled(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("deepseek_v4 forward_hidden_pooled: empty tokens".into());
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let mut scratch = DevScratch::new();
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let layer_res = v4_run_layers_infer(
            &self.be, &mut scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        );
        scratch.free_all(&self.be);
        let streams = layer_res?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        Ok(mean_pool_l2_normalize(&x_norm, n_tok, h))
    }

    /// Forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if self.lm_head_dev.is_none() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, None,
        )?;
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let d_x_norm = self.scratch.upload_slot(&self.be, 71, &x_norm)?;
        let dev = self.lm_head_dev.as_ref().unwrap();
        head_logprobs_dev(&self.be, &mut self.scratch, d_x_norm, dev, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental quantized forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut CsaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, cache, false)
    }

    fn forward_with_cache_inner(&mut self, tokens: &[u32], cache: &mut CsaKvCache, last_only: bool) -> BResult<Vec<f32>> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if cache.seq_len > 0 && n_tok > 1 {
            let mut out = if last_only { Vec::new() } else { Vec::with_capacity(n_tok * self.cfg.vocab_size) };
            for i in 0..n_tok {
                let want = !last_only || i + 1 == n_tok;
                let step = self.forward_with_cache_inner(&tokens[i..i + 1], cache, want)?;
                if want {
                    if last_only {
                        out = step;
                    } else {
                        out.extend_from_slice(&step);
                    }
                }
            }
            return Ok(out);
        }
        let h = self.cfg.hidden_size;
        let streams = self.embed_streams(tokens);
        let lscale = if self.lora_enabled {
            self.lora.as_ref().map_or(0.0, |l| l.scale())
        } else {
            0.0
        };
        let lora_sl = if self.lora_enabled { self.lora.as_ref().map(|l| l.layers.as_slice()) } else { None };
        let streams = v4_run_layers_infer(
            &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
            streams, tokens, n_tok, lora_sl, lscale, Some(cache),
        )?;
        cache.advance(n_tok);
        let hidden = self.collapse_streams(&streams, n_tok);
        let (rows_h, m_out) = if last_only {
            (&hidden[(n_tok - 1) * h..], 1usize)
        } else {
            (hidden.as_slice(), n_tok)
        };
        let mut x_norm = vec![0.0f32; m_out * h];
        let mut inv = vec![0.0f32; m_out];
        rmsnorm_rows(rows_h, &self.norm, m_out, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        self.lm_head_fwd(&x_norm, m_out)
    }

    /// Autoregressive quantized generation with optional logits processor (e.g. JSON schema constraint).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v4 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache_inner(prompt, &mut cache, true)?;
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Autoregressive quantized generation with LRU prefix KV-cache reuse: restores the longest
    /// matching cached `CsaKvCache` (+ Engram decode state) prefix and only prefills new suffix tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v4 runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V4(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], &mut cached, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], &mut cached, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = CsaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, &mut fresh, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V4(cache.clone()),
            prompt_last_logits,
        );

        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        if cache.seq_len > prompt.len() {
            let extra = cache.seq_len - prompt.len();
            let mut full_tokens = Vec::with_capacity(cache.seq_len);
            full_tokens.extend_from_slice(prompt);
            full_tokens.extend_from_slice(&generated[..extra]);
            let end_last_logits = logits[logits.len() - v..].to_vec();
            self.prefix_cache.insert_for(
                adapter_id,
                full_tokens,
                DeepSeekPrefixState::V4(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    fn forward_train(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, V4TrainSaved)> {
        self.be.set_device(0)?;
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let streams = self.embed_streams(tokens);
        let (streams, saved) = v4_run_layers_train(
            &self.be,
            &mut self.scratch,
            &self.cfg,
            &self.rope_inv_freqs,
            &self.layers,
            0,
            streams,
            tokens,
            n_tok,
            self.lora.as_ref().map(|l| l.layers.as_slice()),
            lscale,
        )?;
        let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let logits = self.lm_head_fwd(&h_final, n_tok)?;
        let _ = v;
        Ok((logits, hidden, inv_final, V4TrainSaved { hc_head: hc_head_saved.unwrap(), layers: saved }))
    }

    fn backward_from_dlogits(
        &mut self,
        hidden: &[f32],
        inv_final: &[f32],
        saved: &V4TrainSaved,
        dlogits: &[f32],
        n_tok: usize,
        grads: &mut [CsaLoraLayer],
    ) -> BResult {
        self.be.set_device(0)?;
        let h = self.cfg.hidden_size;
        let lscale = self.lora.as_ref().ok_or("call init_lora first")?.scale();
        let dh_final = self.lm_head_bwd(dlogits, n_tok)?;
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(hidden, &self.norm, inv_final, &dh_final, n_tok, h, &mut dh);

        let dstreams = self.hc_head.backward(&saved.hc_head, &dh, n_tok);
        let _ = v4_run_layers_backward_train(
            &self.be,
            &mut self.scratch,
            &self.cfg,
            &self.rope_inv_freqs,
            &self.layers,
            0,
            &saved.layers,
            dstreams,
            n_tok,
            self.lora.as_ref().map(|l| l.layers.as_slice()),
            grads,
            lscale,
            false,
        )?;
        Ok(())
    }

    /// Run one DeepSeek-V4 QLoRA SFT step (quantized forward + backward via `nf4_bwd`/`mxfp4_bwd` + AdamW).
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one DeepSeek-V4 QLoRA SFT step accumulating gradients across a micro-batch.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if self.lora.is_none() {
            return Err("sft_step: call init_lora first".into());
        }
        if batch.is_empty() {
            return Err("sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.lm_head_dev.is_some();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                self.be.set_device(0)?;
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let streams = self.embed_streams(tokens);
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());
                let (streams, saved) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    streams, tokens, n_tok, lora_sl, lscale,
                )?;
                let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
                let mut h_final = vec![0.0f32; n_tok * h];
                let mut inv_final = vec![0.0f32; n_tok];
                rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
                let d_x_norm = self.scratch.upload_slot(&self.be, 71, &h_final)?;
                let d_dh_final = self.scratch.slot(&self.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &self.be, &mut self.scratch, d_x_norm, self.lm_head_dev.as_ref().unwrap(),
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let dh_final: Vec<f32> = download(&self.be, d_dh_final, n_tok * h)?;
                let mut dh = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);
                let dstreams = self.hc_head.backward(hc_head_saved.as_ref().unwrap(), &dh, n_tok);
                let _ = v4_run_layers_backward_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    &saved, dstreams, n_tok, lora_sl, &mut grads, lscale, false,
                )?;
            } else {
                let (logits, hidden, h_norm, saved) = self.forward_train(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_from_dlogits(&hidden, &h_norm, &saved, &dlogits, tokens.len(), &mut grads)?;
            }
        }
        v4_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        Ok(loss_sum)
    }

    /// Exact Bradley-Terry DPO step on one `(chosen, rejected)` pair with frozen reference log-probs.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Exact Bradley-Terry DPO step accumulating gradients over a batch of preference pairs.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if self.lora.is_none() {
            return Err("dpo_step: call init_lora first".into());
        }
        if pairs.is_empty() {
            return Err("dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora.as_ref().unwrap().scale();
        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.lm_head_dev.is_some();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                self.be.set_device(0)?;
                let lora_sl = self.lora.as_ref().map(|l| l.layers.as_slice());

                // Forward chosen
                let nc = c_toks.len();
                let st_c = self.embed_streams(c_toks);
                let (st_c, sv_c) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    st_c, c_toks, nc, lora_sl, lscale,
                )?;
                let (hidden_c, hc_c) = self.hc_head.forward_inner(&st_c, nc, true);
                let mut hf_c = vec![0.0f32; nc * h];
                let mut inv_c = vec![0.0f32; nc];
                rmsnorm_rows(&hidden_c, &self.norm, nc, h, self.cfg.rms_norm_eps, &mut hf_c, &mut inv_c);
                let d_xnc = self.scratch.upload_slot(&self.be, 71, &hf_c)?;
                let lp_c = head_logprobs_dev(&self.be, &mut self.scratch, d_xnc, self.lm_head_dev.as_ref().unwrap(), c_tgs, nc, h, v)?;
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected
                let nr = r_toks.len();
                let st_r = self.embed_streams(r_toks);
                let (st_r, sv_r) = v4_run_layers_train(
                    &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                    st_r, r_toks, nr, lora_sl, lscale,
                )?;
                let (hidden_r, hc_r) = self.hc_head.forward_inner(&st_r, nr, true);
                let mut hf_r = vec![0.0f32; nr * h];
                let mut inv_r = vec![0.0f32; nr];
                rmsnorm_rows(&hidden_r, &self.norm, nr, h, self.cfg.rms_norm_eps, &mut hf_r, &mut inv_r);
                let d_xnr = self.scratch.upload_slot(&self.be, 71, &hf_r)?;
                let lp_r = head_logprobs_dev(&self.be, &mut self.scratch, d_xnr, self.lm_head_dev.as_ref().unwrap(), r_tgs, nr, h, v)?;
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                for (hf, hid, inv, hc_sv, sv, tgs, wts, nt) in [
                    (&hf_c, &hidden_c, &inv_c, hc_c.as_ref().unwrap(), &sv_c, c_tgs, &w_c, nc),
                    (&hf_r, &hidden_r, &inv_r, hc_r.as_ref().unwrap(), &sv_r, r_tgs, &w_r, nr),
                ] {
                    let d_xn = self.scratch.upload_slot(&self.be, 71, hf)?;
                    let d_dhf = self.scratch.slot(&self.be, 72, nt * h * 4)?;
                    head_weighted_ce_bwd_dev(&self.be, &mut self.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                    let dh_final: Vec<f32> = download(&self.be, d_dhf, nt * h)?;
                    let mut dh = vec![0.0f32; nt * h];
                    rmsnorm_rows_bwd(hid, &self.norm, inv, &dh_final, nt, h, &mut dh);
                    let dstreams = self.hc_head.backward(hc_sv, &dh, nt);
                    let _ = v4_run_layers_backward_train(
                        &self.be, &mut self.scratch, &self.cfg, &self.rope_inv_freqs, &self.layers, 0,
                        sv, dstreams, nt, lora_sl, &mut grads, lscale, false,
                    )?;
                }

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, h_norm_c, saved_c) = self.forward_train(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, h_norm_r, saved_r) = self.forward_train(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_from_dlogits(&hidden_c, &h_norm_c, &saved_c, &dlogits_c, c_toks.len(), &mut grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_from_dlogits(&hidden_r, &h_norm_r, &saved_r, &dlogits_r, r_toks.len(), &mut grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        v4_adam_update_layers(
            &mut self.lora.as_mut().unwrap().layers,
            &grads,
            self.adam.as_mut().unwrap(),
            lr,
            weight_decay,
        );
        Ok(st)
    }

    /// Exact clipped GRPO / masked policy-gradient step over grouped completions with `-100` prompt/tool masking.
    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        if self.lora.is_none() {
            return Err("grpo_step: call init_lora first".into());
        }
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut grads = v4_lora_layers_zeros_like(&self.lora.as_ref().unwrap().layers);
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, h_norm, saved) = self.forward_train(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_from_dlogits(&hidden, &h_norm, &saved, &dlogits, s0.tokens.len(), &mut grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            v4_adam_update_layers(
                &mut self.lora.as_mut().unwrap().layers,
                &grads,
                self.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- DeepSeek-V4 Multi-GPU GPipe Runner

struct DeepSeekV4Stage<B: Backend> {
    be: B,
    device_id: usize,
    range: Range<usize>,
    layers: Vec<DevV4Layer>,
    allocs: Vec<DPtr>,
    scratch: DevScratch,
    lora: Option<Vec<CsaLoraLayer>>,
    adam: Option<AdamState>,
}

impl<B: Backend> Drop for DeepSeekV4Stage<B> {
    fn drop(&mut self) {
        let _ = self.be.set_device(self.device_id);
        self.scratch.free_all(&self.be);
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

/// Multi-GPU GPipe layer-sharded runner for DeepSeek-V4 (passing mHC streams across stage boundaries).
pub struct DeepSeekV4PipeRunner<B: Backend> {
    pub cfg: DeepSeekV4Config,
    pub linear_format: LinearFormat,
    embed_tokens: Vec<f32>,
    stages: Vec<DeepSeekV4Stage<B>>,
    norm: Vec<f32>,
    hc_head: HcHead,
    lm_head: Vec<f32>,
    lm_head_dev: Option<DevLinear>,
    rope_inv_freqs: Vec<Vec<f32>>,
    lora_r: usize,
    lora_alpha: f32,
    lora_enabled: bool,
    lora_registry: DsLoraRegistry<DeepSeekV4Lora>,
    prefix_cache: DeepSeekPrefixCache,
}

impl<B: Backend> DeepSeekV4PipeRunner<B> {
    /// Load a DeepSeek-V4 `.hsfq` sharded evenly across `backends` (one backend per GPipe stage).
    pub fn from_hsfq_sharded(
        path: &Path,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hsfq_sharded_with_devices(path, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V4 `.hsfq` sharded across explicit `devices` and optional `split` layer counts.
    pub fn from_hsfq_sharded_with_devices(
        path: &Path,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v4: backends and devices must be non-empty and equal length".into());
        }
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some(HSFQ_DEEPSEEK_V4_FORMAT) {
            return Err(format!("{}: not a DeepSeek-V4 hsfq file", path.display()));
        }
        let cfg = DeepSeekV4Config::from_json_str(f.metadata.get("config_json").ok_or("hsfq: missing config_json")?)?;
        let linear_format = LinearFormat::parse(f.metadata.get("linear_format").map(|s| s.as_str()).unwrap_or("nf4"))?;
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let embed_tokens = f.read_f32("model.embed_tokens.weight")?;
        let norm = f.read_f32("model.norm.weight")?;
        let hc_head = read_hsfq_hc_head(&f, &cfg)?;

        let mut stages = Vec::with_capacity(backends.len());
        for ((be, &dev), range) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()) {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_v4_layer_hsfq(&be, &f, &cfg, li, &mut allocs)?);
            }
            stages.push(DeepSeekV4Stage {
                be,
                device_id: dev,
                range,
                layers,
                allocs,
                scratch: DevScratch::new(),
                lora: None,
                adam: None,
            });
        }
        let last = stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let (lm_head, lm_head_dev) = if f.info("lm_head.weight").is_some() {
            if !last.be.is_exact() && linear_format != LinearFormat::F32 {
                let lin = read_hsfq_linear(&f, "lm_head.weight", cfg.vocab_size, cfg.hidden_size)?;
                let dev = DevLinear::upload(&last.be, &lin, &mut last.allocs)?;
                if dev.is_device() {
                    (Vec::new(), Some(dev))
                } else {
                    (lin.to_f32(), None)
                }
            } else {
                (f.read_f32("lm_head.weight")?, None)
            }
        } else if !last.be.is_exact() && linear_format != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&last.be, &embed_tokens, cfg.vocab_size, cfg.hidden_size, true, &mut last.allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (embed_tokens.clone(), None)
        };

        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        let mut runner = Self {
            cfg,
            linear_format,
            embed_tokens,
            stages,
            norm,
            hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Load a DeepSeek-V4 HF directory directly, quantizing and sharding evenly across `backends`.
    pub fn from_hf_dir_sharded(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        lora_r: usize,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let devices: Vec<usize> = backends
            .iter()
            .enumerate()
            .map(|(i, b)| if i < b.device_count() { i } else { 0 })
            .collect();
        Self::from_hf_dir_sharded_with_devices(dir, fmt, backends, &devices, None, lora_r, lora_alpha, 42)
    }

    /// Load a DeepSeek-V4 HF directory sharded across explicit `devices` and optional `split` layer counts.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_dir_sharded_with_devices(
        dir: &Path,
        fmt: LinearFormat,
        backends: Vec<B>,
        devices: &[usize],
        split: Option<&[usize]>,
        lora_r: usize,
        lora_alpha: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if backends.is_empty() || backends.len() != devices.len() {
            return Err("gpipe v4: backends and devices must be non-empty and equal length".into());
        }
        let model = DeepSeekV4Model::load_hf_dir(dir)?;
        let cfg = model.cfg.clone();
        let ranges = ranges_from_split(cfg.num_hidden_layers, backends.len(), split)?;

        let mut stages = Vec::with_capacity(backends.len());
        for ((be, &dev), range) in backends.into_iter().zip(devices.iter()).zip(ranges.into_iter()) {
            be.set_device(dev)?;
            let mut allocs = Vec::new();
            let mut layers = Vec::with_capacity(range.len());
            for li in range.clone() {
                layers.push(load_v4_layer_model(&be, &cfg, &model.layers[li], fmt, &mut allocs)?);
            }
            stages.push(DeepSeekV4Stage {
                be,
                device_id: dev,
                range,
                layers,
                allocs,
                scratch: DevScratch::new(),
                lora: None,
                adam: None,
            });
        }

        let last = stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let (lm_head, lm_head_dev) = if !last.be.is_exact() && fmt != LinearFormat::F32 {
            let dev = DevLinear::from_f32_dense(&last.be, &model.lm_head, cfg.vocab_size, cfg.hidden_size, true, &mut last.allocs)?;
            (Vec::new(), Some(dev))
        } else {
            (model.lm_head, None)
        };
        let rope_inv_freqs: Vec<Vec<f32>> = (0..cfg.num_hidden_layers).map(|li| v4_rope_inv_freq_layer(&cfg, li)).collect();
        let mut runner = Self {
            cfg,
            linear_format: fmt,
            embed_tokens: model.embed_tokens,
            stages,
            norm: model.norm,
            hc_head: model.hc_head,
            lm_head,
            lm_head_dev,
            rope_inv_freqs,
            lora_r: 0,
            lora_alpha: 0.0,
            lora_enabled: true,
            lora_registry: DsLoraRegistry::new(),
            prefix_cache: DeepSeekPrefixCache::with_budget_mb(DEFAULT_PREFIX_CACHE_ENTRIES, DEFAULT_PREFIX_CACHE_MB),
        };
        if lora_r > 0 {
            runner.init_lora(lora_r, lora_alpha, seed);
        }
        Ok(runner)
    }

    /// Return the layer range owned by each pipeline stage.
    pub fn stage_ranges(&self) -> Vec<Range<usize>> {
        self.stages.iter().map(|s| s.range.clone()).collect()
    }

    /// Configure the LRU prefix KV-cache memory budget in MiB (`0` disables caching).
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        self.prefix_cache.set_budget_mb(max_mb);
    }

    /// Snapshot current prefix KV-cache statistics (`hits`, `misses`, `saved_prefill_tokens`).
    pub fn prefix_cache_stats(&self) -> DeepSeekPrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clear all cached prefix KV states.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
    }

    /// Total quantized linear layers across all stages.
    pub fn quantized_linear_count(&self) -> usize {
        self.stages.iter().map(|s| count_v4_quantized_layers(&s.layers)).sum()
    }

    /// Initialize QLoRA adapters + per-stage AdamW state (identical RNG order to single-device runner).
    pub fn init_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let full = DeepSeekV4Lora::init(&self.cfg, r, alpha, &mut rng);
        self.lora_r = r;
        self.lora_alpha = alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = full.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
        }
        self.prefix_cache.clear();
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        self.lora_enabled = enabled;
    }

    /// Register a named LoRA adapter in memory for zero-reload hot-swapping across all GPipe stages.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> Result<u64, String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_registry.register(name, set)
    }

    /// Hot-swap the active LoRA adapter in memory across all GPipe stages (`None` / `"base"` disables LoRA with `adapter_id = 0`).
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> Result<u64, String> {
        match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("base") => {
                self.lora_enabled = false;
                self.lora_registry.set_active(0, None);
                Ok(0)
            }
            Some(n) => {
                let (id, adapter) = self
                    .lora_registry
                    .get(n)
                    .ok_or_else(|| format!("unknown DeepSeek-V4 pipe LoRA adapter '{n}'"))?;
                if self.lora_registry.active_id() == id && self.lora_enabled && self.lora_r > 0 {
                    return Ok(id);
                }
                let r = adapter.r;
                let alpha = adapter.alpha;
                let stage_slices: Vec<Vec<CsaLoraLayer>> = self
                    .stages
                    .iter()
                    .map(|st| adapter.layers[st.range.clone()].to_vec())
                    .collect();
                self.lora_r = r;
                self.lora_alpha = alpha;
                self.lora_enabled = true;
                for (st, slice) in self.stages.iter_mut().zip(stage_slices.into_iter()) {
                    st.lora = Some(slice);
                }
                self.lora_registry.set_active(id, Some(n.to_string()));
                Ok(id)
            }
        }
    }

    /// Return all registered LoRA adapter names.
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.registered_names()
    }

    /// Return the currently active `adapter_id` (`0` when base model / LoRA disabled).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_id()
        } else {
            0
        }
    }

    /// Return the currently active registered adapter name, if any.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_registry.active_name()
        } else {
            None
        }
    }

    pub fn lora_snapshot(&self) -> Option<DeepSeekV4Lora> {
        if self.lora_r == 0 || self.stages.iter().any(|s| s.lora.is_none()) {
            return None;
        }
        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for st in &self.stages {
            layers.extend_from_slice(st.lora.as_ref().unwrap());
        }
        Some(DeepSeekV4Lora { r: self.lora_r, alpha: self.lora_alpha, layers })
    }

    pub fn set_lora_snapshot(&mut self, set: &DeepSeekV4Lora) -> Result<(), String> {
        if set.layers.len() != self.cfg.num_hidden_layers {
            return Err("gpipe v4: lora snapshot layer count mismatch".into());
        }
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            if st.adam.as_ref().map_or(true, |a| a.m.len() != total) {
                st.adam = Some(AdamState::new(total));
            }
            st.lora = Some(slice);
        }
        Ok(())
    }

    pub fn save_lora(&self, path: &Path) -> Result<(), String> {
        let snap = self.lora_snapshot().ok_or("save_lora: LoRA not initialized")?;
        save_v4_lora_file(path, &self.cfg, snap.r, snap.alpha, &snap.layers)
    }

    pub fn load_lora(&mut self, path: &Path) -> Result<(), String> {
        let set = load_v4_lora_file(path, &self.cfg)?;
        self.lora_r = set.r;
        self.lora_alpha = set.alpha;
        self.lora_enabled = true;
        let id = self.lora_registry.allocate_ephemeral_id();
        self.lora_registry.set_active(id, None);
        for st in &mut self.stages {
            let slice = set.layers[st.range.clone()].to_vec();
            let total = v4_lora_layers_numel(&slice);
            st.lora = Some(slice);
            st.adam = Some(AdamState::new(total));
        }
        self.prefix_cache.clear();
        Ok(())
    }

    fn lora_scale(&self) -> f32 {
        if self.lora_enabled && self.lora_r > 0 {
            self.lora_alpha / self.lora_r as f32
        } else {
            0.0
        }
    }

    fn embed_streams(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let m = self.cfg.hc_mult;
        let mut out = vec![0.0f32; tokens.len() * m * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = &self.embed_tokens[tok as usize * h..(tok as usize + 1) * h];
            for s in 0..m {
                out[(t * m + s) * h..(t * m + s + 1) * h].copy_from_slice(emb);
            }
        }
        out
    }

    fn collapse_streams(&self, streams: &[f32], n_tok: usize) -> Vec<f32> {
        self.hc_head.forward(streams, n_tok)
    }

    fn lm_head_fwd(&mut self, x_norm: &[f32], m: usize) -> BResult<Vec<f32>> {
        if let Some(ref dev) = self.lm_head_dev {
            let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
            last.be.set_device(last.device_id)?;
            return dev.forward(&last.be, &mut last.scratch, x_norm, m);
        }
        let mut logits = vec![0.0f32; m * self.cfg.vocab_size];
        sgemm(false, true, m, self.cfg.vocab_size, self.cfg.hidden_size, 1.0, x_norm, &self.lm_head, 0.0, &mut logits);
        Ok(logits)
    }

    fn lm_head_bwd(&mut self, dlogits: &[f32], m: usize) -> BResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let mut dh = vec![0.0f32; m * h];
        if let Some(ref dev) = self.lm_head_dev {
            let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
            last.be.set_device(last.device_id)?;
            dev.backward_dx(&last.be, &mut last.scratch, dlogits, m, &mut dh)?;
            return Ok(dh);
        }
        sgemm(false, false, m, h, self.cfg.vocab_size, 1.0, dlogits, &self.lm_head, 0.0, &mut dh);
        Ok(dh)
    }

    /// Full-sequence sharded forward pass across all GPipe stages (passing mHC streams across boundaries).
    pub fn forward(&mut self, tokens: &[u32]) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, None,
            )?;
        }
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let mut logits = self.lm_head_fwd(&x_norm, n_tok)?;
        let _ = &mut logits;
        Ok(logits)
    }

    /// Sharded forward pass returning `(logits [n_tok, vocab], target_logprobs [targets.len()])`.
    pub fn forward_logits_and_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<(Vec<f32>, Vec<f32>)> {
        let logits = self.forward(tokens)?;
        let lp = logprobs_from_logits(&logits, targets, self.cfg.vocab_size);
        Ok((logits, lp))
    }

    /// Sharded forward pass returning only per-token target log-probabilities (on-GPU `ce_rows`, zero logits D2H).
    pub fn forward_logprobs(&mut self, tokens: &[u32], targets: &[i32]) -> BResult<Vec<f32>> {
        if self.lm_head_dev.is_none() {
            return Ok(self.forward_logits_and_logprobs(tokens, targets)?.1);
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, None,
            )?;
        }
        let hidden = self.collapse_streams(&streams, n_tok);
        let mut x_norm = vec![0.0f32; n_tok * h];
        let mut inv = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
        last.be.set_device(last.device_id)?;
        let d_x_norm = last.scratch.upload_slot(&last.be, 71, &x_norm)?;
        let dev = self.lm_head_dev.as_ref().unwrap();
        head_logprobs_dev(&last.be, &mut last.scratch, d_x_norm, dev, targets, n_tok, h, self.cfg.vocab_size)
    }

    /// Incremental sharded forward pass using compressed `CsaKvCache`.
    pub fn forward_with_cache(&mut self, tokens: &[u32], cache: &mut CsaKvCache) -> BResult<Vec<f32>> {
        self.forward_with_cache_inner(tokens, cache, false)
    }

    fn forward_with_cache_inner(&mut self, tokens: &[u32], cache: &mut CsaKvCache, last_only: bool) -> BResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        if cache.seq_len > 0 && n_tok > 1 {
            let mut out = if last_only { Vec::new() } else { Vec::with_capacity(n_tok * self.cfg.vocab_size) };
            for i in 0..n_tok {
                let want = !last_only || i + 1 == n_tok;
                let step = self.forward_with_cache_inner(&tokens[i..i + 1], cache, want)?;
                if want {
                    if last_only {
                        out = step;
                    } else {
                        out.extend_from_slice(&step);
                    }
                }
            }
            return Ok(out);
        }
        let h = self.cfg.hidden_size;
        let mut streams = self.embed_streams(tokens);
        let lscale = self.lora_scale();
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let lora_sl = if self.lora_enabled { st.lora.as_deref() } else { None };
            streams = v4_run_layers_infer(
                &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers, st.range.start,
                streams, tokens, n_tok, lora_sl, lscale, Some(cache),
            )?;
        }
        cache.advance(n_tok);
        let hidden = self.collapse_streams(&streams, n_tok);
        let (rows_h, m_out) = if last_only {
            (&hidden[(n_tok - 1) * h..], 1usize)
        } else {
            (hidden.as_slice(), n_tok)
        };
        let mut x_norm = vec![0.0f32; m_out * h];
        let mut inv = vec![0.0f32; m_out];
        rmsnorm_rows(rows_h, &self.norm, m_out, h, self.cfg.rms_norm_eps, &mut x_norm, &mut inv);
        let logits = self.lm_head_fwd(&x_norm, m_out)?;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v4 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let mut cache = CsaKvCache::new(&self.cfg);
        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut logits = self.forward_with_cache_inner(prompt, &mut cache, true)?;
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Autoregressive multi-stage generation with LRU prefix KV-cache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stop_tokens: &[u32],
        mut on_logits: Option<&mut dyn FnMut(&mut [f32])>,
        mut on_token: impl FnMut(u32),
    ) -> BResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err("deepseek_v4 pipe runner: empty prompt".into());
        }
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let v = self.cfg.vocab_size;
        let adapter_id = self.active_adapter_id();
        let (mut cache, mut logits) = match self.prefix_cache.longest_prefix_match_for(adapter_id, prompt) {
            Some((matched_len, DeepSeekPrefixState::V4(mut cached), exact_logits)) => {
                if matched_len == prompt.len() {
                    if let Some(last_l) = exact_logits {
                        (cached, last_l)
                    } else {
                        let l = self.forward_with_cache_inner(&prompt[matched_len - 1..], &mut cached, true)?;
                        (cached, l)
                    }
                } else {
                    let l = self.forward_with_cache_inner(&prompt[matched_len..], &mut cached, true)?;
                    (cached, l)
                }
            }
            _ => {
                let mut fresh = CsaKvCache::new(&self.cfg);
                let l = self.forward_with_cache_inner(prompt, &mut fresh, true)?;
                (fresh, l)
            }
        };
        let prompt_last_logits = logits[logits.len() - v..].to_vec();
        self.prefix_cache.insert_for(
            adapter_id,
            prompt.to_vec(),
            DeepSeekPrefixState::V4(cache.clone()),
            prompt_last_logits,
        );

        let mut rng = Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut generated = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let start = logits.len() - v;
            let last = &mut logits[start..];
            if let Some(ref mut proc_fn) = on_logits {
                proc_fn(last);
            }
            let next = helium_core::sample_token(last, &history, sampler, &mut rng) as u32;
            generated.push(next);
            history.push(next as i32);
            on_token(next);
            if stop_tokens.contains(&next) {
                break;
            }
            if step + 1 < max_new {
                logits = self.forward_with_cache(&[next], &mut cache)?;
            }
        }
        if cache.seq_len > prompt.len() {
            let extra = cache.seq_len - prompt.len();
            let mut full_tokens = Vec::with_capacity(cache.seq_len);
            full_tokens.extend_from_slice(prompt);
            full_tokens.extend_from_slice(&generated[..extra]);
            let end_last_logits = logits[logits.len() - v..].to_vec();
            self.prefix_cache.insert_for(
                adapter_id,
                full_tokens,
                DeepSeekPrefixState::V4(cache),
                end_last_logits,
            );
        }
        Ok(generated)
    }

    fn forward_train_stages(&mut self, tokens: &[u32]) -> BResult<(Vec<f32>, Vec<f32>, Vec<f32>, V4PipeSaved)> {
        if self.lora_r == 0 {
            return Err("gpipe v4: call init_lora first".into());
        }
        let n_tok = tokens.len();
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut streams = self.embed_streams(tokens);
        let mut stage_saved = Vec::with_capacity(self.stages.len());
        for st in &mut self.stages {
            st.be.set_device(st.device_id)?;
            let (st_out, saved) = v4_run_layers_train(
                &st.be,
                &mut st.scratch,
                &self.cfg,
                &self.rope_inv_freqs,
                &st.layers,
                st.range.start,
                streams,
                tokens,
                n_tok,
                st.lora.as_deref(),
                lscale,
            )?;
            streams = st_out;
            stage_saved.push(saved);
        }
        let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
        let mut h_final = vec![0.0f32; n_tok * h];
        let mut inv_final = vec![0.0f32; n_tok];
        rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
        let logits = self.lm_head_fwd(&h_final, n_tok)?;
        let _ = v;
        Ok((logits, hidden, inv_final, V4PipeSaved { hc_head: hc_head_saved.unwrap(), stages: stage_saved }))
    }

    fn backward_train_stages(
        &mut self,
        hidden: &[f32],
        inv_final: &[f32],
        stage_saved: &V4PipeSaved,
        dlogits: &[f32],
        n_tok: usize,
        stage_grads: &mut [Vec<CsaLoraLayer>],
    ) -> BResult {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let _ = v;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let dh_final = self.lm_head_bwd(dlogits, n_tok)?;
        let mut dh = vec![0.0f32; n_tok * h];
        rmsnorm_rows_bwd(hidden, &self.norm, inv_final, &dh_final, n_tok, h, &mut dh);

        let mut dstreams = self.hc_head.backward(&stage_saved.hc_head, &dh, n_tok);

        for si in (0..self.stages.len()).rev() {
            let st = &mut self.stages[si];
            st.be.set_device(st.device_id)?;
            dstreams = v4_run_layers_backward_train(
                &st.be,
                &mut st.scratch,
                &self.cfg,
                &self.rope_inv_freqs,
                &st.layers,
                st.range.start,
                &stage_saved.stages[si],
                dstreams,
                n_tok,
                st.lora.as_deref(),
                &mut stage_grads[si],
                lscale,
                si > 0,
            )?;
        }
        Ok(())
    }

    fn zero_stage_grads(&self) -> Result<Vec<Vec<CsaLoraLayer>>, String> {
        let mut out = Vec::with_capacity(self.stages.len());
        for st in &self.stages {
            let l = st.lora.as_ref().ok_or("gpipe v4: call init_lora first")?;
            out.push(v4_lora_layers_zeros_like(l));
        }
        Ok(out)
    }

    fn apply_stage_adam(&mut self, stage_grads: &[Vec<CsaLoraLayer>], lr: f32, weight_decay: f32) {
        for (st, g) in self.stages.iter_mut().zip(stage_grads.iter()) {
            v4_adam_update_layers(
                st.lora.as_mut().unwrap(),
                g,
                st.adam.as_mut().unwrap(),
                lr,
                weight_decay,
            );
        }
    }

    /// Run one GPipe sharded DeepSeek-V4 SFT step.
    pub fn sft_step(&mut self, tokens: &[u32], targets: &[i32], lr: f32, weight_decay: f32) -> BResult<f32> {
        self.sft_step_batch(&[(tokens, targets)], lr, weight_decay)
    }

    /// Run one GPipe sharded DeepSeek-V4 SFT step with micro-batch gradient accumulation across stages.
    pub fn sft_step_batch(&mut self, batch: &[(&[u32], &[i32])], lr: f32, weight_decay: f32) -> BResult<f32> {
        if batch.is_empty() {
            return Err("gpipe v4 sft_step_batch: empty batch".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let scale = 1.0 / batch.len() as f32;
        let mut loss_sum = 0.0f32;
        let gpu_ce = self.lm_head_dev.is_some();
        for &(tokens, targets) in batch {
            if gpu_ce && targets.len() == tokens.len() {
                let n_tok = tokens.len();
                let n_valid = targets.iter().filter(|&&t| t != -100 && t >= 0 && (t as usize) < v).count();
                if n_valid == 0 {
                    continue;
                }
                let mut streams = self.embed_streams(tokens);
                let mut stage_saved = Vec::with_capacity(self.stages.len());
                for st in &mut self.stages {
                    st.be.set_device(st.device_id)?;
                    let (st_out, saved) = v4_run_layers_train(
                        &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers,
                        st.range.start, streams, tokens, n_tok, st.lora.as_deref(), lscale,
                    )?;
                    streams = st_out;
                    stage_saved.push(saved);
                }
                let (hidden, hc_head_saved) = self.hc_head.forward_inner(&streams, n_tok, true);
                let mut h_final = vec![0.0f32; n_tok * h];
                let mut inv_final = vec![0.0f32; n_tok];
                rmsnorm_rows(&hidden, &self.norm, n_tok, h, self.cfg.rms_norm_eps, &mut h_final, &mut inv_final);
                let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                last.be.set_device(last.device_id)?;
                let d_x_norm = last.scratch.upload_slot(&last.be, 71, &h_final)?;
                let d_dh_final = last.scratch.slot(&last.be, 72, n_tok * h * 4)?;
                let w = -scale / (n_valid as f32);
                let weights = vec![w; n_tok];
                let logp = head_weighted_ce_bwd_dev(
                    &last.be, &mut last.scratch, d_x_norm, self.lm_head_dev.as_ref().unwrap(),
                    targets, &weights, n_tok, h, v, d_dh_final,
                )?;
                let loss = -logp.iter().map(|&x| x as f64).sum::<f64>() as f32 / (n_valid as f32);
                loss_sum += loss * scale;
                let dh_final: Vec<f32> = download(&last.be, d_dh_final, n_tok * h)?;
                let mut dh = vec![0.0f32; n_tok * h];
                rmsnorm_rows_bwd(&hidden, &self.norm, &inv_final, &dh_final, n_tok, h, &mut dh);
                let mut dstreams = self.hc_head.backward(hc_head_saved.as_ref().unwrap(), &dh, n_tok);
                for si in (0..self.stages.len()).rev() {
                    let st = &mut self.stages[si];
                    st.be.set_device(st.device_id)?;
                    dstreams = v4_run_layers_backward_train(
                        &st.be, &mut st.scratch, &self.cfg, &self.rope_inv_freqs, &st.layers,
                        st.range.start, &stage_saved[si], dstreams, n_tok, st.lora.as_deref(),
                        &mut stage_grads[si], lscale, si > 0,
                    )?;
                }
            } else {
                let (logits, hidden, h_norm, stage_saved) = self.forward_train_stages(tokens)?;
                let (loss, mut dlogits) = cross_entropy(&logits, targets, v, -100);
                if batch.len() > 1 {
                    for g in &mut dlogits {
                        *g *= scale;
                    }
                }
                loss_sum += loss * scale;
                self.backward_train_stages(&hidden, &h_norm, &stage_saved, &dlogits, tokens.len(), &mut stage_grads)?;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(loss_sum)
    }

    /// Run one GPipe sharded DeepSeek-V4 Bradley-Terry DPO step.
    #[allow(clippy::too_many_arguments)]
    pub fn dpo_step(
        &mut self,
        chosen_tokens: &[u32],
        chosen_targets: &[i32],
        rejected_tokens: &[u32],
        rejected_targets: &[i32],
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        self.dpo_step_batch(
            &[(
                chosen_tokens,
                chosen_targets,
                rejected_tokens,
                rejected_targets,
                ref_chosen_logp,
                ref_rejected_logp,
            )],
            beta,
            label_smoothing,
            lr,
            weight_decay,
        )
    }

    /// Run one GPipe sharded DeepSeek-V4 Bradley-Terry DPO step with micro-batch gradient accumulation.
    #[allow(clippy::type_complexity)]
    pub fn dpo_step_batch(
        &mut self,
        pairs: &[(&[u32], &[i32], &[u32], &[i32], f64, f64)],
        beta: f64,
        label_smoothing: f64,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekDpoStats> {
        if pairs.is_empty() {
            return Err("gpipe v4 dpo_step_batch: empty pairs".into());
        }
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let lscale = self.lora_alpha / self.lora_r as f32;
        let mut stage_grads = self.zero_stage_grads()?;
        let n_pairs = pairs.len() as f64;
        let mut st = DeepSeekDpoStats::default();
        let gpu_ce = self.lm_head_dev.is_some();
        for &(c_toks, c_tgs, r_toks, r_tgs, ref_c, ref_r) in pairs {
            if gpu_ce && c_tgs.len() == c_toks.len() && r_tgs.len() == r_toks.len() {
                // Forward chosen (logp only, no logits D2H)
                let nc = c_toks.len();
                let mut st_c = self.embed_streams(c_toks);
                let mut sv_c = Vec::with_capacity(self.stages.len());
                for stg in &mut self.stages {
                    stg.be.set_device(stg.device_id)?;
                    let (out, sv) = v4_run_layers_train(
                        &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                        stg.range.start, st_c, c_toks, nc, stg.lora.as_deref(), lscale,
                    )?;
                    st_c = out;
                    sv_c.push(sv);
                }
                let (hidden_c, hc_c) = self.hc_head.forward_inner(&st_c, nc, true);
                let mut hf_c = vec![0.0f32; nc * h];
                let mut inv_c = vec![0.0f32; nc];
                rmsnorm_rows(&hidden_c, &self.norm, nc, h, self.cfg.rms_norm_eps, &mut hf_c, &mut inv_c);
                let lp_c = {
                    let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                    last.be.set_device(last.device_id)?;
                    let d_xn = last.scratch.upload_slot(&last.be, 71, &hf_c)?;
                    head_logprobs_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), c_tgs, nc, h, v)?
                };
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                // Forward rejected (logp only, no logits D2H)
                let nr = r_toks.len();
                let mut st_r = self.embed_streams(r_toks);
                let mut sv_r = Vec::with_capacity(self.stages.len());
                for stg in &mut self.stages {
                    stg.be.set_device(stg.device_id)?;
                    let (out, sv) = v4_run_layers_train(
                        &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                        stg.range.start, st_r, r_toks, nr, stg.lora.as_deref(), lscale,
                    )?;
                    st_r = out;
                    sv_r.push(sv);
                }
                let (hidden_r, hc_r) = self.hc_head.forward_inner(&st_r, nr, true);
                let mut hf_r = vec![0.0f32; nr * h];
                let mut inv_r = vec![0.0f32; nr];
                rmsnorm_rows(&hidden_r, &self.norm, nr, h, self.cfg.rms_norm_eps, &mut hf_r, &mut inv_r);
                let lp_r = {
                    let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                    last.be.set_device(last.device_id)?;
                    let d_xn = last.scratch.upload_slot(&last.be, 71, &hf_r)?;
                    head_logprobs_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), r_tgs, nr, h, v)?
                };
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let w_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let w_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                for (hf, hid, inv, hc_sv, sv_all, tgs, wts, nt) in [
                    (&hf_c, &hidden_c, &inv_c, hc_c.as_ref().unwrap(), &sv_c, c_tgs, &w_c, nc),
                    (&hf_r, &hidden_r, &inv_r, hc_r.as_ref().unwrap(), &sv_r, r_tgs, &w_r, nr),
                ] {
                    let dh_final: Vec<f32> = {
                        let last = self.stages.last_mut().ok_or("gpipe v4: no stages")?;
                        last.be.set_device(last.device_id)?;
                        let d_xn = last.scratch.upload_slot(&last.be, 71, hf)?;
                        let d_dhf = last.scratch.slot(&last.be, 72, nt * h * 4)?;
                        head_weighted_ce_bwd_dev(&last.be, &mut last.scratch, d_xn, self.lm_head_dev.as_ref().unwrap(), tgs, wts, nt, h, v, d_dhf)?;
                        download(&last.be, d_dhf, nt * h)?
                    };
                    let mut dh = vec![0.0f32; nt * h];
                    rmsnorm_rows_bwd(hid, &self.norm, inv, &dh_final, nt, h, &mut dh);
                    let mut dstreams = self.hc_head.backward(hc_sv, &dh, nt);
                    for si in (0..self.stages.len()).rev() {
                        let stg = &mut self.stages[si];
                        stg.be.set_device(stg.device_id)?;
                        dstreams = v4_run_layers_backward_train(
                            &stg.be, &mut stg.scratch, &self.cfg, &self.rope_inv_freqs, &stg.layers,
                            stg.range.start, &sv_all[si], dstreams, nt, stg.lora.as_deref(),
                            &mut stage_grads[si], lscale, si > 0,
                        )?;
                    }
                }

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            } else {
                let (logits_c, hidden_c, h_norm_c, saved_c) = self.forward_train_stages(c_toks)?;
                let lp_c = logprobs_from_logits(&logits_c, c_tgs, v);
                let pi_c: f64 = lp_c.iter().map(|&x| x as f64).sum();

                let (logits_r, hidden_r, h_norm_r, saved_r) = self.forward_train_stages(r_toks)?;
                let lp_r = logprobs_from_logits(&logits_r, r_tgs, v);
                let pi_r: f64 = lp_r.iter().map(|&x| x as f64).sum();

                let (loss, gc, gr) = dpo_pair_loss(pi_c, pi_r, ref_c, ref_r, beta, label_smoothing);
                let gc_s = (gc / n_pairs) as f32;
                let gr_s = (gr / n_pairs) as f32;
                let dlogp_c: Vec<f32> = c_tgs.iter().map(|&t| if t != -100 && t >= 0 { gc_s } else { 0.0 }).collect();
                let dlogp_r: Vec<f32> = r_tgs.iter().map(|&t| if t != -100 && t >= 0 { gr_s } else { 0.0 }).collect();

                let dlogits_c = dlogits_from_dlogp(&logits_c, c_tgs, &dlogp_c, v);
                self.backward_train_stages(&hidden_c, &h_norm_c, &saved_c, &dlogits_c, c_toks.len(), &mut stage_grads)?;

                let dlogits_r = dlogits_from_dlogp(&logits_r, r_tgs, &dlogp_r, v);
                self.backward_train_stages(&hidden_r, &h_norm_r, &saved_r, &dlogits_r, r_toks.len(), &mut stage_grads)?;

                let cr = beta * (pi_c - ref_c);
                let rjr = beta * (pi_r - ref_r);
                st.loss += loss / n_pairs;
                st.margin += (cr - rjr) / n_pairs;
                st.accuracy += if cr > rjr { 1.0 / n_pairs } else { 0.0 };
                st.chosen_reward += cr / n_pairs;
                st.rejected_reward += rjr / n_pairs;
            }
        }
        self.apply_stage_adam(&stage_grads, lr, weight_decay);
        Ok(st)
    }

    /// Run one GPipe sharded DeepSeek-V4 clipped GRPO step across grouped completions.
    #[allow(clippy::too_many_arguments)]
    pub fn grpo_step(
        &mut self,
        samples: &[DeepSeekGrpoSample<'_>],
        eps_lo: f64,
        eps_hi: f64,
        beta: f64,
        token_norm: bool,
        lr: f32,
        weight_decay: f32,
    ) -> BResult<DeepSeekGrpoStats> {
        let v = self.cfg.vocab_size;
        let denom = if token_norm {
            samples
                .iter()
                .map(|s| s.targets.iter().filter(|&&t| t != -100 && t >= 0).count() as f64)
                .sum::<f64>()
        } else {
            samples
                .iter()
                .filter(|s| s.targets.iter().any(|&t| t != -100 && t >= 0))
                .count() as f64
        }
        .max(1.0);

        let mut stage_grads = self.zero_stage_grads()?;
        let mut loss_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut clipped = 0usize;
        let mut total_tokens = 0usize;

        for idxs in group_grpo_sample_indices(samples, beta) {
            let s0 = &samples[idxs[0]];
            let (logits, hidden, h_norm, saved) = self.forward_train_stages(s0.tokens)?;
            let lp = logprobs_from_logits(&logits, s0.targets, v);
            let mut dlogp_sum = vec![0.0f32; s0.targets.len()];
            let mut grp_tokens = 0usize;
            for idx in idxs {
                let s = &samples[idx];
                let old_lp = s.old_logprobs.unwrap_or(&lp);
                let ref_lp = s.ref_logprobs.unwrap_or(&[]);
                let (sl, sk, sc, st, dlogp) = grpo_sample_loss(
                    s.targets,
                    s.advantage,
                    &lp,
                    old_lp,
                    ref_lp,
                    eps_lo,
                    eps_hi,
                    beta,
                    token_norm,
                    denom,
                );
                if st > 0 {
                    for (dst, &src) in dlogp_sum.iter_mut().zip(&dlogp) {
                        *dst += src;
                    }
                    loss_sum += sl;
                    kl_sum += sk;
                    clipped += sc;
                    grp_tokens += st;
                }
            }
            if grp_tokens > 0 {
                if dlogp_sum.iter().any(|&g| g != 0.0) {
                    let dlogits = dlogits_from_dlogp(&logits, s0.targets, &dlogp_sum, v);
                    self.backward_train_stages(&hidden, &h_norm, &saved, &dlogits, s0.tokens.len(), &mut stage_grads)?;
                }
                total_tokens += grp_tokens;
            }
        }
        if total_tokens > 0 {
            self.apply_stage_adam(&stage_grads, lr, weight_decay);
        }
        Ok(DeepSeekGrpoStats {
            loss: loss_sum,
            kl_mean: if total_tokens > 0 { kl_sum / total_tokens as f64 } else { 0.0 },
            clipped,
            tokens: total_tokens,
        })
    }
}

// ----------------------------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::HostBackend;

    fn tiny_v3_cfg() -> DeepSeekV3Config {
        DeepSeekV3Config {
            model_type: "deepseek_v3".into(),
            vocab_size: 128,
            hidden_size: 64,
            num_hidden_layers: 2,
            intermediate_size: 64,
            moe_intermediate_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            q_lora_rank: Some(64),
            kv_lora_rank: 64,
            qk_nope_head_dim: 16,
            qk_rope_head_dim: 8,
            v_head_dim: 16,
            n_routed_experts: 4,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            routed_scaling_factor: 2.5,
            n_group: 2,
            topk_group: 1,
            scoring_func: ScoringFunc::Sigmoid,
            norm_topk_prob: true,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 1.0,
            rope_orig_max_pos: 0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_mscale: 1.0,
            rope_mscale_all_dim: 0.0,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
            index_head_dim: 0,
            index_n_heads: 0,
            index_topk: 0,
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    }

    #[test]
    fn deepseek_v3_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 11);
        let dir = std::env::temp_dir().join(format!("helium_dsv3_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [3u32, 9, 14, 2, 7];
        let targets = [9i32, 14, 2, 7, 11];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v3_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v3_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v3"));

            let mut runner = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 10, "V3 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.90, "V3 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = MlaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V3 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 21);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V3 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        // Make moe_intermediate_size=64 so both NF4 (64) and MXFP4 (32) quantize experts on device
        cfg.moe_intermediate_size = 64;
        let fp32 = DeepSeekV4Model::init_random(cfg, 33);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [4u32, 12, 8, 19, 5];
        let targets = [12i32, 8, 19, 5, 22];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v4_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v4_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v4"));

            let mut runner = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 0, "V4 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.88, "V4 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = CsaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V4 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 44);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V4 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_gpipe_2stage_matches_single_device_fwd_bwd_and_sft() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 19);
        let dir = std::env::temp_dir().join(format!("helium_dsv3_gpipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let hsfq = dir.join("v3_nf4.hsfq");
        convert_deepseek_v3_to_hsfq(&dir, &hsfq, LinearFormat::Nf4).unwrap();

        let mut single = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let mut pipe = DeepSeekV3PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        assert_eq!(pipe.stage_ranges(), vec![0..1, 1..2]);
        assert_eq!(pipe.quantized_linear_count(), single.quantized_linear_count());

        let tokens = [3u32, 9, 14, 2, 7];
        let targets = [-100i32, 14, 2, 7, 11];

        // Forward logits & logprobs parity
        let (l_single, lp_single) = single.forward_logits_and_logprobs(&tokens, &targets).unwrap();
        let (l_pipe, lp_pipe) = pipe.forward_logits_and_logprobs(&tokens, &targets).unwrap();
        let max_fwd_diff = l_single
            .iter()
            .zip(l_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fwd_diff < 1e-4, "V3 GPipe forward max_diff {max_fwd_diff}");
        let max_lp_diff = lp_single
            .iter()
            .zip(lp_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_lp_diff < 1e-4, "V3 GPipe logprobs max_diff {max_lp_diff}");

        // SFT parity + loss decrease
        single.init_lora(4, 8.0, 77);
        pipe.init_lora(4, 8.0, 77);
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..6 {
            let ls = single.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let lp = pipe.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            assert!((ls - lp).abs() < 1e-4, "V3 GPipe SFT step {step} loss mismatch: {ls} vs {lp}");
            if step == 0 {
                first_loss = lp;
            }
            last_loss = lp;
        }
        assert!(last_loss < first_loss, "V3 GPipe SFT loss did not decrease: {first_loss} -> {last_loss}");

        // Post-SFT forward logits parity
        let l_single_after = single.forward(&tokens).unwrap();
        let l_pipe_after = pipe.forward(&tokens).unwrap();
        let max_after_diff = l_single_after
            .iter()
            .zip(l_pipe_after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_after_diff < 1e-4, "V3 GPipe post-SFT max_diff {max_after_diff}");

        // Save/load LoRA round-trip parity
        let lora_path = dir.join("v3_lora.safetensors");
        pipe.save_lora(&lora_path).unwrap();
        let mut pipe2 = DeepSeekV3PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        pipe2.load_lora(&lora_path).unwrap();
        let l_reloaded = pipe2.forward(&tokens).unwrap();
        let max_reload_diff = l_pipe_after
            .iter()
            .zip(l_reloaded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_reload_diff < 1e-5, "V3 LoRA reload max_diff {max_reload_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_gpipe_2stage_matches_single_device_fwd_bwd_dpo_and_grpo() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.moe_intermediate_size = 64;
        let fp32 = DeepSeekV4Model::init_random(cfg, 51);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_gpipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let hsfq = dir.join("v4_mxfp4.hsfq");
        convert_deepseek_v4_to_hsfq(&dir, &hsfq, LinearFormat::MxFp4).unwrap();

        let mut single = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let mut pipe = DeepSeekV4PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        assert_eq!(pipe.stage_ranges().len(), 2);
        assert_eq!(pipe.stage_ranges()[0].end, pipe.stage_ranges()[1].start);
        assert_eq!(pipe.stage_ranges()[1].end, single.cfg.num_hidden_layers);
        assert_eq!(pipe.quantized_linear_count(), single.quantized_linear_count());

        let tokens = [4u32, 12, 8, 19, 5];
        let targets = [-100i32, -100, 19, 5, 22];

        // 1. Forward logits parity (mHC streams across stage boundary)
        let l_single = single.forward(&tokens).unwrap();
        let l_pipe = pipe.forward(&tokens).unwrap();
        let max_fwd_diff = l_single
            .iter()
            .zip(l_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fwd_diff < 1e-4, "V4 GPipe forward max_diff {max_fwd_diff}");

        // 2. SFT parity + loss drop
        single.init_lora(4, 8.0, 88);
        pipe.init_lora(4, 8.0, 88);
        let mut sft0 = 0.0f32;
        let mut sft_last = 0.0f32;
        for step in 0..5 {
            let ls = single.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let lp = pipe.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            assert!((ls - lp).abs() < 1e-4, "V4 GPipe SFT step {step} mismatch: {ls} vs {lp}");
            if step == 0 {
                sft0 = lp;
            }
            sft_last = lp;
        }
        assert!(sft_last < sft0, "V4 GPipe SFT loss did not drop: {sft0} -> {sft_last}");

        let sft_diff = single
            .forward(&tokens)
            .unwrap()
            .iter()
            .zip(pipe.forward(&tokens).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sft_diff < 1e-4, "V4 GPipe post-SFT logits max_diff {sft_diff}");

        // 3. DPO parity + margin increase
        single.init_lora(4, 8.0, 99);
        pipe.init_lora(4, 8.0, 99);
        let c_toks = [4u32, 12, 8, 19, 5];
        let c_tgs = [-100i32, -100, 19, 5, 22];
        let r_toks = [4u32, 12, 8, 3, 7];
        let r_tgs = [-100i32, -100, 3, 7, 15];
        let ref_c: f64 = single
            .forward_logits_and_logprobs(&c_toks, &c_tgs)
            .unwrap()
            .1
            .iter()
            .map(|&x| x as f64)
            .sum();
        let ref_r: f64 = single
            .forward_logits_and_logprobs(&r_toks, &r_tgs)
            .unwrap()
            .1
            .iter()
            .map(|&x| x as f64)
            .sum();

        let mut margin0 = 0.0f64;
        let mut margin_last = 0.0f64;
        for step in 0..6 {
            let ds = single
                .dpo_step(&c_toks, &c_tgs, &r_toks, &r_tgs, ref_c, ref_r, 0.2, 0.0, 2e-2, 0.0)
                .unwrap();
            let dp = pipe
                .dpo_step(&c_toks, &c_tgs, &r_toks, &r_tgs, ref_c, ref_r, 0.2, 0.0, 2e-2, 0.0)
                .unwrap();
            assert!(
                (ds.loss - dp.loss).abs() < 1e-4 && (ds.margin - dp.margin).abs() < 1e-4,
                "V4 GPipe DPO step {step} mismatch: {ds:?} vs {dp:?}"
            );
            if step == 0 {
                margin0 = dp.margin;
            }
            margin_last = dp.margin;
        }
        assert!(margin0.abs() < 1e-3, "initial DPO margin should be ~0, got {margin0}");
        assert!(margin_last > 0.05, "V4 GPipe DPO margin did not increase: {margin0} -> {margin_last}");

        let dpo_diff = single
            .forward(&c_toks)
            .unwrap()
            .iter()
            .zip(pipe.forward(&c_toks).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dpo_diff < 1e-4, "V4 GPipe post-DPO logits max_diff {dpo_diff}");

        // 4. GRPO parity (with -100 prompt masking + KL penalty)
        single.init_lora(4, 8.0, 105);
        pipe.init_lora(4, 8.0, 105);
        let (_, ref_lp_c) = single.forward_logits_and_logprobs(&c_toks, &c_tgs).unwrap();
        let (_, ref_lp_r) = single.forward_logits_and_logprobs(&r_toks, &r_tgs).unwrap();
        let samples = [
            DeepSeekGrpoSample {
                tokens: &c_toks,
                targets: &c_tgs,
                advantage: 1.0,
                old_logprobs: Some(&ref_lp_c),
                ref_logprobs: Some(&ref_lp_c),
            },
            DeepSeekGrpoSample {
                tokens: &r_toks,
                targets: &r_tgs,
                advantage: -1.0,
                old_logprobs: Some(&ref_lp_r),
                ref_logprobs: Some(&ref_lp_r),
            },
        ];
        for step in 0..3 {
            let gs = single.grpo_step(&samples, 0.2, 0.2, 0.02, false, 2e-2, 0.0).unwrap();
            let gp = pipe.grpo_step(&samples, 0.2, 0.2, 0.02, false, 2e-2, 0.0).unwrap();
            assert!(
                (gs.loss - gp.loss).abs() < 1e-4 && (gs.kl_mean - gp.kl_mean).abs() < 1e-4,
                "V4 GPipe GRPO step {step} mismatch: {gs:?} vs {gp:?}"
            );
            assert_eq!(gs.tokens, 6);
            assert_eq!(gp.tokens, 6);
        }
        let grpo_diff = single
            .forward(&c_toks)
            .unwrap()
            .iter()
            .zip(pipe.forward(&c_toks).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(grpo_diff < 1e-4, "V4 GPipe post-GRPO logits max_diff {grpo_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_backend_ops_match_fp32_cpu_ref_below_1e4() {
        let dir = std::env::temp_dir().join(format!("helium_ds_be_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // 1. DeepSeek-V3 FP32 parity (single-device + 2-stage GPipe vs DeepSeekV3Model)
        let v3_dir = dir.join("v3");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg, 101);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();

        let v3_tokens = [3u32, 9, 14, 2, 7, 11];
        let v3_ref_logits = v3_ref.forward(&v3_tokens, None);
        let mut v3_single = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        let mut v3_pipe = DeepSeekV3PipeRunner::from_hf_dir_sharded(
            &v3_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        let v3_s_logits = v3_single.forward(&v3_tokens).unwrap();
        let v3_p_logits = v3_pipe.forward(&v3_tokens).unwrap();
        let v3_s_err = v3_ref_logits
            .iter()
            .zip(v3_s_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let v3_p_err = v3_ref_logits
            .iter()
            .zip(v3_p_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v3_s_err < 1e-4, "V3 single-device vs FP32 CPU ref max_err {v3_s_err}");
        assert!(v3_p_err < 1e-4, "V3 2-stage GPipe vs FP32 CPU ref max_err {v3_p_err}");

        // 2. DeepSeek-V4 FP32 parity (mHC Sinkhorn, hash + sqrtsoftplus routing, sparse CSA index_topk=3 < seq=6)
        let v4_dir = dir.join("v4");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.index_topk = 3; // force sparse Lightning Indexer path (seq=6 > 3)
        v4_cfg.num_hash_layers = 1; // exercise both tid2eid hash routing (layer 0) and sqrtsoftplus routing (layer 1)
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg, 202);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();

        let v4_tokens = [4u32, 12, 8, 19, 5, 15];
        let v4_ref_logits = v4_ref.forward(&v4_tokens, None);
        let mut v4_single = DeepSeekV4BackendRunner::load_hf_dir(HostBackend::new(1), &v4_dir, LinearFormat::F32).unwrap();
        let mut v4_pipe = DeepSeekV4PipeRunner::from_hf_dir_sharded(
            &v4_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        let v4_s_logits = v4_single.forward(&v4_tokens).unwrap();
        let v4_p_logits = v4_pipe.forward(&v4_tokens).unwrap();
        let v4_s_err = v4_ref_logits
            .iter()
            .zip(v4_s_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let v4_p_err = v4_ref_logits
            .iter()
            .zip(v4_p_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v4_s_err < 1e-4, "V4 single-device vs FP32 CPU ref max_err {v4_s_err}");
        assert!(v4_p_err < 1e-4, "V4 2-stage GPipe vs FP32 CPU ref max_err {v4_p_err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_prefix_cache_multiturn_bit_exact_parity() {
        let dir = std::env::temp_dir().join(format!("helium_ds_prefix_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let greedy = SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };

        // 1. DeepSeek-V3 multi-turn + sibling-branch + exact-repeat prefix cache parity
        let v3_dir = dir.join("v3");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg, 303);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();
        let mut v3 = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        v3.set_prefix_cache_mb(32);

        let turn1 = vec![2u32, 5, 9, 13];
        let mut t1_cold_logits = Vec::new();
        let t1_cold = v3
            .generate_with_sampler(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t1_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut t1_cached_logits = Vec::new();
        let t1_cached = v3
            .generate_with_prefix_cache(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t1_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t1_cold, t1_cached);
        assert_eq!(t1_cold_logits, t1_cached_logits);
        let st1 = v3.prefix_cache_stats();
        assert_eq!(st1.misses, 1);
        assert_eq!(st1.hits, 0);

        // Turn 2: multi-turn continuation (turn1 + turn1's generated tokens + new user suffix)
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&t1_cached);
        turn2.extend_from_slice(&[4, 8]);
        let mut t2_cold_logits = Vec::new();
        let t2_cold = v3
            .generate_with_sampler(&turn2, 3, &greedy, 11, &[], Some(&mut |l| t2_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut t2_cached_logits = Vec::new();
        let t2_cached = v3
            .generate_with_prefix_cache(&turn2, 3, &greedy, 11, &[], Some(&mut |l| t2_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t2_cold, t2_cached, "V3 multi-turn tokens mismatch");
        let v3_t2_diff = t2_cold_logits
            .iter()
            .zip(t2_cached_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v3_t2_diff < 1e-5, "V3 multi-turn logits diff {v3_t2_diff}");
        let st2 = v3.prefix_cache_stats();
        assert_eq!(st2.hits, 1);
        assert!(st2.saved_prefill_tokens >= turn1.len() as u64, "expected saved_prefill_tokens >= {}, got {}", turn1.len(), st2.saved_prefill_tokens);

        // Turn 3: exact repeat of turn1 -> hits cached prompt with exact logits (0 prefill tokens)
        let mut t3_cached_logits = Vec::new();
        let t3_cached = v3
            .generate_with_prefix_cache(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t3_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t1_cold, t3_cached);
        assert_eq!(t1_cold_logits, t3_cached_logits);
        let st3 = v3.prefix_cache_stats();
        assert_eq!(st3.hits, 2);
        assert!(st3.saved_prefill_tokens >= st2.saved_prefill_tokens + turn1.len() as u64);

        // 2. DeepSeek-V4 multi-turn prefix cache parity (CSA + mHC + hash/sqrtsoftplus routing)
        let v4_dir = dir.join("v4");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.num_hash_layers = 1;
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg, 404);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();
        let mut v4 = DeepSeekV4BackendRunner::load_hf_dir(HostBackend::new(1), &v4_dir, LinearFormat::F32).unwrap();
        v4.set_prefix_cache_mb(32);

        let v4_t1 = vec![3u32, 7, 11, 15];
        let mut v4_t1_cold_logits = Vec::new();
        let v4_t1_cold = v4
            .generate_with_sampler(&v4_t1, 4, &greedy, 19, &[], Some(&mut |l| v4_t1_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut v4_t1_cached_logits = Vec::new();
        let v4_t1_cached = v4
            .generate_with_prefix_cache(&v4_t1, 4, &greedy, 19, &[], Some(&mut |l| v4_t1_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_t1_cold, v4_t1_cached);
        assert_eq!(v4_t1_cold_logits, v4_t1_cached_logits);

        // Multi-turn continuation on V4
        let mut v4_t2 = v4_t1.clone();
        v4_t2.extend_from_slice(&v4_t1_cached);
        v4_t2.extend_from_slice(&[6, 10]);
        let mut v4_t2_cold_logits = Vec::new();
        let v4_t2_cold = v4
            .generate_with_sampler(&v4_t2, 3, &greedy, 23, &[], Some(&mut |l| v4_t2_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut v4_t2_cached_logits = Vec::new();
        let v4_t2_cached = v4
            .generate_with_prefix_cache(&v4_t2, 3, &greedy, 23, &[], Some(&mut |l| v4_t2_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_t2_cold, v4_t2_cached, "V4 multi-turn tokens mismatch");
        let v4_t2_diff = v4_t2_cold_logits
            .iter()
            .zip(v4_t2_cached_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v4_t2_diff < 1e-5, "V4 multi-turn logits diff {v4_t2_diff}");
        let v4_st = v4.prefix_cache_stats();
        assert!(v4_st.hits >= 1);
        assert!(v4_st.saved_prefill_tokens >= v4_t1.len() as u64);

        // 3. Direct LRU eviction test on DeepSeekPrefixCache
        let mut lru = DeepSeekPrefixCache::new(2, 1024 * 1024);
        let mk_v3 = |len: usize| {
            let mut c = MlaKvCache::new(&tiny_v3_cfg());
            let d = c.entry_dim();
            for l in &mut c.layers {
                l.resize(len * d, 0.0);
            }
            c.seq_len = len;
            DeepSeekPrefixState::V3(c)
        };
        lru.insert(vec![1, 2], mk_v3(2), vec![0.0; 4]);
        lru.insert(vec![3, 4], mk_v3(2), vec![0.0; 4]);
        // Touch [1, 2] so [3, 4] becomes LRU
        assert!(lru.longest_prefix_match(&[1, 2, 9]).is_some());
        // Insert [5, 6] -> must evict [3, 4], keeping [1, 2] and [5, 6]
        lru.insert(vec![5, 6], mk_v3(2), vec![0.0; 4]);
        assert_eq!(lru.stats().entries, 2);
        assert!(lru.longest_prefix_match(&[3, 4, 9]).is_none());
        assert!(lru.longest_prefix_match(&[1, 2, 9]).is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_multi_lora_hot_swap_and_prefix_cache_isolation() {
        let dir = std::env::temp_dir().join(format!("helium_ds_multi_lora_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let greedy = SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let l2_norm = |v: &[f32]| -> f32 {
            v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32
        };

        // 1. DeepSeek-V3 single-device + 2-stage GPipe Multi-LoRA hot-swap, prefix cache isolation, & forward_hidden_pooled
        let v3_dir = dir.join("v3_hf");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg.clone(), 505);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();
        let v3_a_path = dir.join("v3_a.safetensors");
        let v3_b_path = dir.join("v3_b.safetensors");
        {
            let make_v3_lora = |seed: u64, scale: f32, out: &Path| {
                let mut rng = Rng::new(seed);
                let mut set = DeepSeekLoraSet::init(&v3_cfg, 4, 8.0, &mut rng);
                for l in &mut set.layers {
                    for opt in [&mut l.q_a, &mut l.q_b, &mut l.q_proj, &mut l.kv_a, &mut l.kv_b, &mut l.o_proj] {
                        if let Some(ad) = opt.as_mut() {
                            for x in &mut ad.b {
                                *x = (rng.next_f32() * 2.0 - 1.0) * scale;
                            }
                        }
                    }
                }
                save_v3_lora_file(out, &v3_cfg, set.r, set.alpha, &set.layers).unwrap();
            };
            make_v3_lora(111, 0.4, &v3_a_path);
            make_v3_lora(222, 0.4, &v3_b_path);
        }

        let mut v3 = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        v3.set_prefix_cache_mb(32);
        let v3_id_a = v3.register_lora_adapter("a", &v3_a_path).unwrap();
        let v3_id_b = v3.register_lora_adapter("b", &v3_b_path).unwrap();
        assert_ne!(v3_id_a, 0);
        assert_ne!(v3_id_b, 0);
        assert_ne!(v3_id_a, v3_id_b);
        assert_eq!(v3.registered_adapters(), vec!["a".to_string(), "b".to_string()]);

        let prompt_v3 = vec![2u32, 5, 9, 13];
        // Base (None)
        assert_eq!(v3.select_lora_adapter(None).unwrap(), 0);
        assert_eq!(v3.active_adapter_id(), 0);
        let mut v3_base_logits = Vec::new();
        let v3_base_toks = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_base_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        // Adapter "a"
        assert_eq!(v3.select_lora_adapter(Some("a")).unwrap(), v3_id_a);
        assert_eq!(v3.active_adapter_id(), v3_id_a);
        let mut v3_a_logits_1 = Vec::new();
        let v3_a_toks_1 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_a_logits_1.extend_from_slice(l)), |_| {})
            .unwrap();
        // Adapter "b"
        assert_eq!(v3.select_lora_adapter(Some("b")).unwrap(), v3_id_b);
        let mut v3_b_logits = Vec::new();
        let _v3_b_toks = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        // Back to "a" -> prefix cache HIT for adapter "a", bit-exact repeatability, zero leakage from "b"
        let hits_before_a2 = v3.prefix_cache_stats().hits;
        assert_eq!(v3.select_lora_adapter(Some("a")).unwrap(), v3_id_a);
        let mut v3_a_logits_2 = Vec::new();
        let v3_a_toks_2 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_a_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v3_a_toks_1, v3_a_toks_2);
        assert_eq!(v3_a_logits_1, v3_a_logits_2);
        assert!(v3.prefix_cache_stats().hits > hits_before_a2, "returning to adapter 'a' should hit prefix cache");
        assert!(max_diff(&v3_base_logits, &v3_a_logits_1) > 1e-3, "V3 base vs adapter 'a' must differ");
        assert!(max_diff(&v3_base_logits, &v3_b_logits) > 1e-3, "V3 base vs adapter 'b' must differ");
        assert!(max_diff(&v3_a_logits_1, &v3_b_logits) > 1e-3, "V3 adapter 'a' vs 'b' must differ");
        // Back to "base" -> prefix cache HIT for base (adapter_id = 0)
        assert_eq!(v3.select_lora_adapter(Some("base")).unwrap(), 0);
        let mut v3_base_logits_2 = Vec::new();
        let v3_base_toks_2 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_base_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v3_base_toks, v3_base_toks_2);
        assert_eq!(v3_base_logits, v3_base_logits_2);

        // V3 forward_hidden_pooled unit-norm check
        let v3_emb = v3.forward_hidden_pooled(&prompt_v3).unwrap();
        assert_eq!(v3_emb.len(), v3_cfg.hidden_size);
        assert!(v3_emb.iter().all(|x| x.is_finite()));
        assert!((l2_norm(&v3_emb) - 1.0).abs() < 1e-5, "V3 pooled embedding not unit norm: {}", l2_norm(&v3_emb));

        // V3 2-stage PipeRunner hot-swap parity with single-device
        let mut v3_pipe = DeepSeekV3PipeRunner::from_hf_dir_sharded(
            &v3_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        v3_pipe.register_lora_adapter("a", &v3_a_path).unwrap();
        v3_pipe.register_lora_adapter("b", &v3_b_path).unwrap();
        v3_pipe.select_lora_adapter(Some("a")).unwrap();
        let mut v3_pipe_a_logits = Vec::new();
        v3_pipe
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_pipe_a_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert!(max_diff(&v3_pipe_a_logits, &v3_a_logits_1) < 1e-4, "V3 pipe adapter 'a' diverged from single-device");

        // 2. DeepSeek-V4 single-device + 2-stage GPipe Multi-LoRA hot-swap, prefix cache isolation, & forward_hidden_pooled
        let v4_dir = dir.join("v4_hf");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.num_hash_layers = 1;
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg.clone(), 606);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();
        let v4_hsfq = dir.join("v4.hsfq");
        convert_deepseek_v4_to_hsfq(&v4_dir, &v4_hsfq, LinearFormat::MxFp4).unwrap();

        let v4_a_path = dir.join("v4_a.safetensors");
        let v4_b_path = dir.join("v4_b.safetensors");
        {
            let make_v4_lora = |seed: u64, scale: f32, out: &Path| {
                let mut rng = Rng::new(seed);
                let mut set = DeepSeekV4Lora::init(&v4_cfg, 4, 8.0, &mut rng);
                for l in &mut set.layers {
                    for opt in [&mut l.q_a, &mut l.q_b, &mut l.kv_a, &mut l.o_b] {
                        if let Some(ad) = opt.as_mut() {
                            for x in &mut ad.b {
                                *x = (rng.next_f32() * 2.0 - 1.0) * scale;
                            }
                        }
                    }
                }
                save_v4_lora_file(out, &v4_cfg, set.r, set.alpha, &set.layers).unwrap();
            };
            make_v4_lora(333, 0.45, &v4_a_path);
            make_v4_lora(444, 0.45, &v4_b_path);
        }

        let mut v4 = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &v4_hsfq).unwrap();
        v4.set_prefix_cache_mb(32);
        let v4_id_a = v4.register_lora_adapter("a", &v4_a_path).unwrap();
        let v4_id_b = v4.register_lora_adapter("b", &v4_b_path).unwrap();
        assert_eq!(v4.registered_adapters(), vec!["a".to_string(), "b".to_string()]);

        let prompt_v4 = vec![3u32, 7, 11, 15];
        assert_eq!(v4.select_lora_adapter(None).unwrap(), 0);
        let mut v4_base_logits = Vec::new();
        let v4_base_toks = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_base_logits.extend_from_slice(l)), |_| {})
            .unwrap();

        assert_eq!(v4.select_lora_adapter(Some("a")).unwrap(), v4_id_a);
        let mut v4_a_logits_1 = Vec::new();
        let v4_a_toks_1 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_a_logits_1.extend_from_slice(l)), |_| {})
            .unwrap();

        assert_eq!(v4.select_lora_adapter(Some("b")).unwrap(), v4_id_b);
        let mut v4_b_logits = Vec::new();
        let _v4_b_toks = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();

        let v4_hits_before_a2 = v4.prefix_cache_stats().hits;
        assert_eq!(v4.select_lora_adapter(Some("a")).unwrap(), v4_id_a);
        let mut v4_a_logits_2 = Vec::new();
        let v4_a_toks_2 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_a_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_a_toks_1, v4_a_toks_2);
        assert_eq!(v4_a_logits_1, v4_a_logits_2);
        assert!(v4.prefix_cache_stats().hits > v4_hits_before_a2, "V4 returning to adapter 'a' should hit prefix cache");
        assert!(max_diff(&v4_base_logits, &v4_a_logits_1) > 1e-3, "V4 base vs adapter 'a' must differ");
        assert!(max_diff(&v4_base_logits, &v4_b_logits) > 1e-3, "V4 base vs adapter 'b' must differ");
        assert!(max_diff(&v4_a_logits_1, &v4_b_logits) > 1e-3, "V4 adapter 'a' vs 'b' must differ");

        assert_eq!(v4.select_lora_adapter(Some("base")).unwrap(), 0);
        let mut v4_base_logits_2 = Vec::new();
        let v4_base_toks_2 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_base_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_base_toks, v4_base_toks_2);
        assert_eq!(v4_base_logits, v4_base_logits_2);

        // V4 forward_hidden_pooled unit-norm check
        let v4_emb = v4.forward_hidden_pooled(&prompt_v4).unwrap();
        assert_eq!(v4_emb.len(), v4_cfg.hidden_size);
        assert!(v4_emb.iter().all(|x| x.is_finite()));
        assert!((l2_norm(&v4_emb) - 1.0).abs() < 1e-5, "V4 pooled embedding not unit norm: {}", l2_norm(&v4_emb));

        // V4 2-stage PipeRunner hot-swap parity with single-device
        let mut v4_pipe = DeepSeekV4PipeRunner::from_hsfq_sharded(
            &v4_hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        v4_pipe.register_lora_adapter("a", &v4_a_path).unwrap();
        v4_pipe.register_lora_adapter("b", &v4_b_path).unwrap();
        v4_pipe.select_lora_adapter(Some("b")).unwrap();
        let mut v4_pipe_b_logits = Vec::new();
        v4_pipe
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_pipe_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert!(max_diff(&v4_pipe_b_logits, &v4_b_logits) < 1e-4, "V4 pipe adapter 'b' diverged from single-device");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn verify_pass4a_ops<B: Backend>(be: &B) {
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let mut sc = DevScratch::new();
        let (n_tok, nh, nope, rd, start_pos) = (5usize, 3usize, 12usize, 8usize, 7usize);
        let hd = nope + rd;
        let inv: Vec<f32> = (0..rd / 2).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / rd as f32)).collect();
        let src: Vec<f32> = (0..n_tok * nh * hd).map(|i| ((i as f32) * 0.137).sin()).collect();

        // 1. ds_rope_interleaved_split (rotated + plain split)
        let d_src = sc.upload_slot(be, 0, &src).unwrap();
        let d_inv = sc.upload_slot(be, 1, &inv).unwrap();
        let d_no = sc.slot(be, 2, n_tok * nh * nope * 4).unwrap();
        let d_ro = sc.slot(be, 3, n_tok * nh * rd * 4).unwrap();
        be.ds_rope_interleaved_split(d_src, d_inv, d_no, d_ro, n_tok, nh, nope, rd, start_pos).unwrap();
        let got_no: Vec<f32> = download(be, d_no, n_tok * nh * nope).unwrap();
        let got_ro: Vec<f32> = download(be, d_ro, n_tok * nh * rd).unwrap();
        let mut ref_no = Vec::with_capacity(got_no.len());
        let mut ref_ro = Vec::with_capacity(got_ro.len());
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs(&inv, start_pos + t, &mut cos, &mut sin);
            for h in 0..nh {
                let row = &src[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                ref_no.extend_from_slice(&row[..nope]);
                let mut r = row[nope..].to_vec();
                rope_apply_interleaved(&mut r, &cos, &sin);
                ref_ro.extend_from_slice(&r);
            }
        }
        assert!(max_diff(&got_no, &ref_no) < 1e-6);
        assert!(max_diff(&got_ro, &ref_ro) < 1e-5);

        // 2. ds_attn_sink_rope_bwd
        let lse: Vec<f32> = (0..n_tok * nh).map(|i| if i == 2 { f32::NEG_INFINITY } else { -1.5 + 0.4 * i as f32 }).collect();
        let sink: Vec<f32> = vec![-0.25, 0.5, 1.25];
        let d_ctx = sc.upload_slot(be, 4, &src).unwrap();
        let d_lse = sc.upload_slot(be, 5, &lse).unwrap();
        let d_sink = sc.upload_slot(be, 6, &sink).unwrap();
        be.ds_attn_sink_rope_bwd(d_ctx, d_lse, d_sink, d_inv, n_tok, nh, nope, rd, start_pos).unwrap();
        let got_ctx: Vec<f32> = download(be, d_ctx, src.len()).unwrap();
        let mut ref_ctx = src.clone();
        let mut ref_lse = lse.clone();
        v4_apply_attn_sink_fwd(&mut ref_ctx, &mut ref_lse, &sink, n_tok, nh, hd);
        for t in 0..n_tok {
            rope_cs(&inv, start_pos + t, &mut cos, &mut sin);
            for h in 0..nh {
                rope_apply_interleaved_bwd(&mut ref_ctx[(t * nh + h) * hd + nope..(t * nh + h + 1) * hd], &cos, &sin);
            }
        }
        assert!(max_diff(&got_ctx, &ref_ctx) < 1e-5);

        // 3. ds_copy_2d (including interior offset on last column group)
        let (rows, cols, ss, ds) = (4usize, 3usize, 6usize, 5usize);
        let mat: Vec<f32> = (0..rows * ss).map(|i| i as f32 + 1.0).collect();
        let d_m = sc.upload_slot(be, 7, &mat).unwrap();
        let d_dst = sc.zero_slot(be, 8, rows * ds * 4).unwrap();
        be.ds_copy_2d(d_m + (3 * 4) as u64, d_dst + (2 * 4) as u64, rows, cols, ss, ds).unwrap();
        let got_m: Vec<f32> = download(be, d_dst, rows * ds).unwrap();
        let mut ref_m = vec![0.0f32; rows * ds];
        for r in 0..rows {
            ref_m[r * ds + 2..r * ds + 5].copy_from_slice(&mat[r * ss + 3..r * ss + 6]);
        }
        assert_eq!(got_m, ref_m);

        // 4. ds_gather_rows, ds_scatter_add_rows, ds_row_dot_gather
        let (n_src, dim) = (4usize, 17usize);
        let table: Vec<f32> = (0..n_src * dim).map(|i| ((i as f32) * 0.21).cos()).collect();
        let idx = vec![2i32, 0, 2, 3, 1, 2];
        let w = vec![0.3f32, 0.7, 0.5, 1.0, 0.2, 0.2];
        let d_tbl = sc.upload_slot(be, 9, &table).unwrap();
        let d_idx = sc.upload_slot(be, 10, &idx).unwrap();
        let d_w = sc.upload_slot(be, 11, &w).unwrap();
        let d_g = sc.slot(be, 12, idx.len() * dim * 4).unwrap();
        be.ds_gather_rows(d_tbl, d_idx, d_w, d_g, idx.len(), dim).unwrap();
        let got_g: Vec<f32> = download(be, d_g, idx.len() * dim).unwrap();
        let mut ref_g = vec![0.0f32; idx.len() * dim];
        for i in 0..idx.len() {
            for d in 0..dim {
                ref_g[i * dim + d] = w[i] * table[idx[i] as usize * dim + d];
            }
        }
        assert!(max_diff(&got_g, &ref_g) < 1e-6);

        let d_sc = sc.zero_slot(be, 13, n_src * dim * 4).unwrap();
        be.ds_scatter_add_rows(d_g, d_idx, 0, d_sc, idx.len(), dim).unwrap();
        let got_sc: Vec<f32> = download(be, d_sc, n_src * dim).unwrap();
        let mut ref_sc = vec![0.0f32; n_src * dim];
        for i in 0..idx.len() {
            for d in 0..dim {
                ref_sc[idx[i] as usize * dim + d] += ref_g[i * dim + d];
            }
        }
        assert!(max_diff(&got_sc, &ref_sc) < 1e-5);

        let b_rows: Vec<f32> = (0..idx.len() * dim).map(|i| ((i as f32) * 0.37).sin()).collect();
        let d_b = sc.upload_slot(be, 14, &b_rows).unwrap();
        let d_dot = sc.slot(be, 15, idx.len() * 4).unwrap();
        be.ds_row_dot_gather(d_tbl, d_idx, d_b, d_dot, idx.len(), dim).unwrap();
        let got_dot: Vec<f32> = download(be, d_dot, idx.len()).unwrap();
        let ref_dot: Vec<f32> = (0..idx.len())
            .map(|i| (0..dim).map(|d| table[idx[i] as usize * dim + d] * b_rows[i * dim + d]).sum())
            .collect();
        assert!(max_diff(&got_dot, &ref_dot) < 1e-4);

        // 5. ds_mhc_mix vs HyperConnection
        let (mt, mm, mh) = (3usize, 4usize, 11usize);
        let pdim = HyperConnection::param_dim(mm);
        let hc = HyperConnection {
            hc_mult: mm,
            hidden_size: mh,
            norm_eps: 1e-6,
            hc_eps: 1e-4,
            hc_sinkhorn_iters: 5,
            base: (0..pdim).map(|i| 0.05 * i as f32 - 0.3).collect(),
            fn_weight: (0..pdim * mm * mh).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect(),
            scale: [0.2, 0.3, 0.4],
        };
        let st_in: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.19).cos()).collect();
        let y_in: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.31).sin()).collect();
        let (ref_sub, _hp, ref_post, ref_res) = hc.pre_forward(&st_in, mt);
        let ref_so = hc.post_forward(&st_in, &y_in, &ref_post, &ref_res, mt);
        let d_st = sc.upload_slot(be, 16, &st_in).unwrap();
        let d_norm = sc.slot(be, 17, st_in.len() * 4).unwrap();
        let d_ones = sc.ones(be, mm * mh).unwrap();
        be.rmsnorm_fwd(d_st, d_ones, d_norm, mt, mm * mh, hc.norm_eps).unwrap();
        let norm_h: Vec<f32> = download(be, d_norm, st_in.len()).unwrap();
        let mut proj = vec![0.0f32; mt * pdim];
        sgemm(false, true, mt, pdim, mm * mh, 1.0, &norm_h, &hc.fn_weight, 0.0, &mut proj);
        let (gp, gpo, gr) = hc.compute_gates(&proj, mt);
        let d_gp = sc.upload_slot(be, 18, &gp).unwrap();
        let d_gpo = sc.upload_slot(be, 19, &gpo).unwrap();
        let d_gr = sc.upload_slot(be, 20, &gr).unwrap();
        let d_y = sc.upload_slot(be, 21, &y_in).unwrap();
        let d_sub = sc.slot(be, 22, mt * mh * 4).unwrap();
        let d_so = sc.slot(be, 23, st_in.len() * 4).unwrap();
        be.ds_mhc_mix(d_st, d_gp, 0, 0, 0, d_sub, 0, mt, mm, mh).unwrap();
        be.ds_mhc_mix(d_st, 0, d_gpo, d_gr, d_y, 0, d_so, mt, mm, mh).unwrap();
        let got_sub: Vec<f32> = download(be, d_sub, mt * mh).unwrap();
        let got_so: Vec<f32> = download(be, d_so, st_in.len()).unwrap();
        assert!(max_diff(&got_sub, &ref_sub) < 1e-4);
        assert!(max_diff(&got_so, &ref_so) < 1e-4);

        // 6. ds_indexer_q_prep + ds_indexer_scores vs CPU v4_select_indexer_topk_prefill (qsim=true, id=32)
        let (it, icr, iih, iid, ird, itopk, ioff) = (16usize, 2usize, 4usize, 32usize, 8usize, 3usize, 100usize);
        let imax_comp = it / icr;
        let iinv: Vec<f32> = (0..ird / 2).map(|k| 1000.0f32.powf(-(2.0 * k as f32) / ird as f32)).collect();
        let qi_raw: Vec<f32> = (0..it * iih * iid).map(|k| ((k as f32) * 0.173).sin()).collect();
        let wi_raw: Vec<f32> = (0..it * iih).map(|k| ((k as f32) * 0.291).cos() + 0.5).collect();
        let ki_raw: Vec<f32> = (0..imax_comp * iid).map(|k| ((k as f32) * 0.419).sin()).collect();
        let iwscale = (iid as f32).sqrt().recip() * (iih as f32).sqrt().recip();
        let mut qi_ref = qi_raw.clone();
        let mut icos = vec![0.0f32; ird / 2];
        let mut isin = vec![0.0f32; ird / 2];
        for t in 0..it {
            rope_cs(&iinv, t, &mut icos, &mut isin);
            for h in 0..iih {
                let row = &mut qi_ref[(t * iih + h) * iid..(t * iih + h + 1) * iid];
                rope_apply_interleaved(&mut row[iid - ird..], &icos, &isin);
                hadamard_transform(row);
            }
        }
        fake_quant_fp4_e2m1_ue8m0(&mut qi_ref);
        let wi_ref: Vec<f32> = wi_raw.iter().map(|&v| v * iwscale).collect();
        let mut ref_sels = vec![Vec::new(); it];
        v4_select_indexer_topk_prefill(&qi_ref, &wi_ref, &ki_raw, icr, iih, iid, itopk, ioff, &mut ref_sels);

        let it_start = (itopk + 1) * icr - 1;
        let in_act = it - it_start;
        let d_iinv = sc.upload_slot(be, 24, &iinv).unwrap();
        let d_qi = sc.upload_slot(be, 25, &qi_raw[it_start * iih * iid..]).unwrap();
        be.ds_indexer_q_prep(d_qi, d_iinv, in_act, iih, iid, ird, it_start, true).unwrap();
        let got_qi: Vec<f32> = download(be, d_qi, in_act * iih * iid).unwrap();
        assert!(max_diff(&got_qi, &qi_ref[it_start * iih * iid..]) < 1e-4);
        let d_wi = sc.upload_slot(be, 26, &wi_raw[it_start * iih..]).unwrap();
        let d_ki = sc.upload_slot(be, 27, &ki_raw).unwrap();
        let d_isc = sc.slot(be, 28, in_act * imax_comp * 4).unwrap();
        be.ds_indexer_scores(d_qi, d_wi, d_ki, d_isc, it_start, it, icr, iih, iid, imax_comp, iwscale).unwrap();
        let got_isc: Vec<f32> = download(be, d_isc, in_act * imax_comp).unwrap();
        let mut got_sels = vec![Vec::new(); it];
        v4_select_indexer_topk_from_scores(&got_isc, it_start, icr, imax_comp, itopk, ioff, &mut got_sels);
        assert_eq!(got_sels, ref_sels);

        // 7. ds_mhc_bwd_mix + ds_rope_interleaved_merge (Pass 4C) vs CPU ref
        let (mt, mm, mh) = (5usize, 4usize, 37usize);
        let mst: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.13).sin()).collect();
        let my: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.17).cos()).collect();
        let mdso: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.19).sin()).collect();
        let mdsub: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.23).cos()).collect();
        let mhp: Vec<f32> = (0..mt * mm).map(|i| 0.2 + 0.1 * ((i as f32) * 0.31).sin()).collect();
        let mhr: Vec<f32> = (0..mt * mm * mm).map(|i| 0.15 + 0.05 * ((i as f32) * 0.29).cos()).collect();
        let mut ref_dsi = vec![0.0f32; mt * mm * mh];
        let mut ref_dhp = vec![0.0f32; mt * mm];
        let mut ref_dhpo = vec![0.0f32; mt * mm];
        let mut ref_dhr = vec![0.0f32; mt * mm * mm];
        for t in 0..mt {
            for j in 0..mm {
                for d in 0..mh {
                    let mut v = mhp[t * mm + j] * mdsub[t * mh + d];
                    for i in 0..mm {
                        v += mhr[t * mm * mm + j * mm + i] * mdso[(t * mm + i) * mh + d];
                    }
                    ref_dsi[(t * mm + j) * mh + d] = v;
                    ref_dhp[t * mm + j] += mdsub[t * mh + d] * mst[(t * mm + j) * mh + d];
                }
            }
            for i in 0..mm {
                for d in 0..mh {
                    ref_dhpo[t * mm + i] += mdso[(t * mm + i) * mh + d] * my[t * mh + d];
                }
                for j in 0..mm {
                    for d in 0..mh {
                        ref_dhr[t * mm * mm + j * mm + i] += mdso[(t * mm + i) * mh + d] * mst[(t * mm + j) * mh + d];
                    }
                }
            }
        }
        let d_mst = sc.upload_slot(be, 30, &mst).unwrap();
        let d_my = sc.upload_slot(be, 31, &my).unwrap();
        let d_mdso = sc.upload_slot(be, 32, &mdso).unwrap();
        let d_mdsub = sc.upload_slot(be, 33, &mdsub).unwrap();
        let d_mhp = sc.upload_slot(be, 34, &mhp).unwrap();
        let d_mhr = sc.upload_slot(be, 35, &mhr).unwrap();
        let d_mdsi = sc.slot(be, 36, ref_dsi.len() * 4).unwrap();
        let d_mdhp = sc.slot(be, 37, ref_dhp.len() * 4).unwrap();
        let d_mdhpo = sc.slot(be, 38, ref_dhpo.len() * 4).unwrap();
        let d_mdhr = sc.slot(be, 39, ref_dhr.len() * 4).unwrap();
        be.ds_mhc_bwd_mix(d_mst, d_my, d_mdso, d_mdsub, d_mhp, d_mhr, d_mdsi, d_mdhp, d_mdhpo, d_mdhr, mt, mm, mh).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_mdsi, ref_dsi.len()).unwrap(), &ref_dsi) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhp, ref_dhp.len()).unwrap(), &ref_dhp) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhpo, ref_dhpo.len()).unwrap(), &ref_dhpo) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhr, ref_dhr.len()).unwrap(), &ref_dhr) < 1e-4);

        let (rt, rnh, rnope, rrd, rsp) = (4usize, 3usize, 12usize, 8usize, 7usize);
        let rhd = rnope + rrd;
        let rinv: Vec<f32> = (0..rrd / 2).map(|i| 10000.0f32.powf(-((2 * i) as f32) / rrd as f32)).collect();
        let rnp: Vec<f32> = (0..rt * rnh * rnope).map(|i| ((i as f32) * 0.11).sin()).collect();
        let rrp: Vec<f32> = (0..rt * rnh * rrd).map(|i| ((i as f32) * 0.21).cos()).collect();
        let rbase: Vec<f32> = (0..rt * rnh * rhd).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut ref_m = rbase.clone();
        let (mut rcos, mut rsin) = (vec![0.0f32; rrd / 2], vec![0.0f32; rrd / 2]);
        for t in 0..rt {
            rope_cs(&rinv, rsp + t, &mut rcos, &mut rsin);
            for head in 0..rnh {
                let row = t * rnh + head;
                for d in 0..rnope { ref_m[row * rhd + d] += rnp[row * rnope + d]; }
                let mut tmp = rrp[row * rrd..(row + 1) * rrd].to_vec();
                rope_apply_interleaved_bwd(&mut tmp, &rcos, &rsin);
                for d in 0..rrd { ref_m[row * rhd + rnope + d] += tmp[d]; }
            }
        }
        let d_rinv = sc.upload_slot(be, 40, &rinv).unwrap();
        let d_rnp = sc.upload_slot(be, 41, &rnp).unwrap();
        let d_rrp = sc.upload_slot(be, 42, &rrp).unwrap();
        let d_rdst = sc.upload_slot(be, 43, &rbase).unwrap();
        be.ds_rope_interleaved_merge(d_rnp, d_rrp, d_rinv, d_rdst, rt, rnh, rnope, rrd, rsp, true, true).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_rdst, ref_m.len()).unwrap(), &ref_m) < 1e-4);

        // In-place forward RoPE
        let mut ref_ip = rbase.clone();
        for t in 0..rt {
            rope_cs(&rinv, rsp + t, &mut rcos, &mut rsin);
            for head in 0..rnh {
                let row = t * rnh + head;
                rope_apply_interleaved(&mut ref_ip[row * rhd + rnope..(row + 1) * rhd], &rcos, &rsin);
            }
        }
        let d_rip = sc.upload_slot(be, 44, &rbase).unwrap();
        be.ds_rope_interleaved_merge(0, 0, d_rinv, d_rip, rt, rnh, rnope, rrd, rsp, false, false).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_rip, ref_ip.len()).unwrap(), &ref_ip) < 1e-4);

        sc.free_all(be);
    }

    #[test]
    fn deepseek_v4_pass4a_ops_match_cpu_ref() {
        verify_pass4a_ops(&HostBackend::new(1));
        #[cfg(feature = "cuda")]
        if let Ok(be) = crate::gpu::cuda::CudaBackend::new() {
            verify_pass4a_ops(&be);
        }
    }

    fn verify_head_ce_helpers<B: Backend>(be: &B, tol: f32) {
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        be.set_device(0).unwrap();
        let (n_tok, h, vocab) = (6usize, 64usize, 128usize);
        let x: Vec<f32> = (0..n_tok * h).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let w: Vec<f32> = (0..vocab * h).map(|i| ((i as f32) * 0.07).cos() * 0.3).collect();
        let targets: Vec<i32> = vec![-100, 3, 17, -100, 127, 0];

        // CPU FP32 reference
        let mut logits_ref = vec![0.0f32; n_tok * vocab];
        sgemm(false, true, n_tok, vocab, h, 1.0, &x, &w, 0.0, &mut logits_ref);
        let lp_ref = logprobs_from_logits(&logits_ref, &targets, vocab);
        let (loss_ref, dlogits_sft) = cross_entropy(&logits_ref, &targets, vocab, -100);
        let mut dh_sft_ref = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, vocab, 1.0, &dlogits_sft, &w, 0.0, &mut dh_sft_ref);

        let dpo_w: Vec<f32> = vec![0.0, -0.05, 0.08, 0.0, -0.05, 0.02];
        let dlogits_dpo = dlogits_from_dlogp(&logits_ref, &targets, &dpo_w, vocab);
        let mut dh_dpo_ref = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, vocab, 1.0, &dlogits_dpo, &w, 0.0, &mut dh_dpo_ref);

        let mut allocs = Vec::new();
        let mut sc = DevScratch::new();
        let dev_lm = DevLinear::from_f32_dense(be, &w, vocab, h, true, &mut allocs).unwrap();
        let d_x = sc.upload_slot(be, 71, &x).unwrap();
        let d_dh = sc.slot(be, 72, n_tok * h * 4).unwrap();

        // 1. head_logprobs_dev parity
        let lp_dev = head_logprobs_dev(be, &mut sc, d_x, &dev_lm, &targets, n_tok, h, vocab).unwrap();
        assert!(max_diff(&lp_dev, &lp_ref) < tol, "logprobs diff={}", max_diff(&lp_dev, &lp_ref));

        // 2. SFT head_weighted_ce_bwd_dev parity (scale=1.0 -> weights = -1/n_valid)
        let n_valid = targets.iter().filter(|&&t| t >= 0 && (t as usize) < vocab).count();
        let sft_w = vec![-1.0 / (n_valid as f32); n_tok];
        let lp_sft = head_weighted_ce_bwd_dev(be, &mut sc, d_x, &dev_lm, &targets, &sft_w, n_tok, h, vocab, d_dh).unwrap();
        let loss_dev = -lp_sft.iter().map(|&v| v as f64).sum::<f64>() as f32 / (n_valid as f32);
        let dh_sft_dev: Vec<f32> = download(be, d_dh, n_tok * h).unwrap();
        assert!((loss_dev - loss_ref).abs() < tol, "sft loss diff={}", (loss_dev - loss_ref).abs());
        assert!(max_diff(&dh_sft_dev, &dh_sft_ref) < tol, "sft dh diff={}", max_diff(&dh_sft_dev, &dh_sft_ref));

        // 3. DPO weighted head_weighted_ce_bwd_dev parity (arbitrary signed per-row weights)
        let _ = head_weighted_ce_bwd_dev(be, &mut sc, d_x, &dev_lm, &targets, &dpo_w, n_tok, h, vocab, d_dh).unwrap();
        let dh_dpo_dev: Vec<f32> = download(be, d_dh, n_tok * h).unwrap();
        assert!(max_diff(&dh_dpo_dev, &dh_dpo_ref) < tol, "dpo dh diff={}", max_diff(&dh_dpo_dev, &dh_dpo_ref));

        sc.free_all(be);
        for p in allocs {
            be.free(p);
        }
    }

    #[test]
    fn head_chunked_ce_and_logprobs_match_cpu_ref() {
        // BF16 weights on HostBackend & CudaBackend have ~1e-2 max elementwise rounding vs FP32.
        verify_head_ce_helpers(&HostBackend::new(1), 2e-2);
        #[cfg(feature = "cuda")]
        if let Ok(be) = crate::gpu::cuda::CudaBackend::new() {
            verify_head_ce_helpers(&be, 2e-2);
        }
    }
}
