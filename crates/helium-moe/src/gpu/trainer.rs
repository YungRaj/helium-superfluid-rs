//! GPU QLoRA trainer for Qwen3-MoE (see the module docs in [`super`]).

use super::backend::{as_bytes, download, upload, AdamArgs, BResult, Backend, DPtr, DStream, MoeDev, MoeLoraDev, SUMSQ_SCRATCH_BYTES};
use super::plan::{self, Geometry, LORA_SLOTS};
use crate::config::Qwen3MoeConfig;
use crate::lora::{LoraAdamW, LoraAdapter, LoraLayer, LoraSet};
use crate::model::rope_inv_freq;
use crate::weights::{FfnWeights, LayerWeights, Linear, Qwen3MoeWeights, WeightQuantFormat, WeightStore};
use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;

/// Source of the frozen weights during upload, one decoder layer at a time.
pub trait WeightFeed {
    fn config(&self) -> &Qwen3MoeConfig;
    /// Quantization format of the frozen linear weights (default: `Nf4`).
    fn quant(&self) -> WeightQuantFormat {
        WeightQuantFormat::Nf4
    }
    fn layer(&mut self, li: usize) -> BResult<Cow<'_, LayerWeights>>;
    /// bf16 `[vocab, hidden]`
    fn embed(&mut self) -> BResult<Cow<'_, [u16]>>;
    fn norm(&mut self) -> BResult<Cow<'_, [f32]>>;
    /// bf16 `[vocab, hidden]`, `None` when tied to the embedding.
    fn lm_head(&mut self) -> BResult<Option<Cow<'_, [u16]>>>;
}

impl WeightFeed for &Qwen3MoeWeights {
    fn config(&self) -> &Qwen3MoeConfig {
        &self.config
    }
    fn quant(&self) -> WeightQuantFormat {
        WeightQuantFormat::from_linear_format(self.linear_format).unwrap_or(WeightQuantFormat::Nf4)
    }
    fn layer(&mut self, li: usize) -> BResult<Cow<'_, LayerWeights>> {
        Ok(Cow::Borrowed(&self.layers[li]))
    }
    fn embed(&mut self) -> BResult<Cow<'_, [u16]>> {
        match &self.embed.w {
            WeightStore::Bf16(v) => Ok(Cow::Borrowed(v.as_slice())),
            _ => Err("embedding must be bf16".into()),
        }
    }
    fn norm(&mut self) -> BResult<Cow<'_, [f32]>> {
        Ok(Cow::Borrowed(self.norm.as_slice()))
    }
    fn lm_head(&mut self) -> BResult<Option<Cow<'_, [u16]>>> {
        match &self.lm_head {
            None => Ok(None),
            Some(Linear { w: WeightStore::Bf16(v), .. }) => Ok(Some(Cow::Borrowed(v.as_slice()))),
            Some(_) => Err("lm_head must be bf16".into()),
        }
    }
}

/// Placement / buffer-size options.
#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Physical device of each pipeline partition, e.g. `[0]`, `[0, 1]`, or `[0, 0]` (forced 2-way split on
    /// one GPU, exercises the pipeline hand-offs cheaply).
    pub devices: Vec<usize>,
    /// Layers per partition (must sum to `num_hidden_layers`); `None` = automatic by memory.
    pub split: Option<Vec<usize>>,
    /// Buffers are sized for `max_batch * max_seq` tokens; calls may use any `batch * seq` up to that with
    /// `seq <= max_seq`.
    pub max_batch: usize,
    pub max_seq: usize,
    /// Tokens per lm_head chunk (0 = auto, ~1 GiB of logits scratch).
    pub lm_chunk: usize,
    /// Bytes available per partition for the automatic split (`None` = free device memory, divided among
    /// partitions sharing a device).
    pub capacities: Option<Vec<u64>>,
    /// Micro-batches (each up to `max_batch * max_seq` tokens) that can be in flight in the pipelined
    /// schedule of [`GpuQwen3Moe::train_step`] / [`GpuQwen3Moe::forward_backward_pipelined`]: with N partitions on
    /// different GPUs, GPU p works on micro-batch m while GPU p+1 works on m-1 (GPipe). Stored layer inputs and
    /// token / target buffers scale with it; work buffers do not. 1 = no pipelining.
    pub micro_batches: usize,
}

impl GpuOptions {
    pub fn new(devices: Vec<usize>, max_batch: usize, max_seq: usize) -> Self {
        Self { devices, split: None, max_batch, max_seq, lm_chunk: 0, capacities: None, micro_batches: 1 }
    }
}

/// AdamW + clipping configuration of [`GpuQwen3Moe::optimizer_step`].
#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Global L2 gradient-norm clip (0 = off). Coefficient `max / (norm + 1e-6)` when `norm > max`.
    pub max_grad_norm: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { lr: 1e-4, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0, max_grad_norm: 1.0 }
    }
}

/// Model input: token ids (embedded on the device) or precomputed input embeddings `[batch*seq, hidden]`.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Tokens(&'a [u32]),
    Embeds(&'a [f32]),
}

/// Loss on top of the final hidden states.
pub enum TokenLoss<'a> {
    /// Mean next-token cross-entropy over targets != -100 of this batch (fused, single lm_head pass).
    CrossEntropy,
    /// Sum of token cross-entropies divided by a caller-supplied count (gradient accumulation across
    /// micro-batches with a global mean).
    CrossEntropyDenom(usize),
    /// Any differentiable function of the per-token target log-probabilities `logp[i] = log softmax(logits_i)[t_i]`
    /// (0 for ignored targets): `f(logp) -> (loss, dloss/dlogp)`. Covers SFT, DPO (sequence sums of logp vs a
    /// reference) and GRPO (advantage-weighted logp ratios). Two chunked lm_head passes; full logits are never
    /// materialized.
    Logprob(&'a mut dyn FnMut(&[f32]) -> (f32, Vec<f32>)),
    /// Arbitrary function of the full logits `[n, vocab]` (downloaded to the host; small vocab / debugging;
    /// mirrors the CPU model's `forward_backward_embeds`).
    Logits(&'a mut dyn FnMut(&[f32]) -> (f32, Vec<f32>)),
}

/// Loss of [`GpuQwen3Moe::forward_backward_pipelined`].
pub enum PipeLoss<'a> {
    /// Mean next-token cross-entropy over all valid targets of the given micro-batches.
    CrossEntropy,
    /// Sum of token cross-entropies divided by a caller-supplied count (accumulation across calls).
    CrossEntropyDenom(usize),
    /// `f(logp) -> (loss, dloss/dlogp)` over the per-token target logprobs of ALL micro-batches concatenated in
    /// order (each `batch * seq` long; 0 at ignored targets). One device read-back per call.
    Logprob(&'a mut dyn FnMut(&[f32]) -> (f32, Vec<f32>)),
}

/// Result of [`GpuQwen3Moe::forward_backward_pipelined`].
#[derive(Clone, Debug)]
pub struct PipeOut {
    pub loss: f32,
    pub n_valid: usize,
    /// Per micro-batch target logprobs (`batch * seq` each).
    pub logp: Vec<Vec<f32>>,
}

/// One micro-batch for [`GpuQwen3Moe::train_step`]. `targets` are pre-shifted labels (-100 = ignore).
/// Optional `doc_ids` (`[batch * seq]`) blocks attention across distinct document IDs in packed rows.
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    pub tokens: &'a [u32],
    pub targets: &'a [i32],
    pub batch: usize,
    pub seq: usize,
    pub doc_ids: Option<&'a [i32]>,
}

/// Result of [`GpuQwen3Moe::forward_backward`].
#[derive(Clone, Debug)]
pub struct FbOut {
    pub loss: f32,
    pub n_valid: usize,
    /// Per-token target log-probabilities (empty for [`TokenLoss::Logits`]).
    pub logp: Vec<f32>,
    /// Gradient w.r.t. the input embeddings, if requested.
    pub d_embeds: Option<Vec<f32>>,
}

/// Result of [`GpuQwen3Moe::train_step`].
#[derive(Clone, Copy, Debug)]
pub struct StepOut {
    pub loss: f32,
    pub n_valid: usize,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
}

// ------------------------------------------------------------------------------- device structs

#[derive(Clone, Copy, Debug)]
struct DLin {
    codes: DPtr,
    scales: DPtr,
    out: usize,
    inp: usize,
    bias: DPtr,
    quant: WeightQuantFormat,
}

#[derive(Clone, Copy, Debug)]
struct DLora {
    a: DPtr,
    b: DPtr,
    ga: DPtr,
    gb: DPtr,
    inp: usize,
    out: usize,
}

enum DFfn {
    Dense([DLin; 3]),
    Moe(MoeDev),
}

struct DLayer {
    li: usize,
    in_ln: DPtr,
    post_ln: DPtr,
    q_norm: DPtr,
    k_norm: DPtr,
    attn: [DLin; 4],
    ffn: DFfn,
    lora: [Option<DLora>; LORA_SLOTS],
    /// Expert LoRA of a sparse layer (arena pointers + shared extra workspace).
    moe_lora: Option<MoeLoraDev>,
}

#[derive(Default, Clone)]
struct Work {
    h1: DPtr,
    x_mid: DPtr,
    h2: DPtr,
    grad: DPtr,
    dx_mid: DPtr,
    dh2: DPtr,
    dh1: DPtr,
    q_raw: DPtr,
    q: DPtr,
    attn: DPtr,
    dattn: DPtr,
    dq: DPtr,
    k_raw: DPtr,
    k: DPtr,
    v: DPtr,
    dk: DPtr,
    dv: DPtr,
    lse: DPtr,
    dbuf: DPtr,
    cos: DPtr,
    sin: DPtr,
    g: DPtr,
    u: DPtr,
    act: DPtr,
    dact: DPtr,
    dg: DPtr,
    du: DPtr,
    moe_ws: DPtr,
    tmp: [DPtr; LORA_SLOTS],
    dtmp: DPtr,
    sumsq: DPtr,
}

#[derive(Default)]
struct Arena {
    p: DPtr,
    g: DPtr,
    m: DPtr,
    v: DPtr,
    len: usize,
    /// (layer, slot, A offset, B offset) in floats
    map: Vec<(usize, usize, usize, usize)>,
}

struct Part {
    dev: usize,
    layers: Range<usize>,
    dl: Vec<DLayer>,
    /// `layers.len() + 1` slots of `[max_tokens, hidden]`: slot j = input of the j-th layer, last = output.
    xs: DPtr,
    w: Work,
    arena: Arena,
    /// The work buffers still hold the forward state of this partition's last layer.
    fresh: bool,
    /// Per-layer MoE workspaces (0 = use the shared `w.moe_ws`): the forward state of every sparse layer is
    /// kept, so the backward's activation recomputation skips the MoE (the most expensive part of a layer).
    moe_cache: Vec<DPtr>,
    /// Per-layer copies of the work buffers whose activation fields (h1, q/k/v, attention out + lse, x_mid,
    /// h2, LoRA tmp) are private to the layer: with the MoE state also cached, the backward skips the layer's
    /// recomputation entirely.
    act_cache: Vec<Option<Work>>,
    /// Bytes of the `moe_cache` + `act_cache` allocations (0 if none).
    moe_cache_bytes: u64,
    /// Caches are allocated lazily by the first `forward_backward` (inference-only use never pays for them)
    /// and dropped when generation needs the memory for its KV cache.
    cache_tried: bool,
    cache_allocs: Vec<DPtr>,
    /// Optional per-micro-batch document IDs (`[micro_batches, max_tokens]` i32), lazily allocated only
    /// when packed cross-document attention masking is used.
    doc_ids: DPtr,
}

#[derive(Default)]
struct Head {
    norm: DPtr,
    lm: DPtr,
    hn: DPtr,
    dhn: DPtr,
    logits: DPtr,
    scratch: DPtr,
    targets: DPtr,
    weights: DPtr,
    lse: DPtr,
    logp: DPtr,
}

/// Host-resident snapshot of a named LoRA adapter pre-packed per pipeline partition
/// for fast GPU hot-swapping into the existing LoRA arena (zero base-weight reload, zero VRAM growth).
#[derive(Clone, Debug)]
pub struct HostLoraSnapshot {
    pub adapter_id: u64,
    pub name: String,
    pub config: crate::lora::LoraConfig,
    /// Pre-packed f32 parameter buffers matching each partition's `Arena::p` layout.
    pub part_buffers: Vec<Vec<f32>>,
}

/// Registry of host-resident named LoRA adapters attached to a [`GpuQwen3Moe`].
#[derive(Clone, Debug)]
pub struct LoraRegistry {
    entries: Vec<HostLoraSnapshot>,
    next_id: u64,
}

impl Default for LoraRegistry {
    fn default() -> Self {
        Self { entries: Vec::new(), next_id: 1 }
    }
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub fn insert(&mut self, name: String, config: crate::lora::LoraConfig, part_buffers: Vec<Vec<f32>>) -> u64 {
        let adapter_id = self.alloc_id();
        let snap = HostLoraSnapshot { adapter_id, name: name.clone(), config, part_buffers };
        if let Some(pos) = self.entries.iter().position(|e| e.name == name) {
            self.entries[pos] = snap;
        } else {
            self.entries.push(snap);
        }
        adapter_id
    }

    pub fn get(&self, name: &str) -> Option<&HostLoraSnapshot> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn name_by_id(&self, id: u64) -> Option<&str> {
        self.entries.iter().find(|e| e.adapter_id == id).map(|e| e.name.as_str())
    }

    pub fn names(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.name.clone()).collect()
    }
}

/// Qwen3-MoE with frozen NF4 base weights and trainable LoRA adapters resident on one or more devices.
pub struct GpuQwen3Moe<B: Backend> {
    be: B,
    cfg: Qwen3MoeConfig,
    geo: Geometry,
    template: LoraSet,
    scale: f32,
    parts: Vec<Part>,
    embed_table: DPtr,
    tokens: DPtr,
    head: Head,
    allocs: Vec<DPtr>,
    adam_step: u64,
    lora_enabled: bool,
    /// Host registry of named LoRA adapters for fast GPU hot-swapping.
    lora_registry: LoraRegistry,
    /// Numeric tag of the LoRA weights currently resident in the GPU arena (0 = none/base).
    loaded_adapter_id: u64,
    /// Generation state (paged KV pools etc.), allocated on first use.
    genst: Option<generate::GenState>,
    /// Whether micro-batch `m` has active cross-document attention masking uploaded into `part.doc_ids`.
    doc_ids_active: Vec<bool>,
    /// When Some: expert selections of the last forward per layer (`set_capture_routing`).
    route_trace: std::cell::RefCell<Option<Vec<Option<Vec<usize>>>>>,
    /// Micro-batch whose stored-activation slots / token / target buffers the layer and head code addresses.
    mb: std::cell::Cell<usize>,
}

#[path = "generate.rs"]
mod generate;
pub use generate::{ContinuousBatchSession, ContinuousEvent, GenOptions, GenOut};

impl<B: Backend> Drop for GpuQwen3Moe<B> {
    fn drop(&mut self) {
        if let Some(g) = self.genst.take() {
            for p in g.allocs {
                self.be.free(p);
            }
        }
        for &p in &self.allocs {
            self.be.free(p);
        }
    }
}

fn slot_ref(l: &LoraLayer, s: usize) -> Option<&LoraAdapter> {
    match s {
        0 => l.q.as_ref(),
        1 => l.k.as_ref(),
        2 => l.v.as_ref(),
        3 => l.o.as_ref(),
        4..=6 => l.mlp[s - 4].as_ref(),
        7.. => l.experts.get((s - 7) / 3).and_then(|x| x[(s - 7) % 3].as_ref()),
    }
}

fn slot_mut(l: &mut LoraLayer, s: usize) -> Option<&mut LoraAdapter> {
    match s {
        0 => l.q.as_mut(),
        1 => l.k.as_mut(),
        2 => l.v.as_mut(),
        3 => l.o.as_mut(),
        4..=6 => l.mlp[s - 4].as_mut(),
        7.. => l.experts.get_mut((s - 7) / 3).and_then(|x| x[(s - 7) % 3].as_mut()),
    }
}

const F: u64 = 4; // sizeof(f32)

/// Kernel constraints of the GPU path (checked for every backend so host-emulated tests use GPU-valid shapes).
pub fn check_supported(cfg: &Qwen3MoeConfig) -> BResult {
    let hd = cfg.head_dim;
    if hd != 64 && hd != 128 {
        return Err(format!("GPU trainer: head_dim {hd} unsupported (tensor-core attention needs 64 or 128)"));
    }
    if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
        return Err("GPU trainer: num_attention_heads must be a multiple of num_key_value_heads".into());
    }
    for (name, d) in [("hidden_size", cfg.hidden_size), ("intermediate_size", cfg.intermediate_size), ("moe_intermediate_size", cfg.moe_intermediate_size)] {
        let used = match name {
            "intermediate_size" => (0..cfg.num_hidden_layers).any(|i| !cfg.is_sparse_layer(i)),
            "moe_intermediate_size" => (0..cfg.num_hidden_layers).any(|i| cfg.is_sparse_layer(i)),
            _ => true,
        };
        if used && (d == 0 || d % 64 != 0) {
            return Err(format!("GPU trainer: {name} = {d} must be a positive multiple of 64 (NF4 GEMMs)"));
        }
    }
    if (0..cfg.num_hidden_layers).any(|i| cfg.is_sparse_layer(i)) {
        let (e, k) = (cfg.num_experts, cfg.num_experts_per_tok);
        if e > 512 || k == 0 || k > 32 || k > e {
            return Err(format!("GPU trainer: MoE with {e} experts / top-{k} unsupported (E <= 512, k <= 32)"));
        }
    }
    Ok(())
}

impl<B: Backend> GpuQwen3Moe<B> {
    // ------------------------------------------------------------------------------- loading

    /// Upload `w` (NF4 linears, bf16 embedding / lm_head / routers, f32 norms) and the adapters `lora`
    /// (LoRA params + zeroed grads + AdamW state, f32) to the devices of `opts`, layer by layer. Nothing is
    /// ever expanded to f32 on the host or the device.
    pub fn with_backend(be: B, w: &Qwen3MoeWeights, lora: &LoraSet, opts: &GpuOptions) -> BResult<Self> {
        let mut feed = w;
        Self::with_feed(be, &mut feed, lora, opts)
    }

    /// Like [`Self::with_backend`] but pulls the frozen weights from a [`WeightFeed`] one layer at a time
    /// (e.g. [`super::stream::HsfqFeed`]: peak host RAM = one layer + the embedding).
    pub fn with_feed<Fd: WeightFeed>(be: B, feed: &mut Fd, lora: &LoraSet, opts: &GpuOptions) -> BResult<Self> {
        let cfg = feed.config().clone();
        check_supported(&cfg)?;
        Self::validate_lora(&cfg, lora)?;
        let np = opts.devices.len();
        if np == 0 {
            return Err("GpuOptions.devices is empty".into());
        }
        for &d in &opts.devices {
            if d >= be.device_count() {
                return Err(format!("device {d} requested but backend '{}' has {} devices", be.name(), be.device_count()));
            }
        }
        if opts.max_batch == 0 || opts.max_seq == 0 {
            return Err("max_batch and max_seq must be >= 1".into());
        }
        let geo = Geometry::new(&cfg, opts.max_batch, opts.max_seq, opts.lm_chunk).with_micro_batches(opts.micro_batches);
        let split = match &opts.split {
            Some(s) => {
                if s.len() != np || s.iter().sum::<usize>() != cfg.num_hidden_layers || s.iter().any(|&c| c == 0) {
                    return Err(format!("split {s:?}: need {np} non-empty partitions summing to {}", cfg.num_hidden_layers));
                }
                s.clone()
            }
            None => {
                let caps = match &opts.capacities {
                    Some(c) if c.len() == np => c.clone(),
                    Some(_) => return Err("capacities must have one entry per partition".into()),
                    None => {
                        let mut v = Vec::new();
                        for &d in &opts.devices {
                            let share = opts.devices.iter().filter(|&&x| x == d).count() as u64;
                            v.push(be.mem_info(d)?.0 / share);
                        }
                        v
                    }
                };
                plan::auto_split_quant(&cfg, &lora.config, &geo, &caps, feed.quant())?
            }
        };
        let ranges = plan::ranges_from_counts(&split);
        let mut s = Self {
            be,
            scale: lora.config.scale(),
            template: lora.zeros_like(),
            cfg,
            geo,
            parts: Vec::new(),
            embed_table: 0,
            tokens: 0,
            head: Head::default(),
            allocs: Vec::new(),
            adam_step: 0,
            lora_enabled: true,
            lora_registry: LoraRegistry::new(),
            loaded_adapter_id: 0,
            genst: None,
            doc_ids_active: vec![false; geo.micro_batches.max(1)],
            route_trace: std::cell::RefCell::new(None),
            mb: std::cell::Cell::new(0),
        };
        for (pi, r) in ranges.iter().enumerate() {
            let part = s.build_part(opts.devices[pi], r.clone(), feed)?;
            s.parts.push(part);
        }
        s.build_embed_head(feed)?;
        s.set_lora(lora)?;
        s.zero_grad()?;
        s.reset_optimizer()?;
        s.be.sync()?;
        Ok(s)
    }

    fn validate_lora(cfg: &Qwen3MoeConfig, lora: &LoraSet) -> BResult {
        if lora.layers.len() != cfg.num_hidden_layers {
            return Err("LoRA layer count does not match the model".into());
        }
        for (li, l) in lora.layers.iter().enumerate() {
            let want = lora.config.targets.experts && cfg.is_sparse_layer(li);
            if !want {
                if !l.experts.is_empty() {
                    return Err(format!("layer {li}: unexpected expert adapters"));
                }
                continue;
            }
            if l.experts.len() != cfg.num_experts {
                return Err(format!("layer {li}: {} expert adapter sets, expected {}", l.experts.len(), cfg.num_experts));
            }
            for (e, ex) in l.experts.iter().enumerate() {
                for (j, a) in ex.iter().enumerate() {
                    let (i, o) = plan::expert_lora_dims(cfg, j);
                    match a {
                        Some(a) if a.in_dim == i && a.out_dim == o && a.r == lora.config.r => {}
                        _ => return Err(format!("layer {li} expert {e} projection {j}: adapter missing or mis-shaped")),
                    }
                }
            }
        }
        for (li, l) in lora.layers.iter().enumerate() {
            for s in 0..LORA_SLOTS {
                let want = plan::lora_slot_dims(cfg, &lora.config, li, s);
                match (want, slot_ref(l, s)) {
                    (None, None) => {}
                    (Some((i, o)), Some(a)) if a.in_dim == i && a.out_dim == o && a.r == lora.config.r => {}
                    _ => return Err(format!("LoRA adapter structure mismatch at layer {li} slot {s} (config targets vs adapters)")),
                }
            }
        }
        Ok(())
    }

    fn alloc(&mut self, bytes: usize) -> BResult<DPtr> {
        let p = self.be.alloc(bytes)?;
        self.allocs.push(p);
        Ok(p)
    }

    fn up_bytes(&mut self, b: &[u8]) -> BResult<DPtr> {
        let p = self.alloc(b.len())?;
        self.be.h2d(p, b)?;
        Ok(p)
    }

    fn up_lin(&mut self, l: &Linear, what: &str) -> BResult<DLin> {
        let (codes, scales, quant) = match &l.w {
            WeightStore::Nf4(q) => {
                if l.in_dim % 64 != 0 || l.out_dim % 64 != 0 {
                    return Err(format!("{what}: NF4 dims [{}, {}] must be multiples of 64", l.out_dim, l.in_dim));
                }
                (self.up_bytes(&q.codes)?, self.up_bytes(as_bytes(&q.absmax))?, WeightQuantFormat::Nf4)
            }
            WeightStore::MxFp4(q) => {
                if l.in_dim == 0 || l.in_dim % 32 != 0 || l.out_dim == 0 {
                    return Err(format!("{what}: MXFP4 dims [{}, {}] invalid (in_dim must be non-zero multiple of 32)", l.out_dim, l.in_dim));
                }
                (self.up_bytes(&q.codes)?, self.up_bytes(&q.scales)?, WeightQuantFormat::MxFp4)
            }
            _ => {
                return Err(format!(
                    "{what}: GPU trainer needs NF4 or MXFP4 linear weights (load with LinearFormat::Nf4 or LinearFormat::MxFp4; got {})",
                    l.format_name()
                ));
            }
        };
        let bias = match &l.bias {
            Some(b) => self.up_bytes(as_bytes(b))?,
            None => 0,
        };
        Ok(DLin { codes, scales, out: l.out_dim, inp: l.in_dim, bias, quant })
    }

    fn build_part<Fd: WeightFeed>(&mut self, dev: usize, layers: Range<usize>, feed: &mut Fd) -> BResult<Part> {
        self.be.set_device(dev)?;
        let c = self.cfg.clone();
        let (h, hd) = (c.hidden_size, c.head_dim);
        let mut dl = Vec::new();
        for li in layers.clone() {
            let lw_cow = feed.layer(li)?;
            let lw: &LayerWeights = &lw_cow;
            let a = &lw.attn;
            let nm = |s: &str| format!("model.layers.{li}.{s}");
            let in_ln = self.up_bytes(as_bytes(&lw.input_layernorm))?;
            let post_ln = self.up_bytes(as_bytes(&lw.post_attention_layernorm))?;
            let q_norm = match &a.q_norm {
                Some(v) => self.up_bytes(as_bytes(v))?,
                None => 0,
            };
            let k_norm = match &a.k_norm {
                Some(v) => self.up_bytes(as_bytes(v))?,
                None => 0,
            };
            let attn = [
                self.up_lin(&a.q_proj, &nm("self_attn.q_proj"))?,
                self.up_lin(&a.k_proj, &nm("self_attn.k_proj"))?,
                self.up_lin(&a.v_proj, &nm("self_attn.v_proj"))?,
                self.up_lin(&a.o_proj, &nm("self_attn.o_proj"))?,
            ];
            let ffn = match &lw.ffn {
                FfnWeights::Dense(m) => DFfn::Dense([
                    self.up_lin(&m.gate_proj, &nm("mlp.gate_proj"))?,
                    self.up_lin(&m.up_proj, &nm("mlp.up_proj"))?,
                    self.up_lin(&m.down_proj, &nm("mlp.down_proj"))?,
                ]),
                FfnWeights::Moe(m) => {
                    let (e, im) = (c.num_experts, c.moe_intermediate_size);
                    let WeightStore::Bf16(rw) = &m.router.w else { return Err(format!("{}: router must be bf16", nm("mlp.gate"))) };
                    let router = self.up_bytes(as_bytes(rw))?;
                    let quant = match m.experts.first().map(|ex| &ex.gate_proj.w) {
                        Some(WeightStore::Nf4(_)) => WeightQuantFormat::Nf4,
                        Some(WeightStore::MxFp4(_)) => WeightQuantFormat::MxFp4,
                        _ => return Err(format!("{}: experts must be NF4 or MXFP4", nm("mlp.experts"))),
                    };
                    // experts contiguous per projection: codes [E][out*in/2], scales [E][scale_bytes]
                    let mut ptrs = [(0u64, 0u64); 3];
                    for (j, (o, i)) in [(im, h), (im, h), (h, im)].into_iter().enumerate() {
                        let (cb, sb) = plan::quant_bytes(o, i, quant);
                        let cp = self.alloc(e * cb)?;
                        let sp = self.alloc(e * sb)?;
                        for (ei, ex) in m.experts.iter().enumerate() {
                            let l = [&ex.gate_proj, &ex.up_proj, &ex.down_proj][j];
                            if l.out_dim != o || l.in_dim != i || l.bias.is_some() {
                                return Err(format!("{}: expert {ei} has unexpected shape", nm("mlp.experts")));
                            }
                            match (quant, &l.w) {
                                (WeightQuantFormat::Nf4, WeightStore::Nf4(q)) => {
                                    self.be.h2d(cp + (ei * cb) as u64, &q.codes)?;
                                    self.be.h2d(sp + (ei * sb) as u64, as_bytes(&q.absmax))?;
                                }
                                (WeightQuantFormat::MxFp4, WeightStore::MxFp4(q)) => {
                                    self.be.h2d(cp + (ei * cb) as u64, &q.codes)?;
                                    self.be.h2d(sp + (ei * sb) as u64, &q.scales)?;
                                }
                                _ => {
                                    return Err(format!(
                                        "{}: expert {ei} quant mismatch (expected {}, got {})",
                                        nm("mlp.experts"),
                                        quant.name(),
                                        l.format_name()
                                    ));
                                }
                            }
                        }
                        ptrs[j] = (cp, sp);
                    }
                    DFfn::Moe(MoeDev {
                        hidden: h,
                        inter: im,
                        n_experts: e,
                        top_k: c.num_experts_per_tok,
                        norm_topk: c.norm_topk_prob,
                        quant,
                        router,
                        gate_codes: ptrs[0].0,
                        gate_scales: ptrs[0].1,
                        up_codes: ptrs[1].0,
                        up_scales: ptrs[1].1,
                        down_codes: ptrs[2].0,
                        down_scales: ptrs[2].1,
                    })
                }
            };
            dl.push(DLayer { li, in_ln, post_ln, q_norm, k_norm, attn, ffn, lora: [None; LORA_SLOTS], moe_lora: None });
        }
        let n = self.geo.max_tokens();
        let xs = self.alloc(self.geo.micro_batches * (layers.len() + 1) * n * h * 4)?;
        // ---- work buffers (sizes mirror plan::work_bytes)
        let (qd, kd, nh) = (c.q_dim(), c.kv_dim(), c.num_attention_heads);
        let mut wk = Work::default();
        for p in [&mut wk.h1, &mut wk.x_mid, &mut wk.h2, &mut wk.grad, &mut wk.dx_mid, &mut wk.dh2, &mut wk.dh1] {
            *p = self.be.alloc(n * h * 4)?;
            self.allocs.push(*p);
        }
        for p in [&mut wk.q_raw, &mut wk.q, &mut wk.attn, &mut wk.dattn, &mut wk.dq] {
            *p = self.be.alloc(n * qd * 4)?;
            self.allocs.push(*p);
        }
        for p in [&mut wk.k_raw, &mut wk.k, &mut wk.v, &mut wk.dk, &mut wk.dv] {
            *p = self.be.alloc(n * kd * 4)?;
            self.allocs.push(*p);
        }
        wk.lse = self.alloc(n * nh * 4)?;
        wk.dbuf = self.alloc(n * nh * 4)?;
        // RoPE tables [max_seq, hd/2], computed exactly like the CPU reference (f32 angle, f64 cos/sin).
        let inv = rope_inv_freq(&c);
        let (mut cs, mut sn) = (Vec::with_capacity(self.geo.max_seq * hd / 2), Vec::with_capacity(self.geo.max_seq * hd / 2));
        for pos in 0..self.geo.max_seq {
            for &f in &inv {
                let a = (pos as f32) * f;
                cs.push((a as f64).cos() as f32);
                sn.push((a as f64).sin() as f32);
            }
        }
        wk.cos = self.up_bytes(as_bytes(&cs))?;
        wk.sin = self.up_bytes(as_bytes(&sn))?;
        if layers.clone().any(|li| !c.is_sparse_layer(li)) {
            let im = c.intermediate_size;
            for p in [&mut wk.g, &mut wk.u, &mut wk.act, &mut wk.dact, &mut wk.dg, &mut wk.du] {
                *p = self.be.alloc(n * im * 4)?;
                self.allocs.push(*p);
            }
        }
        if let Some(m) = dl.iter().find_map(|l| if let DFfn::Moe(m) = &l.ffn { Some(*m) } else { None }) {
            let b = self.be.moe_ws_bytes(&m, n);
            wk.moe_ws = self.alloc(b)?;
        }
        let r = self.template.config.r;
        let mut any = false;
        for s in 0..LORA_SLOTS {
            if layers.clone().any(|li| plan::lora_slot_dims(&c, &self.template.config, li, s).is_some()) {
                wk.tmp[s] = self.alloc(n * r * 4)?;
                any = true;
            }
        }
        if any {
            wk.dtmp = self.alloc(n * r * 4)?;
        }
        wk.sumsq = self.alloc(SUMSQ_SCRATCH_BYTES)?;
        // ---- LoRA arena (params, grads, m, v)
        let pad = |x: usize| (x + 63) / 64 * 64;
        let mut ar = Arena::default();
        let mut off = 0usize;
        for (j, li) in layers.clone().enumerate() {
            for s in 0..LORA_SLOTS {
                if let Some((i, o)) = plan::lora_slot_dims(&c, &self.template.config, li, s) {
                    ar.map.push((li, s, off, off + pad(r * i)));
                    dl[j].lora[s] = Some(DLora { a: off as u64, b: (off + pad(r * i)) as u64, ga: 0, gb: 0, inp: i, out: o });
                    off += pad(r * i) + pad(o * r);
                }
            }
            if self.template.config.targets.experts && c.is_sparse_layer(li) {
                let ne = c.num_experts;
                let mut ml = MoeLoraDev { r, scale: self.scale, a: [0; 3], b: [0; 3], ga: [0; 3], gb: [0; 3], astride: [0; 3], bstride: [0; 3], ws: 0 };
                for jj in 0..3 {
                    let (i, o) = plan::expert_lora_dims(&c, jj);
                    let (sa, sb) = (pad(r * i), pad(o * r));
                    let (ba, bb) = (off, off + ne * sa);
                    for e in 0..ne {
                        ar.map.push((li, 7 + e * 3 + jj, ba + e * sa, bb + e * sb));
                    }
                    ml.a[jj] = ba as u64;
                    ml.b[jj] = bb as u64;
                    ml.astride[jj] = sa;
                    ml.bstride[jj] = sb;
                    off += ne * (sa + sb);
                }
                dl[j].moe_lora = Some(ml);
            }
        }
        debug_assert_eq!(off, plan::lora_arena_floats(&c, &self.template.config, layers.clone()));
        ar.len = off;
        if off > 0 {
            ar.p = self.alloc(off * 4)?;
            ar.g = self.alloc(off * 4)?;
            ar.m = self.alloc(off * 4)?;
            ar.v = self.alloc(off * 4)?;
            for l in dl.iter_mut() {
                for d in l.lora.iter_mut().flatten() {
                    let (ao, bo) = (d.a, d.b);
                    d.a = ar.p + ao * F;
                    d.b = ar.p + bo * F;
                    d.ga = ar.g + ao * F;
                    d.gb = ar.g + bo * F;
                }
                if let Some(m) = l.moe_lora.as_mut() {
                    for jj in 0..3 {
                        let (ao, bo) = (m.a[jj], m.b[jj]);
                        m.a[jj] = ar.p + ao * F;
                        m.b[jj] = ar.p + bo * F;
                        m.ga[jj] = ar.g + ao * F;
                        m.gb[jj] = ar.g + bo * F;
                    }
                }
            }
        }
        if dl.iter().any(|l| l.moe_lora.is_some()) {
            let m = dl.iter().find_map(|l| if let DFfn::Moe(m) = &l.ffn { Some(*m) } else { None }).unwrap();
            let b = self.be.moe_lora_ws_bytes(&m, r, n);
            let wsp = self.alloc(b)?;
            for l in dl.iter_mut() {
                if let Some(ml) = l.moe_lora.as_mut() {
                    ml.ws = wsp;
                }
            }
        }
        let nl = dl.len();
        Ok(Part { dev, layers, dl, xs, w: wk, arena: ar, fresh: false, moe_cache: vec![0; nl], act_cache: vec![None; nl], moe_cache_bytes: 0, cache_tried: false, cache_allocs: Vec::new(), doc_ids: 0 })
    }

    /// Per-layer MoE workspaces of a partition (see `Part::moe_cache`), allocated only when they fit with
    /// `HSF_MOE_CACHE_RESERVE_GB` GiB to spare (default min(6 GiB, device memory / 8)); `HSF_MOE_CACHE=0` disables. Not used with expert
    /// LoRA (its extra workspace is shared). The workspaces are laid out with a stride that omits the trailing
    /// backward-only `dxp` scratch: layer i's `dxp` overlaps layer i+1's region, which is dead by then (the
    /// backward runs layers in reverse order); the last layer gets the full size.
    fn alloc_moe_cache(&mut self, dev: usize, dl: &[DLayer], n: usize) -> BResult<(Vec<DPtr>, u64)> {
        let mut out = vec![0; dl.len()];
        if std::env::var("HSF_MOE_CACHE").map(|v| v == "0").unwrap_or(false) || dl.iter().any(|l| l.moe_lora.is_some()) {
            return Ok((out, 0));
        }
        let sparse: Vec<(usize, MoeDev)> = dl.iter().enumerate().filter_map(|(j, l)| if let DFfn::Moe(m) = &l.ffn { Some((j, *m)) } else { None }).collect();
        let Some(&(_, m)) = sparse.first() else { return Ok((out, 0)) };
        if sparse.len() < 2 {
            return Ok((out, 0));
        }
        let full = self.be.moe_ws_bytes(&m, n);
        let dxp = (n * m.top_k * m.hidden * 4 + 255) / 256 * 256;
        if full == usize::MAX || full <= dxp {
            return Ok((out, 0));
        }
        let stride = full - dxp;
        let need = stride * (sparse.len() - 1) + full;
        let Ok((free, total)) = self.be.mem_info(dev) else { return Ok((out, 0)) };
        let reserve = match std::env::var("HSF_MOE_CACHE_RESERVE_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            Some(gb) => gb * (1u64 << 30) as f64,
            None => (6.0 * (1u64 << 30) as f64).min(total as f64 / 8.0),
        };
        if (need as f64) + reserve > free as f64 {
            return Ok((out, 0));
        }
        let base = match self.alloc(need) {
            Ok(b) => b,
            Err(_) => return Ok((out, 0)),
        };
        for (i, &(j, _)) in sparse.iter().enumerate() {
            out[j] = base + (i * stride) as u64;
        }
        Ok((out, need as u64))
    }

    /// Per-layer activation buffers (see `Part::act_cache`) for sparse layers whose MoE state is cached, while
    /// free memory stays above the same reserve as `alloc_moe_cache`. `HSF_ACT_CACHE=0` disables.
    fn alloc_act_cache(&mut self, dev: usize, dl: &[DLayer], wk: &Work, moe_cache: &[DPtr], n: usize) -> (Vec<Option<Work>>, u64) {
        let mut out: Vec<Option<Work>> = vec![None; dl.len()];
        if std::env::var("HSF_ACT_CACHE").map(|v| v == "0").unwrap_or(false) {
            return (out, 0);
        }
        let c = &self.cfg;
        let (h, qd, kd, nh, r) = (c.hidden_size, c.q_dim(), c.kv_dim(), c.num_attention_heads, self.template.config.r);
        let a = |b: usize| (b + 255) / 256 * 256;
        let ntmp = wk.tmp.iter().filter(|&&t| t != 0).count();
        let per = 3 * a(n * h * 4) + 3 * a(n * qd * 4) + 3 * a(n * kd * 4) + a(n * nh * 4) + ntmp * a(n * r * 4);
        let mut total = 0u64;
        for j in 0..dl.len() {
            if moe_cache[j] == 0 {
                continue;
            }
            let Ok((free, cap)) = self.be.mem_info(dev) else { break };
            let reserve = match std::env::var("HSF_MOE_CACHE_RESERVE_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
                Some(gb) => gb * (1u64 << 30) as f64,
                None => (6.0 * (1u64 << 30) as f64).min(cap as f64 / 8.0),
            };
            if per as f64 + reserve > free as f64 {
                break;
            }
            let Ok(base) = self.alloc(per) else { break };
            total += per as u64;
            let mut off = base;
            let mut take = |bytes: usize| {
                let p = off;
                off += a(bytes) as u64;
                p
            };
            let mut w = wk.clone();
            w.h1 = take(n * h * 4);
            w.x_mid = take(n * h * 4);
            w.h2 = take(n * h * 4);
            w.q_raw = take(n * qd * 4);
            w.q = take(n * qd * 4);
            w.attn = take(n * qd * 4);
            w.k_raw = take(n * kd * 4);
            w.k = take(n * kd * 4);
            w.v = take(n * kd * 4);
            w.lse = take(n * nh * 4);
            for t in w.tmp.iter_mut() {
                if *t != 0 {
                    *t = take(n * r * 4);
                }
            }
            out[j] = Some(w);
        }
        (out, total)
    }

    /// Allocate the per-layer MoE / activation caches of every partition (once; see `Part::moe_cache`).
    fn ensure_caches(&mut self) -> BResult {
        let n = self.geo.max_tokens();
        for pi in 0..self.parts.len() {
            if self.parts[pi].cache_tried {
                continue;
            }
            self.parts[pi].cache_tried = true;
            let dev = self.parts[pi].dev;
            self.be.set_device(dev)?;
            let dl = std::mem::take(&mut self.parts[pi].dl);
            let wk = self.parts[pi].w.clone();
            let r = self.alloc_moe_cache(dev, &dl, n);
            let (mc, mb) = match r {
                Ok(x) => x,
                Err(e) => {
                    self.parts[pi].dl = dl;
                    return Err(e);
                }
            };
            let (ac, ab) = self.alloc_act_cache(dev, &dl, &wk, &mc, n);
            let mut bases: Vec<DPtr> = Vec::new();
            if let Some(&b) = mc.iter().filter(|&&p| p != 0).min() {
                bases.push(b);
            }
            bases.extend(ac.iter().flatten().map(|w| w.h1));
            let p = &mut self.parts[pi];
            p.dl = dl;
            p.moe_cache = mc;
            p.act_cache = ac;
            p.moe_cache_bytes = mb + ab;
            p.cache_allocs = bases;
        }
        Ok(())
    }

    /// Free the per-layer caches (re-allocated, memory permitting, by the next `forward_backward`).
    pub(super) fn drop_caches(&mut self) -> bool {
        let mut any = false;
        for pi in 0..self.parts.len() {
            let bases = std::mem::take(&mut self.parts[pi].cache_allocs);
            for b in bases {
                self.be.free(b);
                self.allocs.retain(|&x| x != b);
                any = true;
            }
            let p = &mut self.parts[pi];
            let nl = p.dl.len();
            p.moe_cache = vec![0; nl];
            p.act_cache = vec![None; nl];
            p.moe_cache_bytes = 0;
            p.cache_tried = false;
        }
        any
    }

    fn build_embed_head<Fd: WeightFeed>(&mut self, feed: &mut Fd) -> BResult {
        let c = self.cfg.clone();
        let (h, v, n) = (c.hidden_size, c.vocab_size, self.geo.max_tokens());
        let d0 = self.parts[0].dev;
        self.be.set_device(d0)?;
        {
            let et = feed.embed()?;
            if et.len() != v * h {
                return Err("embedding has the wrong size".into());
            }
            self.embed_table = self.up_bytes(as_bytes(&et))?;
        }
        self.tokens = self.alloc(self.geo.micro_batches * n * 4)?;
        let dl = self.parts.last().unwrap().dev;
        self.be.set_device(dl)?;
        let norm = feed.norm()?.into_owned();
        let mut hd = Head { norm: self.up_bytes(as_bytes(&norm))?, ..Default::default() };
        let lm = feed.lm_head()?.map(|x| x.into_owned());
        hd.lm = match lm {
            None if dl == d0 => self.embed_table,
            None => {
                let et = feed.embed()?;
                self.up_bytes(as_bytes(&et))?
            }
            Some(lt) => {
                if lt.len() != v * h {
                    return Err("lm_head has the wrong size".into());
                }
                self.up_bytes(as_bytes(&lt))?
            }
        };
        let ch = self.geo.lm_chunk;
        hd.hn = self.alloc(n * h * 4)?;
        hd.dhn = self.alloc(n * h * 4)?;
        hd.logits = self.alloc(ch * v * 4)?;
        hd.scratch = self.alloc(ch * v.max(h) * 2)?;
        let mbn = self.geo.micro_batches * n;
        hd.targets = self.alloc(mbn * 4)?;
        hd.weights = self.alloc(mbn * 4)?;
        hd.lse = self.alloc(mbn * 4)?;
        hd.logp = self.alloc(mbn * 4)?;
        self.head = hd;
        Ok(())
    }

    // ------------------------------------------------------------------------------- accessors

    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.cfg
    }
    pub fn geometry(&self) -> Geometry {
        self.geo
    }
    pub fn backend(&self) -> &B {
        &self.be
    }
    /// (device, layer range) of each pipeline partition.
    pub fn partitions(&self) -> Vec<(usize, Range<usize>)> {
        self.parts.iter().map(|p| (p.dev, p.layers.clone())).collect()
    }
    /// Disable / enable the adapters (disabled = frozen base model, e.g. DPO/GRPO reference log-probs).
    pub fn set_lora_enabled(&mut self, on: bool) {
        self.lora_enabled = on;
    }
    /// Record the expert selections of every MoE layer during forwards (for routing-agreement checks and for
    /// forcing the CPU reference onto the same routing). Costs one small download per MoE layer.
    pub fn set_capture_routing(&mut self, on: bool) {
        *self.route_trace.borrow_mut() = if on { Some(vec![None; self.cfg.num_hidden_layers]) } else { None };
    }
    /// Selections `[tokens * top_k]` per layer from the most recent forward (or backward recompute, which makes
    /// the same decisions) while capturing; empty if capture is off.
    pub fn routing_trace(&self) -> Vec<Option<Vec<usize>>> {
        self.route_trace.borrow().clone().unwrap_or_default()
    }
    pub fn lora_enabled(&self) -> bool {
        self.lora_enabled
    }
    pub fn adam_step_count(&self) -> u64 {
        self.adam_step
    }
    /// Active adapter ID (`0` when LoRA is disabled / base model is active).
    pub fn active_adapter_id(&self) -> u64 {
        if self.lora_enabled { self.loaded_adapter_id } else { 0 }
    }
    /// Names of all registered named LoRA adapters (in registration order).
    pub fn registered_adapters(&self) -> Vec<String> {
        self.lora_registry.names()
    }
    /// Active registered adapter name, if a named adapter is currently enabled.
    pub fn active_adapter_name(&self) -> Option<&str> {
        if self.lora_enabled {
            self.lora_registry.name_by_id(self.loaded_adapter_id)
        } else {
            None
        }
    }

    /// Bytes of the optional per-layer MoE forward-state cache on device `dev` (not part of the
    /// `plan::estimate` footprint: allocated only from memory left over after loading).
    pub fn moe_cache_bytes(&self, dev: usize) -> u64 {
        self.parts.iter().filter(|p| p.dev == dev).map(|p| p.moe_cache_bytes).sum()
    }

    // ------------------------------------------------------------------------------- layer math

    /// Stored-activation slot j (input of the j-th layer; last = partition output) of partition `pi` for the
    /// current micro-batch (`self.mb`).
    fn slot(&self, pi: usize, j: usize) -> DPtr {
        let n = self.geo.max_tokens() as u64;
        let per_mb = (self.parts[pi].dl.len() + 1) as u64;
        self.parts[pi].xs + (self.mb.get() as u64 * per_mb + j as u64) * n * self.cfg.hidden_size as u64 * F
    }

    /// Byte offset of the current micro-batch in the per-token head / token buffers.
    fn mb_off(&self) -> u64 {
        (self.mb.get() * self.geo.max_tokens()) as u64 * F
    }

    fn lin_of(l: &DLayer, s: usize) -> DLin {
        match (s, &l.ffn) {
            (0..=3, _) => l.attn[s],
            (4..=6, DFfn::Dense(m)) => m[s - 4],
            _ => unreachable!("no linear for slot {s}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lin_fwd(&self, w: &Work, l: &DLayer, s: usize, x: DPtr, y: DPtr, n: usize, acc: bool) -> BResult {
        let li = Self::lin_of(l, s);
        match li.quant {
            WeightQuantFormat::Nf4 => self.be.nf4_fwd(x, li.codes, li.scales, y, n, li.inp, li.out, acc)?,
            WeightQuantFormat::MxFp4 => self.be.mxfp4_fwd(x, li.codes, li.scales, y, n, li.inp, li.out, acc)?,
        }
        if li.bias != 0 {
            self.be.add_bias(y, li.bias, n, li.out)?;
        }
        if let (true, Some(a)) = (self.lora_enabled, l.lora[s]) {
            self.be.lora_fwd(x, a.a, a.b, w.tmp[s], y, n, a.inp, a.out, self.template.config.r, self.scale)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lin_bwd(&self, w: &Work, l: &DLayer, s: usize, x: DPtr, dy: DPtr, dx: DPtr, n: usize, acc: bool) -> BResult {
        let li = Self::lin_of(l, s);
        match li.quant {
            WeightQuantFormat::Nf4 => self.be.nf4_bwd(dy, li.codes, li.scales, dx, n, li.inp, li.out, acc)?,
            WeightQuantFormat::MxFp4 => self.be.mxfp4_bwd(dy, li.codes, li.scales, dx, n, li.inp, li.out, acc)?,
        }
        if let (true, Some(a)) = (self.lora_enabled, l.lora[s]) {
            self.be.lora_bwd(x, a.a, a.b, w.tmp[s], dy, w.dtmp, dx, a.ga, a.gb, n, a.inp, a.out, self.template.config.r, self.scale)?;
        }
        Ok(())
    }

    /// Active per-token document-ID pointer for partition `pi` and the current micro-batch (`0` = standard causal).
    fn cur_doc_ids(&self, pi: usize) -> DPtr {
        let m = self.mb.get();
        if m < self.doc_ids_active.len() && self.doc_ids_active[m] && self.parts[pi].doc_ids != 0 {
            self.parts[pi].doc_ids + self.mb_off()
        } else {
            0
        }
    }

    /// Lazily allocate per-partition `[micro_batches, max_tokens]` i32 buffers for packed document masking.
    fn ensure_doc_ids_buf(&mut self) -> BResult {
        let bytes = self.geo.micro_batches.max(1) * self.geo.max_tokens() * 4;
        for pi in 0..self.parts.len() {
            if self.parts[pi].doc_ids == 0 {
                let dev = self.parts[pi].dev;
                self.be.set_device(dev)?;
                let ptr = self.be.alloc(bytes)?;
                self.allocs.push(ptr);
                self.parts[pi].doc_ids = ptr;
            }
        }
        Ok(())
    }

    /// Upload optional `doc_ids` for micro-batch `m` to every partition (or disable masking for `m` when `None`).
    fn set_mb_doc_ids(&mut self, m: usize, doc_ids: Option<&[i32]>, n: usize) -> BResult {
        if m >= self.doc_ids_active.len() {
            self.doc_ids_active.resize(m + 1, false);
        }
        let Some(dids) = doc_ids else {
            self.doc_ids_active[m] = false;
            return Ok(());
        };
        if dids.len() != n {
            return Err(format!("doc_ids.len() {} != batch*seq {n}", dids.len()));
        }
        self.ensure_doc_ids_buf()?;
        let off = (m * self.geo.max_tokens() * 4) as u64;
        for pi in 0..self.parts.len() {
            self.be.set_device(self.parts[pi].dev)?;
            upload(&self.be, self.parts[pi].doc_ids + off, dids)?;
        }
        self.doc_ids_active[m] = true;
        Ok(())
    }

    /// Forward of layer `j` of partition `pi`: slot j -> slot j+1, leaving everything the backward needs in
    /// the partition's work buffers.
    fn layer_fwd(&self, pi: usize, j: usize, b: usize, t: usize, recompute: bool) -> BResult {
        let c = &self.cfg;
        let (be, p) = (&self.be, &self.parts[pi]);
        let (l, w) = (&p.dl[j], p.act_cache[j].as_ref().unwrap_or(&p.w));
        let n = b * t;
        let (h, nh, nkv, hd, eps) = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps);
        let (x, xo) = (self.slot(pi, j), self.slot(pi, j + 1));
        be.rmsnorm_fwd(x, l.in_ln, w.h1, n, h, eps)?;
        self.lin_fwd(w, l, 0, w.h1, w.q_raw, n, false)?;
        self.lin_fwd(w, l, 1, w.h1, w.k_raw, n, false)?;
        self.lin_fwd(w, l, 2, w.h1, w.v, n, false)?;
        be.headnorm_rope_fwd(w.q_raw, l.q_norm, w.cos, w.sin, w.q, n, nh, hd, t, eps)?;
        be.headnorm_rope_fwd(w.k_raw, l.k_norm, w.cos, w.sin, w.k, n, nkv, hd, t, eps)?;
        be.attn_fwd(w.q, w.k, w.v, w.attn, w.lse, b, t, nh, nkv, hd, c.attn_scale(), self.cur_doc_ids(pi))?;
        let cws = p.moe_cache[j];
        self.layer_tail(w, l, x, xo, n, if cws != 0 { cws } else { w.moe_ws }, recompute && cws != 0)
    }

    /// Shared by training and generation: x_mid = x + o_proj(w.attn); xo = x_mid + FFN(rmsnorm(x_mid)).
    /// `ws`: MoE workspace; `skip_moe`: recomputation with a cached MoE forward state (only x_mid / h2 are needed).
    #[allow(clippy::too_many_arguments)]
    fn layer_tail(&self, w: &Work, l: &DLayer, x: DPtr, xo: DPtr, n: usize, ws: DPtr, skip_moe: bool) -> BResult {
        let c = &self.cfg;
        let be = &self.be;
        let (h, eps) = (c.hidden_size, c.rms_norm_eps);
        be.copy_d2d(w.x_mid, x, n * h * 4)?;
        self.lin_fwd(w, l, 3, w.attn, w.x_mid, n, true)?;
        be.rmsnorm_fwd(w.x_mid, l.post_ln, w.h2, n, h, eps)?;
        if skip_moe {
            return Ok(());
        }
        be.copy_d2d(xo, w.x_mid, n * h * 4)?;
        match &l.ffn {
            DFfn::Dense(_) => {
                self.lin_fwd(w, l, 4, w.h2, w.g, n, false)?;
                self.lin_fwd(w, l, 5, w.h2, w.u, n, false)?;
                be.swiglu_fwd(w.g, w.u, w.act, n * c.intermediate_size)?;
                self.lin_fwd(w, l, 6, w.act, xo, n, true)?;
            }
            DFfn::Moe(m) => {
                be.moe_fwd(m, ws, if self.lora_enabled { l.moe_lora.as_ref() } else { None }, w.h2, xo, n, true)?;
                if let Some(tr) = self.route_trace.borrow_mut().as_mut() {
                    tr[l.li] = Some(be.moe_topk(m, ws, n)?.into_iter().map(|e| e as usize).collect());
                }
            }
        }
        Ok(())
    }

    /// Backward of layer `j` (requires its forward state): `w.grad` holds d(output) on entry and d(input) on exit.
    fn layer_bwd(&self, pi: usize, j: usize, b: usize, t: usize) -> BResult {
        let c = &self.cfg;
        let (be, p) = (&self.be, &self.parts[pi]);
        let (l, w) = (&p.dl[j], p.act_cache[j].as_ref().unwrap_or(&p.w));
        let n = b * t;
        let (h, nh, nkv, hd, eps) = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps);
        let x = self.slot(pi, j);
        match &l.ffn {
            DFfn::Dense(_) => {
                self.lin_bwd(w, l, 6, w.act, w.grad, w.dact, n, false)?;
                be.swiglu_bwd(w.dact, w.g, w.u, w.dg, w.du, n * c.intermediate_size)?;
                self.lin_bwd(w, l, 4, w.h2, w.dg, w.dh2, n, false)?;
                self.lin_bwd(w, l, 5, w.h2, w.du, w.dh2, n, true)?;
            }
            DFfn::Moe(m) => be.moe_bwd(m, if p.moe_cache[j] != 0 { p.moe_cache[j] } else { w.moe_ws }, if self.lora_enabled { l.moe_lora.as_ref() } else { None }, w.h2, w.grad, w.dh2, n, false)?,
        }
        be.copy_d2d(w.dx_mid, w.grad, n * h * 4)?;
        be.rmsnorm_bwd(w.x_mid, l.post_ln, w.dh2, w.dx_mid, n, h, eps, true)?;
        self.lin_bwd(w, l, 3, w.attn, w.dx_mid, w.dattn, n, false)?;
        be.memset0(w.dq, n * c.q_dim() * 4)?;
        be.memset0(w.dk, n * c.kv_dim() * 4)?;
        be.memset0(w.dv, n * c.kv_dim() * 4)?;
        be.attn_bwd(w.q, w.k, w.v, w.attn, w.lse, w.dattn, w.dq, w.dk, w.dv, w.dbuf, b, t, nh, nkv, hd, c.attn_scale(), self.cur_doc_ids(pi))?;
        // q / k buffers are dead now: reuse them for d(q_raw), d(k_raw)
        be.headnorm_rope_bwd(w.q_raw, l.q_norm, w.cos, w.sin, w.dq, w.q, n, nh, hd, t, eps)?;
        be.headnorm_rope_bwd(w.k_raw, l.k_norm, w.cos, w.sin, w.dk, w.k, n, nkv, hd, t, eps)?;
        self.lin_bwd(w, l, 0, w.h1, w.q, w.dh1, n, false)?;
        self.lin_bwd(w, l, 1, w.h1, w.k, w.dh1, n, true)?;
        self.lin_bwd(w, l, 2, w.h1, w.dv, w.dh1, n, true)?;
        be.copy_d2d(w.grad, w.dx_mid, n * h * 4)?;
        be.rmsnorm_bwd(x, l.in_ln, w.dh1, w.grad, n, h, eps, true)
    }

    // ------------------------------------------------------------------------------- passes

    fn check_shape(&self, b: usize, t: usize) -> BResult<usize> {
        if b == 0 || t == 0 {
            return Err("batch and seq must be >= 1".into());
        }
        if t > self.geo.max_seq || b * t > self.geo.max_tokens() {
            return Err(format!(
                "batch {b} x seq {t} exceeds the buffers (max_seq {}, max tokens {})",
                self.geo.max_seq,
                self.geo.max_tokens()
            ));
        }
        Ok(b * t)
    }

    fn run_forward(&mut self, input: Input, b: usize, t: usize) -> BResult {
        let n = self.check_shape(b, t)?;
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        self.be.set_device(self.parts[0].dev)?;
        let x0 = self.slot(0, 0);
        match input {
            Input::Tokens(tk) => {
                if tk.len() != n {
                    return Err(format!("tokens.len() {} != batch*seq {n}", tk.len()));
                }
                if let Some(&bad) = tk.iter().find(|&&x| x as usize >= v) {
                    return Err(format!("token id {bad} >= vocab_size {v}"));
                }
                let ids: Vec<i32> = tk.iter().map(|&x| x as i32).collect();
                upload(&self.be, self.tokens, &ids)?;
                self.be.embed(self.embed_table, self.tokens, x0, n, h, v)?;
            }
            Input::Embeds(x) => {
                if x.len() != n * h {
                    return Err(format!("embeds.len() {} != batch*seq*hidden {}", x.len(), n * h));
                }
                upload(&self.be, x0, x)?;
            }
        }
        for pi in 0..self.parts.len() {
            if pi > 0 {
                let src = self.slot(pi - 1, self.parts[pi - 1].dl.len());
                self.be.copy_peer(self.slot(pi, 0), self.parts[pi].dev, src, self.parts[pi - 1].dev, n * h * 4)?;
            }
            self.be.set_device(self.parts[pi].dev)?;
            for j in 0..self.parts[pi].dl.len() {
                self.layer_fwd(pi, j, b, t, false)?;
            }
            self.parts[pi].fresh = true;
        }
        Ok(())
    }

    fn final_hidden(&self) -> DPtr {
        let lp = self.parts.len() - 1;
        self.slot(lp, self.parts[lp].dl.len())
    }

    fn head_norm(&self, n: usize) -> BResult {
        let lp = self.parts.last().unwrap();
        self.be.set_device(lp.dev)?;
        self.be.rmsnorm_fwd(self.final_hidden(), self.head.norm, self.head.hn, n, self.cfg.hidden_size, self.cfg.rms_norm_eps)
    }

    /// Chunked lm_head + per-token logprobs (targets/weights already uploaded). With `grad`, also d hn and the
    /// final-norm backward into the last partition's grad buffer.
    fn head_ce(&self, n: usize, use_weights: bool, grad: bool) -> BResult<Vec<f32>> {
        self.head_ce_dev(n, use_weights, grad)?;
        download(&self.be, self.head.logp + self.mb_off(), n)
    }

    /// [`Self::head_ce`] without the host read-back (logprobs stay in `head.logp` at the micro-batch offset).
    fn head_ce_dev(&self, n: usize, use_weights: bool, grad: bool) -> BResult {
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let hd = &self.head;
        let mbo = self.mb_off();
        let mut c0 = 0;
        while c0 < n {
            let rows = self.geo.lm_chunk.min(n - c0);
            let (o4, oh) = (mbo + c0 as u64 * F, (c0 * h) as u64 * F);
            self.be.lm_logits(hd.hn + oh, hd.lm, hd.logits, hd.scratch, rows, h, v)?;
            let wts = if use_weights { hd.weights + o4 } else { 0 };
            self.be.ce_rows(hd.logits, hd.targets + o4, wts, hd.lse + o4, hd.logp + o4, rows, v, grad)?;
            if grad {
                self.be.lm_dx(hd.logits, hd.lm, hd.dhn + oh, hd.scratch, rows, h, v, false)?;
            }
            c0 += rows;
        }
        if grad {
            self.head_norm_bwd(n)?;
        }
        Ok(())
    }

    fn head_norm_bwd(&self, n: usize) -> BResult {
        let lp = self.parts.last().unwrap();
        self.be.rmsnorm_bwd(self.final_hidden(), self.head.norm, self.head.dhn, lp.w.grad, n, self.cfg.hidden_size, self.cfg.rms_norm_eps, false)
    }

    fn head_logits_host(&self, n: usize) -> BResult<Vec<f32>> {
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let mut out = vec![0.0f32; n * v];
        let mut c0 = 0;
        while c0 < n {
            let rows = self.geo.lm_chunk.min(n - c0);
            self.be.lm_logits(self.head.hn + (c0 * h) as u64 * F, self.head.lm, self.head.logits, self.head.scratch, rows, h, v)?;
            self.be.d2h(super::backend::as_bytes_mut(&mut out[c0 * v..(c0 + rows) * v]), self.head.logits)?;
            c0 += rows;
        }
        Ok(out)
    }

    fn head_dlogits_host(&self, n: usize, dl: &[f32]) -> BResult {
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        if dl.len() != n * v {
            return Err(format!("logits hook returned {} gradients, expected {}", dl.len(), n * v));
        }
        let mut c0 = 0;
        while c0 < n {
            let rows = self.geo.lm_chunk.min(n - c0);
            upload(&self.be, self.head.logits, &dl[c0 * v..(c0 + rows) * v])?;
            self.be.lm_dx(self.head.logits, self.head.lm, self.head.dhn + (c0 * h) as u64 * F, self.head.scratch, rows, h, v, false)?;
            c0 += rows;
        }
        self.head_norm_bwd(n)
    }

    fn run_backward(&mut self, b: usize, t: usize) -> BResult {
        let n = b * t;
        let h = self.cfg.hidden_size;
        for pi in (0..self.parts.len()).rev() {
            if pi + 1 < self.parts.len() {
                let (dst, src) = (self.parts[pi].w.grad, self.parts[pi + 1].w.grad);
                self.be.copy_peer(dst, self.parts[pi].dev, src, self.parts[pi + 1].dev, n * h * 4)?;
            }
            self.be.set_device(self.parts[pi].dev)?;
            let nl = self.parts[pi].dl.len();
            for j in (0..nl).rev() {
                let fresh = j + 1 == nl && self.parts[pi].fresh;
                self.parts[pi].fresh = false;
                // fully cached layer (activations + MoE state from this forward): no recomputation
                let cached = self.parts[pi].act_cache[j].is_some();
                if !fresh && !cached {
                    self.layer_fwd(pi, j, b, t, true)?; // activation recomputation from the stored layer input
                }
                self.layer_bwd(pi, j, b, t)?;
            }
        }
        Ok(())
    }

    fn upload_targets(&self, targets: &[i32], n: usize) -> BResult<usize> {
        if targets.len() != n {
            return Err(format!("targets.len() {} != batch*seq {n}", targets.len()));
        }
        let v = self.cfg.vocab_size as i32;
        if let Some(&bad) = targets.iter().find(|&&x| x != -100 && (x < 0 || x >= v)) {
            return Err(format!("target {bad} out of range (vocab {v}, ignore index -100)"));
        }
        self.be.set_device(self.parts.last().unwrap().dev)?;
        upload(&self.be, self.head.targets + self.mb_off(), targets)?;
        Ok(targets.iter().filter(|&&x| x != -100).count())
    }

    // ------------------------------------------------------------------------------- public passes

    /// Forward + backward with any [`TokenLoss`]; LoRA gradients are ACCUMULATED into the device gradient
    /// buffers (call [`Self::zero_grad`] between optimizer steps). `targets` are required for the
    /// cross-entropy / logprob losses.
    pub fn forward_backward(
        &mut self, input: Input, targets: Option<&[i32]>, batch: usize, seq: usize, loss: TokenLoss, want_d_embeds: bool,
    ) -> BResult<FbOut> {
        self.forward_backward_with_doc_ids(input, targets, None, batch, seq, loss, want_d_embeds)
    }

    /// Like [`Self::forward_backward`], with optional per-token `doc_ids` (`[batch * seq]`) to block
    /// cross-document attention in packed rows.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_with_doc_ids(
        &mut self, input: Input, targets: Option<&[i32]>, doc_ids: Option<&[i32]>, batch: usize, seq: usize, loss: TokenLoss, want_d_embeds: bool,
    ) -> BResult<FbOut> {
        let is_ce = matches!(loss, TokenLoss::CrossEntropy | TokenLoss::CrossEntropyDenom(_));
        let n = self.check_shape(batch, seq)?;
        self.ensure_caches()?;
        self.set_mb_doc_ids(0, doc_ids, n)?;
        self.run_forward(input, batch, seq)?;
        let (loss_v, n_valid, logp) = match loss {
            TokenLoss::CrossEntropy | TokenLoss::CrossEntropyDenom(_) => {
                let tg = targets.ok_or("cross-entropy needs targets")?;
                let valid = self.upload_targets(tg, n)?;
                let denom = match loss {
                    TokenLoss::CrossEntropyDenom(d) => d,
                    _ => valid,
                };
                let wv: Vec<f32> = tg.iter().map(|&x| if x != -100 && denom > 0 { -1.0 / denom as f32 } else { 0.0 }).collect();
                upload(&self.be, self.head.weights, &wv)?;
                self.head_norm(n)?;
                // logprobs are read back after the backward has been queued (no host sync mid-step)
                self.head_ce_dev(n, true, true)?;
                (denom as f32, valid, Vec::new())
            }
            TokenLoss::Logprob(f) => {
                let tg = targets.ok_or("logprob loss needs targets")?;
                let valid = self.upload_targets(tg, n)?;
                self.head_norm(n)?;
                let logp = self.head_ce(n, false, false)?;
                let (lv, mut dlp) = f(&logp);
                if dlp.len() != n {
                    return Err(format!("logprob hook returned {} gradients, expected {n}", dlp.len()));
                }
                for (d, &t) in dlp.iter_mut().zip(tg) {
                    if t == -100 {
                        *d = 0.0;
                    }
                }
                upload(&self.be, self.head.weights, &dlp)?;
                self.head_ce(n, true, true)?;
                (lv, valid, logp)
            }
            TokenLoss::Logits(f) => {
                self.head_norm(n)?;
                let logits = self.head_logits_host(n)?;
                let (lv, dl) = f(&logits);
                self.head_dlogits_host(n, &dl)?;
                (lv, 0, Vec::new())
            }
        };
        self.run_backward(batch, seq)?;
        let (loss_v, logp) = if let (true, Some(tg)) = (is_ce, targets) {
            self.be.set_device(self.parts.last().unwrap().dev)?;
            let logp: Vec<f32> = download(&self.be, self.head.logp, n)?;
            let denom = loss_v as f64;
            let s: f64 = logp.iter().zip(tg).filter(|(_, t)| **t != -100).map(|(l, _)| -(*l as f64)).sum();
            ((if denom > 0.0 { s / denom } else { 0.0 }) as f32, logp)
        } else {
            (loss_v, logp)
        };
        let d_embeds = if want_d_embeds {
            self.be.set_device(self.parts[0].dev)?;
            Some(download(&self.be, self.parts[0].w.grad, n * self.cfg.hidden_size)?)
        } else {
            None
        };
        self.sync_all()?;
        Ok(FbOut { loss: loss_v, n_valid, logp, d_embeds })
    }

    /// Next-token cross-entropy forward + backward (mean over valid targets); grads accumulate.
    pub fn lm_loss_and_grads(&mut self, tokens: &[u32], targets: &[i32], batch: usize, seq: usize) -> BResult<f32> {
        Ok(self.forward_backward(Input::Tokens(tokens), Some(targets), batch, seq, TokenLoss::CrossEntropy, false)?.loss)
    }

    /// Full logits `[batch*seq, vocab]` on the host (chunked device computation).
    pub fn forward_logits(&mut self, input: Input, batch: usize, seq: usize) -> BResult<Vec<f32>> {
        self.forward_logits_with_doc_ids(input, None, batch, seq)
    }

    /// Full logits `[batch*seq, vocab]` with optional per-token `doc_ids` (`[batch * seq]`).
    pub fn forward_logits_with_doc_ids(&mut self, input: Input, doc_ids: Option<&[i32]>, batch: usize, seq: usize) -> BResult<Vec<f32>> {
        let n = self.check_shape(batch, seq)?;
        self.set_mb_doc_ids(0, doc_ids, n)?;
        self.run_forward(input, batch, seq)?;
        self.head_norm(n)?;
        self.head_logits_host(n)
    }

    /// Per-token target log-probabilities (0 at ignored targets) without materializing logits.
    pub fn forward_logprobs(&mut self, input: Input, targets: &[i32], batch: usize, seq: usize) -> BResult<Vec<f32>> {
        self.forward_logprobs_with_doc_ids(input, targets, None, batch, seq)
    }

    /// Per-token target log-probabilities with optional per-token `doc_ids` (`[batch * seq]`).
    pub fn forward_logprobs_with_doc_ids(
        &mut self, input: Input, targets: &[i32], doc_ids: Option<&[i32]>, batch: usize, seq: usize,
    ) -> BResult<Vec<f32>> {
        let n = self.check_shape(batch, seq)?;
        self.set_mb_doc_ids(0, doc_ids, n)?;
        self.run_forward(input, batch, seq)?;
        self.upload_targets(targets, n)?;
        self.head_norm(n)?;
        self.head_ce(n, false, false)
    }

    /// Mean cross-entropy (no backward).
    pub fn lm_loss(&mut self, tokens: &[u32], targets: &[i32], batch: usize, seq: usize) -> BResult<f32> {
        let lp = self.forward_logprobs(Input::Tokens(tokens), targets, batch, seq)?;
        let valid = targets.iter().filter(|&&t| t != -100).count();
        let s: f64 = lp.iter().map(|&x| -(x as f64)).sum();
        Ok(if valid > 0 { (s / valid as f64) as f32 } else { 0.0 })
    }

    /// Residual stream of the last forward: `[embeddings, after layer 0, ..., after layer L-1]` (each
    /// `[batch*seq, hidden]`), for per-layer comparisons with the CPU reference.
    pub fn hidden_states(&self, batch: usize, seq: usize) -> BResult<Vec<Vec<f32>>> {
        let n = self.check_shape(batch, seq)?;
        let h = self.cfg.hidden_size;
        let mut out = Vec::new();
        for (pi, p) in self.parts.iter().enumerate() {
            self.be.set_device(p.dev)?;
            let last = if pi + 1 == self.parts.len() { p.dl.len() } else { p.dl.len() - 1 };
            for j in 0..=last {
                out.push(download(&self.be, self.slot(pi, j), n * h)?);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------------- optimizer

    /// Zero the LoRA gradient accumulators.
    pub fn zero_grad(&mut self) -> BResult {
        for p in &self.parts {
            if p.arena.len > 0 {
                self.be.set_device(p.dev)?;
                self.be.memset0(p.arena.g, p.arena.len * 4)?;
            }
        }
        Ok(())
    }

    /// Reset AdamW moments and the step counter.
    pub fn reset_optimizer(&mut self) -> BResult {
        for p in &self.parts {
            if p.arena.len > 0 {
                self.be.set_device(p.dev)?;
                self.be.memset0(p.arena.m, p.arena.len * 4)?;
                self.be.memset0(p.arena.v, p.arena.len * 4)?;
            }
        }
        self.adam_step = 0;
        Ok(())
    }

    /// Global L2 norm of the accumulated LoRA gradients (all devices).
    pub fn grad_norm(&self) -> BResult<f32> {
        let mut s = 0.0f64;
        for p in &self.parts {
            if p.arena.len > 0 {
                self.be.set_device(p.dev)?;
                s += self.be.sumsq(p.arena.g, p.arena.len, p.w.sumsq)?;
            }
        }
        Ok(s.sqrt() as f32)
    }

    /// Clip (global norm) + AdamW step on every device. Returns the pre-clip gradient norm. Gradients are
    /// left in place (call [`Self::zero_grad`] before the next accumulation).
    pub fn optimizer_step(&mut self, c: &AdamWConfig) -> BResult<f32> {
        let norm = self.grad_norm()?;
        if !norm.is_finite() {
            return Err(format!("non-finite gradient norm {norm}; step skipped"));
        }
        let gscale = if c.max_grad_norm > 0.0 && norm > c.max_grad_norm { c.max_grad_norm / (norm + 1e-6) } else { 1.0 };
        self.adam_step += 1;
        let a = AdamArgs {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            bc1: 1.0 - c.beta1.powi(self.adam_step as i32),
            bc2: 1.0 - c.beta2.powi(self.adam_step as i32),
            gscale,
        };
        for p in &self.parts {
            if p.arena.len > 0 {
                self.be.set_device(p.dev)?;
                self.be.adamw(p.arena.p, p.arena.g, p.arena.m, p.arena.v, p.arena.len, &a)?;
            }
        }
        self.be.sync()?;
        self.loaded_adapter_id = self.lora_registry.alloc_id();
        Ok(norm)
    }

    /// One optimizer step over `micro` batches (gradient accumulation): mean cross-entropy over ALL valid
    /// targets of all micro-batches, zero_grad -> forward/backward each -> clip -> AdamW.
    pub fn train_step(&mut self, micro: &[Batch], c: &AdamWConfig) -> BResult<StepOut> {
        if micro.is_empty() {
            return Err("train_step: no micro-batches".into());
        }
        let total: usize = micro.iter().map(|m| m.targets.iter().filter(|&&t| t != -100).count()).sum();
        self.zero_grad()?;
        let mut loss = 0.0f32;
        // pipelined groups of up to `micro_batches` micro-batches (no host syncs inside a group)
        for group in micro.chunks(self.geo.micro_batches.max(1)) {
            loss += self.forward_backward_pipelined(group, PipeLoss::CrossEntropyDenom(total))?.loss;
        }
        let grad_norm = self.optimizer_step(c)?;
        Ok(StepOut { loss, n_valid: total, grad_norm })
    }

    /// Wait for the streams of every partition device (end of a public call; HostBackend: drain the emulation).
    fn sync_all(&self) -> BResult {
        let mut seen: Vec<usize> = Vec::new();
        for p in &self.parts {
            if seen.contains(&p.dev) {
                continue;
            }
            seen.push(p.dev);
            self.be.set_device(p.dev)?;
            let s = self.be.device_stream(p.dev)?;
            self.be.stream_sync(s)?;
        }
        Ok(())
    }

    /// Forward + backward of several micro-batches with a GPipe pipeline schedule across the partitions: every
    /// micro-batch's forward is queued through all partitions (GPU p runs micro-batch m while GPU p+1 runs m-1;
    /// hand-offs are async peer copies on the producer's stream + a device-side stream wait), then the lm_head
    /// loss and the backward run micro-batch by micro-batch in REVERSE order (the last micro-batch reuses the
    /// still-resident forward state / activation caches; GPU p+1 backpropagates m-1 while GPU p does m). The host
    /// never blocks until the end of the call (plus one read-back for [`PipeLoss::Logprob`]). LoRA gradients
    /// ACCUMULATE (same values as calling [`Self::forward_backward`] on the micro-batches in reverse order).
    /// Each micro-batch holds whole sequences (`batch * seq <= max_batch * max_seq`); at most
    /// [`GpuOptions::micro_batches`] per call.
    pub fn forward_backward_pipelined(&mut self, micro: &[Batch], loss: PipeLoss) -> BResult<PipeOut> {
        let nm = micro.len();
        if nm == 0 {
            return Err("forward_backward_pipelined: no micro-batches".into());
        }
        if nm > self.geo.micro_batches {
            return Err(format!("{nm} micro-batches exceed GpuOptions.micro_batches = {}", self.geo.micro_batches));
        }
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let nmax = self.geo.max_tokens();
        let np = self.parts.len();
        let mut total = 0usize;
        for (m, mb) in micro.iter().enumerate() {
            let n = self.check_shape(mb.batch, mb.seq)?;
            if mb.tokens.len() != n || mb.targets.len() != n {
                return Err(format!("micro-batch {m}: tokens/targets length != batch*seq {n}"));
            }
            if let Some(&bad) = mb.tokens.iter().find(|&&x| x as usize >= v) {
                return Err(format!("micro-batch {m}: token id {bad} >= vocab_size {v}"));
            }
            if let Some(&bad) = mb.targets.iter().find(|&&x| x != -100 && (x < 0 || x as usize >= v)) {
                return Err(format!("micro-batch {m}: target {bad} out of range"));
            }
            total += mb.targets.iter().filter(|&&t| t != -100).count();
        }
        let denom = match &loss {
            PipeLoss::CrossEntropy => total,
            PipeLoss::CrossEntropyDenom(d) => *d,
            PipeLoss::Logprob(_) => 0,
        };
        self.ensure_caches()?;
        // ---- uploads for the whole call (streams idle here, so the pageable copies cost no overlap)
        for (m, mb) in micro.iter().enumerate() {
            self.set_mb_doc_ids(m, mb.doc_ids, mb.batch * mb.seq)?;
        }
        self.be.set_device(self.parts[0].dev)?;
        for (m, mb) in micro.iter().enumerate() {
            let ids: Vec<i32> = mb.tokens.iter().map(|&x| x as i32).collect();
            upload(&self.be, self.tokens + (m * nmax * 4) as u64, &ids)?;
        }
        self.be.set_device(self.parts[np - 1].dev)?;
        for (m, mb) in micro.iter().enumerate() {
            let o = (m * nmax * 4) as u64;
            upload(&self.be, self.head.targets + o, mb.targets)?;
            if denom > 0 {
                let wv: Vec<f32> = mb.targets.iter().map(|&x| if x != -100 { -1.0 / denom as f32 } else { 0.0 }).collect();
                upload(&self.be, self.head.weights + o, &wv)?;
            }
        }
        let streams: Vec<DStream> = self.parts.iter().map(|p| self.be.device_stream(p.dev)).collect::<BResult<_>>()?;
        // ---- forward of every micro-batch through every partition
        for (m, mb) in micro.iter().enumerate() {
            self.mb.set(m);
            let (b, t) = (mb.batch, mb.seq);
            let n = b * t;
            self.be.set_device(self.parts[0].dev)?;
            self.be.embed(self.embed_table, self.tokens + self.mb_off(), self.slot(0, 0), n, h, v)?;
            for pi in 0..np {
                if pi > 0 {
                    let src = self.slot(pi - 1, self.parts[pi - 1].dl.len());
                    self.be.set_device(self.parts[pi - 1].dev)?;
                    self.be.copy_peer_async(self.slot(pi, 0), self.parts[pi].dev, src, self.parts[pi - 1].dev, n * h * 4)?;
                    self.be.stream_wait(streams[pi], streams[pi - 1])?;
                }
                self.be.set_device(self.parts[pi].dev)?;
                for j in 0..self.parts[pi].dl.len() {
                    self.layer_fwd(pi, j, b, t, false)?;
                }
            }
        }
        for p in self.parts.iter_mut() {
            p.fresh = true; // the work buffers / caches hold micro-batch nm-1
        }
        // ---- arbitrary per-token loss: one read-back of all logprobs, host hook, gradient weights
        let mut hook_loss = None;
        if let PipeLoss::Logprob(f) = loss {
            for (m, mb) in micro.iter().enumerate() {
                self.mb.set(m);
                let n = mb.batch * mb.seq;
                self.head_norm(n)?;
                self.head_ce_dev(n, false, false)?;
            }
            self.be.set_device(self.parts[np - 1].dev)?;
            let all: Vec<f32> = download(&self.be, self.head.logp, nm * nmax)?;
            let mut cat = Vec::with_capacity(micro.iter().map(|m| m.batch * m.seq).sum());
            for (m, mb) in micro.iter().enumerate() {
                cat.extend_from_slice(&all[m * nmax..m * nmax + mb.batch * mb.seq]);
            }
            let (lv, dl) = f(&cat);
            if dl.len() != cat.len() {
                return Err(format!("logprob hook returned {} gradients, expected {}", dl.len(), cat.len()));
            }
            let mut off = 0;
            for (m, mb) in micro.iter().enumerate() {
                let n = mb.batch * mb.seq;
                let w: Vec<f32> = dl[off..off + n].iter().zip(mb.targets).map(|(&d, &t)| if t == -100 { 0.0 } else { d }).collect();
                upload(&self.be, self.head.weights + (m * nmax * 4) as u64, &w)?;
                off += n;
            }
            hook_loss = Some(lv);
        }
        // ---- loss head + backward, last micro-batch first
        for m in (0..nm).rev() {
            self.mb.set(m);
            let (b, t) = (micro[m].batch, micro[m].seq);
            let n = b * t;
            self.head_norm(n)?;
            self.head_ce_dev(n, true, true)?;
            let last_mb = m + 1 == nm;
            for pi in (0..np).rev() {
                if pi + 1 < np {
                    // incoming gradient lands in this partition's (dead) output slot of micro-batch m, copied by
                    // the producer's stream; then into the grad buffer on our own stream
                    let recv = self.slot(pi, self.parts[pi].dl.len());
                    self.be.set_device(self.parts[pi + 1].dev)?;
                    self.be.copy_peer_async(recv, self.parts[pi].dev, self.parts[pi + 1].w.grad, self.parts[pi + 1].dev, n * h * 4)?;
                    self.be.stream_wait(streams[pi], streams[pi + 1])?;
                    self.be.set_device(self.parts[pi].dev)?;
                    self.be.copy_d2d(self.parts[pi].w.grad, recv, n * h * 4)?;
                }
                self.be.set_device(self.parts[pi].dev)?;
                let nl = self.parts[pi].dl.len();
                for j in (0..nl).rev() {
                    // forward state of micro-batch nm-1 is still resident (last layer + activation / MoE caches)
                    let fresh = last_mb && j + 1 == nl && self.parts[pi].fresh;
                    let cached = last_mb && self.parts[pi].act_cache[j].is_some();
                    if !fresh && !cached {
                        self.layer_fwd(pi, j, b, t, last_mb)?;
                    }
                    self.layer_bwd(pi, j, b, t)?;
                }
                self.parts[pi].fresh = false;
            }
        }
        self.mb.set(0);
        self.sync_all()?;
        self.be.set_device(self.parts[np - 1].dev)?;
        let all: Vec<f32> = download(&self.be, self.head.logp, nm * nmax)?;
        let logp: Vec<Vec<f32>> = micro.iter().enumerate().map(|(m, mb)| all[m * nmax..m * nmax + mb.batch * mb.seq].to_vec()).collect();
        let loss_v = match hook_loss {
            Some(l) => l,
            None => {
                let s: f64 = logp.iter().zip(micro).flat_map(|(l, mb)| l.iter().zip(mb.targets)).filter(|(_, t)| **t != -100).map(|(l, _)| -(*l as f64)).sum();
                (if denom > 0 { s / denom as f64 } else { 0.0 }) as f32
            }
        };
        Ok(PipeOut { loss: loss_v, n_valid: total, logp })
    }

    // ------------------------------------------------------------------------------- adapters

    fn arena_to_set(&self, pick: fn(&Arena) -> DPtr) -> BResult<LoraSet> {
        let mut set = self.template.clone();
        for p in &self.parts {
            if p.arena.len == 0 {
                continue;
            }
            self.be.set_device(p.dev)?;
            let v: Vec<f32> = download(&self.be, pick(&p.arena), p.arena.len)?;
            for &(li, s, ao, bo) in &p.arena.map {
                let a = slot_mut(&mut set.layers[li], s).ok_or("arena/template mismatch")?;
                let (na, nb) = (a.a.len(), a.b.len());
                a.a.copy_from_slice(&v[ao..ao + na]);
                a.b.copy_from_slice(&v[bo..bo + nb]);
            }
        }
        Ok(set)
    }

    fn set_to_arena(&self, set: &LoraSet, pick: fn(&Arena) -> DPtr) -> BResult {
        if set.config.r != self.template.config.r || set.layers.len() != self.template.layers.len() {
            return Err("adapter set does not match the loaded LoRA configuration".into());
        }
        for p in &self.parts {
            if p.arena.len == 0 {
                continue;
            }
            let mut v = vec![0.0f32; p.arena.len];
            for &(li, s, ao, bo) in &p.arena.map {
                let a = slot_ref(&set.layers[li], s).ok_or_else(|| format!("adapter missing at layer {li} slot {s}"))?;
                let t = slot_ref(&self.template.layers[li], s).unwrap();
                if a.a.len() != t.a.len() || a.b.len() != t.b.len() {
                    return Err(format!("adapter shape mismatch at layer {li} slot {s}"));
                }
                v[ao..ao + a.a.len()].copy_from_slice(&a.a);
                v[bo..bo + a.b.len()].copy_from_slice(&a.b);
            }
            self.be.set_device(p.dev)?;
            upload(&self.be, pick(&p.arena), &v)?;
        }
        Ok(())
    }

    /// Current adapters (downloaded).
    pub fn lora(&self) -> BResult<LoraSet> {
        self.arena_to_set(|a| a.p)
    }
    /// Accumulated LoRA gradients (downloaded).
    pub fn lora_grads(&self) -> BResult<LoraSet> {
        self.arena_to_set(|a| a.g)
    }
    /// AdamW state (downloaded).
    pub fn adam_state(&self) -> BResult<LoraAdamW> {
        Ok(LoraAdamW { m: self.arena_to_set(|a| a.m)?, v: self.arena_to_set(|a| a.v)?, step: self.adam_step })
    }
    fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
        for p in &mut self.parts {
            for l in &mut p.dl {
                if let Some(ml) = l.moe_lora.as_mut() {
                    ml.scale = scale;
                }
            }
        }
    }

    /// Validate and pack `set` into per-partition arena host buffers (missing subset targets stay zeroed).
    fn pack_lora_set(&self, set: &LoraSet) -> BResult<Vec<Vec<f32>>> {
        Self::validate_lora(&self.cfg, set)?;
        if set.config.r != self.template.config.r {
            return Err(format!(
                "adapter rank {} does not match loaded model LoRA rank {} (pass --lora-r {})",
                set.config.r, self.template.config.r, set.config.r
            ));
        }
        if set.layers.len() != self.template.layers.len() {
            return Err("adapter layer count does not match the loaded model".into());
        }
        let mt = &self.template.config.targets;
        let st = &set.config.targets;
        if (st.q && !mt.q)
            || (st.k && !mt.k)
            || (st.v && !mt.v)
            || (st.o && !mt.o)
            || (st.dense_mlp && !mt.dense_mlp)
            || (st.experts && !mt.experts)
        {
            return Err(format!(
                "adapter targets '{}' exceed model LoRA targets '{}' (pass --lora-targets {})",
                st.to_list(),
                mt.to_list(),
                st.to_list()
            ));
        }
        let mut out = Vec::with_capacity(self.parts.len());
        for p in &self.parts {
            let mut v = vec![0.0f32; p.arena.len];
            for &(li, s, ao, bo) in &p.arena.map {
                let t = slot_ref(&self.template.layers[li], s).unwrap();
                if let Some(a) = slot_ref(&set.layers[li], s) {
                    if a.a.len() != t.a.len() || a.b.len() != t.b.len() {
                        return Err(format!("adapter shape mismatch at layer {li} slot {s}"));
                    }
                    v[ao..ao + a.a.len()].copy_from_slice(&a.a);
                    v[bo..bo + a.b.len()].copy_from_slice(&a.b);
                }
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Register an in-memory [`LoraSet`] under `name` in the host multi-LoRA registry and return its unique `adapter_id`.
    pub fn register_lora_set(&mut self, name: &str, set: &LoraSet) -> BResult<u64> {
        let name = name.trim();
        if name.is_empty() || name == "base" {
            return Err("adapter name cannot be empty or 'base'".into());
        }
        let part_buffers = self.pack_lora_set(set)?;
        Ok(self.lora_registry.insert(name.to_string(), set.config.clone(), part_buffers))
    }

    /// Load a LoRA adapter from a Helium `.safetensors` file or PEFT directory into the host registry
    /// (validating shape/targets against the loaded model) and return its unique `adapter_id`.
    pub fn register_lora_adapter(&mut self, name: &str, path: &Path) -> BResult<u64> {
        let set = if path.is_dir() {
            LoraSet::import_peft(path, &self.cfg)?
        } else {
            LoraSet::load(path, &self.cfg)?.0
        };
        self.register_lora_set(name, &set)
    }

    /// Hot-swap the active LoRA adapter on the device with zero base-weight reload and zero extra VRAM:
    /// - `None` or `Some("base")`: disables LoRA (`active_adapter_id == 0`).
    /// - `Some(name)`: if already resident in the GPU LoRA slots, O(1) no-op; otherwise uploads only
    ///   the compact LoRA A/B tensors into the existing arena and enables LoRA.
    pub fn select_lora_adapter(&mut self, name: Option<&str>) -> BResult<u64> {
        let Some(name) = name.filter(|n| !n.is_empty() && *n != "base") else {
            self.lora_enabled = false;
            return Ok(0);
        };
        let (adapter_id, scale, needs_upload) = {
            let snap = self.lora_registry.get(name).ok_or_else(|| {
                format!("unknown LoRA adapter '{name}' (registered: {:?})", self.lora_registry.names())
            })?;
            (snap.adapter_id, snap.config.scale(), snap.adapter_id != self.loaded_adapter_id)
        };
        if needs_upload {
            let snap = self.lora_registry.get(name).unwrap();
            for (pi, p) in self.parts.iter().enumerate() {
                if p.arena.len == 0 {
                    continue;
                }
                self.be.set_device(p.dev)?;
                upload(&self.be, p.arena.p, &snap.part_buffers[pi])?;
            }
            self.set_scale(scale);
            self.loaded_adapter_id = adapter_id;
        }
        self.lora_enabled = true;
        Ok(adapter_id)
    }

    /// Replace the adapters on the device.
    pub fn set_lora(&mut self, set: &LoraSet) -> BResult {
        self.set_to_arena(set, |a| a.p)?;
        self.set_scale(set.config.scale());
        self.loaded_adapter_id = self.lora_registry.alloc_id();
        Ok(())
    }
    /// Restore an AdamW state (e.g. from [`LoraSet::load`]).
    pub fn set_adam_state(&mut self, st: &LoraAdamW) -> BResult {
        self.set_to_arena(&st.m, |a| a.m)?;
        self.set_to_arena(&st.v, |a| a.v)?;
        self.adam_step = st.step;
        Ok(())
    }
    /// Save adapters + AdamW state as a Helium adapter file (see [`LoraSet::save`]).
    pub fn save_adapter(&self, path: &Path) -> BResult {
        self.lora()?.save(path, Some(&self.adam_state()?))
    }
    /// Export PEFT-compatible adapters (see [`LoraSet::export_peft`]).
    pub fn export_peft(&self, dir: &Path, base_model_name: &str) -> BResult {
        self.lora()?.export_peft(dir, base_model_name)
    }

    /// Free / total memory per partition device.
    pub fn memory_report(&self) -> String {
        let mut s = String::new();
        let mut seen = Vec::new();
        for p in &self.parts {
            if seen.contains(&p.dev) {
                continue;
            }
            seen.push(p.dev);
            if let Ok((f, t)) = self.be.mem_info(p.dev) {
                s += &format!("gpu {}: {:.2} / {:.2} GiB used\n", p.dev, (t - f) as f64 / (1u64 << 30) as f64, t as f64 / (1u64 << 30) as f64);
            }
        }
        s
    }
}
