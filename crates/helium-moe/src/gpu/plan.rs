//! Memory estimator and layer partitioner for the GPU trainer. Pure arithmetic (no CUDA), so 30B/235B
//! runs can be planned locally. The byte counts mirror the trainer's allocations exactly (checked by
//! a test against the host backend's allocation accounting); [`RUNTIME_OVERHEAD`] covers the CUDA
//! context, cuBLAS workspaces and allocator rounding.

use crate::config::Qwen3MoeConfig;
use crate::deepseek::DeepSeekV3Config;
use crate::deepseek_v4::{DeepSeekV4Config, HyperConnection};
use crate::gemma::{GemmaConfig, KvShareMode};
use crate::lora::LoraConfig;
use crate::weights::WeightQuantFormat;
use std::ops::Range;

/// Per-device bytes reserved for the CUDA context, cuBLAS handle/workspace and allocator slack.
pub const RUNTIME_OVERHEAD: u64 = 1 << 30;

/// Static training geometry: buffers are sized for `max_batch * max_seq` tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub max_batch: usize,
    pub max_seq: usize,
    /// Tokens per lm_head chunk (logits buffer `[lm_chunk, vocab]`).
    pub lm_chunk: usize,
    /// Micro-batches of `max_batch * max_seq` tokens that can be in flight in the pipelined schedule (stored
    /// layer inputs, token / target / logprob buffers scale with it; work buffers do not).
    pub micro_batches: usize,
}

impl Geometry {
    /// `lm_chunk == 0` picks [`auto_lm_chunk`].
    pub fn new(cfg: &Qwen3MoeConfig, max_batch: usize, max_seq: usize, lm_chunk: usize) -> Self {
        let n = max_batch * max_seq;
        let c = if lm_chunk == 0 { auto_lm_chunk(cfg, n) } else { lm_chunk.min(n).max(1) };
        Self { max_batch, max_seq, lm_chunk: c, micro_batches: 1 }
    }
    /// Same geometry with `m` (>= 1) micro-batches in flight.
    pub fn with_micro_batches(mut self, m: usize) -> Self {
        self.micro_batches = m.max(1);
        self
    }
    pub fn max_tokens(&self) -> usize {
        self.max_batch * self.max_seq
    }
}

/// Largest multiple of 64 tokens whose f32 logits + bf16 scratch fit in ~1 GiB (at least 1, at most `n`).
pub fn auto_lm_chunk(cfg: &Qwen3MoeConfig, n: usize) -> usize {
    let per_tok = cfg.vocab_size * 4 + cfg.vocab_size.max(cfg.hidden_size) * 2;
    let c = ((1usize << 30) / per_tok.max(1)) / 64 * 64;
    c.clamp(1.min(n), n.max(1)).max(1)
}

/// NF4 storage of a `[out, in]` matrix (4.5 bpw): (code bytes, scale bytes).
pub fn nf4_bytes(out: usize, inp: usize) -> (usize, usize) {
    (out * inp / 2, out * inp / 64 * 4)
}

/// OCP MXFP4 storage of a `[out, in]` matrix (4.25 bpw): (code bytes, E8M0 scale bytes).
pub fn mxfp4_bytes(out: usize, inp: usize) -> (usize, usize) {
    (out * inp / 2, out * inp / 32)
}

/// Quantized storage of a `[out, in]` matrix: (code bytes, scale bytes).
pub fn quant_bytes(out: usize, inp: usize, quant: WeightQuantFormat) -> (usize, usize) {
    match quant {
        WeightQuantFormat::Nf4 => nf4_bytes(out, inp),
        WeightQuantFormat::MxFp4 => mxfp4_bytes(out, inp),
    }
}

/// Bytes of one MoE layer workspace (mirror of `ql_moe_ws_layout` in helium_qlora.cuh: 256-byte aligned pieces).
pub fn moe_ws_bytes(h: usize, i: usize, e: usize, k: usize, t: usize) -> usize {
    let p = t * k;
    let a = |b: usize| (b + 255) & !255;
    a(t * e * 4) * 3 + a(p * 4) * 6 + a(e * 4) + a((e + 1) * 4) * 2 + a(p * 2 * i * 4) + a(p * i * 4) + a(p * h * 4) * 2
}

/// LoRA adapter slots handled by the GPU trainer, in arena order: q, k, v, o, dense gate, up, down.
pub const LORA_SLOTS: usize = 7;

/// (in, out) of LoRA slot `s` of layer `li`, or None if the slot has no adapter for this config.
pub fn lora_slot_dims(cfg: &Qwen3MoeConfig, lc: &LoraConfig, li: usize, s: usize) -> Option<(usize, usize)> {
    let (h, t) = (cfg.hidden_size, &lc.targets);
    let im = cfg.intermediate_size;
    let dense = !cfg.is_sparse_layer(li);
    match s {
        0 if t.q => Some((h, cfg.q_dim())),
        1 if t.k => Some((h, cfg.kv_dim())),
        2 if t.v => Some((h, cfg.kv_dim())),
        3 if t.o => Some((cfg.q_dim(), h)),
        4 | 5 if dense && t.dense_mlp => Some((h, im)),
        6 if dense && t.dense_mlp => Some((im, h)),
        _ => None,
    }
}

/// Arena floats (A then B per adapter, each padded to 64 floats) of a layer range.
pub fn lora_arena_floats(cfg: &Qwen3MoeConfig, lc: &LoraConfig, layers: Range<usize>) -> usize {
    let pad = |x: usize| (x + 63) / 64 * 64;
    let mut n = 0;
    for li in layers {
        for s in 0..LORA_SLOTS {
            if let Some((i, o)) = lora_slot_dims(cfg, lc, li, s) {
                n += pad(lc.r * i) + pad(o * lc.r);
            }
        }
        if lc.targets.experts && cfg.is_sparse_layer(li) {
            n += expert_lora_floats(cfg, lc);
        }
    }
    n
}

/// Frozen weight bytes of one decoder layer as stored on the device (NF4, 4.5 bpw).
pub fn layer_weight_bytes(cfg: &Qwen3MoeConfig, li: usize) -> usize {
    layer_weight_bytes_quant(cfg, li, WeightQuantFormat::Nf4)
}

/// Frozen weight bytes of one decoder layer as stored on the device for the given quantization format
/// (`Nf4` = 4.5 bpw, `MxFp4` = 4.25 bpw).
pub fn layer_weight_bytes_quant(cfg: &Qwen3MoeConfig, li: usize, quant: WeightQuantFormat) -> usize {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim);
    let qb = |o: usize, i: usize| {
        let (c, s) = quant_bytes(o, i, quant);
        c + s
    };
    let mut b = 2 * h * 4;
    if cfg.has_qk_norm {
        b += 2 * hd * 4;
    }
    b += qb(cfg.q_dim(), h) + 2 * qb(cfg.kv_dim(), h) + qb(h, cfg.q_dim());
    if cfg.has_qkv_bias() {
        b += (cfg.q_dim() + 2 * cfg.kv_dim()) * 4;
    }
    if cfg.has_o_bias() {
        b += h * 4;
    }
    if cfg.is_sparse_layer(li) {
        let (e, im) = (cfg.num_experts, cfg.moe_intermediate_size);
        b += e * h * 2 + e * (2 * qb(im, h) + qb(h, im));
    } else {
        let im = cfg.intermediate_size;
        b += 2 * qb(im, h) + qb(h, im);
    }
    b
}

/// Per-device memory breakdown of one partition (bytes).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartEstimate {
    pub device: usize,
    pub layers: Range<usize>,
    pub weights: u64,
    /// LoRA params + grads + AdamW m, v (f32).
    pub lora: u64,
    /// Stored layer inputs for recomputation (`(n_layers + 1) * tokens * hidden * 4`).
    pub layer_inputs: u64,
    /// Per-layer working set (activations of the layer being recomputed + its backward, MoE workspace).
    pub work: u64,
    /// Token embedding (first partition).
    pub embed: u64,
    /// Final norm, lm_head and the chunked logits / CE buffers (last partition).
    pub head: u64,
}

impl PartEstimate {
    pub fn total(&self) -> u64 {
        self.weights + self.lora + self.layer_inputs + self.work + self.embed + self.head
    }
}

/// Working-set bytes of a partition covering `layers`.
pub fn work_bytes(cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, layers: Range<usize>) -> usize {
    let n = g.max_tokens();
    let (h, qd, kd, nh) = (cfg.hidden_size, cfg.q_dim(), cfg.kv_dim(), cfg.num_attention_heads);
    let mut b = 7 * n * h * 4 + 5 * n * qd * 4 + 5 * n * kd * 4 + 2 * n * nh * 4 + 2 * g.max_seq * (cfg.head_dim / 2) * 4;
    let any_dense = layers.clone().any(|li| !cfg.is_sparse_layer(li));
    let any_moe = layers.clone().any(|li| cfg.is_sparse_layer(li));
    if any_dense {
        b += 6 * n * cfg.intermediate_size * 4;
    }
    if any_moe {
        b += moe_ws_bytes(h, cfg.moe_intermediate_size, cfg.num_experts, cfg.num_experts_per_tok, n);
        if lc.targets.experts {
            b += moe_lora_ws_bytes(n * cfg.num_experts_per_tok, cfg.moe_intermediate_size, lc.r);
        }
    }
    let mut any_lora = false;
    for s in 0..LORA_SLOTS {
        if layers.clone().any(|li| lora_slot_dims(cfg, lc, li, s).is_some()) {
            b += n * lc.r * 4;
            any_lora = true;
        }
    }
    if any_lora {
        b += n * lc.r * 4; // dtmp
    }
    b + super::backend::SUMSQ_SCRATCH_BYTES
}

/// Extra workspace of the expert-LoRA MoE path for `p = tokens * top_k` rows (mirror of `mo_moe_lora_ws_layout`).
pub fn moe_lora_ws_bytes(p: usize, i: usize, r: usize) -> usize {
    let a = |b: usize| (b + 255) & !255;
    a(p * r * 4) * 4 + a(p * 2 * i * 4) + a(p * i * 4)
}

/// (in, out) of expert-LoRA projection j (0 gate, 1 up, 2 down).
pub fn expert_lora_dims(cfg: &Qwen3MoeConfig, j: usize) -> (usize, usize) {
    let (h, im) = (cfg.hidden_size, cfg.moe_intermediate_size);
    if j == 2 { (im, h) } else { (h, im) }
}

/// Arena floats of the expert adapters of one sparse layer (per projection: all A blocks, then all B blocks,
/// each padded to 64 floats).
pub fn expert_lora_floats(cfg: &Qwen3MoeConfig, lc: &LoraConfig) -> usize {
    let pad = |x: usize| x.div_ceil(64) * 64;
    (0..3)
        .map(|j| {
            let (i, o) = expert_lora_dims(cfg, j);
            cfg.num_experts * (pad(lc.r * i) + pad(o * lc.r))
        })
        .sum()
}

/// Embedding bytes (table + token ids) on the first partition.
pub fn embed_bytes(cfg: &Qwen3MoeConfig, g: &Geometry) -> usize {
    cfg.vocab_size * cfg.hidden_size * 2 + g.micro_batches * g.max_tokens() * 4
}

/// Head bytes on the last partition. `lm_shared`: lm_head is the (tied) embedding table already resident
/// on the same device.
pub fn head_bytes(cfg: &Qwen3MoeConfig, g: &Geometry, lm_shared: bool) -> usize {
    let (n, h, v, c) = (g.max_tokens(), cfg.hidden_size, cfg.vocab_size, g.lm_chunk);
    let lm = if lm_shared { 0 } else { v * h * 2 };
    h * 4 + lm + 2 * n * h * 4 + c * v * 4 + c * v.max(h) * 2 + 4 * g.micro_batches * n * 4
}

/// Contiguous layer ranges from per-partition layer counts.
pub fn ranges_from_counts(counts: &[usize]) -> Vec<Range<usize>> {
    let mut s = 0;
    counts
        .iter()
        .map(|&c| {
            let r = s..s + c;
            s += c;
            r
        })
        .collect()
}

/// Memory per partition for physical `devices[p]` and layer counts `split[p]` (NF4 default).
pub fn estimate(cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, devices: &[usize], split: &[usize]) -> Result<Vec<PartEstimate>, String> {
    estimate_quant(cfg, lc, g, devices, split, WeightQuantFormat::Nf4)
}

/// Memory per partition for physical `devices[p]` and layer counts `split[p]` with the given quantization format.
pub fn estimate_quant(
    cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, devices: &[usize], split: &[usize], quant: WeightQuantFormat,
) -> Result<Vec<PartEstimate>, String> {
    if devices.is_empty() || devices.len() != split.len() {
        return Err("estimate: devices and split must have the same non-zero length".into());
    }
    if split.iter().sum::<usize>() != cfg.num_hidden_layers {
        return Err(format!("estimate: split {:?} does not sum to {} layers", split, cfg.num_hidden_layers));
    }
    let ranges = ranges_from_counts(split);
    let np = devices.len();
    let n = g.max_tokens();
    let mut out = Vec::new();
    for (p, r) in ranges.iter().enumerate() {
        let weights: usize = r.clone().map(|li| layer_weight_bytes_quant(cfg, li, quant)).sum();
        let lora = 4 * 4 * lora_arena_floats(cfg, lc, r.clone());
        let first = p == 0;
        let last = p + 1 == np;
        let lm_shared = cfg.tie_word_embeddings && devices[0] == devices[np - 1];
        out.push(PartEstimate {
            device: devices[p],
            layers: r.clone(),
            weights: weights as u64,
            lora: lora as u64,
            layer_inputs: (g.micro_batches * (r.len() + 1) * n * cfg.hidden_size * 4) as u64,
            work: work_bytes(cfg, lc, g, r.clone()) as u64,
            embed: if first { embed_bytes(cfg, g) as u64 } else { 0 },
            head: if last { head_bytes(cfg, g, lm_shared) as u64 } else { 0 },
        });
    }
    Ok(out)
}

/// Total bytes per physical device (partitions summed) including [`RUNTIME_OVERHEAD`].
pub fn per_device_totals(parts: &[PartEstimate]) -> Vec<(usize, u64)> {
    let mut v: Vec<(usize, u64)> = Vec::new();
    for p in parts {
        match v.iter_mut().find(|(d, _)| *d == p.device) {
            Some((_, t)) => *t += p.total(),
            None => v.push((p.device, p.total() + RUNTIME_OVERHEAD)),
        }
    }
    v
}

/// Choose contiguous layer counts (one partition per entry of `capacities`, bytes available per
/// partition) minimizing the maximum fill ratio (NF4 default). Returns Err if no split fits.
pub fn auto_split(cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, capacities: &[u64]) -> Result<Vec<usize>, String> {
    auto_split_quant(cfg, lc, g, capacities, WeightQuantFormat::Nf4)
}

/// Choose contiguous layer counts minimizing the maximum fill ratio for the given quantization format.
pub fn auto_split_quant(
    cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, capacities: &[u64], quant: WeightQuantFormat,
) -> Result<Vec<usize>, String> {
    let np = capacities.len();
    let l = cfg.num_hidden_layers;
    if np == 0 || np > l {
        return Err(format!("auto_split: need 1..={l} partitions, got {np}"));
    }
    // Cost of partition p over [a, b): exact estimate with dummy distinct devices (no lm sharing assumed
    // unless a single partition).
    let cost = |p: usize, a: usize, b: usize| -> u64 {
        let r = a..b;
        let n = g.max_tokens();
        let weights: usize = r.clone().map(|li| layer_weight_bytes_quant(cfg, li, quant)).sum();
        let mut t = weights + 16 * lora_arena_floats(cfg, lc, r.clone()) + g.micro_batches * (r.len() + 1) * n * cfg.hidden_size * 4 + work_bytes(cfg, lc, g, r);
        if p == 0 {
            t += embed_bytes(cfg, g);
        }
        if p + 1 == np {
            t += head_bytes(cfg, g, np == 1 && cfg.tie_word_embeddings);
        }
        t as u64 + RUNTIME_OVERHEAD
    };
    // DP over (partition, end layer): minimize the max ratio cost/capacity.
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; np + 1];
    let mut arg = vec![vec![0usize; l + 1]; np + 1];
    best[0][0] = 0.0;
    for p in 0..np {
        for a in 0..l {
            if best[p][a] == inf {
                continue;
            }
            let remaining_parts = np - p - 1;
            for b in a + 1..=l - remaining_parts {
                let ratio = cost(p, a, b) as f64 / capacities[p].max(1) as f64;
                let v = best[p][a].max(ratio);
                if v < best[p + 1][b] {
                    best[p + 1][b] = v;
                    arg[p + 1][b] = a;
                }
            }
        }
    }
    if best[np][l] > 1.0 {
        return Err(format!(
            "auto_split: model does not fit: best max fill ratio {:.3} over capacities {:?} GiB",
            best[np][l],
            capacities.iter().map(|c| c >> 30).collect::<Vec<_>>()
        ));
    }
    let mut counts = vec![0; np];
    let mut b = l;
    for p in (1..=np).rev() {
        let a = arg[p][b];
        counts[p - 1] = b - a;
        b = a;
    }
    Ok(counts)
}

/// Human-readable report.
pub fn format_report(cfg: &Qwen3MoeConfig, g: &Geometry, parts: &[PartEstimate]) -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let ffn_desc = if cfg.is_dense() {
        format!("dense mlp {}", cfg.intermediate_size)
    } else {
        format!("experts {}x{} (top {})", cfg.num_experts, cfg.moe_intermediate_size, cfg.num_experts_per_tok)
    };
    let mut s = format!(
        "model ({}): hidden {} layers {} {ffn_desc} vocab {} | tokens/step {} ({} micro-batches of batch {} x seq {}) lm_chunk {}\n",
        cfg.model_type,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.vocab_size,
        g.micro_batches * g.max_tokens(),
        g.micro_batches,
        g.max_batch,
        g.max_seq,
        g.lm_chunk
    );
    for (i, p) in parts.iter().enumerate() {
        s += &format!(
            "  part {i} (gpu {}) layers {:?}: weights {:.2} + lora {:.3} + layer inputs {:.2} + work {:.2} + embed {:.2} + head {:.2} = {:.2} GiB\n",
            p.device,
            p.layers,
            gib(p.weights),
            gib(p.lora),
            gib(p.layer_inputs),
            gib(p.work),
            gib(p.embed),
            gib(p.head),
            gib(p.total())
        );
    }
    for (d, t) in per_device_totals(parts) {
        s += &format!("  gpu {d}: {:.2} GiB incl. {:.1} GiB runtime overhead\n", gib(t), gib(RUNTIME_OVERHEAD));
    }
    s
}

/// HF `config.json` of Qwen3-30B-A3B (for planning without the checkpoint).
pub fn qwen3_30b_a3b_config_json() -> String {
    preset_json(2048, 6144, 768, 48, 32)
}

/// HF `config.json` of Qwen3-235B-A22B.
pub fn qwen3_235b_a22b_config_json() -> String {
    preset_json(4096, 12288, 1536, 94, 64)
}

/// HF `config.json` of Meta-Llama-3-8B (dense, no QK-norm).
pub fn llama3_8b_config_json() -> String {
    dense_preset_json("llama", "LlamaForCausalLM", 128256, 4096, 14336, 32, 32, 8, 128, 1e-5, 500000.0, 8192, false)
}

/// HF `config.json` of Meta-Llama-3-70B (dense, no QK-norm).
pub fn llama3_70b_config_json() -> String {
    dense_preset_json("llama", "LlamaForCausalLM", 128256, 8192, 28672, 80, 64, 8, 128, 1e-5, 500000.0, 8192, false)
}

/// HF `config.json` of Qwen3-8B (dense, QK-norm).
pub fn qwen3_8b_config_json() -> String {
    dense_preset_json("qwen3", "Qwen3ForCausalLM", 151936, 4096, 12288, 36, 32, 8, 128, 1e-6, 1000000.0, 40960, false)
}

/// HF `config.json` of Qwen3-32B (dense, QK-norm).
pub fn qwen3_32b_config_json() -> String {
    dense_preset_json("qwen3", "Qwen3ForCausalLM", 151936, 5120, 25600, 64, 64, 8, 128, 1e-6, 1000000.0, 40960, false)
}

/// HF `config.json` of Qwen2.5-7B (dense, no QK-norm, QKV biases).
pub fn qwen25_7b_config_json() -> String {
    dense_preset_json("qwen2", "Qwen2ForCausalLM", 152064, 3584, 18944, 28, 28, 4, 128, 1e-6, 1000000.0, 32768, false)
}

/// HF `config.json` of Mistral-7B-v0.3 (dense, no QK-norm).
pub fn mistral_7b_config_json() -> String {
    dense_preset_json("mistral", "MistralForCausalLM", 32768, 4096, 14336, 32, 32, 8, 128, 1e-5, 1000000.0, 32768, false)
}

/// HF `config.json` planning proxy for DeepSeek-V3 / R1 (671B-A37B, 3 dense + 58 MoE layers).
pub fn deepseek_v3_plan_config_json() -> String {
    format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "vocab_size": 129280,
  "hidden_size": 7168, "intermediate_size": 18432, "moe_intermediate_size": 2048,
  "num_hidden_layers": 61, "num_attention_heads": 128, "num_key_value_heads": 128, "head_dim": 128,
  "hidden_act": "silu", "num_experts": 257, "num_experts_per_tok": 8, "norm_topk_prob": true,
  "decoder_sparse_step": 1, "mlp_only_layers": [0, 1, 2], "rms_norm_eps": 1e-06, "rope_theta": 10000.0,
  "rope_scaling": null, "max_position_embeddings": 163840, "tie_word_embeddings": false, "attention_bias": false,
  "attention_dropout": 0.0, "use_sliding_window": false, "sliding_window": null, "router_aux_loss_coef": 0.001,
  "bos_token_id": 0, "eos_token_id": 1, "torch_dtype": "bfloat16"}}"#
    )
}

/// HF `config.json` planning proxy for DeepSeek-V2-Lite (16B-A2.4B, 1 dense + 26 MoE layers).
pub fn deepseek_v2_lite_plan_config_json() -> String {
    format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "vocab_size": 102400,
  "hidden_size": 2048, "intermediate_size": 10944, "moe_intermediate_size": 1408,
  "num_hidden_layers": 27, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128,
  "hidden_act": "silu", "num_experts": 66, "num_experts_per_tok": 6, "norm_topk_prob": false,
  "decoder_sparse_step": 1, "mlp_only_layers": [0], "rms_norm_eps": 1e-06, "rope_theta": 10000.0,
  "rope_scaling": null, "max_position_embeddings": 163840, "tie_word_embeddings": false, "attention_bias": false,
  "attention_dropout": 0.0, "use_sliding_window": false, "sliding_window": null, "router_aux_loss_coef": 0.001,
  "bos_token_id": 100000, "eos_token_id": 100001, "torch_dtype": "bfloat16"}}"#
    )
}

/// Look up a built-in planning preset by short name (case-insensitive).
pub fn preset_config_json(name: &str) -> Option<String> {
    match name.to_ascii_lowercase().as_str() {
        "30b" | "30b-a3b" | "qwen3-30b-a3b" => Some(qwen3_30b_a3b_config_json()),
        "235b" | "235b-a22b" | "qwen3-235b-a22b" => Some(qwen3_235b_a22b_config_json()),
        "llama3-8b" => Some(llama3_8b_config_json()),
        "llama3-70b" => Some(llama3_70b_config_json()),
        "qwen3-8b" => Some(qwen3_8b_config_json()),
        "qwen3-32b" => Some(qwen3_32b_config_json()),
        "qwen2.5-7b" | "qwen25-7b" => Some(qwen25_7b_config_json()),
        "mistral-7b" => Some(mistral_7b_config_json()),
        "deepseek-v3" | "deepseek_v3" | "deepseek-r1" | "deepseek_r1" => Some(deepseek_v3_plan_config_json()),
        "deepseek-v2-lite" | "deepseek_v2_lite" => Some(deepseek_v2_lite_plan_config_json()),
        _ => None,
    }
}

/// Look up a built-in DeepSeek-V3 / R1 / V2-Lite architecture config by short name (case-insensitive).
pub fn deepseek_preset_config(name: &str) -> Option<DeepSeekV3Config> {
    DeepSeekV3Config::from_preset(name)
}

/// Look up a built-in DeepSeek-V4 architecture config by short name (`deepseek-v4-pro`, `deepseek-v4-flash`).
pub fn deepseek_v4_preset_config(name: &str) -> Option<DeepSeekV4Config> {
    DeepSeekV4Config::from_preset(name)
}

/// Exact quantized frozen weight bytes of one DeepSeek-V4 decoder layer (mHC + CSA + Indexer + Hash/Dynamic MoE).
pub fn deepseek_v4_layer_weight_bytes(cfg: &DeepSeekV4Config, li: usize, quant: WeightQuantFormat) -> usize {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let hpg = nh / cfg.o_groups;
    let o_in = cfg.o_inner_dim();
    let qb = |o: usize, i: usize| {
        let (c, s) = quant_bytes(o, i, quant);
        c + s
    };
    // 2x mHC blocks (base, fn [pdim, m*h], scale) + 2x RMSNorm (f32)
    let pdim = HyperConnection::param_dim(cfg.hc_mult);
    let mut b = 2 * (pdim + pdim * cfg.hc_mult * h + 3) * 4 + 2 * h * 4;
    // CSA + optional Compressor + optional Lightning Indexer
    b += nh * 4; // attn_sink
    b += qb(cfg.q_lora_rank, h) + cfg.q_lora_rank * 4 + qb(nh * hd, cfg.q_lora_rank);
    b += qb(hd, h) + hd * 4;
    b += qb(o_in, hpg * hd) + qb(h, o_in);
    let cr = cfg.compress_ratio(li);
    if cr > 0 {
        let cd = if cr == 4 { 2 * hd } else { hd };
        b += (cr * cd + hd) * 4 + 2 * cd * h * 2;
    }
    if cr == 4 {
        let cd = 2 * cfg.index_head_dim;
        b += qb(cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank);
        b += cfg.index_n_heads * h * 2 + (cr * cd + cfg.index_head_dim) * 4 + 2 * cd * h * 2;
    }
    // MoE: router gate (bf16) + bias (f32) + optional tid2eid (i64) + routed & shared experts
    let (e, im) = (cfg.n_routed_experts, cfg.moe_intermediate_size);
    b += e * h * 2 + e * 4;
    if cfg.is_hash_layer(li) {
        b += cfg.vocab_size * cfg.num_experts_per_tok * 8;
    }
    b += e * (2 * qb(im, h) + qb(h, im));
    if cfg.n_shared_experts > 0 {
        let sim = cfg.n_shared_experts * im;
        b += 2 * qb(sim, h) + qb(h, sim);
    }
    b
}

/// Total quantized + BF16 frozen weight bytes for a DeepSeek-V4 model.
pub fn deepseek_v4_total_weight_bytes(cfg: &DeepSeekV4Config, quant: WeightQuantFormat) -> u64 {
    let layers: u64 = (0..cfg.num_hidden_layers)
        .map(|li| deepseek_v4_layer_weight_bytes(cfg, li, quant) as u64)
        .sum();
    let embed = (cfg.vocab_size * cfg.hidden_size * 2) as u64;
    let lm_head = if cfg.tie_word_embeddings { 0 } else { embed };
    let norm = (cfg.hidden_size * 4) as u64;
    layers + embed + lm_head + norm
}

/// Compressed CSA single-KV + Lightning Indexer cache bytes per token across all layers (BF16).
pub fn deepseek_v4_kv_cache_bytes_per_token(cfg: &DeepSeekV4Config) -> usize {
    cfg.csa_kv_cache_bytes_per_token_bf16()
}

/// mHC parallel residual stream activation bytes (`batch * seq * hc_mult * hidden * 4`).
pub fn deepseek_v4_mhc_stream_bytes(cfg: &DeepSeekV4Config, max_batch: usize, max_seq: usize) -> usize {
    max_batch * max_seq * cfg.hc_mult * cfg.hidden_size * 4
}

/// Per-partition memory estimate for a DeepSeek-V4 model (respecting NF4/MXFP4 bpw, mHC streams, and CSA KV cache).
pub fn deepseek_v4_estimate(
    cfg: &DeepSeekV4Config,
    max_batch: usize,
    max_seq: usize,
    devices: &[usize],
    split: &[usize],
    quant: WeightQuantFormat,
) -> Result<Vec<PartEstimate>, String> {
    if devices.is_empty() || devices.len() != split.len() {
        return Err("deepseek_v4_estimate: devices and split must have the same non-zero length".into());
    }
    if split.iter().sum::<usize>() != cfg.num_hidden_layers {
        return Err(format!(
            "deepseek_v4_estimate: split {:?} does not sum to {} layers",
            split, cfg.num_hidden_layers
        ));
    }
    let ranges = ranges_from_counts(split);
    let np = devices.len();
    let n = max_batch * max_seq;
    let mhc_bytes = deepseek_v4_mhc_stream_bytes(cfg, max_batch, max_seq) as u64;
    let mut out = Vec::with_capacity(np);
    for (p, r) in ranges.iter().enumerate() {
        let weights: u64 = r.clone().map(|li| deepseek_v4_layer_weight_bytes(cfg, li, quant) as u64).sum();
        let kv_cache_bytes = (r.len() * n * cfg.csa_kv_cache_dim() * 2) as u64;
        let embed = if p == 0 { (cfg.vocab_size * cfg.hidden_size * 2) as u64 } else { 0 };
        let lm_shared = cfg.tie_word_embeddings && devices[0] == devices[np - 1];
        let head = if p + 1 == np {
            let lm = if lm_shared { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        out.push(PartEstimate {
            device: devices[p],
            layers: r.clone(),
            weights,
            lora: 0,
            layer_inputs: mhc_bytes,
            work: kv_cache_bytes,
            embed,
            head,
        });
    }
    Ok(out)
}

/// Choose contiguous layer counts for a DeepSeek-V4 model minimizing max GPU fill ratio.
pub fn deepseek_v4_auto_split(
    cfg: &DeepSeekV4Config,
    max_batch: usize,
    max_seq: usize,
    capacities: &[u64],
    quant: WeightQuantFormat,
) -> Result<Vec<usize>, String> {
    let np = capacities.len();
    let l = cfg.num_hidden_layers;
    if np == 0 || np > l {
        return Err(format!("deepseek_v4_auto_split: need 1..={l} partitions, got {np}"));
    }
    let n = max_batch * max_seq;
    let mhc_bytes = deepseek_v4_mhc_stream_bytes(cfg, max_batch, max_seq) as u64;
    let cost = |p: usize, a: usize, b: usize| -> u64 {
        let weights: u64 = (a..b).map(|li| deepseek_v4_layer_weight_bytes(cfg, li, quant) as u64).sum();
        let kv = ((b - a) * n * cfg.csa_kv_cache_dim() * 2) as u64;
        let embed = if p == 0 { (cfg.vocab_size * cfg.hidden_size * 2) as u64 } else { 0 };
        let head = if p + 1 == np {
            let lm = if np == 1 && cfg.tie_word_embeddings { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        weights + kv + mhc_bytes + embed + head + RUNTIME_OVERHEAD
    };
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; np + 1];
    let mut arg = vec![vec![0usize; l + 1]; np + 1];
    best[0][0] = 0.0;
    for p in 0..np {
        for a in 0..l {
            if best[p][a] == inf {
                continue;
            }
            let remaining = np - p - 1;
            for b in a + 1..=l - remaining {
                let ratio = cost(p, a, b) as f64 / capacities[p].max(1) as f64;
                let v = best[p][a].max(ratio);
                if v < best[p + 1][b] {
                    best[p + 1][b] = v;
                    arg[p + 1][b] = a;
                }
            }
        }
    }
    if best[np][l] > 1.0 {
        return Err(format!(
            "deepseek_v4_auto_split: model does not fit: best max fill ratio {:.3} over capacities {:?} GiB",
            best[np][l],
            capacities.iter().map(|c| c >> 30).collect::<Vec<_>>()
        ));
    }
    let mut counts = vec![0; np];
    let mut b = l;
    for p in (1..=np).rev() {
        let a = arg[p][b];
        counts[p - 1] = b - a;
        b = a;
    }
    Ok(counts)
}

/// Human-readable DeepSeek-V4 planning report (mHC streams, CSA single-KV cache, NF4/MXFP4 bpw).
pub fn deepseek_v4_format_report(
    cfg: &DeepSeekV4Config,
    max_batch: usize,
    max_seq: usize,
    quant: WeightQuantFormat,
    parts: &[PartEstimate],
) -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let kv_b = deepseek_v4_kv_cache_bytes_per_token(cfg);
    let mut s = format!(
        "deepseek_v4 ({}, {} {:.2} bpw): hidden {} layers {} ({} hash + {} dyn moe) experts {}x{} (top {}, shared {}) mHC x{} | CSA single-KV cache {:.1} KiB/tok ({:.1}x smaller than MHA) | batch {} x seq {}\n",
        cfg.model_type,
        quant.name(),
        quant.bits_per_weight(),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_hash_layers,
        cfg.num_hidden_layers.saturating_sub(cfg.num_hash_layers),
        cfg.n_routed_experts,
        cfg.moe_intermediate_size,
        cfg.num_experts_per_tok,
        cfg.n_shared_experts,
        cfg.hc_mult,
        kv_b as f64 / 1024.0,
        cfg.kv_compression_ratio(),
        max_batch,
        max_seq
    );
    for (i, p) in parts.iter().enumerate() {
        s += &format!(
            "  part {i} (gpu {}) layers {:?}: weights {:.2} + mhc_streams {:.3} + csa_kv {:.3} + embed {:.2} + head {:.2} = {:.2} GiB\n",
            p.device,
            p.layers,
            gib(p.weights),
            gib(p.layer_inputs),
            gib(p.work),
            gib(p.embed),
            gib(p.head),
            gib(p.total())
        );
    }
    for (d, t) in per_device_totals(parts) {
        s += &format!("  gpu {d}: {:.2} GiB incl. {:.1} GiB runtime overhead\n", gib(t), gib(RUNTIME_OVERHEAD));
    }
    s
}

/// Exact NF4 frozen weight bytes of one DeepSeek-V3 / V2 decoder layer (MLA + routed + shared experts).
pub fn deepseek_layer_weight_bytes(cfg: &DeepSeekV3Config, li: usize) -> usize {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_d = cfg.qk_head_dim();
    let nf = |o: usize, i: usize| {
        let (c, s) = nf4_bytes(o, i);
        c + s
    };
    // input_layernorm + post_attention_layernorm (f32)
    let mut b = 2 * h * 4;
    // MLA query projection
    if let Some(qr) = cfg.q_lora_rank {
        b += nf(qr, h) + qr * 4 + nf(nh * qk_d, qr);
    } else {
        b += nf(nh * qk_d, h);
    }
    // MLA KV latent compression + RMSNorm + KV expansion + o_proj
    b += nf(cfg.kv_lora_rank + cfg.qk_rope_head_dim, h);
    b += cfg.kv_lora_rank * 4;
    b += nf(nh * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank);
    b += nf(h, nh * cfg.v_head_dim);

    // FFN: dense SwiGLU on first_k_dense_replace layers, else routed + shared experts
    if cfg.is_moe_layer(li) {
        let (e, im) = (cfg.n_routed_experts, cfg.moe_intermediate_size);
        // router gate_weight (bf16) + e_score_correction_bias (f32)
        b += e * h * 2 + e * 4;
        // routed experts
        b += e * (2 * nf(im, h) + nf(h, im));
        // shared experts
        if cfg.n_shared_experts > 0 {
            let shared_im = cfg.n_shared_experts * im;
            b += 2 * nf(shared_im, h) + nf(h, shared_im);
        }
    } else {
        let im = cfg.intermediate_size;
        b += 2 * nf(im, h) + nf(h, im);
    }
    b
}

/// Total NF4 + BF16 frozen weight bytes for a DeepSeek-V3 / R1 / V2-Lite model (all layers + embed + lm_head + norm).
pub fn deepseek_total_weight_bytes(cfg: &DeepSeekV3Config) -> u64 {
    let layers: u64 = (0..cfg.num_hidden_layers).map(|li| deepseek_layer_weight_bytes(cfg, li) as u64).sum();
    let embed = (cfg.vocab_size * cfg.hidden_size * 2) as u64;
    let lm_head = if cfg.tie_word_embeddings { 0 } else { embed };
    let norm = (cfg.hidden_size * 4) as u64;
    layers + embed + lm_head + norm
}

/// Compressed MLA KV cache bytes per token across all layers (BF16 = 2 bytes/element).
pub fn deepseek_kv_cache_bytes_per_token(cfg: &DeepSeekV3Config) -> usize {
    cfg.mla_kv_cache_bytes_per_token_bf16()
}

/// Per-partition memory estimate for a DeepSeek-V3 / R1 / V2-Lite model (inference / QLoRA planning).
pub fn deepseek_estimate(
    cfg: &DeepSeekV3Config,
    max_batch: usize,
    max_seq: usize,
    devices: &[usize],
    split: &[usize],
) -> Result<Vec<PartEstimate>, String> {
    if devices.is_empty() || devices.len() != split.len() {
        return Err("deepseek_estimate: devices and split must have the same non-zero length".into());
    }
    if split.iter().sum::<usize>() != cfg.num_hidden_layers {
        return Err(format!(
            "deepseek_estimate: split {:?} does not sum to {} layers",
            split, cfg.num_hidden_layers
        ));
    }
    let ranges = ranges_from_counts(split);
    let np = devices.len();
    let n = max_batch * max_seq;
    let mut out = Vec::with_capacity(np);
    for (p, r) in ranges.iter().enumerate() {
        let weights: u64 = r.clone().map(|li| deepseek_layer_weight_bytes(cfg, li) as u64).sum();
        let kv_cache_bytes = (r.len() * n * cfg.mla_kv_cache_dim() * 2) as u64;
        let embed = if p == 0 { (cfg.vocab_size * cfg.hidden_size * 2) as u64 } else { 0 };
        let lm_shared = cfg.tie_word_embeddings && devices[0] == devices[np - 1];
        let head = if p + 1 == np {
            let lm = if lm_shared { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        out.push(PartEstimate {
            device: devices[p],
            layers: r.clone(),
            weights,
            lora: 0,
            layer_inputs: 0,
            work: kv_cache_bytes,
            embed,
            head,
        });
    }
    Ok(out)
}

/// Choose contiguous layer counts for a DeepSeek-V3 / R1 / V2-Lite model minimizing max GPU fill ratio.
pub fn deepseek_auto_split(
    cfg: &DeepSeekV3Config,
    max_batch: usize,
    max_seq: usize,
    capacities: &[u64],
) -> Result<Vec<usize>, String> {
    let np = capacities.len();
    let l = cfg.num_hidden_layers;
    if np == 0 || np > l {
        return Err(format!("deepseek_auto_split: need 1..={l} partitions, got {np}"));
    }
    let n = max_batch * max_seq;
    let cost = |p: usize, a: usize, b: usize| -> u64 {
        let weights: u64 = (a..b).map(|li| deepseek_layer_weight_bytes(cfg, li) as u64).sum();
        let kv = ((b - a) * n * cfg.mla_kv_cache_dim() * 2) as u64;
        let embed = if p == 0 { (cfg.vocab_size * cfg.hidden_size * 2) as u64 } else { 0 };
        let head = if p + 1 == np {
            let lm = if np == 1 && cfg.tie_word_embeddings { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        weights + kv + embed + head + RUNTIME_OVERHEAD
    };
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; np + 1];
    let mut arg = vec![vec![0usize; l + 1]; np + 1];
    best[0][0] = 0.0;
    for p in 0..np {
        for a in 0..l {
            if best[p][a] == inf {
                continue;
            }
            let remaining = np - p - 1;
            for b in a + 1..=l - remaining {
                let ratio = cost(p, a, b) as f64 / capacities[p].max(1) as f64;
                let v = best[p][a].max(ratio);
                if v < best[p + 1][b] {
                    best[p + 1][b] = v;
                    arg[p + 1][b] = a;
                }
            }
        }
    }
    if best[np][l] > 1.0 {
        return Err(format!(
            "deepseek_auto_split: model does not fit: best max fill ratio {:.3} over capacities {:?} GiB",
            best[np][l],
            capacities.iter().map(|c| c >> 30).collect::<Vec<_>>()
        ));
    }
    let mut counts = vec![0; np];
    let mut b = l;
    for p in (1..=np).rev() {
        let a = arg[p][b];
        counts[p - 1] = b - a;
        b = a;
    }
    Ok(counts)
}

/// Human-readable DeepSeek-V3 / R1 / V2-Lite planning report including compressed MLA KV cache savings.
pub fn deepseek_format_report(cfg: &DeepSeekV3Config, max_batch: usize, max_seq: usize, parts: &[PartEstimate]) -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let kv_b = deepseek_kv_cache_bytes_per_token(cfg);
    let mut s = format!(
        "deepseek ({}): hidden {} layers {} ({} dense + {} moe) experts {}x{} (top {}, shared {}) | MLA KV cache {:.1} KiB/tok ({:.1}x smaller than MHA) | batch {} x seq {}\n",
        cfg.model_type,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.first_k_dense_replace,
        cfg.num_hidden_layers.saturating_sub(cfg.first_k_dense_replace),
        cfg.n_routed_experts,
        cfg.moe_intermediate_size,
        cfg.num_experts_per_tok,
        cfg.n_shared_experts,
        kv_b as f64 / 1024.0,
        cfg.kv_compression_ratio(),
        max_batch,
        max_seq
    );
    for (i, p) in parts.iter().enumerate() {
        s += &format!(
            "  part {i} (gpu {}) layers {:?}: weights {:.2} + mla_kv {:.3} + embed {:.2} + head {:.2} = {:.2} GiB\n",
            p.device,
            p.layers,
            gib(p.weights),
            gib(p.work),
            gib(p.embed),
            gib(p.head),
            gib(p.total())
        );
    }
    for (d, t) in per_device_totals(parts) {
        s += &format!("  gpu {d}: {:.2} GiB incl. {:.1} GiB runtime overhead\n", gib(t), gib(RUNTIME_OVERHEAD));
    }
    s
}

// ------------------------------------------------------------------------------------------------ Gemma 1 / 2 / 3 / 4 planning

/// Frozen weight bytes of one Gemma 1/2/3/4 decoder layer for the given quantization format.
pub fn gemma_layer_weight_bytes(cfg: &GemmaConfig, li: usize, quant: WeightQuantFormat) -> usize {
    let qb = |o: usize, i: usize| {
        let (c, s) = quant_bytes(o, i, quant);
        c + s
    };
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let hd = cfg.layer_head_dim(li);
    let nkv = cfg.layer_n_kv_heads(li);
    let modes = cfg.kv_sharing_modes();
    let is_reuse = modes[li] == KvShareMode::Reuse;
    let k_eq_v = cfg.layer_k_eq_v(li);
    let inter = cfg.layer_intermediate_size(li);
    let mut b = (if cfg.has_post_norms { 4 } else { 2 }) * h * 4;
    if cfg.has_qk_norm {
        b += (if is_reuse { 1 } else { 2 }) * hd * 4;
    }
    b += qb(nh * hd, h) + qb(h, nh * hd);
    if !is_reuse {
        b += qb(nkv * hd, h);
        if !k_eq_v {
            b += qb(nkv * hd, h);
        }
    }
    b += 2 * qb(inter, h) + qb(h, inter);
    if cfg.enable_moe_block {
        let ei = cfg.moe_intermediate_size;
        let ne = cfg.num_experts;
        b += ne * h * 4 + (h + ne) * 4 + 3 * h * 4;
        b += ne * (2 * qb(ei, h) + qb(h, ei));
    }
    if cfg.hidden_size_per_layer_input > 0 {
        let pd = cfg.hidden_size_per_layer_input;
        b += qb(pd, h) + qb(h, pd) + h * 4;
    }
    b
}

/// Total frozen weight bytes of a Gemma 1/2/3/4 model (all layers + embed + PLE embed + optional untied lm_head).
pub fn gemma_total_weight_bytes(cfg: &GemmaConfig, quant: WeightQuantFormat) -> usize {
    let layers: usize = (0..cfg.num_hidden_layers).map(|li| gemma_layer_weight_bytes(cfg, li, quant)).sum();
    let emb = cfg.vocab_size * cfg.hidden_size * 2;
    let ple_emb = if cfg.hidden_size_per_layer_input > 0 {
        let vp = cfg.vocab_size_per_layer_input.max(cfg.vocab_size);
        let d = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        vp * d * 2 + d * cfg.hidden_size * 2 + cfg.hidden_size_per_layer_input * 4
    } else {
        0
    };
    let head = if cfg.tie_word_embeddings { 0 } else { cfg.vocab_size * cfg.hidden_size * 2 };
    layers + emb + ple_emb + head + cfg.hidden_size * 4
}

/// KV cache bytes per token (bf16 K + V) across all non-shared layers of a Gemma 1/2/3/4 model.
pub fn gemma_kv_cache_bytes_per_token(cfg: &GemmaConfig) -> usize {
    let modes = cfg.kv_sharing_modes();
    (0..cfg.num_hidden_layers)
        .filter(|&li| modes[li] != KvShareMode::Reuse)
        .map(|li| 2 * cfg.layer_n_kv_heads(li) * cfg.layer_head_dim(li) * 2)
        .sum()
}

/// Per-partition memory estimate for a Gemma 1/2/3/4 model.
pub fn gemma_estimate(
    cfg: &GemmaConfig,
    max_batch: usize,
    max_seq: usize,
    devices: &[usize],
    split: &[usize],
    quant: WeightQuantFormat,
) -> Result<Vec<PartEstimate>, String> {
    if devices.is_empty() || devices.len() != split.len() {
        return Err("gemma_estimate: devices and split must have the same non-zero length".into());
    }
    if split.iter().sum::<usize>() != cfg.num_hidden_layers {
        return Err(format!(
            "gemma_estimate: split {:?} does not sum to {} layers",
            split, cfg.num_hidden_layers
        ));
    }
    let ranges = ranges_from_counts(split);
    let modes = cfg.kv_sharing_modes();
    let np = devices.len();
    let n = max_batch * max_seq;
    let ple_bytes = if cfg.hidden_size_per_layer_input > 0 {
        let vp = cfg.vocab_size_per_layer_input.max(cfg.vocab_size);
        let d = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        (vp * d * 2 + d * cfg.hidden_size * 2 + cfg.hidden_size_per_layer_input * 4) as u64
    } else {
        0
    };
    let mut out = Vec::with_capacity(np);
    for (p, r) in ranges.iter().enumerate() {
        let weights: u64 = r.clone().map(|li| gemma_layer_weight_bytes(cfg, li, quant) as u64).sum();
        let kv_per_tok: usize = r
            .clone()
            .filter(|&li| modes[li] != KvShareMode::Reuse)
            .map(|li| 2 * cfg.layer_n_kv_heads(li) * cfg.layer_head_dim(li) * 2)
            .sum();
        let kv_cache_bytes = (kv_per_tok * n) as u64;
        let embed = if p == 0 {
            (cfg.vocab_size * cfg.hidden_size * 2) as u64 + ple_bytes
        } else {
            0
        };
        let lm_shared = cfg.tie_word_embeddings && devices[0] == devices[np - 1];
        let head = if p + 1 == np {
            let lm = if lm_shared { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        out.push(PartEstimate {
            device: devices[p],
            layers: r.clone(),
            weights,
            lora: 0,
            layer_inputs: 0,
            work: kv_cache_bytes,
            embed,
            head,
        });
    }
    Ok(out)
}

/// Choose contiguous layer counts for a Gemma 1/2/3/4 model minimizing max GPU fill ratio.
pub fn gemma_auto_split(
    cfg: &GemmaConfig,
    max_batch: usize,
    max_seq: usize,
    capacities: &[u64],
    quant: WeightQuantFormat,
) -> Result<Vec<usize>, String> {
    let np = capacities.len();
    let l = cfg.num_hidden_layers;
    if np == 0 || np > l {
        return Err(format!("gemma_auto_split: need 1..={l} partitions, got {np}"));
    }
    let modes = cfg.kv_sharing_modes();
    let n = max_batch * max_seq;
    let ple_bytes = if cfg.hidden_size_per_layer_input > 0 {
        let vp = cfg.vocab_size_per_layer_input.max(cfg.vocab_size);
        let d = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        (vp * d * 2 + d * cfg.hidden_size * 2 + cfg.hidden_size_per_layer_input * 4) as u64
    } else {
        0
    };
    let cost = |p: usize, a: usize, b: usize| -> u64 {
        let weights: u64 = (a..b).map(|li| gemma_layer_weight_bytes(cfg, li, quant) as u64).sum();
        let kv_per_tok: usize = (a..b)
            .filter(|&li| modes[li] != KvShareMode::Reuse)
            .map(|li| 2 * cfg.layer_n_kv_heads(li) * cfg.layer_head_dim(li) * 2)
            .sum();
        let kv = (kv_per_tok * n) as u64;
        let embed = if p == 0 { (cfg.vocab_size * cfg.hidden_size * 2) as u64 + ple_bytes } else { 0 };
        let head = if p + 1 == np {
            let lm = if np == 1 && cfg.tie_word_embeddings { 0 } else { (cfg.vocab_size * cfg.hidden_size * 2) as u64 };
            lm + (cfg.hidden_size * 4) as u64
        } else {
            0
        };
        weights + kv + embed + head + RUNTIME_OVERHEAD
    };
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; np + 1];
    let mut arg = vec![vec![0usize; l + 1]; np + 1];
    best[0][0] = 0.0;
    for p in 0..np {
        for a in 0..l {
            if best[p][a] == inf {
                continue;
            }
            let remaining = np - p - 1;
            for b in a + 1..=l - remaining {
                let ratio = cost(p, a, b) as f64 / capacities[p].max(1) as f64;
                let v = best[p][a].max(ratio);
                if v < best[p + 1][b] {
                    best[p + 1][b] = v;
                    arg[p + 1][b] = a;
                }
            }
        }
    }
    if best[np][l] > 1.0 {
        return Err(format!(
            "gemma_auto_split: model does not fit: best max fill ratio {:.3} over capacities {:?} GiB",
            best[np][l],
            capacities.iter().map(|c| c >> 30).collect::<Vec<_>>()
        ));
    }
    let mut counts = vec![0; np];
    let mut b = l;
    for p in (1..=np).rev() {
        let a = arg[p][b];
        counts[p - 1] = b - a;
        b = a;
    }
    Ok(counts)
}

/// Human-readable Gemma 1/2/3/4 VRAM planning report.
pub fn gemma_format_report(
    cfg: &GemmaConfig,
    max_batch: usize,
    max_seq: usize,
    quant: WeightQuantFormat,
    parts: &[PartEstimate],
) -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let kv_b = gemma_kv_cache_bytes_per_token(cfg);
    let arch_extra = if cfg.enable_moe_block {
        format!("MoE {}x{} (top-{}) + dense {}", cfg.num_experts, cfg.moe_intermediate_size, cfg.top_k_experts, cfg.intermediate_size)
    } else if cfg.hidden_size_per_layer_input > 0 {
        format!("dense {} + PLE {} + {} shared-KV layers", cfg.intermediate_size, cfg.hidden_size_per_layer_input, cfg.num_kv_shared_layers)
    } else {
        format!("dense mlp {}", cfg.intermediate_size)
    };
    let mut s = format!(
        "gemma ({}, {}): hidden {} layers {} | {} | KV cache {:.1} KiB/tok | batch {} x seq {}\n",
        cfg.model_type,
        quant.name(),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        arch_extra,
        kv_b as f64 / 1024.0,
        max_batch,
        max_seq
    );
    for (i, p) in parts.iter().enumerate() {
        s += &format!(
            "  part {i} (gpu {}) layers {:?}: weights {:.2} + kv {:.3} + embed {:.2} + head {:.2} = {:.2} GiB\n",
            p.device,
            p.layers,
            gib(p.weights),
            gib(p.work),
            gib(p.embed),
            gib(p.head),
            gib(p.total())
        );
    }
    for (d, t) in per_device_totals(parts) {
        s += &format!("  gpu {d}: {:.2} GiB incl. {:.1} GiB runtime overhead\n", gib(t), gib(RUNTIME_OVERHEAD));
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn dense_preset_json(
    model_type: &str, arch: &str, vocab: usize, hidden: usize, inter: usize, layers: usize, heads: usize, kv_heads: usize, head_dim: usize,
    eps: f64, rope_theta: f64, max_pos: usize, tie: bool,
) -> String {
    format!(
        r#"{{"architectures": ["{arch}"], "model_type": "{model_type}", "vocab_size": {vocab},
  "hidden_size": {hidden}, "intermediate_size": {inter},
  "num_hidden_layers": {layers}, "num_attention_heads": {heads}, "num_key_value_heads": {kv_heads}, "head_dim": {head_dim},
  "hidden_act": "silu", "rms_norm_eps": {eps:e}, "rope_theta": {rope_theta:.1},
  "rope_scaling": null, "max_position_embeddings": {max_pos}, "tie_word_embeddings": {tie}, "attention_bias": false,
  "attention_dropout": 0.0, "use_sliding_window": false, "sliding_window": null,
  "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16"}}"#
    )
}

fn preset_json(hidden: usize, inter: usize, moe_inter: usize, layers: usize, heads: usize) -> String {
    format!(
        r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "vocab_size": 151936,
  "hidden_size": {hidden}, "intermediate_size": {inter}, "moe_intermediate_size": {moe_inter},
  "num_hidden_layers": {layers}, "num_attention_heads": {heads}, "num_key_value_heads": 4, "head_dim": 128,
  "hidden_act": "silu", "num_experts": 128, "num_experts_per_tok": 8, "norm_topk_prob": true,
  "decoder_sparse_step": 1, "mlp_only_layers": [], "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
  "rope_scaling": null, "max_position_embeddings": 40960, "tie_word_embeddings": false, "attention_bias": false,
  "attention_dropout": 0.0, "use_sliding_window": false, "sliding_window": null, "router_aux_loss_coef": 0.001,
  "bos_token_id": 151643, "eos_token_id": 151645, "torch_dtype": "bfloat16"}}"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LoraConfig, LoraTargets};

    fn lc() -> LoraConfig {
        LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: false }
    }

    #[test]
    fn presets_parse_and_estimates_are_sane() {
        let c30 = Qwen3MoeConfig::from_json_str(&qwen3_30b_a3b_config_json()).unwrap();
        let c235 = Qwen3MoeConfig::from_json_str(&qwen3_235b_a22b_config_json()).unwrap();
        // NF4 weights: ~0.5625 bytes/param over linears.
        let w30: usize = (0..48).map(|i| layer_weight_bytes(&c30, i)).sum();
        assert!((16.0..18.5).contains(&(w30 as f64 / 1e9)), "30B weights {w30}");
        let w235: usize = (0..94).map(|i| layer_weight_bytes(&c235, i)).sum();
        assert!((125.0..135.0).contains(&(w235 as f64 / 1e9)), "235B weights {w235}");
        let g = Geometry::new(&c30, 1, 4096, 0);
        let est = estimate(&c30, &lc(), &g, &[0], &[48]).unwrap();
        let tot = per_device_totals(&est)[0].1;
        assert!(tot < 40 << 30, "30B single GPU at 4k should fit in 40 GiB, got {}", tot >> 30);
        // 235B: no single 96 GB GPU, but two 80 GB GPUs at seq 2048
        let g = Geometry::new(&c235, 1, 2048, 0);
        assert!(auto_split(&c235, &lc(), &g, &[96 << 30]).is_err());
        let s = auto_split(&c235, &lc(), &g, &[80 << 30, 80 << 30]).unwrap();
        assert_eq!(s.iter().sum::<usize>(), 94);
        let est = estimate(&c235, &lc(), &g, &[0, 1], &s).unwrap();
        for (_, t) in per_device_totals(&est) {
            assert!(t <= 80 << 30);
        }
    }

    #[test]
    fn dense_presets_parse_and_estimates_are_sane() {
        for name in ["llama3-8b", "llama3-70b", "qwen3-8b", "qwen3-32b", "qwen2.5-7b", "mistral-7b"] {
            let json = preset_config_json(name).unwrap_or_else(|| panic!("missing preset {name}"));
            let cfg = Qwen3MoeConfig::from_json_str(&json).unwrap();
            assert!(cfg.is_dense(), "{name} should be dense");
            super::super::check_supported(&cfg).unwrap_or_else(|e| panic!("{name} not GPU-supported: {e}"));
        }
        // Qwen3-32B: ~17.5 GB NF4 layers + ~3.1 GB embed/lm_head -> fits in 32 GiB at seq 2048
        let c32 = Qwen3MoeConfig::from_json_str(&preset_config_json("qwen3-32b").unwrap()).unwrap();
        assert!(c32.has_qk_norm);
        let w32: usize = (0..c32.num_hidden_layers).map(|i| layer_weight_bytes(&c32, i)).sum();
        assert!((16.0..19.5).contains(&(w32 as f64 / 1e9)), "qwen3-32b weights {w32}");
        let g32 = Geometry::new(&c32, 1, 2048, 0);
        let s32 = auto_split(&c32, &lc(), &g32, &[32 << 30]).unwrap();
        assert_eq!(s32, vec![64]);
        let est32 = estimate(&c32, &lc(), &g32, &[0], &s32).unwrap();
        assert!(per_device_totals(&est32)[0].1 <= 32 << 30);

        // Llama3-70B: ~38.5 GB NF4 layers + ~4.2 GB embed/lm_head -> fits in 80 GiB at seq 2048 (and 2x 32 GiB)
        let c70 = Qwen3MoeConfig::from_json_str(&preset_config_json("llama3-70b").unwrap()).unwrap();
        assert!(!c70.has_qk_norm);
        let w70: usize = (0..c70.num_hidden_layers).map(|i| layer_weight_bytes(&c70, i)).sum();
        assert!((36.0..41.0).contains(&(w70 as f64 / 1e9)), "llama3-70b weights {w70}");
        let g70 = Geometry::new(&c70, 1, 2048, 0);
        assert!(auto_split(&c70, &lc(), &g70, &[32 << 30]).is_err());
        let s70 = auto_split(&c70, &lc(), &g70, &[80 << 30]).unwrap();
        assert_eq!(s70, vec![80]);
        let s70_2 = auto_split(&c70, &lc(), &g70, &[32 << 30, 32 << 30]).unwrap();
        assert_eq!(s70_2.iter().sum::<usize>(), 80);
    }

    #[test]
    fn moe_ws_matches_c_layout_small_case() {
        // T=3, k=2, E=5, H=64, I=64 computed by hand from ql_moe_ws_layout.
        let a = |b: usize| (b + 255) & !255;
        let (t, k, e, h, i) = (3usize, 2usize, 5usize, 64usize, 64usize);
        let p = t * k;
        let want = a(t * e * 4) + a(t * e * 4) + a(p * 4) + a(p * 4) + a(e * 4) + a((e + 1) * 4) + a((e + 1) * 4) + a(p * 4) + a(p * 4) + a(p * 4)
            + a(p * 2 * i * 4) + a(p * i * 4) + a(p * h * 4) + a(p * 4) + a(t * e * 4) + a(p * h * 4);
        assert_eq!(moe_ws_bytes(h, i, e, k, t), want);
    }

    #[test]
    fn deepseek_presets_and_mla_kv_cache_planning_are_sane() {
        // CLI-compatible preset_config_json entries parse cleanly
        for name in ["deepseek-v3", "deepseek-r1", "deepseek-v2-lite"] {
            let json = preset_config_json(name).unwrap_or_else(|| panic!("missing preset_config_json {name}"));
            let qcfg = Qwen3MoeConfig::from_json_str(&json).unwrap();
            assert!(!qcfg.is_dense());
            let dcfg = deepseek_preset_config(name).unwrap_or_else(|| panic!("missing deepseek_preset_config {name}"));
            assert!(dcfg.n_routed_experts > 0);
        }

        // DeepSeek-V3 (671B): NF4 weights ~375-390 GB; compressed MLA KV cache = 61 * (512 + 64) * 2 = 70272 B/tok
        let v3 = deepseek_preset_config("deepseek-v3").unwrap();
        let w_v3 = deepseek_total_weight_bytes(&v3) as f64 / 1e9;
        assert!((370.0..395.0).contains(&w_v3), "DeepSeek-V3 NF4 total weights {w_v3:.2} GB");
        assert_eq!(deepseek_kv_cache_bytes_per_token(&v3), 61 * (512 + 64) * 2);
        assert!(v3.kv_compression_ratio() > 65.0);
        // Does not fit on 2x96 GiB (671B NF4 is ~355 GiB), fits cleanly on 5x96 GiB
        assert!(deepseek_auto_split(&v3, 1, 4096, &[96 << 30, 96 << 30]).is_err());
        let split_v3 = deepseek_auto_split(&v3, 1, 4096, &[96 << 30; 5]).unwrap();
        assert_eq!(split_v3.iter().sum::<usize>(), 61);
        let est_v3 = deepseek_estimate(&v3, 1, 4096, &[0, 1, 2, 3, 4], &split_v3).unwrap();
        for (_, tot) in per_device_totals(&est_v3) {
            assert!(tot <= 96 << 30);
        }
        let rep = deepseek_format_report(&v3, 1, 4096, &est_v3);
        assert!(rep.contains("MLA KV cache"));

        // DeepSeek-V2-Lite (16B): NF4 weights ~8.5-11 GB; fits easily on 1x32 GiB GPU
        let v2 = deepseek_preset_config("deepseek-v2-lite").unwrap();
        let w_v2 = deepseek_total_weight_bytes(&v2) as f64 / 1e9;
        assert!((8.5..11.5).contains(&w_v2), "DeepSeek-V2-Lite NF4 total weights {w_v2:.2} GB");
        assert_eq!(deepseek_kv_cache_bytes_per_token(&v2), 27 * (512 + 64) * 2);
        let split_v2 = deepseek_auto_split(&v2, 1, 4096, &[32 << 30]).unwrap();
        assert_eq!(split_v2, vec![27]);
        let est_v2 = deepseek_estimate(&v2, 1, 4096, &[0], &split_v2).unwrap();
        assert!(per_device_totals(&est_v2)[0].1 <= 32 << 30);
    }

    #[test]
    fn deepseek_v4_presets_and_vram_planning_are_sane() {
        let pro = deepseek_v4_preset_config("deepseek-v4-pro").unwrap();
        let flash = deepseek_v4_preset_config("deepseek-v4-flash").unwrap();

        let pro_nf4 = deepseek_v4_total_weight_bytes(&pro, WeightQuantFormat::Nf4);
        let pro_mx = deepseek_v4_total_weight_bytes(&pro, WeightQuantFormat::MxFp4);
        assert!(pro_mx < pro_nf4, "MXFP4 (4.25 bpw) must be smaller than NF4 (4.5 bpw)");
        assert!(pro.kv_compression_ratio() > 150.0);

        // DeepSeek-V4 Pro (~1.5T params) fits on 8x 192 GiB B200s in MXFP4
        let split_pro = deepseek_v4_auto_split(&pro, 1, 4096, &[192 << 30; 8], WeightQuantFormat::MxFp4).unwrap();
        assert_eq!(split_pro.iter().sum::<usize>(), pro.num_hidden_layers);
        let est_pro = deepseek_v4_estimate(&pro, 1, 4096, &(0..8).collect::<Vec<_>>(), &split_pro, WeightQuantFormat::MxFp4).unwrap();
        for (_, tot) in per_device_totals(&est_pro) {
            assert!(tot <= 192 << 30);
        }
        let rep = deepseek_v4_format_report(&pro, 1, 4096, WeightQuantFormat::MxFp4, &est_pro);
        assert!(rep.contains("CSA single-KV cache") && rep.contains("mHC x4"));

        // DeepSeek-V4 Flash fits on 2x 192 GiB in MXFP4
        let split_fl = deepseek_v4_auto_split(&flash, 1, 4096, &[192 << 30; 2], WeightQuantFormat::MxFp4).unwrap();
        assert_eq!(split_fl.iter().sum::<usize>(), flash.num_hidden_layers);
    }

    #[test]
    fn gemma_presets_and_vram_planning_are_sane() {
        for name in ["gemma-2-9b", "gemma-3-27b", "gemma-4-e2b", "gemma-4-26b-a4b", "gemma-4-31b"] {
            let cfg = GemmaConfig::preset(name).unwrap_or_else(|| panic!("missing gemma preset {name}"));
            let w_nf4 = gemma_total_weight_bytes(&cfg, WeightQuantFormat::Nf4);
            let w_mx = gemma_total_weight_bytes(&cfg, WeightQuantFormat::MxFp4);
            assert!(w_mx < w_nf4, "{name}: MXFP4 must be smaller than NF4");
        }
        let g26 = GemmaConfig::preset("gemma-4-26b-a4b").unwrap();
        let split = gemma_auto_split(&g26, 1, 4096, &[32 << 30], WeightQuantFormat::MxFp4).unwrap();
        assert_eq!(split, vec![g26.num_hidden_layers]);
        let est = gemma_estimate(&g26, 1, 4096, &[0], &split, WeightQuantFormat::MxFp4).unwrap();
        assert!(per_device_totals(&est)[0].1 <= 32 << 30, "Gemma-4 26B-A4B MXFP4 should fit on 1x 32 GiB GPU");
        let rep = gemma_format_report(&g26, 1, 4096, WeightQuantFormat::MxFp4, &est);
        assert!(rep.contains("MoE 128x704 (top-8)"));

        let e2b = GemmaConfig::preset("gemma-4-e2b").unwrap();
        let split_e = gemma_auto_split(&e2b, 1, 4096, &[16 << 30], WeightQuantFormat::Nf4).unwrap();
        assert_eq!(split_e, vec![e2b.num_hidden_layers]);
        let est_e = gemma_estimate(&e2b, 1, 4096, &[0], &split_e, WeightQuantFormat::Nf4).unwrap();
        let rep_e = gemma_format_report(&e2b, 1, 4096, WeightQuantFormat::Nf4, &est_e);
        assert!(rep_e.contains("PLE 256") && rep_e.contains("20 shared-KV layers"));
    }
}
