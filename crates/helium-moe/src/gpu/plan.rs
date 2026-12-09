//! Memory estimator and layer partitioner for the GPU trainer. Pure arithmetic (no CUDA), so 30B/235B
//! runs can be planned locally. The byte counts mirror the trainer's allocations exactly (checked by
//! a test against the host backend's allocation accounting); [`RUNTIME_OVERHEAD`] covers the CUDA
//! context, cuBLAS workspaces and allocator rounding.

use crate::config::Qwen3MoeConfig;
use crate::lora::LoraConfig;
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

/// NF4 storage of a `[out, in]` matrix: (code bytes, scale bytes).
pub fn nf4_bytes(out: usize, inp: usize) -> (usize, usize) {
    (out * inp / 2, out * inp / 64 * 4)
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

/// Frozen weight bytes of one decoder layer as stored on the device.
pub fn layer_weight_bytes(cfg: &Qwen3MoeConfig, li: usize) -> usize {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim);
    let nf = |o: usize, i: usize| {
        let (c, s) = nf4_bytes(o, i);
        c + s
    };
    let mut b = 2 * h * 4 + 2 * hd * 4;
    b += nf(cfg.q_dim(), h) + 2 * nf(cfg.kv_dim(), h) + nf(h, cfg.q_dim());
    if cfg.attention_bias {
        b += (cfg.q_dim() + 2 * cfg.kv_dim() + h) * 4;
    }
    if cfg.is_sparse_layer(li) {
        let (e, im) = (cfg.num_experts, cfg.moe_intermediate_size);
        b += e * h * 2 + e * (2 * nf(im, h) + nf(h, im));
    } else {
        let im = cfg.intermediate_size;
        b += 2 * nf(im, h) + nf(h, im);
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

/// Memory per partition for physical `devices[p]` and layer counts `split[p]`.
pub fn estimate(cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, devices: &[usize], split: &[usize]) -> Result<Vec<PartEstimate>, String> {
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
        let weights: usize = r.clone().map(|li| layer_weight_bytes(cfg, li)).sum();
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
/// partition) minimizing the maximum fill ratio. Returns Err if no split fits.
pub fn auto_split(cfg: &Qwen3MoeConfig, lc: &LoraConfig, g: &Geometry, capacities: &[u64]) -> Result<Vec<usize>, String> {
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
        let weights: usize = r.clone().map(|li| layer_weight_bytes(cfg, li)).sum();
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
    let mut s = format!(
        "model: hidden {} layers {} experts {}x{} (top {}) vocab {} | tokens/step {} ({} micro-batches of batch {} x seq {}) lm_chunk {}\n",
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_experts,
        cfg.moe_intermediate_size,
        cfg.num_experts_per_tok,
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
        LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default() }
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
    fn moe_ws_matches_c_layout_small_case() {
        // T=3, k=2, E=5, H=64, I=64 computed by hand from ql_moe_ws_layout.
        let a = |b: usize| (b + 255) & !255;
        let (t, k, e, h, i) = (3usize, 2usize, 5usize, 64usize, 64usize);
        let p = t * k;
        let want = a(t * e * 4) + a(t * e * 4) + a(p * 4) + a(p * 4) + a(e * 4) + a((e + 1) * 4) + a((e + 1) * 4) + a(p * 4) + a(p * 4) + a(p * 4)
            + a(p * 2 * i * 4) + a(p * i * 4) + a(p * h * 4) + a(p * 4) + a(t * e * 4) + a(p * h * 4);
        assert_eq!(moe_ws_bytes(h, i, e, k, t), want);
    }
}
