//! CPU reference Qwen3-MoE: forward (logits + optional per-layer hidden states), loss, backward producing
//! LoRA gradients and dX through the frozen weights, and KV-cache incremental generation.
//!
//! Semantics mirror `transformers` `modeling_qwen3_moe.py` (see docs/moe_qlora_design.md):
//! pre-norm residual blocks; q/k per-head RMSNorm *before* RoPE (rotate-half); GQA causal softmax attention
//! with scale `head_dim^-0.5`; MoE router = `softmax(x Wr^T)` over **all** experts in f32, top-k on the
//! probabilities, renormalized when `norm_topk_prob`; expert output weighted by the routing weight.
//! All activations are f32; matmuls go through `helium_kernels::sgemm` with weights dequantized in chunks.

use crate::config::Qwen3MoeConfig;
use crate::lora::{LoraAdapter, LoraLayer, LoraSet};
use crate::weights::{FfnWeights, LayerWeights, Linear, MlpWeights, MoeWeights, Qwen3MoeWeights};
use helium_kernels::sgemm;

// ----------------------------------------------------------------------------------------------- utils

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// RMSNorm over rows: `out = w * x / sqrt(mean(x^2) + eps)`; records `inv_rms` per row.
pub fn rmsnorm_rows(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32, out: &mut [f32], inv: &mut [f32]) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let ms = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dim as f64;
        let iv = (1.0 / (ms + eps as f64).sqrt()) as f32;
        inv[r] = iv;
        for (o, (&v, &g)) in out[r * dim..(r + 1) * dim].iter_mut().zip(xr.iter().zip(w)) {
            *o = g * (v * iv);
        }
    }
}

/// RMSNorm backward (frozen weight): `dx += d/dx` given upstream `dy`.
pub fn rmsnorm_rows_bwd(x: &[f32], w: &[f32], inv: &[f32], dy: &[f32], rows: usize, dim: usize, dx: &mut [f32]) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let iv = inv[r];
        let mut dot = 0.0f64;
        for i in 0..dim {
            dot += (dyr[i] * w[i]) as f64 * xr[i] as f64;
        }
        let c = (dot / dim as f64) as f32 * iv * iv * iv;
        for i in 0..dim {
            dx[r * dim + i] += dyr[i] * w[i] * iv - xr[i] * c;
        }
    }
}

/// RoPE inverse frequencies exactly as transformers computes them (f32).
/// Supports default, linear, Llama-3.1+, and YaRN RoPE scaling.
pub fn rope_inv_freq(cfg: &Qwen3MoeConfig) -> Vec<f32> {
    if matches!(cfg.rope_scaling, crate::config::RopeScaling::Default) {
        let d = cfg.head_dim;
        let base = cfg.rope_theta as f32;
        (0..d / 2).map(|i| 1.0 / base.powf((2 * i) as f32 / d as f32)).collect()
    } else {
        cfg.rope_inv_freq_f64().into_iter().map(|v| v as f32).collect()
    }
}

/// cos/sin for one position: `[head_dim/2]` each (the full table duplicates them, rotate-half convention).
fn rope_cs(inv: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (i, &f) in inv.iter().enumerate() {
        let a = (pos as f32) * f;
        cos[i] = (a as f64).cos() as f32;
        sin[i] = (a as f64).sin() as f32;
    }
}

/// Apply rotate-half RoPE in place to one head vector.
#[inline]
pub fn rope_apply(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let h = x.len() / 2;
    for i in 0..h {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + h] = b * cos[i] + a * sin[i];
    }
}

/// Transpose of [`rope_apply`] (gradient).
#[inline]
pub fn rope_apply_bwd(dx: &mut [f32], cos: &[f32], sin: &[f32]) {
    let h = dx.len() / 2;
    for i in 0..h {
        let (a, b) = (dx[i], dx[i + h]);
        dx[i] = a * cos[i] + b * sin[i];
        dx[i + h] = b * cos[i] - a * sin[i];
    }
}

/// Router: softmax over all experts (f32), top-k by probability (ties → lower expert index),
/// optional renormalization. Returns (probs `[n, E]`, selected `[n, k]`, weights `[n, k]`).
pub fn route(logits: &[f32], n: usize, e: usize, k: usize, norm_topk: bool) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
    let mut probs = vec![0.0f32; n * e];
    let mut sel = vec![0usize; n * k];
    let mut wts = vec![0.0f32; n * k];
    let mut order: Vec<usize> = Vec::with_capacity(e);
    for t in 0..n {
        let l = &logits[t * e..(t + 1) * e];
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p = &mut probs[t * e..(t + 1) * e];
        let mut s = 0.0f32;
        for i in 0..e {
            p[i] = (l[i] - m).exp();
            s += p[i];
        }
        for v in p.iter_mut() {
            *v /= s;
        }
        order.clear();
        order.extend(0..e);
        order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let mut sum = 0.0f32;
        for j in 0..k {
            sel[t * k + j] = order[j];
            wts[t * k + j] = p[order[j]];
            sum += p[order[j]];
        }
        if norm_topk {
            for j in 0..k {
                wts[t * k + j] /= sum;
            }
        }
    }
    (probs, sel, wts)
}

/// Mean token cross-entropy over targets != `ignore_index`; returns (loss, dlogits). If no valid target,
/// loss = 0 and dlogits = 0.
pub fn cross_entropy(logits: &[f32], targets: &[i32], vocab: usize, ignore_index: i32) -> (f32, Vec<f32>) {
    let n = targets.len();
    assert_eq!(logits.len(), n * vocab);
    let valid = targets.iter().filter(|&&t| t != ignore_index).count();
    let mut d = vec![0.0f32; n * vocab];
    if valid == 0 {
        return (0.0, d);
    }
    let mut loss = 0.0f64;
    let inv = 1.0 / valid as f32;
    for i in 0..n {
        let t = targets[i];
        if t == ignore_index {
            continue;
        }
        assert!((t as usize) < vocab && t >= 0, "target {t} out of range");
        let l = &logits[i * vocab..(i + 1) * vocab];
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s: f64 = l.iter().map(|&v| ((v - m) as f64).exp()).sum();
        let lse = m as f64 + s.ln();
        loss += lse - l[t as usize] as f64;
        for j in 0..vocab {
            d[i * vocab + j] = (((l[j] as f64 - lse).exp()) as f32) * inv;
        }
        d[i * vocab + t as usize] -= inv;
    }
    ((loss / valid as f64) as f32, d)
}

// ------------------------------------------------------------------------------------ LoRA linears

#[derive(Clone, Copy)]
struct Lin<'a> {
    lin: &'a Linear,
    lora: Option<&'a LoraAdapter>,
    scale: f32,
}

impl<'a> Lin<'a> {
    fn fwd(&self, x: &[f32], n: usize) -> Vec<f32> {
        let o = self.lin.out_dim;
        let mut y = vec![0.0f32; n * o];
        self.lin.forward(x, n, &mut y);
        if let (Some(a), true) = (self.lora, n > 0) {
            let mut u = vec![0.0f32; n * a.r];
            sgemm(false, true, n, a.r, a.in_dim, 1.0, x, &a.a, 0.0, &mut u);
            sgemm(false, true, n, o, a.r, self.scale, &u, &a.b, 1.0, &mut y);
        }
        y
    }

    /// `dx += dy * d(y)/dx`; accumulates LoRA grads into `g` when given.
    fn bwd(&self, x: &[f32], dy: &[f32], n: usize, dx: &mut [f32], g: Option<&mut LoraAdapter>) {
        self.lin.backward_dx(dy, n, dx);
        if let (Some(a), true) = (self.lora, n > 0) {
            let (r, o, k) = (a.r, a.out_dim, a.in_dim);
            let mut du = vec![0.0f32; n * r];
            sgemm(false, false, n, r, o, self.scale, dy, &a.b, 0.0, &mut du);
            sgemm(false, false, n, k, r, 1.0, &du, &a.a, 1.0, dx);
            if let Some(g) = g {
                let mut u = vec![0.0f32; n * r];
                sgemm(false, true, n, r, k, 1.0, x, &a.a, 0.0, &mut u);
                sgemm(true, false, o, r, n, self.scale, dy, &u, 1.0, &mut g.b);
                sgemm(true, false, r, k, n, 1.0, &du, x, 1.0, &mut g.a);
            }
        }
    }
}

fn gm(o: &mut Option<LoraAdapter>) -> Option<&mut LoraAdapter> {
    o.as_mut()
}

// -------------------------------------------------------------------------------------- caches

struct AttnCache {
    h1: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    q_inv: Vec<f32>,
    k_inv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// `[b, nh, t, t]`
    probs: Vec<f32>,
    attn: Vec<f32>,
}

struct ExpertCache {
    tokens: Vec<usize>,
    slots: Vec<usize>,
    xs: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    act: Vec<f32>,
    y: Vec<f32>,
}

enum FfnCache {
    Dense { g: Vec<f32>, u: Vec<f32>, act: Vec<f32> },
    Moe { probs: Vec<f32>, sel: Vec<usize>, wts: Vec<f32>, experts: Vec<Option<ExpertCache>> },
}

struct LayerCache {
    x_in: Vec<f32>,
    rms1: Vec<f32>,
    attn: AttnCache,
    x_mid: Vec<f32>,
    h2: Vec<f32>,
    rms2: Vec<f32>,
    ffn: FfnCache,
}

/// Per-layer key/value cache for incremental decoding (single sequence). K is stored post-norm, post-RoPE.
#[derive(Clone, Debug)]
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
}

impl KvCache {
    pub fn new(cfg: &Qwen3MoeConfig) -> Self {
        Self { k: vec![Vec::new(); cfg.num_hidden_layers], v: vec![Vec::new(); cfg.num_hidden_layers], len: 0 }
    }
    pub fn clear(&mut self) {
        for x in self.k.iter_mut().chain(self.v.iter_mut()) {
            x.clear();
        }
        self.len = 0;
    }
}

// -------------------------------------------------------------------------------------- the model

/// Borrowed model + optional adapters.
pub struct Qwen3MoeModel<'a> {
    pub w: &'a Qwen3MoeWeights,
    pub lora: Option<&'a LoraSet>,
    /// Test hook: per layer, forced expert selections `[tokens * top_k]` (descending-rank order) replacing the
    /// router's top-k (probabilities / renormalization still computed from the router). Used to compare the
    /// GPU path against the CPU reference without routing discontinuities (bf16 top-k flips).
    pub forced_routing: Option<&'a [Option<Vec<usize>>]>,
    /// Selections of the last MoE forward per layer (always recorded; see [`Self::routing_trace`]).
    trace: std::sync::Mutex<Vec<Option<Vec<usize>>>>,
}

/// Forward results.
#[derive(Clone, Debug)]
pub struct ForwardOut {
    /// `[batch*seq, vocab]`
    pub logits: Vec<f32>,
    /// When requested: `hidden[0]` = embeddings, `hidden[i+1]` = residual stream after layer `i`
    /// (the last one is *before* the final norm). Each `[batch*seq, hidden]`.
    pub hidden: Vec<Vec<f32>>,
}

/// Training step results.
#[derive(Clone, Debug)]
pub struct TrainOut {
    pub loss: f32,
    pub logits: Vec<f32>,
    /// LoRA gradients (same structure as the adapters), if adapters were given.
    pub grads: Option<LoraSet>,
    /// Gradient w.r.t. the input embeddings `[batch*seq, hidden]` (dX through all frozen weights).
    pub d_embeds: Vec<f32>,
}

impl<'a> Qwen3MoeModel<'a> {
    pub fn new(w: &'a Qwen3MoeWeights, lora: Option<&'a LoraSet>) -> Self {
        if let Some(l) = lora {
            assert_eq!(l.layers.len(), w.config.num_hidden_layers, "LoRA layer count mismatch");
        }
        Self { w, lora, forced_routing: None, trace: std::sync::Mutex::new(vec![None; w.config.num_hidden_layers]) }
    }

    /// Force the MoE expert selections per layer (see [`Self::forced_routing`]); `None` entries = dense layers
    /// or natural routing.
    pub fn with_forced_routing(mut self, routing: &'a [Option<Vec<usize>>]) -> Self {
        self.forced_routing = Some(routing);
        self
    }

    /// Expert selections `[tokens * top_k]` per sparse layer from the most recent forward (None: dense layer
    /// or not run yet).
    pub fn routing_trace(&self) -> Vec<Option<Vec<usize>>> {
        self.trace.lock().map(|t| t.clone()).unwrap_or_default()
    }

    fn cfg(&self) -> &Qwen3MoeConfig {
        &self.w.config
    }

    fn scale(&self) -> f32 {
        self.lora.map_or(0.0, |l| l.config.scale())
    }

    fn ll(&self, i: usize) -> Option<&'a LoraLayer> {
        self.lora.map(|l| &l.layers[i])
    }

    /// Embedding lookup (BF16 table → f32).
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let h = self.cfg().hidden_size;
        let mut x = vec![0.0f32; tokens.len() * h];
        for (i, &t) in tokens.iter().enumerate() {
            if t as usize >= self.cfg().vocab_size {
                return Err(format!("token id {t} >= vocab_size {}", self.cfg().vocab_size));
            }
            self.w.embed.rows_f32(t as usize, t as usize + 1, &mut x[i * h..(i + 1) * h]);
        }
        Ok(x)
    }

    // ---------------------------------------------------------------- attention

    #[allow(clippy::too_many_arguments)]
    fn attn_fwd(
        &self,
        li: usize,
        lw: &LayerWeights,
        h1: &[f32],
        b: usize,
        t: usize,
        pos0: usize,
        kv: Option<(&mut Vec<f32>, &mut Vec<f32>)>,
        store: bool,
    ) -> (Vec<f32>, Option<AttnCache>) {
        let c = self.cfg();
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (qd, kd) = (nh * hd, nkv * hd);
        let n = b * t;
        let ll = self.ll(li);
        let s = self.scale();
        let a = &lw.attn;
        let q_raw = Lin { lin: &a.q_proj, lora: ll.and_then(|l| l.q.as_ref()), scale: s }.fwd(h1, n);
        let k_raw = Lin { lin: &a.k_proj, lora: ll.and_then(|l| l.k.as_ref()), scale: s }.fwd(h1, n);
        let v = Lin { lin: &a.v_proj, lora: ll.and_then(|l| l.v.as_ref()), scale: s }.fwd(h1, n);
        let (mut q, q_inv) = match &a.q_norm {
            Some(qn) => {
                let mut q = vec![0.0f32; n * qd];
                let mut q_inv = vec![0.0f32; n * nh];
                rmsnorm_rows(&q_raw, qn, n * nh, hd, c.rms_norm_eps, &mut q, &mut q_inv);
                (q, q_inv)
            }
            None => (q_raw.clone(), Vec::new()),
        };
        let (mut k, k_inv) = match &a.k_norm {
            Some(kn) => {
                let mut k = vec![0.0f32; n * kd];
                let mut k_inv = vec![0.0f32; n * nkv];
                rmsnorm_rows(&k_raw, kn, n * nkv, hd, c.rms_norm_eps, &mut k, &mut k_inv);
                (k, k_inv)
            }
            None => (k_raw.clone(), Vec::new()),
        };
        let inv = rope_inv_freq(c);
        let (mut cs, mut sn) = (vec![0.0f32; hd / 2], vec![0.0f32; hd / 2]);
        for row in 0..n {
            rope_cs(&inv, pos0 + row % t, &mut cs, &mut sn);
            for h in 0..nh {
                rope_apply(&mut q[row * qd + h * hd..row * qd + (h + 1) * hd], &cs, &sn);
            }
            for h in 0..nkv {
                rope_apply(&mut k[row * kd + h * hd..row * kd + (h + 1) * hd], &cs, &sn);
            }
        }
        // keys / values visible to each batch element
        let (past, kall, vall): (usize, Vec<&[f32]>, Vec<&[f32]>);
        if let Some((kc, vc)) = kv {
            assert_eq!(b, 1, "KV cache supports a single sequence");
            past = kc.len() / kd;
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&v);
            let (kc, vc): (&Vec<f32>, &Vec<f32>) = (kc, vc);
            kall = vec![&kc[..]];
            vall = vec![&vc[..]];
        } else {
            past = 0;
            kall = (0..b).map(|bi| &k[bi * t * kd..(bi + 1) * t * kd]).collect();
            vall = (0..b).map(|bi| &v[bi * t * kd..(bi + 1) * t * kd]).collect();
        }
        let lk = past + t;
        let rep = nh / nkv;
        let scl = c.attn_scale();
        let mut attn = vec![0.0f32; n * qd];
        let mut probs = if store { vec![0.0f32; b * nh * t * lk] } else { Vec::new() };
        let mut sc = vec![0.0f32; lk];
        for bi in 0..b {
            for h in 0..nh {
                let g = h / rep;
                for i in 0..t {
                    let qi = &q[(bi * t + i) * qd + h * hd..(bi * t + i) * qd + (h + 1) * hd];
                    let last = past + i; // inclusive
                    let mut m = f32::NEG_INFINITY;
                    for j in 0..=last {
                        let kj = &kall[bi][j * kd + g * hd..j * kd + (g + 1) * hd];
                        let d: f32 = qi.iter().zip(kj).map(|(x, y)| x * y).sum();
                        sc[j] = d * scl;
                        m = m.max(sc[j]);
                    }
                    let mut ssum = 0.0f32;
                    for j in 0..=last {
                        sc[j] = (sc[j] - m).exp();
                        ssum += sc[j];
                    }
                    let out = &mut attn[(bi * t + i) * qd + h * hd..(bi * t + i) * qd + (h + 1) * hd];
                    for j in 0..=last {
                        let p = sc[j] / ssum;
                        if store {
                            probs[((bi * nh + h) * t + i) * lk + j] = p;
                        }
                        let vj = &vall[bi][j * kd + g * hd..j * kd + (g + 1) * hd];
                        for (o, &vv) in out.iter_mut().zip(vj) {
                            *o += p * vv;
                        }
                    }
                }
            }
        }
        let o = Lin { lin: &a.o_proj, lora: ll.and_then(|l| l.o.as_ref()), scale: s }.fwd(&attn, n);
        let cache = if store {
            Some(AttnCache { h1: h1.to_vec(), q_raw, k_raw, q_inv, k_inv, q, k, v, probs, attn })
        } else {
            None
        };
        (o, cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_bwd(&self, li: usize, lw: &LayerWeights, ac: &AttnCache, d_o: &[f32], b: usize, t: usize, dh1: &mut [f32], mut g: Option<&mut LoraLayer>) {
        let c = self.cfg();
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (qd, kd) = (nh * hd, nkv * hd);
        let n = b * t;
        let ll = self.ll(li);
        let s = self.scale();
        let a = &lw.attn;
        let mut dattn = vec![0.0f32; n * qd];
        Lin { lin: &a.o_proj, lora: ll.and_then(|l| l.o.as_ref()), scale: s }.bwd(&ac.attn, d_o, n, &mut dattn, g.as_deref_mut().and_then(|g| gm(&mut g.o)));
        let rep = nh / nkv;
        let scl = c.attn_scale();
        let mut dq = vec![0.0f32; n * qd];
        let mut dk = vec![0.0f32; n * kd];
        let mut dv = vec![0.0f32; n * kd];
        let mut dp = vec![0.0f32; t];
        for bi in 0..b {
            for h in 0..nh {
                let gidx = h / rep;
                for i in 0..t {
                    let row = bi * t + i;
                    let doi = &dattn[row * qd + h * hd..row * qd + (h + 1) * hd];
                    let pr = &ac.probs[((bi * nh + h) * t + i) * t..((bi * nh + h) * t + i) * t + t];
                    let mut dsum = 0.0f32;
                    for j in 0..=i {
                        let col = bi * t + j;
                        let vj = &ac.v[col * kd + gidx * hd..col * kd + (gidx + 1) * hd];
                        dp[j] = doi.iter().zip(vj).map(|(x, y)| x * y).sum();
                        dsum += pr[j] * dp[j];
                        // dV_j += P_ij dO_i
                        for (dvv, &dd) in dv[col * kd + gidx * hd..col * kd + (gidx + 1) * hd].iter_mut().zip(doi) {
                            *dvv += pr[j] * dd;
                        }
                    }
                    for j in 0..=i {
                        let col = bi * t + j;
                        let ds = pr[j] * (dp[j] - dsum) * scl;
                        if ds == 0.0 {
                            continue;
                        }
                        let kj = &ac.k[col * kd + gidx * hd..col * kd + (gidx + 1) * hd];
                        let qi = &ac.q[row * qd + h * hd..row * qd + (h + 1) * hd];
                        for x in 0..hd {
                            dq[row * qd + h * hd + x] += ds * kj[x];
                            dk[col * kd + gidx * hd + x] += ds * qi[x];
                        }
                    }
                }
            }
        }
        // RoPE backward
        let inv = rope_inv_freq(c);
        let (mut cs, mut sn) = (vec![0.0f32; hd / 2], vec![0.0f32; hd / 2]);
        for row in 0..n {
            rope_cs(&inv, row % t, &mut cs, &mut sn);
            for h in 0..nh {
                rope_apply_bwd(&mut dq[row * qd + h * hd..row * qd + (h + 1) * hd], &cs, &sn);
            }
            for h in 0..nkv {
                rope_apply_bwd(&mut dk[row * kd + h * hd..row * kd + (h + 1) * hd], &cs, &sn);
            }
        }
        // head-norm backward (when qk_norm is enabled)
        let dq_raw = match &a.q_norm {
            Some(qn) => {
                let mut out = vec![0.0f32; n * qd];
                rmsnorm_rows_bwd(&ac.q_raw, qn, &ac.q_inv, &dq, n * nh, hd, &mut out);
                out
            }
            None => dq,
        };
        let dk_raw = match &a.k_norm {
            Some(kn) => {
                let mut out = vec![0.0f32; n * kd];
                rmsnorm_rows_bwd(&ac.k_raw, kn, &ac.k_inv, &dk, n * nkv, hd, &mut out);
                out
            }
            None => dk,
        };
        Lin { lin: &a.q_proj, lora: ll.and_then(|l| l.q.as_ref()), scale: s }.bwd(&ac.h1, &dq_raw, n, dh1, g.as_deref_mut().and_then(|g| gm(&mut g.q)));
        Lin { lin: &a.k_proj, lora: ll.and_then(|l| l.k.as_ref()), scale: s }.bwd(&ac.h1, &dk_raw, n, dh1, g.as_deref_mut().and_then(|g| gm(&mut g.k)));
        Lin { lin: &a.v_proj, lora: ll.and_then(|l| l.v.as_ref()), scale: s }.bwd(&ac.h1, &dv, n, dh1, g.as_deref_mut().and_then(|g| gm(&mut g.v)));
    }

    // ---------------------------------------------------------------- MLPs

    fn mlp_lins<'b>(&self, m: &'b MlpWeights, lo: Option<&'b [Option<LoraAdapter>; 3]>) -> [Lin<'b>; 3] {
        let s = self.scale();
        let l = |j: usize| lo.and_then(|x| x[j].as_ref());
        [
            Lin { lin: &m.gate_proj, lora: l(0), scale: s },
            Lin { lin: &m.up_proj, lora: l(1), scale: s },
            Lin { lin: &m.down_proj, lora: l(2), scale: s },
        ]
    }

    fn swiglu_fwd(lins: &[Lin; 3], x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let g = lins[0].fwd(x, n);
        let u = lins[1].fwd(x, n);
        let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let y = lins[2].fwd(&act, n);
        (g, u, act, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu_bwd(lins: &[Lin; 3], x: &[f32], g: &[f32], u: &[f32], act: &[f32], dy: &[f32], n: usize, dx: &mut [f32], grads: Option<&mut [Option<LoraAdapter>; 3]>) {
        let im = lins[0].lin.out_dim;
        let mut dact = vec![0.0f32; n * im];
        let (g0, g1, g2) = match grads {
            Some(gr) => {
                let [a, b, c] = gr;
                (a.as_mut(), b.as_mut(), c.as_mut())
            }
            None => (None, None, None),
        };
        lins[2].bwd(act, dy, n, &mut dact, g2);
        let mut dg = vec![0.0f32; n * im];
        let mut du = vec![0.0f32; n * im];
        for i in 0..n * im {
            let sg = sigmoid(g[i]);
            du[i] = dact[i] * g[i] * sg;
            dg[i] = dact[i] * u[i] * sg * (1.0 + g[i] * (1.0 - sg));
        }
        lins[0].bwd(x, &dg, n, dx, g0);
        lins[1].bwd(x, &du, n, dx, g1);
    }

    fn moe_fwd(&self, li: usize, m: &MoeWeights, x: &[f32], n: usize, store: bool) -> (Vec<f32>, Option<FfnCache>) {
        let c = self.cfg();
        let (h, ne, k) = (c.hidden_size, c.num_experts, c.num_experts_per_tok);
        let mut logits = vec![0.0f32; n * ne];
        m.router.forward(x, n, &mut logits);
        let (probs, mut sel, mut wts) = route(&logits, n, ne, k, c.norm_topk_prob);
        if let Some(f) = self.forced_routing.and_then(|f| f.get(li)).and_then(|x| x.as_ref()) {
            assert_eq!(f.len(), n * k, "forced routing: layer {li} has {} selections, expected {}", f.len(), n * k);
            for t in 0..n {
                let s: f32 = (0..k).map(|j| probs[t * ne + f[t * k + j]]).sum();
                for j in 0..k {
                    let e = f[t * k + j];
                    assert!(e < ne, "forced routing: expert {e} out of range");
                    sel[t * k + j] = e;
                    wts[t * k + j] = if c.norm_topk_prob { probs[t * ne + e] / s } else { probs[t * ne + e] };
                }
            }
        }
        if let Ok(mut tr) = self.trace.lock() {
            if li < tr.len() {
                tr[li] = Some(sel.clone());
            }
        }
        let mut assign: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); ne];
        for t in 0..n {
            for j in 0..k {
                assign[sel[t * k + j]].0.push(t);
                assign[sel[t * k + j]].1.push(j);
            }
        }
        let mut out = vec![0.0f32; n * h];
        let mut ecache: Vec<Option<ExpertCache>> = (0..ne).map(|_| None).collect();
        let ll = self.ll(li);
        for (e, (tokens, slots)) in assign.into_iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let nt = tokens.len();
            let mut xs = vec![0.0f32; nt * h];
            for (r, &t) in tokens.iter().enumerate() {
                xs[r * h..(r + 1) * h].copy_from_slice(&x[t * h..(t + 1) * h]);
            }
            let lo = ll.and_then(|l| l.experts.get(e));
            let lins = self.mlp_lins(&m.experts[e], lo);
            let (g, u, act, y) = Self::swiglu_fwd(&lins, &xs, nt);
            for (r, (&t, &j)) in tokens.iter().zip(&slots).enumerate() {
                let wv = wts[t * k + j];
                for (o, &yy) in out[t * h..(t + 1) * h].iter_mut().zip(&y[r * h..(r + 1) * h]) {
                    *o += wv * yy;
                }
            }
            if store {
                ecache[e] = Some(ExpertCache { tokens, slots, xs, g, u, act, y });
            }
        }
        let cache = if store { Some(FfnCache::Moe { probs, sel, wts, experts: ecache }) } else { None };
        (out, cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_bwd(&self, li: usize, m: &MoeWeights, fc: &FfnCache, _x: &[f32], dout: &[f32], n: usize, dx: &mut [f32], mut g: Option<&mut LoraLayer>) {
        let c = self.cfg();
        let (h, ne, k) = (c.hidden_size, c.num_experts, c.num_experts_per_tok);
        let FfnCache::Moe { probs, sel, wts, experts } = fc else { unreachable!() };
        let ll = self.ll(li);
        let mut dw = vec![0.0f32; n * k];
        for (e, ec) in experts.iter().enumerate() {
            let Some(ec) = ec else { continue };
            let nt = ec.tokens.len();
            let mut dy = vec![0.0f32; nt * h];
            for (r, (&t, &j)) in ec.tokens.iter().zip(&ec.slots).enumerate() {
                let wv = wts[t * k + j];
                let dor = &dout[t * h..(t + 1) * h];
                dw[t * k + j] = dor.iter().zip(&ec.y[r * h..(r + 1) * h]).map(|(a, b)| a * b).sum();
                for (d, &v) in dy[r * h..(r + 1) * h].iter_mut().zip(dor) {
                    *d = wv * v;
                }
            }
            let lo = ll.and_then(|l| l.experts.get(e));
            let lins = self.mlp_lins(&m.experts[e], lo);
            let mut dxs = vec![0.0f32; nt * h];
            let ge = g.as_deref_mut().and_then(|g| g.experts.get_mut(e));
            Self::swiglu_bwd(&lins, &ec.xs, &ec.g, &ec.u, &ec.act, &dy, nt, &mut dxs, ge);
            for (r, &t) in ec.tokens.iter().enumerate() {
                for (d, &v) in dx[t * h..(t + 1) * h].iter_mut().zip(&dxs[r * h..(r + 1) * h]) {
                    *d += v;
                }
            }
        }
        // router backward: weights -> selected probs -> softmax -> logits -> x (router frozen)
        let mut dlogits = vec![0.0f32; n * ne];
        for t in 0..n {
            let p = &probs[t * ne..(t + 1) * ne];
            let mut dp = vec![0.0f32; ne];
            if c.norm_topk_prob {
                let ssum: f32 = (0..k).map(|j| p[sel[t * k + j]]).sum();
                let dot: f32 = (0..k).map(|j| dw[t * k + j] * wts[t * k + j]).sum();
                for j in 0..k {
                    dp[sel[t * k + j]] += (dw[t * k + j] - dot) / ssum;
                }
            } else {
                for j in 0..k {
                    dp[sel[t * k + j]] += dw[t * k + j];
                }
            }
            let dot: f32 = (0..ne).map(|i| dp[i] * p[i]).sum();
            for i in 0..ne {
                dlogits[t * ne + i] = p[i] * (dp[i] - dot);
            }
        }
        m.router.backward_dx(&dlogits, n, dx);
    }

    // ---------------------------------------------------------------- layers

    #[allow(clippy::too_many_arguments)]
    fn layer_fwd(&self, li: usize, x: &[f32], b: usize, t: usize, pos0: usize, kv: Option<(&mut Vec<f32>, &mut Vec<f32>)>, store: bool) -> (Vec<f32>, Option<LayerCache>) {
        let c = self.cfg();
        let h = c.hidden_size;
        let n = b * t;
        let lw = &self.w.layers[li];
        let mut h1 = vec![0.0f32; n * h];
        let mut rms1 = vec![0.0f32; n];
        rmsnorm_rows(x, &lw.input_layernorm, n, h, c.rms_norm_eps, &mut h1, &mut rms1);
        let (o, ac) = self.attn_fwd(li, lw, &h1, b, t, pos0, kv, store);
        let x_mid: Vec<f32> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
        let mut h2 = vec![0.0f32; n * h];
        let mut rms2 = vec![0.0f32; n];
        rmsnorm_rows(&x_mid, &lw.post_attention_layernorm, n, h, c.rms_norm_eps, &mut h2, &mut rms2);
        let (f, fc) = match &lw.ffn {
            FfnWeights::Dense(m) => {
                let lins = self.mlp_lins(m, self.ll(li).map(|l| &l.mlp));
                let (g, u, act, y) = Self::swiglu_fwd(&lins, &h2, n);
                (y, if store { Some(FfnCache::Dense { g, u, act }) } else { None })
            }
            FfnWeights::Moe(m) => self.moe_fwd(li, m, &h2, n, store),
        };
        let out: Vec<f32> = x_mid.iter().zip(&f).map(|(a, b)| a + b).collect();
        let cache = if store {
            Some(LayerCache { x_in: x.to_vec(), rms1, attn: ac.unwrap(), x_mid, h2, rms2, ffn: fc.unwrap() })
        } else {
            None
        };
        (out, cache)
    }

    fn layer_bwd(&self, li: usize, lc: &LayerCache, dout: &[f32], b: usize, t: usize, mut g: Option<&mut LoraLayer>) -> Vec<f32> {
        let c = self.cfg();
        let h = c.hidden_size;
        let n = b * t;
        let lw = &self.w.layers[li];
        let mut dh2 = vec![0.0f32; n * h];
        match (&lw.ffn, &lc.ffn) {
            (FfnWeights::Dense(m), FfnCache::Dense { g: gg, u, act }) => {
                let lins = self.mlp_lins(m, self.ll(li).map(|l| &l.mlp));
                Self::swiglu_bwd(&lins, &lc.h2, gg, u, act, dout, n, &mut dh2, g.as_deref_mut().map(|g| &mut g.mlp));
            }
            (FfnWeights::Moe(m), fc) => self.moe_bwd(li, m, fc, &lc.h2, dout, n, &mut dh2, g.as_deref_mut()),
            _ => unreachable!(),
        }
        let mut dx_mid = dout.to_vec();
        rmsnorm_rows_bwd(&lc.x_mid, &lw.post_attention_layernorm, &lc.rms2, &dh2, n, h, &mut dx_mid);
        let mut dh1 = vec![0.0f32; n * h];
        self.attn_bwd(li, lw, &lc.attn, &dx_mid, b, t, &mut dh1, g);
        let mut dx = dx_mid.clone();
        rmsnorm_rows_bwd(&lc.x_in, &lw.input_layernorm, &lc.rms1, &dh1, n, h, &mut dx);
        dx
    }

    fn head(&self, x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = self.cfg();
        let h = c.hidden_size;
        let mut hn = vec![0.0f32; n * h];
        let mut inv = vec![0.0f32; n];
        rmsnorm_rows(x, &self.w.norm, n, h, c.rms_norm_eps, &mut hn, &mut inv);
        let mut logits = vec![0.0f32; n * c.vocab_size];
        self.w.lm_head().forward(&hn, n, &mut logits);
        (logits, hn, inv)
    }

    // ---------------------------------------------------------------- public API

    /// Full-sequence forward from token ids (`tokens.len() == batch*seq`, row-major `[batch, seq]`).
    pub fn forward(&self, tokens: &[u32], batch: usize, seq: usize, want_hidden: bool) -> Result<ForwardOut, String> {
        if tokens.len() != batch * seq {
            return Err("forward: tokens.len() != batch*seq".into());
        }
        let x0 = self.embed(tokens)?;
        Ok(self.forward_embeds(&x0, batch, seq, want_hidden))
    }

    /// Full-sequence forward from input embeddings `[batch*seq, hidden]` (positions start at 0).
    pub fn forward_embeds(&self, x0: &[f32], batch: usize, seq: usize, want_hidden: bool) -> ForwardOut {
        let n = batch * seq;
        let mut hidden = Vec::new();
        if want_hidden {
            hidden.push(x0.to_vec());
        }
        let mut x = x0.to_vec();
        for li in 0..self.cfg().num_hidden_layers {
            x = self.layer_fwd(li, &x, batch, seq, 0, None, false).0;
            if want_hidden {
                hidden.push(x.clone());
            }
        }
        let (logits, _, _) = self.head(&x, n);
        ForwardOut { logits, hidden }
    }

    /// Forward + backward with an arbitrary loss on the logits: `loss_fn(logits) -> (loss, dloss/dlogits)`.
    /// Returns LoRA grads (if adapters are attached) and dX w.r.t. the input embeddings.
    pub fn forward_backward_embeds(
        &self,
        x0: &[f32],
        batch: usize,
        seq: usize,
        loss_fn: &mut dyn FnMut(&[f32]) -> (f32, Vec<f32>),
    ) -> TrainOut {
        let c = self.cfg();
        let n = batch * seq;
        let h = c.hidden_size;
        let mut caches = Vec::with_capacity(c.num_hidden_layers);
        let mut x = x0.to_vec();
        for li in 0..c.num_hidden_layers {
            let (y, lc) = self.layer_fwd(li, &x, batch, seq, 0, None, true);
            caches.push(lc.unwrap());
            x = y;
        }
        let (logits, _hn, inv) = self.head(&x, n);
        let (loss, dlogits) = loss_fn(&logits);
        assert_eq!(dlogits.len(), logits.len());
        let mut dhn = vec![0.0f32; n * h];
        self.w.lm_head().backward_dx(&dlogits, n, &mut dhn);
        let mut dx = vec![0.0f32; n * h];
        rmsnorm_rows_bwd(&x, &self.w.norm, &inv, &dhn, n, h, &mut dx);
        let mut grads = self.lora.map(|l| l.zeros_like());
        for li in (0..c.num_hidden_layers).rev() {
            let lc = caches.pop().unwrap();
            let g = grads.as_mut().map(|g| &mut g.layers[li]);
            dx = self.layer_bwd(li, &lc, &dx, batch, seq, g);
        }
        TrainOut { loss, logits, grads, d_embeds: dx }
    }

    /// Next-token cross-entropy training step. `targets[i]` is the label for position `i`
    /// (already shifted; `ignore_index` = -100 positions are skipped); mean over valid targets.
    pub fn lm_loss_and_grads(&self, tokens: &[u32], targets: &[i32], batch: usize, seq: usize) -> Result<TrainOut, String> {
        if tokens.len() != batch * seq || targets.len() != tokens.len() {
            return Err("lm_loss_and_grads: length mismatch".into());
        }
        let x0 = self.embed(tokens)?;
        let v = self.cfg().vocab_size;
        Ok(self.forward_backward_embeds(&x0, batch, seq, &mut |lg| cross_entropy(lg, targets, v, -100)))
    }

    /// Loss only (no backward).
    pub fn lm_loss(&self, tokens: &[u32], targets: &[i32], batch: usize, seq: usize) -> Result<f32, String> {
        let out = self.forward(tokens, batch, seq, false)?;
        Ok(cross_entropy(&out.logits, targets, self.cfg().vocab_size, -100).0)
    }

    /// Incremental forward of `tokens` appended to `cache` (single sequence). Returns logits for every new
    /// token `[tokens.len(), vocab]`.
    pub fn forward_step(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        let mut x = self.embed(tokens)?;
        let pos0 = cache.len;
        for li in 0..self.cfg().num_hidden_layers {
            let (kc, vc) = (&mut cache.k[li], &mut cache.v[li]);
            x = self.layer_fwd(li, &x, 1, t, pos0, Some((kc, vc)), false).0;
        }
        cache.len += t;
        Ok(self.head(&x, t).0)
    }

    /// Autoregressive generation with the KV cache. `sampler.temperature <= 0` = greedy.
    /// Stops after `max_new` tokens or when a token in `stop` is produced (included in output).
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &helium_core::SamplerConfig,
        seed: u64,
        stop: &[u32],
    ) -> Result<Vec<u32>, String> {
        if prompt.is_empty() {
            return Err("generate: empty prompt".into());
        }
        let v = self.cfg().vocab_size;
        let mut cache = KvCache::new(self.cfg());
        let mut rng = helium_core::Rng::new(seed);
        let mut history: Vec<i32> = prompt.iter().map(|&x| x as i32).collect();
        let mut logits = self.forward_step(prompt, &mut cache)?;
        let mut last = logits[(prompt.len() - 1) * v..].to_vec();
        let mut out = Vec::new();
        for _ in 0..max_new {
            let tok = helium_core::sample_token(&last, &history, sampler, &mut rng) as u32;
            out.push(tok);
            history.push(tok as i32);
            if stop.contains(&tok) {
                break;
            }
            logits = self.forward_step(&[tok], &mut cache)?;
            last = logits;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f64, tol: f64) -> bool {
        ((a as f64) - b).abs() <= tol
    }

    #[test]
    fn rope_known_answer() {
        // head_dim 4, theta 10000 -> inv_freq = [1, 0.01]; pos 1; rotate-half pairs (0,2) and (1,3)
        let cfg = Qwen3MoeConfig::from_json_str(&crate::fixture::tiny_config_json(0)).unwrap();
        let mut c4 = cfg.clone();
        c4.head_dim = 4;
        let inv = rope_inv_freq(&c4);
        assert_eq!(inv, vec![1.0, 0.01]);
        let (mut cs, mut sn) = ([0.0f32; 2], [0.0f32; 2]);
        rope_cs(&inv, 1, &mut cs, &mut sn);
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        rope_apply(&mut x, &cs, &sn);
        let (c1, s1, c2, s2) = (1f64.cos(), 1f64.sin(), 0.01f64.cos(), 0.01f64.sin());
        assert!(close(x[0], 1.0 * c1 - 3.0 * s1, 1e-6));
        assert!(close(x[1], 2.0 * c2 - 4.0 * s2, 1e-6));
        assert!(close(x[2], 3.0 * c1 + 1.0 * s1, 1e-6));
        assert!(close(x[3], 4.0 * c2 + 2.0 * s2, 1e-6));
        // backward is the transpose (inverse rotation)
        rope_apply_bwd(&mut x, &cs, &sn);
        for (a, b) in x.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!(close(*a, b, 1e-6));
        }
        // position 0 is identity
        rope_cs(&inv, 0, &mut cs, &mut sn);
        let mut y = [1.0f32, 2.0, 3.0, 4.0];
        rope_apply(&mut y, &cs, &sn);
        assert_eq!(y, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn head_norm_known_answer() {
        // two "heads" of dim 2: [3,4] and [1,1]; weight [1, 2]; eps 0
        let x = [3.0f32, 4.0, 1.0, 1.0];
        let w = [1.0f32, 2.0];
        let mut out = [0.0f32; 4];
        let mut inv = [0.0f32; 2];
        rmsnorm_rows(&x, &w, 2, 2, 0.0, &mut out, &mut inv);
        let r = 1.0 / 12.5f64.sqrt();
        assert!(close(out[0], 3.0 * r, 1e-6) && close(out[1], 8.0 * r, 1e-6));
        assert!(close(out[2], 1.0, 1e-6) && close(out[3], 2.0, 1e-6));
        // gradient check by finite differences
        let dy = [0.3f32, -0.7, 0.2, 0.5];
        let mut dx = [0.0f32; 4];
        rmsnorm_rows_bwd(&x, &w, &inv, &dy, 2, 2, &mut dx);
        for i in 0..4 {
            let f = |d: f32| {
                let mut xx = x;
                xx[i] += d;
                let mut o = [0.0f32; 4];
                let mut iv = [0.0f32; 2];
                rmsnorm_rows(&xx, &w, 2, 2, 0.0, &mut o, &mut iv);
                o.iter().zip(&dy).map(|(a, b)| (a * b) as f64).sum::<f64>()
            };
            let fd = (f(1e-3) - f(-1e-3)) / 2e-3;
            assert!(close(dx[i], fd, 1e-3), "{i} {} {fd}", dx[i]);
        }
    }

    #[test]
    fn router_known_answer() {
        // probs = [1/6, 2/6, 3/6, 0-ish]; top-2 = experts 2,1
        let logits = [0.0f32, 2f32.ln(), 3f32.ln(), -30.0];
        let (p, sel, w) = route(&logits, 1, 4, 2, true);
        assert!(close(p[0], 1.0 / 6.0, 1e-6) && close(p[2], 0.5, 1e-6));
        assert_eq!(sel, vec![2, 1]);
        assert!(close(w[0], 0.6, 1e-6) && close(w[1], 0.4, 1e-6));
        let (_, sel2, w2) = route(&logits, 1, 4, 2, false);
        assert_eq!(sel2, vec![2, 1]);
        assert!(close(w2[0], 0.5, 1e-6) && close(w2[1], 1.0 / 3.0, 1e-6));
        // ties go to the lower expert index
        let (_, sel3, _) = route(&[1.0, 1.0, 1.0, 0.0], 1, 4, 2, true);
        assert_eq!(sel3, vec![0, 1]);
    }

    #[test]
    fn cross_entropy_known_answer() {
        let logits = [0.0f32, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0];
        let (l, d) = cross_entropy(&logits, &[1, -100], 4, -100);
        assert!(close(l, 4f64.ln(), 1e-6));
        assert!(close(d[0], 0.25, 1e-6) && close(d[1], -0.75, 1e-6));
        assert!(d[4..].iter().all(|&x| x == 0.0));
    }
}
