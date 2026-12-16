//! Deliberately naive, independent f64 reference for Qwen3-MoE (forward + reverse-mode autodiff).
//!
//! Written from the transformers semantics with scalar loops and a tiny scalar tape — no shared code with
//! [`crate::model`] beyond reading weights. Used by tests to cross-check the optimized f32 CPU path
//! (logits, hidden states, loss, LoRA grads, dX). Only suitable for tiny models.

use crate::config::Qwen3MoeConfig;
use crate::lora::LoraSet;
use crate::weights::{FfnWeights, Linear, Qwen3MoeWeights};

/// Variable handle on the tape.
#[derive(Clone, Copy, Debug)]
pub struct V(u32);

/// Scalar reverse-mode tape. Frozen weights are plain f64 constants (not recorded).
#[derive(Default)]
pub struct Tape {
    val: Vec<f64>,
    start: Vec<usize>,
    edges: Vec<(u32, f64)>,
}

impl Tape {
    pub fn new() -> Self {
        Self { val: Vec::new(), start: vec![0], edges: Vec::new() }
    }
    pub fn val(&self, v: V) -> f64 {
        self.val[v.0 as usize]
    }
    fn push(&mut self, value: f64) -> V {
        self.val.push(value);
        self.start.push(self.edges.len());
        V((self.val.len() - 1) as u32)
    }
    pub fn leaf(&mut self, value: f64) -> V {
        self.push(value)
    }
    fn node(&mut self, value: f64, e: &[(V, f64)]) -> V {
        for &(v, d) in e {
            self.edges.push((v.0, d));
        }
        self.push(value)
    }
    pub fn add(&mut self, a: V, b: V) -> V {
        let x = self.val(a) + self.val(b);
        self.node(x, &[(a, 1.0), (b, 1.0)])
    }
    pub fn sub(&mut self, a: V, b: V) -> V {
        let x = self.val(a) - self.val(b);
        self.node(x, &[(a, 1.0), (b, -1.0)])
    }
    pub fn mul(&mut self, a: V, b: V) -> V {
        let (x, y) = (self.val(a), self.val(b));
        self.node(x * y, &[(a, y), (b, x)])
    }
    pub fn scale(&mut self, a: V, c: f64) -> V {
        let x = self.val(a) * c;
        self.node(x, &[(a, c)])
    }
    pub fn add_const(&mut self, a: V, c: f64) -> V {
        let x = self.val(a) + c;
        self.node(x, &[(a, 1.0)])
    }
    pub fn exp(&mut self, a: V) -> V {
        let x = self.val(a).exp();
        self.node(x, &[(a, x)])
    }
    pub fn ln(&mut self, a: V) -> V {
        let x = self.val(a);
        self.node(x.ln(), &[(a, 1.0 / x)])
    }
    pub fn recip(&mut self, a: V) -> V {
        let x = self.val(a);
        self.node(1.0 / x, &[(a, -1.0 / (x * x))])
    }
    pub fn rsqrt(&mut self, a: V) -> V {
        let x = self.val(a);
        let r = 1.0 / x.sqrt();
        self.node(r, &[(a, -0.5 * r / x)])
    }
    pub fn sigmoid(&mut self, a: V) -> V {
        let s = 1.0 / (1.0 + (-self.val(a)).exp());
        self.node(s, &[(a, s * (1.0 - s))])
    }
    pub fn sum(&mut self, xs: &[V]) -> V {
        let x = xs.iter().map(|&v| self.val(v)).sum();
        let e: Vec<(V, f64)> = xs.iter().map(|&v| (v, 1.0)).collect();
        self.node(x, &e)
    }
    /// `sum_i xs[i] * w[i]` with constant `w`.
    pub fn dot_const(&mut self, xs: &[V], w: &[f64]) -> V {
        let x = xs.iter().zip(w).map(|(&v, &c)| self.val(v) * c).sum();
        let e: Vec<(V, f64)> = xs.iter().zip(w).map(|(&v, &c)| (v, c)).collect();
        self.node(x, &e)
    }
    /// `sum_i xs[i] * ys[i]`.
    pub fn dot(&mut self, xs: &[V], ys: &[V]) -> V {
        let x = xs.iter().zip(ys).map(|(&a, &b)| self.val(a) * self.val(b)).sum();
        let mut e = Vec::with_capacity(xs.len() * 2);
        for (&a, &b) in xs.iter().zip(ys) {
            e.push((a, self.val(b)));
            e.push((b, self.val(a)));
        }
        self.node(x, &e)
    }
    /// Gradient of `out` w.r.t. every node.
    pub fn backward(&self, out: V) -> Vec<f64> {
        let mut g = vec![0.0f64; self.val.len()];
        g[out.0 as usize] = 1.0;
        for i in (0..=out.0 as usize).rev() {
            let gi = g[i];
            if gi == 0.0 {
                continue;
            }
            for &(j, d) in &self.edges[self.start[i]..self.start[i + 1]] {
                g[j as usize] += gi * d;
            }
        }
        g
    }
    pub fn len(&self) -> usize {
        self.val.len()
    }
    pub fn is_empty(&self) -> bool {
        self.val.is_empty()
    }
}

fn wf64(l: &Linear) -> Vec<f64> {
    l.to_f32().into_iter().map(|x| x as f64).collect()
}

/// LoRA leaves for one adapter.
struct LoraVars {
    a: Vec<V>,
    b: Vec<V>,
    r: usize,
}

/// Result of a reference run.
pub struct RefOut {
    pub logits: Vec<f64>,
    pub hidden: Vec<Vec<f64>>,
    pub loss: f64,
    /// Same structure as the input adapters, gradients in f64 (cast to f32).
    pub grads: Option<LoraSet>,
    pub d_embeds: Vec<f64>,
    /// Smallest gap (in probability) between the k-th and (k+1)-th expert over all routed tokens.
    pub min_router_margin: f64,
}

/// Naive reference model holding f64 copies of the (dequantized) frozen weights.
pub struct RefModel<'a> {
    pub w: &'a Qwen3MoeWeights,
}

impl<'a> RefModel<'a> {
    pub fn new(w: &'a Qwen3MoeWeights) -> Self {
        Self { w }
    }

    fn cfg(&self) -> &Qwen3MoeConfig {
        &self.w.config
    }

    fn linear(t: &mut Tape, x: &[V], n: usize, l: &Linear, lora: Option<(&LoraVars, f64)>) -> Vec<V> {
        let w = wf64(l);
        let (o, k) = (l.out_dim, l.in_dim);
        let mut y = Vec::with_capacity(n * o);
        for i in 0..n {
            let xr = &x[i * k..(i + 1) * k];
            let u: Vec<V> = match lora {
                Some((lv, _)) => (0..lv.r).map(|r| t.dot(xr, &lv.a[r * k..(r + 1) * k])).collect(),
                None => vec![],
            };
            for j in 0..o {
                let mut yj = t.dot_const(xr, &w[j * k..(j + 1) * k]);
                if let Some(b) = &l.bias {
                    yj = t.add_const(yj, b[j] as f64);
                }
                if let Some((lv, s)) = lora {
                    let d = t.dot(&u, &lv.b[j * lv.r..(j + 1) * lv.r]);
                    let d = t.scale(d, s);
                    yj = t.add(yj, d);
                }
                y.push(yj);
            }
        }
        y
    }

    fn rmsnorm(t: &mut Tape, x: &[V], w: &[f32], eps: f64) -> Vec<V> {
        let d = x.len();
        let ss = t.dot(x, x);
        let ms = t.scale(ss, 1.0 / d as f64);
        let ms = t.add_const(ms, eps);
        let inv = t.rsqrt(ms);
        (0..d)
            .map(|i| {
                let y = t.mul(x[i], inv);
                t.scale(y, w[i] as f64)
            })
            .collect()
    }

    fn softmax(t: &mut Tape, s: &[V]) -> Vec<V> {
        let m = s.iter().map(|&v| t.val(v)).fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<V> = s.iter().map(|&v| {
            let z = t.add_const(v, -m);
            t.exp(z)
        }).collect();
        let sum = t.sum(&e);
        let inv = t.recip(sum);
        e.iter().map(|&v| t.mul(v, inv)).collect()
    }

    fn swiglu(t: &mut Tape, x: &[V], n: usize, gate: &Linear, up: &Linear, down: &Linear, lv: [Option<(&LoraVars, f64)>; 3]) -> Vec<V> {
        let g = Self::linear(t, x, n, gate, lv[0]);
        let u = Self::linear(t, x, n, up, lv[1]);
        let a: Vec<V> = g.iter().zip(&u).map(|(&gg, &uu)| {
            let s = t.sigmoid(gg);
            let si = t.mul(gg, s);
            t.mul(si, uu)
        }).collect();
        Self::linear(t, &a, n, down, lv[2])
    }

    /// Run forward (and backward through the tape if `targets` is given).
    /// `tokens`: `[batch*seq]`, `targets`: shifted labels with -100 = ignore.
    pub fn run(&self, tokens: &[u32], batch: usize, seq: usize, lora: Option<&LoraSet>, targets: Option<&[i32]>, want_hidden: bool) -> RefOut {
        let c = self.cfg().clone();
        let (h, nh, nkv, hd) = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let n = batch * seq;
        let eps = c.rms_norm_eps as f64;
        let mut t = Tape::new();
        // embeddings as leaves
        let emb = wf64(&self.w.embed);
        let x0: Vec<V> = tokens.iter().flat_map(|&tk| (0..h).map(|j| emb[tk as usize * h + j]).collect::<Vec<_>>()).map(|v| t.leaf(v)).collect();
        // LoRA leaves (module order of LoraSet::for_each)
        let mut lvars: Vec<(String, LoraVars)> = Vec::new();
        if let Some(l) = lora {
            l.for_each(|name, a| {
                let av = a.a.iter().map(|&x| t.leaf(x as f64)).collect();
                let bv = a.b.iter().map(|&x| t.leaf(x as f64)).collect();
                lvars.push((name, LoraVars { a: av, b: bv, r: a.r }));
            });
        }
        let s = lora.map_or(0.0, |l| l.config.scale() as f64);
        let find = |name: String| -> Option<(&LoraVars, f64)> { lvars.iter().find(|(n, _)| *n == name).map(|(_, v)| (v, s)) };
        let mut hidden = Vec::new();
        let mut x = x0.clone();
        if want_hidden {
            hidden.push(x.iter().map(|&v| t.val(v)).collect());
        }
        let mut min_margin = f64::INFINITY;
        for (li, lw) in self.w.layers.iter().enumerate() {
            let p = format!("model.layers.{li}");
            let mut h1 = Vec::with_capacity(n * h);
            for i in 0..n {
                h1.extend(Self::rmsnorm(&mut t, &x[i * h..(i + 1) * h], &lw.input_layernorm, eps));
            }
            let a = &lw.attn;
            let q = Self::linear(&mut t, &h1, n, &a.q_proj, find(format!("{p}.self_attn.q_proj")));
            let k = Self::linear(&mut t, &h1, n, &a.k_proj, find(format!("{p}.self_attn.k_proj")));
            let v = Self::linear(&mut t, &h1, n, &a.v_proj, find(format!("{p}.self_attn.v_proj")));
            // per-head norm then RoPE (rotate-half), computed independently in f64
            let inv_freqs = c.rope_inv_freq_f64();
            let rope = |t: &mut Tape, xh: Vec<V>, pos: usize| -> Vec<V> {
                let half = hd / 2;
                let mut out = xh.clone();
                for i in 0..half {
                    let inv = inv_freqs[i];
                    let ang = pos as f64 * inv;
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let a1 = t.scale(xh[i], cs);
                    let b1 = t.scale(xh[i + half], -sn);
                    out[i] = t.add(a1, b1);
                    let a2 = t.scale(xh[i + half], cs);
                    let b2 = t.scale(xh[i], sn);
                    out[i + half] = t.add(a2, b2);
                }
                out
            };
            let mut qh = vec![vec![]; n * nh];
            let mut kh = vec![vec![]; n * nkv];
            for row in 0..n {
                let pos = row % seq;
                for hh in 0..nh {
                    let base = row * nh * hd + hh * hd;
                    let nv = match &a.q_norm {
                        Some(qn) => Self::rmsnorm(&mut t, &q[base..base + hd], qn, eps),
                        None => q[base..base + hd].to_vec(),
                    };
                    qh[row * nh + hh] = rope(&mut t, nv, pos);
                }
                for hh in 0..nkv {
                    let base = row * nkv * hd + hh * hd;
                    let nv = match &a.k_norm {
                        Some(kn) => Self::rmsnorm(&mut t, &k[base..base + hd], kn, eps),
                        None => k[base..base + hd].to_vec(),
                    };
                    kh[row * nkv + hh] = rope(&mut t, nv, pos);
                }
            }
            let mut attn = vec![V(0); n * nh * hd];
            let scl = c.attn_scale_f64();
            for b in 0..batch {
                for hh in 0..nh {
                    let g = hh / (nh / nkv);
                    for i in 0..seq {
                        let qi = qh[(b * seq + i) * nh + hh].clone();
                        let sc: Vec<V> = (0..=i).map(|j| {
                            let d = t.dot(&qi, &kh[(b * seq + j) * nkv + g]);
                            t.scale(d, scl)
                        }).collect();
                        let pr = Self::softmax(&mut t, &sc);
                        for dd in 0..hd {
                            let vs: Vec<V> = (0..=i).map(|j| v[(b * seq + j) * nkv * hd + g * hd + dd]).collect();
                            attn[(b * seq + i) * nh * hd + hh * hd + dd] = t.dot(&pr, &vs);
                        }
                    }
                }
            }
            let o = Self::linear(&mut t, &attn, n, &a.o_proj, find(format!("{p}.self_attn.o_proj")));
            let x_mid: Vec<V> = x.iter().zip(&o).map(|(&a, &b)| t.add(a, b)).collect();
            let mut h2 = Vec::with_capacity(n * h);
            for i in 0..n {
                h2.extend(Self::rmsnorm(&mut t, &x_mid[i * h..(i + 1) * h], &lw.post_attention_layernorm, eps));
            }
            let f: Vec<V> = match &lw.ffn {
                FfnWeights::Dense(m) => Self::swiglu(&mut t, &h2, n, &m.gate_proj, &m.up_proj, &m.down_proj, [
                    find(format!("{p}.mlp.gate_proj")),
                    find(format!("{p}.mlp.up_proj")),
                    find(format!("{p}.mlp.down_proj")),
                ]),
                FfnWeights::Moe(m) => {
                    let ne = c.num_experts;
                    let kk = c.num_experts_per_tok;
                    let mut out: Vec<V> = Vec::with_capacity(n * h);
                    for i in 0..n {
                        let xr = &h2[i * h..(i + 1) * h];
                        let logits = Self::linear(&mut t, xr, 1, &m.router, None);
                        let probs = Self::softmax(&mut t, &logits);
                        let mut idx: Vec<usize> = (0..ne).collect();
                        idx.sort_by(|&a, &b| t.val(probs[b]).partial_cmp(&t.val(probs[a])).unwrap().then(a.cmp(&b)));
                        if kk < ne {
                            min_margin = min_margin.min(t.val(probs[idx[kk - 1]]) - t.val(probs[idx[kk]]));
                        }
                        let sel = &idx[..kk];
                        let selp: Vec<V> = sel.iter().map(|&e| probs[e]).collect();
                        let wts: Vec<V> = if c.norm_topk_prob {
                            let sm = t.sum(&selp);
                            let inv = t.recip(sm);
                            selp.iter().map(|&pv| t.mul(pv, inv)).collect()
                        } else {
                            selp.clone()
                        };
                        let mut acc: Vec<Option<V>> = vec![None; h];
                        for (j, &e) in sel.iter().enumerate() {
                            let ex = &m.experts[e];
                            let y = Self::swiglu(&mut t, xr, 1, &ex.gate_proj, &ex.up_proj, &ex.down_proj, [
                                find(format!("{p}.mlp.experts.{e}.gate_proj")),
                                find(format!("{p}.mlp.experts.{e}.up_proj")),
                                find(format!("{p}.mlp.experts.{e}.down_proj")),
                            ]);
                            for d in 0..h {
                                let wy = t.mul(y[d], wts[j]);
                                acc[d] = Some(match acc[d] {
                                    None => wy,
                                    Some(prev) => t.add(prev, wy),
                                });
                            }
                        }
                        out.extend(acc.into_iter().map(|v| v.unwrap()));
                    }
                    out
                }
            };
            x = x_mid.iter().zip(&f).map(|(&a, &b)| t.add(a, b)).collect();
            if want_hidden {
                hidden.push(x.iter().map(|&v| t.val(v)).collect());
            }
        }
        let mut hn = Vec::with_capacity(n * h);
        for i in 0..n {
            hn.extend(Self::rmsnorm(&mut t, &x[i * h..(i + 1) * h], &self.w.norm, eps));
        }
        let logits = Self::linear(&mut t, &hn, n, self.w.lm_head(), None);
        let logits_val: Vec<f64> = logits.iter().map(|&v| t.val(v)).collect();
        let (mut loss, mut grads, mut d_embeds) = (f64::NAN, None, Vec::new());
        if let Some(tg) = targets {
            let vsz = c.vocab_size;
            let mut terms = Vec::new();
            for i in 0..n {
                if tg[i] < 0 {
                    continue;
                }
                let row = &logits[i * vsz..(i + 1) * vsz];
                let m = row.iter().map(|&v| t.val(v)).fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<V> = row.iter().map(|&v| {
                    let z = t.add_const(v, -m);
                    t.exp(z)
                }).collect();
                let s = t.sum(&e);
                let lse = t.ln(s);
                let lse = t.add_const(lse, m);
                terms.push(t.sub(lse, row[tg[i] as usize]));
            }
            let tot = t.sum(&terms);
            let l = t.scale(tot, 1.0 / terms.len().max(1) as f64);
            loss = t.val(l);
            let g = t.backward(l);
            d_embeds = x0.iter().map(|v| g[v.0 as usize]).collect();
            if let Some(ls) = lora {
                let mut gs = ls.zeros_like();
                let mut i = 0;
                gs.for_each_mut(|_, a| {
                    let lv = &lvars[i].1;
                    for (d, v) in a.a.iter_mut().zip(&lv.a) {
                        *d = g[v.0 as usize] as f32;
                    }
                    for (d, v) in a.b.iter_mut().zip(&lv.b) {
                        *d = g[v.0 as usize] as f32;
                    }
                    i += 1;
                });
                grads = Some(gs);
            }
        }
        RefOut { logits: logits_val, hidden, loss, grads, d_embeds, min_router_margin: min_margin }
    }
}
