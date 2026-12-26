//! Batched autoregressive generation on the device (child module of the trainer): paged KV cache per layer on
//! each partition's device, chunked prefill, batched decode with per-sequence retirement, GPU sampling with
//! policy log-probs, and prompt-prefix sharing for GRPO groups (`generate_n`, `KvPageTable::fork`).
//! Kernels: `helium_decode_api.h` (rope_norm_inplace, kv_append, attn_prefill / attn_decode, sample,
//! kv_copy_pages) + the NF4 GEMMs (GEMV path automatically for <= 8 rows) and MoE kernels of training.

use super::*;
use crate::gpu::backend::{AttnBatchDev, KvDev, SampleArgs};
use helium_core::SamplerConfig;
use helium_kernels::decode_gpu::{KvDtype, KvPageTable};
use std::collections::{HashMap, HashSet};

/// Cached KV-cache prefix snapshot stored in host memory.
///
/// Stores the raw paged K/V bytes for every partition and layer (`k_pages[pi][j]` / `v_pages[pi][j]`)
/// together with the token IDs and KV layout metadata (`page_size`, `dtype`, `lora_enabled`, `adam_step`)
/// so incompatible or stale snapshots are never restored.
#[derive(Clone, Debug)]
pub struct KvPrefixSnapshot {
    /// Cached prefix token IDs (`tokens.len() == len`).
    pub tokens: Vec<u32>,
    /// Number of cached prefix tokens.
    pub len: usize,
    /// KV page size at snapshot time.
    pub page_size: usize,
    /// Bytes per KV page per layer (`n_kv_heads * page_size * head_dim * dtype.bytes()`).
    pub page_bytes: usize,
    /// KV cache element dtype at snapshot time.
    pub dtype: KvDtype,
    /// Whether LoRA adapters were enabled when this snapshot was computed.
    pub lora_enabled: bool,
    /// Active LoRA adapter ID (`0` when LoRA is disabled / base model).
    pub adapter_id: u64,
    /// Optimizer step count when this snapshot was computed.
    pub adam_step: u64,
    /// Per-partition, per-layer raw K page bytes: `k_pages[pi][j]` has `n_pages * page_bytes` bytes.
    pub k_pages: Vec<Vec<Vec<u8>>>,
    /// Per-partition, per-layer raw V page bytes: `v_pages[pi][j]` has `n_pages * page_bytes` bytes.
    pub v_pages: Vec<Vec<Vec<u8>>>,
    /// Total host memory occupied by `k_pages` and `v_pages` in bytes.
    pub bytes: usize,
}

/// Observability counters for [`PrefixCache`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub total_prefill_tokens: u64,
    pub entries: usize,
    pub bytes_used: usize,
}

/// Default minimum shared prefix length (in tokens) required to trigger a prefix-cache hit.
pub const DEFAULT_MIN_PREFIX_TOKENS: usize = 16;
/// Default maximum number of cached prefix snapshots.
pub const DEFAULT_PREFIX_CACHE_ENTRIES: usize = 32;

/// Host-side LRU cache of KV-cache prefix snapshots.
///
/// Entries are ordered from least-recently-used (front) to most-recently-used (back).
#[derive(Clone, Debug)]
pub struct PrefixCache {
    entries: Vec<KvPrefixSnapshot>,
    max_entries: usize,
    max_bytes: usize,
    min_prefix_tokens: usize,
    bytes_used: usize,
    pub hits: u64,
    pub misses: u64,
    pub saved_prefill_tokens: u64,
    pub total_prefill_tokens: u64,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

#[allow(dead_code)]
impl PrefixCache {
    /// Create a prefix cache with a host memory budget in MiB and a maximum entry count.
    /// Passing `max_mb == 0` or `max_entries == 0` disables caching.
    pub fn new(max_mb: usize, max_entries: usize) -> Self {
        Self::with_max_bytes(max_mb.saturating_mul(1024 * 1024), max_entries, DEFAULT_MIN_PREFIX_TOKENS)
    }

    /// Create a prefix cache with an exact byte budget, max entry count, and minimum prefix length.
    pub fn with_max_bytes(max_bytes: usize, max_entries: usize, min_prefix_tokens: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes,
            min_prefix_tokens: min_prefix_tokens.max(1),
            bytes_used: 0,
            hits: 0,
            misses: 0,
            saved_prefill_tokens: 0,
            total_prefill_tokens: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0 && self.max_entries > 0
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn min_prefix_tokens(&self) -> usize {
        self.min_prefix_tokens
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            saved_prefill_tokens: self.saved_prefill_tokens,
            total_prefill_tokens: self.total_prefill_tokens,
            entries: self.entries.len(),
            bytes_used: self.bytes_used,
        }
    }

    /// Drop all cached snapshots while keeping configuration and cumulative stats.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes_used = 0;
    }

    /// Find the cached snapshot sharing the longest prefix with `tokens` (at least `min_prefix_tokens`,
    /// and strictly less than `tokens.len()` so at least 1 token is still prefilled to produce fresh logits).
    /// Promotes the matched entry to MRU and updates hit/miss/token counters.
    pub fn longest_prefix_match(&mut self, tokens: &[u32]) -> Option<(&KvPrefixSnapshot, usize)> {
        self.longest_prefix_match_filtered(tokens, |_| true)
    }

    /// Like [`Self::longest_prefix_match`], restricted to snapshots matching the active KV layout and model state.
    pub fn longest_prefix_match_compat(
        &mut self, tokens: &[u32], page_size: usize, dtype: KvDtype, lora_enabled: bool, adapter_id: u64, adam_step: u64,
    ) -> Option<(&KvPrefixSnapshot, usize)> {
        self.longest_prefix_match_filtered(tokens, |s| {
            s.page_size == page_size
                && s.dtype == dtype
                && s.lora_enabled == lora_enabled
                && s.adapter_id == adapter_id
                && s.adam_step == adam_step
        })
    }

    fn longest_prefix_match_filtered<F: Fn(&KvPrefixSnapshot) -> bool>(
        &mut self, tokens: &[u32], pred: F,
    ) -> Option<(&KvPrefixSnapshot, usize)> {
        self.total_prefill_tokens += tokens.len() as u64;
        let max_match = tokens.len().saturating_sub(1);
        if !self.is_enabled() || max_match < self.min_prefix_tokens {
            self.misses += 1;
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, snap) in self.entries.iter().enumerate() {
            if !pred(snap) {
                continue;
            }
            let limit = snap.len.min(snap.tokens.len()).min(max_match);
            if limit < self.min_prefix_tokens {
                continue;
            }
            let common = snap.tokens[..limit].iter().zip(&tokens[..limit]).take_while(|(a, b)| a == b).count();
            if common >= self.min_prefix_tokens && best.is_none_or(|(_, bl)| common > bl) {
                best = Some((idx, common));
            }
        }
        let Some((idx, matched_len)) = best else {
            self.misses += 1;
            return None;
        };
        // Promote matched entry to MRU (back of Vec).
        let entry = self.entries.remove(idx);
        self.entries.push(entry);
        self.hits += 1;
        self.saved_prefill_tokens += matched_len as u64;
        Some((self.entries.last().unwrap(), matched_len))
    }

    /// Insert a snapshot into the LRU cache, evicting oldest entries as needed to stay within
    /// `max_entries` and `max_bytes`.
    pub fn insert(&mut self, snapshot: KvPrefixSnapshot) {
        if !self.is_enabled() || snapshot.len < self.min_prefix_tokens || snapshot.bytes > self.max_bytes {
            return;
        }
        // Replace an identical entry (same tokens + layout + weights + adapter) if already cached.
        if let Some(pos) = self.entries.iter().position(|e| {
            e.tokens == snapshot.tokens
                && e.page_size == snapshot.page_size
                && e.dtype == snapshot.dtype
                && e.lora_enabled == snapshot.lora_enabled
                && e.adapter_id == snapshot.adapter_id
                && e.adam_step == snapshot.adam_step
        }) {
            let old = self.entries.remove(pos);
            self.bytes_used = self.bytes_used.saturating_sub(old.bytes);
        }
        while !self.entries.is_empty() && (self.entries.len() >= self.max_entries || self.bytes_used + snapshot.bytes > self.max_bytes) {
            let evicted = self.entries.remove(0);
            self.bytes_used = self.bytes_used.saturating_sub(evicted.bytes);
        }
        self.bytes_used += snapshot.bytes;
        self.entries.push(snapshot);
    }
}

/// One generated sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct GenOut {
    /// Generated tokens (the stop token, if hit, is included).
    pub tokens: Vec<i32>,
    /// Policy log-prob `log softmax(logits / T)[tok]` of every generated token (raw logits when greedy).
    pub logprobs: Vec<f32>,
    /// True if a stop token ended the sequence (false: `max_new` reached).
    pub finished: bool,
}

/// KV-cache configuration for generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenOptions {
    /// Tokens per KV page (power of two <= 1024).
    pub page_size: usize,
    /// f32 KV cache (exact; default bf16 halves the memory).
    pub kv_f32: bool,
    /// FP8 (E4M3FN) KV cache (1 byte/elem: 2x less VRAM than bf16, 4x less than f32).
    pub kv_fp8: bool,
    /// Pre-size for at least this many concurrent sequences / tokens per sequence (0 = size per request; the
    /// pools are re-allocated when a request does not fit).
    pub max_seqs: usize,
    pub max_len: usize,
}

impl GenOptions {
    pub fn kv_dtype(&self) -> helium_kernels::decode_gpu::KvDtype {
        if self.kv_fp8 {
            helium_kernels::decode_gpu::KvDtype::Fp8
        } else if self.kv_f32 {
            helium_kernels::decode_gpu::KvDtype::F32
        } else {
            helium_kernels::decode_gpu::KvDtype::Bf16
        }
    }
}

impl Default for GenOptions {
    fn default() -> Self {
        Self { page_size: 16, kv_f32: false, kv_fp8: false, max_seqs: 0, max_len: 0 }
    }
}

/// Maximum flash-decoding splits (workspace is sized for it).
const MAX_SPLITS: usize = 16;
/// Repetition-penalty history window (same as the CPU sampler).
const HIST: usize = 128;

pub(super) struct GenPart {
    k: Vec<DPtr>,
    v: Vec<DPtr>,
    /// Per-step metadata block (i32): `[kv_len: S][tokens: S][stream: S][step: S][block table: S * bt_stride]`
    /// (S = max_seqs), uploaded with ONE copy per decode step; `bt` / `kv_len` point into it.
    meta: DPtr,
    bt: DPtr,
    kv_len: DPtr,
    cu_q: DPtr,
    inv_freq: DPtr,
    ws: DPtr,
    ws_bytes: usize,
    pages: DPtr,
}

pub(super) struct GenState {
    opts: GenOptions,
    num_pages: usize,
    max_seqs: usize,
    bt_stride: usize,
    parts: Vec<GenPart>,
    hist: DPtr,
    hist_len: DPtr,
    stream: DPtr,
    step: DPtr,
    tok: DPtr,
    lp: DPtr,
    pub(super) allocs: Vec<DPtr>,
    /// Captured decode-step graphs per partition, keyed by (rows, attention splits, LoRA on).
    graphs: HashMap<GraphKey, Vec<u64>>,
    /// Keys seen once (captured on the second sighting: the first step runs eagerly as a warm-up).
    seen: HashSet<GraphKey>,
    /// Keys whose capture failed (stay eager).
    nograph: HashSet<GraphKey>,
    /// Host staging of the metadata block.
    hmeta: Vec<i32>,
    /// Host-side LRU prefix KV cache (disabled by default; enabled via `set_prefix_cache_mb`).
    prefix_cache: PrefixCache,
}

type GraphKey = (usize, usize, bool, u32);

thread_local! {
    /// Tests: keep the decode batch composition like the graph path does, on any backend.
    static FORCE_LAG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Host-side state of one sequence during a generate call.
struct Seq {
    id: usize,
    stream: i32,
    hist: Vec<i32>,
    out: GenOut,
}

fn sargs(s: &SamplerConfig, seed: u64) -> SampleArgs {
    SampleArgs { temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, min_p: s.min_p, repetition_penalty: s.repetition_penalty, seed }
}

impl<B: Backend> GpuQwen3Moe<B> {
    /// Set the KV-cache options (drops any existing generation state; preserves prefix-cache config/stats).
    pub fn set_gen_options(&mut self, o: GenOptions) -> BResult {
        if !o.page_size.is_power_of_two() || o.page_size > 1024 {
            return Err("page_size must be a power of two <= 1024".into());
        }
        if o.kv_f32 && o.kv_fp8 {
            return Err("cannot enable both kv_f32 and kv_fp8".into());
        }
        let mut prev_cache = self.genst.as_mut().map(|g| {
            let changed = g.opts.page_size != o.page_size || g.opts.kv_dtype() != o.kv_dtype();
            let mut c = std::mem::take(&mut g.prefix_cache);
            if changed {
                c.clear();
            }
            c
        });
        self.free_gen();
        self.genst = Some(GenState {
            opts: o,
            num_pages: 0,
            max_seqs: 0,
            bt_stride: 0,
            parts: Vec::new(),
            hist: 0,
            hist_len: 0,
            stream: 0,
            step: 0,
            tok: 0,
            lp: 0,
            allocs: Vec::new(),
            graphs: HashMap::new(),
            seen: HashSet::new(),
            nograph: HashSet::new(),
            hmeta: Vec::new(),
            prefix_cache: prev_cache.take().unwrap_or_default(),
        });
        Ok(())
    }

    /// Enable (or disable when `max_mb == 0`) the host-side LRU prefix KV cache.
    pub fn set_prefix_cache_mb(&mut self, max_mb: usize) {
        let entries = if max_mb == 0 { 0 } else { DEFAULT_PREFIX_CACHE_ENTRIES };
        self.set_prefix_cache_config(max_mb.saturating_mul(1024 * 1024), entries, DEFAULT_MIN_PREFIX_TOKENS);
    }

    /// Configure the host-side LRU prefix KV cache with exact byte budget, max entries, and minimum prefix tokens.
    pub fn set_prefix_cache_config(&mut self, max_bytes: usize, max_entries: usize, min_prefix_tokens: usize) {
        if self.genst.is_none() {
            let _ = self.set_gen_options(GenOptions::default());
        }
        if let Some(g) = self.genst.as_mut() {
            g.prefix_cache = PrefixCache::with_max_bytes(max_bytes, max_entries, min_prefix_tokens);
        }
    }

    /// Clear all cached prefix snapshots while keeping configuration and stats.
    pub fn clear_prefix_cache(&mut self) {
        if let Some(g) = self.genst.as_mut() {
            g.prefix_cache.clear();
        }
    }

    /// Return `(hits, misses, saved_prefill_tokens, total_prefill_tokens)` for the prefix KV cache.
    pub fn prefix_cache_stats(&self) -> (u64, u64, u64, u64) {
        match &self.genst {
            Some(g) => (
                g.prefix_cache.hits,
                g.prefix_cache.misses,
                g.prefix_cache.saved_prefill_tokens,
                g.prefix_cache.total_prefill_tokens,
            ),
            None => (0, 0, 0, 0),
        }
    }

    fn free_gen(&mut self) {
        if let Some(g) = self.genst.take() {
            for (_, gs) in g.graphs {
                for x in gs {
                    self.be.graph_free(x);
                }
            }
            for p in g.allocs {
                self.be.free(p);
            }
        }
    }

    /// Bytes of the paged KV pools currently allocated (all devices).
    pub fn kv_cache_bytes(&self) -> usize {
        let Some(g) = &self.genst else { return 0 };
        let c = &self.cfg;
        let elt = g.opts.kv_dtype().bytes();
        2 * c.num_hidden_layers * g.num_pages * c.num_key_value_heads * g.opts.page_size * c.head_dim * elt
    }

    /// Make sure the KV pools / buffers can hold `n_seqs` sequences of up to `max_len` tokens.
    fn gen_ensure(&mut self, n_seqs: usize, max_len: usize) -> BResult {
        let opts = self.genst.as_ref().map(|g| g.opts).unwrap_or_default();
        let ps = opts.page_size;
        let want_seqs = n_seqs.max(opts.max_seqs);
        let want_len = max_len.max(opts.max_len);
        let bt_stride = want_len.div_ceil(ps) + 1;
        let pages = want_seqs * bt_stride + want_seqs;
        if let Some(g) = &self.genst {
            if !g.parts.is_empty() && g.max_seqs >= want_seqs && g.bt_stride >= bt_stride && g.num_pages >= pages {
                return Ok(());
            }
        }
        if n_seqs > self.geo.max_tokens() {
            return Err(format!("{n_seqs} sequences exceed the work buffers ({} rows; raise max_batch * max_seq)", self.geo.max_tokens()));
        }
        self.set_gen_options(opts)?;
        let c = self.cfg.clone();
        let (nkv, hd, nh) = (c.num_key_value_heads, c.head_dim, c.num_attention_heads);
        let elt = opts.kv_dtype().bytes();
        let pool = pages * nkv * ps * hd * elt;
        let inv = rope_inv_freq(&c);
        let mut allocs = Vec::new();
        let mut parts = Vec::new();
        let ws_bytes = self.be.attn_ws_bytes(want_seqs, nh, hd, MAX_SPLITS);
        let mut res: BResult = Ok(());
        for p in &self.parts {
            if let Err(e) = self.be.set_device(p.dev) {
                res = Err(e);
                break;
            }
            let mut al = |bytes: usize| -> BResult<DPtr> {
                let x = self.be.alloc(bytes)?;
                allocs.push(x);
                Ok(x)
            };
            let mut mk = || -> BResult<GenPart> {
                let mut k = Vec::new();
                let mut v = Vec::new();
                for _ in p.layers.clone() {
                    k.push(al(pool)?);
                    v.push(al(pool)?);
                }
                let meta = al(want_seqs * (bt_stride + 4) * 4)?;
                Ok(GenPart {
                    k,
                    v,
                    meta,
                    kv_len: meta,
                    bt: meta + (want_seqs * 4 * 4) as u64,
                    cu_q: al((want_seqs + 1) * 4)?,
                    inv_freq: al(hd / 2 * 4)?,
                    ws: al(ws_bytes.max(4))?,
                    ws_bytes,
                    pages: al(2 * want_seqs * 4)?,
                })
            };
            match mk() {
                Ok(gp) => {
                    if let Err(e) = upload(&self.be, gp.inv_freq, &inv) {
                        res = Err(e);
                        break;
                    }
                    parts.push(gp);
                }
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        let mut tail = [0u64; 6];
        if res.is_ok() {
            let lastdev = self.parts.last().unwrap().dev;
            res = (|| {
                self.be.set_device(lastdev)?;
                for (i, t) in tail.iter_mut().enumerate() {
                    let bytes = if i == 0 { want_seqs * HIST * 4 } else { want_seqs * 4 };
                    *t = self.be.alloc(bytes)?;
                    allocs.push(*t);
                }
                Ok(())
            })();
        }
        if let Err(e) = res {
            for a in allocs {
                self.be.free(a);
            }
            return Err(format!("allocating the generation KV cache ({:.2} GiB per layer pair): {e}", 2.0 * pool as f64 / (1u64 << 30) as f64));
        }
        let prev_cache = self.genst.as_mut().map(|g| std::mem::take(&mut g.prefix_cache)).unwrap_or_default();
        self.genst = Some(GenState {
            opts,
            num_pages: pages,
            max_seqs: want_seqs,
            bt_stride,
            parts,
            hist: tail[0],
            hist_len: tail[1],
            stream: tail[2],
            step: tail[3],
            tok: tail[4],
            lp: tail[5],
            allocs,
            graphs: HashMap::new(),
            seen: HashSet::new(),
            nograph: HashSet::new(),
            hmeta: Vec::new(),
            prefix_cache: prev_cache,
        });
        Ok(())
    }

    /// Copy the paged K/V state of sequence `seq_id` (first `tokens.len()` tokens) from device pools to host.
    fn snapshot_prefix(&self, table: &KvPageTable, seq_id: usize, tokens: &[u32]) -> BResult<KvPrefixSnapshot> {
        let g = self.genst.as_ref().ok_or("generation state not initialized")?;
        let len = tokens.len();
        let ps = g.opts.page_size;
        let dtype = g.opts.kv_dtype();
        let n_pages = len.div_ceil(ps);
        let pages = table.pages(seq_id)?;
        if pages.len() < n_pages {
            return Err(format!("snapshot_prefix: seq {seq_id} has {} pages < needed {n_pages}", pages.len()));
        }
        let page_bytes = self.cfg.num_key_value_heads * ps * self.cfg.head_dim * dtype.bytes();
        let mut k_pages = Vec::with_capacity(self.parts.len());
        let mut v_pages = Vec::with_capacity(self.parts.len());
        let mut total_bytes = 0usize;
        for (pi, p) in self.parts.iter().enumerate() {
            self.be.set_device(p.dev)?;
            let gp = &g.parts[pi];
            let mut pk = Vec::with_capacity(gp.k.len());
            let mut pv = Vec::with_capacity(gp.v.len());
            for j in 0..gp.k.len() {
                let mut kb = vec![0u8; n_pages * page_bytes];
                let mut vb = vec![0u8; n_pages * page_bytes];
                for (i, &pg) in pages[..n_pages].iter().enumerate() {
                    let off = (pg as usize * page_bytes) as u64;
                    self.be.d2h(&mut kb[i * page_bytes..(i + 1) * page_bytes], gp.k[j] + off)?;
                    self.be.d2h(&mut vb[i * page_bytes..(i + 1) * page_bytes], gp.v[j] + off)?;
                }
                total_bytes += kb.len() + vb.len();
                pk.push(kb);
                pv.push(vb);
            }
            k_pages.push(pk);
            v_pages.push(pv);
        }
        Ok(KvPrefixSnapshot {
            tokens: tokens.to_vec(),
            len,
            page_size: ps,
            page_bytes,
            dtype,
            lora_enabled: self.lora_enabled,
            adapter_id: self.active_adapter_id(),
            adam_step: self.adam_step,
            k_pages,
            v_pages,
            bytes: total_bytes,
        })
    }

    /// Restore `matched_len` tokens from `snap` into `seq_id`'s freshly grown KV pages across all partitions.
    fn restore_prefix_pages(
        be: &B, parts: &[Part], gparts: &[GenPart], table: &mut KvPageTable, seq_id: usize, snap: &KvPrefixSnapshot, matched_len: usize,
    ) -> BResult {
        table.grow(seq_id, matched_len)?;
        let n_pages = matched_len.div_ceil(snap.page_size);
        let pages = table.pages(seq_id)?;
        let page_bytes = snap.page_bytes;
        for (pi, p) in parts.iter().enumerate() {
            be.set_device(p.dev)?;
            let gp = &gparts[pi];
            for j in 0..gp.k.len() {
                let kb = &snap.k_pages[pi][j];
                let vb = &snap.v_pages[pi][j];
                for (i, &pg) in pages[..n_pages].iter().enumerate() {
                    let off = (pg as usize * page_bytes) as u64;
                    be.h2d(gp.k[j] + off, &kb[i * page_bytes..(i + 1) * page_bytes])?;
                    be.h2d(gp.v[j] + off, &vb[i * page_bytes..(i + 1) * page_bytes])?;
                }
            }
        }
        Ok(())
    }

    fn kv_dev(&self, pi: usize, j: usize) -> KvDev {
        let g = self.genst.as_ref().unwrap();
        let c = &self.cfg;
        KvDev {
            k: g.parts[pi].k[j],
            v: g.parts[pi].v[j],
            block_table: g.parts[pi].bt,
            bt_stride: g.bt_stride,
            page_size: g.opts.page_size,
            n_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            dtype: g.opts.kv_dtype(),
        }
    }

    /// One layer for generation rows: projections, q rope/norm, KV append, paged attention, o_proj + FFN.
    fn gen_layer(&self, pi: usize, j: usize, b: &AttnBatchDev, decode: bool, splits: usize) -> BResult {
        let c = &self.cfg;
        let (be, p) = (&self.be, &self.parts[pi]);
        let (l, w) = (&p.dl[j], &p.w);
        let g = self.genst.as_ref().unwrap();
        let gp = &g.parts[pi];
        let n = b.n_q;
        let (h, nh, hd, eps) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.rms_norm_eps);
        let (qd, kd) = (c.q_dim(), c.kv_dim());
        // Generation keeps no per-layer activations: the residual stream lives in slot 0 and is updated in place
        // (saves two device copies per layer and step).
        let x = self.slot(pi, 0);
        let _ = j;
        be.rmsnorm_fwd(x, l.in_ln, w.h1, n, h, eps)?;
        self.lin_fwd(w, l, 0, w.h1, w.q, n, false)?;
        self.lin_fwd(w, l, 1, w.h1, w.k_raw, n, false)?;
        self.lin_fwd(w, l, 2, w.h1, w.v, n, false)?;
        let kv = self.kv_dev(pi, j);
        be.rope_append(w.q, qd, b, nh, hd, l.q_norm, &kv, w.k_raw, kd, w.v, kd, l.k_norm, eps, gp.inv_freq)?;
        let scale = c.attn_scale();
        if decode {
            be.attn_decode(&kv, b, w.q, qd, w.attn, qd, nh, scale, splits, gp.ws, gp.ws_bytes)?;
        } else {
            be.attn_prefill(&kv, b, w.q, qd, w.attn, qd, nh, scale)?;
        }
        // x += o_proj(attn); h2 = rmsnorm(x); x += FFN(h2)
        self.lin_fwd(w, l, 3, w.attn, x, n, true)?;
        be.rmsnorm_fwd(x, l.post_ln, w.h2, n, h, eps)?;
        match &l.ffn {
            DFfn::Dense(_) => {
                self.lin_fwd(w, l, 4, w.h2, w.g, n, false)?;
                self.lin_fwd(w, l, 5, w.h2, w.u, n, false)?;
                be.swiglu_fwd(w.g, w.u, w.act, n * c.intermediate_size)?;
                self.lin_fwd(w, l, 6, w.act, x, n, true)?;
            }
            DFfn::Moe(m) => {
                be.moe_fwd(m, w.moe_ws, if self.lora_enabled { l.moe_lora.as_ref() } else { None }, w.h2, x, n, true)?;
                if let Some(tr) = self.route_trace.borrow_mut().as_mut() {
                    tr[l.li] = Some(be.moe_topk(m, w.moe_ws, n)?.into_iter().map(|e| e as usize).collect());
                }
            }
        }
        Ok(())
    }

    /// Forward of `tokens` (rows of the sequences `ids`, already grown in `table`) through all partitions.
    /// `q_lens = None` = decode (one row per sequence). Final hidden rows end in slot 0 of the last partition (in-place residual stream).
    fn gen_forward(&mut self, table: &KvPageTable, ids: &[usize], tokens: &[i32], q_lens: Option<&[usize]>) -> BResult {
        self.gen_forward_with_embeds(table, ids, tokens, q_lens, &[])
    }

    fn gen_forward_with_embeds(
        &mut self,
        table: &KvPageTable,
        ids: &[usize],
        tokens: &[i32],
        q_lens: Option<&[usize]>,
        embed_overrides: &[(usize, &[f32])],
    ) -> BResult {
        let n = tokens.len();
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let kv_len = table.kv_lens(ids)?;
        let max_kv = kv_len.iter().copied().max().unwrap_or(0) as usize;
        let (bt_stride, cu) = {
            let g = self.genst.as_ref().unwrap();
            let cu: Option<Vec<i32>> = q_lens.map(|q| {
                let mut c = vec![0i32];
                for &x in q {
                    c.push(c.last().unwrap() + x as i32);
                }
                c
            });
            (g.bt_stride, cu)
        };
        let bt = table.block_table(ids, bt_stride)?;
        let max_q = q_lens.map_or(1, |q| q.iter().copied().max().unwrap_or(0));
        let splits = self.be.attn_splits(n, self.cfg.num_attention_heads, self.cfg.num_key_value_heads, max_kv).clamp(1, MAX_SPLITS);
        for p in self.parts.iter_mut() {
            p.fresh = false;
        }
        let mut batches = Vec::new();
        for (pi, p) in self.parts.iter().enumerate() {
            let gp = &self.genst.as_ref().unwrap().parts[pi];
            self.be.set_device(p.dev)?;
            upload(&self.be, gp.bt, &bt)?;
            upload(&self.be, gp.kv_len, &kv_len)?;
            if let Some(c) = &cu {
                upload(&self.be, gp.cu_q, c)?;
            }
            batches.push(AttnBatchDev { n_seqs: ids.len(), n_q: n, max_q, kv_len: gp.kv_len, cu_q: if cu.is_some() { gp.cu_q } else { 0 } });
        }
        self.be.set_device(self.parts[0].dev)?;
        upload(&self.be, self.tokens, tokens)?;
        self.be.embed(self.embed_table, self.tokens, self.slot(0, 0), n, h, v)?;
        for &(row_off, slice) in embed_overrides {
            upload(&self.be, self.slot(0, 0) + (row_off * h * 4) as u64, slice)?;
        }
        for pi in 0..self.parts.len() {
            if pi > 0 {
                let src = self.slot(pi - 1, 0);
                self.be.copy_peer(self.slot(pi, 0), self.parts[pi].dev, src, self.parts[pi - 1].dev, n * h * 4)?;
            }
            self.be.set_device(self.parts[pi].dev)?;
            for j in 0..self.parts[pi].dl.len() {
                self.gen_layer(pi, j, &batches[pi], q_lens.is_none(), splits)?;
            }
        }
        Ok(())
    }

    /// lm_head + sampling for final-hidden `rows` (may repeat a row); `seqs[i]` gives stream / step / history of
    /// output i. Returns (tokens, logprobs).
    fn gen_sample(&mut self, rows: &[usize], seqs: &[(i32, i32, &[i32])], sp: &SampleArgs, n_rows_total: usize) -> BResult<(Vec<i32>, Vec<f32>)> {
        let (h, v, eps) = (self.cfg.hidden_size, self.cfg.vocab_size, self.cfg.rms_norm_eps);
        let nr = rows.len();
        let fin = self.slot(self.parts.len() - 1, 0); // gen_forward's in-place residual stream
        self.be.set_device(self.parts.last().unwrap().dev)?;
        let contiguous = nr == n_rows_total && rows.iter().enumerate().all(|(i, &r)| i == r);
        let src = if contiguous {
            fin
        } else {
            for (i, &r) in rows.iter().enumerate() {
                self.be.copy_d2d(self.head.dhn + (i * h * 4) as u64, fin + (r * h * 4) as u64, h * 4)?;
            }
            self.head.dhn
        };
        self.be.rmsnorm_fwd(src, self.head.norm, self.head.hn, nr, h, eps)?;
        let g = self.genst.as_ref().unwrap();
        let streams: Vec<i32> = seqs.iter().map(|s| s.0).collect();
        let steps: Vec<i32> = seqs.iter().map(|s| s.1).collect();
        upload(&self.be, g.stream, &streams)?;
        upload(&self.be, g.step, &steps)?;
        let use_hist = (sp.repetition_penalty - 1.0).abs() > 1e-6 && sp.temperature > 0.0;
        if use_hist {
            let mut hb = vec![0i32; nr * HIST];
            let mut hl = vec![0i32; nr];
            for (i, s) in seqs.iter().enumerate() {
                let w = &s.2[s.2.len().saturating_sub(HIST)..];
                hb[i * HIST..i * HIST + w.len()].copy_from_slice(w);
                hl[i] = w.len() as i32;
            }
            upload(&self.be, g.hist, &hb)?;
            upload(&self.be, g.hist_len, &hl)?;
        }
        let mut c0 = 0;
        while c0 < nr {
            let cr = self.geo.lm_chunk.min(nr - c0);
            let o4 = (c0 * 4) as u64;
            self.be.lm_logits(self.head.hn + (c0 * h * 4) as u64, self.head.lm, self.head.logits, self.head.scratch, cr, h, v)?;
            let (hist, hl) = if use_hist { (g.hist + (c0 * HIST * 4) as u64, g.hist_len + o4) } else { (0, 0) };
            self.be.sample(self.head.logits, v, cr, v, sp, hist, HIST, hl, g.stream + o4, g.step + o4, g.tok + o4, g.lp + o4)?;
            c0 += cr;
        }
        Ok((download(&self.be, g.tok, nr)?, download(&self.be, g.lp, nr)?))
    }

    /// Chunked prefill of `seqs` (prompts in `hist`); when the prefix cache is enabled, any sequence whose
    /// prompt shares a cached prefix of length `L` restores `kv[0..L]` and only runs forward on `tokens[L..]`.
    /// For every sequence whose prompt completes, samples `replicate` first tokens (streams `stream + k`).
    /// Returns, per sequence, the sampled (tokens, logprobs).
    fn gen_prefill(&mut self, table: &mut KvPageTable, seqs: &[Seq], replicate: usize, sp: &SampleArgs) -> BResult<Vec<(Vec<i32>, Vec<f32>)>> {
        let cap = self.geo.max_tokens();
        let mut off = vec![0usize; seqs.len()];
        if self.genst.as_ref().is_some_and(|g| g.prefix_cache.is_enabled()) {
            let lora_on = self.lora_enabled;
            let adapter_id = self.active_adapter_id();
            let step = self.adam_step;
            let g = self.genst.as_mut().unwrap();
            let ps = g.opts.page_size;
            let dtype = g.opts.kv_dtype();
            for (si, s) in seqs.iter().enumerate() {
                let toks_u32: Vec<u32> = s.hist.iter().map(|&t| t as u32).collect();
                if let Some((snap, matched_len)) = g.prefix_cache.longest_prefix_match_compat(&toks_u32, ps, dtype, lora_on, adapter_id, step) {
                    Self::restore_prefix_pages(&self.be, &self.parts, &g.parts, table, s.id, snap, matched_len)?;
                    off[si] = matched_len;
                }
            }
        }
        let mut first = vec![(Vec::new(), Vec::new()); seqs.len()];
        while off.iter().zip(seqs).any(|(&o, s)| o < s.hist.len()) {
            let (mut ids, mut qls, mut toks, mut done) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (si, s) in seqs.iter().enumerate() {
                let rem = s.hist.len() - off[si];
                let take = rem.min(cap - toks.len());
                if rem == 0 {
                    continue;
                }
                if take == 0 {
                    break;
                }
                table.grow(s.id, off[si] + take)?;
                ids.push(s.id);
                qls.push(take);
                toks.extend_from_slice(&s.hist[off[si]..off[si] + take]);
                off[si] += take;
                if off[si] == s.hist.len() {
                    done.push((si, toks.len() - 1));
                }
            }
            self.gen_forward(table, &ids, &toks, Some(&qls))?;
            if !done.is_empty() {
                let mut rows = Vec::new();
                let mut meta = Vec::new();
                for &(si, row) in &done {
                    for k in 0..replicate {
                        rows.push(row);
                        meta.push((seqs[si].stream + k as i32, 0, seqs[si].hist.as_slice()));
                    }
                }
                let (t, l) = self.gen_sample(&rows, &meta, sp, toks.len())?;
                for (i, &(si, _)) in done.iter().enumerate() {
                    first[si] = (t[i * replicate..(i + 1) * replicate].to_vec(), l[i * replicate..(i + 1) * replicate].to_vec());
                }
            }
        }
        Ok(first)
    }

    fn push_token(s: &mut Seq, t: i32, lp: f32, stop: &[i32]) {
        s.out.tokens.push(t);
        s.out.logprobs.push(lp);
        s.hist.push(t);
        if stop.contains(&t) {
            s.out.finished = true;
        }
    }

    /// Decode steps may be captured into CUDA graphs (backend support, `HSF_GRAPHS != 0`, no routing capture).
    fn graphs_wanted(&self) -> bool {
        self.be.graphs_supported() && std::env::var("HSF_GRAPHS").map(|v| v != "0").unwrap_or(true) && self.route_trace.borrow().is_none()
    }

    /// The per-partition part of a decode step that is captured into a graph: embedding (partition 0) and the
    /// partition's layers. Reads only device-side step metadata (`GenPart::meta`), so a replay is valid for any
    /// step with the same (rows, splits, LoRA) key.
    fn decode_part(&self, pi: usize, b: &AttnBatchDev, splits: usize) -> BResult {
        if pi == 0 {
            let g = self.genst.as_ref().unwrap();
            let tok = g.parts[0].meta + (g.max_seqs * 4) as u64;
            self.be.embed(self.embed_table, tok, self.slot(0, 0), b.n_q, self.cfg.hidden_size, self.cfg.vocab_size)?;
        }
        for j in 0..self.parts[pi].dl.len() {
            self.gen_layer(pi, j, b, true, splits)?;
        }
        Ok(())
    }

    /// One decode step for sequences `ids` (rows in this order; KV already grown by one): ONE metadata upload per
    /// partition, the partition graphs (captured on the second sighting of a key, replayed afterwards; eager
    /// otherwise), then final norm + lm_head + sampling eagerly and one readback of (tokens, logprobs).
    #[allow(clippy::too_many_arguments)]
    fn decode_step(
        &mut self, table: &KvPageTable, ids: &[usize], toks: &[i32], streams: &[i32], steps: &[i32], hists: &[&[i32]], sp: &SampleArgs,
    ) -> BResult<(Vec<i32>, Vec<f32>)> {
        let n = ids.len();
        let c = self.cfg.clone();
        let (h, v, eps) = (c.hidden_size, c.vocab_size, c.rms_norm_eps);
        let kv_len = table.kv_lens(ids)?;
        let max_kv = kv_len.iter().copied().max().unwrap_or(0) as usize;
        let splits = self.be.attn_splits(n, c.num_attention_heads, c.num_key_value_heads, max_kv).clamp(1, MAX_SPLITS);
        let (ms, bts) = {
            let g = self.genst.as_ref().unwrap();
            (g.max_seqs, g.bt_stride)
        };
        let bt = table.block_table(ids, bts)?;
        for p in self.parts.iter_mut() {
            p.fresh = false;
        }
        // ---- metadata block (same contents for every partition) ----
        let mut hm = std::mem::take(&mut self.genst.as_mut().unwrap().hmeta);
        hm.clear();
        let (o_tok, o_str, o_stp, o_bt) = (ms, 2 * ms, 3 * ms, 4 * ms);
        hm.resize(o_bt + bt.len(), 0); // only the used prefix of the block is uploaded
        hm[..n].copy_from_slice(&kv_len);
        hm[o_bt..o_bt + bt.len()].copy_from_slice(&bt);
        hm[o_tok..o_tok + n].copy_from_slice(toks);
        hm[o_str..o_str + n].copy_from_slice(streams);
        hm[o_stp..o_stp + n].copy_from_slice(steps);
        let mut res: BResult = Ok(());
        for pi in 0..self.parts.len() {
            let meta = self.genst.as_ref().unwrap().parts[pi].meta;
            res = self.be.set_device(self.parts[pi].dev).and_then(|_| upload(&self.be, meta, &hm));
            if res.is_err() {
                break;
            }
        }
        self.genst.as_mut().unwrap().hmeta = hm;
        res?;
        let batches: Vec<AttnBatchDev> = (0..self.parts.len())
            .map(|pi| AttnBatchDev { n_seqs: n, n_q: n, max_q: 1, kv_len: self.genst.as_ref().unwrap().parts[pi].kv_len, cu_q: 0 })
            .collect();
        // ---- graphs ----
        #[derive(PartialEq, Clone, Copy)]
        enum Mode {
            Eager,
            Capture,
            Replay,
        }
        let key: GraphKey = (n, splits, self.lora_enabled, self.scale.to_bits());
        let mode = {
            let want = self.graphs_wanted();
            let g = self.genst.as_mut().unwrap();
            if !want || g.nograph.contains(&key) {
                Mode::Eager
            } else if g.graphs.contains_key(&key) {
                Mode::Replay
            } else if g.seen.insert(key) {
                Mode::Eager // first sighting: warm-up (lazy handles / attributes are created outside any capture)
            } else {
                Mode::Capture
            }
        };
        let mut captured: Vec<u64> = Vec::new();
        let mut capture_ok = true;
        for pi in 0..self.parts.len() {
            let dev = self.parts[pi].dev;
            if pi > 0 {
                let pdev = self.parts[pi - 1].dev;
                let (sp_, sc) = (self.be.device_stream(pdev)?, self.be.device_stream(dev)?);
                self.be.set_device(dev)?;
                self.be.stream_wait(sc, sp_)?;
                self.be.copy_peer_async(self.slot(pi, 0), dev, self.slot(pi - 1, 0), pdev, n * h * 4)?;
            } else {
                self.be.set_device(dev)?;
            }
            match mode {
                Mode::Replay => {
                    let ex = self.genst.as_ref().unwrap().graphs[&key][pi];
                    self.be.graph_launch(ex)?;
                }
                Mode::Capture if capture_ok => {
                    if self.be.graph_begin()? {
                        let r = self.decode_part(pi, &batches[pi], splits);
                        let ex = self.be.graph_end()?;
                        if r.is_ok() && ex != 0 {
                            self.be.graph_launch(ex)?;
                            captured.push(ex);
                            continue;
                        }
                        if ex != 0 {
                            self.be.graph_free(ex);
                        }
                    }
                    capture_ok = false;
                    self.decode_part(pi, &batches[pi], splits)?; // nothing captured ran: execute eagerly
                }
                _ => self.decode_part(pi, &batches[pi], splits)?,
            }
        }
        if mode == Mode::Capture {
            let g = self.genst.as_mut().unwrap();
            if capture_ok && captured.len() == self.parts.len() {
                g.graphs.insert(key, captured);
            } else {
                for ex in captured {
                    self.be.graph_free(ex);
                }
                self.genst.as_mut().unwrap().nograph.insert(key);
            }
        }
        // ---- head: final norm, lm_head, sampling (eager: sampler params are launch arguments) ----
        let lp_ = self.parts.len() - 1;
        self.be.set_device(self.parts[lp_].dev)?;
        self.be.rmsnorm_fwd(self.slot(lp_, 0), self.head.norm, self.head.hn, n, h, eps)?;
        let g = self.genst.as_ref().unwrap();
        let meta = g.parts[lp_].meta;
        let use_hist = (sp.repetition_penalty - 1.0).abs() > 1e-6 && sp.temperature > 0.0;
        if use_hist {
            let mut hb = vec![0i32; n * HIST];
            let mut hl = vec![0i32; n];
            for (i, s) in hists.iter().enumerate() {
                let w = &s[s.len().saturating_sub(HIST)..];
                hb[i * HIST..i * HIST + w.len()].copy_from_slice(w);
                hl[i] = w.len() as i32;
            }
            upload(&self.be, g.hist, &hb)?;
            upload(&self.be, g.hist_len, &hl)?;
        }
        let mut c0 = 0;
        while c0 < n {
            let cr = self.geo.lm_chunk.min(n - c0);
            let o4 = (c0 * 4) as u64;
            self.be.lm_logits(self.head.hn + (c0 * h * 4) as u64, self.head.lm, self.head.logits, self.head.scratch, cr, h, v)?;
            let (hist, hl) = if use_hist { (g.hist + (c0 * HIST * 4) as u64, g.hist_len + o4) } else { (0, 0) };
            let (st, sp2) = (meta + (o_str * 4) as u64 + o4, meta + (o_stp * 4) as u64 + o4);
            self.be.sample(self.head.logits, v, cr, v, sp, hist, HIST, hl, st, sp2, g.tok + o4, g.lp + o4)?;
            c0 += cr;
        }
        Ok((download(&self.be, g.tok, n)?, download(&self.be, g.lp, n)?))
    }

    /// Batched decode until every sequence hit a stop token or `max_new`. With graphs, the batch composition is
    /// kept (finished rows keep decoding, their tokens are discarded) until at most half of its rows are still
    /// live, so retiring sequences do not force a new capture every step; outputs do not depend on the batch.
    fn gen_decode(&mut self, table: &mut KvPageTable, seqs: &mut [Seq], max_new: usize, sp: &SampleArgs, stop: &[i32]) -> BResult {
        let live = |s: &Seq| !s.out.finished && s.out.tokens.len() < max_new;
        let lag = self.graphs_wanted() || FORCE_LAG.with(|f| f.get());
        let mut active: Vec<usize> = Vec::new();
        loop {
            let n_live = active.iter().filter(|&&i| live(&seqs[i])).count();
            if !lag || active.is_empty() || n_live * 2 <= active.len() {
                active = (0..seqs.len()).filter(|&i| live(&seqs[i])).collect();
            }
            if !active.iter().any(|&i| live(&seqs[i])) {
                return Ok(());
            }
            let mut ids = Vec::with_capacity(active.len());
            let mut toks = Vec::with_capacity(active.len());
            for &i in &active {
                let s = &seqs[i];
                table.grow(s.id, table.len(s.id)? + 1)?;
                ids.push(s.id);
                toks.push(*s.out.tokens.last().unwrap());
            }
            let streams: Vec<i32> = active.iter().map(|&i| seqs[i].stream).collect();
            let steps: Vec<i32> = active.iter().map(|&i| seqs[i].out.tokens.len() as i32).collect();
            let hists: Vec<&[i32]> = active.iter().map(|&i| seqs[i].hist.as_slice()).collect();
            let (t, l) = self.decode_step(table, &ids, &toks, &streams, &steps, &hists, sp)?;
            for (k, &i) in active.iter().enumerate() {
                if live(&seqs[i]) {
                    Self::push_token(&mut seqs[i], t[k], l[k], stop);
                }
            }
        }
    }

    fn check_prompt(&self, p: &[i32]) -> BResult {
        if p.is_empty() {
            return Err("empty prompt".into());
        }
        let v = self.cfg.vocab_size as i32;
        if let Some(&bad) = p.iter().find(|&&t| t < 0 || t >= v) {
            return Err(format!("prompt token {bad} out of range (vocab {v})"));
        }
        Ok(())
    }

    /// Batched generation: every prompt is prefilled (chunked) and decoded together; sequences retire on a stop
    /// token (included in the output) or after `max_new` tokens. Sampling follows `sampler` (`temperature <= 0`
    /// = greedy) with a per-sequence random stream (`seed`, stream = prompt index), so results do not depend on
    /// the batch composition. Respects [`Self::set_lora_enabled`].
    pub fn generate_batch(&mut self, prompts: &[Vec<i32>], max_new: usize, sampler: &SamplerConfig, seed: u64, stop: &[i32]) -> BResult<Vec<GenOut>> {
        for p in prompts {
            self.check_prompt(p)?;
        }
        if prompts.is_empty() || max_new == 0 {
            return Ok(prompts.iter().map(|_| GenOut { tokens: Vec::new(), logprobs: Vec::new(), finished: false }).collect());
        }
        let max_len = prompts.iter().map(|p| p.len()).max().unwrap() + max_new;
        if let Err(e) = self.gen_ensure(prompts.len(), max_len) {
            if !self.drop_caches() {
                return Err(e);
            }
            self.gen_ensure(prompts.len(), max_len)?; // the training caches gave their memory to the KV cache
        }
        let (np, ps) = {
            let g = self.genst.as_ref().unwrap();
            (g.num_pages, g.opts.page_size)
        };
        let mut table = KvPageTable::new(np, ps)?;
        let sp = sargs(sampler, seed);
        let mut seqs: Vec<Seq> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| Seq { id: table.add_seq(), stream: i as i32, hist: p.clone(), out: GenOut { tokens: Vec::new(), logprobs: Vec::new(), finished: false } })
            .collect();
        let first = self.gen_prefill(&mut table, &seqs, 1, &sp)?;
        for (s, (t, l)) in seqs.iter_mut().zip(first) {
            Self::push_token(s, t[0], l[0], stop);
        }
        self.gen_decode(&mut table, &mut seqs, max_new, &sp, stop)?;
        self.be.sync()?;
        if let Some(min_p) = self.genst.as_ref().filter(|g| g.prefix_cache.is_enabled()).map(|g| g.prefix_cache.min_prefix_tokens()) {
            for s in &seqs {
                let kv_len = s.hist.len().saturating_sub(1).min(table.len(s.id)?);
                if kv_len >= min_p {
                    let toks_u32: Vec<u32> = s.hist[..kv_len].iter().map(|&t| t as u32).collect();
                    let snap = self.snapshot_prefix(&table, s.id, &toks_u32)?;
                    self.genst.as_mut().unwrap().prefix_cache.insert(snap);
                }
            }
        }
        Ok(seqs.into_iter().map(|s| s.out).collect())
    }

    /// `n` completions of one prompt (a GRPO group): the prompt is prefilled ONCE, its KV pages are shared by
    /// all completions (copy-on-fork of the partial last page), completion k uses random stream k.
    pub fn generate_n(&mut self, prompt: &[i32], n: usize, max_new: usize, sampler: &SamplerConfig, seed: u64, stop: &[i32]) -> BResult<Vec<GenOut>> {
        self.check_prompt(prompt)?;
        if n == 0 || max_new == 0 {
            return Ok((0..n).map(|_| GenOut { tokens: Vec::new(), logprobs: Vec::new(), finished: false }).collect());
        }
        if let Err(e) = self.gen_ensure(n, prompt.len() + max_new) {
            if !self.drop_caches() {
                return Err(e);
            }
            self.gen_ensure(n, prompt.len() + max_new)?; // the training caches gave their memory to the KV cache
        }
        let (np, ps) = {
            let g = self.genst.as_ref().unwrap();
            (g.num_pages, g.opts.page_size)
        };
        let mut table = KvPageTable::new(np, ps)?;
        let sp = sargs(sampler, seed);
        let root = Seq { id: table.add_seq(), stream: 0, hist: prompt.to_vec(), out: GenOut { tokens: Vec::new(), logprobs: Vec::new(), finished: false } };
        let first = self.gen_prefill(&mut table, std::slice::from_ref(&root), n, &sp)?;
        if let Some(min_p) = self.genst.as_ref().filter(|g| g.prefix_cache.is_enabled()).map(|g| g.prefix_cache.min_prefix_tokens()) {
            if prompt.len() >= min_p {
                self.be.sync()?;
                let toks_u32: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
                let snap = self.snapshot_prefix(&table, root.id, &toks_u32)?;
                self.genst.as_mut().unwrap().prefix_cache.insert(snap);
            }
        }
        let (t0, l0) = &first[0];
        let mut seqs = Vec::with_capacity(n);
        let mut copies = Vec::new();
        for k in 0..n {
            let id = if k == 0 {
                root.id
            } else {
                let (id, c) = table.fork(root.id, prompt.len())?;
                copies.extend(c);
                id
            };
            let mut s = Seq { id, stream: k as i32, hist: prompt.to_vec(), out: GenOut { tokens: Vec::new(), logprobs: Vec::new(), finished: false } };
            Self::push_token(&mut s, t0[k], l0[k], stop);
            seqs.push(s);
        }
        if !copies.is_empty() {
            let src: Vec<i32> = copies.iter().map(|c| c.0).collect();
            let dst: Vec<i32> = copies.iter().map(|c| c.1).collect();
            for pi in 0..self.parts.len() {
                self.be.set_device(self.parts[pi].dev)?;
                let pages = self.genst.as_ref().unwrap().parts[pi].pages;
                upload(&self.be, pages, &src)?;
                upload(&self.be, pages + (src.len() * 4) as u64, &dst)?;
                for j in 0..self.parts[pi].dl.len() {
                    let kv = self.kv_dev(pi, j);
                    self.be.kv_copy_pages(&kv, pages, pages + (src.len() * 4) as u64, src.len())?;
                }
            }
        }
        self.gen_decode(&mut table, &mut seqs, max_new, &sp, stop)?;
        self.be.sync()?;
        if let Some(min_p) = self.genst.as_ref().filter(|g| g.prefix_cache.is_enabled()).map(|g| g.prefix_cache.min_prefix_tokens()) {
            for s in &seqs {
                let kv_len = s.hist.len().saturating_sub(1).min(table.len(s.id)?);
                if kv_len >= min_p {
                    let toks_u32: Vec<u32> = s.hist[..kv_len].iter().map(|&t| t as u32).collect();
                    let snap = self.snapshot_prefix(&table, s.id, &toks_u32)?;
                    self.genst.as_mut().unwrap().prefix_cache.insert(snap);
                }
            }
        }
        Ok(seqs.into_iter().map(|s| s.out).collect())
    }
}

/// One token emitted by a [`ContinuousBatchSession`] iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousEvent {
    pub handle: usize,
    pub token: i32,
    pub logprob: f32,
    pub finished: bool,
}

struct ContinuousSeq {
    handle: usize,
    seq_id: usize,
    stream: i32,
    prompt: Vec<i32>,
    visual_spans: Vec<(usize, Vec<f32>)>,
    prefill_off: usize,
    hist: Vec<i32>,
    produced: usize,
    max_new: usize,
    sampler: SamplerConfig,
    seed: u64,
    stop: Vec<i32>,
    step: i32,
}

/// Persistent iteration-level continuous-batching scheduler owning a live [`KvPageTable`].
///
/// Keeps KV pages resident across SSE streaming chunks, interleaves chunked prefills of newly
/// admitted requests with CUDA/HIP-Graph batched decode iterations, restores prefix-cache hits
/// on admission, and immediately reclaims KV pages upon completion or client cancellation.
pub struct ContinuousBatchSession {
    table: KvPageTable,
    max_seqs: usize,
    max_seq_len: usize,
    prefill_chunk_tokens: usize,
    next_handle: usize,
    seqs: Vec<ContinuousSeq>,
}

impl ContinuousBatchSession {
    pub fn active_count(&self) -> usize {
        self.seqs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    pub fn free_pages(&self) -> usize {
        self.table.free_pages()
    }

    pub fn num_pages(&self) -> usize {
        self.table.num_pages()
    }

    pub fn page_size(&self) -> usize {
        self.table.page_size()
    }

    pub fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
}

fn continuous_sampler_eq(a: &SamplerConfig, b: &SamplerConfig) -> bool {
    a.temperature.to_bits() == b.temperature.to_bits()
        && a.top_k == b.top_k
        && a.top_p.to_bits() == b.top_p.to_bits()
        && a.min_p.to_bits() == b.min_p.to_bits()
        && a.repetition_penalty.to_bits() == b.repetition_penalty.to_bits()
}

impl<B: Backend> GpuQwen3Moe<B> {
    /// Start a persistent iteration-level continuous-batching session backed by a live paged KV pool.
    pub fn start_continuous_session(
        &mut self,
        max_seqs: usize,
        max_seq_len: usize,
        prefill_chunk_tokens: usize,
    ) -> BResult<ContinuousBatchSession> {
        let max_seqs = max_seqs.max(1);
        let max_seq_len = max_seq_len.max(2);
        if let Err(e) = self.gen_ensure(max_seqs, max_seq_len) {
            if !self.drop_caches() {
                return Err(e);
            }
            self.gen_ensure(max_seqs, max_seq_len)?;
        }
        let (np, ps) = {
            let g = self.genst.as_ref().unwrap();
            (g.num_pages, g.opts.page_size)
        };
        let cap = self.geo.max_tokens().max(1);
        let chunk = if prefill_chunk_tokens == 0 { cap } else { prefill_chunk_tokens.min(cap) };
        Ok(ContinuousBatchSession {
            table: KvPageTable::new(np, ps)?,
            max_seqs,
            max_seq_len,
            prefill_chunk_tokens: chunk,
            next_handle: 1,
            seqs: Vec::with_capacity(max_seqs),
        })
    }

    /// Whether `sess` currently has both a sequence slot and enough free KV pages to admit a request.
    pub fn continuous_can_admit(&self, sess: &ContinuousBatchSession, prompt_len: usize, max_new: usize) -> bool {
        if sess.seqs.len() >= sess.max_seqs {
            return false;
        }
        let ps = sess.table.page_size().max(1);
        let need_tokens = prompt_len.saturating_add(max_new.min(ps)).min(sess.max_seq_len);
        let need_pages = need_tokens.div_ceil(ps);
        sess.table.free_pages() >= need_pages
    }

    /// Admit a new request into the live continuous-batching session, restoring any prefix-cache hit.
    pub fn continuous_admit(
        &mut self,
        sess: &mut ContinuousBatchSession,
        prompt: Vec<i32>,
        max_new: usize,
        sampler: SamplerConfig,
        seed: u64,
        stop: Vec<i32>,
    ) -> BResult<usize> {
        self.continuous_admit_with_embeds(sess, prompt, Vec::new(), max_new, sampler, seed, stop)
    }

    /// Admit a multimodal request with true embedding-level visual splicing (`inputs_embeds`):
    /// each `(start_idx, vis_embeds)` span replaces token embeddings directly in the GPU hidden
    /// state during chunked prefill before layer 0.
    #[allow(clippy::too_many_arguments)]
    pub fn continuous_admit_with_embeds(
        &mut self,
        sess: &mut ContinuousBatchSession,
        prompt: Vec<i32>,
        visual_spans: Vec<(usize, Vec<f32>)>,
        max_new: usize,
        sampler: SamplerConfig,
        seed: u64,
        stop: Vec<i32>,
    ) -> BResult<usize> {
        self.check_prompt(&prompt)?;
        let h = self.cfg.hidden_size;
        for (start_idx, vis) in &visual_spans {
            if vis.len() % h != 0 {
                return Err(format!("visual_embeds len {} not divisible by hidden_size {h}", vis.len()));
            }
            let n_vis = vis.len() / h;
            if start_idx + n_vis > prompt.len() {
                return Err(format!("visual span [{start_idx}..{}) exceeds prompt len {}", start_idx + n_vis, prompt.len()));
            }
        }
        if sess.seqs.len() >= sess.max_seqs {
            return Err("continuous_admit: session at max_seqs capacity".into());
        }
        let seq_id = sess.table.add_seq();
        let mut prefill_off = 0usize;
        if visual_spans.is_empty() && self.genst.as_ref().is_some_and(|g| g.prefix_cache.is_enabled()) {
            let lora_on = self.lora_enabled;
            let adapter_id = self.active_adapter_id();
            let step = self.adam_step;
            let g = self.genst.as_mut().unwrap();
            let ps = g.opts.page_size;
            let dtype = g.opts.kv_dtype();
            let toks_u32: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
            if let Some((snap, matched_len)) = g.prefix_cache.longest_prefix_match_compat(&toks_u32, ps, dtype, lora_on, adapter_id, step) {
                if Self::restore_prefix_pages(&self.be, &self.parts, &g.parts, &mut sess.table, seq_id, snap, matched_len).is_ok() {
                    prefill_off = matched_len;
                }
            }
        }
        let handle = sess.next_handle;
        sess.next_handle = sess.next_handle.wrapping_add(1).max(1);
        let stream = (handle.wrapping_sub(1) & 0x7fff_ffff) as i32;
        sess.seqs.push(ContinuousSeq {
            handle,
            seq_id,
            stream,
            hist: prompt.clone(),
            prompt,
            visual_spans,
            prefill_off,
            produced: 0,
            max_new,
            sampler,
            seed,
            stop,
            step: 1,
        });
        Ok(handle)
    }

    /// Retire a sequence (on completion or client disconnect), optionally snapshotting its prefix into
    /// the LRU prefix cache and immediately reclaiming its KV pages.
    pub fn continuous_retire(&mut self, sess: &mut ContinuousBatchSession, handle: usize, snapshot_prefix: bool) -> BResult {
        let Some(pos) = sess.seqs.iter().position(|s| s.handle == handle) else {
            return Ok(());
        };
        let seq = sess.seqs.remove(pos);
        if snapshot_prefix {
            if let Some(min_p) = self.genst.as_ref().filter(|g| g.prefix_cache.is_enabled()).map(|g| g.prefix_cache.min_prefix_tokens()) {
                let kv_len = seq.hist.len().saturating_sub(1).min(sess.table.len(seq.seq_id).unwrap_or(0));
                if kv_len >= min_p {
                    self.be.sync()?;
                    let toks_u32: Vec<u32> = seq.hist[..kv_len].iter().map(|&t| t as u32).collect();
                    if let Ok(snap) = self.snapshot_prefix(&sess.table, seq.seq_id, &toks_u32) {
                        self.genst.as_mut().unwrap().prefix_cache.insert(snap);
                    }
                }
            }
        }
        sess.table.free_seq(seq.seq_id)
    }

    /// Run one iteration of continuous batching:
    /// 1. Advance prefilling sequences by up to `prefill_chunk_tokens` total tokens (chunked prefill).
    ///    Any sequence finishing prefill samples its first token immediately.
    /// 2. Run one batched decode iteration (with CUDA/HIP Graph replay) across all sequences that
    ///    were already in decode before this tick.
    /// 3. Immediately retire finished sequences (snapshotting prefix cache + freeing KV pages).
    pub fn continuous_step(&mut self, sess: &mut ContinuousBatchSession) -> BResult<Vec<ContinuousEvent>> {
        let mut events = Vec::new();
        let mut to_retire: Vec<usize> = Vec::new();

        // Snapshot which handles are ALREADY in decode before Phase A so each sequence emits at most
        // 1 token per `continuous_step` call.
        let decode_handles: Vec<usize> = sess
            .seqs
            .iter()
            .filter(|s| s.prefill_off >= s.prompt.len() && s.produced < s.max_new)
            .map(|s| s.handle)
            .collect();

        // ---- Phase A: Chunked prefill (bounded by `prefill_chunk_tokens`) ----
        let budget = sess.prefill_chunk_tokens.min(self.geo.max_tokens()).max(1);
        let h_dim = self.cfg.hidden_size;
        let (mut p_ids, mut p_qls, mut p_toks, mut p_done): (Vec<usize>, Vec<usize>, Vec<i32>, Vec<(usize, usize)>) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut p_overrides: Vec<(usize, Vec<f32>)> = Vec::new();
        for (si, s) in sess.seqs.iter_mut().enumerate() {
            if s.prefill_off >= s.prompt.len() {
                continue;
            }
            let rem = s.prompt.len() - s.prefill_off;
            let take = rem.min(budget.saturating_sub(p_toks.len()));
            if take == 0 {
                break;
            }
            let chunk_base_row = p_toks.len();
            let chunk_start = s.prefill_off;
            let chunk_end = chunk_start + take;
            for (span_start, vis) in &s.visual_spans {
                let n_vis = vis.len() / h_dim;
                let span_end = span_start + n_vis;
                let ov_start = chunk_start.max(*span_start);
                let ov_end = chunk_end.min(span_end);
                if ov_start < ov_end {
                    let dst_row = chunk_base_row + (ov_start - chunk_start);
                    let src_off = (ov_start - span_start) * h_dim;
                    let src_end = (ov_end - span_start) * h_dim;
                    p_overrides.push((dst_row, vis[src_off..src_end].to_vec()));
                }
            }
            sess.table.grow(s.seq_id, chunk_end)?;
            p_ids.push(s.seq_id);
            p_qls.push(take);
            p_toks.extend_from_slice(&s.prompt[chunk_start..chunk_end]);
            s.prefill_off = chunk_end;
            if s.prefill_off == s.prompt.len() {
                p_done.push((si, p_toks.len() - 1));
            }
        }
        if !p_ids.is_empty() {
            let ov_refs: Vec<(usize, &[f32])> = p_overrides.iter().map(|(r, v)| (*r, v.as_slice())).collect();
            self.gen_forward_with_embeds(&sess.table, &p_ids, &p_toks, Some(&p_qls), &ov_refs)?;
            if !p_done.is_empty() {
                // Group newly completed prefills by compatible sampler (+ seed if stochastic)
                let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
                for &(si, row) in &p_done {
                    let s = &sess.seqs[si];
                    if let Some(g) = groups.iter_mut().find(|g| {
                        let r0 = &sess.seqs[g[0].0];
                        continuous_sampler_eq(&r0.sampler, &s.sampler)
                            && (r0.sampler.temperature <= 0.0 || r0.seed == s.seed)
                    }) {
                        g.push((si, row));
                    } else {
                        groups.push(vec![(si, row)]);
                    }
                }
                for group in groups {
                    let s0 = &sess.seqs[group[0].0];
                    let sp = sargs(&s0.sampler, s0.seed);
                    let rows: Vec<usize> = group.iter().map(|&(_, r)| r).collect();
                    let meta: Vec<(i32, i32, &[i32])> = group
                        .iter()
                        .map(|&(si, _)| {
                            let s = &sess.seqs[si];
                            (s.stream, 0, s.hist.as_slice())
                        })
                        .collect();
                    let (toks, lps) = self.gen_sample(&rows, &meta, &sp, p_toks.len())?;
                    for (k, &(si, _)) in group.iter().enumerate() {
                        let s = &mut sess.seqs[si];
                        let tok = toks[k];
                        let lp = lps[k];
                        s.hist.push(tok);
                        s.produced += 1;
                        let finished = s.stop.contains(&tok) || s.produced >= s.max_new || s.hist.len() >= sess.max_seq_len;
                        events.push(ContinuousEvent { handle: s.handle, token: tok, logprob: lp, finished });
                        if finished {
                            to_retire.push(s.handle);
                        }
                    }
                }
            }
        }

        // ---- Phase B: Iteration-level batched decode (CUDA/HIP Graph accelerated) ----
        if !decode_handles.is_empty() {
            let decode_indices: Vec<usize> = decode_handles
                .iter()
                .filter_map(|&h| sess.seqs.iter().position(|s| s.handle == h))
                .collect();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for si in decode_indices {
                let s = &sess.seqs[si];
                if let Some(g) = groups.iter_mut().find(|g| {
                    let r0 = &sess.seqs[g[0]];
                    continuous_sampler_eq(&r0.sampler, &s.sampler)
                        && (r0.sampler.temperature <= 0.0 || r0.seed == s.seed)
                }) {
                    g.push(si);
                } else {
                    groups.push(vec![si]);
                }
            }
            for group in groups {
                let mut ids = Vec::with_capacity(group.len());
                let mut toks = Vec::with_capacity(group.len());
                let mut streams = Vec::with_capacity(group.len());
                let mut steps = Vec::with_capacity(group.len());
                let mut active_group = Vec::with_capacity(group.len());
                for &si in &group {
                    let s = &sess.seqs[si];
                    let cur_len = sess.table.len(s.seq_id)?;
                    if cur_len >= sess.max_seq_len || sess.table.grow(s.seq_id, cur_len + 1).is_err() {
                        to_retire.push(s.handle);
                        continue;
                    }
                    ids.push(s.seq_id);
                    toks.push(*s.hist.last().unwrap());
                    streams.push(s.stream);
                    steps.push(s.step);
                    active_group.push(si);
                }
                if ids.is_empty() {
                    continue;
                }
                let s0 = &sess.seqs[active_group[0]];
                let sp = sargs(&s0.sampler, s0.seed);
                let hists: Vec<&[i32]> = active_group.iter().map(|&si| sess.seqs[si].hist.as_slice()).collect();
                let (out_toks, out_lps) = self.decode_step(&sess.table, &ids, &toks, &streams, &steps, &hists, &sp)?;
                for (k, &si) in active_group.iter().enumerate() {
                    let s = &mut sess.seqs[si];
                    let tok = out_toks[k];
                    let lp = out_lps[k];
                    s.hist.push(tok);
                    s.produced += 1;
                    s.step += 1;
                    let finished = s.stop.contains(&tok) || s.produced >= s.max_new || s.hist.len() >= sess.max_seq_len;
                    events.push(ContinuousEvent { handle: s.handle, token: tok, logprob: lp, finished });
                    if finished {
                        to_retire.push(s.handle);
                    }
                }
            }
        }

        for h in to_retire {
            self.continuous_retire(sess, h, true)?;
        }
        Ok(events)
    }
}

#[cfg(test)]
mod graph_path_tests {
    use super::FORCE_LAG;
    use crate::gpu::selftest::{gpu_tiny_weights, test_lora};
    use crate::gpu::{GenOptions, GpuOptions, GpuQwen3Moe, HostBackend};

    /// The graph path keeps finished rows in the decode batch (discarding their tokens) until half the rows are
    /// done: outputs (tokens, logprobs, finished flags) must equal the compacting path, for batches, groups,
    /// stop tokens and sampling, over a two-partition split.
    #[test]
    fn lagged_batch_composition_matches_compacting_decode() {
        let w = gpu_tiny_weights(0, 31).unwrap();
        let lora = test_lora(&w.config, 32);
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 2, max_seq: 40, lm_chunk: 3, capacities: None, micro_batches: 1 };
        let mut g = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
        g.set_gen_options(GenOptions { page_size: 4, kv_f32: true, ..Default::default() }).unwrap();
        let prompts: Vec<Vec<i32>> = (0..5).map(|s| (0..(3 + 2 * s)).map(|i| ((i * 37 + s * 11 + 1) % 384) as i32).collect()).collect();
        let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let samp = helium_core::SamplerConfig { temperature: 1.7, top_k: 0, top_p: 0.95, min_p: 0.0, repetition_penalty: 1.1 };
        let run = |g: &mut GpuQwen3Moe<HostBackend>, lag: bool| {
            FORCE_LAG.with(|f| f.set(lag));
            let base = g.generate_batch(&prompts, 9, &greedy, 3, &[]).unwrap();
            // stop tokens that end some sequences early (taken from the unconstrained run)
            let stops: Vec<i32> = vec![base[1].tokens[2], base[3].tokens[5]];
            let a = g.generate_batch(&prompts, 9, &greedy, 3, &stops).unwrap();
            let b = g.generate_n(&prompts[2], 4, 8, &samp, 77, &stops).unwrap();
            let c = g.generate_batch(&prompts, 7, &samp, 5, &stops).unwrap();
            FORCE_LAG.with(|f| f.set(false));
            (base, a, b, c)
        };
        let want = run(&mut g, false);
        let got = run(&mut g, true);
        assert!(want.1.iter().any(|o| o.finished), "the stop tokens must retire some sequences early");
        // tokens / finished flags exact; logprobs up to fp32 summation-order effects of a different batch size
        for (gs, ws) in [(&got.0, &want.0), (&got.1, &want.1), (&got.2, &want.2), (&got.3, &want.3)] {
            assert_eq!(gs.len(), ws.len());
            for (a, b) in gs.iter().zip(ws.iter()) {
                assert_eq!((&a.tokens, a.finished), (&b.tokens, b.finished));
                for (x, y) in a.logprobs.iter().zip(&b.logprobs) {
                    assert!((x - y).abs() < 1e-4, "logprob {x} vs {y}");
                }
            }
        }
    }

    fn dummy_snap(tokens: Vec<u32>, bytes: usize) -> super::KvPrefixSnapshot {
        let len = tokens.len();
        super::KvPrefixSnapshot {
            tokens,
            len,
            page_size: 4,
            page_bytes: 16,
            dtype: helium_kernels::decode_gpu::KvDtype::F32,
            lora_enabled: true,
            adapter_id: 1,
            adam_step: 0,
            k_pages: vec![vec![vec![0u8; bytes / 2]]],
            v_pages: vec![vec![vec![0u8; bytes - bytes / 2]]],
            bytes,
        }
    }

    #[test]
    fn prefix_cache_lru_eviction_and_memory_cap() {
        // Max 2 entries, max 250 bytes, min_prefix_tokens = 4
        let mut cache = super::PrefixCache::with_max_bytes(250, 2, 4);
        assert!(cache.is_enabled());

        let t1: Vec<u32> = (1..=8).collect();
        let t2: Vec<u32> = (101..=108).collect();
        let t3: Vec<u32> = (201..=208).collect();

        cache.insert(dummy_snap(t1.clone(), 100));
        cache.insert(dummy_snap(t2.clone(), 100));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes_used(), 200);

        // Touch t1 so t2 becomes LRU.
        let mut q1 = t1.clone();
        q1.push(999);
        let (_, m) = cache.longest_prefix_match(&q1).expect("t1 should hit");
        assert_eq!(m, 8);

        // Insert t3 -> evicts t2 (LRU), keeping t1 and t3.
        cache.insert(dummy_snap(t3.clone(), 100));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes_used(), 200);

        let mut q2 = t2.clone();
        q2.push(999);
        assert!(cache.longest_prefix_match(&q2).is_none(), "t2 should have been evicted");
        assert!(cache.longest_prefix_match(&q1).is_some(), "t1 should still be cached");

        // Memory cap enforcement: inserting a 200-byte entry evicts older entries until <= 250 bytes.
        let t4: Vec<u32> = (301..=308).collect();
        cache.insert(dummy_snap(t4.clone(), 200));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes_used(), 200);

        // Single entry larger than max_bytes is ignored without evicting existing entries.
        let t5: Vec<u32> = (401..=408).collect();
        cache.insert(dummy_snap(t5, 300));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes_used(), 200);
    }

    #[test]
    fn prefix_cache_longest_prefix_match_multi_turn() {
        let mut cache = super::PrefixCache::with_max_bytes(10_000, 8, 4);
        let sys: Vec<u32> = (1..=10).collect();
        let mut turn1 = sys.clone();
        turn1.extend(20..30);
        let mut turn2 = turn1.clone();
        turn2.extend(40..50);

        cache.insert(dummy_snap(sys.clone(), 64));
        cache.insert(dummy_snap(turn1.clone(), 128));

        // Query extending turn1 matches turn1 (len 20), not just sys (len 10).
        let (_, m) = cache.longest_prefix_match(&turn2).expect("should match turn1");
        assert_eq!(m, turn1.len());

        // Exact repeat of turn1 clamps matched_len to turn1.len() - 1 so at least 1 token prefills.
        let (_, m_exact) = cache.longest_prefix_match(&turn1).expect("exact prompt should still hit at N-1");
        assert_eq!(m_exact, turn1.len() - 1);

        // Query shorter than min_prefix_tokens misses.
        assert!(cache.longest_prefix_match(&[1, 2, 3, 4]).is_none());

        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.misses, 1);
        assert_eq!(st.saved_prefill_tokens, (turn1.len() + turn1.len() - 1) as u64);
    }

    #[test]
    fn prefix_cache_bit_exact_parity_across_kv_dtypes() {
        let w = gpu_tiny_weights(0, 41).unwrap();
        let lora = test_lora(&w.config, 42);
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 2, max_seq: 64, lm_chunk: 4, capacities: None, micro_batches: 1 };
        let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

        // Non-page-aligned turn-1 length (19 tokens with page_size=4) + turn-2 extension (10 tokens).
        let prompt1: Vec<i32> = (0..19).map(|i| ((i * 17 + 3) % 384) as i32).collect();
        let mut prompt2 = prompt1.clone();
        prompt2.extend((0..10).map(|i| ((i * 29 + 7) % 384) as i32));

        for (label, gen_opts) in [
            ("f32", GenOptions { page_size: 4, kv_f32: true, kv_fp8: false, max_seqs: 0, max_len: 0 }),
            ("bf16", GenOptions { page_size: 4, kv_f32: false, kv_fp8: false, max_seqs: 0, max_len: 0 }),
            ("fp8", GenOptions { page_size: 4, kv_f32: false, kv_fp8: true, max_seqs: 0, max_len: 0 }),
        ] {
            // Cold (prefix cache disabled)
            let mut g_cold = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
            g_cold.set_gen_options(gen_opts).unwrap();
            let cold1 = g_cold.generate_batch(std::slice::from_ref(&prompt1), 5, &greedy, 1, &[]).unwrap();
            let cold2 = g_cold.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();

            // Warm (prefix cache enabled)
            let mut g_warm = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
            g_warm.set_gen_options(gen_opts).unwrap();
            g_warm.set_prefix_cache_mb(32);
            let warm1 = g_warm.generate_batch(std::slice::from_ref(&prompt1), 5, &greedy, 1, &[]).unwrap();
            let warm2 = g_warm.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();

            assert_eq!(warm1[0].tokens, cold1[0].tokens, "{label}: turn-1 tokens differ");
            assert_eq!(warm2[0].tokens, cold2[0].tokens, "{label}: turn-2 tokens differ");
            // f32 KV is bit-exact (< 1e-5); quantized bf16/fp8 KV can flip 1 ULP on different GEMM batch sizes.
            let tol = if gen_opts.kv_f32 { 1e-5 } else { 1e-3 };
            for (a, b) in warm2[0].logprobs.iter().zip(&cold2[0].logprobs) {
                assert!((a - b).abs() < tol, "{label}: turn-2 logprob diff {a} vs {b} (tol {tol})");
            }

            let (hits, misses, saved, total) = g_warm.prefix_cache_stats();
            assert_eq!(hits, 1, "{label}: expected 1 hit on turn 2");
            assert_eq!(misses, 1, "{label}: expected 1 miss on turn 1");
            assert!(saved >= prompt1.len() as u64, "{label}: saved {saved} < prompt1.len() {}", prompt1.len());
            assert_eq!(total, (prompt1.len() + prompt2.len()) as u64, "{label}: total prefill tokens mismatch");

            // Toggling LoRA off must not reuse a LoRA-on cached prefix.
            g_warm.set_lora_enabled(false);
            g_cold.set_lora_enabled(false);
            let cold_nolora = g_cold.generate_batch(std::slice::from_ref(&prompt2), 4, &greedy, 1, &[]).unwrap();
            let warm_nolora = g_warm.generate_batch(std::slice::from_ref(&prompt2), 4, &greedy, 1, &[]).unwrap();
            assert_eq!(warm_nolora[0].tokens, cold_nolora[0].tokens, "{label}: LoRA-off tokens differ");
        }
    }

    #[test]
    fn multi_lora_hot_swap_and_prefix_cache_isolation() {
        let w = gpu_tiny_weights(0, 51).unwrap();
        let init_lora = test_lora(&w.config, 52);
        let alpha_lora = test_lora(&w.config, 101);
        let mut beta_lora = test_lora(&w.config, 202);
        // Distinct scale for beta to verify scale updates cleanly on hot-swap.
        beta_lora.config.alpha = init_lora.config.alpha * 1.75;

        let dir = std::env::temp_dir().join(format!("helium_multi_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let alpha_path = dir.join("alpha.safetensors");
        let beta_path = dir.join("beta.safetensors");
        alpha_lora.save(&alpha_path, None).unwrap();
        beta_lora.save(&beta_path, None).unwrap();

        let opts = GpuOptions {
            devices: vec![0, 1],
            split: Some(vec![2, 2]),
            max_batch: 2,
            max_seq: 64,
            lm_chunk: 4,
            capacities: None,
            micro_batches: 1,
        };
        let mut g = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &init_lora, &opts).unwrap();
        g.set_gen_options(GenOptions { page_size: 4, kv_f32: true, ..Default::default() }).unwrap();
        g.set_prefix_cache_mb(32);

        let id_alpha = g.register_lora_adapter("alpha", &alpha_path).unwrap();
        let id_beta = g.register_lora_adapter("beta", &beta_path).unwrap();
        assert_ne!(id_alpha, 0);
        assert_ne!(id_beta, 0);
        assert_ne!(id_alpha, id_beta);
        assert_eq!(g.registered_adapters(), vec!["alpha".to_string(), "beta".to_string()]);
        assert!(g.register_lora_adapter("base", &alpha_path).is_err(), "'base' must be rejected");
        assert!(g.select_lora_adapter(Some("nonexistent")).is_err());

        // 1. Logits parity & distinctness across None -> "alpha" -> "beta" -> "alpha"
        let toks: Vec<u32> = (1..=8).collect();
        assert_eq!(g.select_lora_adapter(None).unwrap(), 0);
        assert_eq!(g.active_adapter_id(), 0);
        assert!(!g.lora_enabled());
        let logits_base = g.forward_logits(super::Input::Tokens(&toks), 1, toks.len()).unwrap();

        assert_eq!(g.select_lora_adapter(Some("alpha")).unwrap(), id_alpha);
        assert_eq!(g.active_adapter_id(), id_alpha);
        assert_eq!(g.active_adapter_name(), Some("alpha"));
        let logits_alpha_1 = g.forward_logits(super::Input::Tokens(&toks), 1, toks.len()).unwrap();

        // Re-selecting "alpha" is an O(1) no-op and yields identical logits.
        assert_eq!(g.select_lora_adapter(Some("alpha")).unwrap(), id_alpha);
        let logits_alpha_noop = g.forward_logits(super::Input::Tokens(&toks), 1, toks.len()).unwrap();
        assert_eq!(logits_alpha_1, logits_alpha_noop);

        assert_eq!(g.select_lora_adapter(Some("beta")).unwrap(), id_beta);
        assert_eq!(g.active_adapter_id(), id_beta);
        assert_eq!(g.active_adapter_name(), Some("beta"));
        let logits_beta = g.forward_logits(super::Input::Tokens(&toks), 1, toks.len()).unwrap();

        assert_eq!(g.select_lora_adapter(Some("alpha")).unwrap(), id_alpha);
        let logits_alpha_2 = g.forward_logits(super::Input::Tokens(&toks), 1, toks.len()).unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        assert!(max_diff(&logits_base, &logits_alpha_1) > 1e-2, "alpha must differ from base");
        assert!(max_diff(&logits_base, &logits_beta) > 1e-2, "beta must differ from base");
        assert!(max_diff(&logits_alpha_1, &logits_beta) > 1e-2, "alpha must differ from beta");
        assert_eq!(logits_alpha_1, logits_alpha_2, "returning to alpha must be bit-exact");

        // 2. Prefix-cache isolation across adapters + cache hit preservation on return to "alpha"
        let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let prompt1: Vec<i32> = (0..20).map(|i| ((i * 19 + 5) % 384) as i32).collect();
        let mut prompt2 = prompt1.clone();
        prompt2.extend((0..8).map(|i| ((i * 23 + 11) % 384) as i32));

        // Cold reference (prefix cache disabled) for alpha, beta, base
        let mut g_cold = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &init_lora, &opts).unwrap();
        g_cold.set_gen_options(GenOptions { page_size: 4, kv_f32: true, ..Default::default() }).unwrap();
        g_cold.register_lora_adapter("alpha", &alpha_path).unwrap();
        g_cold.register_lora_adapter("beta", &beta_path).unwrap();

        g_cold.select_lora_adapter(Some("alpha")).unwrap();
        let cold_alpha_p2 = g_cold.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();
        g_cold.select_lora_adapter(Some("beta")).unwrap();
        let cold_beta_p2 = g_cold.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();
        g_cold.select_lora_adapter(None).unwrap();
        let cold_base_p2 = g_cold.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();

        // Warm run: populate cache under "alpha" with prompt1 (miss #1)
        g.select_lora_adapter(Some("alpha")).unwrap();
        let _ = g.generate_batch(std::slice::from_ref(&prompt1), 4, &greedy, 1, &[]).unwrap();
        let (h1, m1, _, _) = g.prefix_cache_stats();
        assert_eq!((h1, m1), (0, 1));

        // Switch to "beta" with prompt2 -> MUST MISS (no cross-contamination from alpha!) and match cold_beta_p2
        g.select_lora_adapter(Some("beta")).unwrap();
        let warm_beta_p2 = g.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();
        assert_eq!(warm_beta_p2[0].tokens, cold_beta_p2[0].tokens, "beta must not use alpha prefix cache");
        for (a, b) in warm_beta_p2[0].logprobs.iter().zip(&cold_beta_p2[0].logprobs) {
            assert!((a - b).abs() < 1e-5, "beta logprob mismatch: {a} vs {b}");
        }
        let (h2, m2, _, _) = g.prefix_cache_stats();
        assert_eq!((h2, m2), (0, 2), "beta must miss alpha's cached prefix");

        // Switch to base (None) with prompt2 -> MUST MISS and match cold_base_p2
        g.select_lora_adapter(None).unwrap();
        let warm_base_p2 = g.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();
        assert_eq!(warm_base_p2[0].tokens, cold_base_p2[0].tokens, "base must not use adapter prefix cache");
        let (h3, m3, _, _) = g.prefix_cache_stats();
        assert_eq!((h3, m3), (0, 3), "base must miss adapter cached prefixes");

        // Return to "alpha" with prompt2 -> MUST HIT alpha's cached prompt1 and match cold_alpha_p2 bit-exactly!
        g.select_lora_adapter(Some("alpha")).unwrap();
        let warm_alpha_p2 = g.generate_batch(std::slice::from_ref(&prompt2), 6, &greedy, 1, &[]).unwrap();
        assert_eq!(warm_alpha_p2[0].tokens, cold_alpha_p2[0].tokens, "alpha return must match cold reference");
        for (a, b) in warm_alpha_p2[0].logprobs.iter().zip(&cold_alpha_p2[0].logprobs) {
            assert!((a - b).abs() < 1e-5, "alpha return logprob mismatch: {a} vs {b}");
        }
        let (h4, m4, saved4, _) = g.prefix_cache_stats();
        assert_eq!((h4, m4), (1, 3), "returning to alpha must hit alpha's cached prefix");
        assert!(saved4 >= prompt1.len() as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn continuous_batching_chunked_prefill_staggered_admit_and_page_reclaim() {
        let w = gpu_tiny_weights(0, 73).unwrap();
        let lora = test_lora(&w.config, 74);
        let opts = GpuOptions { devices: vec![0], split: None, max_batch: 4, max_seq: 48, lm_chunk: 4, capacities: None, micro_batches: 1 };
        let mut g = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
        g.set_gen_options(GenOptions { page_size: 4, kv_f32: true, ..Default::default() }).unwrap();
        g.set_prefix_cache_config(8 * 1024 * 1024, 16, 4);
        let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

        let p0: Vec<i32> = (0..6).map(|i| ((i * 19 + 5) % 384) as i32).collect();
        let p1: Vec<i32> = (0..15).map(|i| ((i * 23 + 11) % 384) as i32).collect();
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[7, 13, 29]);

        // Reference outputs from standalone generate_batch (disable prefix cache momentarily for clean baseline)
        let ref0 = g.generate_batch(std::slice::from_ref(&p0), 10, &greedy, 1, &[]).unwrap().remove(0);
        let ref1 = g.generate_batch(std::slice::from_ref(&p1), 6, &greedy, 2, &[]).unwrap().remove(0);
        let ref2 = g.generate_batch(std::slice::from_ref(&p2), 5, &greedy, 3, &[]).unwrap().remove(0);
        g.clear_prefix_cache();

        // Start a continuous session with small prefill_chunk_tokens = 4 so p1 (15 tokens) requires
        // 4 interleaved chunked-prefill iterations while p0 keeps decoding 1 token per tick!
        let mut sess = g.start_continuous_session(4, 48, 4).unwrap();
        let total_pages = sess.num_pages();
        assert_eq!(sess.free_pages(), total_pages);

        let h0 = g.continuous_admit(&mut sess, p0.clone(), 10, greedy.clone(), 1, vec![]).unwrap();
        let mut out0 = Vec::new();
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        let mut h1: Option<usize> = None;
        let mut h2: Option<usize> = None;
        let mut ticks = 0usize;
        let mut p0_emitted_during_p1_prefill = 0usize;

        while !sess.is_empty() || h1.is_none() || h2.is_none() {
            ticks += 1;
            assert!(ticks < 64, "continuous batch session did not terminate");
            if ticks == 3 && h1.is_none() {
                assert!(g.continuous_can_admit(&sess, p1.len(), 6));
                h1 = Some(g.continuous_admit(&mut sess, p1.clone(), 6, greedy.clone(), 2, vec![]).unwrap());
            }
            let p1_prefilling = h1.is_some() && out1.is_empty();
            let evs = g.continuous_step(&mut sess).unwrap();
            for ev in evs {
                if ev.handle == h0 {
                    if p1_prefilling {
                        p0_emitted_during_p1_prefill += 1;
                    }
                    out0.push(ev.token);
                } else if Some(ev.handle) == h1 {
                    out1.push(ev.token);
                } else if Some(ev.handle) == h2 {
                    out2.push(ev.token);
                }
            }
            // Once h1 finishes, admit h2 (which shares p1 as prefix -> must hit prefix cache!)
            if h2.is_none() && out1.len() == 6 {
                h2 = Some(g.continuous_admit(&mut sess, p2.clone(), 5, greedy.clone(), 3, vec![]).unwrap());
            }
        }

        assert!(p0_emitted_during_p1_prefill >= 2, "p0 must keep decoding while p1 chunk-prefills (got {p0_emitted_during_p1_prefill})");
        assert_eq!(out0, ref0.tokens, "seq 0 continuous output must match generate_batch bit-exactly");
        assert_eq!(out1, ref1.tokens, "seq 1 continuous output must match generate_batch bit-exactly");
        assert_eq!(out2, ref2.tokens, "seq 2 continuous output (prefix-cached) must match generate_batch bit-exactly");
        assert_eq!(sess.free_pages(), total_pages, "all KV pages must be reclaimed after retirement");

        // Verify immediate page reclamation on early client disconnect/cancellation
        let hc = g.continuous_admit(&mut sess, p1.clone(), 8, greedy.clone(), 4, vec![]).unwrap();
        let _ = g.continuous_step(&mut sess).unwrap();
        assert!(sess.free_pages() < total_pages);
        g.continuous_retire(&mut sess, hc, false).unwrap();
        assert_eq!(sess.free_pages(), total_pages, "cancelled sequence must immediately reclaim KV pages");
    }
}
