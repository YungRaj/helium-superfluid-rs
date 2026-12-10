//! GPU inference kernels (`cpp/helium_decode.cu`, C ABI `cpp/helium_decode_api.h`): paged KV cache with
//! fused k-norm + RoPE append, split-K decode attention, tensor-core chunked prefill, GPU sampling with
//! log-probs. Spec and exact buffer layouts: `docs/decode_kernels.md`. Everything lives in the
//! `decode_gpu` module; without the `cuda` feature (or a CUDA device) every call reports "unsupported".

use crate::qlora::{ql_check_len, ql_rc, CudaBuf};
use std::ffi::c_void;

/// `HsfKvCache` (helium_decode_api.h): one layer's paged K/V pools + block table (device pointers).
/// Pool layout `[num_pages][n_kv_heads][page_size][head_dim]`; token `pos` of sequence `q` is in page
/// `block_table[q * bt_stride + pos / page_size]`, slot `pos % page_size`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsfKvCache {
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub block_table: *const i32,
    pub bt_stride: i32,
    pub page_size: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub dtype: i32,
    pub reserved: i32,
}

/// `HsfAttnBatch`: query rows. `kv_len[q]` counts the cache tokens of sequence `q` including this
/// call's rows; `cu_q = null` means one row per sequence at position `kv_len[q] - 1` (decode), else row
/// offsets `[n_seqs + 1]` of chunks appended at the end of each sequence.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsfAttnBatch {
    pub n_seqs: i32,
    pub n_q: i32,
    pub max_q: i32,
    pub reserved: i32,
    pub kv_len: *const i32,
    pub cu_q: *const i32,
}

/// `HsfSampleParams` (helium_core::SamplerConfig semantics + a Philox seed).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HsfSampleParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub reserved: i32,
    pub seed: u64,
}

impl HsfSampleParams {
    /// Greedy decoding (argmax of the raw logits, ties -> lowest id).
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0, reserved: 0, seed: 0 }
    }
    /// Same fields as `helium_core::SamplerConfig` (identical filter order and semantics) + a seed.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, repetition_penalty: f32, seed: u64) -> Self {
        Self { temperature, top_k: top_k.min(i32::MAX as usize) as i32, top_p, min_p, repetition_penalty, reserved: 0, seed }
    }
}

pub const HSF_KV_BF16: i32 = 0;
pub const HSF_KV_F32: i32 = 1;
pub const HSF_KV_FP8: i32 = 2;

/// Convert f32 to IEEE/OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, max=448.0, no Inf, NaN=0x7F/0xFF).
/// Uses exact round-to-nearest-even with saturation to +/-448.0 for overflow and Inf.
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let abs_u = u & 0x7FFF_FFFF;
    if abs_u > 0x7F80_0000 {
        return sign | 0x7F; // NaN
    }
    if abs_u >= 0x43E0_0000 {
        return sign | 0x7E; // >= 448.0 or Inf -> saturate
    }
    if abs_u >= 0x3C80_0000 {
        // Normal range: |x| >= 2^-6
        let mut packed = abs_u - (120 << 23);
        let lsb = (packed >> 20) & 1;
        packed += 0x7_FFFF + lsb;
        return sign | (packed >> 20) as u8;
    }
    // Subnormal / underflow range: |x| < 2^-6; step is 2^-9, midpoint to 0 is 2^-10 (0x3A800000)
    if abs_u <= 0x3A80_0000 {
        return sign; // ties to even (0)
    }
    let f32_exp = abs_u >> 23;
    let mant = (abs_u & 0x7F_FFFF) | 0x80_0000;
    let shift = 141 - f32_exp; // in [21, 24]
    let lsb = (mant >> shift) & 1;
    let round_bias = (1u32 << (shift - 1)) - 1 + lsb;
    sign | ((mant + round_bias) >> shift) as u8
}

/// Convert IEEE/OCP FP8 E4M3FN byte to f32 (exact for all finite values; preserves sign on 0 and NaN).
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0F) as u32;
    let man = (b & 0x07) as u32;
    if exp == 0 {
        let val = (man as f32) * 0.001953125f32; // man * 2^-9 (exact in f32)
        return if (b & 0x80) != 0 { -val } else { val };
    }
    if exp == 15 && man == 7 {
        return f32::from_bits(sign | 0x7FC0_0000); // NaN
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

unsafe extern "C" {
    pub fn hsf_rope_norm_inplace(x: *mut f32, row_stride: i64, b: *const HsfAttnBatch, n_heads: i32, head_dim: i32, norm_w: *const f32, eps: f32, inv_freq: *const f32) -> i32;
    pub fn hsf_kv_append(
        c: *const HsfKvCache, b: *const HsfAttnBatch, k: *const f32, k_row_stride: i64, v: *const f32, v_row_stride: i64, k_norm_w: *const f32, eps: f32,
        inv_freq: *const f32,
    ) -> i32;
    pub fn hsf_kv_copy_pages(c: *const HsfKvCache, src_pages: *const i32, dst_pages: *const i32, n_pages: i32) -> i32;
    /// `hsf_rope_norm_inplace(q)` + `hsf_kv_append(k, v)` in one launch (identical results).
    pub fn hsf_rope_append(
        q: *mut f32, q_row_stride: i64, n_heads: i32, q_norm_w: *const f32, c: *const HsfKvCache, b: *const HsfAttnBatch, k: *const f32, k_row_stride: i64,
        v: *const f32, v_row_stride: i64, k_norm_w: *const f32, eps: f32, inv_freq: *const f32,
    ) -> i32;
    /// CUDA Graph capture of the calling thread's current stream: 1 capturing, 0 unsupported, -1 error.
    pub fn hsf_graph_begin() -> i32;
    /// Executable graph handle, 0 if the capture failed (nothing captured ran; re-run eagerly).
    pub fn hsf_graph_end() -> u64;
    pub fn hsf_graph_launch(exec: u64) -> i32;
    pub fn hsf_graph_free(exec: u64);
    pub fn hsf_attn_pick_splits(n_q: i32, n_heads: i32, n_kv_heads: i32, max_kv_len: i32) -> i32;
    pub fn hsf_attn_workspace_bytes(n_q: i32, n_heads: i32, head_dim: i32, num_splits: i32) -> u64;
    pub fn hsf_attn_decode(
        c: *const HsfKvCache, b: *const HsfAttnBatch, q: *const f32, q_row_stride: i64, out: *mut f32, out_row_stride: i64, lse: *mut f32, n_heads: i32,
        scale: f32, num_splits: i32, workspace: *mut c_void, workspace_bytes: u64,
    ) -> i32;
    pub fn hsf_attn_prefill(
        c: *const HsfKvCache, b: *const HsfAttnBatch, q: *const f32, q_row_stride: i64, out: *mut f32, out_row_stride: i64, lse: *mut f32, n_heads: i32,
        scale: f32,
    ) -> i32;
    pub fn hsf_sample(
        logits: *const f32, row_stride: i64, n_rows: i32, vocab: i32, p: *const HsfSampleParams, hist: *const i32, hist_stride: i32, hist_len: *const i32,
        stream: *const i32, step: *const i32, tokens_out: *mut i32, logprob_out: *mut f32, logprob_sampled_out: *mut f32, kept_out: *mut i32,
        block_threads: i32,
    ) -> i32;
    pub fn hsf_token_logprobs(logits: *const f32, row_stride: i64, n_rows: i32, vocab: i32, tokens: *const i32, temperature: f32, out: *mut f32) -> i32;
    /// 1 = ran (see [`DECODE_SELFTEST_NAMES`]), 0 = unsupported, -1 = error.
    pub fn hsf_decode_selftest(seed: u64, errs_out: *mut f32) -> i32;
    pub fn hsf_decode_bench(
        n_seqs: i32, ctx_len: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, prefill_len: i32, vocab: i32, iters: i32, ms_out: *mut f32,
    ) -> i32;
}

/// Number of values written by [`decode_selftest`].
pub const DECODE_SELFTEST_N: usize = 22;
/// Slot names (same order as `HSF_DA_ST_*` in helium_decode_api.h).
pub const DECODE_SELFTEST_NAMES: [&str; DECODE_SELFTEST_N] = [
    "rope_q", "append_k_f32", "append_v_f32", "append_k_bf16", "append_v_bf16", "decode", "decode_lse", "split_consist", "prefill_simt",
    "prefill_mma", "prefill_lse", "page_copy", "philox_kat", "greedy_bad", "kept_bad", "outside", "token_mismatch", "logprob", "token_logprob",
    "chi2_z", "determinism", "all_pass",
];
/// Pass thresholds for slots `0..N-1` (strictly below; -1 = not applicable on this device).
pub const DECODE_SELFTEST_TOLS: [f32; DECODE_SELFTEST_N - 1] =
    [1e-5, 1e-5, 1e-30, 5e-3, 1e-30, 2e-5, 1e-4, 1e-5, 2e-5, 1e-2, 1e-3, 0.5, 0.5, 0.5, 0.5, 0.5, 3.0, 1e-4, 1e-4, 5.0, 0.5];

/// KV cache element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Bf16,
    F32,
    Fp8,
}

impl KvDtype {
    pub fn code(self) -> i32 {
        match self {
            KvDtype::Bf16 => HSF_KV_BF16,
            KvDtype::F32 => HSF_KV_F32,
            KvDtype::Fp8 => HSF_KV_FP8,
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            KvDtype::Bf16 => 2,
            KvDtype::F32 => 4,
            KvDtype::Fp8 => 1,
        }
    }
}

// ---------------------------------------------------------------------- host page table ----

/// Host-side page allocator and block tables for the paged KV cache (pure CPU bookkeeping, the
/// same for every layer). Supports prefix sharing: [`KvPageTable::fork`] shares the full pages of a
/// prefix (reference counted, never written again because appends only touch positions >= len)
/// and gives the child a private copy of a partially filled last page.
#[derive(Clone, Debug)]
pub struct KvPageTable {
    page_size: usize,
    free: Vec<i32>,
    refcnt: Vec<u32>,
    seqs: Vec<Option<(Vec<i32>, usize)>>,
}

impl KvPageTable {
    pub fn new(num_pages: usize, page_size: usize) -> Result<Self, String> {
        if !page_size.is_power_of_two() || page_size > 1024 {
            return Err(format!("page_size {page_size} must be a power of two <= 1024"));
        }
        if num_pages > i32::MAX as usize {
            return Err("too many pages".into());
        }
        Ok(Self { page_size, free: (0..num_pages as i32).rev().collect(), refcnt: vec![0; num_pages], seqs: Vec::new() })
    }
    pub fn page_size(&self) -> usize {
        self.page_size
    }
    pub fn num_pages(&self) -> usize {
        self.refcnt.len()
    }
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }
    fn alloc_page(&mut self) -> Result<i32, String> {
        let p = self.free.pop().ok_or_else(|| "KV cache out of pages".to_string())?;
        self.refcnt[p as usize] = 1;
        Ok(p)
    }
    fn release(&mut self, p: i32) {
        let r = &mut self.refcnt[p as usize];
        *r -= 1;
        if *r == 0 {
            self.free.push(p);
        }
    }
    fn seq(&self, s: usize) -> Result<&(Vec<i32>, usize), String> {
        self.seqs.get(s).and_then(|x| x.as_ref()).ok_or_else(|| format!("unknown sequence {s}"))
    }
    /// New empty sequence; returns its id (ids of freed sequences are reused).
    pub fn add_seq(&mut self) -> usize {
        if let Some(i) = self.seqs.iter().position(|s| s.is_none()) {
            self.seqs[i] = Some((Vec::new(), 0));
            i
        } else {
            self.seqs.push(Some((Vec::new(), 0)));
            self.seqs.len() - 1
        }
    }
    /// Grows sequence `s` to `new_len` tokens (allocating pages); call before appending rows.
    pub fn grow(&mut self, s: usize, new_len: usize) -> Result<(), String> {
        let (have, len) = {
            let (p, l) = self.seq(s)?;
            (p.len(), *l)
        };
        if new_len < len {
            return Err(format!("grow: new length {new_len} < current {len}"));
        }
        let need = new_len.div_ceil(self.page_size);
        if need - have.min(need) > self.free.len() {
            return Err("KV cache out of pages".into());
        }
        let mut add = Vec::new();
        for _ in have..need {
            add.push(self.alloc_page()?);
        }
        let e = self.seqs[s].as_mut().unwrap();
        e.0.extend(add);
        e.1 = new_len;
        Ok(())
    }
    /// New sequence sharing the first `n_tokens` of `src`. Returns `(id, copies)`: `copies` are
    /// `(src_page, dst_page)` pairs that must be copied on the device for every layer
    /// ([`kv_copy_pages`]) before the child appends (at most one: the partial last page).
    pub fn fork(&mut self, src: usize, n_tokens: usize) -> Result<(usize, Vec<(i32, i32)>), String> {
        let (pages, len) = self.seq(src)?.clone();
        if n_tokens > len {
            return Err(format!("fork: {n_tokens} tokens > source length {len}"));
        }
        let full = n_tokens / self.page_size;
        let partial = n_tokens % self.page_size != 0;
        if partial && self.free.is_empty() {
            return Err("KV cache out of pages".into());
        }
        let mut mine: Vec<i32> = pages[..full].to_vec();
        for &p in &mine {
            self.refcnt[p as usize] += 1;
        }
        let mut copies = Vec::new();
        if partial {
            let d = self.alloc_page()?;
            copies.push((pages[full], d));
            mine.push(d);
        }
        let id = self.add_seq();
        self.seqs[id] = Some((mine, n_tokens));
        Ok((id, copies))
    }
    /// Releases a sequence's pages.
    pub fn free_seq(&mut self, s: usize) -> Result<(), String> {
        let (pages, _) = self.seqs.get_mut(s).and_then(|x| x.take()).ok_or_else(|| format!("unknown sequence {s}"))?;
        for p in pages {
            self.release(p);
        }
        Ok(())
    }
    pub fn len(&self, s: usize) -> Result<usize, String> {
        Ok(self.seq(s)?.1)
    }
    pub fn pages(&self, s: usize) -> Result<&[i32], String> {
        Ok(&self.seq(s)?.0)
    }
    /// Largest page count of the given sequences (minimum block-table stride).
    pub fn max_pages(&self, seqs: &[usize]) -> Result<usize, String> {
        let mut m = 1;
        for &s in seqs {
            m = m.max(self.seq(s)?.0.len());
        }
        Ok(m)
    }
    /// Block table `[seqs.len()][bt_stride]` (row i = seqs[i]; unused entries 0) for upload.
    pub fn block_table(&self, seqs: &[usize], bt_stride: usize) -> Result<Vec<i32>, String> {
        let mut t = vec![0i32; seqs.len() * bt_stride];
        for (i, &s) in seqs.iter().enumerate() {
            let p = &self.seq(s)?.0;
            if p.len() > bt_stride {
                return Err(format!("sequence {s} has {} pages > bt_stride {bt_stride}", p.len()));
            }
            t[i * bt_stride..i * bt_stride + p.len()].copy_from_slice(p);
        }
        Ok(t)
    }
    /// `kv_len` array (current lengths) for the given sequences.
    pub fn kv_lens(&self, seqs: &[usize]) -> Result<Vec<i32>, String> {
        seqs.iter().map(|&s| self.seq(s).map(|x| x.1 as i32)).collect()
    }
}

// ---------------------------------------------------------------------- device storage ----

/// One layer's pool in its element type.
pub enum KvPool {
    Bf16(CudaBuf<u16>),
    F32(CudaBuf<f32>),
    Fp8(CudaBuf<u8>),
}

impl KvPool {
    fn ptr(&self) -> *mut c_void {
        match self {
            KvPool::Bf16(b) => b.as_ptr() as *mut c_void,
            KvPool::F32(b) => b.as_ptr() as *mut c_void,
            KvPool::Fp8(b) => b.as_ptr() as *mut c_void,
        }
    }
}

/// Per-layer device K/V pools `[num_pages][n_kv_heads][page_size][head_dim]`.
pub struct PagedKvCudaCache {
    pub dtype: KvDtype,
    pub n_layers: usize,
    pub num_pages: usize,
    pub page_size: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub k: Vec<KvPool>,
    pub v: Vec<KvPool>,
}

impl PagedKvCudaCache {
    /// Allocates (uninitialized) pools for every layer.
    pub fn new(dtype: KvDtype, n_layers: usize, num_pages: usize, page_size: usize, n_kv_heads: usize, head_dim: usize) -> Result<Self, String> {
        if ![16, 32, 64, 128].contains(&head_dim) || !page_size.is_power_of_two() || page_size > 1024 || n_kv_heads == 0 {
            return Err(format!("unsupported KV cache shape (head_dim {head_dim}, page_size {page_size}, kv heads {n_kv_heads})"));
        }
        let elems = num_pages * n_kv_heads * page_size * head_dim;
        let mk = || -> Result<KvPool, String> {
            Ok(match dtype {
                KvDtype::Bf16 => KvPool::Bf16(CudaBuf::alloc(elems)?),
                KvDtype::F32 => KvPool::F32(CudaBuf::alloc(elems)?),
                KvDtype::Fp8 => KvPool::Fp8(CudaBuf::alloc(elems)?),
            })
        };
        let (mut k, mut v) = (Vec::with_capacity(n_layers), Vec::with_capacity(n_layers));
        for _ in 0..n_layers {
            k.push(mk()?);
            v.push(mk()?);
        }
        Ok(Self { dtype, n_layers, num_pages, page_size, n_kv_heads, head_dim, k, v })
    }
    /// Device bytes of all pools.
    pub fn bytes(&self) -> usize {
        2 * self.n_layers * self.num_pages * self.n_kv_heads * self.page_size * self.head_dim * self.dtype.bytes()
    }
    /// C view of layer `layer` with a device block table `[n_seqs][bt_stride]`. The caller keeps
    /// every page id in the table `< num_pages` (not checkable on the host).
    pub fn view(&self, layer: usize, block_table: &CudaBuf<i32>, bt_stride: usize) -> HsfKvCache {
        HsfKvCache {
            k: self.k[layer].ptr(),
            v: self.v[layer].ptr(),
            block_table: block_table.as_ptr(),
            bt_stride: bt_stride as i32,
            page_size: self.page_size as i32,
            n_kv_heads: self.n_kv_heads as i32,
            head_dim: self.head_dim as i32,
            dtype: self.dtype.code(),
            reserved: 0,
        }
    }
}

/// Device copy of a query-row batch descriptor.
pub struct AttnBatchBufs {
    pub kv_len: CudaBuf<i32>,
    pub cu_q: Option<CudaBuf<i32>>,
    pub n_seqs: usize,
    pub n_q: usize,
    pub max_q: usize,
}

impl AttnBatchBufs {
    /// Decode batch: one row per sequence (at position `kv_len[q] - 1`).
    pub fn decode(kv_len: &[i32]) -> Result<Self, String> {
        Ok(Self { kv_len: CudaBuf::from_slice(kv_len)?, cu_q: None, n_seqs: kv_len.len(), n_q: kv_len.len(), max_q: 1 })
    }
    /// Chunked batch: `q_lens[q]` rows appended at the end of sequence `q` (`q_lens[q] <= kv_len[q]`).
    pub fn chunked(kv_len: &[i32], q_lens: &[i32]) -> Result<Self, String> {
        if kv_len.len() != q_lens.len() {
            return Err("chunked batch: kv_len / q_lens length mismatch".into());
        }
        let mut cu = vec![0i32; q_lens.len() + 1];
        for (i, (&ql, &kl)) in q_lens.iter().zip(kv_len).enumerate() {
            if ql < 0 || ql > kl {
                return Err(format!("chunked batch: sequence {i} has {ql} rows but kv_len {kl}"));
            }
            cu[i + 1] = cu[i] + ql;
        }
        let max_q = q_lens.iter().copied().max().unwrap_or(1).max(1) as usize;
        Ok(Self { kv_len: CudaBuf::from_slice(kv_len)?, cu_q: Some(CudaBuf::from_slice(&cu)?), n_seqs: kv_len.len(), n_q: cu[q_lens.len()] as usize, max_q })
    }
    pub fn raw(&self) -> HsfAttnBatch {
        HsfAttnBatch {
            n_seqs: self.n_seqs as i32,
            n_q: self.n_q as i32,
            max_q: self.max_q as i32,
            reserved: 0,
            kv_len: self.kv_len.as_ptr(),
            cu_q: self.cu_q.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        }
    }
}

fn opt_ptr(b: Option<&CudaBuf<f32>>) -> *const f32 {
    b.map_or(std::ptr::null(), |x| x.as_ptr())
}
fn opt_mut(b: Option<&mut CudaBuf<f32>>) -> *mut f32 {
    b.map_or(std::ptr::null_mut(), |x| x.as_mut_ptr())
}
fn need_rows(n_rows: usize, stride: usize, width: usize) -> usize {
    if n_rows == 0 { 0 } else { (n_rows - 1) * stride + width }
}

// ---------------------------------------------------------------------- safe wrappers ----

/// In-place q RMSNorm (optional) + RoPE for every row of `b` (`x` rows `[n_q][row_stride]`).
#[allow(clippy::too_many_arguments)]
pub fn rope_norm_inplace(
    x: &mut CudaBuf<f32>, row_stride: usize, b: &AttnBatchBufs, n_heads: usize, head_dim: usize, norm_w: Option<&CudaBuf<f32>>, eps: f32,
    inv_freq: &CudaBuf<f32>,
) -> Result<(), String> {
    ql_check_len(x, need_rows(b.n_q, row_stride, n_heads * head_dim), "rope x")?;
    ql_check_len(inv_freq, head_dim / 2, "inv_freq")?;
    if let Some(w) = norm_w {
        ql_check_len(w, head_dim, "q_norm")?;
    }
    let raw = b.raw();
    ql_rc(
        unsafe { hsf_rope_norm_inplace(x.as_mut_ptr(), row_stride as i64, &raw, n_heads as i32, head_dim as i32, opt_ptr(norm_w), eps, inv_freq.as_ptr()) },
        "rope_norm_inplace",
    )
}

/// Appends the rows' K (k-norm + RoPE, fused) and V to the paged cache layer `c`.
#[allow(clippy::too_many_arguments)]
pub fn kv_append(
    c: &HsfKvCache, b: &AttnBatchBufs, k: &CudaBuf<f32>, k_row_stride: usize, v: &CudaBuf<f32>, v_row_stride: usize, k_norm_w: Option<&CudaBuf<f32>>,
    eps: f32, inv_freq: &CudaBuf<f32>,
) -> Result<(), String> {
    let w = (c.n_kv_heads * c.head_dim) as usize;
    ql_check_len(k, need_rows(b.n_q, k_row_stride, w), "append k")?;
    ql_check_len(v, need_rows(b.n_q, v_row_stride, w), "append v")?;
    ql_check_len(inv_freq, c.head_dim as usize / 2, "inv_freq")?;
    let raw = b.raw();
    ql_rc(
        unsafe { hsf_kv_append(c, &raw, k.as_ptr(), k_row_stride as i64, v.as_ptr(), v_row_stride as i64, opt_ptr(k_norm_w), eps, inv_freq.as_ptr()) },
        "kv_append",
    )
}

/// Copies pages `src[i] -> dst[i]` (K and V) of one layer.
pub fn kv_copy_pages(c: &HsfKvCache, src: &CudaBuf<i32>, dst: &CudaBuf<i32>, n: usize) -> Result<(), String> {
    ql_check_len(src, n, "src pages")?;
    ql_check_len(dst, n, "dst pages")?;
    ql_rc(unsafe { hsf_kv_copy_pages(c, src.as_ptr(), dst.as_ptr(), n as i32) }, "kv_copy_pages")
}

/// Recommended flash-decoding split count for this device.
pub fn attn_pick_splits(n_q: usize, n_heads: usize, n_kv_heads: usize, max_kv_len: usize) -> usize {
    (unsafe { hsf_attn_pick_splits(n_q as i32, n_heads as i32, n_kv_heads as i32, max_kv_len.min(i32::MAX as usize) as i32) }).max(1) as usize
}
/// Workspace bytes for [`attn_decode`] with `num_splits`.
pub fn attn_workspace_bytes(n_q: usize, n_heads: usize, head_dim: usize, num_splits: usize) -> usize {
    (unsafe { hsf_attn_workspace_bytes(n_q as i32, n_heads as i32, head_dim as i32, num_splits as i32) }) as usize
}

/// Decode attention (`q`/`out` rows `[n_q][stride]`, `lse` `[n_q][n_heads]`).
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    c: &HsfKvCache, b: &AttnBatchBufs, q: &CudaBuf<f32>, q_row_stride: usize, out: &mut CudaBuf<f32>, out_row_stride: usize,
    lse: Option<&mut CudaBuf<f32>>, n_heads: usize, scale: f32, num_splits: usize, workspace: Option<&mut CudaBuf<u8>>,
) -> Result<(), String> {
    let w = n_heads * c.head_dim as usize;
    ql_check_len(q, need_rows(b.n_q, q_row_stride, w), "attn q")?;
    ql_check_len(out, need_rows(b.n_q, out_row_stride, w), "attn out")?;
    if let Some(l) = lse.as_deref() {
        ql_check_len(l, b.n_q * n_heads, "attn lse")?;
    }
    let need = attn_workspace_bytes(b.n_q, n_heads, c.head_dim as usize, num_splits);
    let (wp, wb) = match workspace {
        Some(ws) => {
            ql_check_len(ws, need, "attn workspace")?;
            (ws.as_mut_ptr() as *mut c_void, ws.len() as u64)
        }
        None if need == 0 => (std::ptr::null_mut(), 0),
        None => return Err(format!("attn_decode: {num_splits} splits need a {need}-byte workspace")),
    };
    let raw = b.raw();
    ql_rc(
        unsafe {
            hsf_attn_decode(
                c, &raw, q.as_ptr(), q_row_stride as i64, out.as_mut_ptr(), out_row_stride as i64, opt_mut(lse), n_heads as i32, scale, num_splits as i32, wp,
                wb,
            )
        },
        "attn_decode",
    )
}

/// Chunked prefill attention (tensor cores on sm_80+ for head_dim 64/128). Row strides % 4 == 0.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill(
    c: &HsfKvCache, b: &AttnBatchBufs, q: &CudaBuf<f32>, q_row_stride: usize, out: &mut CudaBuf<f32>, out_row_stride: usize,
    lse: Option<&mut CudaBuf<f32>>, n_heads: usize, scale: f32,
) -> Result<(), String> {
    let w = n_heads * c.head_dim as usize;
    ql_check_len(q, need_rows(b.n_q, q_row_stride, w), "prefill q")?;
    ql_check_len(out, need_rows(b.n_q, out_row_stride, w), "prefill out")?;
    if let Some(l) = lse.as_deref() {
        ql_check_len(l, b.n_q * n_heads, "prefill lse")?;
    }
    let raw = b.raw();
    ql_rc(
        unsafe { hsf_attn_prefill(c, &raw, q.as_ptr(), q_row_stride as i64, out.as_mut_ptr(), out_row_stride as i64, opt_mut(lse), n_heads as i32, scale) },
        "attn_prefill",
    )
}

/// Token history for the repetition penalty: `tokens [n_rows][stride]`, `lens [n_rows]`.
pub struct SampleHistory<'a> {
    pub tokens: &'a CudaBuf<i32>,
    pub stride: usize,
    pub lens: &'a CudaBuf<i32>,
}

/// Optional sampling outputs.
#[derive(Default)]
pub struct SampleOutputs<'a> {
    /// log softmax(logits / T)[token] of the raw logits (policy log-prob for GRPO).
    pub logprob: Option<&'a mut CudaBuf<f32>>,
    /// log-probability under the final (penalized, truncated, renormalized) distribution.
    pub logprob_sampled: Option<&'a mut CudaBuf<f32>>,
    /// Size of the final candidate set.
    pub kept: Option<&'a mut CudaBuf<i32>>,
}

/// Samples one token per row of `logits [n_rows][row_stride]`. `stream`/`step` select the Philox
/// counter per row (defaults: row index / 0). `block_threads` 0 = 1024.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    logits: &CudaBuf<f32>, row_stride: usize, n_rows: usize, vocab: usize, p: &HsfSampleParams, hist: Option<SampleHistory<'_>>,
    stream: Option<&CudaBuf<i32>>, step: Option<&CudaBuf<i32>>, tokens: &mut CudaBuf<i32>, outs: SampleOutputs<'_>, block_threads: usize,
) -> Result<(), String> {
    ql_check_len(logits, need_rows(n_rows, row_stride, vocab), "logits")?;
    ql_check_len(tokens, n_rows, "tokens")?;
    let (hp, hs, hl) = match &hist {
        Some(h) => {
            ql_check_len(h.lens, n_rows, "history lens")?;
            ql_check_len(h.tokens, n_rows * h.stride, "history")?;
            (h.tokens.as_ptr(), h.stride as i32, h.lens.as_ptr())
        }
        None => (std::ptr::null(), 0, std::ptr::null()),
    };
    for (b, name) in [(stream, "stream"), (step, "step")] {
        if let Some(b) = b {
            ql_check_len(b, n_rows, name)?;
        }
    }
    if let Some(b) = outs.logprob.as_deref() {
        ql_check_len(b, n_rows, "logprob")?;
    }
    if let Some(b) = outs.logprob_sampled.as_deref() {
        ql_check_len(b, n_rows, "logprob_sampled")?;
    }
    if let Some(b) = outs.kept.as_deref() {
        ql_check_len(b, n_rows, "kept")?;
    }
    let kept = outs.kept.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    ql_rc(
        unsafe {
            hsf_sample(
                logits.as_ptr(), row_stride as i64, n_rows as i32, vocab as i32, p, hp, hs, hl, stream.map_or(std::ptr::null(), |b| b.as_ptr()),
                step.map_or(std::ptr::null(), |b| b.as_ptr()), tokens.as_mut_ptr(), opt_mut(outs.logprob), opt_mut(outs.logprob_sampled), kept,
                block_threads as i32,
            )
        },
        "sample",
    )
}

/// `out[r] = log softmax(logits[r] / T)[tokens[r]]` (T <= 0 -> 1).
pub fn token_logprobs(
    logits: &CudaBuf<f32>, row_stride: usize, n_rows: usize, vocab: usize, tokens: &CudaBuf<i32>, temperature: f32, out: &mut CudaBuf<f32>,
) -> Result<(), String> {
    ql_check_len(logits, need_rows(n_rows, row_stride, vocab), "logits")?;
    ql_check_len(tokens, n_rows, "tokens")?;
    ql_check_len(out, n_rows, "out")?;
    ql_rc(
        unsafe { hsf_token_logprobs(logits.as_ptr(), row_stride as i64, n_rows as i32, vocab as i32, tokens.as_ptr(), temperature, out.as_mut_ptr()) },
        "token_logprobs",
    )
}

/// GPU self-test vs host fp64 references. `Ok(None)` if unsupported here.
pub fn decode_selftest(seed: u64) -> Result<Option<[f32; DECODE_SELFTEST_N]>, String> {
    let mut e = [0.0f32; DECODE_SELFTEST_N];
    match unsafe { hsf_decode_selftest(seed, e.as_mut_ptr()) } {
        1 => Ok(Some(e)),
        0 => Ok(None),
        _ => Err("decode self-test failed (allocation or kernel error)".into()),
    }
}

/// Micro-benchmark (ms per call): `[kv append, decode auto splits, decode 1 split, q norm+rope,
/// prefill, sample (filters + penalty), greedy, token logprobs]`, -1 = skipped. `Ok(None)` if unsupported.
#[allow(clippy::too_many_arguments)]
pub fn decode_bench(
    n_seqs: usize, ctx_len: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, prefill_len: usize, vocab: usize, iters: usize,
) -> Result<Option<[f32; 8]>, String> {
    let mut ms = [-1.0f32; 8];
    let rc = unsafe {
        hsf_decode_bench(
            n_seqs as i32, ctx_len as i32, n_heads as i32, n_kv_heads as i32, head_dim as i32, prefill_len as i32, vocab as i32, iters as i32, ms.as_mut_ptr(),
        )
    };
    match rc {
        1 => Ok(Some(ms)),
        0 => Ok(None),
        _ => Err("decode benchmark failed".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_struct_layouts() {
        assert_eq!(std::mem::size_of::<HsfKvCache>(), 48);
        assert_eq!(std::mem::size_of::<HsfAttnBatch>(), 32);
        assert_eq!(std::mem::size_of::<HsfSampleParams>(), 32);
        assert_eq!(std::mem::offset_of!(HsfSampleParams, seed), 24);
        assert_eq!(std::mem::offset_of!(HsfAttnBatch, kv_len), 16);
    }

    #[test]
    fn decode_selftest_runs_or_reports_unsupported() {
        match decode_selftest(11) {
            Ok(None) => {}
            Ok(Some(e)) => {
                for i in 0..DECODE_SELFTEST_N - 1 {
                    assert!(e[i] < DECODE_SELFTEST_TOLS[i] || e[i] == -1.0, "{} = {} (tol {})", DECODE_SELFTEST_NAMES[i], e[i], DECODE_SELFTEST_TOLS[i]);
                }
                assert_eq!(e[DECODE_SELFTEST_N - 1], 1.0);
            }
            Err(e) => panic!("{e}"),
        }
        assert_eq!(attn_workspace_bytes(4, 8, 128, 1), 0);
        assert_eq!(attn_workspace_bytes(4, 8, 128, 3), 4 * 8 * 3 * 130 * 4);
        assert!(attn_pick_splits(4, 8, 2, 4096) >= 1);
        if !cfg!(feature = "cuda") {
            assert!(decode_bench(2, 64, 8, 2, 128, 16, 1000, 1).unwrap().is_none());
        }
    }

    #[test]
    fn page_table_grow_fork_free() {
        let mut t = KvPageTable::new(10, 4).unwrap();
        let a = t.add_seq();
        t.grow(a, 10).unwrap(); // 3 pages
        assert_eq!(t.pages(a).unwrap().len(), 3);
        assert_eq!(t.free_pages(), 7);
        // fork at 10 tokens: 2 full pages shared, partial third page copied
        let (b, copies) = t.fork(a, 10).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].0, t.pages(a).unwrap()[2]);
        assert_eq!(&t.pages(b).unwrap()[..2], &t.pages(a).unwrap()[..2]);
        assert_ne!(t.pages(b).unwrap()[2], t.pages(a).unwrap()[2]);
        assert_eq!(t.free_pages(), 6);
        // fork at a page boundary: no copy
        let (c, copies) = t.fork(a, 8).unwrap();
        assert!(copies.is_empty());
        assert_eq!(t.len(c).unwrap(), 8);
        t.grow(c, 9).unwrap(); // new private page
        assert_eq!(t.free_pages(), 5);
        let bt = t.block_table(&[a, b, c], 4).unwrap();
        assert_eq!(bt.len(), 12);
        assert_eq!(&bt[0..3], t.pages(a).unwrap());
        assert_eq!(t.kv_lens(&[a, b, c]).unwrap(), vec![10, 10, 9]);
        // shared pages survive until the last owner is freed
        t.free_seq(a).unwrap();
        assert_eq!(t.free_pages(), 6); // only a's private third page returned
        t.free_seq(b).unwrap();
        assert_eq!(t.free_pages(), 7);
        t.free_seq(c).unwrap();
        assert_eq!(t.free_pages(), 10);
        assert!(t.grow(c, 1).is_err());
        let d = t.add_seq();
        assert_eq!(d, 0); // id reuse
        assert!(t.grow(d, 41).is_err()); // 11 pages > 10
        assert!(t.grow(d, 40).is_ok());
        assert!(t.block_table(&[d], 4).is_err());
    }

    #[test]
    fn fp8_e4m3fn_roundtrip_and_boundaries() {
        assert_eq!(KvDtype::Fp8.code(), HSF_KV_FP8);
        assert_eq!(KvDtype::Fp8.bytes(), 1);
        // Exhaustive round-trip over all 256 FP8 E4M3FN encodings.
        for b in 0u8..=255 {
            let f = fp8_e4m3fn_to_f32(b);
            if (b & 0x7F) == 0x7F {
                assert!(f.is_nan(), "byte 0x{b:02x} should decode to NaN");
                assert_eq!(f32_to_fp8_e4m3fn(f), b);
            } else {
                assert!(f.is_finite(), "byte 0x{b:02x} should decode to finite");
                assert_eq!(f32_to_fp8_e4m3fn(f), b, "roundtrip failed for 0x{b:02x} ({f})");
            }
        }
        // Key exact values
        assert_eq!(fp8_e4m3fn_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0);
        // Saturation & Inf
        assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(500.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3fn(f32::NEG_INFINITY), 0xFE);
        // RNE ties-to-even (normal & subnormal)
        assert_eq!(f32_to_fp8_e4m3fn(432.0), 0x7E); // midpoint 416 (odd) / 448 (even) -> 448
        assert_eq!(f32_to_fp8_e4m3fn(400.0), 0x7C); // midpoint 384 (even) / 416 (odd) -> 384
        assert_eq!(f32_to_fp8_e4m3fn(0.5 / 512.0), 0x00); // midpoint 0 (even) / 1 -> 0
        assert_eq!(f32_to_fp8_e4m3fn(1.5 / 512.0), 0x02); // midpoint 1 / 2 (even) -> 2
        assert_eq!(f32_to_fp8_e4m3fn(2.5 / 512.0), 0x02); // midpoint 2 (even) / 3 -> 2
        assert_eq!(f32_to_fp8_e4m3fn(7.5 / 512.0), 0x08); // subnormal -> min normal
    }

    #[test]
    fn batch_descriptors_validate() {
        // Without CUDA the device upload fails; with CUDA the shapes are checked.
        match AttnBatchBufs::chunked(&[5, 3], &[2, 3]) {
            Ok(b) => {
                assert_eq!((b.n_seqs, b.n_q, b.max_q), (2, 5, 3));
                assert!(AttnBatchBufs::chunked(&[2], &[3]).is_err());
            }
            Err(e) => assert!(!cfg!(feature = "cuda") || e.contains("CUDA"), "{e}"),
        }
    }
}
