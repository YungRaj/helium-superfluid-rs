//! Device abstraction for the GPU trainer.
//!
//! The trainer ([`super::GpuQwen3Moe`]) is written once against [`Backend`], a 1:1 mirror of the CUDA C
//! ABI (`helium_qlora_api.h` + `helium_moe_ops_api.h`): raw device addresses ([`DPtr`]), an explicit
//! *current device*, and kernels that operate on the current device. Two implementations:
//!
//! * [`super::cuda::CudaBackend`] (feature `cuda`): the real kernels through FFI.
//! * [`super::host::HostBackend`]: a CPU emulation with any number of *virtual devices* whose memory is
//!   host memory. Every kernel argument is checked to be an allocation on the current device, and peer
//!   copies are checked against their source/destination devices, so the multi-GPU plumbing, the
//!   recomputation schedule and all orchestration are exercised (and compared with the CPU reference
//!   model) by `cargo test` on machines without a GPU.

use crate::weights::WeightQuantFormat;

/// A device address (0 = null). Byte offsets are added directly (`p + off`).
pub type DPtr = u64;

/// Device view of one sparse MoE block (mirrors `HsfMoeWeights`): bf16 router `[E, H]`, quantized experts
/// stored contiguously (NF4: codes `[E][out*in/2]` u8 + scales `[E][out*in/64]` f32; MXFP4: codes
/// `[E][out*in/2]` u8 + E8M0 scales `[E][out*in/32]` u8).
#[derive(Clone, Copy, Debug)]
pub struct MoeDev {
    pub hidden: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub norm_topk: bool,
    pub quant: WeightQuantFormat,
    pub router: DPtr,
    pub gate_codes: DPtr,
    pub gate_scales: DPtr,
    pub up_codes: DPtr,
    pub up_scales: DPtr,
    pub down_codes: DPtr,
    pub down_scales: DPtr,
}

/// Expert LoRA of one MoE layer: projection j (0 gate, 1 up, 2 down) of expert e has
/// `A = a[j] + e * astride[j] * 4` bytes (`[r, in]` f32) and `B = b[j] + e * bstride[j] * 4` (`[out, r]`);
/// `ga` / `gb` gradient accumulators with the same layout; `ws` the extra workspace
/// ([`Backend::moe_lora_ws_bytes`]).
#[derive(Clone, Copy, Debug)]
pub struct MoeLoraDev {
    pub r: usize,
    pub scale: f32,
    pub a: [DPtr; 3],
    pub b: [DPtr; 3],
    pub ga: [DPtr; 3],
    pub gb: [DPtr; 3],
    pub astride: [usize; 3],
    pub bstride: [usize; 3],
    pub ws: DPtr,
}

/// AdamW hyper-parameters of one step (bias corrections precomputed by the caller).
#[derive(Clone, Copy, Debug)]
pub struct AdamArgs {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub bc1: f32,
    pub bc2: f32,
    /// Gradient multiplier (clip coefficient).
    pub gscale: f32,
}

pub type BResult<T = ()> = Result<T, String>;

/// Device operations used by the trainer. All pointers must live on the current device unless stated
/// otherwise; shapes follow the C ABI documentation (row-major, f32 activations).
#[allow(clippy::too_many_arguments)]
pub trait Backend {
    fn name(&self) -> String;
    /// Whether kernels compute in full f32 (host emulation) or with bf16 tensor cores (CUDA).
    fn is_exact(&self) -> bool;
    fn device_count(&self) -> usize;
    fn set_device(&self, dev: usize) -> BResult;
    /// (free, total) bytes of device `dev`.
    fn mem_info(&self, dev: usize) -> BResult<(u64, u64)>;
    /// Allocate on the current device (contents undefined).
    fn alloc(&self, bytes: usize) -> BResult<DPtr>;
    /// Free an allocation (any device).
    fn free(&self, p: DPtr);
    fn h2d(&self, dst: DPtr, src: &[u8]) -> BResult;
    fn d2h(&self, dst: &mut [u8], src: DPtr) -> BResult;
    fn memset0(&self, p: DPtr, bytes: usize) -> BResult;
    fn copy_d2d(&self, dst: DPtr, src: DPtr, bytes: usize) -> BResult;
    /// Copy between devices (`dst` on `dst_dev`, `src` on `src_dev`); synchronous.
    fn copy_peer(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult;
    fn sync(&self) -> BResult;

    // ---- QLoRA / MoE kernels (helium_qlora_api.h)
    fn nf4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult;
    fn nf4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult;
    /// OCP MXFP4 (`E2M1` + `E8M0` block-32) forward: `Y[m, out] (+)= X[m, inp] @ W^T`.
    fn mxfp4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult;
    /// OCP MXFP4 (`E2M1` + `E8M0` block-32) backward: `dX[m, inp] (+)= dY[m, out] @ W`.
    fn mxfp4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult;
    fn lora_fwd(&self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, y: DPtr, m: usize, inp: usize, out: usize, r: usize, scale: f32) -> BResult;
    fn lora_bwd(
        &self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, dy: DPtr, dtmp: DPtr, dx: DPtr, da: DPtr, db: DPtr, m: usize, inp: usize, out: usize, r: usize,
        scale: f32,
    ) -> BResult;
    fn moe_ws_bytes(&self, w: &MoeDev, tokens: usize) -> usize;
    /// Extra workspace of the expert-LoRA MoE path.
    fn moe_lora_ws_bytes(&self, w: &MoeDev, r: usize, tokens: usize) -> usize {
        super::plan::moe_lora_ws_bytes(tokens * w.top_k, w.inter, r)
    }
    /// `lora`: optional expert LoRA (forward state saved in `lora.ws`).
    fn moe_fwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, y: DPtr, tokens: usize, acc: bool) -> BResult;
    /// `x`: the forward input (needed for the expert-LoRA A gradients). LoRA grads accumulate into `lora.ga/gb`.
    fn moe_bwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, dy: DPtr, dx: DPtr, tokens: usize, acc: bool) -> BResult;
    /// Expert ids `[tokens * top_k]` (descending routing probability) selected by the last `moe_fwd` on `ws`.
    fn moe_topk(&self, w: &MoeDev, ws: DPtr, tokens: usize) -> BResult<Vec<i32>>;

    // ---- training runtime kernels (helium_moe_ops_api.h)
    /// Causal GQA flash attention; `doc_ids` (`0` = standard causal, else `[b, t]` i32 device buffer
    /// blocking attention across distinct document IDs for packed CPT/SFT).
    fn attn_fwd(&self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, b: usize, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, doc_ids: DPtr) -> BResult;
    fn attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, dq: DPtr, dk: DPtr, dv: DPtr, dbuf: DPtr, b: usize, t: usize, nh: usize,
        nkv: usize, hd: usize, scale: f32, doc_ids: DPtr,
    ) -> BResult;
    fn embed(&self, table: DPtr, tokens: DPtr, x: DPtr, n: usize, hidden: usize, vocab: usize) -> BResult;
    fn rmsnorm_fwd(&self, x: DPtr, w: DPtr, y: DPtr, rows: usize, dim: usize, eps: f32) -> BResult;
    fn rmsnorm_bwd(&self, x: DPtr, w: DPtr, dy: DPtr, dx: DPtr, rows: usize, dim: usize, eps: f32, acc: bool) -> BResult;
    fn headnorm_rope_fwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, out: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult;
    fn headnorm_rope_bwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, dout: DPtr, draw: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult;
    fn add_bias(&self, y: DPtr, b: DPtr, rows: usize, dim: usize) -> BResult;
    fn swiglu_fwd(&self, g: DPtr, u: DPtr, act: DPtr, n: usize) -> BResult;
    fn swiglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult;
    fn lm_logits(&self, hn: DPtr, w: DPtr, logits: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize) -> BResult;
    fn lm_dx(&self, dlogits: DPtr, w: DPtr, dhn: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize, acc: bool) -> BResult;
    fn ce_rows(&self, logits: DPtr, targets: DPtr, weights: DPtr, lse: DPtr, logp: DPtr, rows: usize, vocab: usize, write_grad: bool) -> BResult;
    /// Sum of squares (fp64). `scratch`: >= [`SUMSQ_SCRATCH_BYTES`] on the current device.
    fn sumsq(&self, x: DPtr, n: usize, scratch: DPtr) -> BResult<f64>;
    fn adamw(&self, p: DPtr, g: DPtr, m: DPtr, v: DPtr, n: usize, a: &AdamArgs) -> BResult;

    // ---- generation kernels (helium_decode_api.h): paged KV cache, decode / prefill attention, sampling
    /// Per-head RMSNorm (w != 0) + RoPE in place on q rows (positions from the batch descriptor).
    fn rope_norm_q(&self, x: DPtr, stride: usize, b: &AttnBatchDev, nh: usize, hd: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult;
    /// k-norm + RoPE + cache write of K, copy of V for the batch rows.
    fn kv_append(&self, c: &KvDev, b: &AttnBatchDev, k: DPtr, ks: usize, v: DPtr, vs: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult;
    /// Copy pages `src[i] -> dst[i]` (K and V) of one layer's pools (`src`/`dst`: device i32 arrays).
    fn kv_copy_pages(&self, c: &KvDev, src: DPtr, dst: DPtr, n: usize) -> BResult;
    fn attn_splits(&self, n_q: usize, nh: usize, nkv: usize, max_kv: usize) -> usize;
    fn attn_ws_bytes(&self, n_q: usize, nh: usize, hd: usize, splits: usize) -> usize;
    fn attn_decode(
        &self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32, splits: usize, ws: DPtr, ws_bytes: usize,
    ) -> BResult;
    fn attn_prefill(&self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32) -> BResult;
    /// Sample one token per logits row (see docs/decode_kernels.md); `lp` = log softmax(logits / T)[tok]
    /// (raw logits when greedy). `hist` / `hist_len` may be 0 (no repetition penalty).
    fn sample(
        &self, logits: DPtr, stride: usize, rows: usize, vocab: usize, p: &SampleArgs, hist: DPtr, hstride: usize, hist_len: DPtr, stream: DPtr,
        step: DPtr, tok: DPtr, lp: DPtr,
    ) -> BResult;

    // ---- streams (helium_stream.h). Every op runs on the CURRENT stream; `set_device(dev)` makes the device's
    // stream current (CUDA: the per-device non-blocking stream, unless HSF_STREAMS=0). Defaults: eager/no-op.
    /// The per-device stream handle (0 = legacy / not modelled).
    fn device_stream(&self, _dev: usize) -> BResult<DStream> {
        Ok(0)
    }
    /// Block the host until all work queued on `s` finished.
    fn stream_sync(&self, _s: DStream) -> BResult {
        Ok(())
    }
    /// `waiter` waits (device-side, no host block) for all work queued so far on `signaler`.
    fn stream_wait(&self, _waiter: DStream, _signaler: DStream) -> BResult {
        Ok(())
    }
    /// Peer copy enqueued on the CURRENT stream (no host sync); order consumers with [`Backend::stream_wait`].
    fn copy_peer_async(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult {
        self.copy_peer(dst, dst_dev, src, src_dev, bytes)
    }

    // ---- generation: fused decode op + CUDA Graphs (generation agent; helium_decode_api.h). Defaults: eager. ----
    /// `rope_norm_q(q)` + `kv_append(k, v)` (one launch on CUDA; identical results).
    fn rope_append(
        &self, q: DPtr, qs: usize, b: &AttnBatchDev, nh: usize, hd: usize, qw: DPtr, c: &KvDev, k: DPtr, ks: usize, v: DPtr, vs: usize, kw: DPtr,
        eps: f32, inv_freq: DPtr,
    ) -> BResult {
        self.rope_norm_q(q, qs, b, nh, hd, qw, eps, inv_freq)?;
        self.kv_append(c, b, k, ks, v, vs, kw, eps, inv_freq)
    }
    /// True if [`Backend::graph_begin`] can capture the current stream.
    fn graphs_supported(&self) -> bool {
        false
    }
    /// Start capturing the CURRENT stream (`Ok(false)`: unsupported, run eagerly). Captured ops do not execute.
    fn graph_begin(&self) -> BResult<bool> {
        Ok(false)
    }
    /// End the capture: executable graph handle, 0 if the capture failed (re-run the work eagerly).
    fn graph_end(&self) -> BResult<u64> {
        Ok(0)
    }
    /// Replay a graph on the CURRENT stream.
    fn graph_launch(&self, _g: u64) -> BResult {
        Err("CUDA graphs are not supported by this backend".into())
    }
    fn graph_free(&self, _g: u64) {}
    // ---- end generation block ----

    // ---- DeepSeek-V3 / DeepSeek-V4 fused kernels (helium_deepseek_api.h) ----
    /// Fused per-token Sinkhorn–Knopp doubly-stochastic `H_res` projection + `H_pre` stream collapse +
    /// `H_post`/`H_res` stream scatter over `[seq, hc_mult, hidden]`. Optional device pointers may be `0`.
    fn ds_sinkhorn_mhc_fwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, scale: [f32; 3], sublayer_out: DPtr, sub_in_out: DPtr, streams_out: DPtr, h_pre_out: DPtr,
        h_post_inout: DPtr, h_res_inout: DPtr, seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult;
    /// Fused numerically-stable `sqrt(ln(1 + exp(x)))` + `e_score_correction_bias` + top-`k` selection
    /// + optional `norm_topk_prob` + `routed_scaling_factor`. `bias` and `scores_out` may be `0`.
    fn ds_route_sqrtsoftplus(
        &self, logits: DPtr, bias: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, n_experts: usize, top_k: usize,
        norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult;
    /// Fused `tid2eid` (`i64`) static hash-routing lookup + `sqrtsoftplus` score gathering + optional
    /// normalization + scaling. `scores_out` may be `0`.
    fn ds_route_hash(
        &self, logits: DPtr, token_ids: DPtr, tid2eid: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, vocab_size: usize,
        n_experts: usize, top_k: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult;
    /// Fused causal attention for DeepSeek-V3 MLA / DeepSeek-V4 CSA (supports single compressed KV head
    /// + optional Lightning Indexer `sparse_idx`/`sparse_len` mask, online softmax in FP32).
    fn ds_csa_attn_fwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, sparse_idx: DPtr, sparse_len: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
        index_topk: usize, scale: f32,
    ) -> BResult;
    /// Exact backward pass through `sinkhorn_iters` Sinkhorn–Knopp iterations and `H_pre`/`H_post`/`H_res`
    /// stream mixing. Optional device pointers may be `0`. `dbase`, `dfn`, and `dscale` accumulate (`+=`).
    fn ds_sinkhorn_mhc_bwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, norm_x: DPtr, scale: [f32; 3], sublayer_out: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre_in: DPtr, h_post_in: DPtr, h_res_in: DPtr, dx_streams: DPtr, dsub_out: DPtr, dproj_out: DPtr, dbase: DPtr, dfn: DPtr, dscale: DPtr,
        seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult;
    /// Exact backward pass for DeepSeek-V3 MLA / DeepSeek-V4 CSA causal attention (dense or sparse
    /// Lightning Indexer mask). `dq_nope`/`dq_rope` are overwritten; `dk_nope`, `dk_pe`, and `dv`
    /// accumulate (`+=`, and `dv` may alias `dk_nope` in CSA).
    fn ds_csa_attn_bwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, sparse_idx: DPtr, sparse_len: DPtr,
        dq_nope: DPtr, dq_rope: DPtr, dk_nope: DPtr, dk_pe: DPtr, dv: DPtr, n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize,
        n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, index_topk: usize, scale: f32,
    ) -> BResult;
    /// Clamped SwiGLU forward (`silu(min(g, limit)) * clamp(u, -limit, limit)` when `limit > 0`). `out` may alias `g`.
    fn ds_swiglu_clamped_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize, limit: f32) -> BResult;
    /// Clamped SwiGLU backward matching [`Backend::ds_swiglu_clamped_fwd`].
    fn ds_swiglu_clamped_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize, limit: f32) -> BResult;
    /// In-place scaled add: `y[i] += alpha * x[i]`.
    fn ds_axpy(&self, x: DPtr, y: DPtr, n: usize, alpha: f32) -> BResult;
    /// Split `[n_tok, n_heads, nope_dim + rope_dim]` into contiguous `nope_out` and `rope_out`,
    /// applying interleaved complex-pair RoPE to `rope_out` when `inv_freq != 0`.
    #[allow(clippy::too_many_arguments)]
    fn ds_rope_interleaved_split(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult;
    /// In-place attention sink scaling (`sigmoid(lse - attn_sink)`) + inverse interleaved RoPE
    /// on the last `rope_dim` elements of `ctx[n_tok, n_heads, nope_dim + rope_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn ds_attn_sink_rope_bwd(
        &self, ctx: DPtr, lse: DPtr, attn_sink: DPtr, inv_freq: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult;
    /// Strided 2D copy: `dst[r * dst_stride + c] = src[r * src_stride + c]`.
    fn ds_copy_2d(&self, src: DPtr, dst: DPtr, rows: usize, cols: usize, src_stride: usize, dst_stride: usize) -> BResult;
    /// Gather rows with optional per-row weight (`weights == 0` -> 1.0): `dst[i, d] = w * src[indices[i], d]`.
    fn ds_gather_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_out: usize, dim: usize) -> BResult;
    /// Scatter-add rows with optional per-row weight (`weights == 0` -> 1.0): `dst[indices[i], d] += w * src[i, d]`.
    fn ds_scatter_add_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_in: usize, dim: usize) -> BResult;
    /// Row dot product with gathered LHS: `out[i] = sum_d a[indices[i], d] * b[i, d]`.
    fn ds_row_dot_gather(&self, a: DPtr, indices: DPtr, b: DPtr, out: DPtr, n_in: usize, dim: usize) -> BResult;
    /// mHC stream collapse (`sub_in != 0`) and/or scatter (`streams_out != 0`) matching `HyperConnection`.
    #[allow(clippy::too_many_arguments)]
    fn ds_mhc_mix(
        &self, streams: DPtr, h_pre: DPtr, h_post: DPtr, h_res: DPtr, y: DPtr,
        sub_in: DPtr, streams_out: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult;
    /// In-place interleaved RoPE on last `rope_dim` + normalized Walsh-Hadamard transform on `qi[n_tok, ih, id]`.
    #[allow(clippy::too_many_arguments)]
    fn ds_indexer_q_prep(
        &self, qi: DPtr, inv_freq: DPtr, n_tok: usize, ih: usize, id: usize, rope_dim: usize, start_pos: usize, qsim: bool,
    ) -> BResult;
    /// Compute Lightning Indexer scores for active tokens `t in t_start..n_tok` into `scores_out[n_active, max_comp]`.
    #[allow(clippy::too_many_arguments)]
    fn ds_indexer_scores(
        &self, qi: DPtr, wi: DPtr, k_idx: DPtr, scores_out: DPtr,
        t_start: usize, n_tok: usize, cr: usize, ih: usize, id: usize, max_comp: usize, wscale: f32,
    ) -> BResult;
    /// mHC backward stream mix + gate dot-product reductions (`dh_pre`, `dh_post`, `dh_res`).
    #[allow(clippy::too_many_arguments)]
    fn ds_mhc_bwd_mix(
        &self, streams: DPtr, y: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre: DPtr, h_res: DPtr, dstreams_in: DPtr,
        dh_pre: DPtr, dh_post: DPtr, dh_res: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult;
    /// Merge optional `nope`/`rope` slices (with optional fwd/inv interleaved RoPE) into `dst` (overwrite or accumulate).
    #[allow(clippy::too_many_arguments)]
    fn ds_rope_interleaved_merge(
        &self, nope: DPtr, rope: DPtr, inv_freq: DPtr, dst: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize, inverse: bool, acc: bool,
    ) -> BResult;
    /// DeepSeek-V3 / Moonlight / GLM / Kimi group-limited router on device (`scoring`: 0 = Sigmoid, 1 = Softmax).
    #[allow(clippy::too_many_arguments)]
    fn ds_v3_route(
        &self, logits: DPtr, bias: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize, n_group: usize, topk_group: usize,
        scoring: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult;
    /// Greedy argmax over `logits[vocab]` -> `*out_idx` (`i32`) on device.
    fn ds_argmax(&self, logits: DPtr, out_idx: DPtr, vocab: usize) -> BResult;
    /// Single-token fused MXFP4 multi-expert `gate + up + SwiGLU` decode kernel.
    #[allow(clippy::too_many_arguments)]
    fn mxfp4_moe_gate_up_swiglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize, limit: f32,
    ) -> BResult;
    /// Single-token fused MXFP4 multi-expert `down_proj` + weighted reduction decode kernel.
    #[allow(clippy::too_many_arguments)]
    fn mxfp4_moe_down_reduce_decode(
        &self, act: DPtr, down_codes: DPtr, down_scales: DPtr,
        topk_idx: DPtr, topk_w: DPtr, y: DPtr, hidden: usize, inter: usize, top_k: usize, acc: bool,
    ) -> BResult;
    // ---- Gemma 1 / 2 / 3 / 4 GPU ops ----
    /// GeGLU forward: `out[i] = gelu_pytorch_tanh(g[i]) * u[i]` (`out` may alias `g`).
    fn gemma_geglu_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize) -> BResult;
    /// GeGLU backward: `dg`, `du` overwritten.
    fn gemma_geglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult;
    /// In-place soft-capping: `x[i] = cap * tanh(x[i] / cap)`.
    fn gemma_softcap_fwd(&self, x: DPtr, n: usize, cap: f32) -> BResult;
    /// Backward of soft-capping: `dx[i] = dy[i] * (1 - tanh(pre_cap[i] / cap)^2)`.
    fn gemma_softcap_bwd(&self, pre_cap: DPtr, dy: DPtr, dx: DPtr, n: usize, cap: f32) -> BResult;
    /// Causal GQA attention supporting sliding window (`0` = full causal), soft-capping (`<= 0.0` = disabled), and `head_dim <= 512`.
    #[allow(clippy::too_many_arguments)]
    fn gemma_attn_fwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult;
    /// Exact backward pass for `gemma_attn_fwd` (`dq` overwritten; `dk`/`dv` accumulated).
    #[allow(clippy::too_many_arguments)]
    fn gemma_attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr,
        dq: DPtr, dk: DPtr, dv: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult;
    /// Fused RMSNorm + residual add + optional post-scale:
    /// `residual[r, d] = (residual[r, d] + rmsnorm(x[r], w)[d]) * post_scale` (`w == 0` -> unit weights).
    #[allow(clippy::too_many_arguments)]
    fn gemma_rmsnorm_add_fwd(
        &self, x: DPtr, w: DPtr, residual: DPtr, rows: usize, dim: usize, eps: f32, post_scale: f32,
    ) -> BResult;
    /// Small-M (1..=8) fused MXFP4 `gate_proj + up_proj + Gemma GeGLU` kernel (`k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    fn mxfp4_gate_up_geglu_fwd(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        out: DPtr, m: usize, n: usize, k: usize,
    ) -> BResult;
    /// GPU-resident Gemma 4 MoE router: softmax -> top-k -> renormalize -> per_expert_scale (0 D2H sync).
    #[allow(clippy::too_many_arguments)]
    fn gemma_route_fwd(
        &self, logits: DPtr, per_expert_scale: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize,
    ) -> BResult;
    /// Single-token fused MXFP4 multi-expert `gate + up + Gemma GeGLU` decode kernel.
    #[allow(clippy::too_many_arguments)]
    fn mxfp4_moe_gate_up_geglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize,
    ) -> BResult;
    /// Graph-capturable KV scatter writing `k_src`/`v_src` into `k_cache`/`v_cache` at row `*d_pos`.
    fn gemma_kv_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_cache: DPtr, v_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult;
    /// Graph-capturable single-token FlashDecoding reading `*d_pos` on device (`kv_end = *d_pos + 1`).
    #[allow(clippy::too_many_arguments)]
    fn gemma_attn_decode_pos(
        &self, q: DPtr, k_cache: DPtr, v_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult;
    /// Graph-capturable single-token interleaved RoPE split reading `*d_pos` on device + fused `cs_scale`.
    #[allow(clippy::too_many_arguments)]
    fn ds_rope_interleaved_split_pos(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_heads: usize, nope_dim: usize, rope_dim: usize, d_pos: DPtr, cs_scale: f32,
    ) -> BResult;
    /// Graph-capturable single-token fused MLA KV scatter at row `*d_pos`.
    #[allow(clippy::too_many_arguments)]
    fn ds_mla_kv_scatter_pos(
        &self, kvb_src: DPtr, k_pe_src: DPtr, kn_cache: DPtr, kp_cache: DPtr, v_cache: DPtr,
        d_pos: DPtr, n_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
    ) -> BResult;
    /// Graph-capturable single-token MLA/CSA FlashDecoding reading `*d_pos` on device.
    #[allow(clippy::too_many_arguments)]
    fn ds_mla_attn_decode_pos(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, scale: f32,
    ) -> BResult;
    /// Graph-capturable FP8 E4M3FN KV scatter at row `*d_pos` (4x lower KV VRAM vs F32).
    fn kv_f32_to_fp8_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult;
    /// Graph-capturable single-token Gemma FlashDecoding over FP8 E4M3FN KV cache.
    #[allow(clippy::too_many_arguments)]
    fn gemma_attn_decode_pos_fp8(
        &self, q: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult;
}

/// A device stream handle (CUDA: `cudaStream_t`; 0 = legacy default stream).
pub type DStream = u64;

/// One layer's paged KV cache on the current device (mirror of `HsfKvCache`). Pools
/// `[num_pages][n_kv_heads][page_size][head_dim]` (bf16, f32, or fp8 e4m3fn); `block_table` `[n_seqs][bt_stride]` i32.
#[derive(Clone, Copy, Debug)]
pub struct KvDev {
    pub k: DPtr,
    pub v: DPtr,
    pub block_table: DPtr,
    pub bt_stride: usize,
    pub page_size: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: helium_kernels::decode_gpu::KvDtype,
}

/// Query-row batch (mirror of `HsfAttnBatch`): `kv_len[q]` includes this call's rows; `cu_q == 0` = decode
/// (one row per sequence), else `[n_seqs + 1]` row offsets of chunks appended at the end of each sequence.
#[derive(Clone, Copy, Debug)]
pub struct AttnBatchDev {
    pub n_seqs: usize,
    pub n_q: usize,
    pub max_q: usize,
    pub kv_len: DPtr,
    pub cu_q: DPtr,
}

/// Sampling parameters (helium_core::SamplerConfig + Philox seed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleArgs {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

/// Device scratch needed by [`Backend::sumsq`] (1025 doubles).
pub const SUMSQ_SCRATCH_BYTES: usize = 1025 * 8;

// ------------------------------------------------------------------ byte views of plain arrays

/// Plain-old-data element types that can be viewed as bytes.
pub trait Pod: Copy + Default + 'static {}
impl Pod for f32 {}
impl Pod for u16 {}
impl Pod for u8 {}
impl Pod for i32 {}
impl Pod for i64 {}
impl Pod for f64 {}

pub fn as_bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: T is a padding-free primitive; the byte view covers exactly the slice.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn as_bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as above; every bit pattern is a valid value of these primitives.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

/// Upload helper.
pub fn upload<B: Backend + ?Sized, T: Pod>(be: &B, dst: DPtr, v: &[T]) -> BResult {
    be.h2d(dst, as_bytes(v))
}

/// Download `n` elements.
pub fn download<B: Backend + ?Sized, T: Pod>(be: &B, src: DPtr, n: usize) -> BResult<Vec<T>> {
    let mut v = vec![T::default(); n];
    be.d2h(as_bytes_mut(&mut v), src)?;
    Ok(v)
}
