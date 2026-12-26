//! QLoRA / Qwen3-MoE CUDA kernels (`cpp/helium_qlora.cu`, C ABI in `cpp/helium_qlora_api.h`).
//!
//! All tensors live in device memory ([`CudaBuf`]); without the `cuda` feature (or without an
//! sm_80+ GPU) every compute entry point reports "unsupported". Layouts: `docs/moe_qlora_design.md`.

/// Device-pointer view of one Qwen3-MoE sparse block (mirrors `HsfMoeWeights` in helium_qlora_api.h).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsfMoeWeights {
    pub hidden: i32,
    pub inter: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub norm_topk: i32,
    pub router_w: *const u16,
    pub gate_codes: *const u8,
    pub gate_scales: *const f32,
    pub up_codes: *const u8,
    pub up_scales: *const f32,
    pub down_codes: *const u8,
    pub down_scales: *const f32,
}

/// Device-pointer view of a MoE layer workspace (mirrors `HsfMoeWorkspace`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsfMoeWorkspace {
    pub logits: *mut f32,
    pub probs: *mut f32,
    pub topk_idx: *mut i32,
    pub topk_w: *mut f32,
    pub counts: *mut i32,
    pub offsets: *mut i32,
    pub tile_offsets: *mut i32,
    pub perm_token: *mut i32,
    pub perm_w: *mut f32,
    pub inv: *mut i32,
    pub gu: *mut f32,
    pub h: *mut f32,
    pub yp: *mut f32,
    pub dw: *mut f32,
    pub dlogits: *mut f32,
    pub dxp: *mut f32,
}

unsafe extern "C" {
    pub fn hsf_nf4_linear_fwd(x: *const f32, codes: *const u8, scales: *const f32, y: *mut f32, m: i32, in_features: i32, out_features: i32, accumulate: i32) -> i32;
    pub fn hsf_nf4_linear_bwd(dy: *const f32, codes: *const u8, scales: *const f32, dx: *mut f32, m: i32, in_features: i32, out_features: i32, accumulate: i32) -> i32;
    pub fn hsf_lora_fwd(x: *const f32, a: *const f32, b: *const f32, tmp: *mut f32, y: *mut f32, m: i32, in_features: i32, out_features: i32, rank: i32, scale: f32) -> i32;
    pub fn hsf_lora_bwd(
        x: *const f32, a: *const f32, b: *const f32, tmp: *const f32, dy: *const f32, dtmp: *mut f32, dx: *mut f32, da: *mut f32, db: *mut f32,
        m: i32, in_features: i32, out_features: i32, rank: i32, scale: f32,
    ) -> i32;
    pub fn hsf_moe_workspace_bytes(w: *const HsfMoeWeights, tokens: i32) -> u64;
    pub fn hsf_moe_workspace_carve(w: *const HsfMoeWeights, tokens: i32, base: *mut std::ffi::c_void, ws: *mut HsfMoeWorkspace) -> i32;
    pub fn hsf_moe_forward(w: *const HsfMoeWeights, ws: *const HsfMoeWorkspace, x: *const f32, y: *mut f32, tokens: i32, accumulate: i32) -> i32;
    pub fn hsf_moe_backward(w: *const HsfMoeWeights, ws: *const HsfMoeWorkspace, dy: *const f32, dx: *mut f32, tokens: i32, accumulate: i32) -> i32;
    pub fn hsf_ql_dev_alloc(bytes: u64) -> *mut std::ffi::c_void;
    pub fn hsf_ql_dev_free(p: *mut std::ffi::c_void);
    pub fn hsf_ql_h2d(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: u64) -> i32;
    pub fn hsf_ql_d2h(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: u64) -> i32;
    pub fn hsf_ql_memset(dst: *mut std::ffi::c_void, value: i32, bytes: u64) -> i32;
    pub fn hsf_ql_sync() -> i32;
    /// Runs every QLoRA/MoE kernel on random data against the host fp64 reference; writes
    /// `QLORA_SELFTEST_N` values (see [`QLORA_SELFTEST_NAMES`]). 1 = ran, 0 = unsupported, -1 = error.
    pub fn hsf_qlora_selftest(seed: u64, errs_out: *mut f32) -> i32;
    /// Micro-benchmark; `ms_out[8]` = nf4 fwd, nf4 bwd, cuBLAS TF32 baseline, GEMV m=1, MoE fwd, MoE bwd, LoRA fwd, LoRA bwd.
    pub fn hsf_qlora_bench(
        m: i32, in_features: i32, out_features: i32, tokens: i32, hidden: i32, inter: i32, n_experts: i32, top_k: i32, iters: i32, ms_out: *mut f32,
    ) -> i32;
    /// See `hsf_qlora_bench_moe` in cpp/helium_qlora_api.h (`out[32]`).
    pub fn hsf_qlora_bench_moe(tokens: i32, hidden: i32, inter: i32, n_experts: i32, top_k: i32, iters: i32, bm: i32, out: *mut f32) -> i32;
    /// Quantize FP32 `[rows, cols]` (`cols % 32 == 0`) -> MXFP4 packed codes + E8M0 scales on GPU.
    pub fn hsf_mxfp4_quantize(src: *const f32, codes: *mut u8, scales: *mut u8, rows: i32, cols: i32) -> i32;
    /// Dequantize MXFP4 packed codes + E8M0 scales -> FP32 `[rows, cols]` on GPU.
    pub fn hsf_mxfp4_dequantize(codes: *const u8, scales: *const u8, dst: *mut f32, rows: i32, cols: i32) -> i32;
    /// `Y[m, n] (+)= X[m, k] @ W_mxfp4[n, k]^T` (`k % 32 == 0`) on GPU.
    pub fn hsf_mxfp4_gemm_fwd(x: *const f32, codes: *const u8, scales: *const u8, y: *mut f32, m: i32, n: i32, k: i32, accumulate: i32) -> i32;
    /// `dX[m, in_features] (+)= dY[m, out_features] @ W_mxfp4[out_features, in_features]` (`in_features % 32 == 0`) on GPU.
    pub fn hsf_mxfp4_gemm_bwd(
        dy: *const f32, codes: *const u8, scales: *const u8, dx: *mut f32, m: i32, in_features: i32, out_features: i32, accumulate: i32,
    ) -> i32;
    /// Single-token fused MXFP4 multi-expert `gate + up + SwiGLU` decode kernel.
    pub fn hsf_mxfp4_moe_gate_up_swiglu_decode(
        x: *const f32, gate_codes: *const u8, gate_scales: *const u8,
        up_codes: *const u8, up_scales: *const u8, topk_idx: *const i32,
        act_out: *mut f32, hidden: i32, inter: i32, top_k: i32, limit: f32,
    ) -> i32;
    /// Single-token fused MXFP4 multi-expert `down_proj` + weighted reduction decode kernel.
    pub fn hsf_mxfp4_moe_down_reduce_decode(
        act: *const f32, down_codes: *const u8, down_scales: *const u8,
        topk_idx: *const i32, topk_w: *const f32, y: *mut f32,
        hidden: i32, inter: i32, top_k: i32, accumulate: i32,
    ) -> i32;
    /// Small-M (1..=8) fused MXFP4 `gate_proj + up_proj + Gemma GeGLU` kernel.
    pub fn hsf_mxfp4_gate_up_geglu_fwd(
        x: *const f32, gate_codes: *const u8, gate_scales: *const u8,
        up_codes: *const u8, up_scales: *const u8, out: *mut f32, m: i32, n: i32, k: i32,
    ) -> i32;
    /// Single-token fused MXFP4 multi-expert `gate + up + Gemma GeGLU` decode kernel.
    pub fn hsf_mxfp4_moe_gate_up_geglu_decode(
        x: *const f32, gate_codes: *const u8, gate_scales: *const u8,
        up_codes: *const u8, up_scales: *const u8, topk_idx: *const i32,
        act_out: *mut f32, hidden: i32, inter: i32, top_k: i32,
    ) -> i32;
    /// GPU self-test verifying MXFP4 quantize/dequantize roundtrip and GEMV/GEMM vs FP64 reference.
    pub fn hsf_mxfp4_selftest(seed: u64, errs_out: *mut f32) -> i32;
}

/// Number of values written by [`qlora_selftest`].
pub const QLORA_SELFTEST_N: usize = 21;
/// Names of the [`qlora_selftest`] slots (same order as `HSF_QL_ST_*` in helium_qlora_api.h).
pub const QLORA_SELFTEST_NAMES: [&str; QLORA_SELFTEST_N] = [
    "nf4_fwd_bm64", "nf4_fwd_bm128", "nf4_fwd_accum", "nf4_fwd_vs_fp32", "nf4_gemv", "nf4_bwd_bm64", "nf4_bwd_bm128",
    "lora_y", "lora_dx", "lora_da", "lora_db", "router_probs_abs", "topk_bad", "perm_bad", "moe_y", "moe_dx",
    "moe_y_vs_fp32", "moe_dx_vs_fp32", "moe2_y", "moe2_dx", "all_pass",
];
/// Pass thresholds for slots `0..QLORA_SELFTEST_N-1` (value must be strictly below).
pub const QLORA_SELFTEST_TOLS: [f32; QLORA_SELFTEST_N - 1] = [
    1e-4, 1e-4, 1e-4, 2e-2, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 0.5, 0.5, 2e-3, 5e-3, 3e-2, 5e-2, 2e-3, 5e-3,
];

pub(crate) fn ql_rc(rc: i32, what: &str) -> Result<(), String> {
    match rc {
        1 => Ok(()),
        0 => Err(format!("{what}: unsupported (no CUDA build / no sm_80+ device)")),
        _ => Err(format!("{what}: invalid arguments or CUDA error")),
    }
}

mod ql_sealed {
    pub trait Sealed {}
}
/// Plain-old-data element types allowed in [`CudaBuf`].
pub trait CudaScalar: Copy + Default + ql_sealed::Sealed {}
macro_rules! ql_scalar {
    ($($t:ty),*) => { $(impl ql_sealed::Sealed for $t {} impl CudaScalar for $t {})* };
}
ql_scalar!(f32, u8, u16, i32);

/// Owned device allocation of `len` elements of `T` (freed on drop).
pub struct CudaBuf<T: CudaScalar> {
    ptr: *mut std::ffi::c_void,
    len: usize,
    _t: std::marker::PhantomData<T>,
}

unsafe impl<T: CudaScalar> Send for CudaBuf<T> {}

impl<T: CudaScalar> CudaBuf<T> {
    /// Allocates uninitialized device memory.
    pub fn alloc(len: usize) -> Result<Self, String> {
        let bytes = (len.max(1) * std::mem::size_of::<T>()) as u64;
        let ptr = unsafe { hsf_ql_dev_alloc(bytes) };
        if ptr.is_null() {
            return Err(format!("CUDA allocation of {bytes} bytes failed (or CUDA unavailable)"));
        }
        Ok(Self { ptr, len, _t: std::marker::PhantomData })
    }
    /// Allocates and zero-fills.
    pub fn zeros(len: usize) -> Result<Self, String> {
        let b = Self::alloc(len)?;
        ql_rc(unsafe { hsf_ql_memset(b.ptr, 0, (len * std::mem::size_of::<T>()) as u64) }, "cudaMemset")?;
        Ok(b)
    }
    /// Allocates and uploads `data`.
    pub fn from_slice(data: &[T]) -> Result<Self, String> {
        let mut b = Self::alloc(data.len())?;
        b.upload(data)?;
        Ok(b)
    }
    /// Copies `data` (exactly `len` elements) to the device.
    pub fn upload(&mut self, data: &[T]) -> Result<(), String> {
        if data.len() != self.len {
            return Err(format!("upload: length {} != buffer length {}", data.len(), self.len));
        }
        ql_rc(unsafe { hsf_ql_h2d(self.ptr, data.as_ptr() as *const _, std::mem::size_of_val(data) as u64) }, "upload")
    }
    /// Copies the buffer to `out` (exactly `len` elements); synchronizes with prior launches.
    pub fn download(&self, out: &mut [T]) -> Result<(), String> {
        if out.len() != self.len {
            return Err(format!("download: length {} != buffer length {}", out.len(), self.len));
        }
        ql_rc(unsafe { hsf_ql_d2h(out.as_mut_ptr() as *mut _, self.ptr, std::mem::size_of_val(out) as u64) }, "download")
    }
    /// Downloads into a new vector.
    pub fn to_vec(&self) -> Result<Vec<T>, String> {
        let mut v = vec![T::default(); self.len];
        self.download(&mut v)?;
        Ok(v)
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }
}

impl<T: CudaScalar> Drop for CudaBuf<T> {
    fn drop(&mut self) {
        unsafe { hsf_ql_dev_free(self.ptr) };
    }
}

/// Waits for all queued CUDA work and reports asynchronous kernel errors.
pub fn cuda_sync() -> Result<(), String> {
    ql_rc(unsafe { hsf_ql_sync() }, "cudaDeviceSynchronize")
}

pub(crate) fn ql_check_len<T: CudaScalar>(b: &CudaBuf<T>, need: usize, name: &str) -> Result<(), String> {
    if b.len() < need {
        return Err(format!("{name}: device buffer has {} elements, needs {need}", b.len()));
    }
    Ok(())
}

/// A frozen NF4 weight `[out_features, in_features]` resident on the device (layout per spec).
pub struct Nf4CudaWeight {
    pub codes: CudaBuf<u8>,
    pub scales: CudaBuf<f32>,
    pub out_features: usize,
    pub in_features: usize,
}

impl Nf4CudaWeight {
    /// Uploads NF4 `codes` (`out*in/2` bytes) and absmax `scales` (`out*in/64`). Both dims must be multiples of 64.
    pub fn new(codes: &[u8], scales: &[f32], out_features: usize, in_features: usize) -> Result<Self, String> {
        if out_features % 64 != 0 || in_features % 64 != 0 || out_features == 0 || in_features == 0 {
            return Err(format!("NF4 CUDA weight dims must be non-zero multiples of 64 (got {out_features}x{in_features})"));
        }
        let n = out_features * in_features;
        if codes.len() != n / 2 || scales.len() != n / 64 {
            return Err(format!("NF4 weight: expected {} code bytes / {} scales, got {} / {}", n / 2, n / 64, codes.len(), scales.len()));
        }
        Ok(Self { codes: CudaBuf::from_slice(codes)?, scales: CudaBuf::from_slice(scales)?, out_features, in_features })
    }
}

/// `y[m, out] (+)= x[m, in] * W^T` on the GPU (BF16 tensor cores; fp32 GEMV for m <= 8).
pub fn nf4_linear_fwd_cuda(x: &CudaBuf<f32>, w: &Nf4CudaWeight, y: &mut CudaBuf<f32>, m: usize, accumulate: bool) -> Result<(), String> {
    ql_check_len(x, m * w.in_features, "nf4_linear_fwd x")?;
    ql_check_len(y, m * w.out_features, "nf4_linear_fwd y")?;
    let rc = unsafe {
        hsf_nf4_linear_fwd(x.as_ptr(), w.codes.as_ptr(), w.scales.as_ptr(), y.as_mut_ptr(), m as i32, w.in_features as i32, w.out_features as i32, accumulate as i32)
    };
    ql_rc(rc, "nf4_linear_fwd")
}

/// `dx[m, in] (+)= dy[m, out] * W` on the GPU.
pub fn nf4_linear_bwd_cuda(dy: &CudaBuf<f32>, w: &Nf4CudaWeight, dx: &mut CudaBuf<f32>, m: usize, accumulate: bool) -> Result<(), String> {
    ql_check_len(dy, m * w.out_features, "nf4_linear_bwd dy")?;
    ql_check_len(dx, m * w.in_features, "nf4_linear_bwd dx")?;
    let rc = unsafe {
        hsf_nf4_linear_bwd(dy.as_ptr(), w.codes.as_ptr(), w.scales.as_ptr(), dx.as_mut_ptr(), m as i32, w.in_features as i32, w.out_features as i32, accumulate as i32)
    };
    ql_rc(rc, "nf4_linear_bwd")
}

/// LoRA forward: `tmp = x A^T` (saved), `y += scale * tmp B^T`. `a: [rank, in]`, `b: [out, rank]`.
#[allow(clippy::too_many_arguments)]
pub fn lora_fwd_cuda(
    x: &CudaBuf<f32>, a: &CudaBuf<f32>, b: &CudaBuf<f32>, tmp: &mut CudaBuf<f32>, y: &mut CudaBuf<f32>,
    m: usize, in_features: usize, out_features: usize, rank: usize, scale: f32,
) -> Result<(), String> {
    ql_check_len(x, m * in_features, "lora x")?;
    ql_check_len(a, rank * in_features, "lora A")?;
    ql_check_len(b, out_features * rank, "lora B")?;
    ql_check_len(tmp, m * rank, "lora tmp")?;
    ql_check_len(y, m * out_features, "lora y")?;
    let rc = unsafe {
        hsf_lora_fwd(x.as_ptr(), a.as_ptr(), b.as_ptr(), tmp.as_mut_ptr(), y.as_mut_ptr(), m as i32, in_features as i32, out_features as i32, rank as i32, scale)
    };
    ql_rc(rc, "lora_fwd")
}

/// LoRA backward: `dB += scale dy^T tmp`, `dA += dtmp^T x`, `dx += dtmp A` (if given), with
/// `dtmp = scale dy B` written to the `dtmp` scratch `[m, rank]`.
#[allow(clippy::too_many_arguments)]
pub fn lora_bwd_cuda(
    x: &CudaBuf<f32>, a: &CudaBuf<f32>, b: &CudaBuf<f32>, tmp: &CudaBuf<f32>, dy: &CudaBuf<f32>, dtmp: &mut CudaBuf<f32>,
    dx: Option<&mut CudaBuf<f32>>, da: &mut CudaBuf<f32>, db: &mut CudaBuf<f32>,
    m: usize, in_features: usize, out_features: usize, rank: usize, scale: f32,
) -> Result<(), String> {
    ql_check_len(x, m * in_features, "lora x")?;
    ql_check_len(a, rank * in_features, "lora A")?;
    ql_check_len(b, out_features * rank, "lora B")?;
    ql_check_len(tmp, m * rank, "lora tmp")?;
    ql_check_len(dy, m * out_features, "lora dy")?;
    ql_check_len(dtmp, m * rank, "lora dtmp")?;
    ql_check_len(da, rank * in_features, "lora dA")?;
    ql_check_len(db, out_features * rank, "lora dB")?;
    let dx_ptr = match dx {
        Some(d) => {
            ql_check_len(d, m * in_features, "lora dx")?;
            d.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        hsf_lora_bwd(
            x.as_ptr(), a.as_ptr(), b.as_ptr(), tmp.as_ptr(), dy.as_ptr(), dtmp.as_mut_ptr(), dx_ptr, da.as_mut_ptr(), db.as_mut_ptr(),
            m as i32, in_features as i32, out_features as i32, rank as i32, scale,
        )
    };
    ql_rc(rc, "lora_bwd")
}

/// Device-resident Qwen3-MoE sparse block (frozen): bf16 router + NF4 experts stored contiguously.
pub struct MoeCudaLayer {
    pub hidden: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub norm_topk: bool,
    router: CudaBuf<u16>,
    gate: (CudaBuf<u8>, CudaBuf<f32>),
    up: (CudaBuf<u8>, CudaBuf<f32>),
    down: (CudaBuf<u8>, CudaBuf<f32>),
}

impl MoeCudaLayer {
    /// `router_bf16: [E, H]`; gate/up codes `[E][I][H/2]`, scales `[E][I*H/64]`; down codes `[E][H][I/2]`, scales `[E][H*I/64]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize, inter: usize, n_experts: usize, top_k: usize, norm_topk: bool, router_bf16: &[u16],
        gate_codes: &[u8], gate_scales: &[f32], up_codes: &[u8], up_scales: &[f32], down_codes: &[u8], down_scales: &[f32],
    ) -> Result<Self, String> {
        if hidden % 64 != 0 || inter % 64 != 0 || hidden == 0 || inter == 0 || n_experts == 0 || n_experts > 512 || top_k == 0 || top_k > n_experts || top_k > 32 {
            return Err(format!("unsupported MoE dims H={hidden} I={inter} E={n_experts} k={top_k}"));
        }
        let ew = n_experts * inter * hidden;
        if router_bf16.len() != n_experts * hidden
            || gate_codes.len() != ew / 2 || up_codes.len() != ew / 2 || down_codes.len() != ew / 2
            || gate_scales.len() != ew / 64 || up_scales.len() != ew / 64 || down_scales.len() != ew / 64
        {
            return Err("MoE layer: weight buffer sizes do not match the dims".into());
        }
        Ok(Self {
            hidden, inter, n_experts, top_k, norm_topk,
            router: CudaBuf::from_slice(router_bf16)?,
            gate: (CudaBuf::from_slice(gate_codes)?, CudaBuf::from_slice(gate_scales)?),
            up: (CudaBuf::from_slice(up_codes)?, CudaBuf::from_slice(up_scales)?),
            down: (CudaBuf::from_slice(down_codes)?, CudaBuf::from_slice(down_scales)?),
        })
    }
    /// Raw device-pointer view for the C ABI.
    pub fn raw(&self) -> HsfMoeWeights {
        HsfMoeWeights {
            hidden: self.hidden as i32, inter: self.inter as i32, n_experts: self.n_experts as i32, top_k: self.top_k as i32,
            norm_topk: self.norm_topk as i32, router_w: self.router.as_ptr(),
            gate_codes: self.gate.0.as_ptr(), gate_scales: self.gate.1.as_ptr(),
            up_codes: self.up.0.as_ptr(), up_scales: self.up.1.as_ptr(),
            down_codes: self.down.0.as_ptr(), down_scales: self.down.1.as_ptr(),
        }
    }
}

/// Saved activations of one MoE layer for up to `tokens` tokens (forward fills, backward consumes).
pub struct MoeCudaWorkspace {
    _buf: CudaBuf<u8>,
    ws: HsfMoeWorkspace,
    pub tokens: usize,
}

impl MoeCudaWorkspace {
    pub fn new(layer: &MoeCudaLayer, tokens: usize) -> Result<Self, String> {
        let raw = layer.raw();
        let bytes = unsafe { hsf_moe_workspace_bytes(&raw, tokens as i32) } as usize;
        if bytes == 0 {
            return Err("MoE workspace: unsupported (no CUDA build) or invalid dims".into());
        }
        let mut buf = CudaBuf::<u8>::alloc(bytes)?;
        let mut ws = std::mem::MaybeUninit::<HsfMoeWorkspace>::zeroed();
        ql_rc(unsafe { hsf_moe_workspace_carve(&raw, tokens as i32, buf.as_mut_ptr() as *mut _, ws.as_mut_ptr()) }, "moe workspace")?;
        Ok(Self { _buf: buf, ws: unsafe { ws.assume_init() }, tokens })
    }
    /// Raw device-pointer view (e.g. to download routing decisions for debugging).
    pub fn raw(&self) -> HsfMoeWorkspace {
        self.ws
    }
}

/// `y[T, H] (+)= MoE(x)`; records routing + activations in `ws` for [`moe_backward_cuda`].
pub fn moe_forward_cuda(layer: &MoeCudaLayer, ws: &mut MoeCudaWorkspace, x: &CudaBuf<f32>, y: &mut CudaBuf<f32>, tokens: usize, accumulate: bool) -> Result<(), String> {
    if tokens > ws.tokens {
        return Err(format!("MoE workspace sized for {} tokens, got {tokens}", ws.tokens));
    }
    ql_check_len(x, tokens * layer.hidden, "moe x")?;
    ql_check_len(y, tokens * layer.hidden, "moe y")?;
    let raw = layer.raw();
    ql_rc(unsafe { hsf_moe_forward(&raw, &ws.ws, x.as_ptr(), y.as_mut_ptr(), tokens as i32, accumulate as i32) }, "moe_forward")
}

/// `dx[T, H] (+)= dMoE/dx · dy` (experts + router-probability path; router weights frozen).
/// Must follow [`moe_forward_cuda`] with the same workspace (consumes its saved gate/up activations).
pub fn moe_backward_cuda(layer: &MoeCudaLayer, ws: &mut MoeCudaWorkspace, dy: &CudaBuf<f32>, dx: &mut CudaBuf<f32>, tokens: usize, accumulate: bool) -> Result<(), String> {
    if tokens > ws.tokens {
        return Err(format!("MoE workspace sized for {} tokens, got {tokens}", ws.tokens));
    }
    ql_check_len(dy, tokens * layer.hidden, "moe dy")?;
    ql_check_len(dx, tokens * layer.hidden, "moe dx")?;
    let raw = layer.raw();
    ql_rc(unsafe { hsf_moe_backward(&raw, &ws.ws, dy.as_ptr(), dx.as_mut_ptr(), tokens as i32, accumulate as i32) }, "moe_backward")
}

/// GPU self-test of all QLoRA/MoE kernels vs the host fp64 reference. `Ok(None)` if unsupported here;
/// otherwise the values named by [`QLORA_SELFTEST_NAMES`] (last slot: 1.0 = all passed).
pub fn qlora_selftest(seed: u64) -> Result<Option<[f32; QLORA_SELFTEST_N]>, String> {
    let mut errs = [0.0f32; QLORA_SELFTEST_N];
    match unsafe { hsf_qlora_selftest(seed, errs.as_mut_ptr()) } {
        1 => Ok(Some(errs)),
        0 => Ok(None),
        _ => Err("QLoRA CUDA self-test failed (allocation or kernel error)".into()),
    }
}

/// QLoRA/MoE micro-benchmark (ms per call): `[nf4 fwd, nf4 bwd, cuBLAS TF32 baseline, GEMV m=1,
/// MoE fwd, MoE bwd, LoRA fwd, LoRA bwd]`, -1 = skipped. `Ok(None)` if unsupported.
#[allow(clippy::too_many_arguments)]
pub fn qlora_bench(
    m: usize, in_features: usize, out_features: usize, tokens: usize, hidden: usize, inter: usize, n_experts: usize, top_k: usize, iters: usize,
) -> Result<Option<[f32; 8]>, String> {
    let mut ms = [-1.0f32; 8];
    let rc = unsafe {
        hsf_qlora_bench(
            m as i32, in_features as i32, out_features as i32, tokens as i32, hidden as i32, inter as i32, n_experts as i32, top_k as i32, iters as i32,
            ms.as_mut_ptr(),
        )
    };
    match rc {
        1 => Ok(Some(ms)),
        0 => Ok(None),
        _ => Err("QLoRA CUDA benchmark failed".into()),
    }
}

/// Grouped / dense NF4 GEMM modes reported by [`qlora_bench_moe`].
pub const QLORA_BENCH_MODES: [&str; 6] = ["gate_up(SWIGLU)", "down(FWD)", "dswiglu(BWD)", "gate_up_bwd(GU)", "dense_fwd", "dense_bwd"];

/// One mode of [`qlora_bench_moe`]: old (v1) and new (v2) kernel time / throughput and the max abs
/// difference of their outputs (0.0 = bit-identical).
#[derive(Clone, Copy, Debug)]
pub struct QloraModeBench {
    pub v1_ms: f32,
    pub v2_ms: f32,
    pub v1_tflops: f32,
    pub v2_tflops: f32,
    pub max_abs_diff: f32,
}

/// Per-mode NF4 GEMM benchmark at a MoE layer shape (`bm`: 0 = auto, 64, 128). Returns the six modes of
/// [`QLORA_BENCH_MODES`], the row tile used and the padded/real row ratio; `Ok(None)` if unsupported.
pub fn qlora_bench_moe(
    tokens: usize, hidden: usize, inter: usize, n_experts: usize, top_k: usize, iters: usize, bm: usize,
) -> Result<Option<([QloraModeBench; 6], usize, f32)>, String> {
    let mut o = [-1.0f32; 32];
    let rc = unsafe {
        hsf_qlora_bench_moe(tokens as i32, hidden as i32, inter as i32, n_experts as i32, top_k as i32, iters as i32, bm as i32, o.as_mut_ptr())
    };
    match rc {
        1 => {
            let m = |i: usize| QloraModeBench { v1_ms: o[5 * i], v2_ms: o[5 * i + 1], v1_tflops: o[5 * i + 2], v2_tflops: o[5 * i + 3], max_abs_diff: o[5 * i + 4] };
            Ok(Some(([m(0), m(1), m(2), m(3), m(4), m(5)], o[30] as usize, o[31])))
        }
        0 => Ok(None),
        _ => Err("QLoRA per-mode benchmark failed (invalid shape or CUDA error)".into()),
    }
}

// ============================================================ Blackwell Native FP4 (OCP MXFP4 E2M1) ====

/// OCP MXFP4 block size along the contiguous reduction dimension (`cols` / `K`).
pub const MXFP4_BLOCK_SIZE: usize = 32;

/// Exact OCP MXFP4 (`E2M1`) 16-entry codebook (`0..15`).
pub const MXFP4_E2M1_CODEBOOK: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Number of values written by [`mxfp4_selftest`].
pub const MXFP4_SELFTEST_N: usize = 5;
/// Names of the [`mxfp4_selftest`] slots (same order as `HSF_MXFP4_ST_*` in `helium_qlora_api.h`).
pub const MXFP4_SELFTEST_NAMES: [&str; MXFP4_SELFTEST_N] = [
    "quant_bitexact_mismatches",
    "dequant_max_abs_err",
    "gemv_rel_err",
    "gemm_rel_err",
    "all_pass",
];
/// Pass thresholds for slots `0..MXFP4_SELFTEST_N-1` (value must be strictly below).
pub const MXFP4_SELFTEST_TOLS: [f32; MXFP4_SELFTEST_N - 1] = [0.5, 1e-6, 1e-4, 2e-2];

/// Exact OCP MXFP4 (`E2M1`) decode: 4-bit code `[0..15]` -> `f32`.
/// Bit-exact with `fp4_e2m1_to_f32` in `cpp/helium_fp4.cuh`.
#[inline]
pub fn fp4_e2m1_to_f32(code: u8) -> f32 {
    MXFP4_E2M1_CODEBOOK[(code & 0x0F) as usize]
}

/// Exact nearest-even rounding of `f32` -> 4-bit OCP `E2M1` code (saturates at `+/- 6.0`).
/// Bit-exact with `f32_to_fp4_e2m1` in `cpp/helium_fp4.cuh`.
#[inline]
pub fn f32_to_fp4_e2m1(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let ax = f32::from_bits(bits & 0x7FFF_FFFF);
    let mag: u8 = if ax <= 0.25 {
        0
    } else if ax < 0.75 {
        1
    } else if ax <= 1.25 {
        2
    } else if ax < 1.75 {
        3
    } else if ax <= 2.5 {
        4
    } else if ax < 3.5 {
        5
    } else if ax <= 5.0 {
        6
    } else {
        7
    };
    (sign << 3) | mag
}

/// E8M0 power-of-2 block scale from absmax: `ceil_pow2(amax / 6.0)`, biased by 127, clamped to `[1, 254]`.
/// Bit-exact with `e8m0_from_amax` in `cpp/helium_fp4.cuh`.
#[inline]
pub fn e8m0_from_amax(amax: f32) -> u8 {
    let s = amax / 6.0;
    if !(s > 0.0) {
        return 1;
    }
    let bits = s.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0 {
        return 1;
    }
    if exp >= 255 {
        return 254;
    }
    let e = (exp + if mant != 0 { 1 } else { 0 }).clamp(1, 254);
    e as u8
}

/// E8M0 biased exponent -> `f32` power-of-2 scale `2^(e - 127)`.
/// Bit-exact with `e8m0_to_f32` in `cpp/helium_fp4.cuh`.
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),   // subnormal 2^-127
        255 => f32::from_bits(0x7FC0_0000), // quiet NaN per OCP MX spec
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// Pure-Rust CPU reference: quantizes `[rows, cols]` (`cols % 32 == 0`) FP32 weights into
/// `(codes[rows * cols / 2], scales[rows * cols / 32])` (4.25 bits/weight).
/// Bit-exact with `fp4_quantize_kernel` in `cpp/helium_fp4.cuh`.
pub fn mxfp4_quantize_host(src: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    if cols == 0 || cols % MXFP4_BLOCK_SIZE != 0 {
        return Err(format!("mxfp4_quantize_host: cols must be a non-zero multiple of 32 (got {cols})"));
    }
    let expected = rows * cols;
    if src.len() != expected {
        return Err(format!("mxfp4_quantize_host: expected {expected} floats, got {}", src.len()));
    }
    let total_blocks = expected / MXFP4_BLOCK_SIZE;
    let mut codes = vec![0u8; expected / 2];
    let mut scales = vec![0u8; total_blocks];
    for blk in 0..total_blocks {
        let block = &src[blk * MXFP4_BLOCK_SIZE..(blk + 1) * MXFP4_BLOCK_SIZE];
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let e = e8m0_from_amax(amax);
        let scale = e8m0_to_f32(e);
        scales[blk] = e;
        let out = &mut codes[blk * 16..(blk + 1) * 16];
        for i in 0..16 {
            let c0 = f32_to_fp4_e2m1(block[2 * i] / scale);
            let c1 = f32_to_fp4_e2m1(block[2 * i + 1] / scale);
            out[i] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
        }
    }
    Ok((codes, scales))
}

/// Pure-Rust CPU reference: dequantizes MXFP4 `codes[rows * cols / 2]` + E8M0 `scales[rows * cols / 32]`
/// back to FP32 `[rows, cols]`. Bit-exact with `fp4_dequantize_kernel` in `cpp/helium_fp4.cuh`.
pub fn mxfp4_dequantize_host(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if cols == 0 || cols % MXFP4_BLOCK_SIZE != 0 {
        return Err(format!("mxfp4_dequantize_host: cols must be a non-zero multiple of 32 (got {cols})"));
    }
    let total = rows * cols;
    let total_blocks = total / MXFP4_BLOCK_SIZE;
    if codes.len() != total / 2 || scales.len() != total_blocks {
        return Err(format!(
            "mxfp4_dequantize_host: expected {} code bytes / {} scales, got {} / {}",
            total / 2, total_blocks, codes.len(), scales.len()
        ));
    }
    let mut dst = vec![0.0f32; total];
    for blk in 0..total_blocks {
        let scale = e8m0_to_f32(scales[blk]);
        let inp = &codes[blk * 16..(blk + 1) * 16];
        let out = &mut dst[blk * MXFP4_BLOCK_SIZE..(blk + 1) * MXFP4_BLOCK_SIZE];
        for i in 0..16 {
            let p = inp[i];
            out[2 * i] = fp4_e2m1_to_f32(p & 0x0F) * scale;
            out[2 * i + 1] = fp4_e2m1_to_f32((p >> 4) & 0x0F) * scale;
        }
    }
    Ok(dst)
}

/// Device-resident MXFP4 (`E2M1` + `E8M0` block-32) weight `[out_features, in_features]` (4.25 bits/weight).
pub struct Mxfp4CudaWeight {
    pub codes: CudaBuf<u8>,
    pub scales: CudaBuf<u8>,
    pub out_features: usize,
    pub in_features: usize,
}

impl Mxfp4CudaWeight {
    /// Uploads MXFP4 `codes` (`out * in / 2` bytes) and E8M0 `scales` (`out * in / 32` bytes).
    /// Requires `in_features % 32 == 0` and non-zero dims.
    pub fn new(codes: &[u8], scales: &[u8], out_features: usize, in_features: usize) -> Result<Self, String> {
        if out_features == 0 || in_features == 0 || in_features % MXFP4_BLOCK_SIZE != 0 {
            return Err(format!("MXFP4 CUDA weight dims invalid: {out_features}x{in_features} (in_features must be non-zero multiple of 32)"));
        }
        let n = out_features * in_features;
        if codes.len() != n / 2 || scales.len() != n / MXFP4_BLOCK_SIZE {
            return Err(format!(
                "MXFP4 weight: expected {} code bytes / {} scales, got {} / {}",
                n / 2, n / MXFP4_BLOCK_SIZE, codes.len(), scales.len()
            ));
        }
        Ok(Self {
            codes: CudaBuf::from_slice(codes)?,
            scales: CudaBuf::from_slice(scales)?,
            out_features,
            in_features,
        })
    }
}

/// Quantizes FP32 device buffer `[rows, cols]` (`cols % 32 == 0`) to MXFP4 `codes` + E8M0 `scales` on GPU.
pub fn mxfp4_quantize_cuda(
    src: &CudaBuf<f32>, codes: &mut CudaBuf<u8>, scales: &mut CudaBuf<u8>, rows: usize, cols: usize,
) -> Result<(), String> {
    if cols == 0 || cols % MXFP4_BLOCK_SIZE != 0 {
        return Err(format!("mxfp4_quantize_cuda: cols must be non-zero multiple of 32 (got {cols})"));
    }
    let n = rows * cols;
    ql_check_len(src, n, "mxfp4_quantize src")?;
    ql_check_len(codes, n / 2, "mxfp4_quantize codes")?;
    ql_check_len(scales, n / MXFP4_BLOCK_SIZE, "mxfp4_quantize scales")?;
    let rc = unsafe { hsf_mxfp4_quantize(src.as_ptr(), codes.as_mut_ptr(), scales.as_mut_ptr(), rows as i32, cols as i32) };
    ql_rc(rc, "mxfp4_quantize")
}

/// Dequantizes MXFP4 `codes` + E8M0 `scales` to FP32 `[rows, cols]` on GPU.
pub fn mxfp4_dequantize_cuda(
    codes: &CudaBuf<u8>, scales: &CudaBuf<u8>, dst: &mut CudaBuf<f32>, rows: usize, cols: usize,
) -> Result<(), String> {
    if cols == 0 || cols % MXFP4_BLOCK_SIZE != 0 {
        return Err(format!("mxfp4_dequantize_cuda: cols must be non-zero multiple of 32 (got {cols})"));
    }
    let n = rows * cols;
    ql_check_len(codes, n / 2, "mxfp4_dequantize codes")?;
    ql_check_len(scales, n / MXFP4_BLOCK_SIZE, "mxfp4_dequantize scales")?;
    ql_check_len(dst, n, "mxfp4_dequantize dst")?;
    let rc = unsafe { hsf_mxfp4_dequantize(codes.as_ptr(), scales.as_ptr(), dst.as_mut_ptr(), rows as i32, cols as i32) };
    ql_rc(rc, "mxfp4_dequantize")
}

/// `Y[m, out] (+)= X[m, in] @ W_mxfp4[out, in]^T` on GPU (Blackwell `sm_120` MMA path or universal `uint4` path).
pub fn mxfp4_gemm_fwd_cuda(
    x: &CudaBuf<f32>, w: &Mxfp4CudaWeight, y: &mut CudaBuf<f32>, m: usize, accumulate: bool,
) -> Result<(), String> {
    ql_check_len(x, m * w.in_features, "mxfp4_gemm_fwd x")?;
    ql_check_len(y, m * w.out_features, "mxfp4_gemm_fwd y")?;
    let rc = unsafe {
        hsf_mxfp4_gemm_fwd(
            x.as_ptr(), w.codes.as_ptr(), w.scales.as_ptr(), y.as_mut_ptr(),
            m as i32, w.out_features as i32, w.in_features as i32, accumulate as i32,
        )
    };
    ql_rc(rc, "mxfp4_gemm_fwd")
}

/// GPU self-test verifying MXFP4 quantize/dequantize roundtrip and `fp4_gemm_fwd` vs FP64 reference.
/// Returns `Ok(None)` when CUDA is unavailable; otherwise `MXFP4_SELFTEST_N` values (last slot: `1.0` = pass).
pub fn mxfp4_selftest(seed: u64) -> Result<Option<[f32; MXFP4_SELFTEST_N]>, String> {
    let mut errs = [0.0f32; MXFP4_SELFTEST_N];
    match unsafe { hsf_mxfp4_selftest(seed, errs.as_mut_ptr()) } {
        1 => Ok(Some(errs)),
        0 => Ok(None),
        _ => Err("MXFP4 CUDA self-test failed (allocation or kernel error)".into()),
    }
}

#[cfg(test)]
mod qlora_tests {
    use super::*;

    #[test]
    fn qlora_selftest_runs_or_reports_unsupported() {
        match qlora_selftest(7) {
            Ok(None) => {} // no CUDA build or no sm_80+ device
            Ok(Some(e)) => {
                for i in 0..QLORA_SELFTEST_N - 1 {
                    assert!(e[i] < QLORA_SELFTEST_TOLS[i], "{} = {} (tol {})", QLORA_SELFTEST_NAMES[i], e[i], QLORA_SELFTEST_TOLS[i]);
                }
                assert_eq!(e[QLORA_SELFTEST_N - 1], 1.0);
            }
            Err(e) => panic!("{e}"),
        }
        if !cfg!(feature = "cuda") {
            assert!(CudaBuf::<f32>::alloc(16).is_err());
        }
    }

    // The shared NF4 fixture (cuda_check/nf4_vectors.txt) must be reproducible from its documented
    // rule with plain Rust f32 math: quantize w -> codes/scales, dequant, and the f64 GEMMs.
    #[test]
    fn nf4_fixture_matches_documented_rule() {
        let txt = include_str!("../cuda_check/nf4_vectors.txt");
        let mut sec: std::collections::HashMap<String, (usize, usize, Vec<String>)> = Default::default();
        let mut lines = txt.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        while let Some(h) = lines.next() {
            let p: Vec<&str> = h.split_whitespace().collect();
            let (r, c): (usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap());
            let rows: Vec<String> = (0..r).map(|_| lines.next().unwrap().to_string()).collect();
            sec.insert(p[0].to_string(), (r, c, rows));
        }
        let floats = |name: &str| -> Vec<f32> { sec[name].2.iter().flat_map(|l| l.split_whitespace().map(|v| v.parse::<f32>().unwrap())).collect() };
        let cb = floats("codebook");
        let w = floats("w");
        let (rows, cols) = (sec["w"].0, sec["w"].1);
        let scales = floats("scales");
        let deq = floats("dequant");
        let codes: Vec<u8> = sec["codes_hex"].2.iter().flat_map(|l| (0..l.len() / 2).map(move |j| u8::from_str_radix(&l[2 * j..2 * j + 2], 16).unwrap())).collect();
        assert_eq!(cb.len(), 16);
        for r in 0..rows {
            for b in 0..cols / 64 {
                let blk = &w[r * cols + b * 64..r * cols + b * 64 + 64];
                let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert_eq!(amax, scales[r * cols / 64 + b]);
                for (i, &v) in blk.iter().enumerate() {
                    let code = if amax == 0.0 {
                        7
                    } else {
                        let q = v / amax;
                        let mut best = 0;
                        for k in 1..16 {
                            if (q - cb[k]).abs() < (q - cb[best]).abs() {
                                best = k;
                            }
                        }
                        best
                    };
                    let e = r * cols + b * 64 + i;
                    let got = (codes[e / 2] >> ((e & 1) * 4)) & 15;
                    assert_eq!(got as usize, code, "code mismatch at row {r} col {}", b * 64 + i);
                    assert_eq!(deq[e], cb[code] * amax);
                }
            }
        }
        let x = floats("x");
        let y = floats("y");
        let mx = sec["x"].0;
        for m in 0..mx {
            for n in 0..rows {
                let s: f64 = (0..cols).map(|k| x[m * cols + k] as f64 * deq[n * cols + k] as f64).sum();
                assert_eq!(s as f32, y[m * rows + n]);
            }
        }
    }

    #[test]
    fn mxfp4_e2m1_codebook_and_nearest_even_rounding() {
        let expected: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // Verify all 16 codes decode & roundtrip identically (including -0.0 sign bit).
        for c in 0u8..16 {
            let v = fp4_e2m1_to_f32(c);
            assert_eq!(v.to_bits(), expected[c as usize].to_bits(), "decode mismatch for code {c}");
            assert_eq!(f32_to_fp4_e2m1(v), c, "roundtrip mismatch for code {c}");
        }
        // Verify exact nearest-even tie breaking at all 7 midpoints (positive & negative).
        let ties: [(f32, u8); 7] = [
            (0.25, 0), // tie between 0.0 (even) and 0.5 (odd) -> 0
            (0.75, 2), // tie between 0.5 (odd) and 1.0 (even) -> 2
            (1.25, 2), // tie between 1.0 (even) and 1.5 (odd) -> 2
            (1.75, 4), // tie between 1.5 (odd) and 2.0 (even) -> 4
            (2.50, 4), // tie between 2.0 (even) and 3.0 (odd) -> 4
            (3.50, 6), // tie between 3.0 (odd) and 4.0 (even) -> 6
            (5.00, 6), // tie between 4.0 (even) and 6.0 (odd) -> 6
        ];
        for (mid, even_code) in ties {
            assert_eq!(f32_to_fp4_e2m1(mid), even_code, "pos tie at {mid}");
            assert_eq!(f32_to_fp4_e2m1(-mid), even_code | 8, "neg tie at -{mid}");
        }
        // Verify just above midpoints & saturation.
        assert_eq!(f32_to_fp4_e2m1(0.2501), 1);
        assert_eq!(f32_to_fp4_e2m1(5.0001), 7);
        assert_eq!(f32_to_fp4_e2m1(100.0), 7);
        assert_eq!(f32_to_fp4_e2m1(-100.0), 15);
    }

    #[test]
    fn mxfp4_e8m0_scales() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert_eq!(e8m0_to_f32(1), 2.0f32.powi(-126));
        assert_eq!(e8m0_to_f32(254), 2.0f32.powi(127));
        assert_eq!(e8m0_to_f32(0), 2.0f32.powi(-127));
        assert!(e8m0_to_f32(255).is_nan());

        // Exact power-of-2 ceilings of amax / 6.0
        assert_eq!(e8m0_from_amax(6.0), 127);
        assert_eq!(e8m0_from_amax(12.0), 128);
        assert_eq!(e8m0_from_amax(3.0), 126);
        assert_eq!(e8m0_from_amax(6.01), 128);
        assert_eq!(e8m0_from_amax(0.0), 1);
        assert_eq!(e8m0_from_amax(f32::INFINITY), 254);
    }

    #[test]
    fn mxfp4_block32_roundtrip_and_matmul_accuracy() {
        let rows = 32;
        let cols = 128; // 4 block-32s per row
        // Deterministic pseudo-random weights in [-1.5, 1.5]
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 1.5
        };

        let mut w = (0..rows * cols).map(|_| next_f()).collect::<Vec<_>>();
        // Zero out block 0 to verify amax == 0 edge case.
        for v in &mut w[..32] {
            *v = 0.0;
        }
        // Fill block 1 with exact E2M1 codebook values (scale = 1.0) to verify zero-error roundtrip.
        for i in 0..32 {
            w[32 + i] = fp4_e2m1_to_f32((i % 16) as u8);
        }

        let (codes, scales) = mxfp4_quantize_host(&w, rows, cols).unwrap();
        assert_eq!(codes.len(), rows * cols / 2);
        assert_eq!(scales.len(), rows * cols / 32);

        let deq = mxfp4_dequantize_host(&codes, &scales, rows, cols).unwrap();
        assert_eq!(deq.len(), rows * cols);

        // Block 0 (all zeros) must roundtrip to exact 0.0
        for &v in &deq[..32] {
            assert_eq!(v, 0.0);
        }
        // Block 1 (exact E2M1 levels) must roundtrip with 0.0 error
        assert_eq!(scales[1], 127);
        for i in 0..32 {
            assert_eq!(deq[32 + i], w[32 + i], "exact E2M1 block mismatch at {i}");
        }

        // Check per-block worst-case quantization error: since scale = 2^ceil(log2(amax/6)) <= amax/3,
        // max step in E2M1 is 2.0 * scale (between 4.0 and 6.0), so max abs err <= 1.0 * scale.
        for blk in 0..(rows * cols / 32) {
            let s = e8m0_to_f32(scales[blk]);
            for i in 0..32 {
                let err = (deq[blk * 32 + i] - w[blk * 32 + i]).abs();
                assert!(err <= s + 1e-6, "block {blk} elem {i}: err {err} > scale {s}");
            }
        }

        // Matmul accuracy: Y_q = X @ W_deq^T vs Y_f = X @ W^T
        let m = 8;
        let x = (0..m * cols).map(|_| next_f()).collect::<Vec<_>>();
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for r in 0..m {
            for n in 0..rows {
                let mut y_ref = 0.0f64;
                let mut y_q = 0.0f64;
                for k in 0..cols {
                    let xv = x[r * cols + k] as f64;
                    y_ref += xv * w[n * cols + k] as f64;
                    y_q += xv * deq[n * cols + k] as f64;
                }
                sq_err += (y_q - y_ref) * (y_q - y_ref);
                sq_ref += y_ref * y_ref;
            }
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 0.15, "MXFP4 matmul relative RMSE too high: {rel_rmse}");

        // GPU self-test runs or cleanly reports unsupported on CPU-only hosts.
        match mxfp4_selftest(7) {
            Ok(None) => {}
            Ok(Some(e)) => {
                for i in 0..MXFP4_SELFTEST_N - 1 {
                    assert!(e[i] < MXFP4_SELFTEST_TOLS[i], "{} = {} (tol {})", MXFP4_SELFTEST_NAMES[i], e[i], MXFP4_SELFTEST_TOLS[i]);
                }
                assert_eq!(e[MXFP4_SELFTEST_N - 1], 1.0);
            }
            Err(e) => panic!("{e}"),
        }
    }
}
