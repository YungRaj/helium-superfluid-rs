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
}
