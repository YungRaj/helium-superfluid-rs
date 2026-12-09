//! Safe and unsafe Rust FFI bindings to Helium Superfluid's C++20 compute kernels.

unsafe extern "C" {
    /// Sets the CPU worker thread count for parallel kernel execution.
    pub fn hsf_set_num_threads(n: i32);
    /// Returns the active CPU worker thread count.
    pub fn hsf_get_num_threads() -> i32;
    /// Selects the active compute backend (`0`=CPU, `1`=Metal, `2`=CUDA, `3`=TPU).
    pub fn hsf_set_backend(backend: i32);
    /// Returns the active compute backend identifier.
    pub fn hsf_get_backend() -> i32;
    /// Returns a static null-terminated C string naming the active compute backend.
    pub fn hsf_backend_name() -> *const std::os::raw::c_char;
    /// Invalidates any device-cached weight buffers after host-side weight mutations.
    pub fn hsf_invalidate_weights();
    /// Returns non-zero if Apple Metal acceleration is available at runtime.
    pub fn hsf_metal_available() -> i32;
    /// Returns non-zero if NVIDIA CUDA acceleration is available at runtime.
    pub fn hsf_cuda_available() -> i32;
    /// Returns non-zero if TPU/XLA acceleration is available at runtime.
    pub fn hsf_tpu_available() -> i32;

    /// Allocates and initializes a resident CUDA full-model trainer handle on a specific GPU device
    /// with optional activation checkpointing.
    pub fn hsf_cuda_trainer_create_on_device(
        vocab_size: i32,
        dim: i32,
        hidden_dim: i32,
        n_layers: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_theta: f32,
        rms_norm_eps: f32,
        qk_norm: i32,
        qkv_bias: i32,
        tie_word_embeddings: i32,
        max_rows: i32,
        param_ptrs: *const *const f32,
        param_sizes: *const i64,
        m_ptrs: *const *const f32,
        v_ptrs: *const *const f32,
        n_params: i32,
        device_id: i32,
        grad_checkpoint: i32,
    ) -> *mut std::ffi::c_void;
    /// Allocates and initializes a resident CUDA full-model trainer handle (device 0, no checkpointing).
    pub fn hsf_cuda_trainer_create(
        vocab_size: i32,
        dim: i32,
        hidden_dim: i32,
        n_layers: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_theta: f32,
        rms_norm_eps: f32,
        qk_norm: i32,
        qkv_bias: i32,
        tie_word_embeddings: i32,
        max_rows: i32,
        param_ptrs: *const *const f32,
        param_sizes: *const i64,
        m_ptrs: *const *const f32,
        v_ptrs: *const *const f32,
        n_params: i32,
    ) -> *mut std::ffi::c_void;
    /// Frees a CUDA trainer handle created by [`hsf_cuda_trainer_create`].
    pub fn hsf_cuda_trainer_destroy(handle: *mut std::ffi::c_void);
    /// Zeros all device-resident gradient buffers on `handle`.
    pub fn hsf_cuda_trainer_zero_grad(handle: *mut std::ffi::c_void);
    /// Evaluates cross-entropy loss on device without accumulating gradients.
    pub fn hsf_cuda_trainer_eval_loss(
        handle: *mut std::ffi::c_void,
        tokens: *const i32,
        targets: *const i32,
        batch: i32,
        seq_len: i32,
        ignore_index: i32,
        loss_out: *mut f32,
        valid_out: *mut i32,
    ) -> i32;
    /// Runs device-resident forward + backward pass and accumulates parameter gradients.
    pub fn hsf_cuda_trainer_forward_backward(
        handle: *mut std::ffi::c_void,
        tokens: *const i32,
        targets: *const i32,
        batch: i32,
        seq_len: i32,
        ignore_index: i32,
        loss_out: *mut f32,
        valid_out: *mut i32,
    ) -> i32;
    /// Runs fused AdamW optimizer update with gradient clipping on device.
    pub fn hsf_cuda_trainer_adamw_step(
        handle: *mut std::ffi::c_void,
        grad_scale: f32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip: f32,
        step_num: i32,
        gnorm_out: *mut f32,
    ) -> i32;
    /// Copies device-resident parameters and AdamW moments back to host slices.
    pub fn hsf_cuda_trainer_sync_to_host(
        handle: *mut std::ffi::c_void,
        param_ptrs: *const *mut f32,
        m_ptrs: *const *mut f32,
        v_ptrs: *const *mut f32,
        n_params: i32,
    );
    /// Averages FP32 gradients across multiple device-resident CUDA trainers (sum -> scale 1/N -> broadcast).
    pub fn hsf_cuda_trainer_allreduce_grads(
        handles: *const *mut std::ffi::c_void,
        n_devices: i32,
    ) -> i32;

    /// Cross-checks the tensor-core (mma) training attention kernels against the FP32 tiled ones on
    /// random inputs; writes `[out rel, lse abs, dq rel, dk rel, dv rel]` errors to `errs_out`.
    /// Returns 1 if run, 0 if the mma path is unsupported (device < sm_80 / head_dim), -1 on failure.
    pub fn hsf_cuda_attn_selftest(
        batch: i32,
        seq: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        seed: u64,
        errs_out: *mut f32,
    ) -> i32;
    /// Times training attention fwd/bwd per kernel family; writes ms
    /// `[naive fwd, naive bwd, tiled fwd, tiled bwd, mma fwd, mma bwd]` (-1 = unsupported/skipped).
    pub fn hsf_cuda_attn_bench(
        batch: i32,
        seq: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        iters: i32,
        include_naive: i32,
        ms_out: *mut f32,
    ) -> i32;

    /// Converts `n` IEEE-754 BF16 values (`u16`) to F32.
    pub fn hsf_bf16_to_f32(src: *const u16, dst: *mut f32, n: i32);
    /// Converts `n` F32 values to IEEE-754 BF16 (`u16`).
    pub fn hsf_f32_to_bf16(src: *const f32, dst: *mut u16, n: i32);
    /// Converts `n` IEEE-754 FP16 values (`u16`) to F32.
    pub fn hsf_f16_to_f32(src: *const u16, dst: *mut f32, n: i32);
    /// Quantizes `n` F32 values into symmetric `Q8_0` (`i8` + per-block `f32` scale).
    pub fn hsf_quantize_q8_0(src: *const f32, q: *mut i8, scales: *mut f32, n: i32, block_size: i32);
    /// Computes matrix multiplication `C = A * B^T` with `Q8_0`-quantized `B`.
    pub fn hsf_sgemm_q8_0(
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        b_q: *const i8,
        b_scales: *const f32,
        block_size: i32,
        c: *mut f32,
    );
    /// Quantizes a `[rows, cols]` F32 matrix into symmetric block-32 `Q4_0` (`u8` packed nibbles + `f32` scales).
    pub fn hsf_quantize_q4_0(
        src: *const f32,
        packed: *mut u8,
        scales: *mut f32,
        rows: i32,
        cols: i32,
    );
    /// Computes matrix multiplication `C = A * B^T` with block-32 `Q4_0`-quantized `B`.
    pub fn hsf_sgemm_q4_0(
        a: *const f32,
        b_packed: *const u8,
        b_scales: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
    );

    /// Row-major single-precision matrix multiplication (`C = alpha * op(A) * op(B) + beta * C`).
    pub fn hsf_sgemm(
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    /// Forward RMSNorm over `rows` vectors of width `dim`.
    pub fn hsf_rmsnorm_fwd(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        inv_rms: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    );

    /// Backward pass for RMSNorm, accumulating `dx` and `dweight`.
    pub fn hsf_rmsnorm_bwd(
        dout: *const f32,
        x: *const f32,
        weight: *const f32,
        inv_rms: *const f32,
        dx: *mut f32,
        dweight: *mut f32,
        rows: i32,
        dim: i32,
    );

    /// Applies Rotary Position Embeddings (RoPE) in-place to `q` and optionally `k`.
    pub fn hsf_rope_fwd(
        q: *mut f32,
        k: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        theta: f32,
    );

    /// Backward pass for Rotary Position Embeddings (RoPE) on `dq` and optionally `dk`.
    pub fn hsf_rope_bwd(
        dq: *mut f32,
        dk: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        theta: f32,
    );

    /// Computes SwiGLU activation `silu(gate) * up` into `out`.
    pub fn hsf_swiglu_fwd(gate: *const f32, up: *const f32, out: *mut f32, n: i32);

    /// Backward pass for SwiGLU activation into `dgate` and `dup`.
    pub fn hsf_swiglu_bwd(
        dout: *const f32,
        gate: *const f32,
        up: *const f32,
        dgate: *mut f32,
        dup: *mut f32,
        n: i32,
    );

    /// Forward causal Grouped-Query Attention (GQA) with online softmax and optional LSE output.
    pub fn hsf_causal_gqa_fwd(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        lse: *mut f32,
        batch: i32,
        seq_q: i32,
        seq_kv: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        scale: f32,
    );

    /// Backward pass for causal Grouped-Query Attention (GQA).
    pub fn hsf_causal_gqa_bwd(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *const f32,
        lse: *const f32,
        dout: *const f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        batch: i32,
        seq_q: i32,
        seq_kv: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        scale: f32,
    );

    /// Fused numerically-stable cross-entropy loss and optional gradient `dlogits`.
    pub fn hsf_cross_entropy_fwd_bwd(
        logits: *const f32,
        targets: *const i32,
        dlogits: *mut f32,
        loss_out: *mut f32,
        valid_count_out: *mut i32,
        rows: i32,
        vocab_size: i32,
        ignore_index: i32,
    );

    /// In-place decoupled AdamW optimizer update for a parameter slice.
    pub fn hsf_adamw_step(
        param: *mut f32,
        grad: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        grad_scale: f32,
    );

    /// Elementwise vector addition `out = a + b`.
    pub fn hsf_vec_add(a: *const f32, b: *const f32, out: *mut f32, n: i32);
    /// Elementwise fused multiply-add `y += alpha * x`.
    pub fn hsf_vec_axpy(alpha: f32, x: *const f32, y: *mut f32, n: i32);
}

/// Hardware execution backend for Helium Superfluid kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DeviceBackend {
    /// Multi-threaded CPU / SIMD / BLAS backend.
    Cpu = 0,
    /// Apple Metal GPU backend.
    Metal = 1,
    /// NVIDIA CUDA / cuBLAS backend.
    Cuda = 2,
    /// Google TPU / XLA backend.
    Tpu = 3,
}

/// Selects the active compute backend.
pub fn set_backend(backend: DeviceBackend) {
    unsafe { hsf_set_backend(backend as i32) };
}

/// Invalidates cached device weights so subsequent calls re-upload modified host buffers.
pub fn invalidate_weights() {
    unsafe { hsf_invalidate_weights() };
}

/// Returns the currently active [`DeviceBackend`].
pub fn get_backend() -> DeviceBackend {
    match unsafe { hsf_get_backend() } {
        1 => DeviceBackend::Metal,
        2 => DeviceBackend::Cuda,
        3 => DeviceBackend::Tpu,
        _ => DeviceBackend::Cpu,
    }
}

/// Returns the human-readable name of the active compute backend.
pub fn backend_name() -> String {
    unsafe {
        let ptr = hsf_backend_name();
        std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// Returns `true` if Apple Metal GPU acceleration is available at runtime.
pub fn metal_available() -> bool {
    unsafe { hsf_metal_available() > 0 }
}

/// Returns `true` if a CUDA-capable device and runtime are available.
pub fn cuda_available() -> bool {
    unsafe { hsf_cuda_available() > 0 }
}

/// Returns the number of visible CUDA devices (`0` if CUDA is unavailable).
pub fn cuda_device_count() -> usize {
    unsafe { hsf_cuda_available().max(0) as usize }
}

/// RAII wrapper around a device-resident CUDA transformer training context.
pub struct CudaDeviceTrainer {
    handle: *mut std::ffi::c_void,
    device_id: i32,
}

// Each `CudaDeviceTrainer` owns an independent device context and sets `cudaSetDevice(device_id)`
// at the start of every C API call, so distinct trainers can execute concurrently on separate GPUs.
unsafe impl Send for CudaDeviceTrainer {}
unsafe impl Sync for CudaDeviceTrainer {}

impl CudaDeviceTrainer {
    /// Creates a new CUDA-resident trainer on `device_id` with optional activation checkpointing.
    ///
    /// # Safety
    /// All pointer slices must point to valid contiguous buffers matching `param_sizes` for the
    /// duration of initialization.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new_on_device(
        vocab_size: usize,
        dim: usize,
        hidden_dim: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_norm_eps: f32,
        qk_norm: bool,
        qkv_bias: bool,
        tie_word_embeddings: bool,
        max_rows: usize,
        param_ptrs: &[*const f32],
        param_sizes: &[i64],
        m_ptrs: &[*const f32],
        v_ptrs: &[*const f32],
        device_id: i32,
        grad_checkpoint: bool,
    ) -> Option<Self> {
        let handle = unsafe {
            hsf_cuda_trainer_create_on_device(
                vocab_size as i32,
                dim as i32,
                hidden_dim as i32,
                n_layers as i32,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                rope_theta,
                rms_norm_eps,
                qk_norm as i32,
                qkv_bias as i32,
                tie_word_embeddings as i32,
                max_rows as i32,
                param_ptrs.as_ptr(),
                param_sizes.as_ptr(),
                m_ptrs.as_ptr(),
                v_ptrs.as_ptr(),
                param_ptrs.len() as i32,
                device_id,
                grad_checkpoint as i32,
            )
        };
        if handle.is_null() {
            None
        } else {
            Some(Self { handle, device_id })
        }
    }

    /// Creates a new CUDA-resident trainer on device 0 without activation checkpointing.
    ///
    /// # Safety
    /// All pointer slices must point to valid contiguous buffers matching `param_sizes` for the
    /// duration of initialization.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        vocab_size: usize,
        dim: usize,
        hidden_dim: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_norm_eps: f32,
        qk_norm: bool,
        qkv_bias: bool,
        tie_word_embeddings: bool,
        max_rows: usize,
        param_ptrs: &[*const f32],
        param_sizes: &[i64],
        m_ptrs: &[*const f32],
        v_ptrs: &[*const f32],
    ) -> Option<Self> {
        unsafe {
            Self::new_on_device(
                vocab_size,
                dim,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta,
                rms_norm_eps,
                qk_norm,
                qkv_bias,
                tie_word_embeddings,
                max_rows,
                param_ptrs,
                param_sizes,
                m_ptrs,
                v_ptrs,
                0,
                false,
            )
        }
    }

    /// Returns the CUDA device index this trainer is bound to.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Averages FP32 gradients across all `trainers` (sum into device 0, scale by `1/N`, broadcast).
    pub fn allreduce_grads(trainers: &[Self]) -> bool {
        if trainers.len() <= 1 {
            return true;
        }
        let handles: Vec<*mut std::ffi::c_void> = trainers.iter().map(|t| t.handle).collect();
        unsafe { hsf_cuda_trainer_allreduce_grads(handles.as_ptr(), handles.len() as i32) != 0 }
    }

    /// Zeros all device-resident gradient buffers.
    pub fn zero_grad(&self) {
        unsafe { hsf_cuda_trainer_zero_grad(self.handle) };
    }

    /// Evaluates cross-entropy loss on device and returns `(loss_sum, valid_token_count)`.
    pub fn eval_loss(&self, tokens: &[i32], targets: &[i32], batch: usize, seq_len: usize, ignore_index: i32) -> (f32, usize) {
        let mut loss = 0.0f32;
        let mut valid = 0i32;
        unsafe {
            hsf_cuda_trainer_eval_loss(
                self.handle,
                tokens.as_ptr(),
                targets.as_ptr(),
                batch as i32,
                seq_len as i32,
                ignore_index,
                &mut loss,
                &mut valid,
            );
        }
        (loss, valid as usize)
    }

    /// Runs device forward + backward pass and returns `(loss_sum, valid_token_count)`.
    pub fn forward_backward(&self, tokens: &[i32], targets: &[i32], batch: usize, seq_len: usize, ignore_index: i32) -> (f32, usize) {
        let mut loss = 0.0f32;
        let mut valid = 0i32;
        unsafe {
            hsf_cuda_trainer_forward_backward(
                self.handle,
                tokens.as_ptr(),
                targets.as_ptr(),
                batch as i32,
                seq_len as i32,
                ignore_index,
                &mut loss,
                &mut valid,
            );
        }
        (loss, valid as usize)
    }

    /// Applies an AdamW optimizer step on device with optional global gradient norm clipping, returning the pre-clip gradient norm.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        grad_scale: f32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip: f32,
        step_num: usize,
    ) -> f32 {
        let mut gnorm = 0.0f32;
        unsafe {
            hsf_cuda_trainer_adamw_step(
                self.handle,
                grad_scale,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                grad_clip,
                step_num as i32,
                &mut gnorm,
            );
        }
        gnorm
    }

    /// Copies device parameters and AdamW moment buffers back to host memory.
    ///
    /// # Safety
    /// Each pointer in `param_ptrs`, `m_ptrs`, and `v_ptrs` must be valid and writable for the
    /// full size of the corresponding parameter tensor.
    pub unsafe fn sync_to_host(&self, param_ptrs: &mut [*mut f32], m_ptrs: &mut [*mut f32], v_ptrs: &mut [*mut f32]) {
        unsafe {
            hsf_cuda_trainer_sync_to_host(
                self.handle,
                param_ptrs.as_ptr(),
                m_ptrs.as_ptr(),
                v_ptrs.as_ptr(),
                param_ptrs.len() as i32,
            );
        }
    }
}

impl Drop for CudaDeviceTrainer {
    fn drop(&mut self) {
        unsafe { hsf_cuda_trainer_destroy(self.handle) };
    }
}

/// Compares the tensor-core (mma) CUDA training attention kernels with the FP32 tiled kernels on
/// random inputs. Returns `Ok(Some([out_rel, lse_abs, dq_rel, dk_rel, dv_rel]))`, `Ok(None)` if the
/// mma path is unsupported on this device/head_dim, or `Err` on a CUDA failure.
pub fn cuda_attn_selftest(
    batch: usize,
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seed: u64,
) -> Result<Option<[f32; 5]>, String> {
    let mut errs = [0.0f32; 5];
    let rc = unsafe {
        hsf_cuda_attn_selftest(batch as i32, seq as i32, n_heads as i32, n_kv_heads as i32, head_dim as i32, seed, errs.as_mut_ptr())
    };
    match rc {
        1 => Ok(Some(errs)),
        0 => Ok(None),
        _ => Err("CUDA attention selftest failed (allocation or kernel error)".into()),
    }
}

/// Benchmarks CUDA training attention (forward, backward ms per call) for each kernel family:
/// `[naive, tiled, mma]`, each `Some((fwd_ms, bwd_ms))` or `None` if unsupported/skipped.
pub fn cuda_attn_bench(
    batch: usize,
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    iters: usize,
    include_naive: bool,
) -> Result<[Option<(f32, f32)>; 3], String> {
    let mut ms = [-1.0f32; 6];
    let rc = unsafe {
        hsf_cuda_attn_bench(
            batch as i32,
            seq as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            iters as i32,
            include_naive as i32,
            ms.as_mut_ptr(),
        )
    };
    if rc != 1 {
        return Err("CUDA attention benchmark failed (allocation or kernel error)".into());
    }
    let pick = |i: usize| if ms[2 * i] >= 0.0 { Some((ms[2 * i], ms[2 * i + 1])) } else { None };
    Ok([pick(0), pick(1), pick(2)])
}

/// Automatically selects the fastest available backend (`Cuda` -> `Tpu` -> `Metal` -> `Cpu`).
pub fn auto_select_backend() -> DeviceBackend {
    if unsafe { hsf_cuda_available() } > 0 {
        set_backend(DeviceBackend::Cuda);
        DeviceBackend::Cuda
    } else if unsafe { hsf_tpu_available() } > 0 {
        set_backend(DeviceBackend::Tpu);
        DeviceBackend::Tpu
    } else if unsafe { hsf_metal_available() } > 0 {
        set_backend(DeviceBackend::Metal);
        DeviceBackend::Metal
    } else {
        set_backend(DeviceBackend::Cpu);
        DeviceBackend::Cpu
    }
}

/// Converts a slice of BF16 (`u16`) values into F32.
pub fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    unsafe { hsf_bf16_to_f32(src.as_ptr(), dst.as_mut_ptr(), src.len() as i32) };
}

/// Converts a slice of FP16 (`u16`) values into F32.
pub fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    unsafe { hsf_f16_to_f32(src.as_ptr(), dst.as_mut_ptr(), src.len() as i32) };
}

/// Quantizes an F32 slice into symmetric `Q8_0` blocks, returning `(quantized_i8, block_scales)`.
pub fn quantize_q8_0(src: &[f32], block_size: usize) -> (Vec<i8>, Vec<f32>) {
    let n = src.len();
    let num_blocks = (n + block_size - 1) / block_size;
    let mut q = vec![0i8; n];
    let mut scales = vec![0.0f32; num_blocks];
    unsafe {
        hsf_quantize_q8_0(
            src.as_ptr(),
            q.as_mut_ptr(),
            scales.as_mut_ptr(),
            n as i32,
            block_size as i32,
        );
    }
    (q, scales)
}

/// Computes `C = A * B^T` where `B` is `Q8_0`-quantized with `block_size`.
pub fn sgemm_q8_0(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_q: &[i8],
    b_scales: &[f32],
    block_size: usize,
    c: &mut [f32],
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b_q.len(), n * k);
    assert_eq!(c.len(), m * n);
    unsafe {
        hsf_sgemm_q8_0(
            m as i32,
            n as i32,
            k as i32,
            a.as_ptr(),
            b_q.as_ptr(),
            b_scales.as_ptr(),
            block_size as i32,
            c.as_mut_ptr(),
        );
    }
}

/// Number of weights per symmetric `Q4_0` quantization block.
pub const Q4_0_BLOCK_SIZE: usize = 32;

/// Quantizes a row-major `[rows, cols]` F32 matrix into symmetric block-32 `Q4_0` format.
///
/// Each block of 32 weights stores one `f32` scale (`amax / 7.0`) and 16 packed bytes where:
/// - low nibble  (`byte & 0x0F`): `q[0..16] + 8` in `0..=15`
/// - high nibble (`byte >> 4`):   `q[16..32] + 8` in `0..=15`
///
/// Returns `(packed_bytes, scales)` with lengths `rows * ceil(cols / 32) * 16` and `rows * ceil(cols / 32)`.
pub fn quantize_q4_0(src: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(src.len(), rows * cols);
    let blocks_per_row = cols.div_ceil(Q4_0_BLOCK_SIZE);
    let mut packed = vec![0u8; rows * blocks_per_row * 16];
    let mut scales = vec![0.0f32; rows * blocks_per_row];
    unsafe {
        hsf_quantize_q4_0(
            src.as_ptr(),
            packed.as_mut_ptr(),
            scales.as_mut_ptr(),
            rows as i32,
            cols as i32,
        );
    }
    (packed, scales)
}

/// Computes `C = A * B^T` (`[m, k] * [n, k]^T -> [m, n]`) where `B` is block-32 `Q4_0`-quantized.
pub fn sgemm_q4_0(
    a: &[f32],
    b_packed: &[u8],
    b_scales: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let blocks_per_row = k.div_ceil(Q4_0_BLOCK_SIZE);
    assert_eq!(a.len(), m * k);
    assert_eq!(b_packed.len(), n * blocks_per_row * 16);
    assert_eq!(b_scales.len(), n * blocks_per_row);
    assert_eq!(c.len(), m * n);
    unsafe {
        hsf_sgemm_q4_0(
            a.as_ptr(),
            b_packed.as_ptr(),
            b_scales.as_ptr(),
            c.as_mut_ptr(),
            m as i32,
            n as i32,
            k as i32,
        );
    }
}

/// Sets the CPU kernel thread count.
pub fn set_num_threads(n: usize) {
    unsafe { hsf_set_num_threads(n as i32) };
}

/// Returns the active CPU kernel thread count.
pub fn get_num_threads() -> usize {
    unsafe { hsf_get_num_threads() as usize }
}

/// Row-major SGEMM: C = alpha * op(A) * op(B) + beta * C
pub fn sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    let lda = if trans_a { m } else { k };
    let ldb = if trans_b { k } else { n };
    let ldc = n;
    assert!(a.len() >= if trans_a { k * m } else { m * k });
    assert!(b.len() >= if trans_b { n * k } else { k * n });
    assert!(c.len() >= m * n);
    unsafe {
        hsf_sgemm(
            trans_a as i32,
            trans_b as i32,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// Applies forward RMSNorm across `rows` of length `dim`, optionally recording `inv_rms`.
pub fn rmsnorm_fwd(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    inv_rms: Option<&mut [f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(weight.len(), dim);
    assert_eq!(out.len(), rows * dim);
    let inv_ptr = match inv_rms {
        Some(buf) => {
            assert_eq!(buf.len(), rows);
            buf.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        hsf_rmsnorm_fwd(
            x.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            inv_ptr,
            rows as i32,
            dim as i32,
            eps,
        );
    }
}

/// Computes backward RMSNorm gradients `dx` and `dweight`.
pub fn rmsnorm_bwd(
    dout: &[f32],
    x: &[f32],
    weight: &[f32],
    inv_rms: &[f32],
    dx: &mut [f32],
    dweight: &mut [f32],
    rows: usize,
    dim: usize,
) {
    assert_eq!(dout.len(), rows * dim);
    assert_eq!(x.len(), rows * dim);
    assert_eq!(weight.len(), dim);
    assert_eq!(inv_rms.len(), rows);
    assert_eq!(dx.len(), rows * dim);
    assert_eq!(dweight.len(), dim);
    unsafe {
        hsf_rmsnorm_bwd(
            dout.as_ptr(),
            x.as_ptr(),
            weight.as_ptr(),
            inv_rms.as_ptr(),
            dx.as_mut_ptr(),
            dweight.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
}

/// Applies forward Rotary Position Embeddings (RoPE) in-place to `q` and optionally `k`.
pub fn rope_fwd(
    q: &mut [f32],
    k: Option<&mut [f32]>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
) {
    assert_eq!(q.len(), batch * seq_len * n_heads * head_dim);
    let k_ptr = match k {
        Some(kb) => {
            assert_eq!(kb.len(), batch * seq_len * n_kv_heads * head_dim);
            kb.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        hsf_rope_fwd(
            q.as_mut_ptr(),
            k_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos_offset as i32,
            theta,
        );
    }
}

/// Applies backward Rotary Position Embeddings (RoPE) in-place to `dq` and optionally `dk`.
pub fn rope_bwd(
    dq: &mut [f32],
    dk: Option<&mut [f32]>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
) {
    assert_eq!(dq.len(), batch * seq_len * n_heads * head_dim);
    let dk_ptr = match dk {
        Some(kb) => {
            assert_eq!(kb.len(), batch * seq_len * n_kv_heads * head_dim);
            kb.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        hsf_rope_bwd(
            dq.as_mut_ptr(),
            dk_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos_offset as i32,
            theta,
        );
    }
}

/// Computes SwiGLU forward pass `silu(gate) * up` into `out`.
pub fn swiglu_fwd(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    unsafe { hsf_swiglu_fwd(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n as i32) };
}

/// Computes SwiGLU backward pass into `dgate` and `dup`.
pub fn swiglu_bwd(
    dout: &[f32],
    gate: &[f32],
    up: &[f32],
    dgate: &mut [f32],
    dup: &mut [f32],
) {
    let n = dout.len();
    assert_eq!(gate.len(), n);
    assert_eq!(up.len(), n);
    assert_eq!(dgate.len(), n);
    assert_eq!(dup.len(), n);
    unsafe {
        hsf_swiglu_bwd(
            dout.as_ptr(),
            gate.as_ptr(),
            up.as_ptr(),
            dgate.as_mut_ptr(),
            dup.as_mut_ptr(),
            n as i32,
        );
    }
}

/// Computes forward causal Grouped-Query Attention (GQA) with optional log-sum-exp output.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    lse: Option<&mut [f32]>,
    batch: usize,
    seq_q: usize,
    seq_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    scale: f32,
) {
    let lse_ptr = match lse {
        Some(buf) => {
            assert_eq!(buf.len(), batch * n_heads * seq_q);
            buf.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        hsf_causal_gqa_fwd(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_mut_ptr(),
            lse_ptr,
            batch as i32,
            seq_q as i32,
            seq_kv as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos_offset as i32,
            scale,
        );
    }
}

/// Computes backward causal Grouped-Query Attention (GQA) gradients `dq`, `dk`, and `dv`.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    lse: &[f32],
    dout: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    batch: usize,
    seq_q: usize,
    seq_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    scale: f32,
) {
    unsafe {
        hsf_causal_gqa_bwd(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_ptr(),
            lse.as_ptr(),
            dout.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            batch as i32,
            seq_q as i32,
            seq_kv as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos_offset as i32,
            scale,
        );
    }
}

/// Computes cross-entropy loss and optional logit gradients, returning `(loss_sum, valid_tokens)`.
pub fn cross_entropy_fwd_bwd(
    logits: &[f32],
    targets: &[i32],
    mut dlogits: Option<&mut [f32]>,
    rows: usize,
    vocab_size: usize,
    ignore_index: i32,
) -> (f32, usize) {
    assert_eq!(logits.len(), rows * vocab_size);
    assert_eq!(targets.len(), rows);
    let dptr = match dlogits.as_deref_mut() {
        Some(buf) => {
            assert_eq!(buf.len(), rows * vocab_size);
            buf.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    let mut loss = 0.0f32;
    let mut valid_count = 0i32;
    unsafe {
        hsf_cross_entropy_fwd_bwd(
            logits.as_ptr(),
            targets.as_ptr(),
            dptr,
            &mut loss,
            &mut valid_count,
            rows as i32,
            vocab_size as i32,
            ignore_index,
        );
    }
    (loss, valid_count as usize)
}

/// Performs a decoupled AdamW update on `param` with bias-correction factors `bc1` and `bc2`.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,
    bc2: f32,
    grad_scale: f32,
) {
    let n = param.len();
    assert_eq!(grad.len(), n);
    assert_eq!(m.len(), n);
    assert_eq!(v.len(), n);
    unsafe {
        hsf_adamw_step(
            param.as_mut_ptr(),
            grad.as_ptr(),
            m.as_mut_ptr(),
            v.as_mut_ptr(),
            n as i32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1,
            bc2,
            grad_scale,
        );
    }
}

/// Computes elementwise vector addition `out = a + b`.
pub fn vec_add(a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(out.len(), n);
    unsafe { hsf_vec_add(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n as i32) };
}

/// Computes elementwise vector axpy `y += alpha * x`.
pub fn vec_axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    assert_eq!(y.len(), n);
    unsafe { hsf_vec_axpy(alpha, x.as_ptr(), y.as_mut_ptr(), n as i32) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgemm() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        let mut c = [0.0f32; 4]; // 2x2
        sgemm(false, false, 2, 2, 3, 1.0, &a, &b, 0.0, &mut c);
        assert!((c[0] - 58.0).abs() < 1e-4);
        assert!((c[1] - 64.0).abs() < 1e-4);
        assert!((c[2] - 139.0).abs() < 1e-4);
        assert!((c[3] - 154.0).abs() < 1e-4);
    }

    #[test]
    fn test_rope_roundtrip() {
        let orig_q = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut q = orig_q.clone();
        rope_fwd(&mut q, None, 1, 2, 1, 1, 4, 3, 10000.0);
        assert!((q[0] - orig_q[0]).abs() > 1e-3);
        rope_bwd(&mut q, None, 1, 2, 1, 1, 4, 3, 10000.0);
        for (a, b) in q.iter().zip(orig_q.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn test_rmsnorm_grad_check() {
        let x = vec![0.5f32, -1.2, 0.8, 1.5, -0.3, 0.9, 2.1, -0.7];
        let w = vec![1.1f32, 0.9, 1.2, 0.8];
        let dout = vec![0.3f32, -0.5, 0.7, 0.2, 0.1, 0.4, -0.6, 0.8];
        let mut out = vec![0.0f32; 8];
        let mut inv_rms = vec![0.0f32; 2];
        rmsnorm_fwd(&x, &w, &mut out, Some(&mut inv_rms), 2, 4, 1e-5);

        let mut dx = vec![0.0f32; 8];
        let mut dw = vec![0.0f32; 4];
        rmsnorm_bwd(&dout, &x, &w, &inv_rms, &mut dx, &mut dw, 2, 4);

        let eps = 1e-3f32;
        for i in 0..8 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let mut op = vec![0.0f32; 8];
            let mut om = vec![0.0f32; 8];
            rmsnorm_fwd(&xp, &w, &mut op, None, 2, 4, 1e-5);
            rmsnorm_fwd(&xm, &w, &mut om, None, 2, 4, 1e-5);
            let num: f32 = op.iter().zip(om.iter()).zip(dout.iter())
                .map(|((p, m), d)| (p - m) * d / (2.0 * eps))
                .sum();
            assert!((dx[i] - num).abs() < 1e-2, "dx[{i}]={} vs {num}", dx[i]);
        }
    }

    #[test]
    fn test_q8_and_bf16_and_metal() {
        // bf16: 1.0f32 is 0x3f80_0000 -> bf16 0x3f80
        let bf = [0x3f80u16, 0xc000u16]; // 1.0, -2.0
        let mut f = [0.0f32; 2];
        bf16_to_f32(&bf, &mut f);
        assert!((f[0] - 1.0).abs() < 1e-6);
        assert!((f[1] + 2.0).abs() < 1e-6);

        // Q8_0 quantized matmul vs float sgemm
        let a: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect(); // 2x32
        let b: Vec<f32> = (0..96).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect(); // 3x32
        let (bq, bsc) = quantize_q8_0(&b, 32);
        let mut c_ref = [0.0f32; 6];
        let mut c_q8 = [0.0f32; 6];
        sgemm(false, true, 2, 3, 32, 1.0, &a, &b, 0.0, &mut c_ref);
        sgemm_q8_0(2, 3, 32, &a, &bq, &bsc, 32, &mut c_q8);
        for (r, q) in c_ref.iter().zip(c_q8.iter()) {
            assert!((r - q).abs() < 0.05, "ref={r} vs q8={q}");
        }

        // Metal GPU check if on Apple Silicon
        let prev = get_backend();
        set_backend(DeviceBackend::Metal);
        let a_big = vec![1.0f32; 64 * 64];
        let b_big = vec![2.0f32; 64 * 64];
        let mut c_big = vec![0.0f32; 64 * 64];
        sgemm(false, false, 64, 64, 64, 1.0, &a_big, &b_big, 0.0, &mut c_big);
        assert!((c_big[0] - 128.0).abs() < 1e-3);
        set_backend(prev);
    }
}

// ============================================================================================
// QLoRA / Qwen3-MoE CUDA kernels (cpp/helium_qlora.cu, C ABI in cpp/helium_qlora_api.h).
// All tensors live in device memory ([`CudaBuf`]); without the `cuda` feature (or without an
// sm_80+ GPU) every compute entry point reports "unsupported". Layouts: docs/moe_qlora_design.md.
// ============================================================================================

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

fn ql_rc(rc: i32, what: &str) -> Result<(), String> {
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

fn ql_check_len<T: CudaScalar>(b: &CudaBuf<T>, need: usize, name: &str) -> Result<(), String> {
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

// ============================================================================================
// Qwen3-MoE GPU training runtime kernels (cpp/helium_moe_ops.cu, C ABI cpp/helium_moe_ops_api.h).
// Raw device-pointer FFI used by `helium_moe::gpu` (which owns allocation, device selection and
// safety). All pointers live on the CURRENT device (`hsf_mo_set_device`). Without the `cuda`
// feature the C++ stubs report no devices / "unsupported" (0).
// ============================================================================================
unsafe extern "C" {
    pub fn hsf_mo_device_count() -> i32;
    pub fn hsf_mo_set_device(dev: i32) -> i32;
    pub fn hsf_mo_get_device() -> i32;
    pub fn hsf_mo_device_info(dev: i32, cc_major: *mut i32, cc_minor: *mut i32, free_bytes: *mut u64, total_bytes: *mut u64) -> i32;
    pub fn hsf_mo_copy_d2d(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: u64) -> i32;
    pub fn hsf_mo_copy_peer(dst: *mut std::ffi::c_void, dst_dev: i32, src: *const std::ffi::c_void, src_dev: i32, bytes: u64) -> i32;
    pub fn hsf_mo_embed(table: *const u16, tokens: *const i32, x: *mut f32, n: i32, hidden: i32, vocab: i32) -> i32;
    pub fn hsf_mo_rmsnorm_fwd(x: *const f32, w: *const f32, y: *mut f32, rows: i32, dim: i32, eps: f32) -> i32;
    pub fn hsf_mo_rmsnorm_bwd(x: *const f32, w: *const f32, dy: *const f32, dx: *mut f32, rows: i32, dim: i32, eps: f32, accumulate: i32) -> i32;
    pub fn hsf_mo_headnorm_rope_fwd(
        raw: *const f32, w: *const f32, cos_t: *const f32, sin_t: *const f32, out: *mut f32, tokens: i32, heads: i32, head_dim: i32, seq: i32, eps: f32,
    ) -> i32;
    pub fn hsf_mo_headnorm_rope_bwd(
        raw: *const f32, w: *const f32, cos_t: *const f32, sin_t: *const f32, dout: *const f32, draw: *mut f32, tokens: i32, heads: i32, head_dim: i32,
        seq: i32, eps: f32,
    ) -> i32;
    pub fn hsf_mo_add_bias(y: *mut f32, b: *const f32, rows: i32, dim: i32) -> i32;
    pub fn hsf_mo_swiglu_fwd(g: *const f32, u: *const f32, act: *mut f32, n: i64) -> i32;
    pub fn hsf_mo_swiglu_bwd(dact: *const f32, g: *const f32, u: *const f32, dg: *mut f32, du: *mut f32, n: i64) -> i32;
    pub fn hsf_mo_attn_fwd(
        q: *const f32, k: *const f32, v: *const f32, out: *mut f32, lse: *mut f32, batch: i32, seq: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32,
        scale: f32,
    ) -> i32;
    pub fn hsf_mo_attn_bwd(
        q: *const f32, k: *const f32, v: *const f32, out: *const f32, lse: *const f32, dout: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32,
        dbuf: *mut f32, batch: i32, seq: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32,
    ) -> i32;
    pub fn hsf_mo_lm_logits(hn: *const f32, w: *const u16, logits: *mut f32, scratch: *mut u16, rows: i32, hidden: i32, vocab: i32) -> i32;
    pub fn hsf_mo_lm_dx(dlogits: *const f32, w: *const u16, dhn: *mut f32, scratch: *mut u16, rows: i32, hidden: i32, vocab: i32, accumulate: i32) -> i32;
    pub fn hsf_mo_ce_rows(
        logits: *mut f32, targets: *const i32, weights: *const f32, lse: *mut f32, logp: *mut f32, rows: i32, vocab: i32, write_grad: i32,
    ) -> i32;
    pub fn hsf_mo_sumsq(x: *const f32, n: i64, dev_scratch: *mut f64, host_out: *mut f64) -> i32;
    pub fn hsf_mo_adamw(
        p: *mut f32, grad: *const f32, m: *mut f32, v: *mut f32, n: i64, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, bc1: f32, bc2: f32,
        gscale: f32,
    ) -> i32;
    pub fn hsf_mo_selftest(seed: u64, errs_out: *mut f32) -> i32;
}

/// Number of values written by [`moe_ops_selftest`].
pub const MOE_OPS_SELFTEST_N: usize = 16;
/// Slot names of [`moe_ops_selftest`] (same order as `MO_ST_*` in cpp/helium_moe_ops.cuh).
pub const MOE_OPS_SELFTEST_NAMES: [&str; MOE_OPS_SELFTEST_N] = [
    "embed", "rmsnorm_fwd", "rmsnorm_bwd", "headnorm_rope_fwd", "headnorm_rope_bwd", "rope_only", "swiglu", "lm_logits", "lm_dx", "ce_logp",
    "ce_grad", "sumsq", "adamw", "bias", "ref_vs_fd", "all_pass",
];

/// Runs the GPU training-runtime kernel self-test on the current device: `Ok(Some(errs))` (last slot
/// 1.0 = all passed), `Ok(None)` if CUDA is unavailable, `Err` on a CUDA failure.
pub fn moe_ops_selftest(seed: u64) -> Result<Option<[f32; MOE_OPS_SELFTEST_N]>, String> {
    let mut e = [0.0f32; MOE_OPS_SELFTEST_N];
    match unsafe { hsf_mo_selftest(seed, e.as_mut_ptr()) } {
        1 => Ok(Some(e)),
        0 => Ok(None),
        _ => Err("hsf_mo_selftest: CUDA error".into()),
    }
}

// ============================================================================================
// GPU inference kernels (cpp/helium_decode.cu, C ABI cpp/helium_decode_api.h): paged KV cache with
// fused k-norm + RoPE append, split-K decode attention, tensor-core chunked prefill, GPU sampling with
// log-probs. Spec and exact buffer layouts: docs/decode_kernels.md. Everything lives in the
// `decode_gpu` module; without the `cuda` feature (or a CUDA device) every call reports "unsupported".
// ============================================================================================
pub mod decode_gpu {
    use super::{ql_check_len, ql_rc, CudaBuf};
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
}

/// Expert LoRA descriptor for the MoE path (mirrors `HsfMoeLora` in cpp/helium_moe_ops_api.h): projection
/// j = 0 gate, 1 up, 2 down; expert e's A = `a[j] + e * a_stride[j]` (`[rank, in]`), B = `b[j] + e * b_stride[j]`
/// (`[out, rank]`); `ga` / `gb` are += gradient accumulators (null = skip).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsfMoeLora {
    pub rank: i32,
    pub scale: f32,
    pub a: [*const f32; 3],
    pub b: [*const f32; 3],
    pub ga: [*mut f32; 3],
    pub gb: [*mut f32; 3],
    pub a_stride: [i64; 3],
    pub b_stride: [i64; 3],
}

unsafe extern "C" {
    pub fn hsf_mo_moe_lora_ws_bytes(w: *const HsfMoeWeights, rank: i32, tokens: i32) -> u64;
    pub fn hsf_mo_moe_lora_forward(
        w: *const HsfMoeWeights, ws: *const HsfMoeWorkspace, l: *const HsfMoeLora, lora_ws: *mut std::ffi::c_void, x: *const f32, y: *mut f32, tokens: i32,
        accumulate: i32,
    ) -> i32;
    pub fn hsf_mo_moe_lora_backward(
        w: *const HsfMoeWeights, ws: *const HsfMoeWorkspace, l: *const HsfMoeLora, lora_ws: *mut std::ffi::c_void, x: *const f32, dy: *const f32,
        dx: *mut f32, tokens: i32, accumulate: i32,
    ) -> i32;
    pub fn hsf_mo_moe_lora_selftest(seed: u64, errs_out: *mut f32) -> i32;
}

/// Slot names of [`moe_lora_selftest`].
pub const MOE_LORA_SELFTEST_NAMES: [&str; 7] = ["gl_fwd", "gl_bwd", "zero_b_eq_base", "moe_lora_y", "moe_lora_dx", "lora_grads", "all_pass"];

/// Expert-LoRA MoE self-test on the current device (`Ok(None)` = CUDA unavailable).
pub fn moe_lora_selftest(seed: u64) -> Result<Option<[f32; 7]>, String> {
    let mut e = [0.0f32; 7];
    match unsafe { hsf_mo_moe_lora_selftest(seed, e.as_mut_ptr()) } {
        1 => Ok(Some(e)),
        0 => Ok(None),
        _ => Err("hsf_mo_moe_lora_selftest: CUDA error".into()),
    }
}

// ---- CUDA stream infrastructure (cpp/helium_stream.h; implemented in helium_moe_ops.cu). Every Helium CUDA
// launch, cuBLAS call and async copy uses the calling thread's current stream (`hsf_get_stream`, null = legacy).
unsafe extern "C" {
    pub fn hsf_get_stream() -> *mut std::ffi::c_void;
    pub fn hsf_set_stream(stream: *mut std::ffi::c_void);
    /// The per-device non-blocking stream (lazily created; null when CUDA is unavailable or HSF_STREAMS=0).
    pub fn hsf_device_stream(dev: i32) -> *mut std::ffi::c_void;
    pub fn hsf_stream_sync(stream: *mut std::ffi::c_void) -> i32;
    /// `waiter` waits on the device for all work queued so far on `signaler` (event record + wait).
    pub fn hsf_stream_wait(waiter: *mut std::ffi::c_void, signaler: *mut std::ffi::c_void) -> i32;
    pub fn hsf_mo_copy_peer_async(dst: *mut std::ffi::c_void, dst_dev: i32, src: *const std::ffi::c_void, src_dev: i32, bytes: u64) -> i32;
    pub fn hsf_mo_h2d_async(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: u64) -> i32;
    pub fn hsf_mo_d2h(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: u64) -> i32;
    pub fn hsf_mo_memset_async(dst: *mut std::ffi::c_void, value: i32, bytes: u64) -> i32;
}

// ---- NF4 GEMM v2 per-mode benchmark (helium_qlora.cu: hsf_qlora_bench_moe) ----
unsafe extern "C" {
    /// See `hsf_qlora_bench_moe` in cpp/helium_qlora_api.h (`out[32]`).
    pub fn hsf_qlora_bench_moe(tokens: i32, hidden: i32, inter: i32, n_experts: i32, top_k: i32, iters: i32, bm: i32, out: *mut f32) -> i32;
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
mod q4_tests {
    use super::*;

    fn lcg_vec(len: usize, mut state: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            out.push(u * 0.5);
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn test_q4_0_cpu_and_metal_sgemm_accuracy() {
        // Test both exact multiple of 32 (k=128) and partial tail block (k=77), plus M=1 GEMV and M=4 SGEMM.
        let prev_backend = get_backend();
        for &(m, n, k) in &[(1usize, 64usize, 128usize), (4, 64, 128), (3, 48, 77)] {
            let a = lcg_vec(m * k, 0x1234_5678 ^ (k as u64));
            let b = lcg_vec(n * k, 0x9abc_def0 ^ (n as u64));
            let mut c_ref = vec![0.0f32; m * n];
            set_backend(DeviceBackend::Cpu);
            sgemm(false, true, m, n, k, 1.0, &a, &b, 0.0, &mut c_ref);

            let (b_packed, b_scales) = quantize_q4_0(&b, n, k);
            let mut c_cpu = vec![0.0f32; m * n];
            set_backend(DeviceBackend::Cpu);
            sgemm_q4_0(&a, &b_packed, &b_scales, &mut c_cpu, m, n, k);

            let sim_cpu = cosine_sim(&c_ref, &c_cpu);
            assert!(
                sim_cpu > 0.99,
                "Q4_0 CPU cosine similarity too low for ({m},{n},{k}): {sim_cpu}"
            );

            if metal_available() {
                let mut c_metal = vec![0.0f32; m * n];
                set_backend(DeviceBackend::Metal);
                sgemm_q4_0(&a, &b_packed, &b_scales, &mut c_metal, m, n, k);

                let max_diff = c_cpu
                    .iter()
                    .zip(c_metal.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "Q4_0 Metal vs CPU mismatch for ({m},{n},{k}): max_diff={max_diff}"
                );
            }
        }
        set_backend(prev_backend);
    }
}
