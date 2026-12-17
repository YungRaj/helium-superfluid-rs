//! Dense CPU/Metal/CUDA FFI bindings, quantized (`Q8_0`/`Q4_0`) matmuls,
//! [`CudaDeviceTrainer`], and attention selftest/benchmark wrappers.

unsafe extern "C" {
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
    /// Computes native GGUF `Q4_K` (256-element super-block, 144 bytes/block) GEMV `y = W * x`.
    pub fn helium_q4k_matvec_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        out_dim: i32,
        in_dim: i32,
    );
    /// Computes batched native GGUF `Q4_K` GEMM `y[m, out_dim] = x[m, in_dim] * W[out_dim, in_dim]^T`.
    pub fn helium_q4k_matmul_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        m: i32,
        out_dim: i32,
        in_dim: i32,
    );
    /// Computes native GGUF `Q6_K` (256-element super-block, 210 bytes/block) GEMV `y = W * x`.
    pub fn helium_q6k_matvec_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        out_dim: i32,
        in_dim: i32,
    );
    /// Computes batched native GGUF `Q6_K` GEMM `y[m, out_dim] = x[m, in_dim] * W[out_dim, in_dim]^T`.
    pub fn helium_q6k_matmul_f32(
        blocks: *const u8,
        x: *const f32,
        y: *mut f32,
        m: i32,
        out_dim: i32,
        in_dim: i32,
    );
    /// Apple Metal GPU fused RMSNorm (returns 1 on success, 0 if unavailable).
    pub fn helium_metal_rmsnorm(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    /// Apple Metal GPU fused single-token RoPE (returns 1 on success, 0 if unavailable).
    pub fn helium_metal_rope_single(
        q: *mut f32,
        k: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos: i32,
        theta: f32,
    ) -> i32;
    /// Apple Metal GPU fused SwiGLU (returns 1 on success, 0 if unavailable).
    pub fn helium_metal_swiglu(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
    ) -> i32;
    /// Apple Metal GPU fused GQA single-token decode attention (returns 1 on success, 0 if unavailable).
    pub fn helium_metal_gqa_attn_decode(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        seq_kv: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    /// Backend-dispatched decode RMSNorm (Metal when active, else CPU SIMD).
    pub fn helium_decode_rmsnorm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    );
    /// Backend-dispatched single-token decode RoPE (Metal when active, else CPU SIMD).
    pub fn helium_decode_rope_f32(
        q: *mut f32,
        k: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos: i32,
        theta: f32,
    );
    pub fn helium_decode_rope_freqs_f32(
        q: *mut f32,
        k: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos: i32,
        theta: f32,
        inv_freq: *const f32,
    );
    /// Backend-dispatched decode SwiGLU (Metal when active, else CPU SIMD).
    pub fn helium_decode_swiglu_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
    );
    /// Backend-dispatched single-token GQA decode attention (Metal when active, else CPU SIMD).
    pub fn helium_decode_gqa_attn_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        seq_kv: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        scale: f32,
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
    pub fn hsf_rope_fwd_freqs(
        q: *mut f32,
        k: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        theta: f32,
        inv_freq: *const f32,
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

#[cfg(feature = "cuda")]
unsafe extern "C" {
    /// Allocates and initializes a resident CUDA full-model trainer handle on a specific GPU device
    /// with optional activation checkpointing and ZeRO-1 optimizer state sharding (`zero_rank` of `zero_world_size`).
    pub fn hsf_cuda_trainer_create_zero1(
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
        zero_rank: i32,
        zero_world_size: i32,
    ) -> *mut std::ffi::c_void;
    /// Returns the exact GPU VRAM bytes allocated for optimizer moments (`d_m`, `d_v`) on `handle`.
    pub fn hsf_cuda_trainer_opt_bytes(handle: *mut std::ffi::c_void) -> usize;
    /// All-gathers updated FP32 weights across ZeRO-1 CUDA trainers from each parameter's owner GPU
    /// via P2P `cudaMemcpyPeerAsync` (or pinned-host fallback) and refreshes BF16/FP8 weight shadows.
    pub fn hsf_cuda_ddp_allgather_weights(
        handles: *const *mut std::ffi::c_void,
        num_gpus: i32,
    ) -> i32;
    /// Evaluates cross-entropy loss on device with optional per-token document-boundary IDs (`doc_ids`).
    pub fn hsf_cuda_trainer_eval_loss_masked(
        handle: *mut std::ffi::c_void,
        tokens: *const i32,
        targets: *const i32,
        doc_ids: *const i32,
        batch: i32,
        seq_len: i32,
        ignore_index: i32,
        loss_out: *mut f32,
        valid_out: *mut i32,
    ) -> i32;
    /// Runs device-resident forward + backward pass with optional per-token document-boundary IDs (`doc_ids`).
    pub fn hsf_cuda_trainer_forward_backward_masked(
        handle: *mut std::ffi::c_void,
        tokens: *const i32,
        targets: *const i32,
        doc_ids: *const i32,
        batch: i32,
        seq_len: i32,
        ignore_index: i32,
        loss_out: *mut f32,
        valid_out: *mut i32,
    ) -> i32;
    /// Runs GPU-native Hybrid Muon (5-step Newton–Schulz via cuBLAS for 2D hidden matrices) + AdamW
    /// (for 1D norms, biases, embeddings, and `lm_head`) with global gradient clipping on device.
    pub fn hsf_cuda_trainer_muon_step(
        handle: *mut std::ffi::c_void,
        grad_scale: f32,
        lr: f32,
        muon_lr: f32,
        muon_momentum: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip: f32,
        step_num: i32,
        gnorm_out: *mut f32,
    ) -> i32;
    /// Runs a standalone GPU Muon (Nesterov + 5-step Newton–Schulz via cuBLAS) update on a 2D `[rows, cols]` matrix.
    pub fn hsf_cuda_muon_step(
        param: *mut f32,
        grad: *const f32,
        m_buf: *mut f32,
        rows: i32,
        cols: i32,
        muon_lr: f32,
        muon_momentum: f32,
        weight_decay: f32,
        grad_scale: f32,
    ) -> i32;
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
    /// Creates a new CUDA-resident trainer on `device_id` with optional activation checkpointing
    /// and GPU-resident ZeRO-1 optimizer state sharding (`zero_rank` of `zero_world_size`).
    ///
    /// When `zero_world_size > 1`, only parameters owned by `zero_rank` allocate GPU optimizer
    /// state (`d_m`, `d_v`); non-owned parameters use 0 bytes of optimizer VRAM.
    ///
    /// # Safety
    /// All pointer slices must point to valid contiguous buffers matching `param_sizes` for the
    /// duration of initialization.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new_zero1(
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
        zero_rank: usize,
        zero_world_size: usize,
    ) -> Option<Self> {
        #[cfg(feature = "cuda")]
        {
            let handle = unsafe {
                hsf_cuda_trainer_create_zero1(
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
                    zero_rank as i32,
                    zero_world_size.max(1) as i32,
                )
            };
            if handle.is_null() {
                None
            } else {
                Some(Self { handle, device_id })
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (zero_rank, zero_world_size);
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
                    device_id,
                    grad_checkpoint,
                )
            }
        }
    }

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

    /// Returns the exact GPU VRAM bytes allocated for optimizer state (`d_m`, `d_v`) on this device.
    pub fn opt_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            unsafe { hsf_cuda_trainer_opt_bytes(self.handle) }
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    /// Averages FP32 gradients across all `trainers` (sum into device 0, scale by `1/N`, broadcast).
    pub fn allreduce_grads(trainers: &[Self]) -> bool {
        if trainers.len() <= 1 {
            return true;
        }
        let handles: Vec<*mut std::ffi::c_void> = trainers.iter().map(|t| t.handle).collect();
        unsafe { hsf_cuda_trainer_allreduce_grads(handles.as_ptr(), handles.len() as i32) != 0 }
    }

    /// All-gathers updated FP32 weights across ZeRO-1 `trainers` from each parameter's owner GPU
    /// via P2P `cudaMemcpyPeerAsync` (or pinned-host fallback) and refreshes BF16/FP8 weight shadows.
    pub fn ddp_allgather_weights(trainers: &mut [Self]) -> bool {
        if trainers.len() <= 1 {
            return true;
        }
        #[cfg(feature = "cuda")]
        {
            let handles: Vec<*mut std::ffi::c_void> = trainers.iter().map(|t| t.handle).collect();
            unsafe { hsf_cuda_ddp_allgather_weights(handles.as_ptr(), handles.len() as i32) != 0 }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = trainers;
            true
        }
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

    /// Evaluates cross-entropy loss on device with optional per-token document IDs (`[batch * seq_len]`)
    /// for document-boundary attention masking, returning `(loss_sum, valid_token_count)`.
    pub fn eval_loss_masked(
        &self,
        tokens: &[i32],
        targets: &[i32],
        doc_ids: Option<&[i32]>,
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
    ) -> (f32, usize) {
        #[cfg(feature = "cuda")]
        {
            let doc_ptr = match doc_ids {
                Some(d) => {
                    assert!(
                        d.len() >= batch * seq_len,
                        "eval_loss_masked: doc_ids len {} < {}",
                        d.len(),
                        batch * seq_len
                    );
                    d.as_ptr()
                }
                None => std::ptr::null(),
            };
            let mut loss = 0.0f32;
            let mut valid = 0i32;
            unsafe {
                hsf_cuda_trainer_eval_loss_masked(
                    self.handle,
                    tokens.as_ptr(),
                    targets.as_ptr(),
                    doc_ptr,
                    batch as i32,
                    seq_len as i32,
                    ignore_index,
                    &mut loss,
                    &mut valid,
                );
            }
            (loss, valid as usize)
        }
        #[cfg(not(feature = "cuda"))]
        {
            if doc_ids.is_none() {
                self.eval_loss(tokens, targets, batch, seq_len, ignore_index)
            } else {
                (0.0, 0)
            }
        }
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

    /// Runs device forward + backward pass with optional per-token document IDs (`[batch * seq_len]`)
    /// for document-boundary attention masking, returning `(loss_sum, valid_token_count)`.
    pub fn forward_backward_masked(
        &self,
        tokens: &[i32],
        targets: &[i32],
        doc_ids: Option<&[i32]>,
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
    ) -> (f32, usize) {
        #[cfg(feature = "cuda")]
        {
            let doc_ptr = match doc_ids {
                Some(d) => {
                    assert!(
                        d.len() >= batch * seq_len,
                        "forward_backward_masked: doc_ids len {} < {}",
                        d.len(),
                        batch * seq_len
                    );
                    d.as_ptr()
                }
                None => std::ptr::null(),
            };
            let mut loss = 0.0f32;
            let mut valid = 0i32;
            unsafe {
                hsf_cuda_trainer_forward_backward_masked(
                    self.handle,
                    tokens.as_ptr(),
                    targets.as_ptr(),
                    doc_ptr,
                    batch as i32,
                    seq_len as i32,
                    ignore_index,
                    &mut loss,
                    &mut valid,
                );
            }
            (loss, valid as usize)
        }
        #[cfg(not(feature = "cuda"))]
        {
            if doc_ids.is_none() {
                self.forward_backward(tokens, targets, batch, seq_len, ignore_index)
            } else {
                (0.0, 0)
            }
        }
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

    /// Applies a GPU-native Hybrid Muon + AdamW optimizer step on device (5-step Newton–Schulz
    /// orthogonalization via cuBLAS for 2D hidden projection matrices; AdamW for 1D norms,
    /// biases, embeddings, and `lm_head`), returning the pre-clip global gradient norm.
    #[allow(clippy::too_many_arguments)]
    pub fn muon_step(
        &self,
        grad_scale: f32,
        lr: f32,
        muon_lr: f32,
        muon_momentum: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip: f32,
        step_num: usize,
    ) -> f32 {
        #[cfg(feature = "cuda")]
        {
            let mut gnorm = 0.0f32;
            unsafe {
                hsf_cuda_trainer_muon_step(
                    self.handle,
                    grad_scale,
                    lr,
                    muon_lr,
                    muon_momentum,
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
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                grad_scale,
                lr,
                muon_lr,
                muon_momentum,
                beta1,
                beta2,
                eps,
                weight_decay,
                grad_clip,
                step_num,
            );
            0.0
        }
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

/// Runs a standalone GPU Muon step (Nesterov momentum + 5-step Newton–Schulz via cuBLAS) on a
/// row-major 2D matrix `[rows, cols]`. Returns `true` on success.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn cuda_muon_step(
    param: &mut [f32],
    grad: &[f32],
    m_buf: &mut [f32],
    rows: usize,
    cols: usize,
    muon_lr: f32,
    muon_momentum: f32,
    weight_decay: f32,
    grad_scale: f32,
) -> bool {
    let total = rows * cols;
    assert_eq!(param.len(), total);
    assert_eq!(grad.len(), total);
    assert_eq!(m_buf.len(), total);
    unsafe {
        hsf_cuda_muon_step(
            param.as_mut_ptr(),
            grad.as_ptr(),
            m_buf.as_mut_ptr(),
            rows as i32,
            cols as i32,
            muon_lr,
            muon_momentum,
            weight_decay,
            grad_scale,
        ) != 0
    }
}

/// Returns `true` iff attention pair `(q, k)` in batch item `b` is unmasked under causal +
/// optional document-boundary masking (matching the CUDA FlashAttention MMA / tiled / naive
/// `doc_ids` mask semantics).
#[inline]
pub fn doc_mask_pair_allowed(
    doc_ids: Option<&[i32]>,
    batch_idx: usize,
    seq_len: usize,
    q: usize,
    k: usize,
) -> bool {
    if k > q || q >= seq_len || k >= seq_len {
        return false;
    }
    match doc_ids {
        None => true,
        Some(ids) => {
            let base = batch_idx * seq_len;
            ids[base + q] == ids[base + k]
        }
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

/// Number of weights per GGUF `Q4_K` super-block (`QK_K = 256`).
pub const Q4_K_BLOCK_SIZE: usize = 256;

/// Byte size of one GGUF `block_q4_K` super-block (`2 + 2 + 12 + 128 = 144` bytes = 4.50 bpw).
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Number of weights per GGUF `Q6_K` super-block (`QK_K = 256`).
pub const Q6_K_BLOCK_SIZE: usize = 256;

/// Byte size of one GGUF `block_q6_K` super-block (`128 + 64 + 16 + 2 = 210` bytes = 6.56 bpw).
pub const Q6_K_BLOCK_BYTES: usize = 210;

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

/// Computes native GGUF `Q4_K` GEMV `y[out_dim] = W[out_dim, in_dim] * x[in_dim]`.
///
/// Dispatches to Apple Metal GPU when the active backend is `DeviceBackend::Metal`,
/// otherwise uses multi-threaded ARM NEON / x86 AVX2 / scalar CPU SIMD.
pub fn q4k_matvec_f32(blocks: &[u8], x: &[f32], y: &mut [f32], out_dim: usize, in_dim: usize) {
    assert_eq!(in_dim % Q4_K_BLOCK_SIZE, 0, "Q4_K in_dim must be a multiple of 256");
    let blocks_per_row = in_dim / Q4_K_BLOCK_SIZE;
    assert_eq!(blocks.len(), out_dim * blocks_per_row * Q4_K_BLOCK_BYTES);
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);
    unsafe {
        helium_q4k_matvec_f32(
            blocks.as_ptr(),
            x.as_ptr(),
            y.as_mut_ptr(),
            out_dim as i32,
            in_dim as i32,
        );
    }
}

/// Computes batched native GGUF `Q4_K` GEMM `y[m, out_dim] = x[m, in_dim] * W[out_dim, in_dim]^T`.
///
/// Dispatches to Apple Metal GPU when the active backend is `DeviceBackend::Metal`,
/// otherwise uses multi-threaded ARM NEON / x86 AVX2 / scalar CPU SIMD.
pub fn q4k_matmul_f32(
    blocks: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    out_dim: usize,
    in_dim: usize,
) {
    assert_eq!(in_dim % Q4_K_BLOCK_SIZE, 0, "Q4_K in_dim must be a multiple of 256");
    let blocks_per_row = in_dim / Q4_K_BLOCK_SIZE;
    assert_eq!(blocks.len(), out_dim * blocks_per_row * Q4_K_BLOCK_BYTES);
    assert_eq!(x.len(), m * in_dim);
    assert_eq!(y.len(), m * out_dim);
    unsafe {
        helium_q4k_matmul_f32(
            blocks.as_ptr(),
            x.as_ptr(),
            y.as_mut_ptr(),
            m as i32,
            out_dim as i32,
            in_dim as i32,
        );
    }
}

/// Computes native GGUF `Q6_K` GEMV `y[out_dim] = W[out_dim, in_dim] * x[in_dim]`.
///
/// Dispatches to Apple Metal GPU when the active backend is `DeviceBackend::Metal`,
/// otherwise uses multi-threaded ARM NEON / x86 AVX2 / scalar CPU SIMD.
pub fn q6k_matvec_f32(blocks: &[u8], x: &[f32], y: &mut [f32], out_dim: usize, in_dim: usize) {
    assert_eq!(in_dim % Q6_K_BLOCK_SIZE, 0, "Q6_K in_dim must be a multiple of 256");
    let blocks_per_row = in_dim / Q6_K_BLOCK_SIZE;
    assert_eq!(blocks.len(), out_dim * blocks_per_row * Q6_K_BLOCK_BYTES);
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);
    unsafe {
        helium_q6k_matvec_f32(
            blocks.as_ptr(),
            x.as_ptr(),
            y.as_mut_ptr(),
            out_dim as i32,
            in_dim as i32,
        );
    }
}

/// Computes batched native GGUF `Q6_K` GEMM `y[m, out_dim] = x[m, in_dim] * W[out_dim, in_dim]^T`.
///
/// Dispatches to Apple Metal GPU when the active backend is `DeviceBackend::Metal`,
/// otherwise uses multi-threaded ARM NEON / x86 AVX2 / scalar CPU SIMD.
pub fn q6k_matmul_f32(
    blocks: &[u8],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    out_dim: usize,
    in_dim: usize,
) {
    assert_eq!(in_dim % Q6_K_BLOCK_SIZE, 0, "Q6_K in_dim must be a multiple of 256");
    let blocks_per_row = in_dim / Q6_K_BLOCK_SIZE;
    assert_eq!(blocks.len(), out_dim * blocks_per_row * Q6_K_BLOCK_BYTES);
    assert_eq!(x.len(), m * in_dim);
    assert_eq!(y.len(), m * out_dim);
    unsafe {
        helium_q6k_matmul_f32(
            blocks.as_ptr(),
            x.as_ptr(),
            y.as_mut_ptr(),
            m as i32,
            out_dim as i32,
            in_dim as i32,
        );
    }
}

/// Fused decode RMSNorm across `rows` vectors of width `dim`.
///
/// Dispatches to Apple Metal GPU when `DeviceBackend::Metal` is active, else CPU SIMD.
pub fn decode_rmsnorm_f32(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(weight.len(), dim);
    assert_eq!(out.len(), rows * dim);
    unsafe {
        helium_decode_rmsnorm_f32(
            x.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            eps,
        );
    }
}

/// Fused single-token decode RoPE applied in-place to `q` (`[n_heads, head_dim]`) and optional `k` (`[n_kv_heads, head_dim]`).
///
/// Dispatches to Apple Metal GPU when `DeviceBackend::Metal` is active, else CPU SIMD.
pub fn decode_rope_f32(
    q: &mut [f32],
    k: Option<&mut [f32]>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    assert_eq!(q.len(), n_heads * head_dim);
    let k_ptr = match k {
        Some(kb) => {
            assert_eq!(kb.len(), n_kv_heads * head_dim);
            kb.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        helium_decode_rope_f32(
            q.as_mut_ptr(),
            k_ptr,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos as i32,
            theta,
        );
    }
}

/// Fused single-token decode RoPE with optional precomputed inverse frequency array (`[head_dim / 2]`).
pub fn decode_rope_freqs_f32(
    q: &mut [f32],
    k: Option<&mut [f32]>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    inv_freq: Option<&[f32]>,
) {
    assert_eq!(q.len(), n_heads * head_dim);
    let k_ptr = match k {
        Some(kb) => {
            assert_eq!(kb.len(), n_kv_heads * head_dim);
            kb.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    let f_ptr = match inv_freq {
        Some(f) => {
            assert_eq!(f.len(), head_dim / 2);
            f.as_ptr()
        }
        None => std::ptr::null(),
    };
    unsafe {
        helium_decode_rope_freqs_f32(
            q.as_mut_ptr(),
            k_ptr,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos as i32,
            theta,
            f_ptr,
        );
    }
}

/// Fused decode SwiGLU `out = silu(gate) * up`.
///
/// Dispatches to Apple Metal GPU when `DeviceBackend::Metal` is active, else CPU SIMD.
pub fn decode_swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    unsafe {
        helium_decode_swiglu_f32(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n as i32);
    }
}

/// Fused single-token GQA decode attention over cached K/V `[seq_kv, n_kv_heads, head_dim]` with online softmax.
///
/// Dispatches to Apple Metal GPU when `DeviceBackend::Metal` is active, else CPU SIMD.
#[allow(clippy::too_many_arguments)]
pub fn decode_gqa_attn_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    seq_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_kv * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_kv * n_kv_heads * head_dim);
    assert_eq!(out.len(), n_heads * head_dim);
    unsafe {
        helium_decode_gqa_attn_f32(
            q.as_ptr(),
            k_cache.as_ptr(),
            v_cache.as_ptr(),
            out.as_mut_ptr(),
            seq_kv as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            scale,
        );
    }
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

/// Applies forward RoPE in-place using an optional precomputed inverse frequency array (`[head_dim / 2]`).
pub fn rope_fwd_freqs(
    q: &mut [f32],
    k: Option<&mut [f32]>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
    inv_freq: Option<&[f32]>,
) {
    assert_eq!(q.len(), batch * seq_len * n_heads * head_dim);
    let k_ptr = match k {
        Some(kb) => {
            assert_eq!(kb.len(), batch * seq_len * n_kv_heads * head_dim);
            kb.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    let f_ptr = match inv_freq {
        Some(f) => {
            assert_eq!(f.len(), head_dim / 2);
            f.as_ptr()
        }
        None => std::ptr::null(),
    };
    unsafe {
        hsf_rope_fwd_freqs(
            q.as_mut_ptr(),
            k_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            pos_offset as i32,
            theta,
            f_ptr,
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

unsafe extern "C" {
    fn hsf_cuda_dense_create(
        n_layers: i32,
        dim: i32,
        hidden_dim: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        vocab_size: i32,
        max_seq_len: i32,
        rms_eps: f32,
        rope_theta: f32,
    ) -> *mut std::ffi::c_void;
    fn hsf_cuda_dense_upload_layer(
        handle: *mut std::ffi::c_void,
        layer_idx: i32,
        attn_norm: *const f32,
        ffn_norm: *const f32,
        bq: *const f32,
        bk: *const f32,
        bv: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        wq_kind: i32,
        wq_ptr: *const std::ffi::c_void,
        wk_kind: i32,
        wk_ptr: *const std::ffi::c_void,
        wv_kind: i32,
        wv_ptr: *const std::ffi::c_void,
        wo_kind: i32,
        wo_ptr: *const std::ffi::c_void,
        wg_kind: i32,
        wg_ptr: *const std::ffi::c_void,
        wu_kind: i32,
        wu_ptr: *const std::ffi::c_void,
        wd_kind: i32,
        wd_ptr: *const std::ffi::c_void,
    ) -> i32;
    fn hsf_cuda_dense_upload_head(
        handle: *mut std::ffi::c_void,
        final_norm: *const f32,
        lm_kind: i32,
        lm_ptr: *const std::ffi::c_void,
    ) -> i32;
    fn hsf_cuda_dense_upload_embeddings(
        handle: *mut std::ffi::c_void,
        tok_embd_f32: *const f32,
        embed_scale: f32,
    ) -> i32;
    fn hsf_cuda_dense_set_rope_freqs(
        handle: *mut std::ffi::c_void,
        inv_freq: *const f32,
        half_dim: i32,
        attn_scale: f32,
    ) -> i32;
    fn hsf_cuda_dense_decode_greedy(
        handle: *mut std::ffi::c_void,
        cur_tok: i32,
        pos_offset: i32,
    ) -> i32;
    fn hsf_cuda_dense_decode_greedy_multi(
        handle: *mut std::ffi::c_void,
        first_tok: i32,
        pos_offset: i32,
        n_steps: i32,
        out_toks: *mut i32,
    ) -> i32;
    fn hsf_cuda_dense_decode_greedy_multi_pen(
        handle: *mut std::ffi::c_void,
        first_tok: i32,
        pos_offset: i32,
        n_steps: i32,
        gen_hist: *const i32,
        gen_hist_len: i32,
        penalty: f32,
        out_toks: *mut i32,
    ) -> i32;
    fn hsf_cuda_dense_forward_chunk(
        handle: *mut std::ffi::c_void,
        hidden_embeds: *const f32,
        seq_q: i32,
        pos_offset: i32,
        compute_logits: i32,
        logits_out: *mut f32,
    ) -> i32;
    fn hsf_cuda_dense_destroy(handle: *mut std::ffi::c_void);
}

/// Weight encoding format for [`CudaDenseRunner`] linear projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CudaDenseWeightKind {
    /// Row-major FP32 weights.
    F32 = 0,
    /// Native GGUF `Q4_K` super-blocks (144 bytes / 256 elements).
    Q4K = 1,
    /// Native GGUF `Q6_K` super-blocks (210 bytes / 256 elements).
    Q6K = 2,
    /// Contiguous `Q8_0` (`q[out_dim, in_dim]` i8 followed by `scales[out_dim, in_dim/32]` f32).
    Q8_0 = 3,
    /// Row-major IEEE-754 BF16 (`u16`) weights (zero-dequant direct Tensor Core prefill + 128-bit GEMV).
    BF16 = 4,
}

/// 100% GPU-resident CUDA inference runner for dense quantized Transformers (GGUF `Q4_K`/`Q6_K`/`Q8_0`/`BF16`/`F32`).
///
/// Pins all layer weights, norms, biases, and KV-caches in GPU VRAM so prefill chunks and decode
/// steps execute end-to-end on GPU with zero intermediate PCIe host<->device copies.
pub struct CudaDenseRunner {
    handle: *mut std::ffi::c_void,
    vocab_size: usize,
}

// Safety: CudaDenseRunner owns an opaque CUDA handle synchronized via external Mutex.
unsafe impl Send for CudaDenseRunner {}

impl CudaDenseRunner {
    /// Allocate a new GPU-resident dense runner for the given Transformer dimensions.
    /// Returns `None` when CUDA is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_layers: usize,
        dim: usize,
        hidden_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        vocab_size: usize,
        max_seq_len: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Option<Self> {
        let handle = unsafe {
            hsf_cuda_dense_create(
                n_layers as i32,
                dim as i32,
                hidden_dim as i32,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                vocab_size as i32,
                max_seq_len as i32,
                rms_eps,
                rope_theta,
            )
        };
        if handle.is_null() {
            None
        } else {
            Some(Self { handle, vocab_size })
        }
    }

    /// Upload one decoder layer's norms, optional biases/QK-norms, and quantized projections to VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_layer(
        &mut self,
        layer_idx: usize,
        attn_norm: &[f32],
        ffn_norm: &[f32],
        bq: Option<&[f32]>,
        bk: Option<&[f32]>,
        bv: Option<&[f32]>,
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        wq: (CudaDenseWeightKind, *const std::ffi::c_void),
        wk: (CudaDenseWeightKind, *const std::ffi::c_void),
        wv: (CudaDenseWeightKind, *const std::ffi::c_void),
        wo: (CudaDenseWeightKind, *const std::ffi::c_void),
        w_gate: (CudaDenseWeightKind, *const std::ffi::c_void),
        w_up: (CudaDenseWeightKind, *const std::ffi::c_void),
        w_down: (CudaDenseWeightKind, *const std::ffi::c_void),
    ) -> bool {
        let ok = unsafe {
            hsf_cuda_dense_upload_layer(
                self.handle,
                layer_idx as i32,
                attn_norm.as_ptr(),
                ffn_norm.as_ptr(),
                bq.map_or(std::ptr::null(), |s| s.as_ptr()),
                bk.map_or(std::ptr::null(), |s| s.as_ptr()),
                bv.map_or(std::ptr::null(), |s| s.as_ptr()),
                q_norm.map_or(std::ptr::null(), |s| s.as_ptr()),
                k_norm.map_or(std::ptr::null(), |s| s.as_ptr()),
                wq.0 as i32,
                wq.1,
                wk.0 as i32,
                wk.1,
                wv.0 as i32,
                wv.1,
                wo.0 as i32,
                wo.1,
                w_gate.0 as i32,
                w_gate.1,
                w_up.0 as i32,
                w_up.1,
                w_down.0 as i32,
                w_down.1,
            )
        };
        ok != 0
    }

    /// Upload the final RMSNorm weights and `lm_head` projection to VRAM.
    pub fn upload_head(
        &mut self,
        final_norm: &[f32],
        lm_head: (CudaDenseWeightKind, *const std::ffi::c_void),
    ) -> bool {
        let ok = unsafe {
            hsf_cuda_dense_upload_head(self.handle, final_norm.as_ptr(), lm_head.0 as i32, lm_head.1)
        };
        ok != 0
    }

    /// Upload `tok_embeddings` (`[vocab_size, dim]` FP32) to VRAM as BF16 for zero-copy GPU decode.
    pub fn upload_embeddings(&mut self, tok_embeddings: &[f32], embed_scale: f32) -> bool {
        let ok = unsafe {
            hsf_cuda_dense_upload_embeddings(self.handle, tok_embeddings.as_ptr(), embed_scale)
        };
        ok != 0
    }

    /// Upload custom RoPE inverse frequencies (`[head_dim / 2]`) and optional attention scale (for Llama-3.1 / linear / YaRN RoPE).
    pub fn set_rope_freqs(&mut self, inv_freq: &[f32], attn_scale: f32) -> bool {
        let ok = unsafe {
            hsf_cuda_dense_set_rope_freqs(self.handle, inv_freq.as_ptr(), inv_freq.len() as i32, attn_scale)
        };
        ok != 0
    }

    /// Execute one zero-logit-copy single-token greedy decode step inside a single CUDA Graph:
    /// GPU BF16 embedding lookup -> all layers -> lm_head -> GPU argmax -> 4-byte token ID D2H.
    pub fn decode_greedy(&mut self, cur_tok: i32, pos_offset: usize) -> Option<i32> {
        let next = unsafe { hsf_cuda_dense_decode_greedy(self.handle, cur_tok, pos_offset as i32) };
        if next >= 0 {
            Some(next)
        } else {
            None
        }
    }

    /// Execute `n_steps` (`<= 16`) consecutive greedy decode steps on GPU with ZERO intermediate
    /// host syncs, returning all `n_steps` generated token IDs in a single D2H copy.
    pub fn decode_greedy_multi(
        &mut self,
        first_tok: i32,
        pos_offset: usize,
        n_steps: usize,
    ) -> Option<Vec<i32>> {
        if n_steps == 0 || n_steps > 16 {
            return None;
        }
        let mut out = vec![0i32; n_steps];
        let got = unsafe {
            hsf_cuda_dense_decode_greedy_multi(
                self.handle,
                first_tok,
                pos_offset as i32,
                n_steps as i32,
                out.as_mut_ptr(),
            )
        };
        if got == n_steps as i32 {
            Some(out)
        } else {
            None
        }
    }

    /// Execute `n_steps` (`<= 16`) consecutive greedy decode steps on GPU with an opt-in
    /// generation-only repetition penalty applied inside the CUDA Graph (zero logit D2H copies).
    pub fn decode_greedy_multi_pen(
        &mut self,
        first_tok: i32,
        pos_offset: usize,
        n_steps: usize,
        gen_hist: &[i32],
        penalty: f32,
    ) -> Option<Vec<i32>> {
        if n_steps == 0 || n_steps > 16 {
            return None;
        }
        let mut out = vec![0i32; n_steps];
        let got = unsafe {
            hsf_cuda_dense_decode_greedy_multi_pen(
                self.handle,
                first_tok,
                pos_offset as i32,
                n_steps as i32,
                gen_hist.as_ptr(),
                gen_hist.len() as i32,
                penalty,
                out.as_mut_ptr(),
            )
        };
        if got == n_steps as i32 {
            Some(out)
        } else {
            None
        }
    }

    /// Execute one GPU-resident prefill chunk (`seq_q >= 1`) or decode step (`seq_q == 1`) at
    /// `pos_offset`. When `compute_logits` is true, returns the final token's `[vocab_size]` logits.
    pub fn forward_chunk(
        &mut self,
        hidden_embeds: &[f32],
        seq_q: usize,
        pos_offset: usize,
        compute_logits: bool,
    ) -> Option<Option<Vec<f32>>> {
        if compute_logits {
            let mut logits = vec![0.0f32; self.vocab_size];
            let ok = unsafe {
                hsf_cuda_dense_forward_chunk(
                    self.handle,
                    hidden_embeds.as_ptr(),
                    seq_q as i32,
                    pos_offset as i32,
                    1,
                    logits.as_mut_ptr(),
                )
            };
            if ok != 0 { Some(Some(logits)) } else { None }
        } else {
            let ok = unsafe {
                hsf_cuda_dense_forward_chunk(
                    self.handle,
                    hidden_embeds.as_ptr(),
                    seq_q as i32,
                    pos_offset as i32,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if ok != 0 { Some(None) } else { None }
        }
    }

    /// Verify `seq_q` (`<= 16`) speculative draft tokens in a single GPU pass and return
    /// logits `[seq_q * vocab_size]` for every position.
    pub fn forward_verify(
        &mut self,
        hidden_embeds: &[f32],
        seq_q: usize,
        pos_offset: usize,
    ) -> Option<Vec<f32>> {
        if seq_q == 0 || seq_q > 16 {
            return None;
        }
        let mut logits = vec![0.0f32; seq_q * self.vocab_size];
        let ok = unsafe {
            hsf_cuda_dense_forward_chunk(
                self.handle,
                hidden_embeds.as_ptr(),
                seq_q as i32,
                pos_offset as i32,
                2,
                logits.as_mut_ptr(),
            )
        };
        if ok != 0 { Some(logits) } else { None }
    }
}

impl Drop for CudaDenseRunner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { hsf_cuda_dense_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{get_backend, set_backend, DeviceBackend};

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

#[cfg(test)]
mod q4_tests {
    use super::*;
    use crate::{get_backend, metal_available, set_backend, DeviceBackend};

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

    fn ref_f16_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }

    fn ref_get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
        if j < 4 {
            (scales[j] & 63, scales[j + 4] & 63)
        } else {
            (
                (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
            )
        }
    }

    fn ref_q4k_matvec(blocks: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let blocks_per_row = in_dim / Q4_K_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q4_K_BLOCK_BYTES;
        let mut y = vec![0.0f32; out_dim];
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for sb in 0..blocks_per_row {
                let blk = &blocks[o * row_bytes + sb * Q4_K_BLOCK_BYTES..][..Q4_K_BLOCK_BYTES];
                let d = ref_f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let dmin = ref_f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for g in 0..4 {
                    let (sc0, m0) = ref_get_scale_min_k4(2 * g, scales);
                    let (sc1, m1) = ref_get_scale_min_k4(2 * g + 1, scales);
                    let d1 = d * (sc0 as f64);
                    let min1 = dmin * (m0 as f64);
                    let d2 = d * (sc1 as f64);
                    let min2 = dmin * (m1 as f64);
                    let base = sb * 256 + g * 64;
                    for l in 0..32 {
                        let byte = qs[g * 32 + l];
                        let w0 = d1 * ((byte & 0x0f) as f64) - min1;
                        let w1 = d2 * ((byte >> 4) as f64) - min2;
                        acc += w0 * (x[base + l] as f64) + w1 * (x[base + 32 + l] as f64);
                    }
                }
            }
            y[o] = acc as f32;
        }
        y
    }

    fn make_random_q4k_blocks(out_dim: usize, in_dim: usize, mut state: u64) -> Vec<u8> {
        let n_blocks = out_dim * (in_dim / Q4_K_BLOCK_SIZE);
        let mut out = vec![0u8; n_blocks * Q4_K_BLOCK_BYTES];
        let mut next_u32 = || -> u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        // Small positive f16 values in [0x2400..0x3400] (approx 0.004..0.25) so sums are well-scaled
        let f16_pool: [u16; 8] = [0x2400, 0x2800, 0x2a00, 0x2c00, 0x2e00, 0x3000, 0x3200, 0x3400];
        for b in 0..n_blocks {
            let blk = &mut out[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            let d = f16_pool[(next_u32() as usize) % f16_pool.len()];
            let dmin = f16_pool[(next_u32() as usize) % f16_pool.len()];
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut blk[4..144] {
                *byte = (next_u32() & 0xff) as u8;
            }
        }
        out
    }

    #[test]
    fn test_q4k_matvec_cpu_and_metal_accuracy() {
        let prev_backend = get_backend();
        let in_dims = [256usize, 512, 1024];
        let out_dims = [1usize, 17, 256];

        for &in_dim in &in_dims {
            for &out_dim in &out_dims {
                let blocks = make_random_q4k_blocks(out_dim, in_dim, 0x51a7_0001 ^ ((in_dim as u64) << 16) ^ (out_dim as u64));
                let x = lcg_vec(in_dim, 0xdead_beef ^ (in_dim as u64));
                let y_ref = ref_q4k_matvec(&blocks, &x, out_dim, in_dim);

                // CPU SIMD (ARM NEON / x86 AVX2 / scalar)
                let mut y_cpu = vec![0.0f32; out_dim];
                set_backend(DeviceBackend::Cpu);
                q4k_matvec_f32(&blocks, &x, &mut y_cpu, out_dim, in_dim);

                for i in 0..out_dim {
                    let denom = y_ref[i].abs().max(1e-3);
                    let rel = (y_cpu[i] - y_ref[i]).abs() / denom;
                    assert!(
                        rel < 1e-4,
                        "Q4_K CPU mismatch for ({out_dim}x{in_dim}) at [{i}]: cpu={} ref={} rel={rel}",
                        y_cpu[i],
                        y_ref[i]
                    );
                }

                // Metal GPU on macOS
                if metal_available() {
                    let mut y_metal = vec![0.0f32; out_dim];
                    set_backend(DeviceBackend::Metal);
                    q4k_matvec_f32(&blocks, &x, &mut y_metal, out_dim, in_dim);

                    for i in 0..out_dim {
                        let denom = y_ref[i].abs().max(1e-3);
                        let rel = (y_metal[i] - y_ref[i]).abs() / denom;
                        assert!(
                            rel < 1e-4,
                            "Q4_K Metal mismatch for ({out_dim}x{in_dim}) at [{i}]: metal={} ref={} rel={rel}",
                            y_metal[i],
                            y_ref[i]
                        );
                    }
                }
            }
        }

        // Also test batched q4k_matmul_f32 (M=3, out_dim=33, in_dim=512)
        let (m, out_dim, in_dim) = (3usize, 33usize, 512usize);
        let blocks = make_random_q4k_blocks(out_dim, in_dim, 0xbeef_1234);
        let x = lcg_vec(m * in_dim, 0x1122_3344);
        let mut y_cpu = vec![0.0f32; m * out_dim];
        set_backend(DeviceBackend::Cpu);
        q4k_matmul_f32(&blocks, &x, &mut y_cpu, m, out_dim, in_dim);
        for row in 0..m {
            let y_ref = ref_q4k_matvec(&blocks, &x[row * in_dim..(row + 1) * in_dim], out_dim, in_dim);
            for o in 0..out_dim {
                let got = y_cpu[row * out_dim + o];
                let rel = (got - y_ref[o]).abs() / y_ref[o].abs().max(1e-3);
                assert!(rel < 1e-4, "Q4_K CPU batched mismatch at ({row},{o}): got={got} ref={}", y_ref[o]);
            }
        }
        if metal_available() {
            let mut y_metal = vec![0.0f32; m * out_dim];
            set_backend(DeviceBackend::Metal);
            q4k_matmul_f32(&blocks, &x, &mut y_metal, m, out_dim, in_dim);
            for i in 0..m * out_dim {
                let rel = (y_metal[i] - y_cpu[i]).abs() / y_cpu[i].abs().max(1e-3);
                assert!(rel < 1e-4, "Q4_K Metal batched mismatch at [{i}]: metal={} cpu={}", y_metal[i], y_cpu[i]);
            }
        }

        set_backend(prev_backend);
    }

    fn ref_q6k_matvec(blocks: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let blocks_per_row = in_dim / Q6_K_BLOCK_SIZE;
        let row_bytes = blocks_per_row * Q6_K_BLOCK_BYTES;
        let mut y = vec![0.0f32; out_dim];
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for sb in 0..blocks_per_row {
                let blk = &blocks[o * row_bytes + sb * Q6_K_BLOCK_BYTES..][..Q6_K_BLOCK_BYTES];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = ref_f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let base = sb * 256 + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        acc += d * ((sc[is] as i8) as f64) * (q1 as f64) * (x[base + l] as f64);
                        acc += d * ((sc[is + 2] as i8) as f64) * (q2 as f64) * (x[base + l + 32] as f64);
                        acc += d * ((sc[is + 4] as i8) as f64) * (q3 as f64) * (x[base + l + 64] as f64);
                        acc += d * ((sc[is + 6] as i8) as f64) * (q4 as f64) * (x[base + l + 96] as f64);
                    }
                }
            }
            y[o] = acc as f32;
        }
        y
    }

    fn make_random_q6k_blocks(out_dim: usize, in_dim: usize, mut state: u64) -> Vec<u8> {
        let n_blocks = out_dim * (in_dim / Q6_K_BLOCK_SIZE);
        let mut out = vec![0u8; n_blocks * Q6_K_BLOCK_BYTES];
        let mut next_u32 = || -> u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let f16_pool: [u16; 8] = [0x2000, 0x2400, 0x2800, 0x2a00, 0x2c00, 0x2e00, 0x3000, 0x3200];
        for b in 0..n_blocks {
            let blk = &mut out[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            for byte in &mut blk[0..208] {
                *byte = (next_u32() & 0xff) as u8;
            }
            let d = f16_pool[(next_u32() as usize) % f16_pool.len()];
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_q6k_matvec_cpu_and_metal_accuracy() {
        let prev_backend = get_backend();
        let in_dims = [256usize, 512, 1024];
        let out_dims = [1usize, 17, 256];

        for &in_dim in &in_dims {
            for &out_dim in &out_dims {
                let blocks = make_random_q6k_blocks(
                    out_dim,
                    in_dim,
                    0x6606_0001 ^ ((in_dim as u64) << 16) ^ (out_dim as u64),
                );
                let x = lcg_vec(in_dim, 0xcafe_babe ^ (in_dim as u64));
                let y_ref = ref_q6k_matvec(&blocks, &x, out_dim, in_dim);

                // CPU SIMD (ARM NEON / x86 AVX2 / scalar)
                let mut y_cpu = vec![0.0f32; out_dim];
                set_backend(DeviceBackend::Cpu);
                q6k_matvec_f32(&blocks, &x, &mut y_cpu, out_dim, in_dim);

                for i in 0..out_dim {
                    let denom = y_ref[i].abs().max(1e-3);
                    let rel = (y_cpu[i] - y_ref[i]).abs() / denom;
                    assert!(
                        rel < 1e-4,
                        "Q6_K CPU mismatch for ({out_dim}x{in_dim}) at [{i}]: cpu={} ref={} rel={rel}",
                        y_cpu[i],
                        y_ref[i]
                    );
                }

                // Metal GPU on macOS
                if metal_available() {
                    let mut y_metal = vec![0.0f32; out_dim];
                    set_backend(DeviceBackend::Metal);
                    q6k_matvec_f32(&blocks, &x, &mut y_metal, out_dim, in_dim);

                    for i in 0..out_dim {
                        let denom = y_ref[i].abs().max(1e-3);
                        let rel = (y_metal[i] - y_ref[i]).abs() / denom;
                        assert!(
                            rel < 1e-4,
                            "Q6_K Metal mismatch for ({out_dim}x{in_dim}) at [{i}]: metal={} ref={} rel={rel}",
                            y_metal[i],
                            y_ref[i]
                        );
                    }
                }
            }
        }

        // Also test batched q6k_matmul_f32 (M=3, out_dim=33, in_dim=512)
        let (m, out_dim, in_dim) = (3usize, 33usize, 512usize);
        let blocks = make_random_q6k_blocks(out_dim, in_dim, 0x600d_5678);
        let x = lcg_vec(m * in_dim, 0x5566_7788);
        let mut y_cpu = vec![0.0f32; m * out_dim];
        set_backend(DeviceBackend::Cpu);
        q6k_matmul_f32(&blocks, &x, &mut y_cpu, m, out_dim, in_dim);
        for row in 0..m {
            let y_ref = ref_q6k_matvec(&blocks, &x[row * in_dim..(row + 1) * in_dim], out_dim, in_dim);
            for o in 0..out_dim {
                let got = y_cpu[row * out_dim + o];
                let rel = (got - y_ref[o]).abs() / y_ref[o].abs().max(1e-3);
                assert!(
                    rel < 1e-4,
                    "Q6_K CPU batched mismatch at ({row},{o}): got={got} ref={}",
                    y_ref[o]
                );
            }
        }
        if metal_available() {
            let mut y_metal = vec![0.0f32; m * out_dim];
            set_backend(DeviceBackend::Metal);
            q6k_matmul_f32(&blocks, &x, &mut y_metal, m, out_dim, in_dim);
            for i in 0..m * out_dim {
                let rel = (y_metal[i] - y_cpu[i]).abs() / y_cpu[i].abs().max(1e-3);
                assert!(
                    rel < 1e-4,
                    "Q6_K Metal batched mismatch at [{i}]: metal={} cpu={}",
                    y_metal[i],
                    y_cpu[i]
                );
            }
        }

        set_backend(prev_backend);
    }

    #[test]
    fn test_decode_ops_rmsnorm_swiglu_gqa_attn_accuracy() {
        let prev_backend = get_backend();

        // 1. RMSNorm (both single-row dim=512 and multi-row 8x128 QK-norm)
        for &(rows, dim) in &[(1usize, 512usize), (8, 128), (1, 77)] {
            let x = lcg_vec(rows * dim, 0x1001 ^ (dim as u64));
            let w = lcg_vec(dim, 0x2002 ^ (rows as u64));
            let eps = 1e-5f32;

            let mut out_ref = vec![0.0f32; rows * dim];
            set_backend(DeviceBackend::Cpu);
            rmsnorm_fwd(&x, &w, &mut out_ref, None, rows, dim, eps);

            let mut out_cpu = vec![0.0f32; rows * dim];
            decode_rmsnorm_f32(&x, &w, &mut out_cpu, rows, dim, eps);
            for i in 0..out_ref.len() {
                assert!((out_cpu[i] - out_ref[i]).abs() < 1e-5, "rmsnorm CPU mismatch at {i}");
            }

            if metal_available() {
                let mut out_metal = vec![0.0f32; rows * dim];
                set_backend(DeviceBackend::Metal);
                decode_rmsnorm_f32(&x, &w, &mut out_metal, rows, dim, eps);
                for i in 0..out_ref.len() {
                    let diff = (out_metal[i] - out_ref[i]).abs();
                    assert!(
                        diff < 1e-4,
                        "rmsnorm Metal mismatch for ({rows}x{dim}) at {i}: metal={} ref={} diff={diff}",
                        out_metal[i],
                        out_ref[i]
                    );
                }
            }
        }

        // 2. Single-token RoPE (with K and without K)
        {
            let (n_heads, n_kv_heads, head_dim, pos, theta) = (8usize, 2usize, 64usize, 17usize, 1_000_000.0f32);
            let q_init = lcg_vec(n_heads * head_dim, 0x3003);
            let k_init = lcg_vec(n_kv_heads * head_dim, 0x4004);

            let mut q_ref = q_init.clone();
            let mut k_ref = k_init.clone();
            set_backend(DeviceBackend::Cpu);
            rope_fwd(&mut q_ref, Some(&mut k_ref), 1, 1, n_heads, n_kv_heads, head_dim, pos, theta);

            let mut q_cpu = q_init.clone();
            let mut k_cpu = k_init.clone();
            decode_rope_f32(&mut q_cpu, Some(&mut k_cpu), n_heads, n_kv_heads, head_dim, pos, theta);
            for i in 0..q_ref.len() {
                assert!((q_cpu[i] - q_ref[i]).abs() < 1e-5);
            }
            for i in 0..k_ref.len() {
                assert!((k_cpu[i] - k_ref[i]).abs() < 1e-5);
            }

            if metal_available() {
                let mut q_metal = q_init.clone();
                let mut k_metal = k_init.clone();
                set_backend(DeviceBackend::Metal);
                decode_rope_f32(&mut q_metal, Some(&mut k_metal), n_heads, n_kv_heads, head_dim, pos, theta);
                for i in 0..q_ref.len() {
                    assert!(
                        (q_metal[i] - q_ref[i]).abs() < 1e-4,
                        "rope Q Metal mismatch at {i}: metal={} ref={}",
                        q_metal[i],
                        q_ref[i]
                    );
                }
                for i in 0..k_ref.len() {
                    assert!(
                        (k_metal[i] - k_ref[i]).abs() < 1e-4,
                        "rope K Metal mismatch at {i}: metal={} ref={}",
                        k_metal[i],
                        k_ref[i]
                    );
                }
            }
        }

        // 3. SwiGLU
        {
            let n = 1024usize;
            let gate = lcg_vec(n, 0x5005);
            let up = lcg_vec(n, 0x6006);

            let mut out_ref = vec![0.0f32; n];
            set_backend(DeviceBackend::Cpu);
            swiglu_fwd(&gate, &up, &mut out_ref);

            let mut out_cpu = vec![0.0f32; n];
            decode_swiglu_f32(&gate, &up, &mut out_cpu);
            for i in 0..n {
                assert!((out_cpu[i] - out_ref[i]).abs() < 1e-6);
            }

            if metal_available() {
                let mut out_metal = vec![0.0f32; n];
                set_backend(DeviceBackend::Metal);
                decode_swiglu_f32(&gate, &up, &mut out_metal);
                for i in 0..n {
                    assert!(
                        (out_metal[i] - out_ref[i]).abs() < 1e-5,
                        "swiglu Metal mismatch at {i}: metal={} ref={}",
                        out_metal[i],
                        out_ref[i]
                    );
                }
            }
        }

        // 4. GQA single-token decode attention (online softmax)
        for &(seq_kv, n_heads, n_kv_heads, head_dim) in &[
            (1usize, 4usize, 2usize, 64usize),
            (37, 8, 2, 128),
            (64, 12, 4, 64),
        ] {
            let q = lcg_vec(n_heads * head_dim, 0x7007 ^ (seq_kv as u64));
            let k_cache = lcg_vec(seq_kv * n_kv_heads * head_dim, 0x8008 ^ (head_dim as u64));
            let v_cache = lcg_vec(seq_kv * n_kv_heads * head_dim, 0x9009 ^ (n_heads as u64));
            let scale = 1.0f32 / (head_dim as f32).sqrt();

            let mut out_ref = vec![0.0f32; n_heads * head_dim];
            set_backend(DeviceBackend::Cpu);
            causal_gqa_fwd(
                &q,
                &k_cache,
                &v_cache,
                &mut out_ref,
                None,
                1,
                1,
                seq_kv,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_kv - 1,
                scale,
            );

            let mut out_cpu = vec![0.0f32; n_heads * head_dim];
            decode_gqa_attn_f32(&q, &k_cache, &v_cache, &mut out_cpu, seq_kv, n_heads, n_kv_heads, head_dim, scale);
            for i in 0..out_ref.len() {
                assert!((out_cpu[i] - out_ref[i]).abs() < 1e-5);
            }

            if metal_available() {
                let mut out_metal = vec![0.0f32; n_heads * head_dim];
                set_backend(DeviceBackend::Metal);
                decode_gqa_attn_f32(&q, &k_cache, &v_cache, &mut out_metal, seq_kv, n_heads, n_kv_heads, head_dim, scale);
                for i in 0..out_ref.len() {
                    let diff = (out_metal[i] - out_ref[i]).abs();
                    assert!(
                        diff < 1e-4,
                        "GQA decode Metal mismatch for (seq={seq_kv}, h={n_heads}, kvh={n_kv_heads}, d={head_dim}) at {i}: metal={} ref={} diff={diff}",
                        out_metal[i],
                        out_ref[i]
                    );
                }
            }
        }

        set_backend(prev_backend);
    }

    #[test]
    fn test_doc_mask_pair_allowed() {
        // Without doc_ids: pure causal masking.
        for q in 0..4 {
            for k in 0..4 {
                assert_eq!(doc_mask_pair_allowed(None, 0, 4, q, k), k <= q);
            }
        }
        assert!(!doc_mask_pair_allowed(None, 0, 4, 4, 0));

        // With doc_ids across B = 2, T = 5:
        //   batch 0: [0, 0, 1, 1, 2]
        //   batch 1: [0, 1, 1, 1, 1]
        let doc_ids = [0, 0, 1, 1, 2, 0, 1, 1, 1, 1];
        // Batch 0:
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 1, 0)); // same doc 0, k <= q
        assert!(!doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 0, 1)); // causal masked
        assert!(!doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 2, 1)); // doc 1 cannot attend to doc 0
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 2, 2)); // self-attention always allowed
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 3, 2)); // same doc 1
        assert!(!doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 4, 3)); // doc 2 cannot attend to doc 1
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 0, 5, 4, 4)); // self-attention in doc 2

        // Batch 1:
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 1, 5, 0, 0));
        assert!(!doc_mask_pair_allowed(Some(&doc_ids), 1, 5, 1, 0)); // doc 1 vs doc 0
        assert!(doc_mask_pair_allowed(Some(&doc_ids), 1, 5, 4, 1)); // same doc 1
    }

    #[test]
    fn test_cuda_trainer_muon_and_masked_api_signatures() {
        // Compile-time verification that all GPU Muon and doc-masked trainer methods exist
        // with the expected signatures on both default and `--features cuda` builds.
        let _eval_fn: fn(&CudaDeviceTrainer, &[i32], &[i32], Option<&[i32]>, usize, usize, i32) -> (f32, usize) =
            CudaDeviceTrainer::eval_loss_masked;
        let _fb_fn: fn(&CudaDeviceTrainer, &[i32], &[i32], Option<&[i32]>, usize, usize, i32) -> (f32, usize) =
            CudaDeviceTrainer::forward_backward_masked;
        let _muon_fn: fn(&CudaDeviceTrainer, f32, f32, f32, f32, f32, f32, f32, f32, f32, usize) -> f32 =
            CudaDeviceTrainer::muon_step;
        let _opt_bytes_fn: fn(&CudaDeviceTrainer) -> usize = CudaDeviceTrainer::opt_bytes;
        let _allgather_fn: fn(&mut [CudaDeviceTrainer]) -> bool =
            CudaDeviceTrainer::ddp_allgather_weights;
        let _ = (_eval_fn, _fb_fn, _muon_fn, _opt_bytes_fn, _allgather_fn);

        // Empty slice all-gather is a safe no-op returning true on all backends.
        let mut empty: Vec<CudaDeviceTrainer> = Vec::new();
        assert!(CudaDeviceTrainer::ddp_allgather_weights(&mut empty));
    }
}
