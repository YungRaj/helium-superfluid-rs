//! Qwen3-MoE GPU training runtime kernels (`cpp/helium_moe_ops.cu`, C ABI `cpp/helium_moe_ops_api.h`)
//! and CUDA stream infrastructure (`cpp/helium_stream.h`).
//!
//! Raw device-pointer FFI used by `helium_moe::gpu` (which owns allocation, device selection and
//! safety). All pointers live on the CURRENT device (`hsf_mo_set_device`). Without the `cuda`
//! feature the C++ stubs report no devices / "unsupported" (0).

use crate::qlora::{HsfMoeWeights, HsfMoeWorkspace};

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
        scale: f32, doc_ids: *const i32,
    ) -> i32;
    pub fn hsf_mo_attn_bwd(
        q: *const f32, k: *const f32, v: *const f32, out: *const f32, lse: *const f32, dout: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32,
        dbuf: *mut f32, batch: i32, seq: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, doc_ids: *const i32,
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
