//! GPU QLoRA training runtime for Qwen3-MoE (spec: docs/moe_qlora_design.md, "GPU QLoRA training runtime").
//!
//! * [`GpuQwen3Moe`] — frozen NF4 base weights + trainable LoRA adapters resident on one or more devices:
//!   full forward / backward with per-layer activation recomputation, chunked lm_head + cross-entropy or any
//!   per-token-logprob loss (SFT / DPO / GRPO), on-device AdamW with global-norm clipping, gradient
//!   accumulation, adapter save / PEFT export.
//! * Pipeline layer split (sequential): partitions of consecutive layers on devices `[d0, d1, ...]`
//!   (`[0, 0]` = two partitions on one GPU), activations / gradients handed over with peer copies.
//! * [`plan`] — memory estimator + automatic split, callable without CUDA.
//! * [`backend`] — the device abstraction; [`host::HostBackend`] emulates devices on the CPU (used by the
//!   tests to validate the orchestration against the CPU reference); `cuda::CudaBackend` (feature `cuda`)
//!   drives the real kernels.
//! * [`selftest`] — end-to-end comparison with the CPU reference on a tiny model (any backend / placement).

pub mod backend;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod host;
pub mod plan;
pub mod selftest;
pub mod speculative;
pub mod stream;
mod trainer;

pub use backend::{Backend, DPtr};
pub use host::HostBackend;
pub use speculative::{speculative_generate, SpeculativeConfig, SpeculativeStats};
pub use stream::HsfqFeed;
pub use trainer::{check_supported, ContinuousBatchSession, ContinuousEvent, PipeLoss, PipeOut, GenOptions, GenOut, WeightFeed, AdamWConfig, Batch, FbOut, GpuOptions, GpuQwen3Moe, Input, StepOut, TokenLoss};

#[cfg(feature = "cuda")]
impl GpuQwen3Moe<cuda::CudaBackend> {
    /// Load onto CUDA devices: `GpuOptions::new(vec![0, 1], batch, seq)` for a 2-GPU pipeline split.
    pub fn load(w: &crate::weights::Qwen3MoeWeights, lora: &crate::lora::LoraSet, opts: &GpuOptions) -> Result<Self, String> {
        Self::with_backend(cuda::CudaBackend::new()?, w, lora, opts)
    }

    /// Stream an NF4 `.hsfq` file layer by layer onto CUDA devices (peak host RAM ~ one layer).
    pub fn load_hsfq(path: &std::path::Path, lora: &crate::lora::LoraSet, opts: &GpuOptions) -> Result<Self, String> {
        let mut feed = HsfqFeed::open(path)?;
        Self::with_feed(cuda::CudaBackend::new()?, &mut feed, lora, opts)
    }
}

/// Run the end-to-end GPU self-test on CUDA (feature `cuda`).
#[cfg(feature = "cuda")]
pub fn cuda_selftest(o: &selftest::SelftestOptions) -> Result<selftest::SelftestReport, String> {
    selftest::run_selftest(cuda::CudaBackend::new()?, o)
}

#[cfg(test)]
mod tests;
