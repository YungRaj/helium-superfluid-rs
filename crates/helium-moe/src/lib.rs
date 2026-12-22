//! Helium MoE: Qwen3-MoE support for QLoRA fine-tuning and inference.
//!
//! * [`config`] — HF `config.json` parsing/validation.
//! * [`nf4`] — NF4 quantization (layout contract shared with the CUDA kernels).
//! * [`st`] — streaming safetensors reader/writer (sharded HF checkpoints).
//! * [`weights`] — frozen weights in NF4/BF16/F32, streaming HF loader, `.hsfq` converted format.
//! * [`lora`] — LoRA adapters, Helium/PEFT save/load, CPU AdamW.
//! * [`model`] — CPU reference forward / backward (LoRA grads + dX) / KV-cache generation.
//! * [`reference`] — naive f64 autodiff reference used to cross-check [`model`].
//! * [`fixture`] — tiny random checkpoints in real HF format for tests.
//!
//! See `docs/moe_qlora_design.md` for the shared spec.

pub mod config;
pub mod convert;
pub mod deepseek;
pub mod deepseek_gpu;
pub mod deepseek_v4;
pub mod engram;
pub mod fixture;
pub mod gemma;
pub mod gemma_gpu;
pub mod gpu;
pub mod hub;
pub mod lora;
pub mod model;
pub mod mxfp4;
pub mod nf4;
pub mod reference;
pub mod st;
pub mod weights;

pub use config::{Qwen3MoeConfig, RopeScaling};
pub use lora::{LoraAdamW, LoraAdapter, LoraConfig, LoraLayer, LoraSet, LoraTargets};
pub use model::{cross_entropy, ForwardOut, KvCache, Qwen3MoeModel, TrainOut};
pub use mxfp4::{MxFp4Tensor, MXFP4_BLOCK, MXFP4_CODEBOOK};
pub use nf4::{Nf4Tensor, NF4_BLOCK, NF4_CODEBOOK};
pub use weights::{convert_hf_to_hsfq, inspect_hsfq, HsfqInfo, LinearFormat, Linear, Qwen3MoeWeights, WeightQuantFormat, WeightStore};
