//! Model architecture configuration for Helium Superfluid.
//! Supports native Helium presets as well as Llama, Qwen2/Qwen2.5/Qwen3, and Gemma/Gemma2 families.

/// Gated feed-forward activation function family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActFn {
    /// SwiGLU (`silu(gate) * up`) — Helium, Llama, Qwen2/2.5/3
    Silu,
    /// GeGLU (`gelu_tanh(gate) * up`) — Gemma / Gemma 2 / Gemma 3
    GeluTanh,
}

impl ActFn {
    /// Return the canonical config string (`"silu"` or `"gelu_tanh"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Silu => "silu",
            Self::GeluTanh => "gelu_tanh",
        }
    }

    /// Parse an activation function name (treating `"gelu"` / `"gelu_tanh"` as `GeluTanh`).
    pub fn from_str_name(s: &str) -> Self {
        let clean = s.trim().trim_matches('"').to_lowercase();
        if clean.contains("gelu") {
            Self::GeluTanh
        } else {
            Self::Silu
        }
    }
}

/// RoPE frequency scaling configuration (HF `rope_scaling` / GGUF `{arch}.rope.scaling.*`).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum RopeScaling {
    #[default]
    Default,
    Linear {
        factor: f64,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
    Yarn {
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        attention_factor: f64,
    },
    /// Explicit per-pair inverse frequencies (`[head_dim / 2]`), e.g. from external GGUF `rope_freqs.weight`.
    Custom {
        inv_freq: Vec<f32>,
    },
}

/// Optional Gemma 2 / Gemma 3 / Gemma 4 dense architectural extensions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GemmaExtraConfig {
    /// Post-attention & post-FFN RMSNorms (`post_attention_layernorm` + `pre/post_feedforward_layernorm`).
    pub post_norms: bool,
    /// Explicit attention scale override (`query_pre_attn_scalar^(-0.5)` for Gemma 2/3, `1.0` for Gemma 4).
    pub attn_scale: Option<f32>,
    /// Attention logit softcapping (`50.0` for Gemma 2).
    pub attn_logit_softcapping: Option<f32>,
    /// Final logit softcapping (`30.0` for Gemma 2 / Gemma 4).
    pub final_logit_softcapping: Option<f32>,
    /// Sliding window size on local attention layers (Gemma 2 / Gemma 3 / Gemma 4).
    pub sliding_window: Option<usize>,
    /// Interleaving pattern: layer `i` is full/global iff `(i + 1) % pattern == 0` (Gemma 2: `2`, Gemma 3: `6`; `0` = all full).
    pub sliding_window_pattern: usize,
    /// Local RoPE base theta on sliding layers (Gemma 3: `10_000.0` vs global `1_000_000.0`).
    pub rope_local_theta: Option<f32>,
    /// Whether HF safetensors norm weights are stored as deltas from `1.0` (`true` for Gemma 1/2/3, `false` for Gemma 4).
    pub norm_add_one: bool,
}

/// Decoder-only Transformer architecture configuration (supports Helium, Llama, Qwen2/2.5/3, Gemma 1/2/3/4).
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// Token vocabulary size.
    pub vocab_size: usize,
    /// Model hidden dimension (`d_model`).
    pub dim: usize,
    /// Gated FFN intermediate dimension (`d_ff`).
    pub hidden_dim: usize,
    /// Number of Transformer decoder blocks.
    pub n_layers: usize,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key/value heads (for Grouped-Query Attention).
    pub n_kv_heads: usize,
    /// Per-head dimension (`dim / n_heads` for standard heads).
    pub head_dim: usize,
    /// Maximum context sequence length.
    pub max_seq_len: usize,
    /// Base RoPE rotary frequency `theta`.
    pub rope_theta: f32,
    /// Optional RoPE frequency scaling (`llama3`, `linear`, `yarn`, or custom per-dim frequencies).
    pub rope_scaling: RopeScaling,
    /// RMSNorm epsilon for numerical stability.
    pub rms_norm_eps: f32,
    /// Apply per-head RMSNorm to Q and K before RoPE.
    pub qk_norm: bool,
    /// Share input embedding weights with the output LM head.
    pub tie_word_embeddings: bool,
    /// Number of MoE experts (`1` = dense FFN).
    pub n_experts: usize,
    /// Number of active MoE experts routed per token.
    pub n_experts_per_tok: usize,
    /// Optional Q/K/V linear projection biases (enabled in Qwen2 / Qwen2.5).
    pub qkv_bias: bool,
    /// Gated FFN activation (`Silu` for Llama/Qwen/Helium, `GeluTanh` for Gemma).
    pub act_fn: ActFn,
    /// Scale input token embeddings by `sqrt(dim)` (enabled in Gemma family).
    pub embed_scale: bool,
    /// Optional Gemma 2 / 3 / 4 architectural extensions (post-norms, softcapping, sliding window, local RoPE).
    pub gemma: Option<GemmaExtraConfig>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::nano(2048)
    }
}

impl ModelConfig {
    /// ~15M parameter config for fast local experimentation and testing
    /// Tiny `nano` preset (`dim=256`, `layers=6`, `heads=4/2`) for fast local smoke tests.
    pub fn nano(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 256,
            hidden_dim: 768,
            n_layers: 6,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// ~125M parameter config (ideal for fast M4 Pro pretraining & agentic SFT)
    /// Compact `small` preset (`dim=768`, `layers=12`, `heads=12/4`).
    pub fn small(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 768,
            hidden_dim: 2048,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 2048,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// ~350M parameter config
    /// Balanced `medium` preset (`dim=1024`, `layers=24`, `heads=16/4`, ~287M params).
    pub fn medium(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 1024,
            hidden_dim: 2816,
            n_layers: 24,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 4096,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// ~1.1B parameter config (fits comfortably in 48GB M4 Pro unified memory)
    /// 1B-class `coder-1b` preset (`dim=2048`, `layers=22`, `heads=16/4`).
    pub fn coder_1b(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 2048,
            hidden_dim: 5632,
            n_layers: 22,
            n_heads: 32,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 8192,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// Qwen2.5-0.5B-compatible architecture preset
    /// Qwen2.5-0.5B compatible architecture preset (`qkv_bias=true`, tied embeddings).
    pub fn qwen25_0_5b(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 896,
            hidden_dim: 4864,
            n_layers: 24,
            n_heads: 14,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 8192,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// Gemma-style architecture preset (GeGLU + sqrt(dim) embedding scale)
    /// Gemma-style small preset (`gelu_tanh`, `embed_scale=true`, tied embeddings).
    pub fn gemma_small(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 768,
            hidden_dim: 3072,
            n_layers: 12,
            n_heads: 12,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 4096,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::GeluTanh,
            embed_scale: true,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// Gemma-2-style small preset (4 norms/layer, alternating sliding window, attn + final softcap).
    pub fn gemma2_small(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 512,
            hidden_dim: 2048,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 4096,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::GeluTanh,
            embed_scale: true,
            rope_scaling: RopeScaling::Default,
            gemma: Some(GemmaExtraConfig {
                post_norms: true,
                attn_scale: Some(1.0 / (64.0f32).sqrt()),
                attn_logit_softcapping: Some(50.0),
                final_logit_softcapping: Some(30.0),
                sliding_window: Some(1024),
                sliding_window_pattern: 2,
                rope_local_theta: None,
                norm_add_one: true,
            }),
        }
    }

    /// Gemma-3-style small preset (4 norms/layer, QK-Norm, 5:1 sliding/global attention, dual local/global RoPE).
    pub fn gemma3_small(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 512,
            hidden_dim: 2048,
            n_layers: 12,
            n_heads: 8,
            n_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 8192,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::GeluTanh,
            embed_scale: true,
            rope_scaling: RopeScaling::Default,
            gemma: Some(GemmaExtraConfig {
                post_norms: true,
                attn_scale: Some(1.0 / (64.0f32).sqrt()),
                attn_logit_softcapping: None,
                final_logit_softcapping: None,
                sliding_window: Some(512),
                sliding_window_pattern: 6,
                rope_local_theta: Some(10_000.0),
                norm_add_one: true,
            }),
        }
    }

    /// Mixture-of-Experts small config (8 experts, top-2 active per token)
    /// Sparse Mixture-of-Experts preset (`8` experts, `top_k=2`).
    pub fn moe_small(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            dim: 512,
            hidden_dim: 1024,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 4096,
            rope_theta: 100_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 8,
            n_experts_per_tok: 2,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            rope_scaling: RopeScaling::Default,
            gemma: None,
        }
    }

    /// True if compatible with the fixed-layout GPU-resident CUDA fast path.
    /// Return `true` if this architecture is supported by the GPU-resident `CudaDeviceTrainer`.
    pub fn is_cuda_trainer_compatible(&self) -> bool {
        self.n_experts <= 1
            && self.act_fn == ActFn::Silu
            && !self.embed_scale
            && self.gemma.is_none()
            && self.head_dim <= 256
            && self.rope_scaling == RopeScaling::Default
    }

    /// Whether layers include post-attention and post-FFN RMSNorms (Gemma 2/3/4).
    pub fn gemma_post_norms(&self) -> bool {
        self.gemma.as_ref().is_some_and(|g| g.post_norms)
    }

    /// Whether HF safetensors RMSNorm weights use the Gemma 1/2/3 `+1.0` offset convention.
    pub fn gemma_norm_add_one(&self) -> bool {
        match &self.gemma {
            Some(g) => g.norm_add_one,
            None => self.embed_scale,
        }
    }

    /// Whether `layer_idx` uses sliding-window local attention.
    pub fn gemma_is_sliding(&self, layer_idx: usize) -> bool {
        let Some(g) = &self.gemma else { return false };
        let Some(w) = g.sliding_window else { return false };
        if w == 0 || g.sliding_window_pattern == 0 {
            return false;
        }
        (layer_idx + 1) % g.sliding_window_pattern != 0
    }

    /// Sliding window size (`0` = full causal attention) for `layer_idx`.
    pub fn layer_sliding_window(&self, layer_idx: usize) -> usize {
        if self.gemma_is_sliding(layer_idx) {
            self.gemma.as_ref().and_then(|g| g.sliding_window).unwrap_or(0)
        } else {
            0
        }
    }

    /// RoPE base theta for `layer_idx` (local theta on sliding layers if configured).
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.gemma_is_sliding(layer_idx) {
            if let Some(lt) = self.gemma.as_ref().and_then(|g| g.rope_local_theta) {
                return lt;
            }
        }
        self.rope_theta
    }

    /// Effective attention logit scale (`query_pre_attn_scalar^(-0.5)` when configured, else [`Self::attn_scale`]).
    pub fn layer_attn_scale(&self) -> f32 {
        self.gemma.as_ref().and_then(|g| g.attn_scale).unwrap_or_else(|| self.attn_scale())
    }

    /// Optional attention logit softcap (`50.0` for Gemma 2).
    pub fn attn_logit_softcapping(&self) -> Option<f32> {
        self.gemma.as_ref().and_then(|g| g.attn_logit_softcapping).filter(|&v| v > 0.0)
    }

    /// Optional final LM-head logit softcap (`30.0` for Gemma 2 / Gemma 4).
    pub fn final_logit_softcapping(&self) -> Option<f32> {
        self.gemma.as_ref().and_then(|g| g.final_logit_softcapping).filter(|&v| v > 0.0)
    }

    /// RoPE inverse frequencies in `f64` (exact HF `transformers` semantics for default, linear, llama3, yarn).
    pub fn rope_inv_freq_f64(&self) -> Vec<f64> {
        let d = self.head_dim;
        let half = d / 2;
        let base = self.rope_theta as f64;
        let base_inv = |i: usize| 1.0 / base.powf((2 * i) as f64 / d as f64);
        match &self.rope_scaling {
            RopeScaling::Default => (0..half).map(base_inv).collect(),
            RopeScaling::Linear { factor } => (0..half).map(|i| base_inv(i) / *factor).collect(),
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let orig = *original_max_position_embeddings as f64;
                let low_wavelen = orig / *low_freq_factor;
                let high_wavelen = orig / *high_freq_factor;
                (0..half)
                    .map(|i| {
                        let inv_f = base_inv(i);
                        let wavelen = 2.0 * std::f64::consts::PI / inv_f;
                        if wavelen < high_wavelen {
                            inv_f
                        } else if wavelen > low_wavelen {
                            inv_f / *factor
                        } else {
                            let smooth = (orig / wavelen - *low_freq_factor) / (*high_freq_factor - *low_freq_factor);
                            (1.0 - smooth) * (inv_f / *factor) + smooth * inv_f
                        }
                    })
                    .collect()
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                ..
            } => {
                let orig = *original_max_position_embeddings as f64;
                let find_corr = |num_rot: f64| -> f64 {
                    (d as f64 * (orig / (num_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
                };
                let low = find_corr(*beta_fast).floor().max(0.0);
                let high = find_corr(*beta_slow).ceil().min((d - 1) as f64);
                let span = (high - low).max(1e-3);
                (0..half)
                    .map(|i| {
                        let inv_f = base_inv(i);
                        let ramp = ((i as f64 - low) / span).clamp(0.0, 1.0);
                        let extrap = 1.0 - ramp;
                        (inv_f / *factor) * (1.0 - extrap) + inv_f * extrap
                    })
                    .collect()
            }
            RopeScaling::Custom { inv_freq } => inv_freq.iter().map(|&x| x as f64).collect(),
        }
    }

    /// Precomputed `f32` inverse RoPE frequencies when non-default scaling is active (`None` for standard RoPE).
    pub fn rope_inv_freq_f32(&self) -> Option<Vec<f32>> {
        match &self.rope_scaling {
            RopeScaling::Default => None,
            RopeScaling::Custom { inv_freq } => Some(inv_freq.clone()),
            _ => Some(self.rope_inv_freq_f64().into_iter().map(|x| x as f32).collect()),
        }
    }

    /// Attention softmax scale (`1 / sqrt(head_dim)` for default/linear/llama3, `(mscale^2) / sqrt(head_dim)` for YaRN).
    pub fn attn_scale(&self) -> f32 {
        let base = 1.0 / (self.head_dim as f64).sqrt();
        match self.rope_scaling {
            RopeScaling::Yarn { attention_factor, .. } => (base * attention_factor * attention_factor) as f32,
            _ => 1.0 / (self.head_dim as f32).sqrt(),
        }
    }

    /// Number of parameter tensors per transformer block in `Transformer::params()`.
    pub fn per_layer_params(&self) -> usize {
        let mut count = 9; // attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down
        if self.qkv_bias {
            count += 3; // bq, bk, bv
        }
        if self.qk_norm {
            count += 2; // q_norm, k_norm
        }
        if self.gemma_post_norms() {
            count += 2; // post_attn_norm, post_ffn_norm
        }
        if self.n_experts > 1 {
            count += 1 + 3 * self.n_experts;
        }
        count
    }

    /// NTK-aware RoPE base scaling for extending context length at inference/fine-tuning.
    /// Compute NTK-aware scaled `rope_theta` when extending beyond the base `max_seq_len`.
    pub fn effective_rope_theta(&self, context_scale: f32) -> f32 {
        if context_scale <= 1.0 || self.head_dim <= 2 {
            self.rope_theta
        } else {
            let exp = self.head_dim as f32 / (self.head_dim as f32 - 2.0);
            self.rope_theta * context_scale.powf(exp)
        }
    }

    /// Construct a `ModelConfig` from a named preset (`nano`, `small`, `medium`, `coder-1b`, etc.).
    pub fn from_preset(name: &str, vocab_size: usize) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "nano" => Ok(Self::nano(vocab_size)),
            "small" => Ok(Self::small(vocab_size)),
            "moe-small" => Ok(Self::moe_small(vocab_size)),
            "medium" => Ok(Self::medium(vocab_size)),
            "coder-1b" | "1b" => Ok(Self::coder_1b(vocab_size)),
            "qwen2.5-0.5b" | "qwen-0.5b" => Ok(Self::qwen25_0_5b(vocab_size)),
            "gemma-small" | "gemma" => Ok(Self::gemma_small(vocab_size)),
            "gemma2-small" | "gemma2" => Ok(Self::gemma2_small(vocab_size)),
            "gemma3-small" | "gemma3" => Ok(Self::gemma3_small(vocab_size)),
            _ => Err(format!(
                "Unknown preset '{name}'. Available: nano, small, moe-small, medium, coder-1b, qwen-0.5b, gemma-small, gemma2-small, gemma3-small"
            )),
        }
    }

    /// Validate architectural invariants (divisibility of `dim`, `n_heads`, `n_kv_heads`, etc.).
    pub fn validate(&self) -> Result<(), String> {
        if self.n_heads % self.n_kv_heads != 0 {
            return Err("n_heads must be divisible by n_kv_heads".into());
        }
        if self.head_dim % 2 != 0 {
            return Err("head_dim must be even for RoPE".into());
        }
        if self.dim == 0 || self.n_layers == 0 || self.vocab_size == 0 {
            return Err("dim, n_layers, and vocab_size must be > 0".into());
        }
        Ok(())
    }

    /// Compute total scalar parameter count for this configuration.
    pub fn param_count(&self) -> usize {
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let embed = self.vocab_size * self.dim;
        let lm_head = if self.tie_word_embeddings { 0 } else { embed };
        let qk_norm = if self.qk_norm { 2 * self.head_dim } else { 0 };
        let bias = if self.qkv_bias { q_dim + 2 * kv_dim } else { 0 };
        let attn = self.dim * q_dim + 2 * self.dim * kv_dim + q_dim * self.dim + self.dim + qk_norm + bias;
        let ffn = 3 * self.dim * self.hidden_dim * self.n_experts.max(1) + self.dim;
        embed + lm_head + self.n_layers * (attn + ffn) + self.dim
    }

    /// Serialize `ModelConfig` to a JSON string.
    pub fn to_json(&self) -> String {
        let rs_extra = match &self.rope_scaling {
            RopeScaling::Default | RopeScaling::Custom { .. } => String::new(),
            RopeScaling::Linear { factor } => {
                format!(",\"rope_scaling_type\":\"linear\",\"rope_scaling_factor\":{factor}")
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => format!(
                ",\"rope_scaling_type\":\"llama3\",\"rope_scaling_factor\":{factor},\"rope_scaling_low_freq_factor\":{low_freq_factor},\"rope_scaling_high_freq_factor\":{high_freq_factor},\"rope_scaling_orig_max_pos\":{original_max_position_embeddings}"
            ),
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => format!(
                ",\"rope_scaling_type\":\"yarn\",\"rope_scaling_factor\":{factor},\"rope_scaling_orig_max_pos\":{original_max_position_embeddings},\"rope_scaling_beta_fast\":{beta_fast},\"rope_scaling_beta_slow\":{beta_slow},\"rope_scaling_attn_factor\":{attention_factor}"
            ),
        };
        let gemma_extra = if let Some(g) = &self.gemma {
            let mut s = format!(
                ",\"gemma_post_norms\":{},\"gemma_sliding_pattern\":{},\"gemma_norm_add_one\":{}",
                g.post_norms, g.sliding_window_pattern, g.norm_add_one
            );
            if let Some(v) = g.attn_scale {
                s.push_str(&format!(",\"gemma_attn_scale\":{v}"));
            }
            if let Some(v) = g.attn_logit_softcapping {
                s.push_str(&format!(",\"gemma_attn_softcap\":{v}"));
            }
            if let Some(v) = g.final_logit_softcapping {
                s.push_str(&format!(",\"gemma_final_softcap\":{v}"));
            }
            if let Some(v) = g.sliding_window {
                s.push_str(&format!(",\"gemma_sliding_window\":{v}"));
            }
            if let Some(v) = g.rope_local_theta {
                s.push_str(&format!(",\"gemma_rope_local_theta\":{v}"));
            }
            s
        } else {
            String::new()
        };
        format!(
            "{{\"vocab_size\":{},\"dim\":{},\"hidden_dim\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"max_seq_len\":{},\"rope_theta\":{},\"rms_norm_eps\":{},\"qk_norm\":{},\"tie_word_embeddings\":{},\"n_experts\":{},\"n_experts_per_tok\":{},\"qkv_bias\":{},\"act_fn\":\"{}\",\"embed_scale\":{}{}{}}}",
            self.vocab_size,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.max_seq_len,
            self.rope_theta,
            self.rms_norm_eps,
            self.qk_norm,
            self.tie_word_embeddings,
            self.n_experts,
            self.n_experts_per_tok,
            self.qkv_bias,
            self.act_fn.as_str(),
            self.embed_scale,
            rs_extra,
            gemma_extra,
        )
    }

    /// Parse a `ModelConfig` from a JSON string.
    pub fn from_json(s: &str) -> Result<Self, String> {
        fn extract(s: &str, key: &str) -> Result<String, String> {
            let pat = format!("\"{key}\":");
            let pos = s.find(&pat).ok_or_else(|| format!("Missing key {key}"))?;
            let rest = &s[pos + pat.len()..];
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            Ok(rest[..end].trim().to_string())
        }
        let rope_scaling = match extract(s, "rope_scaling_type").ok().as_deref().map(|v| v.trim_matches('"')) {
            Some("linear") => RopeScaling::Linear {
                factor: extract(s, "rope_scaling_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            },
            Some("llama3") => RopeScaling::Llama3 {
                factor: extract(s, "rope_scaling_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0),
                low_freq_factor: extract(s, "rope_scaling_low_freq_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                high_freq_factor: extract(s, "rope_scaling_high_freq_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(4.0),
                original_max_position_embeddings: extract(s, "rope_scaling_orig_max_pos").ok().and_then(|v| v.parse().ok()).unwrap_or(8192),
            },
            Some("yarn") => RopeScaling::Yarn {
                factor: extract(s, "rope_scaling_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                original_max_position_embeddings: extract(s, "rope_scaling_orig_max_pos").ok().and_then(|v| v.parse().ok()).unwrap_or(8192),
                beta_fast: extract(s, "rope_scaling_beta_fast").ok().and_then(|v| v.parse().ok()).unwrap_or(32.0),
                beta_slow: extract(s, "rope_scaling_beta_slow").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
                attention_factor: extract(s, "rope_scaling_attn_factor").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            },
            _ => RopeScaling::Default,
        };
        Ok(Self {
            vocab_size: extract(s, "vocab_size")?.parse().map_err(|e| format!("{e}"))?,
            dim: extract(s, "dim")?.parse().map_err(|e| format!("{e}"))?,
            hidden_dim: extract(s, "hidden_dim")?.parse().map_err(|e| format!("{e}"))?,
            n_layers: extract(s, "n_layers")?.parse().map_err(|e| format!("{e}"))?,
            n_heads: extract(s, "n_heads")?.parse().map_err(|e| format!("{e}"))?,
            n_kv_heads: extract(s, "n_kv_heads")?.parse().map_err(|e| format!("{e}"))?,
            head_dim: extract(s, "head_dim")?.parse().map_err(|e| format!("{e}"))?,
            max_seq_len: extract(s, "max_seq_len")?.parse().map_err(|e| format!("{e}"))?,
            rope_theta: extract(s, "rope_theta")?.parse().map_err(|e| format!("{e}"))?,
            rope_scaling,
            rms_norm_eps: extract(s, "rms_norm_eps")?.parse().map_err(|e| format!("{e}"))?,
            qk_norm: extract(s, "qk_norm")?.parse().map_err(|e| format!("{e}"))?,
            tie_word_embeddings: extract(s, "tie_word_embeddings")?.parse().map_err(|e| format!("{e}"))?,
            n_experts: extract(s, "n_experts").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            n_experts_per_tok: extract(s, "n_experts_per_tok").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            qkv_bias: extract(s, "qkv_bias").ok().and_then(|v| v.parse().ok()).unwrap_or(false),
            act_fn: extract(s, "act_fn")
                .map(|v| ActFn::from_str_name(&v))
                .unwrap_or(ActFn::Silu),
            embed_scale: extract(s, "embed_scale").ok().and_then(|v| v.parse().ok()).unwrap_or(false),
            gemma: if extract(s, "gemma_post_norms").is_ok()
                || extract(s, "gemma_attn_softcap").is_ok()
                || extract(s, "gemma_final_softcap").is_ok()
                || extract(s, "gemma_sliding_window").is_ok()
            {
                Some(GemmaExtraConfig {
                    post_norms: extract(s, "gemma_post_norms").ok().and_then(|v| v.parse().ok()).unwrap_or(false),
                    attn_scale: extract(s, "gemma_attn_scale").ok().and_then(|v| v.parse().ok()),
                    attn_logit_softcapping: extract(s, "gemma_attn_softcap").ok().and_then(|v| v.parse().ok()),
                    final_logit_softcapping: extract(s, "gemma_final_softcap").ok().and_then(|v| v.parse().ok()),
                    sliding_window: extract(s, "gemma_sliding_window").ok().and_then(|v| v.parse().ok()),
                    sliding_window_pattern: extract(s, "gemma_sliding_pattern").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                    rope_local_theta: extract(s, "gemma_rope_local_theta").ok().and_then(|v| v.parse().ok()),
                    norm_add_one: extract(s, "gemma_norm_add_one").ok().and_then(|v| v.parse().ok()).unwrap_or(true),
                })
            } else {
                None
            },
        })
    }
}
