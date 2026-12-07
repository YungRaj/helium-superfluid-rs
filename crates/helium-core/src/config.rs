//! Model architecture configuration for Helium Superfluid.

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub qk_norm: bool,
    pub tie_word_embeddings: bool,
    /// Number of MoE experts (1 = dense SwiGLU)
    pub n_experts: usize,
    pub n_experts_per_tok: usize,
}

impl ModelConfig {
    /// ~15M parameter config for fast local experimentation and testing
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
        }
    }

    /// ~125M parameter config (ideal for fast M4 Pro pretraining & agentic SFT)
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
        }
    }

    /// ~350M parameter config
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
        }
    }

    /// ~1.1B parameter config (fits comfortably in 48GB M4 Pro unified memory)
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
        }
    }

    /// Mixture-of-Experts small config (8 experts, top-2 active per token)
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
        }
    }

    /// NTK-aware RoPE base scaling for extending context length at inference/fine-tuning.
    pub fn effective_rope_theta(&self, context_scale: f32) -> f32 {
        if context_scale <= 1.0 || self.head_dim <= 2 {
            self.rope_theta
        } else {
            let exp = self.head_dim as f32 / (self.head_dim as f32 - 2.0);
            self.rope_theta * context_scale.powf(exp)
        }
    }

    pub fn from_preset(name: &str, vocab_size: usize) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "nano" => Ok(Self::nano(vocab_size)),
            "small" => Ok(Self::small(vocab_size)),
            "moe-small" => Ok(Self::moe_small(vocab_size)),
            "medium" => Ok(Self::medium(vocab_size)),
            "coder-1b" | "1b" => Ok(Self::coder_1b(vocab_size)),
            _ => Err(format!(
                "Unknown preset '{name}'. Available: nano, small, moe-small, medium, coder-1b"
            )),
        }
    }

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

    pub fn param_count(&self) -> usize {
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let embed = self.vocab_size * self.dim;
        let lm_head = if self.tie_word_embeddings { 0 } else { embed };
        let qk_norm = if self.qk_norm { 2 * self.head_dim } else { 0 };
        let attn = self.dim * q_dim + 2 * self.dim * kv_dim + q_dim * self.dim + self.dim + qk_norm;
        let ffn = 3 * self.dim * self.hidden_dim * self.n_experts.max(1) + self.dim;
        embed + lm_head + self.n_layers * (attn + ffn) + self.dim
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"vocab_size\":{},\"dim\":{},\"hidden_dim\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"max_seq_len\":{},\"rope_theta\":{},\"rms_norm_eps\":{},\"qk_norm\":{},\"tie_word_embeddings\":{},\"n_experts\":{},\"n_experts_per_tok\":{}}}",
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
        )
    }

    pub fn from_json(s: &str) -> Result<Self, String> {
        fn extract(s: &str, key: &str) -> Result<String, String> {
            let pat = format!("\"{key}\":");
            let pos = s.find(&pat).ok_or_else(|| format!("Missing key {key}"))?;
            let rest = &s[pos + pat.len()..];
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            Ok(rest[..end].trim().to_string())
        }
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
            rms_norm_eps: extract(s, "rms_norm_eps")?.parse().map_err(|e| format!("{e}"))?,
            qk_norm: extract(s, "qk_norm")?.parse().map_err(|e| format!("{e}"))?,
            tie_word_embeddings: extract(s, "tie_word_embeddings")?.parse().map_err(|e| format!("{e}"))?,
            n_experts: extract(s, "n_experts").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            n_experts_per_tok: extract(s, "n_experts_per_tok").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
        })
    }
}
