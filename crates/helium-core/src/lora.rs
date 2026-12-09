//! Low-Rank Adaptation (LoRA) for memory-efficient fine-tuning of large models.

use crate::model::Transformer;
use crate::tensor::{Rng, Tensor};

/// Low-Rank Adaptation hyperparameters (`rank` and `alpha` scaling).
#[derive(Clone, Debug)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r`.
    pub rank: usize,
    /// Scaling numerator (`effective_scale = alpha / rank`).
    pub alpha: f32,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
        }
    }
}

/// Low-rank adapter factor pair `B @ A` for a single linear projection.
#[derive(Clone, Debug)]
pub struct LoraPair {
    /// Down-projection matrix `[rank, in_dim]`.
    pub a: Tensor, // [rank, in_dim]
    /// Up-projection matrix `[out_dim, rank]`.
    pub b: Tensor, // [out_dim, rank]
}

impl LoraPair {
    /// Initialize `A ~ N(0, 1/r)` and `B = 0` so initial delta is zero.
    pub fn new(out_dim: usize, in_dim: usize, rank: usize, rng: &mut Rng) -> Self {
        let std = 1.0 / (rank as f32).sqrt();
        Self {
            a: Tensor::randn(&[rank, in_dim], std, rng),
            b: Tensor::zeros(&[out_dim, rank]),
        }
    }

    /// Add `scale * (x @ A^T @ B^T)` into `out` (`[rows, out_dim]`), where `x` is `[rows, in_dim]`.
    pub fn forward_add(&self, x: &[f32], rows: usize, scale: f32, out: &mut [f32]) {
        let rank = self.a.shape[0];
        let in_dim = self.a.shape[1];
        let out_dim = self.b.shape[0];
        let mut h = vec![0.0f32; rows * rank];
        helium_kernels::sgemm(false, true, rows, rank, in_dim, 1.0, x, &self.a.data, 0.0, &mut h);
        helium_kernels::sgemm(false, true, rows, out_dim, rank, scale, &h, &self.b.data, 1.0, out);
    }

    /// Merge `scale * (B @ A)` permanently into base weight `[out_dim, in_dim]`.
    pub fn merge_into(&self, weight: &mut [f32], scale: f32) {
        let rank = self.a.shape[0];
        let in_dim = self.a.shape[1];
        let out_dim = self.b.shape[0];
        helium_kernels::sgemm(false, false, out_dim, in_dim, rank, scale, &self.b.data, &self.a.data, 1.0, weight);
    }
}

/// LoRA adapter factors for one Transformer layer (`wq`, `wv`, `wo`).
#[derive(Clone, Debug)]
pub struct LoraLayer {
    /// Query projection adapter.
    pub wq: LoraPair,
    /// Value projection adapter.
    pub wv: LoraPair,
    /// Output projection adapter.
    pub wo: LoraPair,
}

/// Complete multi-layer LoRA adapter (`HSFLORA1` binary format).
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    /// Adapter rank and alpha configuration.
    pub config: LoraConfig,
    /// Per-layer adapter pairs.
    pub layers: Vec<LoraLayer>,
}

impl LoraAdapter {
    /// Allocate a zero-initialized LoRA adapter matching `model`'s attention dimensions.
    pub fn new(model: &Transformer, config: LoraConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let cfg = &model.config;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let layers = (0..cfg.n_layers)
            .map(|_| LoraLayer {
                wq: LoraPair::new(q_dim, cfg.dim, config.rank, &mut rng),
                wv: LoraPair::new(kv_dim, cfg.dim, config.rank, &mut rng),
                wo: LoraPair::new(cfg.dim, q_dim, config.rank, &mut rng),
            })
            .collect();
        Self { config, layers }
    }

    /// Return the LoRA scaling factor `alpha / rank`.
    pub fn scale(&self) -> f32 {
        self.config.alpha / (self.config.rank as f32)
    }

    /// Permanently fold all LoRA deltas into `model`'s `wq`, `wv`, and `wo` weights.
    pub fn merge_into(&self, model: &mut Transformer) {
        let s = self.scale();
        for (l, lora) in model.layers.iter_mut().zip(self.layers.iter()) {
            lora.wq.merge_into(&mut l.wq.data, s);
            lora.wv.merge_into(&mut l.wv.data, s);
            lora.wo.merge_into(&mut l.wo.data, s);
        }
    }

    /// Total number of trainable scalar parameters across all adapter layers.
    pub fn param_count(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.wq.a.numel()
                    + l.wq.b.numel()
                    + l.wv.a.numel()
                    + l.wv.b.numel()
                    + l.wo.a.numel()
                    + l.wo.b.numel()
            })
            .sum()
    }

    /// Serialize the LoRA adapter to a standalone `HSFLORA1` binary file.
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        use std::io::{BufWriter, Write};
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(p);
            }
        }
        let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        w.write_all(b"HSFLORA1").map_err(|e| e.to_string())?;
        w.write_all(&(self.config.rank as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&self.config.alpha.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for l in &self.layers {
            for t in [&l.wq.a, &l.wq.b, &l.wv.a, &l.wv.b, &l.wo.a, &l.wo.b] {
                w.write_all(&(t.shape[0] as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                w.write_all(&(t.shape[1] as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                let bytes = unsafe {
                    std::slice::from_raw_parts(t.data.as_ptr() as *const u8, t.data.len() * 4)
                };
                w.write_all(bytes).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load a standalone `HSFLORA1` LoRA adapter from disk.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        use std::io::Read;
        let mut r = std::io::BufReader::new(
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?,
        );
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"HSFLORA1" {
            return Err(format!(
                "Invalid LoRA adapter magic in {} (expected HSFLORA1)",
                path.display()
            ));
        }

        let read_u32 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u32, String> {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(buf))
        };
        let read_f32 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<f32, String> {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(f32::from_le_bytes(buf))
        };
        let read_tensor =
            |r: &mut std::io::BufReader<std::fs::File>| -> Result<Tensor, String> {
                let s0 = read_u32(r)? as usize;
                let s1 = read_u32(r)? as usize;
                let n = s0
                    .checked_mul(s1)
                    .ok_or_else(|| "LoRA tensor shape overflow".to_string())?;
                let mut raw = vec![0u8; n * 4];
                r.read_exact(&mut raw).map_err(|e| e.to_string())?;
                let data = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Tensor {
                    data,
                    shape: vec![s0, s1],
                })
            };

        let rank = read_u32(&mut r)? as usize;
        let alpha = read_f32(&mut r)?;
        let n_layers = read_u32(&mut r)? as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(LoraLayer {
                wq: LoraPair {
                    a: read_tensor(&mut r)?,
                    b: read_tensor(&mut r)?,
                },
                wv: LoraPair {
                    a: read_tensor(&mut r)?,
                    b: read_tensor(&mut r)?,
                },
                wo: LoraPair {
                    a: read_tensor(&mut r)?,
                    b: read_tensor(&mut r)?,
                },
            });
        }

        Ok(Self {
            config: LoraConfig { rank, alpha },
            layers,
        })
    }
}
