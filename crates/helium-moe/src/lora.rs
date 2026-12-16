//! LoRA adapters for Qwen3-MoE: layout, init, Helium save/load, PEFT export/import, CPU AdamW.
//!
//! `y = x W^T + (alpha / r) * (x A^T) B^T`, `A: [r, in]`, `B: [out, r]`, f32 master weights.
//! Init (PEFT default): `A ~ U(-1/sqrt(in), 1/sqrt(in))` (= kaiming_uniform(a=sqrt(5))), `B = 0`.
//!
//! Module names are the HF module paths, e.g. `model.layers.3.self_attn.q_proj`,
//! `model.layers.0.mlp.gate_proj` (dense), `model.layers.5.mlp.experts.17.down_proj` (expert).
//!
//! * Helium adapter file (`.safetensors`): F32 tensors `<module>.lora_A` / `<module>.lora_B`, optional AdamW
//!   state `<module>.lora_{A,B}.adam_m` / `.adam_v`, metadata `format=helium-moe-lora`, `r`, `alpha`,
//!   `targets` (comma list of `q,k,v,o,mlp,experts`), `adam_step`.
//! * PEFT export (directory): `adapter_model.safetensors` with `base_model.model.<module>.lora_A.weight` /
//!   `.lora_B.weight` (F32) + `adapter_config.json` (`peft_type=LORA`, `r`, `lora_alpha`, `target_modules`).

use crate::config::Qwen3MoeConfig;
use crate::st::{json_str, write_f32_tensors, Dtype, StFile, StWriter};
use helium_core::json::parse_json;
use helium_core::Rng;
use std::collections::BTreeMap;
use std::path::Path;

/// Which modules get adapters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraTargets {
    pub q: bool,
    pub k: bool,
    pub v: bool,
    pub o: bool,
    /// Dense SwiGLU MLP gate/up/down (non-sparse layers).
    pub dense_mlp: bool,
    /// Per-expert gate/up/down on sparse layers.
    pub experts: bool,
}

impl Default for LoraTargets {
    fn default() -> Self {
        Self { q: true, k: true, v: true, o: true, dense_mlp: false, experts: false }
    }
}

impl LoraTargets {
    pub fn all() -> Self {
        Self { q: true, k: true, v: true, o: true, dense_mlp: true, experts: true }
    }
    pub fn to_list(&self) -> String {
        let mut v = vec![];
        for (f, n) in [(self.q, "q"), (self.k, "k"), (self.v, "v"), (self.o, "o"), (self.dense_mlp, "mlp"), (self.experts, "experts")] {
            if f {
                v.push(n);
            }
        }
        v.join(",")
    }
    pub fn from_list(s: &str) -> Result<Self, String> {
        let mut t = Self { q: false, k: false, v: false, o: false, dense_mlp: false, experts: false };
        for p in s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            match p {
                "q" => t.q = true,
                "k" => t.k = true,
                "v" => t.v = true,
                "o" => t.o = true,
                "mlp" => t.dense_mlp = true,
                "experts" => t.experts = true,
                o => return Err(format!("unknown LoRA target '{o}'")),
            }
        }
        Ok(t)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraConfig {
    pub r: usize,
    pub alpha: f32,
    pub targets: LoraTargets,
    /// Rank-stabilized LoRA (`alpha / sqrt(r)` scaling instead of `alpha / r`) for high-rank adapters.
    pub rslora: bool,
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        if self.rslora {
            self.alpha / (self.r as f32).sqrt()
        } else {
            self.alpha / self.r as f32
        }
    }
}

/// One adapter pair.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    pub r: usize,
    /// `[r, in]`
    pub a: Vec<f32>,
    /// `[out, r]`
    pub b: Vec<f32>,
}

impl LoraAdapter {
    pub fn zeros(r: usize, in_dim: usize, out_dim: usize) -> Self {
        Self { in_dim, out_dim, r, a: vec![0.0; r * in_dim], b: vec![0.0; out_dim * r] }
    }
    pub fn init(r: usize, in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let bound = 1.0 / (in_dim as f32).sqrt();
        let a = (0..r * in_dim).map(|_| (rng.next_f32() * 2.0 - 1.0) * bound).collect();
        Self { in_dim, out_dim, r, a, b: vec![0.0; out_dim * r] }
    }
}

/// Adapters of one decoder layer. `mlp` = dense gate/up/down; `experts[e]` = gate/up/down of expert e.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoraLayer {
    pub q: Option<LoraAdapter>,
    pub k: Option<LoraAdapter>,
    pub v: Option<LoraAdapter>,
    pub o: Option<LoraAdapter>,
    pub mlp: [Option<LoraAdapter>; 3],
    pub experts: Vec<[Option<LoraAdapter>; 3]>,
}

/// A full adapter set (also used to hold gradients / optimizer moments with identical structure).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSet {
    pub config: LoraConfig,
    pub layers: Vec<LoraLayer>,
}

const PROJ3: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

impl LoraSet {
    /// Fresh adapters (A Kaiming-uniform, B zero) for `cfg` (deterministic in `seed`).
    pub fn new(model: &Qwen3MoeConfig, config: LoraConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self::build(model, config, &mut |r, i, o| LoraAdapter::init(r, i, o, &mut rng))
    }

    /// All-zero adapters with the same structure.
    pub fn zeros(model: &Qwen3MoeConfig, config: LoraConfig) -> Self {
        Self::build(model, config, &mut |r, i, o| LoraAdapter::zeros(r, i, o))
    }

    /// Same structure as `self`, all zeros.
    pub fn zeros_like(&self) -> Self {
        let mut z = self.clone();
        z.for_each_mut(|_, a| {
            a.a.fill(0.0);
            a.b.fill(0.0);
        });
        z
    }

    fn build(m: &Qwen3MoeConfig, config: LoraConfig, mk: &mut dyn FnMut(usize, usize, usize) -> LoraAdapter) -> Self {
        let r = config.r;
        let t = config.targets.clone();
        let h = m.hidden_size;
        let mut layers = Vec::new();
        for i in 0..m.num_hidden_layers {
            let mut l = LoraLayer::default();
            if t.q {
                l.q = Some(mk(r, h, m.q_dim()));
            }
            if t.k {
                l.k = Some(mk(r, h, m.kv_dim()));
            }
            if t.v {
                l.v = Some(mk(r, h, m.kv_dim()));
            }
            if t.o {
                l.o = Some(mk(r, m.q_dim(), h));
            }
            if m.is_sparse_layer(i) {
                if t.experts {
                    let im = m.moe_intermediate_size;
                    l.experts = (0..m.num_experts).map(|_| [Some(mk(r, h, im)), Some(mk(r, h, im)), Some(mk(r, im, h))]).collect();
                }
            } else if t.dense_mlp {
                let im = m.intermediate_size;
                l.mlp = [Some(mk(r, h, im)), Some(mk(r, h, im)), Some(mk(r, im, h))];
            }
            layers.push(l);
        }
        Self { config, layers }
    }

    /// Visit every adapter with its HF module name (deterministic order).
    pub fn for_each(&self, mut f: impl FnMut(String, &LoraAdapter)) {
        for (i, l) in self.layers.iter().enumerate() {
            for (n, a) in [("q_proj", &l.q), ("k_proj", &l.k), ("v_proj", &l.v), ("o_proj", &l.o)] {
                if let Some(a) = a {
                    f(format!("model.layers.{i}.self_attn.{n}"), a);
                }
            }
            for (j, a) in l.mlp.iter().enumerate() {
                if let Some(a) = a {
                    f(format!("model.layers.{i}.mlp.{}", PROJ3[j]), a);
                }
            }
            for (e, ex) in l.experts.iter().enumerate() {
                for (j, a) in ex.iter().enumerate() {
                    if let Some(a) = a {
                        f(format!("model.layers.{i}.mlp.experts.{e}.{}", PROJ3[j]), a);
                    }
                }
            }
        }
    }

    pub fn for_each_mut(&mut self, mut f: impl FnMut(String, &mut LoraAdapter)) {
        for (i, l) in self.layers.iter_mut().enumerate() {
            for (n, a) in [("q_proj", &mut l.q), ("k_proj", &mut l.k), ("v_proj", &mut l.v), ("o_proj", &mut l.o)] {
                if let Some(a) = a {
                    f(format!("model.layers.{i}.self_attn.{n}"), a);
                }
            }
            for (j, a) in l.mlp.iter_mut().enumerate() {
                if let Some(a) = a {
                    f(format!("model.layers.{i}.mlp.{}", PROJ3[j]), a);
                }
            }
            for (e, ex) in l.experts.iter_mut().enumerate() {
                for (j, a) in ex.iter_mut().enumerate() {
                    if let Some(a) = a {
                        f(format!("model.layers.{i}.mlp.experts.{e}.{}", PROJ3[j]), a);
                    }
                }
            }
        }
    }

    /// Look up an adapter by HF module name.
    pub fn get_mut(&mut self, module: &str) -> Option<&mut LoraAdapter> {
        let mut found: Option<*mut LoraAdapter> = None;
        self.for_each_mut(|n, a| {
            if n == module {
                found = Some(a as *mut _);
            }
        });
        // SAFETY: the pointer refers into `self`, which is mutably borrowed for the returned lifetime.
        found.map(|p| unsafe { &mut *p })
    }

    pub fn get(&self, module: &str) -> Option<&LoraAdapter> {
        let mut found: Option<*const LoraAdapter> = None;
        self.for_each(|n, a| {
            if n == module {
                found = Some(a as *const _);
            }
        });
        // SAFETY: as above, shared borrow of self.
        found.map(|p| unsafe { &*p })
    }

    pub fn num_params(&self) -> usize {
        let mut n = 0;
        self.for_each(|_, a| n += a.a.len() + a.b.len());
        n
    }

    /// Flatten all parameters (A then B per module, module order of `for_each`).
    pub fn flatten(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.num_params());
        self.for_each(|_, a| {
            v.extend_from_slice(&a.a);
            v.extend_from_slice(&a.b);
        });
        v
    }

    /// Check that the structure matches a model config.
    pub fn validate(&self, m: &Qwen3MoeConfig) -> Result<(), String> {
        let z = LoraSet::zeros(m, self.config.clone());
        let mut shapes = Vec::new();
        z.for_each(|n, a| shapes.push((n, a.r, a.in_dim, a.out_dim)));
        let mut mine = Vec::new();
        self.for_each(|n, a| mine.push((n, a.r, a.in_dim, a.out_dim)));
        if shapes != mine {
            return Err("LoRA adapter structure does not match the model config / targets".into());
        }
        Ok(())
    }

    // ------------------------------------------------------------------ Helium format

    /// Save as a Helium adapter file (optionally with AdamW state).
    pub fn save(&self, path: &Path, adam: Option<&LoraAdamW>) -> Result<(), String> {
        let mut tensors = Vec::new();
        let (mut ml, mut vl) = (Vec::new(), Vec::new());
        if let Some(s) = adam {
            s.m.for_each(|_, a| ml.push(a.clone()));
            s.v.for_each(|_, a| vl.push(a.clone()));
        }
        let mut idx = 0;
        self.for_each(|n, a| {
            tensors.push((format!("{n}.lora_A"), vec![a.r, a.in_dim], a.a.clone()));
            tensors.push((format!("{n}.lora_B"), vec![a.out_dim, a.r], a.b.clone()));
            if adam.is_some() {
                tensors.push((format!("{n}.lora_A.adam_m"), vec![a.r, a.in_dim], ml[idx].a.clone()));
                tensors.push((format!("{n}.lora_A.adam_v"), vec![a.r, a.in_dim], vl[idx].a.clone()));
                tensors.push((format!("{n}.lora_B.adam_m"), vec![a.out_dim, a.r], ml[idx].b.clone()));
                tensors.push((format!("{n}.lora_B.adam_v"), vec![a.out_dim, a.r], vl[idx].b.clone()));
            }
            idx += 1;
        });
        let mut meta = BTreeMap::new();
        meta.insert("format".into(), "helium-moe-lora".into());
        meta.insert("r".into(), self.config.r.to_string());
        meta.insert("alpha".into(), format!("{}", self.config.alpha));
        meta.insert("targets".into(), self.config.targets.to_list());
        if self.config.rslora {
            meta.insert("rslora".into(), "true".into());
        }
        if let Some(s) = adam {
            meta.insert("adam_step".into(), s.step.to_string());
        }
        write_f32_tensors(path, &tensors, &meta)
    }

    /// Load a Helium adapter file. Returns the adapters and AdamW state if present.
    pub fn load(path: &Path, model: &Qwen3MoeConfig) -> Result<(Self, Option<LoraAdamW>), String> {
        let f = StFile::open(path)?;
        if f.metadata.get("format").map(|s| s.as_str()) != Some("helium-moe-lora") {
            return Err(format!("{}: not a helium-moe-lora file", path.display()));
        }
        let r: usize = f.metadata.get("r").and_then(|s| s.parse().ok()).ok_or("adapter: bad r")?;
        let alpha: f32 = f.metadata.get("alpha").and_then(|s| s.parse().ok()).ok_or("adapter: bad alpha")?;
        let targets = LoraTargets::from_list(f.metadata.get("targets").map(|s| s.as_str()).unwrap_or(""))?;
        let rslora = f.metadata.get("rslora").map(|s| s == "true").unwrap_or(false);
        let cfg = LoraConfig { r, alpha, targets, rslora };
        let mut set = LoraSet::zeros(model, cfg);
        let has_adam = f.metadata.contains_key("adam_step");
        let mut m = set.clone();
        let mut v = set.clone();
        let mut err = None;
        let mut fill = |dst: &mut LoraSet, suffix: &str| {
            dst.for_each_mut(|n, a| {
                for (ab, buf) in [("A", &mut a.a), ("B", &mut a.b)] {
                    let name = format!("{n}.lora_{ab}{suffix}");
                    match f.read_f32(&name) {
                        Ok(d) if d.len() == buf.len() => *buf = d,
                        Ok(_) => err = Some(format!("adapter tensor {name}: wrong size")),
                        Err(e) => err = Some(e),
                    }
                }
            });
        };
        fill(&mut set, "");
        if has_adam {
            fill(&mut m, ".adam_m");
            fill(&mut v, ".adam_v");
        }
        if let Some(e) = err {
            return Err(e);
        }
        let expected = set.num_params() * if has_adam { 3 } else { 1 };
        let actual: usize = f.tensors.values().map(|t| t.numel()).sum();
        if actual != expected {
            return Err(format!("adapter file has {actual} params, expected {expected} (target mismatch?)"));
        }
        let adam = if has_adam {
            let step = f.metadata["adam_step"].parse().map_err(|_| "bad adam_step")?;
            Some(LoraAdamW { m, v, step })
        } else {
            None
        };
        Ok((set, adam))
    }

    // ------------------------------------------------------------------ PEFT

    /// `target_modules` value for adapter_config.json: plain suffix list for attention-only adapters,
    /// otherwise an exact full-match regex (PEFT uses `re.fullmatch` for string values).
    pub fn peft_target_modules(&self) -> String {
        let t = &self.config.targets;
        let attn: Vec<&str> = [(t.q, "q"), (t.k, "k"), (t.v, "v"), (t.o, "o")].iter().filter(|x| x.0).map(|x| x.1).collect();
        if !t.dense_mlp && !t.experts {
            return format!("[{}]", attn.iter().map(|a| json_str(&format!("{a}_proj"))).collect::<Vec<_>>().join(", "));
        }
        let mut alts = Vec::new();
        if !attn.is_empty() {
            alts.push(format!("self_attn\\\\.({})_proj", attn.join("|")));
        }
        if t.dense_mlp {
            alts.push("mlp\\\\.(gate|up|down)_proj".to_string());
        }
        if t.experts {
            alts.push("mlp\\\\.experts\\\\.\\\\d+\\\\.(gate|up|down)_proj".to_string());
        }
        format!("\"^model\\\\.layers\\\\.\\\\d+\\\\.({})$\"", alts.join("|"))
    }

    /// Export to a PEFT-compatible directory (`adapter_model.safetensors` + `adapter_config.json`).
    pub fn export_peft(&self, dir: &Path, base_model_name: &str) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let mut plan = Vec::new();
        self.for_each(|n, a| {
            plan.push((format!("base_model.model.{n}.lora_A.weight"), Dtype::F32, vec![a.r, a.in_dim]));
            plan.push((format!("base_model.model.{n}.lora_B.weight"), Dtype::F32, vec![a.out_dim, a.r]));
        });
        let mut w = StWriter::create(&dir.join("adapter_model.safetensors"), plan, &BTreeMap::new())?;
        let mut err = Ok(());
        self.for_each(|n, a| {
            if err.is_ok() {
                err = w
                    .write_f32(&format!("base_model.model.{n}.lora_A.weight"), &a.a)
                    .and_then(|_| w.write_f32(&format!("base_model.model.{n}.lora_B.weight"), &a.b));
            }
        });
        err?;
        w.finish()?;
        let cfg = format!(
            "{{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": {},\n  \"r\": {},\n  \"lora_alpha\": {},\n  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"use_rslora\": {},\n  \"use_dora\": false,\n  \"inference_mode\": true,\n  \"init_lora_weights\": true,\n  \"target_modules\": {}\n}}\n",
            json_str(base_model_name),
            self.config.r,
            self.config.alpha,
            self.config.rslora,
            self.peft_target_modules()
        );
        std::fs::write(dir.join("adapter_config.json"), cfg).map_err(|e| e.to_string())
    }

    /// Import a PEFT LoRA directory produced by [`export_peft`] or by HF PEFT for a Qwen3-MoE model
    /// (per-expert module names). Targets are inferred from the tensor names present.
    pub fn import_peft(dir: &Path, model: &Qwen3MoeConfig) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("adapter_config.json")).map_err(|e| e.to_string())?;
        let v = parse_json(&txt)?;
        if v.get("peft_type").and_then(|x| x.as_str()) != Some("LORA") {
            return Err("adapter_config.json: peft_type must be LORA".into());
        }
        if v.get("use_dora").and_then(|x| x.as_bool()).unwrap_or(false) {
            return Err("adapter_config.json: DoRA is not supported".into());
        }
        let rslora = v.get("use_rslora").and_then(|x| x.as_bool()).unwrap_or(false);
        let r = v.get("r").and_then(|x| x.as_usize()).ok_or("adapter_config.json: missing r")?;
        let alpha = v.get("lora_alpha").and_then(|x| x.as_f64()).ok_or("adapter_config.json: missing lora_alpha")? as f32;
        let f = StFile::open(&dir.join("adapter_model.safetensors"))?;
        let has = |pat: &dyn Fn(&str) -> bool| f.tensors.keys().any(|k| pat(k));
        let targets = LoraTargets {
            q: has(&|k| k.contains(".self_attn.q_proj.")),
            k: has(&|k| k.contains(".self_attn.k_proj.")),
            v: has(&|k| k.contains(".self_attn.v_proj.")),
            o: has(&|k| k.contains(".self_attn.o_proj.")),
            dense_mlp: has(&|k| !k.contains(".experts.") && (k.contains(".mlp.gate_proj.") || k.contains(".mlp.up_proj.") || k.contains(".mlp.down_proj."))),
            experts: has(&|k| k.contains(".mlp.experts.")),
        };
        let mut set = LoraSet::zeros(model, LoraConfig { r, alpha, targets, rslora });
        let mut err = None;
        let mut used = 0usize;
        set.for_each_mut(|n, a| {
            for (ab, buf) in [("A", &mut a.a), ("B", &mut a.b)] {
                let name = format!("base_model.model.{n}.lora_{ab}.weight");
                match f.read_f32(&name) {
                    Ok(d) if d.len() == buf.len() => {
                        *buf = d;
                        used += 1;
                    }
                    Ok(_) => err = Some(format!("PEFT tensor {name}: wrong size")),
                    Err(e) => err = Some(format!("PEFT import: {e} (partial targets are not supported)")),
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        if used != f.tensors.len() {
            return Err(format!("PEFT file has {} tensors, only {used} were recognized", f.tensors.len()));
        }
        Ok(set)
    }
}

/// AdamW state for LoRA parameters (CPU reference optimizer).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdamW {
    pub m: LoraSet,
    pub v: LoraSet,
    pub step: u64,
}

impl LoraAdamW {
    pub fn new(params: &LoraSet) -> Self {
        Self { m: params.zeros_like(), v: params.zeros_like(), step: 0 }
    }

    /// One AdamW step (decoupled weight decay), bias-corrected.
    pub fn step(&mut self, params: &mut LoraSet, grads: &LoraSet, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) {
        self.step += 1;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);
        let mut gl = Vec::new();
        grads.for_each(|_, g| gl.push((g.a.clone(), g.b.clone())));
        let mut ml = Vec::new();
        self.m.for_each_mut(|_, m| ml.push(m as *mut LoraAdapter));
        let mut vl = Vec::new();
        self.v.for_each_mut(|_, v| vl.push(v as *mut LoraAdapter));
        let mut i = 0;
        params.for_each_mut(|_, p| {
            // SAFETY: m and v are distinct sets owned by self; pointers are valid during this call.
            let (m, v) = unsafe { (&mut *ml[i], &mut *vl[i]) };
            let (ga, gb) = &gl[i];
            for (w, g, m, v) in [(&mut p.a, ga, &mut m.a, &mut v.a), (&mut p.b, gb, &mut m.b, &mut v.b)] {
                for j in 0..w.len() {
                    m[j] = beta1 * m[j] + (1.0 - beta1) * g[j];
                    v[j] = beta2 * v[j] + (1.0 - beta2) * g[j] * g[j];
                    let upd = (m[j] / bc1) / ((v[j] / bc2).sqrt() + eps);
                    w[j] -= lr * (upd + weight_decay * w[j]);
                }
            }
            i += 1;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rslora_scale_and_save_peft_roundtrip() {
        let cfg = Qwen3MoeConfig::from_json_str(&crate::fixture::tiny_config_json(0)).unwrap();
        let lc_std = LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: false };
        let lc_rs = LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: true };
        assert!((lc_std.scale() - 2.0).abs() < 1e-6);
        assert!((lc_rs.scale() - 8.0).abs() < 1e-6, "rsLoRA scale should be alpha/sqrt(r)=32/4=8");

        let mut set = LoraSet::new(&cfg, lc_rs, 42);
        set.for_each_mut(|_, a| {
            for (i, v) in a.b.iter_mut().enumerate() {
                *v = ((i % 5) as f32 - 2.0) * 0.05;
            }
        });
        let dir = std::env::temp_dir().join(format!("hsf_rslora_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let hsf_path = dir.join("adapter.safetensors");
        set.save(&hsf_path, None).unwrap();
        let (loaded, _) = LoraSet::load(&hsf_path, &cfg).unwrap();
        assert!(loaded.config.rslora);
        assert_eq!(loaded.flatten(), set.flatten());

        let peft_dir = dir.join("peft");
        set.export_peft(&peft_dir, "tiny-base").unwrap();
        let peft_cfg = std::fs::read_to_string(peft_dir.join("adapter_config.json")).unwrap();
        assert!(peft_cfg.contains("\"use_rslora\": true"), "adapter_config.json:\n{peft_cfg}");
        let imported = LoraSet::import_peft(&peft_dir, &cfg).unwrap();
        assert!(imported.config.rslora);
        assert_eq!(imported.flatten(), set.flatten());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rslora_scale_and_save_peft_roundtrip() {
        let cfg = Qwen3MoeConfig::from_json_str(&crate::fixture::tiny_config_json(0)).unwrap();
        let lc_std = LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: false };
        let lc_rs = LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: true };
        assert!((lc_std.scale() - 2.0).abs() < 1e-6);
        assert!((lc_rs.scale() - 8.0).abs() < 1e-6, "rsLoRA scale should be alpha/sqrt(r)=32/4=8");

        let mut set = LoraSet::new(&cfg, lc_rs, 42);
        set.for_each_mut(|_, a| {
            for (i, v) in a.b.iter_mut().enumerate() {
                *v = ((i % 5) as f32 - 2.0) * 0.05;
            }
        });
        let dir = std::env::temp_dir().join(format!("hsf_rslora_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let hsf_path = dir.join("adapter.safetensors");
        set.save(&hsf_path, None).unwrap();
        let (loaded, _) = LoraSet::load(&hsf_path, &cfg).unwrap();
        assert!(loaded.config.rslora);
        assert_eq!(loaded.flatten(), set.flatten());

        let peft_dir = dir.join("peft");
        set.export_peft(&peft_dir, "tiny-base").unwrap();
        let peft_cfg = std::fs::read_to_string(peft_dir.join("adapter_config.json")).unwrap();
        assert!(peft_cfg.contains("\"use_rslora\": true"), "adapter_config.json:\n{peft_cfg}");
        let imported = LoraSet::import_peft(&peft_dir, &cfg).unwrap();
        assert!(imported.config.rslora);
        assert_eq!(imported.flatten(), set.flatten());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
