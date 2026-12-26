//! Model loading (any `gpu::Backend`) and the inference helpers shared by the `helium moe` commands.

use super::chat::{model_aux_dir, stop_ids, ChatTemplate, MoeTokenizer};
use super::Args;
use helium_core::SamplerConfig;
use helium_moe::gpu::{speculative_generate, Backend, GenOptions, GenOut, GpuOptions, GpuQwen3Moe, HsfqFeed, Input, SpeculativeConfig, SpeculativeStats, WeightFeed};
use helium_moe::{LinearFormat, LoraAdamW, LoraConfig, LoraSet, LoraTargets, Qwen3MoeConfig, Qwen3MoeWeights};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Options common to every model-loading command.
#[derive(Clone, Debug)]
pub struct ModelOpts {
    pub backend: String,
    pub devices: Vec<usize>,
    pub split: Option<Vec<usize>>,
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub lora: LoraConfig,
    pub adapter: Option<PathBuf>,
    pub quant: LinearFormat,
    pub seed: u64,
    pub lm_chunk: usize,
    pub micro_batches: usize,
    pub gen_opts: GenOptions,
    pub draft_model: Option<PathBuf>,
    pub draft_devices: Option<Vec<usize>>,
    pub draft_split: Option<Vec<usize>>,
    pub spec_k: usize,
}

impl ModelOpts {
    pub fn parse(a: &Args) -> Result<Self, String> {
        let model = PathBuf::from(a.get("--model").ok_or("missing --model <hf_dir|model.hsfq>")?);
        let tokenizer = match a.get("--tokenizer") {
            Some(t) => PathBuf::from(t),
            None => {
                let d = model_aux_dir(&model);
                if d.join("tokenizer.json").is_file() || d.join("tiktoken.model").is_file() {
                    d
                } else {
                    return Err(format!("no tokenizer.json or tiktoken.model next to {}; pass --tokenizer <tokenizer.json|tiktoken.model|dir>", model.display()));
                }
            }
        };
        let r: usize = a.num("--lora-r", 16)?;
        let alpha: f32 = a.num("--lora-alpha", 2.0 * r as f32)?;
        let targets = LoraTargets::from_list(&a.get("--lora-targets").unwrap_or_else(|| "q,k,v,o".into()))?;
        let rslora = a.has("--rslora");
        let default_backend = if cfg!(feature = "cuda") { "cuda" } else { "cpu" };
        let kv_f32 = a.has("--kv-f32");
        let kv_fp8 = a.has("--kv-fp8");
        if kv_f32 && kv_fp8 {
            return Err("cannot pass both --kv-f32 and --kv-fp8".into());
        }
        let gen_opts = GenOptions { page_size: a.num("--kv-page", 16)?, kv_f32, kv_fp8, ..GenOptions::default() };
        let quant = match a.get("--quant") {
            Some(q) => helium_moe::WeightQuantFormat::parse(&q)?.to_linear_format(),
            None => LinearFormat::Nf4,
        };
        let raw_backend = a.get("--backend").unwrap_or_else(|| default_backend.into());
        let backend = match raw_backend.as_str() {
            "rocm" | "hip" | "amd" => "cuda".to_string(),
            _ => raw_backend,
        };
        Ok(Self {
            backend,
            devices: a.list("--devices")?.unwrap_or_else(|| vec![0]),
            split: a.list("--split")?,
            model,
            tokenizer,
            lora: LoraConfig { r, alpha, targets, rslora },
            adapter: a.get("--adapter").map(PathBuf::from),
            quant,
            seed: a.num("--seed", 1234)?,
            lm_chunk: a.num("--lm-chunk", 0)?,
            micro_batches: a.num("--micro-batches", 1)?,
            gen_opts,
            draft_model: a.get("--draft-model").map(PathBuf::from),
            draft_devices: a.list("--draft-devices")?,
            draft_split: a.list("--draft-split")?,
            spec_k: a.num("--spec-k", 4)?,
        })
    }

    /// Model config without loading weights.
    pub fn config(&self) -> Result<Qwen3MoeConfig, String> {
        model_config(&self.model)
    }

    pub fn base_model_name(&self) -> String {
        let d = model_aux_dir(&self.model);
        d.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| self.model.display().to_string())
    }
}

/// Config of an HF dir, a `config.json`, an `.hsfq`, or the built-in `30b` / `235b` presets.
pub fn model_config(p: &Path) -> Result<Qwen3MoeConfig, String> {
    match p.to_str() {
        Some("30b") | Some("30b-a3b") => return Qwen3MoeConfig::from_json_str(&helium_moe::gpu::plan::qwen3_30b_a3b_config_json()),
        Some("235b") | Some("235b-a22b") => return Qwen3MoeConfig::from_json_str(&helium_moe::gpu::plan::qwen3_235b_a22b_config_json()),
        _ => {}
    }
    if p.is_dir() {
        Qwen3MoeConfig::from_file(&p.join("config.json"))
    } else if p.extension().and_then(|e| e.to_str()) == Some("json") {
        Qwen3MoeConfig::from_file(p)
    } else {
        Ok(HsfqFeed::open(p)?.config().clone())
    }
}

/// Loaded model + tokenizer + template.
pub struct Engine<B: Backend> {
    pub model: GpuQwen3Moe<B>,
    pub draft: Option<GpuQwen3Moe<B>>,
    pub spec_k: usize,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub cfg: Qwen3MoeConfig,
    pub max_batch: usize,
    pub max_seq: usize,
    pub pad_id: u32,
}

/// Initial adapters: `--adapter` (Helium file with optimizer state, or a PEFT dir) or fresh.
pub fn initial_lora(o: &ModelOpts, cfg: &Qwen3MoeConfig) -> Result<(LoraSet, Option<LoraAdamW>), String> {
    match &o.adapter {
        Some(p) if p.is_dir() => {
            let set = LoraSet::import_peft(p, cfg)?;
            println!("[moe] adapter: PEFT {} (r={}, alpha={}, targets={})", p.display(), set.config.r, set.config.alpha, set.config.targets.to_list());
            Ok((set, None))
        }
        Some(p) => {
            let (set, adam) = LoraSet::load(p, cfg)?;
            println!(
                "[moe] adapter: {} (r={}, alpha={}, targets={}, adam_step={})",
                p.display(),
                set.config.r,
                set.config.alpha,
                set.config.targets.to_list(),
                adam.as_ref().map_or(0, |a| a.step)
            );
            Ok((set, adam))
        }
        None => Ok((LoraSet::new(cfg, o.lora.clone(), o.seed), None)),
    }
}

impl<B: Backend> Engine<B> {
    /// Load the model onto `be` with buffers for `max_batch x max_seq` training/scoring tokens.
    pub fn load(be: B, o: &ModelOpts, max_batch: usize, max_seq: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let tok = MoeTokenizer::load(&o.tokenizer)?;
        let aux = model_aux_dir(&o.model);
        let tdir = if o.tokenizer.is_dir() { o.tokenizer.clone() } else { o.tokenizer.parent().map(|p| p.to_path_buf()).unwrap_or(aux.clone()) };
        let tmpl = ChatTemplate::from_dir(&tdir).or_else(|_| ChatTemplate::from_dir(&aux))?;
        let cfg = o.config()?;
        if tok.vocab_size() > cfg.vocab_size {
            return Err(format!("tokenizer has {} tokens but the model vocab is {}", tok.vocab_size(), cfg.vocab_size));
        }
        let (lora, adam) = initial_lora(o, &cfg)?;
        let mut opts = GpuOptions::new(o.devices.clone(), max_batch.max(1), max_seq.max(2));
        opts.split = o.split.clone();
        opts.lm_chunk = o.lm_chunk;
        opts.micro_batches = o.micro_batches.max(1);
        let mut model = if o.model.is_dir() {
            let w = Qwen3MoeWeights::load_hf_dir(&o.model, o.quant)?;
            GpuQwen3Moe::with_backend(be, &w, &lora, &opts)?
        } else {
            let mut feed = HsfqFeed::open(&o.model)?;
            GpuQwen3Moe::with_feed(be, &mut feed, &lora, &opts)?
        };
        if let Some(a) = adam {
            model.set_adam_state(&a)?;
        }
        model.set_gen_options(o.gen_opts)?;
        let stops = stop_ids(&tok, Some(&aux), &cfg.eos_token_ids);
        let pad_id = tok.token_id("<|endoftext|>").or_else(|| stops.first().copied()).unwrap_or(0) as u32;
        let parts: Vec<String> = model.partitions().iter().map(|(d, r)| format!("dev{d}:{}..{}", r.start, r.end)).collect();
        println!(
            "[moe] loaded {} ({} layers, {} experts top-{}, vocab {}) on {} [{}] in {:.1}s | template: {:?} ({}) | stops {:?}",
            o.model.display(),
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.vocab_size,
            o.backend,
            parts.join(", "),
            t0.elapsed().as_secs_f64(),
            tmpl.mode,
            tmpl.source,
            stops
        );
        let mr = model.memory_report();
        if !mr.is_empty() && o.backend != "cpu" {
            print!("{mr}");
        }
        Ok(Self { model, draft: None, spec_k: o.spec_k, tok, tmpl, stops, cfg, max_batch: max_batch.max(1), max_seq: max_seq.max(2), pad_id })
    }

    /// Load an optional draft model (`--draft-model`) for lossless speculative decoding.
    pub fn load_draft(&mut self, be: B, o: &ModelOpts, max_batch: usize, max_seq: usize) -> Result<(), String> {
        let Some(draft_path) = &o.draft_model else {
            return Ok(());
        };
        let t0 = Instant::now();
        let dcfg = model_config(draft_path)?;
        if dcfg.vocab_size != self.cfg.vocab_size {
            return Err(format!("draft model vocab ({}) != target model vocab ({})", dcfg.vocab_size, self.cfg.vocab_size));
        }
        let empty_targets = LoraTargets { q: false, k: false, v: false, o: false, dense_mlp: false, experts: false };
        let dlora = LoraSet::new(&dcfg, LoraConfig { r: 1, alpha: 1.0, targets: empty_targets, rslora: false }, o.seed);
        let d_devs = o.draft_devices.clone().unwrap_or_else(|| vec![0]);
        let mut opts = GpuOptions::new(d_devs, max_batch.max(1), max_seq.max(2));
        opts.split = o.draft_split.clone();
        opts.lm_chunk = o.lm_chunk;
        opts.micro_batches = 1;
        let mut dmodel = if draft_path.is_dir() {
            let w = Qwen3MoeWeights::load_hf_dir(draft_path, o.quant)?;
            GpuQwen3Moe::with_backend(be, &w, &dlora, &opts)?
        } else {
            let mut feed = HsfqFeed::open(draft_path)?;
            GpuQwen3Moe::with_feed(be, &mut feed, &dlora, &opts)?
        };
        dmodel.set_lora_enabled(false);
        dmodel.set_gen_options(o.gen_opts)?;
        let parts: Vec<String> = dmodel.partitions().iter().map(|(d, r)| format!("dev{d}:{}..{}", r.start, r.end)).collect();
        println!(
            "[moe] loaded draft {} ({} layers, {} experts top-{}, vocab {}) on {} [{}] in {:.1}s | spec-k {}",
            draft_path.display(),
            dcfg.num_hidden_layers,
            dcfg.num_experts,
            dcfg.num_experts_per_tok,
            dcfg.vocab_size,
            o.backend,
            parts.join(", "),
            t0.elapsed().as_secs_f64(),
            o.spec_k
        );
        self.draft = Some(dmodel);
        self.spec_k = o.spec_k;
        Ok(())
    }

    /// Speculative decoding using the loaded draft model (`--draft-model`).
    pub fn generate_speculative(&mut self, prompt: &[i32], max_new: usize, sampler: &SamplerConfig, seed: u64) -> Result<(GenOut, SpeculativeStats), String> {
        let draft = self.draft.as_mut().ok_or("no draft model loaded")?;
        if prompt.len() + max_new > self.cfg.max_position_embeddings {
            eprintln!("[moe] warning: prompt ({}) + max_new ({max_new}) exceeds max_position_embeddings {}", prompt.len(), self.cfg.max_position_embeddings);
        }
        let prompt_u32: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
        let stop_u32: Vec<u32> = self.stops.iter().filter(|&&t| t >= 0).map(|&t| t as u32).collect();
        let cfg = SpeculativeConfig {
            draft_k: self.spec_k,
            max_new,
            temperature: sampler.temperature,
            top_p: sampler.top_p,
            seed,
            stop_tokens: stop_u32,
        };
        let (toks_u32, stats) = speculative_generate(&mut self.model, draft, &prompt_u32, &cfg)?;
        let tokens: Vec<i32> = toks_u32.into_iter().map(|t| t as i32).collect();
        let finished = tokens.last().is_some_and(|t| self.stops.contains(t));
        Ok((GenOut { tokens, logprobs: Vec::new(), finished }, stats))
    }

    /// Batched generation (one call; the runtime sizes its KV cache per request).
    pub fn generate(&mut self, prompts: &[Vec<i32>], max_new: usize, sampler: &SamplerConfig, seed: u64) -> Result<Vec<GenOut>, String> {
        let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
        if longest + max_new > self.cfg.max_position_embeddings {
            eprintln!("[moe] warning: prompt ({longest}) + max_new ({max_new}) exceeds max_position_embeddings {}", self.cfg.max_position_embeddings);
        }
        let stops = self.stops.clone();
        self.model.generate_batch(prompts, max_new, sampler, seed, &stops)
    }

    /// `n` samples of one prompt (shared prefill).
    pub fn generate_n(&mut self, prompt: &[i32], n: usize, max_new: usize, sampler: &SamplerConfig, seed: u64) -> Result<Vec<GenOut>, String> {
        let stops = self.stops.clone();
        self.model.generate_n(prompt, n, max_new, sampler, seed, &stops)
    }

    /// Decode generated tokens for display (trailing stop token removed).
    pub fn decode_completion(&self, toks: &[i32]) -> String {
        let end = if toks.last().is_some_and(|t| self.stops.contains(t)) { toks.len() - 1 } else { toks.len() };
        self.tok.decode(&toks[..end])
    }

    /// Per-token target log-probs of a padded batch (no gradients).
    pub fn logprobs(&mut self, tokens: &[u32], targets: &[i32], rows: usize, seq: usize) -> Result<Vec<f32>, String> {
        self.model.forward_logprobs(Input::Tokens(tokens), targets, rows, seq)
    }

    /// Per-token target log-probs with optional cross-document attention mask (`doc_ids`).
    pub fn logprobs_with_doc_ids(
        &mut self, tokens: &[u32], targets: &[i32], doc_ids: Option<&[i32]>, rows: usize, seq: usize,
    ) -> Result<Vec<f32>, String> {
        self.model.forward_logprobs_with_doc_ids(Input::Tokens(tokens), targets, doc_ids, rows, seq)
    }

    /// Perplexity of a token stream over non-overlapping windows of `ctx` tokens (at most `max_windows`,
    /// 0 = all), `batch` windows per forward. Returns `(nll_sum, count, windows)`.
    pub fn stream_nll(&mut self, ids: &[i32], ctx: usize, max_windows: usize, batch: usize) -> Result<(f64, usize, usize), String> {
        let ctx = ctx.min(self.max_seq).max(2);
        let mut windows: Vec<&[i32]> = ids.chunks(ctx + 1).filter(|w| w.len() >= 2).collect();
        if max_windows > 0 {
            windows.truncate(max_windows);
        }
        let (mut nll, mut count) = (0.0f64, 0usize);
        for group in windows.chunks(batch.clamp(1, self.max_batch)) {
            let rows: Vec<(Vec<u32>, Vec<i32>)> = group
                .iter()
                .map(|w| (w[..w.len() - 1].iter().map(|&x| x as u32).collect(), w[1..].to_vec()))
                .collect();
            let b = super::data::pad_rows(&rows, self.pad_id, None);
            let lp = self.logprobs(&b.tokens, &b.targets, b.rows, b.seq)?;
            for (l, t) in lp.iter().zip(&b.targets) {
                if *t != -100 {
                    nll -= *l as f64;
                    count += 1;
                }
            }
        }
        Ok((nll, count, windows.len()))
    }
}
