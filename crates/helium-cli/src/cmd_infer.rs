//! Inference, agent, chat, serving, evaluation, inspection, export, and benchmark commands.

use crate::args::{get_arg, has_flag, load_model_from_args, load_tokenizer_from_args, parse_quantize_arg};
use crate::bench;
use helium_agent::{
    generate_text, run_agent, run_agent_remote, run_agent_repl, run_repl, AgentConfig,
    ApprovalMode, McpServerConfig, RemoteAgentConfig, DEFAULT_AUTO_COMPACT_CHARS,
};
use helium_core::gguf::{export_gguf, GgufQuant, GgufTokenizer};
use helium_core::safetensors::save_hf_dir;
use helium_core::{ModelConfig, RagIndex, SamplerConfig, Transformer};
use helium_kernels::backend_name;
use helium_serve::{serve, ServeState};
use helium_tokenizer::Tokenizer;
use helium_train::{collect_corpus_text, MmapTokenDataset, TokenDataset};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

pub fn cmd_export_hf(args: &[String]) -> Result<(), String> {
    let out_dir = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <hf_dir>")?);
    let use_bf16 = get_arg(args, "--dtype").as_deref() != Some("fp32");
    let (model, step) = load_model_from_args(args)?;
    save_hf_dir(&out_dir, &model, use_bf16)?;
    println!(
        "[Helium Export-HF] exported {} params (step={}, dtype={}) -> {}",
        model.config.param_count(),
        step,
        if use_bf16 { "bf16" } else { "fp32" },
        out_dir.display()
    );
    Ok(())
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xa1u8..=0xacu8);
    bs.extend(0xaeu8..=0xffu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).unwrap_or(' ');
    }
    table
}

fn tokenizer_to_gguf(tok: &Tokenizer, model_vocab_size: usize) -> GgufTokenizer {
    match tok {
        Tokenizer::Helium(bpe) => {
            let b2u = gpt2_byte_to_unicode();
            let target_vocab = bpe.vocab_size().max(model_vocab_size);
            let mut tokens = Vec::with_capacity(target_vocab);
            let mut token_types = Vec::with_capacity(target_vocab);

            for &s in &helium_tokenizer::SPECIAL_TOKENS {
                tokens.push(s.to_string());
                token_types.push(3i32); // control
            }
            for b in 0u8..=255u8 {
                tokens.push(b2u[b as usize].to_string());
                token_types.push(1i32); // normal
            }

            let mut merges = Vec::with_capacity(bpe.merges.len());
            for &(l, r, new_id) in &bpe.merges {
                let li = l as usize;
                let ri = r as usize;
                let ni = new_id as usize;
                let merged = if li < tokens.len() && ri < tokens.len() {
                    let m = format!("{} {}", tokens[li], tokens[ri]);
                    merges.push(m);
                    format!("{}{}", tokens[li], tokens[ri])
                } else {
                    format!("<|tok_{ni}|>")
                };
                if ni >= tokens.len() {
                    tokens.resize(ni + 1, String::new());
                    token_types.resize(ni + 1, 1i32);
                }
                tokens[ni] = merged;
                token_types[ni] = 1i32;
            }

            while tokens.len() < target_vocab {
                let id = tokens.len();
                tokens.push(format!("<|extra_{id}|>"));
                token_types.push(3i32);
            }

            GgufTokenizer {
                model: "gpt2".into(),
                tokens,
                scores: Vec::new(),
                token_types,
                merges,
                bos_token_id: helium_tokenizer::BOS_ID as u32,
                eos_token_id: helium_tokenizer::EOS_ID as u32,
            }
        }
        Tokenizer::TikToken(tt) => {
            let b2u = gpt2_byte_to_unicode();
            let target_vocab = tt.vocab_size().max(model_vocab_size);
            let mut tokens = vec![String::new(); target_vocab];
            let mut token_types = vec![1i32; target_vocab];
            for (i, bytes) in tt.vocab.iter().enumerate() {
                if i < target_vocab && !bytes.is_empty() {
                    tokens[i] = bytes.iter().map(|&b| b2u[b as usize]).collect();
                }
            }
            for (s, id) in &tt.added_tokens {
                if *id >= 0 && (*id as usize) < target_vocab {
                    tokens[*id as usize] = s.clone();
                    token_types[*id as usize] = 3i32;
                }
            }
            for i in 0..target_vocab {
                if tokens[i].is_empty() {
                    tokens[i] = format!("<|extra_{i}|>");
                    token_types[i] = 3i32;
                }
            }
            GgufTokenizer {
                model: "gpt2".into(),
                tokens,
                scores: Vec::new(),
                token_types,
                merges: Vec::new(),
                bos_token_id: tt.bos_id.max(0) as u32,
                eos_token_id: tt.eos_id.max(0) as u32,
            }
        }
        Tokenizer::Hf(hf) => {
            let target_vocab = hf.vocab_size().max(model_vocab_size);
            let mut tokens = vec![String::new(); target_vocab];
            let mut token_types = vec![1i32; target_vocab];

            for (s, &id) in &hf.token_to_id {
                if id >= 0 && (id as usize) < target_vocab {
                    tokens[id as usize] = s.clone();
                }
            }
            for (s, id) in &hf.added_tokens {
                if *id >= 0 && (*id as usize) < target_vocab {
                    tokens[*id as usize] = s.clone();
                    token_types[*id as usize] = 3i32;
                }
            }
            for i in 0..target_vocab {
                if tokens[i].is_empty() {
                    if i < hf.vocab.len() && !hf.vocab[i].is_empty() {
                        tokens[i] = hf.vocab[i]
                            .iter()
                            .map(|&b| hf.byte_to_unicode[b as usize])
                            .collect();
                    } else {
                        tokens[i] = format!("<|extra_{i}|>");
                        token_types[i] = 3i32;
                    }
                }
            }

            let mut ranked: Vec<(usize, u32, u32)> = hf
                .merge_ranks
                .iter()
                .map(|(&(l, r), &(rank, _))| (rank, l, r))
                .collect();
            ranked.sort_unstable_by_key(|&(rank, _, _)| rank);
            let merges: Vec<String> = ranked
                .into_iter()
                .filter_map(|(_, l, r)| {
                    let (li, ri) = (l as usize, r as usize);
                    if li < tokens.len() && ri < tokens.len() {
                        Some(format!("{} {}", tokens[li], tokens[ri]))
                    } else {
                        None
                    }
                })
                .collect();

            GgufTokenizer {
                model: if hf.is_metaspace { "llama".into() } else { "gpt2".into() },
                tokens,
                scores: Vec::new(),
                token_types,
                merges,
                bos_token_id: hf.bos_id.max(0) as u32,
                eos_token_id: hf.eos_id.max(0) as u32,
            }
        }
    }
}

/// Merge a `helium moe` LoRA/QLoRA adapter (`adapter.safetensors`, `format=helium-moe-lora`) or a
/// HuggingFace PEFT directory (`adapter_config.json` + `adapter_model.safetensors`, supporting
/// `use_rslora`) into a dense model's FP32 weights in place:
/// `W[out, in] += scale * B[out, r] @ A[r, in]`. Returns `(r, alpha, merged_module_count)`.
pub(crate) fn merge_moe_lora_adapter(
    model: &mut Transformer,
    adapter_path: &std::path::Path,
) -> Result<(usize, f32, usize), String> {
    let peft_dir = if adapter_path.is_dir() {
        Some(adapter_path.to_path_buf())
    } else if adapter_path.file_name().and_then(|n| n.to_str()) == Some("adapter_model.safetensors")
        && adapter_path.parent().is_some_and(|p| p.join("adapter_config.json").is_file())
    {
        adapter_path.parent().map(|p| p.to_path_buf())
    } else {
        None
    };

    let (f, r, alpha, rslora, is_peft) = if let Some(dir) = peft_dir {
        let cfg_path = dir.join("adapter_config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
        let j = helium_core::json::parse_json(&cfg_text)?;
        let r = j.get("r").and_then(|v| v.as_usize()).ok_or("adapter_config.json: missing r")?;
        let alpha = j
            .get("lora_alpha")
            .and_then(|v| v.as_f64())
            .ok_or("adapter_config.json: missing lora_alpha")? as f32;
        let rslora = j.get("use_rslora").and_then(|v| v.as_bool()).unwrap_or(false);
        let st_path = dir.join("adapter_model.safetensors");
        let f = helium_moe::st::StFile::open(&st_path)?;
        (f, r, alpha, rslora, true)
    } else {
        let f = helium_moe::st::StFile::open(adapter_path)?;
        if f.metadata.get("format").map(String::as_str) != Some("helium-moe-lora") {
            return Err(format!("{}: not a helium-moe-lora adapter or PEFT directory", adapter_path.display()));
        }
        let r: usize = f.metadata.get("r").and_then(|s| s.parse().ok()).ok_or("adapter: missing r")?;
        let alpha: f32 = f.metadata.get("alpha").and_then(|s| s.parse().ok()).ok_or("adapter: missing alpha")?;
        let rslora = f.metadata.get("rslora").map(|s| s == "true").unwrap_or(false);
        (f, r, alpha, rslora, false)
    };
    let scale = if rslora { alpha / (r.max(1) as f32).sqrt() } else { alpha / r.max(1) as f32 };
    let mut merged = 0usize;
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let targets: [(&str, &mut helium_core::Tensor); 7] = [
            ("self_attn.q_proj", &mut layer.wq),
            ("self_attn.k_proj", &mut layer.wk),
            ("self_attn.v_proj", &mut layer.wv),
            ("self_attn.o_proj", &mut layer.wo),
            ("mlp.gate_proj", &mut layer.w_gate),
            ("mlp.up_proj", &mut layer.w_up),
            ("mlp.down_proj", &mut layer.w_down),
        ];
        for (suffix, w) in targets {
            let base = format!("model.layers.{i}.{suffix}");
            let (a_name, b_name) = if is_peft {
                let peft_a = format!("base_model.model.{base}.lora_A.weight");
                let peft_b = format!("base_model.model.{base}.lora_B.weight");
                if f.tensors.contains_key(&peft_a) && f.tensors.contains_key(&peft_b) {
                    (peft_a, peft_b)
                } else {
                    (format!("{base}.lora_A.weight"), format!("{base}.lora_B.weight"))
                }
            } else {
                (format!("{base}.lora_A"), format!("{base}.lora_B"))
            };
            if !f.tensors.contains_key(&a_name) || !f.tensors.contains_key(&b_name) {
                continue;
            }
            let a = f.read_f32(&a_name)?;
            let b = f.read_f32(&b_name)?;
            let (out_dim, in_dim) = (w.shape[0], w.shape[1]);
            if a.len() != r * in_dim || b.len() != out_dim * r {
                return Err(format!(
                    "LoRA shape mismatch on {base}: A has {} (want {}), B has {} (want {})",
                    a.len(),
                    r * in_dim,
                    b.len(),
                    out_dim * r
                ));
            }
            for o in 0..out_dim {
                let w_row = &mut w.data[o * in_dim..(o + 1) * in_dim];
                for k in 0..r {
                    let s = scale * b[o * r + k];
                    if s != 0.0 {
                        let a_row = &a[k * in_dim..(k + 1) * in_dim];
                        for (wv, av) in w_row.iter_mut().zip(a_row) {
                            *wv += s * av;
                        }
                    }
                }
            }
            merged += 1;
        }
    }
    if merged == 0 {
        return Err(format!("no matching LoRA tensors in {}", adapter_path.display()));
    }
    Ok((r, alpha, merged))
}

/// Replace every decoder linear (`q/k/v/o`, `gate/up/down`) with its NF4 quantize -> dequantize round trip,
/// so the base weights a LoRA adapter is merged into are exactly the frozen NF4 weights it was trained
/// against (`helium moe sft` on an NF4 `.hsfq`). Linears whose `in_dim` is not a multiple of 64 are left
/// untouched (they were stored un-quantized during training too). Returns the number of linears converted.
pub(crate) fn nf4_roundtrip_base(model: &mut Transformer) -> Result<usize, String> {
    let mut n = 0usize;
    for layer in model.layers.iter_mut() {
        for w in [
            &mut layer.wq,
            &mut layer.wk,
            &mut layer.wv,
            &mut layer.wo,
            &mut layer.w_gate,
            &mut layer.w_up,
            &mut layer.w_down,
        ] {
            let (out_dim, in_dim) = (w.shape[0], w.shape[1]);
            if in_dim % helium_moe::NF4_BLOCK != 0 {
                continue;
            }
            let q = helium_moe::Nf4Tensor::quantize(&w.data, out_dim, in_dim)?;
            w.data = q.dequantize();
            n += 1;
        }
    }
    Ok(n)
}

/// Round-trip all block-32-aligned dense linears through Blackwell OCP MXFP4 (`E2M1` + `E8M0`)
/// so a merged LoRA adapter matches the exact frozen MXFP4 weights trained against in `helium moe sft`.
pub(crate) fn mxfp4_roundtrip_base(model: &mut Transformer) -> Result<usize, String> {
    let mut n = 0usize;
    for layer in model.layers.iter_mut() {
        for w in [
            &mut layer.wq,
            &mut layer.wk,
            &mut layer.wv,
            &mut layer.wo,
            &mut layer.w_gate,
            &mut layer.w_up,
            &mut layer.w_down,
        ] {
            let (out_dim, in_dim) = (w.shape[0], w.shape[1]);
            if in_dim % helium_moe::MXFP4_BLOCK != 0 {
                continue;
            }
            let q = helium_moe::MxFp4Tensor::quantize(&w.data, out_dim, in_dim)?;
            w.data = q.dequantize();
            n += 1;
        }
    }
    Ok(n)
}

pub fn cmd_export_gguf(args: &[String]) -> Result<(), String> {
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <model.gguf>")?);
    let quant_str = get_arg(args, "--quant").unwrap_or_else(|| "q8_0".into());
    let quant = GgufQuant::from_str_name(&quant_str)?;
    let model_name = get_arg(args, "--name");

    let t0 = Instant::now();
    let (mut model, step) = load_model_from_args(args)?;
    let use_nf4 = has_flag(args, "--nf4-base");
    let use_mxfp4 = has_flag(args, "--mxfp4-base");
    if use_nf4 && use_mxfp4 {
        return Err("cannot pass both --nf4-base and --mxfp4-base".into());
    }
    if use_nf4 {
        let n = nf4_roundtrip_base(&mut model)?;
        println!("[Helium Export-GGUF] NF4 round-trip of {n} base linears (train/serve parity with NF4 QLoRA)");
    } else if use_mxfp4 {
        let n = mxfp4_roundtrip_base(&mut model)?;
        println!("[Helium Export-GGUF] MXFP4 round-trip of {n} base linears (train/serve parity with Blackwell MXFP4 QLoRA)");
    }
    if let Some(p) = get_arg(args, "--peft-adapter") {
        let p = PathBuf::from(p);
        let (r, alpha, n) = merge_moe_lora_adapter(&mut model, &p)?;
        println!("[Helium Export-GGUF] merged LoRA {} (r={r}, alpha={alpha}, {n} modules)", p.display());
    }

    let gguf_tok = if get_arg(args, "--tok").is_some()
        || get_arg(args, "--hf-dir").is_some()
        || get_arg(args, "--gguf").is_some()
    {
        let tok = load_tokenizer_from_args(args)?;
        Some(tokenizer_to_gguf(&tok, model.config.vocab_size))
    } else {
        None
    };

    let report = export_gguf(
        &out_path,
        &model,
        gguf_tok.as_ref(),
        quant,
        model_name.as_deref(),
    )?;
    println!(
        "[Helium Export-GGUF] exported {} params (step={}, quant={}, tensors={}, kv={}, tok_vocab={}) -> {} ({:.2} MB) in {:.2}s",
        model.config.param_count(),
        step,
        quant.as_str(),
        report.tensor_count,
        report.metadata_kv_count,
        gguf_tok.as_ref().map(|t| t.tokens.len()).unwrap_or(0),
        out_path.display(),
        report.total_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f32(),
    );
    Ok(())
}

/// When `--gguf <path>` is passed without an explicit `--quantize` override and the GGUF file
/// contains block-quantized tensors, load it directly into a native [`helium_core::QuantizedTransformer`]
/// without expanding projections to FP32.
fn try_load_native_quantized_gguf(
    args: &[String],
) -> Result<Option<(helium_core::QuantizedTransformer, Option<Tokenizer>)>, String> {
    let Some(gguf_path) = get_arg(args, "--gguf") else {
        return Ok(None);
    };
    if get_arg(args, "--quantize").is_some() {
        return Ok(None);
    }
    let path = PathBuf::from(&gguf_path);
    if !helium_core::gguf::gguf_is_compact(&path)? {
        return Ok(None);
    }
    let (q, gt) = helium_core::QuantizedTransformer::from_gguf(&path)?;
    let tok = if get_arg(args, "--tok").is_some() {
        Some(load_tokenizer_from_args(args)?)
    } else if let Some(gt) = gt {
        Some(crate::args::gguf_tokenizer_to_tokenizer(&gt)?)
    } else {
        None
    };
    Ok(Some((q, tok)))
}

pub fn cmd_serve(args: &[String]) -> Result<(), String> {
    let port: u16 = get_arg(args, "--port")
        .unwrap_or_else(|| "8080".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let model_id = get_arg(args, "--model-id").unwrap_or_else(|| "helium-superfluid".into());
    let quant_scheme = parse_quantize_arg(args)?;
    let rag = match get_arg(args, "--rag") {
        Some(p) => Some(RagIndex::load(&PathBuf::from(p))?),
        None => None,
    };
    let rag_top_k: usize = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let dialect_override = match get_arg(args, "--chat-template") {
        Some(ct) => helium_serve::ModelDialect::from_str(&ct)?,
        None => None,
    };
    helium_serve::set_serve_dialect(dialect_override);
    if let Some(api_key) = get_arg(args, "--api-key") {
        helium_serve::set_serve_api_key(Some(api_key));
    }
    // Opt-in generation-only repetition penalty (applies under greedy decoding too; prompt tokens never
    // penalized). Absent = unchanged decoding. A request's own `repetition_penalty` overrides it.
    let gen_penalty = match get_arg(args, "--repetition-penalty") {
        Some(v) => Some(v.parse::<f32>().map_err(|e| format!("invalid --repetition-penalty '{v}': {e}"))?),
        None => None,
    };
    helium_serve::set_serve_repetition_penalty(gen_penalty);
    let rag_min = match get_arg(args, "--rag-min-score") {
        Some(v) => Some(v.parse::<f32>().map_err(|e| format!("invalid --rag-min-score '{v}': {e}"))?),
        None => None,
    };
    helium_serve::set_serve_rag_min_score(rag_min);

    if let Some(draft_gguf) = get_arg(args, "--draft-gguf") {
        let spec_tokens: usize = get_arg(args, "--spec-tokens")
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let (dq, _) = helium_core::QuantizedTransformer::from_gguf(&PathBuf::from(&draft_gguf))?;
        let d_params = dq.config.param_count();
        let d_model = match dq.format {
            helium_core::quantized::QuantFormat::Q8_0
            | helium_core::quantized::QuantFormat::Q6K
            | helium_core::quantized::QuantFormat::BF16 => helium_serve::ServeModel::Q8(dq),
            helium_core::quantized::QuantFormat::Q4_0
            | helium_core::quantized::QuantFormat::Q4K => helium_serve::ServeModel::Q4(dq),
        };
        println!(
            "[Helium Serve] Speculative decoding enabled (draft={}, K={}, params={})",
            draft_gguf, spec_tokens, d_params
        );
        helium_serve::set_serve_draft_model(Some(d_model), spec_tokens);
    } else {
        helium_serve::set_serve_draft_model(None, 0);
    }

    let (serve_model, tok) = if let Some((q, opt_tok)) = try_load_native_quantized_gguf(args)? {
        let tok = opt_tok.ok_or("GGUF file has no embedded tokenizer; pass --tok <path>")?;
        let sm = match q.format {
            helium_core::quantized::QuantFormat::Q8_0
            | helium_core::quantized::QuantFormat::Q6K
            | helium_core::quantized::QuantFormat::BF16 => helium_serve::ServeModel::Q8(q),
            helium_core::quantized::QuantFormat::Q4_0
            | helium_core::quantized::QuantFormat::Q4K => helium_serve::ServeModel::Q4(q),
        };
        (sm, tok)
    } else {
        let tok = load_tokenizer_from_args(args)?;
        let (model, _) = load_model_from_args(args)?;
        let sm = match quant_scheme {
            Some(helium_core::QuantScheme::Q8_0) => {
                let q = helium_core::QuantizedTransformer::from_transformer(&model);
                drop(model);
                helium_serve::ServeModel::Q8(q)
            }
            Some(helium_core::QuantScheme::Q4_0) => {
                let q = helium_core::QuantizedTransformer::from_transformer_q4(&model);
                drop(model);
                helium_serve::ServeModel::Q4(q)
            }
            None => helium_serve::ServeModel::Fp32(model),
        };
        (sm, tok)
    };
    let addr = format!("127.0.0.1:{port}");
    let mut state = ServeState {
        model: serve_model,
        tok,
        model_id,
        rag,
        rag_top_k,
    };
    if let Some(vw) = get_arg(args, "--vision-weights") {
        let lm_dim = state.model.config().dim;
        let mut vcfg = helium_core::vision::VisionConfig::qwen2_5_vl_tiny();
        vcfg.lm_hidden_size = lm_dim;
        let enc = helium_core::vision::VisionEncoder::load_safetensors(&PathBuf::from(&vw), vcfg)?;
        state = state.with_vision_encoder(enc);
    }
    serve(&addr, state)
}

fn load_cli_vision_encoder(
    args: &[String],
    lm_dim: usize,
) -> Result<helium_core::vision::VisionEncoder, String> {
    if let Some(vw) = get_arg(args, "--vision-weights") {
        let mut vcfg = helium_core::vision::VisionConfig::qwen2_5_vl_tiny();
        vcfg.lm_hidden_size = lm_dim;
        helium_core::vision::VisionEncoder::load_safetensors(&PathBuf::from(&vw), vcfg)
    } else {
        let mut vcfg = helium_core::vision::VisionConfig::tiny_fixture();
        vcfg.lm_hidden_size = lm_dim;
        helium_core::vision::VisionEncoder::new(vcfg, 42)
    }
}

fn generate_with_image<M: helium_core::InferModel>(
    model: &M,
    text_embeds: &[f32],
    prompt_len: usize,
    tok: &Tokenizer,
    image_path: &str,
    vision: &helium_core::vision::VisionEncoder,
    max_tokens: usize,
    sampler: &SamplerConfig,
) -> Result<String, String> {
    use std::io::Write;
    let img_bytes = std::fs::read(image_path).map_err(|e| format!("read image {image_path}: {e}"))?;
    let rgb = helium_core::vision::RgbImage::decode(&img_bytes)?;
    let vis_emb = vision.encode_image(&rgb)?;
    let n_vis = vis_emb.shape[0];
    let dim = model.config().dim;
    // Prepend visual token embeddings before text prompt embeddings.
    let mut hidden = Vec::with_capacity((n_vis + prompt_len) * dim);
    hidden.extend_from_slice(&vis_emb.data);
    hidden.extend_from_slice(text_embeds);
    let mut kv = helium_core::KvCache::new(model.config());
    let total_prefill = n_vis + prompt_len;
    let mut logits = model.forward_infer_embeddings(&hidden, total_prefill, &mut kv)?;
    let mut rng = helium_core::Rng::new(42);
    let mut generated = Vec::new();
    let mut out_text = String::new();
    for _ in 0..max_tokens {
        let next = helium_core::sample_token(&logits, &generated, sampler, &mut rng);
        if next == tok.eos_id() {
            break;
        }
        generated.push(next);
        let piece = tok.decode(&[next]);
        print!("{piece}");
        let _ = std::io::stdout().flush();
        out_text.push_str(&piece);
        logits = model.forward_infer(&[next], &mut kv)?;
    }
    println!();
    Ok(out_text)
}

pub fn cmd_generate(args: &[String]) -> Result<(), String> {
    let raw_prompt = get_arg(args, "--prompt").ok_or("Missing --prompt")?;
    let max_tokens: usize = get_arg(args, "--max-tokens")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.7".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let quant_scheme = parse_quantize_arg(args)?;
    let rag_top_k: usize = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let prompt = if let Some(rag_path) = get_arg(args, "--rag") {
        let idx = RagIndex::load(&PathBuf::from(rag_path))?;
        let ctx = idx.format_context(&raw_prompt, rag_top_k, 1500);
        format!("{ctx}\n{raw_prompt}")
    } else {
        raw_prompt
    };

    let sampler = SamplerConfig {
        temperature: temp,
        ..Default::default()
    };
    let image_path = get_arg(args, "--image");

    if let Some((q, opt_tok)) = try_load_native_quantized_gguf(args)? {
        let tok = opt_tok.ok_or("GGUF file has no embedded tokenizer; pass --tok <path>")?;
        let params = q.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "[Helium Generate] backend={} | quant={} ({:.1} MB, native GGUF) | params={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            params
        );
        print!("{prompt}");
        let t0 = Instant::now();
        let out = if let Some(ref img) = image_path {
            let vision = load_cli_vision_encoder(args, q.config.dim)?;
            let mut pids = tok.encode(&prompt);
            if pids.is_empty() { pids.push(tok.bos_id()); }
            let te = q.embed_tokens(&pids);
            generate_with_image(&q, &te, pids.len(), &tok, img, &vision, max_tokens, &sampler)?
        } else {
            generate_text(&q, &tok, &prompt, max_tokens, &sampler, 42, true)?
        };
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gen_toks = tok.encode(&out).len();
        println!(
            "[Helium Generate] {} tokens in {:.2}s ({:.1} tok/s)",
            gen_toks,
            dt,
            gen_toks as f64 / dt
        );
        return Ok(());
    }

    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let params = model.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Generate] backend={} | quant={} ({:.1} MB) | step={} | params={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            step,
            params
        );
        print!("{prompt}");
        let t0 = Instant::now();
        let out = if let Some(ref img) = image_path {
            let vision = load_cli_vision_encoder(args, q.config.dim)?;
            let mut pids = tok.encode(&prompt);
            if pids.is_empty() { pids.push(tok.bos_id()); }
            let te = q.embed_tokens(&pids);
            generate_with_image(&q, &te, pids.len(), &tok, img, &vision, max_tokens, &sampler)?
        } else {
            generate_text(&q, &tok, &prompt, max_tokens, &sampler, 42, true)?
        };
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gen_toks = tok.encode(&out).len();
        println!(
            "[Helium Generate] {} tokens in {:.2}s ({:.1} tok/s)",
            gen_toks,
            dt,
            gen_toks as f64 / dt
        );
    } else {
        println!(
            "[Helium Generate] backend={} | quant=fp32 | step={} | params={}",
            backend_name(),
            step,
            model.config.param_count()
        );
        print!("{prompt}");
        let t0 = Instant::now();
        let out = if let Some(ref img) = image_path {
            let vision = load_cli_vision_encoder(args, model.config.dim)?;
            let mut pids = tok.encode(&prompt);
            if pids.is_empty() { pids.push(tok.bos_id()); }
            let te = model.embed_tokens(&pids);
            generate_with_image(&model, &te, pids.len(), &tok, img, &vision, max_tokens, &sampler)?
        } else {
            generate_text(&model, &tok, &prompt, max_tokens, &sampler, 42, true)?
        };
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gen_toks = tok.encode(&out).len();
        println!(
            "[Helium Generate] {} tokens in {:.2}s ({:.1} tok/s)",
            gen_toks,
            dt,
            gen_toks as f64 / dt
        );
    }
    Ok(())
}

fn get_all_args(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == flag {
            out.push(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

pub fn cmd_agent(args: &[String]) -> Result<(), String> {
    let prompt = get_arg(args, "--prompt");
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let rag_index = get_arg(args, "--rag").map(PathBuf::from);
    let rag_top_k = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let max_new_tokens: usize = get_arg(args, "--max-tokens")
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let max_turns: usize = get_arg(args, "--max-turns")
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let auto_compact_chars: usize = get_arg(args, "--auto-compact-chars")
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_AUTO_COMPACT_CHARS);
    let session_path = get_arg(args, "--session").map(PathBuf::from);
    let approval_mode = if has_flag(args, "--yes") {
        ApprovalMode::AutoApprove
    } else if has_flag(args, "--approve") {
        ApprovalMode::Prompt
    } else {
        ApprovalMode::AutoApprove
    };
    let stream = !has_flag(args, "--no-stream") || has_flag(args, "--stream");
    let allow_subagents = !has_flag(args, "--no-subagents");
    let mcp_servers: Vec<McpServerConfig> = get_all_args(args, "--mcp-server")
        .into_iter()
        .map(|spec| McpServerConfig::parse(&spec))
        .collect::<Result<Vec<_>, _>>()?;

    let mut cfg = AgentConfig {
        max_new_tokens,
        max_turns,
        workspace: workspace.clone(),
        skills_dir,
        rag_index,
        rag_top_k,
        approval_mode,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;

    if let Some(server_url) = get_arg(args, "--server") {
        let model = get_arg(args, "--model").unwrap_or_else(|| "helium-superfluid".into());
        let api_key = get_arg(args, "--api-key");
        let approve_label = match approval_mode {
            ApprovalMode::Prompt => "prompt",
            ApprovalMode::AutoApprove => "auto",
        };
        let session_label = session_path
            .as_ref()
            .map(|p| format!(" | session={}", p.display()))
            .unwrap_or_default();
        let mcp_label = if mcp_servers.is_empty() {
            String::new()
        } else {
            format!(" | mcp={}", mcp_servers.len())
        };
        let remote_cfg = RemoteAgentConfig {
            server_url: server_url.clone(),
            model: model.clone(),
            api_key,
            stream,
            session_path,
            mcp_servers,
            allow_subagents,
            auto_compact_chars,
            agent: cfg,
            ..Default::default()
        };
        if let Some(prompt) = prompt {
            println!(
                "[Helium Agent] server={} | model={} | temp={} | stream={} | approve={}{}{} | workspace={}",
                server_url,
                model,
                temp,
                stream,
                approve_label,
                session_label,
                mcp_label,
                workspace.display()
            );
            run_agent_remote(&prompt, &remote_cfg)?;
        } else {
            let stdin = std::io::stdin();
            let mut reader = stdin.lock();
            let mut writer = std::io::stdout();
            run_agent_repl(&remote_cfg, &mut reader, &mut writer)?;
        }
        return Ok(());
    }
    let prompt = prompt.ok_or("Missing --prompt")?;
    cfg.mcp_servers = mcp_servers;

    if let Some((q, opt_tok)) = try_load_native_quantized_gguf(args)? {
        let tok = opt_tok.ok_or("GGUF file has no embedded tokenizer; pass --tok <path>")?;
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "[Helium Agent] backend={} | quant={} ({:.1} MB, native GGUF) | temp={} | workspace={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            temp,
            workspace.display()
        );
        run_agent(&q, &tok, &prompt, &cfg)?;
        return Ok(());
    }

    let quant_scheme = parse_quantize_arg(args)?;
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Agent] backend={} | quant={} ({:.1} MB) | step={} | temp={} | workspace={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            step,
            temp,
            workspace.display()
        );
        run_agent(&q, &tok, &prompt, &cfg)?;
    } else {
        println!(
            "[Helium Agent] backend={} | quant=fp32 | step={} | temp={} | workspace={}",
            backend_name(),
            step,
            temp,
            workspace.display()
        );
        run_agent(&model, &tok, &prompt, &cfg)?;
    }
    Ok(())
}

pub fn cmd_chat(args: &[String]) -> Result<(), String> {
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let quant_scheme = parse_quantize_arg(args)?;

    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let rag_index = get_arg(args, "--rag").map(PathBuf::from);
    let rag_top_k = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mut cfg = AgentConfig {
        workspace: workspace.clone(),
        skills_dir,
        rag_index,
        rag_top_k,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;
    if let Some((q, opt_tok)) = try_load_native_quantized_gguf(args)? {
        let tok = opt_tok.ok_or("GGUF file has no embedded tokenizer; pass --tok <path>")?;
        let params = q.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "[Helium Chat REPL] backend={} | quant={} ({:.1} MB, native GGUF) | params={} | workspace={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            params,
            workspace.display()
        );
        run_repl(&q, &tok, &cfg)?;
        return Ok(());
    }
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let params = model.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Chat REPL] backend={} | quant={} ({:.1} MB) | step={} | params={} | workspace={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            step,
            params,
            workspace.display()
        );
        run_repl(&q, &tok, &cfg)?;
    } else {
        println!(
            "[Helium Chat REPL] backend={} | quant=fp32 | step={} | params={} | workspace={}",
            backend_name(),
            step,
            model.config.param_count(),
            workspace.display()
        );
        run_repl(&model, &tok, &cfg)?;
    }
    Ok(())
}

pub fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if let Some((q, _)) = try_load_native_quantized_gguf(args)? {
        let cfg = &q.config;
        let total = cfg.param_count();
        let embed = cfg.vocab_size * cfg.dim;
        let lm_head = if cfg.tie_word_embeddings { 0 } else { embed };
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let per_layer_attn = cfg.dim * q_dim + 2 * cfg.dim * kv_dim + q_dim * cfg.dim;
        let per_layer_mlp = 3 * cfg.dim * cfg.hidden_dim * cfg.n_experts.max(1);
        let per_layer_norm = 2 * cfg.dim;
        let fp32_mb = (total * 4) as f64 / (1024.0 * 1024.0);
        let bf16_mb = (total * 2) as f64 / (1024.0 * 1024.0);
        let native_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);

        println!("=== Helium Superfluid Model Inspection (Native GGUF) ===");
        println!("  quant_format        : {} ({native_mb:.1} MB resident)", q.quant_label());
        println!("  total_params        : {total} ({:.2}M)", total as f64 / 1e6);
        println!(
            "  architecture        : dim={}, hidden_dim={}, layers={}, heads={}/{} (GQA {}x), head_dim={}",
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.n_heads / cfg.n_kv_heads.max(1),
            cfg.head_dim
        );
        println!(
            "  vocab / seq_len     : vocab={}, max_seq_len={}, rope_theta={:.1} (2x={:.1}, 4x={:.1})",
            cfg.vocab_size,
            cfg.max_seq_len,
            cfg.rope_theta,
            cfg.effective_rope_theta(2.0),
            cfg.effective_rope_theta(4.0)
        );
        println!(
            "  features            : act={}, qk_norm={}, qkv_bias={}, tie_emb={}, experts={}/{} top-k",
            cfg.act_fn.as_str(),
            cfg.qk_norm,
            cfg.qkv_bias,
            cfg.tie_word_embeddings,
            cfg.n_experts,
            cfg.n_experts_per_tok
        );
        println!(
            "  param_breakdown     : embed={:.2}M, attn={:.2}M, mlp/moe={:.2}M, norms={:.3}M, lm_head={:.2}M",
            embed as f64 / 1e6,
            (per_layer_attn * cfg.n_layers) as f64 / 1e6,
            (per_layer_mlp * cfg.n_layers) as f64 / 1e6,
            ((per_layer_norm * cfg.n_layers + cfg.dim) as f64) / 1e6,
            lm_head as f64 / 1e6
        );
        println!(
            "  memory_footprint    : native_{}={native_mb:.1} MB | fp32_equiv={fp32_mb:.1} MB | bf16_equiv={bf16_mb:.1} MB",
            q.quant_label()
        );
        return Ok(());
    }

    let (model, step) = load_model_from_args(args)?;
    let cfg = &model.config;
    let total = cfg.param_count();
    let embed = cfg.vocab_size * cfg.dim;
    let lm_head = if cfg.tie_word_embeddings { 0 } else { embed };
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let per_layer_attn = cfg.dim * q_dim + 2 * cfg.dim * kv_dim + q_dim * cfg.dim;
    let per_layer_mlp = 3 * cfg.dim * cfg.hidden_dim * cfg.n_experts.max(1);
    let per_layer_norm = 2 * cfg.dim;
    let fp32_mb = (total * 4) as f64 / (1024.0 * 1024.0);
    let bf16_mb = (total * 2) as f64 / (1024.0 * 1024.0);
    let q8_mb = helium_core::QuantizedTransformer::from_transformer(&model).memory_bytes() as f64
        / (1024.0 * 1024.0);
    let q4_mb = helium_core::QuantizedTransformer::from_transformer_q4(&model).memory_bytes() as f64
        / (1024.0 * 1024.0);

    println!("=== Helium Superfluid Model Inspection ===");
    println!("  step                : {step}");
    println!("  total_params        : {total} ({:.2}M)", total as f64 / 1e6);
    println!(
        "  architecture        : dim={}, hidden_dim={}, layers={}, heads={}/{} (GQA {}x), head_dim={}",
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.n_heads / cfg.n_kv_heads.max(1),
        cfg.head_dim
    );
    println!(
        "  vocab / seq_len     : vocab={}, max_seq_len={}, rope_theta={:.1} (2x={:.1}, 4x={:.1})",
        cfg.vocab_size,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.effective_rope_theta(2.0),
        cfg.effective_rope_theta(4.0)
    );
    println!(
        "  features            : act={}, qk_norm={}, qkv_bias={}, tie_emb={}, experts={}/{} top-k",
        cfg.act_fn.as_str(),
        cfg.qk_norm,
        cfg.qkv_bias,
        cfg.tie_word_embeddings,
        cfg.n_experts,
        cfg.n_experts_per_tok
    );
    println!(
        "  param_breakdown     : embed={:.2}M, attn={:.2}M, mlp/moe={:.2}M, norms={:.3}M, lm_head={:.2}M",
        embed as f64 / 1e6,
        (per_layer_attn * cfg.n_layers) as f64 / 1e6,
        (per_layer_mlp * cfg.n_layers) as f64 / 1e6,
        ((per_layer_norm * cfg.n_layers + cfg.dim) as f64) / 1e6,
        lm_head as f64 / 1e6
    );
    println!(
        "  memory_footprint    : fp32={fp32_mb:.1} MB | bf16={bf16_mb:.1} MB | q8_0={q8_mb:.1} MB | q4_0={q4_mb:.1} MB"
    );
    Ok(())
}

fn eval_suite_line<M: helium_core::InferModel>(
    model: &M,
    tok: &Tokenizer,
    line: &str,
    max_tokens: usize,
    sampler: &SamplerConfig,
    idx: usize,
) -> Result<(bool, bool, bool, usize), String> {
    let v = helium_core::json::parse_json(line)?;
    let prompt = v
        .get("prompt")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("Suite line {}: missing \"prompt\"", idx + 1))?;
    let expected_tool = v.get("expected_tool").and_then(|x| x.as_str());
    let expected_contains = v.get("expected_contains").and_then(|x| x.as_str());

    let sys = if expected_tool.is_some() {
        "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n"
    } else {
        ""
    };
    let chat_prompt = format!("{sys}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let out = generate_text(model, tok, &chat_prompt, max_tokens, sampler, 42 + idx as u64, false)?;
    let gen_toks = tok.encode(&out).len().max(1);

    let mut tool_json_ok = false;
    let mut tool_name_ok = expected_tool.is_none();
    if let (Some(s), Some(e)) = (out.find("<|tool_call|>"), out.find("<|/tool_call|>")) {
        if e > s + 13 {
            let body = out[s + 13..e].trim();
            if let Ok(tc) = helium_core::json::parse_json(body) {
                tool_json_ok = true;
                if let Some(exp) = expected_tool {
                    tool_name_ok = tc.get("name").and_then(|x| x.as_str()) == Some(exp);
                }
            }
        }
    }
    let contains_ok = expected_contains.is_none_or(|sub| out.contains(sub));
    Ok((tool_json_ok, tool_name_ok, contains_ok, gen_toks))
}

pub fn cmd_eval(args: &[String]) -> Result<(), String> {
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let quant_scheme = parse_quantize_arg(args)?;

    if let Some(suite_path) = get_arg(args, "--suite") {
        let raw = fs::read_to_string(&suite_path).map_err(|e| e.to_string())?;
        let lines: Vec<&str> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if lines.is_empty() {
            return Err("Eval suite JSONL is empty".into());
        }
        let max_tokens: usize = get_arg(args, "--max-tokens")
            .unwrap_or_else(|| "160".into())
            .parse()
            .map_err(|e| format!("{e}"))?;
        let temp: f32 = get_arg(args, "--temp")
            .unwrap_or_else(|| "0.2".into())
            .parse()
            .map_err(|e| format!("{e}"))?;
        let sampler = SamplerConfig {
            temperature: temp,
            ..Default::default()
        };
        let t0 = Instant::now();
        let (mut json_ok, mut tool_ok, mut cont_ok, mut total_toks) = (0usize, 0usize, 0usize, 0usize);
        let quant_label = if let Some(scheme) = quant_scheme {
            let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
            let label = q.quant_label();
            drop(model);
            for (i, line) in lines.iter().enumerate() {
                let (j, t, c, nt) = eval_suite_line(&q, &tok, line, max_tokens, &sampler, i)?;
                json_ok += usize::from(j);
                tool_ok += usize::from(t);
                cont_ok += usize::from(c);
                total_toks += nt;
            }
            label
        } else {
            for (i, line) in lines.iter().enumerate() {
                let (j, t, c, nt) = eval_suite_line(&model, &tok, line, max_tokens, &sampler, i)?;
                json_ok += usize::from(j);
                tool_ok += usize::from(t);
                cont_ok += usize::from(c);
                total_toks += nt;
            }
            "fp32"
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-4);
        let n = lines.len() as f32;
        println!(
            "[Helium Eval Suite] step={} | quant={} | cases={} | tool_json={:.1}% | tool_name={:.1}% | match={:.1}% | {:.1} tok/s",
            step,
            quant_label,
            lines.len(),
            100.0 * json_ok as f32 / n,
            100.0 * tool_ok as f32 / n,
            100.0 * cont_ok as f32 / n,
            total_toks as f32 / dt
        );
        return Ok(());
    }

    let seq_len: usize = get_arg(args, "--seq-len")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let batch: usize = get_arg(args, "--batch-size")
        .unwrap_or_else(|| "4".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let batches: usize = get_arg(args, "--batches")
        .unwrap_or_else(|| "16".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let mut rng = helium_core::Rng::new(42);
    let mut loss_sum = 0.0f64;
    let mut total_valid = 0usize;
    let t0 = Instant::now();
    if let Some(bin_path) = get_arg(args, "--bin") {
        let ds = MmapTokenDataset::open(&PathBuf::from(bin_path))?;
        for _ in 0..batches {
            let (inputs, targets) = ds.sample_batch(batch, seq_len, &mut rng);
            let (l, v) = model.forward_loss(&inputs, &targets, batch, seq_len, -100);
            loss_sum += l as f64 * v as f64;
            total_valid += v;
        }
    } else {
        let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data, --bin, or --suite")?);
        let text = collect_corpus_text(&data_path, 8 * 1024 * 1024)?;
        let ds = TokenDataset { tokens: tok.encode_parallel(&text, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)) };
        for _ in 0..batches {
            let (inputs, targets) = ds.sample_batch(batch, seq_len, &mut rng);
            let (l, v) = model.forward_loss(&inputs, &targets, batch, seq_len, -100);
            loss_sum += l as f64 * v as f64;
            total_valid += v;
        }
    }
    let dt = t0.elapsed().as_secs_f32().max(1e-4);
    let avg_loss = (loss_sum / total_valid.max(1) as f64) as f32;
    println!(
        "[Helium Eval] step={} | params={} | batches={} | tokens={} | loss={:.4} | ppl={:.2} | {:.0} tok/s",
        step,
        model.config.param_count(),
        batches,
        total_valid,
        avg_loss,
        avg_loss.exp().min(99999.9),
        total_valid as f32 / dt
    );
    Ok(())
}

pub fn cmd_eval_base(args: &[String]) -> Result<(), String> {
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let limit: usize = get_arg(args, "--limit")
        .unwrap_or_else(|| "500".into())
        .parse()
        .map_err(|e| format!("--limit: {e}"))?;
    let seq_len: usize = get_arg(args, "--seq-len")
        .unwrap_or_else(|| "512".into())
        .parse()
        .map_err(|e| format!("--seq-len: {e}"))?;
    // --bpb may be repeated.
    let bpb_paths: Vec<PathBuf> = args
        .windows(2)
        .filter(|w| w[0] == "--bpb")
        .map(|w| PathBuf::from(&w[1]))
        .collect();
    let tasks = get_arg(args, "--tasks").map(PathBuf::from).or_else(|| {
        let d = PathBuf::from("artifacts/bench");
        d.is_dir().then_some(d)
    });
    if tasks.is_none() && bpb_paths.is_empty() {
        return Err("Nothing to evaluate: pass --tasks <dir|file.jsonl> (see `helium fetch-bench`) and/or --bpb <text>".into());
    }
    let json_out = get_arg(args, "--json-out").map(PathBuf::from);
    bench::cmd_eval_base(&model, &tok, step, tasks.as_deref(), limit, &bpb_paths, seq_len, json_out.as_deref())
}

pub fn cmd_cuda_selftest(_args: &[String]) -> Result<(), String> {
    // Attention kernels first: tensor-core (mma) vs FP32 tiled on random inputs.
    println!("=== CUDA attention kernel selftest (mma vs tiled) ===");
    print!("{}", helium_train::cuda_attn_selftest()?);
    // Cover every CUDA-trainer layout variant: QK-norm on/off, QKV bias on/off, tied/untied head.
    let variants = [(true, false, false, 64), (false, true, true, 32), (true, true, false, 128)];
    for (qk, bias, tie, hd) in variants {
        println!("=== CUDA trainer selftest: qk_norm={qk} qkv_bias={bias} tie_embeddings={tie} head_dim={hd} ===");
        let report = helium_train::cuda_selftest(qk, bias, tie, hd)?;
        print!("{report}");
    }
    println!("[cuda-selftest] all variants PASS");
    Ok(())
}

pub fn cmd_cuda_attn_bench(args: &[String]) -> Result<(), String> {
    let num = |flag: &str, default: usize| -> Result<usize, String> {
        match get_arg(args, flag) {
            Some(v) => v.parse::<usize>().map_err(|_| format!("invalid {flag}: {v}")),
            None => Ok(default),
        }
    };
    let batch = num("--batch-size", 64)?;
    let seq = num("--seq-len", 512)?;
    let heads = num("--heads", 8)?;
    let kv_heads = num("--kv-heads", 2)?;
    let head_dim = num("--head-dim", 64)?;
    let iters = num("--iters", 10)?;
    let naive = args.iter().any(|a| a == "--naive");
    print!("{}", helium_train::cuda_attn_bench(batch, seq, heads, kv_heads, head_dim, iters, naive)?);
    Ok(())
}

pub fn cmd_bench(args: &[String]) -> Result<(), String> {
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let steps: usize = get_arg(args, "--steps")
        .unwrap_or_else(|| "5".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let cfg = ModelConfig::from_preset(&preset, 2048)?;
    let model = Transformer::new(cfg.clone(), 42)?;
    let mut grads = model.alloc_grads();
    let seq_len = 128;
    let batch = 4;
    let tokens = vec![42i32; batch * seq_len];
    let targets = vec![43i32; batch * seq_len];

    println!(
        "[Helium Bench] backend={} | preset={} | params={} | threads={} | batch={} | seq_len={}",
        backend_name(),
        preset,
        cfg.param_count(),
        helium_kernels::get_num_threads(),
        batch,
        seq_len
    );

    let t0 = Instant::now();
    for _ in 0..steps {
        for g in &mut grads {
            g.zero_grad();
        }
        let _ = model.forward_backward(&tokens, &targets, batch, seq_len, -100, &mut grads);
    }
    let dt = t0.elapsed().as_secs_f32();
    let total_toks = steps * batch * seq_len;
    println!(
        "Done in {:.2}s -> {:.0} train tok/s",
        dt,
        total_toks as f32 / dt
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use helium_core::{ActFn, KvCache};
    use helium_tokenizer::BpeTokenizer;

    #[test]
    fn test_merge_moe_lora_adapter_matches_reference() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 8,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg.clone(), 7).unwrap();
        let base_down = model.layers[1].w_down.data.clone();
        let base_k = model.layers[1].wk.data.clone();
        let (r, alpha) = (2usize, 4.0f32);
        let (out_d, in_d) = (model.layers[1].w_down.shape[0], model.layers[1].w_down.shape[1]);
        let a: Vec<f32> = (0..r * in_d).map(|i| (i as f32 * 0.37).sin() * 0.1).collect();
        let b: Vec<f32> = (0..out_d * r).map(|i| (i as f32 * 0.11).cos() * 0.1).collect();
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("format".to_string(), "helium-moe-lora".to_string());
        meta.insert("r".to_string(), r.to_string());
        meta.insert("alpha".to_string(), alpha.to_string());
        meta.insert("targets".to_string(), "mlp".to_string());
        let path = std::env::temp_dir().join(format!("hsf_merge_{}.safetensors", std::process::id()));
        helium_moe::st::write_f32_tensors(
            &path,
            &[
                ("model.layers.1.mlp.down_proj.lora_A".into(), vec![r, in_d], a.clone()),
                ("model.layers.1.mlp.down_proj.lora_B".into(), vec![out_d, r], b.clone()),
            ],
            &meta,
        )
        .unwrap();
        let (gr, ga, n) = merge_moe_lora_adapter(&mut model, &path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!((gr, n), (r, 1));
        assert!((ga - alpha).abs() < 1e-6);
        let s = alpha / r as f32;
        for o in [0usize, out_d - 1] {
            for c in [0usize, in_d / 2, in_d - 1] {
                let delta: f32 = (0..r).map(|k| b[o * r + k] * a[k * in_d + c]).sum::<f32>() * s;
                let got = model.layers[1].w_down.data[o * in_d + c];
                assert!((got - (base_down[o * in_d + c] + delta)).abs() < 1e-6);
            }
        }
        assert_eq!(model.layers[1].wk.data, base_k, "untargeted weights must be unchanged");

        // Verify rsLoRA adapters merge with alpha / sqrt(r) instead of alpha / r.
        let mut model_rs = Transformer::new(model.config.clone(), 12).unwrap();
        let base_down_rs = model_rs.layers[1].w_down.data.clone();
        let mut meta_rs = std::collections::BTreeMap::new();
        meta_rs.insert("format".into(), "helium-moe-lora".into());
        meta_rs.insert("r".into(), r.to_string());
        meta_rs.insert("alpha".into(), alpha.to_string());
        meta_rs.insert("rslora".into(), "true".into());
        let path_rs = std::env::temp_dir().join(format!("hsf_merge_rslora_{}.safetensors", std::process::id()));
        helium_moe::st::write_f32_tensors(
            &path_rs,
            &[
                ("model.layers.1.mlp.down_proj.lora_A".into(), vec![r, in_d], a.clone()),
                ("model.layers.1.mlp.down_proj.lora_B".into(), vec![out_d, r], b.clone()),
            ],
            &meta_rs,
        )
        .unwrap();
        merge_moe_lora_adapter(&mut model_rs, &path_rs).unwrap();
        let _ = fs::remove_file(&path_rs);
        let s_rs = alpha / (r as f32).sqrt();
        let delta_rs: f32 = (0..r).map(|k| b[k] * a[k * in_d]).sum::<f32>() * s_rs;
        assert!((model_rs.layers[1].w_down.data[0] - (base_down_rs[0] + delta_rs)).abs() < 1e-6);
    }

    #[test]
    fn test_nf4_roundtrip_base_matches_training_weights() {
        let cfg = ModelConfig {
            vocab_size: 96,
            dim: 128,
            hidden_dim: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg, 5).unwrap();
        let orig = model.layers[1].w_down.data.clone();
        let (o, i) = (model.layers[1].w_down.shape[0], model.layers[1].w_down.shape[1]);
        let expected = helium_moe::Nf4Tensor::quantize(&orig, o, i).unwrap().dequantize();
        let n = nf4_roundtrip_base(&mut model).unwrap();
        assert_eq!(n, 14, "all 7 linears x 2 layers have in_dim % 64 == 0");
        assert_eq!(model.layers[1].w_down.data, expected, "bit-identical to the NF4 weights used in training");
        assert_ne!(model.layers[1].w_down.data, orig);
        // idempotent: NF4 values re-quantize to themselves
        let once = model.layers[0].wq.data.clone();
        nf4_roundtrip_base(&mut model).unwrap();
        assert_eq!(model.layers[0].wq.data, once);
    }

    #[test]
    fn test_mxfp4_roundtrip_base_matches_training_weights() {
        let cfg = ModelConfig {
            vocab_size: 128,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg, 7).unwrap();
        let orig = model.layers[1].w_down.data.clone();
        let (o, i) = (model.layers[1].w_down.shape[0], model.layers[1].w_down.shape[1]);
        let expected = helium_moe::MxFp4Tensor::quantize(&orig, o, i).unwrap().dequantize();
        let n = mxfp4_roundtrip_base(&mut model).unwrap();
        assert_eq!(n, 14, "all 7 linears x 2 layers have in_dim % 32 == 0");
        assert_eq!(model.layers[1].w_down.data, expected, "bit-identical to MXFP4 QLoRA training weights");
        assert_ne!(model.layers[1].w_down.data, orig);
    }

    #[test]
    fn test_cli_gguf_flag_auto_loads_model_and_embedded_tokenizer() {
        let corpus = "fn main() {\n    println!(\"hello helium gguf\");\n}\n".repeat(10);
        let bpe = BpeTokenizer::train(&corpus, 320);
        let tok = Tokenizer::Helium(bpe);

        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 99).unwrap();
        let gguf_tok = tokenizer_to_gguf(&tok, cfg.vocab_size);

        let path = std::env::temp_dir().join("helium_cli_test_auto_gguf.gguf");
        export_gguf(&path, &model, Some(&gguf_tok), GgufQuant::Q8_0, Some("cli-test")).unwrap();

        let args = vec!["--gguf".to_string(), path.to_string_lossy().into_owned()];
        let loaded_tok = load_tokenizer_from_args(&args).unwrap();
        let (loaded_model, step) = load_model_from_args(&args).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(step, 0);
        assert_eq!(loaded_model.config.vocab_size, cfg.vocab_size);
        assert_eq!(loaded_tok.vocab_size(), tok.vocab_size());
        assert_eq!(loaded_tok.bos_id(), tok.bos_id());
        assert_eq!(loaded_tok.eos_id(), tok.eos_id());
        assert_eq!(loaded_tok.im_start_id(), tok.im_start_id());
        assert_eq!(loaded_tok.im_end_id(), tok.im_end_id());

        let sample = "<|im_start|>user\nfn main() { println!(\"hello helium gguf\"); }<|im_end|>";
        let ids = loaded_tok.encode(sample);
        assert!(!ids.is_empty());
        assert_eq!(loaded_tok.decode(&ids), sample);

        // Verify forward inference + Q4_0 quantization work seamlessly on GGUF-loaded model
        let mut kv = KvCache::new(&loaded_model.config);
        let logits = loaded_model.forward_infer(&ids, &mut kv).unwrap();
        assert_eq!(logits.len(), cfg.vocab_size);
        assert!(logits.iter().all(|x| x.is_finite()));

        let q4 = helium_core::QuantizedTransformer::from_transformer_q4(&loaded_model);
        let mut kv_q4 = KvCache::new(&q4.config);
        let logits_q4 = q4.forward_infer(&ids, &mut kv_q4).unwrap();
        assert_eq!(logits_q4.len(), cfg.vocab_size);
        assert!(logits_q4.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_merge_peft_dir_rslora_matches_native_adapter() {
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 32,
            hidden_dim: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 16,
            max_seq_len: 64,
            rope_theta: 500_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: false,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut m_native = Transformer::new(cfg.clone(), 42).unwrap();
        let mut m_peft = Transformer::new(cfg, 42).unwrap();
        let (r, alpha) = (4usize, 8.0f32);
        let (out_d, in_d) = (m_native.layers[0].w_down.shape[0], m_native.layers[0].w_down.shape[1]);
        let a: Vec<f32> = (0..r * in_d).map(|i| (i as f32 * 0.23).sin() * 0.1).collect();
        let b: Vec<f32> = (0..out_d * r).map(|i| (i as f32 * 0.17).cos() * 0.1).collect();

        let dir = std::env::temp_dir().join(format!("hsf_peft_merge_test_{}", std::process::id()));
        let peft_dir = dir.join("peft");
        let _ = fs::create_dir_all(&peft_dir);
        let native_path = dir.join("adapter.safetensors");
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("format".to_string(), "helium-moe-lora".to_string());
        meta.insert("r".to_string(), r.to_string());
        meta.insert("alpha".to_string(), alpha.to_string());
        meta.insert("rslora".to_string(), "true".to_string());
        helium_moe::st::write_f32_tensors(
            &native_path,
            &[
                ("model.layers.0.mlp.down_proj.lora_A".into(), vec![r, in_d], a.clone()),
                ("model.layers.0.mlp.down_proj.lora_B".into(), vec![out_d, r], b.clone()),
            ],
            &meta,
        )
        .unwrap();
        fs::write(
            peft_dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"use_rslora":true}"#,
        )
        .unwrap();
        helium_moe::st::write_f32_tensors(
            &peft_dir.join("adapter_model.safetensors"),
            &[
                ("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight".into(), vec![r, in_d], a),
                ("base_model.model.model.layers.0.mlp.down_proj.lora_B.weight".into(), vec![out_d, r], b),
            ],
            &std::collections::BTreeMap::new(),
        )
        .unwrap();

        let (r1, a1, n1) = merge_moe_lora_adapter(&mut m_native, &native_path).unwrap();
        let (r2, a2, n2) = merge_moe_lora_adapter(&mut m_peft, &peft_dir).unwrap();
        assert_eq!((r1, a1, n1), (r2, a2, n2));
        assert_eq!(n2, 1);
        assert_eq!(m_native.layers[0].w_down.data, m_peft.layers[0].w_down.data);
        let _ = fs::remove_dir_all(&dir);
    }
}
