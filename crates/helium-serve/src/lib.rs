//! OpenAI-compatible HTTP/1.1 + Server-Sent Events (SSE) API Server for Helium Superfluid.
//! Endpoints:
//! - GET  /health
//! - GET  /v1/models
//! - POST /v1/chat/completions  (streaming SSE + non-streaming JSON + tool_calls)
//! - POST /v1/completions
//! - POST /v1/embeddings

use helium_core::json::{parse_json, JsonValue};
use helium_core::{
    sample_token, KvCache, ModelConfig, QuantizedTransformer, RagIndex, Rng, SamplerConfig,
    Transformer,
};
use helium_tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

static SERVE_API_KEY: OnceLock<String> = OnceLock::new();
static SERVE_REQ_TOTAL: AtomicU64 = AtomicU64::new(0);
static SERVE_AUTH_FAIL_TOTAL: AtomicU64 = AtomicU64::new(0);
static SERVE_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// Configure an optional bearer API key for the HTTP server (also read from `HSF_API_KEY` env var).
pub fn set_serve_api_key(key: Option<String>) {
    if let Some(k) = key.filter(|s| !s.is_empty()) {
        let _ = SERVE_API_KEY.set(k);
    }
}

fn active_api_key() -> Option<String> {
    if let Some(k) = SERVE_API_KEY.get() {
        return Some(k.clone());
    }
    std::env::var("HSF_API_KEY").ok().filter(|s| !s.is_empty())
}

/// Constant-time string equality for bearer token verification.
pub(crate) fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(crate) fn check_bearer_auth(auth_header: Option<&str>, x_api_key: Option<&str>, expected: &str) -> bool {
    if let Some(h) = auth_header {
        let trimmed = h.trim();
        if let Some(tok) = trimmed.strip_prefix("Bearer ").or_else(|| trimmed.strip_prefix("bearer ")) {
            if ct_eq_bytes(tok.trim().as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    if let Some(k) = x_api_key {
        if ct_eq_bytes(k.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    false
}

/// Format Prometheus-compatible server metrics snapshot.
pub fn format_prometheus_metrics() -> String {
    format!(
        "# HELP helium_requests_total Total HTTP requests received.\n\
         # TYPE helium_requests_total counter\n\
         helium_requests_total {}\n\
         # HELP helium_requests_auth_failed_total Total HTTP requests rejected by bearer auth.\n\
         # TYPE helium_requests_auth_failed_total counter\n\
         helium_requests_auth_failed_total {}\n\
         # HELP helium_requests_in_flight Currently active in-flight HTTP requests.\n\
         # TYPE helium_requests_in_flight gauge\n\
         helium_requests_in_flight {}\n",
        SERVE_REQ_TOTAL.load(Ordering::Relaxed),
        SERVE_AUTH_FAIL_TOTAL.load(Ordering::Relaxed),
        SERVE_IN_FLIGHT.load(Ordering::Relaxed),
    )
}

struct DensePrefixEntry {
    model_id: String,
    tokens: Vec<i32>,
    kv: KvCache,
}

fn dense_prefix_cache() -> &'static Mutex<Option<DensePrefixEntry>> {
    static CACHE: OnceLock<Mutex<Option<DensePrefixEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Serializes dense prefill + decode across concurrent HTTP connections so
/// overlapping client retries never allocate 2x KV caches / activations at once.
fn dense_infer_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Acquire `dense_infer_lock()`, optionally flushing SSE `: keepalive\n\n` pings
/// every 5 seconds while waiting so queued streaming clients never hit idle timeouts
/// and disconnected clients abort immediately without piling up behind active work.
fn acquire_dense_infer_lock(
    mut keepalive_stream: Option<&mut TcpStream>,
) -> Option<std::sync::MutexGuard<'static, ()>> {
    let mut waited_ticks = 0usize;
    loop {
        match dense_infer_lock().try_lock() {
            Ok(guard) => return Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(100));
                waited_ticks += 1;
                if waited_ticks % 50 == 0 {
                    if let Some(ref mut s) = keepalive_stream {
                        if s.write_all(b": keepalive\n\n").is_err() || s.flush().is_err() {
                            return None;
                        }
                    }
                }
            }
        }
    }
}

const PREFILL_CHUNK_TOKENS: usize = 512;

enum PrefillError {
    Model(String),
    ClientDisconnected,
}

/// Prefill `hist` in 512-token chunks with automatic longest-prefix KV-cache reuse across turns.
/// Invokes `on_chunk(prefilled_so_far, total_new)` after each intermediate chunk; returning
/// `false` aborts prefill immediately (saving partial prefix progress to cache so retries resume).
/// Returns `(kv, logits, reused_tokens, prefilled_tokens)`.
fn prefill_with_prefix_cache(
    state: &ServeState,
    hist: &[i32],
    mut on_chunk: impl FnMut(usize, usize) -> bool,
) -> Result<(KvCache, Vec<f32>, usize, usize), PrefillError> {
    let mut kv_opt: Option<(KvCache, usize)> = None;
    if let Ok(guard) = dense_prefix_cache().lock() {
        if let Some(ref entry) = *guard {
            if entry.model_id == state.model_id
                && entry.kv.max_seq_len == state.model.config().max_seq_len
                && entry.kv.k.len() == state.model.config().n_layers
            {
                let max_match = entry.tokens.len().min(hist.len().saturating_sub(1));
                let mut common = 0usize;
                while common < max_match && entry.tokens[common] == hist[common] {
                    common += 1;
                }
                if common >= 32 {
                    let mut restored = entry.kv.clone();
                    restored.len = common;
                    kv_opt = Some((restored, common));
                }
            }
        }
    }

    let (mut kv, reused) = match kv_opt {
        Some((k, r)) => (k, r),
        None => (KvCache::new(state.model.config()), 0),
    };
    let chunk_size = if helium_kernels::get_backend() == helium_kernels::DeviceBackend::Cuda
        && helium_kernels::cuda_available()
    {
        2048
    } else {
        PREFILL_CHUNK_TOKENS
    };
    let suffix = &hist[reused..];
    let total_new = suffix.len();
    let mut logits = Vec::new();
    let mut done = 0usize;
    while done < total_new {
        let end = (done + chunk_size).min(total_new);
        if end < total_new {
            state
                .model
                .forward_prefill_only(&suffix[done..end], &mut kv)
                .map_err(PrefillError::Model)?;
        } else {
            logits = state
                .model
                .forward_infer(&suffix[done..end], &mut kv)
                .map_err(PrefillError::Model)?;
        }
        done = end;
        if done < total_new && !on_chunk(done, total_new) {
            let cached_len = reused + done;
            if cached_len >= 32 {
                if let Ok(mut guard) = dense_prefix_cache().lock() {
                    *guard = Some(DensePrefixEntry {
                        model_id: state.model_id.clone(),
                        tokens: hist[..cached_len].to_vec(),
                        kv,
                    });
                }
            }
            return Err(PrefillError::ClientDisconnected);
        }
    }

    if hist.len() >= 32 {
        if let Ok(mut guard) = dense_prefix_cache().lock() {
            *guard = Some(DensePrefixEntry {
                model_id: state.model_id.clone(),
                tokens: hist.to_vec(),
                kv: kv.clone(),
            });
        }
    }
    Ok((kv, logits, reused, total_new))
}

pub mod engine;
pub mod schema;
pub mod template;
pub use engine::{
    serve_engine, serve_engine_listener, ChatEngine, ChatMessage, ChatRequest, ChatResult, Delta,
    GenParams, ImageInput,
};
pub use helium_core::vision;
pub use schema::{validate_json_against_schema, JsonConstraint, JsonSchema, ResponseFormat, SchemaConst, SchemaType};
pub use template::{
    detect_dialect, format_prompt, parse_assistant_output, stop_token_strings, ModelDialect,
    NormalizedMessage, ParsedAssistantOutput, ParsedToolCall,
};

fn serve_dialect_override() -> &'static Mutex<Option<ModelDialect>> {
    static DIALECT: OnceLock<Mutex<Option<ModelDialect>>> = OnceLock::new();
    DIALECT.get_or_init(|| Mutex::new(None))
}

fn serve_rag_min() -> &'static Mutex<Option<f32>> {
    static M: OnceLock<Mutex<Option<f32>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(None))
}

/// Minimum hybrid retrieval score for RAG injection (`helium serve --rag-min-score`); below it nothing is
/// injected, so off-topic queries are not polluted with irrelevant chunks. `None` -> `HSF_RAG_MIN_SCORE` or 0.
pub fn set_serve_rag_min_score(v: Option<f32>) {
    if let Ok(mut g) = serve_rag_min().lock() {
        *g = v;
    }
}

fn rag_min_score() -> f32 {
    serve_rag_min()
        .lock()
        .ok()
        .and_then(|g| *g)
        .or_else(|| std::env::var("HSF_RAG_MIN_SCORE").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0)
}

fn serve_gen_penalty() -> &'static Mutex<Option<f32>> {
    static PEN: OnceLock<Mutex<Option<f32>>> = OnceLock::new();
    PEN.get_or_init(|| Mutex::new(None))
}

/// Server-wide default for the opt-in generation-only repetition penalty (`helium serve --repetition-penalty`).
/// `None` (the default) keeps decoding unchanged. A request's own `repetition_penalty` field takes precedence.
pub fn set_serve_repetition_penalty(penalty: Option<f32>) {
    if let Ok(mut g) = serve_gen_penalty().lock() {
        *g = penalty;
    }
}

/// Tokens of recent *generated* output considered by the generation-only penalty.
const GEN_PENALTY_WINDOW: usize = 256;

/// Effective generation-only penalty for a request: its `repetition_penalty` (vLLM convention) or the server
/// default; `None` when absent or 1.0. Values are clamped to [0.5, 2.0].
fn gen_repetition_penalty(json: &JsonValue) -> Option<f32> {
    let p = json
        .get("repetition_penalty")
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .or_else(|| serve_gen_penalty().lock().ok().and_then(|g| *g));
    p.filter(|v| v.is_finite() && *v > 0.0 && (*v - 1.0).abs() > 1e-6).map(|v| v.clamp(0.5, 2.0))
}

/// Next token, honouring the opt-in generation-only penalty (also under greedy decoding). Only tokens generated
/// after `prompt_len` (last [`GEN_PENALTY_WINDOW`]) are penalized; with no penalty this is exactly `sample_token`.
fn pick_token(logits: &[f32], hist: &[i32], prompt_len: usize, sampler: &SamplerConfig, gen_pen: Option<f32>, rng: &mut Rng) -> i32 {
    match gen_pen {
        None => sample_token(logits, hist, sampler, rng),
        Some(p) => {
            let start = prompt_len.max(hist.len().saturating_sub(GEN_PENALTY_WINDOW)).min(hist.len());
            let mut l = logits.to_vec();
            helium_core::apply_generation_penalty(&mut l, &hist[start..], p);
            // the sampler's own (prompt-inclusive) penalty is replaced, not stacked
            let cfg = SamplerConfig { repetition_penalty: 1.0, ..sampler.clone() };
            sample_token(&l, hist, &cfg, rng)
        }
    }
}

/// Set or clear an explicit [`ModelDialect`] override for `helium-serve` HTTP endpoints.
///
/// Pass `None` to restore automatic dialect detection per [`ServeState`].
pub fn set_serve_dialect(dialect: Option<ModelDialect>) {
    if let Ok(mut guard) = serve_dialect_override().lock() {
        *guard = dialect;
    }
}

/// Return the currently configured [`ModelDialect`] override, if any.
pub fn get_serve_dialect() -> Option<ModelDialect> {
    serve_dialect_override().lock().ok().and_then(|g| *g)
}

fn serve_draft_model() -> &'static Mutex<Option<(Arc<ServeModel>, usize)>> {
    static DRAFT: OnceLock<Mutex<Option<(Arc<ServeModel>, usize)>>> = OnceLock::new();
    DRAFT.get_or_init(|| Mutex::new(None))
}

/// Configure an optional small draft model (e.g. `Qwen3-0.6B-Q4_K_M.gguf`) for lossless
/// speculative decoding in `helium serve` (`spec_tokens` = number of draft tokens per step, 1..=15).
pub fn set_serve_draft_model(draft: Option<ServeModel>, spec_tokens: usize) {
    if let Ok(mut guard) = serve_draft_model().lock() {
        *guard = draft.map(|m| (Arc::new(m), spec_tokens.clamp(1, 15)));
    }
}

/// Return the currently configured speculative draft model and lookahead `K`, if any.
pub fn get_serve_draft_model() -> Option<(Arc<ServeModel>, usize)> {
    serve_draft_model().lock().ok().and_then(|g| g.clone())
}

fn argmax_logit(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Model backend wrapper supporting FP32, quantized Q8_0, quantized Q4_0, and VLM multimodal inference.
pub enum ServeModel {
    /// Standard FP32 `Transformer` weights.
    Fp32(Transformer),
    /// Block-quantized `Q8_0` weights (`~3.3x` lower memory footprint).
    Q8(QuantizedTransformer),
    /// Block-quantized `Q4_0` weights (`~6.4x` lower memory footprint).
    Q4(QuantizedTransformer),
    /// Multimodal Vision-Language model pairing any `ServeModel` with a `VisionEncoder`.
    Vlm {
        /// Underlying language model backend (`Fp32`, `Q8`, or `Q4`).
        model: Box<ServeModel>,
        /// Attached `VisionEncoder` producing `[num_visual_tokens, dim]` embeddings.
        vision: vision::VisionEncoder,
    },
}

impl ServeModel {
    /// Return the underlying model architecture configuration.
    pub fn config(&self) -> &ModelConfig {
        match self {
            Self::Fp32(m) => &m.config,
            Self::Q8(m) | Self::Q4(m) => &m.config,
            Self::Vlm { model, .. } => model.config(),
        }
    }

    /// Return the attached `VisionEncoder`, if this model is a multimodal `Vlm`.
    pub fn vision_encoder(&self) -> Option<&vision::VisionEncoder> {
        match self {
            Self::Vlm { vision, .. } => Some(vision),
            _ => None,
        }
    }

    /// Run an incremental KV-cached forward pass for `tokens` and return next-token logits.
    pub fn forward_infer(&self, tokens: &[i32], kv: &mut KvCache) -> Result<Vec<f32>, String> {
        match self {
            Self::Fp32(m) => m.forward_infer(tokens, kv),
            Self::Q8(m) | Self::Q4(m) => m.forward_infer(tokens, kv),
            Self::Vlm { model, .. } => model.forward_infer(tokens, kv),
        }
    }

    /// Run a batched speculative-decoding verification pass for `tokens` (`<= 16`) and return
    /// next-token logits for every position.
    pub fn forward_infer_verify(
        &self,
        tokens: &[i32],
        kv: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Self::Q8(m) | Self::Q4(m) => m.forward_infer_verify(tokens, kv),
            Self::Vlm { model, .. } => model.forward_infer_verify(tokens, kv),
            Self::Fp32(m) => {
                let mut out = Vec::with_capacity(tokens.len());
                for &t in tokens {
                    out.push(m.forward_infer(&[t], kv)?);
                }
                Ok(out)
            }
        }
    }

    /// Run an incremental KV-cached forward pass starting from pre-assembled `[seq_len, dim]`
    /// embeddings (e.g. text embeddings spliced with visual token embeddings).
    pub fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Fp32(m) => m.forward_infer_embeddings(hidden_embeds, seq_len, kv),
            Self::Q8(m) | Self::Q4(m) => m.forward_infer_embeddings(hidden_embeds, seq_len, kv),
            Self::Vlm { model, .. } => model.forward_infer_embeddings(hidden_embeds, seq_len, kv),
        }
    }

    /// Prefill `tokens` into `kv` without computing `lm_head` logits (fast intermediate chunk path).
    pub fn forward_prefill_only(&self, tokens: &[i32], kv: &mut KvCache) -> Result<(), String> {
        match self {
            Self::Q8(m) | Self::Q4(m) => m.forward_prefill_only(tokens, kv),
            _ => {
                let _ = self.forward_infer(tokens, kv)?;
                Ok(())
            }
        }
    }

    /// Zero-logit-copy single-token greedy decode on GPU (returns `Some(next_tok)` when available).
    pub fn forward_decode_greedy_gpu(&self, token: i32, kv: &mut KvCache) -> Option<i32> {
        match self {
            Self::Q8(m) | Self::Q4(m) => m.forward_decode_greedy_gpu(token, kv),
            _ => None,
        }
    }

    /// Multi-step async GPU greedy decode (`n_steps <= 16` consecutive tokens with ONE host sync).
    pub fn forward_decode_greedy_multi_gpu(
        &self,
        first_tok: i32,
        n_steps: usize,
        kv: &mut KvCache,
    ) -> Option<Vec<i32>> {
        match self {
            Self::Q8(m) | Self::Q4(m) => m.forward_decode_greedy_multi_gpu(first_tok, n_steps, kv),
            _ => None,
        }
    }

    /// Multi-step async GPU greedy decode with optional GPU-side generation-only repetition penalty.
    pub fn forward_decode_greedy_multi_pen_gpu(
        &self,
        first_tok: i32,
        n_steps: usize,
        gen_hist: &[i32],
        penalty: Option<f32>,
        kv: &mut KvCache,
    ) -> Option<Vec<i32>> {
        match self {
            Self::Q8(m) | Self::Q4(m) => {
                m.forward_decode_greedy_multi_pen_gpu(first_tok, n_steps, gen_hist, penalty, kv)
            }
            _ => None,
        }
    }

    /// Build multimodal `[total_seq_len, dim]` embeddings by splicing visual embeddings at each
    /// `image_pad_id` placeholder position in `tokens`.
    pub fn build_multimodal_embeddings(
        &self,
        tokens: &[usize],
        image_pad_id: usize,
        visual_embeds: &[&[f32]],
    ) -> Result<(Vec<f32>, usize), String> {
        match self {
            Self::Fp32(m) => m.build_multimodal_embeddings(tokens, image_pad_id, visual_embeds),
            Self::Q8(m) | Self::Q4(m) => {
                m.build_multimodal_embeddings(tokens, image_pad_id, visual_embeds)
            }
            Self::Vlm { model, .. } => {
                model.build_multimodal_embeddings(tokens, image_pad_id, visual_embeds)
            }
        }
    }

    /// Compute an L2-normalized mean-pooled hidden-state embedding `[dim]` for `tokens`.
    pub fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        match self {
            Self::Fp32(m) => m.forward_hidden_pooled(tokens),
            Self::Q8(m) | Self::Q4(m) => m.forward_hidden_pooled(tokens),
            Self::Vlm { model, .. } => model.forward_hidden_pooled(tokens),
        }
    }

    /// Return a human-readable precision label (`"fp32"`, `"bf16"`, `"q8_0"`, `"q6_k"`, `"q4_k"`, or `"q4_0"`).
    pub fn quant_label(&self) -> &'static str {
        match self {
            Self::Fp32(_) => "fp32",
            Self::Q8(m) | Self::Q4(m) => m.quant_label(),
            Self::Vlm { model, .. } => model.quant_label(),
        }
    }
}

/// Shared immutable server state passed to HTTP worker threads.
pub struct ServeState {
    /// Loaded FP32, Q8_0, Q4_0, or VLM model weights.
    pub model: ServeModel,
    /// Tokenizer matching the served model.
    pub tok: Tokenizer,
    /// Model identifier reported by `/v1/models` and completion payloads.
    pub model_id: String,
    /// Optional hybrid BM25 + dense RAG index for retrieval-augmented chat.
    pub rag: Option<RagIndex>,
    /// Number of RAG chunks to inject per user query.
    pub rag_top_k: usize,
}

impl ServeState {
    /// Attach an optional `VisionEncoder` to this `ServeState`, enabling end-to-end multimodal
    /// image decoding, vision encoding, and visual embedding splicing on `/v1/chat/completions`.
    pub fn with_vision_encoder(mut self, vision: vision::VisionEncoder) -> Self {
        let base = match self.model {
            ServeModel::Vlm { model, .. } => *model,
            other => other,
        };
        self.model = ServeModel::Vlm {
            model: Box::new(base),
            vision,
        };
        self
    }

    /// Return a reference to the attached `VisionEncoder`, if any.
    pub fn vision_encoder(&self) -> Option<&vision::VisionEncoder> {
        self.model.vision_encoder()
    }

    /// Resolve the active [`ModelDialect`] (explicit override via [`set_serve_dialect`], or auto-detected).
    pub fn active_dialect(&self) -> ModelDialect {
        get_serve_dialect().unwrap_or_else(|| template::detect_dialect(&self.model_id, &self.tok))
    }
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_json_str_fallback(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = body[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for ch in rest.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

/// Serialize a `JsonValue` back into compact valid JSON.
pub(crate) fn json_value_to_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonValue::Str(s) => format!("\"{}\"", json_escape(s)),
        JsonValue::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(json_value_to_string).collect();
            format!("[{}]", parts.join(","))
        }
        JsonValue::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("\"{}\":{}", json_escape(k), json_value_to_string(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Extract `(tool_name, json_body)` from `<|tool_call|>...<|/tool_call|>`, `<tool_call>...</tool_call>`,
/// or a fenced ```` ```json {"name": "...", "arguments": {...}} ``` ```` block.
pub fn extract_serve_tool_call(completion: &str) -> Option<(String, String)> {
    let tagged = if let Some(s) = completion.find("<|tool_call|>") {
        Some((&completion[s + "<|tool_call|>".len()..], "<|/tool_call|>"))
    } else if let Some(s) = completion.find("<tool_call>") {
        Some((&completion[s + "<tool_call>".len()..], "</tool_call>"))
    } else {
        None
    };
    if let Some((after, close_tag)) = tagged {
        let body = if let Some(e) = after.find(close_tag) {
            after[..e].trim()
        } else if after.trim_end().ends_with('}') {
            after.trim()
        } else {
            return None;
        };
        let fn_name = parse_json(body)
            .ok()
            .and_then(|v| v.get("name").and_then(JsonValue::as_str).map(|x| x.to_string()))
            .or_else(|| extract_json_str_fallback(body, "name"))
            .unwrap_or_else(|| "unknown".to_string());
        return Some((fn_name, body.to_string()));
    }
    // Fallback: fenced ```json {"name": "...", "arguments": {...}} ``` block
    let mut scan = completion;
    while let Some(fence) = scan.find("```") {
        let after = &scan[fence + 3..];
        let Some(nl) = after.find('\n') else { break; };
        let body_rest = &after[nl + 1..];
        let Some(end) = body_rest.find("```") else { break; };
        let inner = body_rest[..end].trim();
        if let Ok(v) = parse_json(inner) {
            if let (Some(name), Some(_)) = (v.get("name").and_then(JsonValue::as_str), v.get("arguments")) {
                return Some((name.to_string(), inner.to_string()));
            }
        }
        scan = &body_rest[end + 3..];
    }
    None
}

fn format_tool_sig(t: &JsonValue) -> Option<String> {
    let f = t.get("function").unwrap_or(t);
    let name = f.get("name").and_then(JsonValue::as_str)?;
    let mut params = Vec::new();
    if let Some(props) = f
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(JsonValue::as_obj)
    {
        for k in props.keys() {
            params.push(k.as_str());
        }
        params.sort_unstable();
    }
    if params.is_empty() {
        Some(name.to_string())
    } else {
        Some(format!("{name}({})", params.join(", ")))
    }
}

/// Format a list of OpenAI chat messages into a ChatML prompt string.
pub fn format_chatml(messages: &[JsonValue]) -> String {
    format_chatml_with_tools(messages, None)
}

/// Format OpenAI chat messages (including `assistant.tool_calls`, `role: "tool"`, and `tools` schemas) into ChatML.
pub fn format_chatml_with_tools(messages: &[JsonValue], tools: Option<&[JsonValue]>) -> String {
    let mut prompt = String::new();
    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            let sigs: Vec<String> = tlist.iter().filter_map(format_tool_sig).collect();
            if !sigs.is_empty() {
                prompt.push_str(&format!(
                    "<|im_start|>system\nAvailable tools: {}. Emit tool calls inside <|tool_call|>{{\"name\":\"...\",\"arguments\":{{...}}}}<|/tool_call|>.\n<|im_end|>\n",
                    sigs.join(", ")
                ));
            }
        }
    }
    let mut open_tool_turn = false;
    for m in messages {
        let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("user");
        let (text_content, images) = engine::extract_content_and_images(m.get("content"));
        let content = if images.is_empty() {
            text_content
        } else {
            let mut combined = String::new();
            for _ in &images {
                combined.push_str("<|image|>");
            }
            if !text_content.is_empty() {
                combined.push_str(&text_content);
            }
            combined
        };
        if role == "tool" {
            if !open_tool_turn {
                prompt.push_str("<|im_start|>assistant\n");
                open_tool_turn = true;
            }
            prompt.push_str(&format!("<|tool_result|>\n{content}\n<|/tool_result|>\n"));
            continue;
        }
        if open_tool_turn {
            prompt.push_str("<|im_end|>\n");
            open_tool_turn = false;
        }
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(JsonValue::as_arr) {
                if !tcs.is_empty() {
                    prompt.push_str("<|im_start|>assistant\n");
                    if !content.is_empty() {
                        prompt.push_str(&content);
                        prompt.push('\n');
                    }
                    for tc in tcs {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(JsonValue::as_str).unwrap_or("unknown");
                        let args_str = f
                            .get("arguments")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("{}");
                        prompt.push_str(&format!(
                            "<|tool_call|>{{\"name\":\"{}\",\"arguments\":{args_str}}}<|/tool_call|>\n",
                            json_escape(name)
                        ));
                    }
                    open_tool_turn = true;
                    continue;
                }
            }
        }
        prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }
    if !open_tool_turn {
        prompt.push_str("<|im_start|>assistant\n");
    }
    prompt
}

pub(crate) fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub(crate) fn write_http_text(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn read_chunked_request_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|_| "incomplete chunked body")? == 0 {
            return Err("unexpected EOF in chunked body");
        }
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| "invalid chunk size")?;
        if chunk_len == 0 {
            // Drain trailing headers/CRLF until blank line
            loop {
                let mut trail = String::new();
                if reader.read_line(&mut trail).unwrap_or(0) == 0 || trail.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err("payload too large");
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| "incomplete chunk data")?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

/// Read one HTTP/1.1 request: `(method, path, body)`. Writes the error response itself and returns `None`
/// for bad / oversized / unsupported requests (and answers CORS preflight `OPTIONS`).
pub(crate) fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().ok()?);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return None;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len = 0usize;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut auth_header: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    loop {
        let mut hdr = String::new();
        if reader.read_line(&mut hdr).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = hdr.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("expect")
                && v.to_ascii_lowercase().contains("100-continue")
            {
                expect_continue = true;
            } else if k.eq_ignore_ascii_case("authorization") {
                auth_header = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("x-api-key") {
                x_api_key = Some(v.trim().to_string());
            }
        }
    }

    if method != "OPTIONS" && path != "/health" {
        if let Some(expected_key) = active_api_key() {
            if !check_bearer_auth(auth_header.as_deref(), x_api_key.as_deref(), &expected_key) {
                SERVE_AUTH_FAIL_TOTAL.fetch_add(1, Ordering::Relaxed);
                let body = "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}";
                let resp = format!(
                    "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                return None;
            }
        }
    }

    if !matches!(method, "GET" | "POST" | "OPTIONS") {
        write_http_json(stream, "405 Method Not Allowed", "{\"error\":{\"message\":\"method not allowed\",\"type\":\"invalid_request_error\"}}");
        return None;
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Title, HTTP-Referer\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return None;
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let body_bytes = if is_chunked {
        match read_chunked_request_body(&mut reader, MAX_HTTP_BODY_BYTES) {
            Ok(b) => b,
            Err("payload too large") => {
                write_http_json(stream, "413 Payload Too Large", "{\"error\":{\"message\":\"request body exceeds 4MB limit\",\"type\":\"invalid_request_error\"}}");
                return None;
            }
            Err(msg) => {
                write_http_json(stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\"}}}}"));
                return None;
            }
        }
    } else {
        if content_len > MAX_HTTP_BODY_BYTES {
            write_http_json(stream, "413 Payload Too Large", "{\"error\":{\"message\":\"request body exceeds 4MB limit\",\"type\":\"invalid_request_error\"}}");
            return None;
        }
        let mut buf = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut buf).is_err() {
            write_http_json(stream, "400 Bad Request", "{\"error\":{\"message\":\"incomplete body\",\"type\":\"invalid_request_error\"}}");
            return None;
        }
        buf
    };
    let body_str = String::from_utf8_lossy(&body_bytes).into_owned();
    Some((method.to_string(), path.to_string(), body_str))
}

fn handle_client(mut stream: TcpStream, state: Arc<ServeState>) {
    SERVE_REQ_TOTAL.fetch_add(1, Ordering::Relaxed);
    SERVE_IN_FLIGHT.fetch_add(1, Ordering::Relaxed);
    struct InFlightGuard;
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            SERVE_IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let _guard = InFlightGuard;

    let Some((method, raw_path, body_str)) = read_http_request(&mut stream) else {
        return;
    };
    let path = raw_path
        .strip_prefix("/v1/v1/")
        .map(|rest| format!("/v1/{rest}"))
        .unwrap_or(raw_path);
    eprintln!("[Helium Serve] {method} {path} (body={} bytes)", body_str.len());
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let b = format!(
                "{{\"status\":\"ok\",\"backend\":\"{}\",\"params\":{}}}",
                json_escape(&helium_kernels::backend_name()),
                state.model.config().param_count()
            );
            write_http_json(&mut stream, "200 OK", &b);
        }
        ("GET", "/metrics") => {
            let m = format_prometheus_metrics();
            write_http_text(&mut stream, "200 OK", &m);
        }
        ("GET", "/v1/models") => {
            let b = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"helium-superfluid\"}}]}}",
                json_escape(&state.model_id)
            );
            write_http_json(&mut stream, "200 OK", &b);
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, &state, &body_str);
        }
        ("POST", "/v1/responses") => {
            handle_responses(&mut stream, &state, &body_str);
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut stream, &state, &body_str);
        }
        ("POST", "/v1/embeddings") => {
            handle_embeddings(&mut stream, &state, &body_str);
        }
        _ => {
            write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
        }
    }
}

/// Normalize an OpenAI Chat Completions `messages` JSON array into [`NormalizedMessage`]s.
fn normalize_chat_messages(messages: &[JsonValue]) -> Vec<NormalizedMessage> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = m
            .get("role")
            .and_then(JsonValue::as_str)
            .unwrap_or("user")
            .to_string();
        let (text_content, images) = engine::extract_content_and_images(m.get("content"));
        let content = if images.is_empty() {
            text_content
        } else {
            let mut combined = String::new();
            for _ in &images {
                combined.push_str("<|image|>");
            }
            if !text_content.is_empty() {
                combined.push_str(&text_content);
            }
            combined
        };
        let mut tool_calls = Vec::new();
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(JsonValue::as_arr) {
                for (idx, tc) in tcs.iter().enumerate() {
                    let f = tc.get("function").unwrap_or(tc);
                    let id = tc
                        .get("id")
                        .and_then(JsonValue::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_hsf_{idx}"));
                    let name = f
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let arguments = match f.get("arguments") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(other) => json_value_to_string(other),
                        None => "{}".to_string(),
                    };
                    tool_calls.push(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        let tool_name = m.get("name").and_then(JsonValue::as_str).map(str::to_string);
        out.push(NormalizedMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
            tool_name,
        });
    }
    out
}

/// Extract the user's actual question for RAG retrieval: prefer Roo Code's `<task>` /
/// `<user_message>` block and drop `<environment_details>` (open files, terminals, timestamps),
/// which otherwise dominates BM25 scoring.
pub fn extract_rag_query(raw: &str) -> String {
    for (open, close) in [("<task>", "</task>"), ("<user_message>", "</user_message>")] {
        if let Some(s) = raw.find(open) {
            let after = &raw[s + open.len()..];
            if let Some(e) = after.find(close) {
                let inner = after[..e].trim();
                if !inner.is_empty() {
                    return inner.to_string();
                }
            }
        }
    }
    let mut cleaned = raw.to_string();
    while let Some(s) = cleaned.find("<environment_details>") {
        match cleaned[s..].find("</environment_details>") {
            Some(e) => cleaned.replace_range(s..s + e + "</environment_details>".len(), ""),
            None => {
                cleaned.truncate(s);
                break;
            }
        }
    }
    cleaned.trim().to_string()
}

/// Format an OpenAI Responses API (`/v1/responses`) request into a dialect-aware prompt string,
/// optionally injecting top-k RAG context retrieved for the latest real user question.
fn format_responses_prompt(
    json: &JsonValue,
    dialect: ModelDialect,
    rag: Option<&RagIndex>,
    rag_top_k: usize,
) -> String {
    let mut messages: Vec<NormalizedMessage> = Vec::new();
    let tools: &[JsonValue] = json
        .get("tools")
        .and_then(JsonValue::as_arr)
        .unwrap_or(&[]);

    if let Some(instr) = json.get("instructions").and_then(JsonValue::as_str) {
        if !instr.is_empty() {
            messages.push(NormalizedMessage::text("system", instr));
        }
    }

    match json.get("input") {
        Some(JsonValue::Str(s)) => {
            messages.push(NormalizedMessage::text("user", s));
        }
        Some(JsonValue::Array(items)) => {
            for item in items {
                let item_type = item
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("message");
                if item_type == "function_call_output" {
                    let out = item.get("output").and_then(JsonValue::as_str).unwrap_or("");
                    let call_id = item
                        .get("call_id")
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    messages.push(NormalizedMessage {
                        role: "tool".to_string(),
                        content: out.to_string(),
                        tool_calls: Vec::new(),
                        tool_call_id: call_id,
                        tool_name: None,
                    });
                } else if item_type == "function_call" {
                    let id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("call_hsf_0")
                        .to_string();
                    let name = item
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let arguments = match item.get("arguments") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(other) => json_value_to_string(other),
                        None => "{}".to_string(),
                    };
                    messages.push(NormalizedMessage {
                        role: "assistant".to_string(),
                        content: String::new(),
                        tool_calls: vec![ParsedToolCall {
                            id,
                            name,
                            arguments,
                        }],
                        tool_call_id: None,
                        tool_name: None,
                    });
                } else {
                    let role = item
                        .get("role")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("user");
                    let role = if role == "developer" { "system" } else { role };
                    let text = match item.get("content") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(JsonValue::Array(parts)) => {
                            let mut buf = String::new();
                            for p in parts {
                                if let Some(t) = p.get("text").and_then(JsonValue::as_str) {
                                    if !buf.is_empty() {
                                        buf.push('\n');
                                    }
                                    buf.push_str(t);
                                }
                            }
                            buf
                        }
                        _ => String::new(),
                    };
                    if !text.is_empty() {
                        messages.push(NormalizedMessage::text(role, text));
                    }
                }
            }
        }
        _ => {}
    }

    let mut extra_sys_parts: Vec<String> = Vec::new();
    if let Some(idx) = rag {
        // Skip tool-result turns and Roo Code's automated "[ERROR] You did not use a tool" nudges.
        let question = messages
            .iter()
            .rev()
            .filter(|m| m.role == "user")
            .map(|m| extract_rag_query(&m.content))
            .find(|q| !q.is_empty() && !q.starts_with("[ERROR]"));
        if let Some(q) = question {
            // HSF_RAG_MIN_SCORE: skip injection when the best hit is below this hybrid score (off-topic).
            let min_score = rag_min_score();
            let (ctx, best) = idx.format_context_min(&q, rag_top_k.max(1), 6000, min_score);
            if ctx.is_empty() {
                eprintln!("[Helium Serve] RAG skipped (best={best:.3} < min={min_score:.3}) for query: {:?}", q.chars().take(100).collect::<String>());
            } else {
                eprintln!(
                    "[Helium Serve] RAG injected {} bytes (best={best:.3}) for query: {:?}",
                    ctx.len(),
                    q.chars().take(100).collect::<String>()
                );
                extra_sys_parts.push(ctx);
            }
        }
    }
    if !tools.is_empty() {
        extra_sys_parts.push("You have direct access to the provided tools. Never ask the user to run terminal commands or paste file contents—invoke the appropriate tool directly. Use attempt_completion when finished or ask_followup_question to ask the user if those tools are available.".to_string());
    }
    let extra_system = if extra_sys_parts.is_empty() {
        None
    } else {
        Some(extra_sys_parts.join("\n\n"))
    };

    let prompt = template::format_prompt(dialect, &messages, tools, extra_system.as_deref());
    template::apply_thinking_switch(dialect, prompt, template::enable_thinking_flag(json))
}

/// Resolve parsed tool calls for `/v1/responses`, applying the Roo Code plain-text fallback
/// (`attempt_completion` / `ask_followup_question`) when no structured tool call was emitted.
fn resolve_responses_tool_calls(
    parsed: &ParsedAssistantOutput,
    has_attempt_completion: bool,
    has_ask_followup: bool,
) -> Vec<ParsedToolCall> {
    if !parsed.tool_calls.is_empty() {
        return parsed.tool_calls.clone();
    }
    let trimmed = parsed.content.trim();
    if !trimmed.is_empty() && (has_attempt_completion || has_ask_followup) {
        if trimmed.ends_with('?') && has_ask_followup {
            return vec![ParsedToolCall {
                id: "call_hsf_0".to_string(),
                name: "ask_followup_question".to_string(),
                arguments: format!(
                    "{{\"question\":\"{}\",\"follow_up\":[{{\"text\":\"Continue\"}}]}}",
                    json_escape(trimmed)
                ),
            }];
        } else if has_attempt_completion {
            return vec![ParsedToolCall {
                id: "call_hsf_0".to_string(),
                name: "attempt_completion".to_string(),
                arguments: format!("{{\"result\":\"{}\"}}", json_escape(trimmed)),
            }];
        }
    }
    Vec::new()
}

/// Handle OpenAI Responses API (`POST /v1/responses`), supporting both SSE streaming and JSON responses.
fn handle_responses(stream: &mut TcpStream, state: &ServeState, body: &str) {
    let Ok(json) = parse_json(body) else {
        write_http_json(stream, "400 Bad Request", "{\"error\":{\"message\":\"invalid JSON\",\"type\":\"invalid_request_error\"}}");
        return;
    };

    if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let path = std::path::Path::new(&dir).join(format!("responses_{ts}.json"));
        if std::fs::create_dir_all(&dir).is_ok() && std::fs::write(&path, body).is_ok() {
            eprintln!("[Helium Serve] dumped request body -> {}", path.display());
        }
    }
    let dialect = state.active_dialect();
    let prompt = format_responses_prompt(&json, dialect, state.rag.as_ref(), state.rag_top_k);
    if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
        let path = std::path::Path::new(&dir).join("last_prompt.txt");
        let _ = std::fs::write(&path, &prompt);
    }
    let max_tokens = json
        .get("max_output_tokens")
        .or_else(|| json.get("max_tokens"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(512);
    let has_tools_param = json
        .get("tools")
        .and_then(JsonValue::as_arr)
        .is_some_and(|a| !a.is_empty());
    let default_temp = if has_tools_param { 0.1 } else { 0.7 };
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(default_temp) as f32;
    let top_p = json
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    // No prompt-inclusive repetition penalty by default (the core default 1.05 penalised prompt text and, at
    // temperature > 0, every Roo Code request); use the opt-in generation-only `repetition_penalty` instead.
    let sampler = SamplerConfig {
        temperature,
        top_p,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let gen_pen = gen_repetition_penalty(&json);

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut rng = Rng::new(seed);
    let mut hist = state.tok.encode(&prompt);
    let max_seq = state.model.config().max_seq_len.max(2);
    // Reserve output headroom so a full-context prompt never leaves only 1 token for generation.
    let reserve_out = max_tokens.min(4096).min(max_seq / 4).max(1);
    let max_prompt_tokens = max_seq.saturating_sub(reserve_out).max(1);
    if hist.len() > max_prompt_tokens {
        // Middle-out truncation: preserve the system prompt/tools at the start and the
        // most recent user/tool messages at the end.
        let keep_head = (max_prompt_tokens / 3).min(hist.len());
        let keep_tail = max_prompt_tokens.saturating_sub(keep_head);
        let drop_end = hist.len().saturating_sub(keep_tail);
        if drop_end > keep_head {
            hist.drain(keep_head..drop_end);
        }
    }
    if hist.is_empty() {
        hist.push(state.tok.bos_id());
    }
    let prompt_tokens = hist.len();
    let model_esc = json_escape(&state.model_id);
    if is_stream {
        // Send SSE headers + response.created immediately before prefill so Node.js fetch() never hits headersTimeout.
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let created_ev = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"{model_esc}\",\"output\":[]}}}}\n\n\
             event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{{\"id\":\"msg-hsf\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}}}\n\n\
             event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\"}}}}\n\n"
        );
        if stream.write_all(created_ev.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();
    }

    let Some(_infer_guard) = acquire_dense_infer_lock(if is_stream { Some(stream) } else { None }) else {
        eprintln!("[Helium Serve] /v1/responses client disconnected while queued; aborting");
        return;
    };
    let t_pre = std::time::Instant::now();
    let mut last_pre_log = std::time::Instant::now();
    let (mut kv, mut logits, reused, new_prefill) = match prefill_with_prefix_cache(
        state,
        &hist,
        |done, total| {
            if total >= 2048 && (done % 2048 == 0 || last_pre_log.elapsed().as_secs() >= 15) {
                eprintln!(
                    "[Helium Serve] /v1/responses prefill {done}/{total} new tok ({:.1}s)...",
                    t_pre.elapsed().as_secs_f64()
                );
                last_pre_log = std::time::Instant::now();
            }
            if !is_stream {
                return true;
            }
            if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                eprintln!(
                    "[Helium Serve] /v1/responses client disconnected during prefill ({done}/{total} new tok); aborting"
                );
                return false;
            }
            true
        },
    ) {
        Ok(v) => {
            if v.2 > 0 {
                eprintln!(
                    "[Helium Serve] /v1/responses prefix cache HIT: reused {}/{} tok, prefilled {} new tok in {:.2}s",
                    v.2,
                    prompt_tokens,
                    v.3,
                    t_pre.elapsed().as_secs_f64()
                );
            } else {
                eprintln!(
                    "[Helium Serve] /v1/responses prefill done ({prompt_tokens} tok in {:.2}s)",
                    t_pre.elapsed().as_secs_f64()
                );
            }
            v
        }
        Err(PrefillError::ClientDisconnected) => {
            return;
        }
        Err(PrefillError::Model(e)) => {
            eprintln!("[Helium Serve] /v1/responses prefill error: {e}");
            if is_stream {
                let fail_ev = format!(
                    "event: response.failed\ndata: {{\"type\":\"response.failed\",\"response\":{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"failed\",\"error\":{{\"message\":\"inference failed: {}\"}}}}}}\n\n",
                    json_escape(&e)
                );
                let _ = stream.write_all(fail_ev.as_bytes());
                let _ = stream.flush();
            } else {
                write_http_json(
                    stream,
                    "500 Internal Server Error",
                    &format!("{{\"error\":{{\"message\":\"inference failed: {}\",\"type\":\"server_error\"}}}}", json_escape(&e)),
                );
            }
            return;
        }
    };
    let _ = (reused, new_prefill);

    let stop_ids = template::stop_token_ids(dialect, &state.tok);
    let has_tool = |target: &str| -> bool {
        json.get("tools")
            .and_then(JsonValue::as_arr)
            .map(|arr| {
                arr.iter().any(|t| {
                    let f = t.get("function").unwrap_or(t);
                    f.get("name").and_then(JsonValue::as_str) == Some(target)
                })
            })
            .unwrap_or(false)
    };
    let has_attempt_completion = has_tool("attempt_completion");
    let has_ask_followup = has_tool("ask_followup_question");

    let draft_cfg = get_serve_draft_model();
    let mut draft_kv_opt = draft_cfg.as_ref().and_then(|(draft, _)| {
        if hist.len() < draft.config().max_seq_len.saturating_sub(16) {
            let mut dkv = KvCache::new(draft.config());
            if draft.forward_infer(&hist, &mut dkv).is_ok() {
                return Some(dkv);
            }
        }
        None
    });
    if gen_pen.is_some() {
        draft_kv_opt = None;
    }

    if is_stream {
        let mut full_text = String::new();
        let mut pending = String::new();
        let mut buffering_tool = false;
        let mut comp_tokens = 0usize;
        let mut client_gone = false;

        let emit_token = |tok: i32,
                              hist: &mut Vec<i32>,
                              stream: &mut TcpStream,
                              full_text: &mut String,
                              pending: &mut String,
                              buffering_tool: &mut bool,
                              comp_tokens: &mut usize|
         -> bool {
            hist.push(tok);
            *comp_tokens += 1;
            let piece = state.tok.decode(&[tok]);
            full_text.push_str(&piece);
            pending.push_str(&piece);
            if !*buffering_tool {
                // Tool-call tags are detected even inside an unclosed <think> block: models sometimes emit
                // `<think>\n\n<tool_call>` without closing the think block, and that call must not be
                // streamed to the client as visible text.
                let p_trim = pending.trim_start();
                let partial_tool_tag = pending.ends_with('<')
                        || pending.ends_with("<|")
                        || pending.ends_with("<t")
                        || pending.ends_with("<to")
                        || pending.ends_with("<too")
                        || pending.ends_with("<tool")
                        || pending.ends_with("<tool_")
                        || pending.ends_with("<tool_c")
                        || pending.ends_with("<tool_ca")
                        || pending.ends_with("<tool_cal")
                        || pending.ends_with("<tool_call");
                if pending.contains("<tool_call>")
                        || pending.contains("<|tool_call|>")
                        || pending.contains("[TOOL_CALLS]")
                        || pending.contains("<|python_tag|>")
                        || pending.contains("<｜tool")
                        || p_trim.starts_with("{\"name\"")
                        || p_trim.starts_with("{\n  \"name\"")
                {
                    *buffering_tool = true;
                } else if !partial_tool_tag && !pending.is_empty() {
                    let delta_ev = format!(
                        "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                        json_escape(pending)
                    );
                    if stream.write_all(delta_ev.as_bytes()).is_err() {
                        return false;
                    }
                    let _ = stream.flush();
                    pending.clear();
                }
            } else if *comp_tokens % 16 == 0 {
                if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                    eprintln!("[Helium Serve] /v1/responses client disconnected while buffering; aborting generation");
                    return false;
                }
            }
            true
        };

        if let (Some((draft, spec_k)), Some(ref mut dkv)) = (draft_cfg.as_ref(), draft_kv_opt.as_mut()) {
            // Exact speculative decoding loop (lossless verification against target logits)
            if kv.len < state.model.config().max_seq_len && max_tokens > 0 {
                let first_tok = pick_token(&logits, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                if !stop_ids.contains(&first_tok) {
                    if !emit_token(
                        first_tok,
                        &mut hist,
                        stream,
                        &mut full_text,
                        &mut pending,
                        &mut buffering_tool,
                        &mut comp_tokens,
                    ) {
                        return;
                    }
                    let mut cur_tok = first_tok;
                    let mut spec_accepted = 0usize;
                    let mut spec_proposed = 0usize;
                    let max_seq = state.model.config().max_seq_len;
                    let d_max_seq = draft.config().max_seq_len;
                    while comp_tokens < max_tokens && kv.len + 1 < max_seq {
                        let rem = max_tokens - comp_tokens;
                        let k_step = (*spec_k)
                            .min(rem.saturating_sub(1))
                            .min(max_seq.saturating_sub(kv.len + 2))
                            .min(d_max_seq.saturating_sub(dkv.len + 2));
                        if k_step == 0 {
                            let Ok(nl) = state.model.forward_infer(&[cur_tok], &mut kv) else { break };
                            let t = pick_token(&nl, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                            if stop_ids.contains(&t) { break; }
                            if !emit_token(t, &mut hist, stream, &mut full_text, &mut pending, &mut buffering_tool, &mut comp_tokens) {
                                client_gone = true;
                                break;
                            }
                            cur_tok = t;
                            continue;
                        }
                        let draft_base = dkv.len;
                        let target_base = kv.len;
                        let mut draft_toks = Vec::with_capacity(k_step);
                        let mut d_in = cur_tok;
                        for _ in 0..k_step {
                            let Ok(dl) = draft.forward_infer(&[d_in], dkv) else { break };
                            let dt = argmax_logit(&dl);
                            draft_toks.push(dt);
                            if stop_ids.contains(&dt) {
                                break;
                            }
                            d_in = dt;
                        }
                        if draft_toks.is_empty() {
                            break;
                        }
                        let m = draft_toks.len();
                        spec_proposed += m;
                        let mut verify_in = Vec::with_capacity(m + 1);
                        verify_in.push(cur_tok);
                        verify_in.extend_from_slice(&draft_toks);
                        let Ok(all_logits) = state.model.forward_infer_verify(&verify_in, &mut kv) else {
                            break;
                        };
                        let mut all_matched = true;
                        let mut stopped = false;
                        for j in 0..m {
                            let t_j = pick_token(&all_logits[j], &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                            if stop_ids.contains(&t_j) {
                                kv.len = target_base + j + 1;
                                dkv.len = draft_base + j + 1;
                                stopped = true;
                                all_matched = false;
                                break;
                            }
                            if !emit_token(t_j, &mut hist, stream, &mut full_text, &mut pending, &mut buffering_tool, &mut comp_tokens) {
                                client_gone = true;
                                stopped = true;
                                all_matched = false;
                                break;
                            }
                            if t_j != draft_toks[j] {
                                kv.len = target_base + j + 1;
                                dkv.len = draft_base + j + 1;
                                cur_tok = t_j;
                                all_matched = false;
                                break;
                            }
                            spec_accepted += 1;
                            if comp_tokens >= max_tokens {
                                stopped = true;
                                all_matched = false;
                                break;
                            }
                        }
                        if stopped {
                            break;
                        }
                        if all_matched {
                            let bonus = pick_token(&all_logits[m], &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                            if stop_ids.contains(&bonus) {
                                break;
                            }
                            if !emit_token(bonus, &mut hist, stream, &mut full_text, &mut pending, &mut buffering_tool, &mut comp_tokens) {
                                client_gone = true;
                                break;
                            }
                            // Sync draft KV cache with the last accepted draft token
                            if dkv.len == draft_base + m {
                                let _ = draft.forward_infer(&[draft_toks[m - 1]], dkv);
                            }
                            cur_tok = bonus;
                        }
                    }
                    if spec_proposed > 0 {
                        eprintln!(
                            "[Helium Serve] speculative decode: accepted {spec_accepted}/{spec_proposed} ({:.0}%)",
                            100.0 * (spec_accepted as f64) / (spec_proposed as f64)
                        );
                    }
                }
            }
            if client_gone {
                return;
            }
        } else {
            let fast_greedy =
                sampler.temperature <= 0.0 && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
            if fast_greedy && max_tokens > 0 && kv.len < state.model.config().max_seq_len {
                let first_tok = pick_token(&logits, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                if !stop_ids.contains(&first_tok) {
                    if !emit_token(
                        first_tok,
                        &mut hist,
                        stream,
                        &mut full_text,
                        &mut pending,
                        &mut buffering_tool,
                        &mut comp_tokens,
                    ) {
                        return;
                    }
                    let mut cur_tok = first_tok;
                    let max_seq = state.model.config().max_seq_len;
                    while comp_tokens < max_tokens && kv.len < max_seq {
                        let k = (max_tokens - comp_tokens).min(8).min(max_seq - kv.len);
                        let base_kv = kv.len;
                        let gen_start = prompt_tokens.max(hist.len().saturating_sub(GEN_PENALTY_WINDOW)).min(hist.len());
                        if let Some(toks) = state.model.forward_decode_greedy_multi_pen_gpu(cur_tok, k, &hist[gen_start..], gen_pen, &mut kv) {
                            let mut stopped = false;
                            for (idx, &t) in toks.iter().enumerate() {
                                if stop_ids.contains(&t) {
                                    kv.len = base_kv + idx + 1;
                                    stopped = true;
                                    break;
                                }
                                if !emit_token(
                                    t,
                                    &mut hist,
                                    stream,
                                    &mut full_text,
                                    &mut pending,
                                    &mut buffering_tool,
                                    &mut comp_tokens,
                                ) {
                                    return;
                                }
                                cur_tok = t;
                            }
                            if stopped {
                                break;
                            }
                        } else {
                            let Ok(nl) = state.model.forward_infer(&[cur_tok], &mut kv) else { break };
                            let t = pick_token(&nl, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                            if stop_ids.contains(&t) { break; }
                            if !emit_token(t, &mut hist, stream, &mut full_text, &mut pending, &mut buffering_tool, &mut comp_tokens) {
                                return;
                            }
                            cur_tok = t;
                        }
                    }
                }
            } else {
                for step in 0..max_tokens {
                    if kv.len >= state.model.config().max_seq_len {
                        break;
                    }
                    let next_tok = pick_token(&logits, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                    if stop_ids.contains(&next_tok) {
                        break;
                    }
                    if !emit_token(
                        next_tok,
                        &mut hist,
                        stream,
                        &mut full_text,
                        &mut pending,
                        &mut buffering_tool,
                        &mut comp_tokens,
                    ) {
                        return;
                    }
                    if step + 1 >= max_tokens || kv.len >= state.model.config().max_seq_len {
                        break;
                    }
                    let Ok(next_logits) = state.model.forward_infer(&[next_tok], &mut kv) else {
                        break;
                    };
                    logits = next_logits;
                }
            }
        }

        let parsed = template::parse_assistant_output(&full_text);
        if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
            let _ = std::fs::write(std::path::Path::new(&dir).join("last_output.txt"), &full_text);
        }
        let text_esc = json_escape(&parsed.content);
        let resolved_calls =
            resolve_responses_tool_calls(&parsed, has_attempt_completion, has_ask_followup);
        if !resolved_calls.is_empty() {
            let names: Vec<&str> = resolved_calls.iter().map(|c| c.name.as_str()).collect();
            eprintln!("[Helium Serve] /v1/responses emitting {} function_call(s): {:?}", resolved_calls.len(), names);
        }

        let mut done_ev = format!(
            "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"text\":\"{text_esc}\"}}\n\n\
             event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"{text_esc}\"}}}}\n\n\
             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{{\"id\":\"msg-hsf\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{text_esc}\"}}]}}}}\n\n"
        );

        if !resolved_calls.is_empty() {
            let mut output_items = Vec::with_capacity(resolved_calls.len());
            for (idx, tc) in resolved_calls.iter().enumerate() {
                let out_idx = idx + 1;
                let item_id = format!("fc-hsf-{idx}");
                let call_id = json_escape(&tc.id);
                let fn_esc = json_escape(&tc.name);
                let args_esc = json_escape(&tc.arguments);
                done_ev.push_str(&format!(
                    "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{out_idx},\"item\":{{\"id\":\"{item_id}\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"{call_id}\",\"name\":\"{fn_esc}\",\"arguments\":\"\"}}}}\n\n\
                     event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"{item_id}\",\"output_index\":{out_idx},\"arguments\":\"{args_esc}\"}}\n\n\
                     event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{out_idx},\"item\":{{\"id\":\"{item_id}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"{call_id}\",\"name\":\"{fn_esc}\",\"arguments\":\"{args_esc}\"}}}}\n\n"
                ));
                output_items.push(format!(
                    "{{\"id\":\"{item_id}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"{call_id}\",\"name\":\"{fn_esc}\",\"arguments\":\"{args_esc}\"}}"
                ));
            }
            done_ev.push_str(&format!(
                "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"{model_esc}\",\"output\":[{}],\"usage\":{{\"input_tokens\":{prompt_tokens},\"output_tokens\":{comp_tokens},\"total_tokens\":{}}}}}}}\n\n",
                output_items.join(","),
                prompt_tokens + comp_tokens
            ));
        } else {
            done_ev.push_str(&format!(
                "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"{model_esc}\",\"output\":[{{\"id\":\"msg-hsf\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{text_esc}\"}}]}}],\"usage\":{{\"input_tokens\":{prompt_tokens},\"output_tokens\":{comp_tokens},\"total_tokens\":{}}}}}}}\n\n",
                prompt_tokens + comp_tokens
            ));
        }
        let _ = stream.write_all(done_ev.as_bytes());
        let _ = stream.flush();
    } else {
        let fast_greedy =
            sampler.temperature <= 0.0 && (sampler.repetition_penalty - 1.0).abs() < 1e-6;
        let mut gen_ids = Vec::new();
        if fast_greedy && max_tokens > 0 && kv.len < state.model.config().max_seq_len {
            let first_tok = pick_token(&logits, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
            if !stop_ids.contains(&first_tok) {
                hist.push(first_tok);
                gen_ids.push(first_tok);
                let mut cur_tok = first_tok;
                let max_seq = state.model.config().max_seq_len;
                while gen_ids.len() < max_tokens && kv.len < max_seq {
                    let k = (max_tokens - gen_ids.len()).min(8).min(max_seq - kv.len);
                    let base_kv = kv.len;
                    let gen_start = prompt_tokens.max(hist.len().saturating_sub(GEN_PENALTY_WINDOW)).min(hist.len());
                    if let Some(toks) = state.model.forward_decode_greedy_multi_pen_gpu(cur_tok, k, &hist[gen_start..], gen_pen, &mut kv) {
                        let mut stopped = false;
                        for (idx, &t) in toks.iter().enumerate() {
                            if stop_ids.contains(&t) {
                                kv.len = base_kv + idx + 1;
                                stopped = true;
                                break;
                            }
                            hist.push(t);
                            gen_ids.push(t);
                            cur_tok = t;
                        }
                        if stopped {
                            break;
                        }
                    } else {
                        let Ok(nl) = state.model.forward_infer(&[cur_tok], &mut kv) else { break };
                        let t = pick_token(&nl, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                        if stop_ids.contains(&t) { break; }
                        hist.push(t);
                        gen_ids.push(t);
                        cur_tok = t;
                    }
                }
            }
        } else {
            for step in 0..max_tokens {
                if kv.len >= state.model.config().max_seq_len {
                    break;
                }
                let next_tok = pick_token(&logits, &hist, prompt_tokens, &sampler, gen_pen, &mut rng);
                if stop_ids.contains(&next_tok) {
                    break;
                }
                hist.push(next_tok);
                gen_ids.push(next_tok);
                if step + 1 >= max_tokens || kv.len >= state.model.config().max_seq_len {
                    break;
                }
                let Ok(next_logits) = state.model.forward_infer(&[next_tok], &mut kv) else {
                    break;
                };
                logits = next_logits;
            }
        }
        let raw_text = state.tok.decode(&gen_ids);
        if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
            let _ = std::fs::write(std::path::Path::new(&dir).join("last_output.txt"), &raw_text);
        }
        let parsed = template::parse_assistant_output(&raw_text);
        let text_esc = json_escape(&parsed.content);
        let comp_tokens = gen_ids.len();
        let resolved_calls =
            resolve_responses_tool_calls(&parsed, has_attempt_completion, has_ask_followup);

        let mut output_items: Vec<String> = Vec::new();
        if resolved_calls.is_empty() || !parsed.content.is_empty() {
            output_items.push(format!(
                "{{\"id\":\"msg-hsf\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{text_esc}\"}}]}}"
            ));
        }
        for (idx, tc) in resolved_calls.iter().enumerate() {
            output_items.push(format!(
                "{{\"id\":\"fc-hsf-{idx}\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"{}\",\"name\":\"{}\",\"arguments\":\"{}\"}}",
                json_escape(&tc.id),
                json_escape(&tc.name),
                json_escape(&tc.arguments)
            ));
        }
        let resp_body = format!(
            "{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"{model_esc}\",\"output\":[{}],\"output_text\":\"{text_esc}\",\"usage\":{{\"input_tokens\":{prompt_tokens},\"output_tokens\":{comp_tokens},\"total_tokens\":{}}}}}",
            output_items.join(","),
            prompt_tokens + comp_tokens
        );
        write_http_json(stream, "200 OK", &resp_body);
    }
}

fn build_vocab_table(tok: &Tokenizer) -> Vec<String> {
    let n = tok.vocab_size();
    let mut vocab = Vec::with_capacity(n);
    for id in 0..n {
        vocab.push(tok.decode(&[id as i32]));
    }
    vocab
}

fn handle_chat_completions(stream: &mut TcpStream, state: &ServeState, body: &str) {
    let Ok(json) = parse_json(body) else {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };

    let response_format = match json.get("response_format") {
        Some(rf) => match ResponseFormat::parse(rf) {
            Ok(parsed) => parsed,
            Err(e) => {
                write_http_json(
                    stream,
                    "400 Bad Request",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return;
            }
        },
        None => ResponseFormat::Text,
    };

    let dialect = state.active_dialect();
    let messages = json.get("messages").and_then(JsonValue::as_arr).unwrap_or(&[]);
    let tools: &[JsonValue] = json
        .get("tools")
        .and_then(JsonValue::as_arr)
        .unwrap_or(&[]);
    let norm_messages = normalize_chat_messages(messages);

    let mut extra_sys_parts: Vec<String> = Vec::new();
    if let Some(ref idx) = state.rag {
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(JsonValue::as_str) == Some("user"))
            .map(|m| engine::extract_content_and_images(m.get("content")).0)
            .unwrap_or_default();
        if !last_user.is_empty() {
            let min_score = rag_min_score();
            let (ctx, best) = idx.format_context_min(&last_user, state.rag_top_k.max(1), 1500, min_score);
            if ctx.is_empty() {
                eprintln!("[Helium Serve] chat RAG skipped (best={best:.3} < min={min_score:.3})");
            } else {
                eprintln!("[Helium Serve] chat RAG injected {} bytes (best={best:.3})", ctx.len());
                extra_sys_parts.push(ctx);
            }
        }
    }
    if let Some(guidance) = response_format.prompt_guidance() {
        extra_sys_parts.push(guidance);
    }
    let extra_sys = if extra_sys_parts.is_empty() {
        None
    } else {
        Some(extra_sys_parts.join("\n\n"))
    };
    let prompt = template::format_prompt(dialect, &norm_messages, tools, extra_sys.as_deref());
    let prompt = template::apply_thinking_switch(dialect, prompt, template::enable_thinking_flag(&json));
    if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
        // same debug hook as /v1/responses: lets train/serve parity be checked for chat requests too
        let _ = std::fs::write(std::path::Path::new(&dir).join("last_prompt.txt"), &prompt);
    }
    let max_tokens = json
        .get("max_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(512);
    let has_tools_param = json
        .get("tools")
        .and_then(JsonValue::as_arr)
        .is_some_and(|a| !a.is_empty());
    let default_temp = if has_tools_param { 0.1 } else { 0.7 };
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(default_temp) as f32;
    let top_p = json
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    // No prompt-inclusive repetition penalty by default (the core default 1.05 penalised prompt text and, at
    // temperature > 0, every Roo Code request); use the opt-in generation-only `repetition_penalty` instead.
    let sampler = SamplerConfig {
        temperature,
        top_p,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let gen_pen = gen_repetition_penalty(&json);

    let _infer_guard = dense_infer_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut kv = KvCache::new(state.model.config());
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut rng = Rng::new(seed);

    // Collect multimodal image attachments across messages in exact ChatML placeholder order.
    let mut images: Vec<ImageInput> = Vec::new();
    for m in messages {
        let (_, msg_imgs) = engine::extract_content_and_images(m.get("content"));
        images.extend(msg_imgs);
    }

    let (mut history, prompt_tokens, mut logits) = if let (Some(vision), false) =
        (state.vision_encoder(), images.is_empty())
    {
        let mut vis_tensors = Vec::with_capacity(images.len());
        for img in &images {
            match img.encode_with(vision) {
                Ok(t) => vis_tensors.push(t),
                Err(e) => {
                    write_http_json(
                        stream,
                        "400 Bad Request",
                        &format!("{{\"error\":\"image encode failed: {}\"}}", json_escape(&e)),
                    );
                    return;
                }
            }
        }
        let vis_slices: Vec<&[f32]> = vis_tensors.iter().map(|t| t.data.as_slice()).collect();

        // Split formatted ChatML prompt on "<|image|>" markers and splice visual embeddings.
        const IMAGE_PAD_SENTINEL: usize = usize::MAX;
        let mut tokens_with_pads: Vec<usize> = Vec::new();
        let mut text_history: Vec<i32> = Vec::new();
        let segments: Vec<&str> = prompt.split("<|image|>").collect();
        for (idx, seg) in segments.iter().enumerate() {
            if !seg.is_empty() {
                let toks = state.tok.encode(seg);
                text_history.extend_from_slice(&toks);
                tokens_with_pads.extend(toks.into_iter().map(|t| t.max(0) as usize));
            }
            if idx + 1 < segments.len() {
                tokens_with_pads.push(IMAGE_PAD_SENTINEL);
            }
        }

        let (embeds, seq_len) = match state.model.build_multimodal_embeddings(
            &tokens_with_pads,
            IMAGE_PAD_SENTINEL,
            &vis_slices,
        ) {
            Ok(v) => v,
            Err(e) => {
                write_http_json(
                    stream,
                    "400 Bad Request",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return;
            }
        };
        let Ok(prefill_logits) = state.model.forward_infer_embeddings(&embeds, seq_len, &mut kv) else {
            write_http_json(stream, "500 Internal Server Error", "{\"error\":\"inference failed\"}");
            return;
        };
        (text_history, seq_len, prefill_logits)
    } else {
        let mut hist = state.tok.encode(&prompt);
        let max_ctx = state.model.config().max_seq_len.saturating_sub(1).max(1);
        if hist.len() > max_ctx {
            let drop_n = hist.len() - max_ctx;
            hist.drain(0..drop_n);
        }
        if hist.is_empty() {
            hist.push(state.tok.bos_id());
        }
        let pt = hist.len();
        eprintln!("[Helium Serve] prefilling {pt} tokens (stream={is_stream}, max_tokens={max_tokens})...");
        let t_pre = std::time::Instant::now();
        let prefill_logits = match state.model.forward_infer(&hist, &mut kv) {
            Ok(l) => {
                eprintln!("[Helium Serve] prefill done ({pt} tok in {:.2}s)", t_pre.elapsed().as_secs_f64());
                l
            }
            Err(e) => {
                eprintln!("[Helium Serve] prefill error (tokens={pt}): {e}");
                write_http_json(
                    stream,
                    "500 Internal Server Error",
                    &format!("{{\"error\":{{\"message\":\"inference failed: {}\",\"type\":\"server_error\"}}}}", json_escape(&e)),
                );
                return;
            }
        };
        (hist, pt, prefill_logits)
    };

    let stop_ids = template::stop_token_ids(dialect, &state.tok);
    let mut constraint = JsonConstraint::from_response_format(&response_format);
    let vocab = if constraint.is_some() {
        Some(build_vocab_table(&state.tok))
    } else {
        None
    };

    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let mut pending = String::new();
        let mut buffering_structured = false;
        let emit_content = |stream: &mut TcpStream, model_id: &str, text: &str| -> bool {
            if text.is_empty() {
                return true;
            }
            let chunk = format!(
                "data: {{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(model_id),
                json_escape(text)
            );
            let ok = stream.write_all(chunk.as_bytes()).is_ok();
            let _ = stream.flush();
            ok
        };
        let emit_reasoning = |stream: &mut TcpStream, model_id: &str, text: &str| -> bool {
            if text.is_empty() {
                return true;
            }
            let chunk = format!(
                "data: {{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(model_id),
                json_escape(text)
            );
            let ok = stream.write_all(chunk.as_bytes()).is_ok();
            let _ = stream.flush();
            ok
        };

        for _ in 0..max_tokens {
            if kv.len >= state.model.config().max_seq_len {
                break;
            }
            if let (Some(c), Some(v)) = (&constraint, &vocab) {
                c.mask_logits(v, &mut logits);
            }
            let next_tok = pick_token(&logits, &history, prompt_tokens, &sampler, gen_pen, &mut rng);
            if stop_ids.contains(&next_tok) {
                break;
            }
            history.push(next_tok);
            let piece = state.tok.decode(&[next_tok]);
            if let Some(ref mut c) = constraint {
                c.advance(&piece);
            }
            pending.push_str(&piece);

            if !buffering_structured {
                if pending.contains("<|tool_call|>")
                    || pending.contains("<tool_call>")
                    || pending.contains("<｜tool▁call")
                    || pending.contains("[TOOL_CALLS]")
                    || pending.contains("<|python_tag|>")
                    || pending.contains("<think>")
                    || pending.contains("<|thought|>")
                {
                    buffering_structured = true;
                } else if !pending.ends_with('<')
                    && !pending.ends_with('[')
                    && !pending.contains("<|")
                    && !pending.contains("<t")
                    && !pending.contains("<｜")
                    && !pending.contains("[T")
                {
                    if !emit_content(stream, &state.model_id, &pending) {
                        return;
                    }
                    pending.clear();
                }
            }
            if constraint
                .as_ref()
                .is_some_and(JsonConstraint::is_finished_delimited)
            {
                break;
            }
            let Ok(next_logits) = state.model.forward_infer(&[next_tok], &mut kv) else {
                break;
            };
            logits = next_logits;
        }

        let parsed = template::parse_assistant_output(&pending);
        if let Some(ref reasoning) = parsed.reasoning {
            let _ = emit_reasoning(stream, &state.model_id, reasoning);
        }
        if !parsed.content.is_empty() {
            let _ = emit_content(stream, &state.model_id, &parsed.content);
        }

        let finish_reason = if !parsed.tool_calls.is_empty() {
            let tc_items: Vec<String> = parsed
                .tool_calls
                .iter()
                .enumerate()
                .map(|(idx, tc)| {
                    format!(
                        "{{\"index\":{idx},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                        json_escape(&tc.id),
                        json_escape(&tc.name),
                        json_escape(&tc.arguments)
                    )
                })
                .collect();
            let tc_chunk = format!(
                "data: {{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&state.model_id),
                tc_items.join(",")
            );
            let _ = stream.write_all(tc_chunk.as_bytes());
            let _ = stream.flush();
            "tool_calls"
        } else {
            "stop"
        };

        let done_chunk = format!(
            "data: {{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\ndata: [DONE]\n\n",
            json_escape(&state.model_id)
        );
        let _ = stream.write_all(done_chunk.as_bytes());
        let _ = stream.flush();
    } else {
        let mut gen_toks = Vec::new();
        for _ in 0..max_tokens {
            if kv.len >= state.model.config().max_seq_len {
                break;
            }
            if let (Some(c), Some(v)) = (&constraint, &vocab) {
                c.mask_logits(v, &mut logits);
            }
            let next_tok = pick_token(&logits, &history, prompt_tokens, &sampler, gen_pen, &mut rng);
            if stop_ids.contains(&next_tok) {
                break;
            }
            history.push(next_tok);
            gen_toks.push(next_tok);
            if let Some(ref mut c) = constraint {
                let piece = state.tok.decode(&[next_tok]);
                c.advance(&piece);
                if c.is_finished_delimited() {
                    break;
                }
            }
            let Ok(next_logits) = state.model.forward_infer(&[next_tok], &mut kv) else {
                break;
            };
            logits = next_logits;
        }
        let completion = state.tok.decode(&gen_toks);
        let parsed = template::parse_assistant_output(&completion);
        let reasoning_json = match &parsed.reasoning {
            Some(r) => format!(",\"reasoning_content\":\"{}\"", json_escape(r)),
            None => String::new(),
        };
        let resp = if !parsed.tool_calls.is_empty() {
            let content_json = if parsed.content.is_empty() {
                "null".to_string()
            } else {
                format!("\"{}\"", json_escape(&parsed.content))
            };
            let tc_items: Vec<String> = parsed
                .tool_calls
                .iter()
                .map(|tc| {
                    format!(
                        "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                        json_escape(&tc.id),
                        json_escape(&tc.name),
                        json_escape(&tc.arguments)
                    )
                })
                .collect();
            format!(
                "{{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reasoning_json},\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&state.model_id),
                tc_items.join(","),
                prompt_tokens,
                gen_toks.len(),
                prompt_tokens + gen_toks.len()
            )
        } else {
            format!(
                "{{\"id\":\"chatcmpl-hsf\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{reasoning_json}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&state.model_id),
                json_escape(&parsed.content),
                prompt_tokens,
                gen_toks.len(),
                prompt_tokens + gen_toks.len()
            )
        };
        write_http_json(stream, "200 OK", &resp);
    }
}

fn handle_completions(stream: &mut TcpStream, state: &ServeState, body: &str) {
    let Ok(json) = parse_json(body) else {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };
    let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
    let max_tokens = json.get("max_tokens").and_then(JsonValue::as_usize).unwrap_or(128);
    let temperature = json.get("temperature").and_then(JsonValue::as_f64).unwrap_or(0.7) as f32;
    let sampler = SamplerConfig {
        temperature,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let gen_pen = gen_repetition_penalty(&json);

    let mut history = state.tok.encode(prompt);
    if history.is_empty() {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"empty prompt\"}");
        return;
    }
    let prompt_tokens = history.len();
    let _infer_guard = dense_infer_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut kv = KvCache::new(state.model.config());
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut rng = Rng::new(seed);
    let Ok(mut logits) = state.model.forward_infer(&history, &mut kv) else {
        write_http_json(stream, "500 Internal Server Error", "{\"error\":\"inference failed\"}");
        return;
    };
    let eos = state.tok.eos_id();
    let mut gen_toks = Vec::new();
    for _ in 0..max_tokens {
        if kv.len >= state.model.config().max_seq_len {
            break;
        }
        let next_tok = pick_token(&logits, &history, prompt_tokens, &sampler, gen_pen, &mut rng);
        if next_tok == eos {
            break;
        }
        history.push(next_tok);
        gen_toks.push(next_tok);
        let Ok(next_logits) = state.model.forward_infer(&[next_tok], &mut kv) else {
            break;
        };
        logits = next_logits;
    }
    let text = state.tok.decode(&gen_toks);
    let resp = format!(
        "{{\"id\":\"cmpl-hsf\",\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_escape(&state.model_id),
        json_escape(&text),
        prompt_tokens,
        gen_toks.len(),
        prompt_tokens + gen_toks.len()
    );
    write_http_json(stream, "200 OK", &resp);
}

/// Parse an OpenAI `POST /v1/embeddings` request body (`"input": "str"` or `"input": ["s1", "s2"]`).
pub(crate) fn parse_embedding_inputs(body: &str) -> Result<Vec<String>, String> {
    let json = parse_json(body).map_err(|_| "invalid JSON".to_string())?;
    match json.get("input") {
        Some(JsonValue::Str(s)) => Ok(vec![s.clone()]),
        Some(JsonValue::Array(arr)) => {
            if arr.is_empty() {
                return Err("input array must not be empty".into());
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    JsonValue::Str(s) => out.push(s.clone()),
                    _ => return Err("input array elements must be strings".into()),
                }
            }
            Ok(out)
        }
        _ => Err("missing or invalid input (expected string or array of strings)".into()),
    }
}

/// Format an OpenAI `POST /v1/embeddings` JSON response body.
pub(crate) fn format_embeddings_response(
    model_id: &str,
    embeddings: &[Vec<f32>],
    total_tokens: usize,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(128 + embeddings.len() * 512);
    out.push_str("{\"object\":\"list\",\"data\":[");
    for (idx, vec) in embeddings.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(&mut out, "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":[");
        for (j, &v) in vec.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let safe = if v.is_finite() { v } else { 0.0 };
            let _ = write!(&mut out, "{safe}");
        }
        out.push_str("]}");
    }
    let _ = write!(
        &mut out,
        "],\"model\":\"{}\",\"usage\":{{\"prompt_tokens\":{total_tokens},\"total_tokens\":{total_tokens}}}}}",
        json_escape(model_id)
    );
    out
}

fn handle_embeddings(stream: &mut TcpStream, state: &ServeState, body: &str) {
    let inputs = match parse_embedding_inputs(body) {
        Ok(v) => v,
        Err(e) => {
            write_http_json(
                stream,
                "400 Bad Request",
                &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
            );
            return;
        }
    };

    let max_seq_len = state.model.config().max_seq_len;
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;

    for text in &inputs {
        let mut toks = state.tok.encode(text);
        if toks.is_empty() {
            write_http_json(stream, "400 Bad Request", "{\"error\":\"empty input\"}");
            return;
        }
        if toks.len() > max_seq_len {
            toks.truncate(max_seq_len);
        }
        total_tokens += toks.len();
        let usize_toks: Vec<usize> = toks.into_iter().map(|t| t.max(0) as usize).collect();
        match state.model.forward_hidden_pooled(&usize_toks) {
            Ok(vec) => vectors.push(vec),
            Err(e) => {
                write_http_json(
                    stream,
                    "500 Internal Server Error",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return;
            }
        }
    }

    let resp = format_embeddings_response(&state.model_id, &vectors, total_tokens);
    write_http_json(stream, "200 OK", &resp);
}

/// Start blocking OpenAI-compatible HTTP + SSE server on `addr` (e.g., `"127.0.0.1:8080"`).
pub fn serve(addr: &str, state: ServeState) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let state = Arc::new(state);
    let dialect = state.active_dialect();
    println!(
        "[Helium Serve] Listening on http://{addr} (model={}, dialect={}, quant={}, backend={}, params={})",
        state.model_id,
        dialect.as_str(),
        state.model.quant_label(),
        helium_kernels::backend_name(),
        state.model.config().param_count()
    );
    println!("  OpenAI Base URL: http://{addr}/v1");

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        std::thread::spawn(move || handle_client(stream, st));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repetition_penalty_counts_each_token_once() {
        // 30 repeats of `"` (id 1) in recent history must not divide its logit by 1.05^30 (~4.3x)
        let cfg = SamplerConfig { temperature: 1.0, top_k: 1, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.05 };
        let mut rng = Rng::new(3);
        let logits = vec![0.0, 10.0, 9.8];
        let hist: Vec<i32> = std::iter::repeat_n(1, 30).collect();
        // once-per-token: 10/1.05 = 9.52 < 9.8 -> token 2; per-occurrence would also pick 2, so check the margin case
        assert_eq!(sample_token(&logits, &hist, &cfg, &mut rng), 2);
        let logits2 = vec![0.0, 10.0, 9.0];
        // once-per-token: 9.52 > 9.0 -> keeps the repeated JSON token; per-occurrence (2.3) would have lost it
        assert_eq!(sample_token(&logits2, &hist, &cfg, &mut rng), 1);
    }

    #[test]
    fn test_generation_penalty_breaks_greedy_loop_and_spares_prompt() {
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.05 };
        let mut rng = Rng::new(1);
        // token 7 slightly ahead of token 3: plain greedy repeats 7 forever (the 7B "0x0000000N" loop)
        let logits = vec![0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 10.0];
        let prompt = vec![1, 2];
        let mut hist = prompt.clone();
        for _ in 0..3 {
            let t = pick_token(&logits, &hist, prompt.len(), &greedy, None, &mut rng);
            hist.push(t);
        }
        assert_eq!(&hist[2..], &[7, 7, 7], "no penalty = unchanged greedy behaviour (sampler penalty ignored by greedy)");
        // opt-in penalty: once 7 was generated, 10/1.2 = 8.33 < 9, so greedy moves on to 3
        let mut hist = prompt.clone();
        hist.push(pick_token(&logits, &hist, prompt.len(), &greedy, Some(1.2), &mut rng));
        hist.push(pick_token(&logits, &hist, prompt.len(), &greedy, Some(1.2), &mut rng));
        assert_eq!(&hist[2..], &[7, 3]);
        // prompt tokens are never penalized: 7 in the prompt only, generation still picks 7
        let hist2 = vec![7, 7, 7];
        assert_eq!(pick_token(&logits, &hist2, hist2.len(), &greedy, Some(1.2), &mut rng), 7);
    }

    #[test]
    fn test_generation_penalty_request_and_server_default() {
        set_serve_repetition_penalty(None);
        let j = |s: &str| parse_json(s).unwrap();
        assert_eq!(gen_repetition_penalty(&j(r#"{"model":"x"}"#)), None, "default: off");
        assert_eq!(gen_repetition_penalty(&j(r#"{"repetition_penalty":1.0}"#)), None, "1.0 = off");
        assert_eq!(gen_repetition_penalty(&j(r#"{"repetition_penalty":1.15}"#)), Some(1.15));
        assert_eq!(gen_repetition_penalty(&j(r#"{"repetition_penalty":9}"#)), Some(2.0), "clamped");
        set_serve_repetition_penalty(Some(1.1));
        assert_eq!(gen_repetition_penalty(&j(r#"{"model":"x"}"#)), Some(1.1), "server default applies");
        assert_eq!(gen_repetition_penalty(&j(r#"{"repetition_penalty":1.3}"#)), Some(1.3), "request overrides");
        set_serve_repetition_penalty(None);
    }

    #[test]
    fn test_format_chatml_and_escape() {
        let j = parse_json(r#"{"messages":[{"role":"system","content":"hi"},{"role":"user","content":"2+2?"}]}"#).unwrap();
        let msgs = j.get("messages").and_then(JsonValue::as_arr).unwrap();
        let chatml = format_chatml(msgs);
        assert!(chatml.contains("<|im_start|>system\nhi<|im_end|>"));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));
        assert_eq!(json_escape("a\"b\nc"), "a\\\"b\\nc");
    }

    #[test]
    fn test_format_chatml_with_tools() {
        let j = parse_json(
            r#"{"messages":[{"role":"user","content":"list files"}],"tools":[{"type":"function","function":{"name":"list_dir","description":"list directory","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}"#,
        )
        .unwrap();
        let msgs = j.get("messages").and_then(JsonValue::as_arr).unwrap();
        let tools = j.get("tools").and_then(JsonValue::as_arr);
        let chatml = format_chatml_with_tools(msgs, tools);
        assert!(chatml.contains("<|im_start|>system\n"));
        assert!(chatml.contains("list_dir(path)"));
        assert!(chatml.contains("<|tool_call|>"));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));

        // Multi-turn OpenAI assistant.tool_calls + role: "tool" -> HSF <|tool_result|>
        let mt = parse_json(
            r#"{"messages":[{"role":"user","content":"read Cargo.toml"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"Cargo.toml\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"[package]"}]}"#,
        )
        .unwrap();
        let mt_msgs = mt.get("messages").and_then(JsonValue::as_arr).unwrap();
        let mt_prompt = format_chatml_with_tools(mt_msgs, tools);
        assert!(mt_prompt.contains("<|tool_call|>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}<|/tool_call|>"));
        assert!(mt_prompt.contains("<|tool_result|>\n[package]\n<|/tool_result|>"));
    }

    #[test]
    fn test_extract_tool_call_flat_nested_and_fallback() {
        let (n1, _) = extract_serve_tool_call(
            r#"<|tool_call|>{"name":"read_file","arguments":{"path":"Cargo.toml"}}<|/tool_call|>"#,
        )
        .unwrap();
        assert_eq!(n1, "read_file");

        let (n2, _) = extract_serve_tool_call(
            r#"<|tool_call|>{"name":"list_dir","path":"crates"}<|/tool_call|>"#,
        )
        .unwrap();
        assert_eq!(n2, "list_dir");

        let (n3, _) = extract_serve_tool_call(
            r#"<|tool_call|>{"name":"grep_search","path":"crates"noise}<|/tool_call|>"#,
        )
        .unwrap();
        assert_eq!(n3, "grep_search");

        let (n4, _) = extract_serve_tool_call(
            r#"<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>"#,
        )
        .unwrap();
        assert_eq!(n4, "bash");
    }

    fn tiny_transformer_and_tok() -> (Transformer, Tokenizer) {
        let tok = Tokenizer::Helium(helium_tokenizer::BpeTokenizer::byte_level());
        let cfg = ModelConfig {
            dim: 32,
            hidden_dim: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 64,
            ..ModelConfig::nano(tok.vocab_size())
        };
        let model = Transformer::new(cfg, 42).expect("tiny transformer init");
        (model, tok)
    }

    fn send_http_request(state: Arc<ServeState>, raw_req: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let server_thread = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept client");
            handle_client(stream, state);
        });

        let mut client = TcpStream::connect(addr).expect("connect to test server");
        client.write_all(raw_req.as_bytes()).expect("write request");
        client.flush().unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read response");
        server_thread.join().expect("server thread panicked");
        resp
    }

    fn split_http_response(raw: &str) -> (&str, &str) {
        let (head, body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
        let status_line = head.lines().next().unwrap_or("");
        (status_line, body)
    }

    #[test]
    fn test_serve_model_fp32_q8_q4_labels_and_forward() {
        let (tf, tok) = tiny_transformer_and_tok();
        let q8 = QuantizedTransformer::from_transformer(&tf);
        let q4 = QuantizedTransformer::from_transformer_q4(&tf);

        let models = [
            (ServeModel::Fp32(tf), "fp32"),
            (ServeModel::Q8(q8), "q8_0"),
            (ServeModel::Q4(q4), "q4_0"),
        ];

        let prompt_ids = tok.encode("hello");
        assert!(!prompt_ids.is_empty());

        for (m, expected_label) in models {
            assert_eq!(m.quant_label(), expected_label);
            assert_eq!(m.config().vocab_size, tok.vocab_size());
            let mut kv = KvCache::new(m.config());
            let logits = m.forward_infer(&prompt_ids, &mut kv).expect("forward_infer");
            assert_eq!(logits.len(), tok.vocab_size());
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logits for {expected_label}"
            );
        }
    }

    #[test]
    fn test_http_endpoints_health_models_404_400_and_completions() {
        let (tf, tok) = tiny_transformer_and_tok();
        let state = Arc::new(ServeState {
            model: ServeModel::Q8(QuantizedTransformer::from_transformer(&tf)),
            tok,
            model_id: "helium-test-tiny".to_string(),
            rag: None,
            rag_top_k: 3,
        });

        // 1. GET /health -> 200 OK
        let raw = send_http_request(
            Arc::clone(&state),
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid health JSON");
        assert_eq!(j.get("status").and_then(JsonValue::as_str), Some("ok"));
        assert!(j.get("params").and_then(JsonValue::as_usize).unwrap_or(0) > 0);

        // 2. GET /v1/models -> 200 OK with model_id
        let raw = send_http_request(
            Arc::clone(&state),
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid models JSON");
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("list"));
        let data = j.get("data").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(
            data[0].get("id").and_then(JsonValue::as_str),
            Some("helium-test-tiny")
        );

        // 3. GET /unknown -> 404 Not Found
        let raw = send_http_request(
            Arc::clone(&state),
            "GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("404 Not Found"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid 404 JSON");
        assert_eq!(j.get("error").and_then(JsonValue::as_str), Some("not found"));

        // 4. POST /v1/chat/completions with invalid JSON -> 400 Bad Request
        let bad_body = "{not valid json";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{bad_body}",
            bad_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("400 Bad Request"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid 400 JSON");
        assert_eq!(j.get("error").and_then(JsonValue::as_str), Some("invalid JSON"));

        // 5. Valid POST /v1/completions -> 200 OK JSON response
        let comp_body = r#"{"prompt":"fn main()","max_tokens":4,"temperature":0.0}"#;
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{comp_body}",
            comp_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid completions JSON");
        assert_eq!(
            j.get("object").and_then(JsonValue::as_str),
            Some("text_completion")
        );
        assert_eq!(
            j.get("model").and_then(JsonValue::as_str),
            Some("helium-test-tiny")
        );
        let choices = j.get("choices").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(choices.len(), 1);
        assert!(choices[0].get("text").and_then(JsonValue::as_str).is_some());
        assert_eq!(
            choices[0].get("finish_reason").and_then(JsonValue::as_str),
            Some("stop")
        );
        let usage = j.get("usage").unwrap();
        assert!(usage.get("prompt_tokens").and_then(JsonValue::as_usize).unwrap_or(0) > 0);

        // 6. POST /v1/completions with empty prompt -> 400 Bad Request
        let empty_comp = r#"{"prompt":"","max_tokens":4}"#;
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{empty_comp}",
            empty_comp.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("400 Bad Request"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid empty-prompt 400 JSON");
        assert_eq!(j.get("error").and_then(JsonValue::as_str), Some("empty prompt"));

        // 7. Unsupported HTTP method -> 405 Method Not Allowed & OPTIONS -> 204 No Content
        let raw = send_http_request(
            Arc::clone(&state),
            "DELETE /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let (status, _) = split_http_response(&raw);
        assert!(status.contains("405 Method Not Allowed"), "unexpected status: {status}");

        let raw = send_http_request(
            Arc::clone(&state),
            "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let (status, _) = split_http_response(&raw);
        assert!(status.contains("204 No Content"), "unexpected status: {status}");

        // 8. Valid POST /v1/chat/completions (non-streaming + SSE streaming)
        let chat_body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0.0}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{chat_body}",
            chat_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(body).expect("valid chat completion JSON");
        assert_eq!(
            j.get("object").and_then(JsonValue::as_str),
            Some("chat.completion")
        );

        let stream_body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"temperature":0.0,"stream":true}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{stream_body}",
            stream_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        assert!(raw.starts_with("HTTP/1.1 200 OK"));
        assert!(raw.contains("Content-Type: text/event-stream"));
        assert!(raw.contains("data: [DONE]"));
    }

    #[test]
    fn test_http_chat_completions_response_format_constrained() {
        let tok = Tokenizer::Helium(helium_tokenizer::BpeTokenizer::byte_level());
        let cfg = ModelConfig {
            dim: 32,
            hidden_dim: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 256,
            ..ModelConfig::nano(tok.vocab_size())
        };
        let tf = Transformer::new(cfg, 42).expect("tiny transformer init");
        let state = Arc::new(ServeState {
            model: ServeModel::Fp32(tf),
            tok,
            model_id: "helium-test-json".to_string(),
            rag: None,
            rag_top_k: 3,
        });

        // 1. json_object forces first non-whitespace char to be '{'
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":12,"temperature":0.0,"response_format":{"type":"json_object"}}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(resp_body).expect("valid response JSON");
        let content = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap();
        assert!(
            content.trim_start().starts_with('{'),
            "expected constrained json_object to start with '{{', got: {content:?}"
        );

        // 2. json_schema with strict properties forces valid prefix
        let body = r#"{"messages":[{"role":"user","content":"ok"}],"max_tokens":12,"temperature":0.0,"response_format":{"type":"json_schema","json_schema":{"name":"flag","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}");
        let j = parse_json(resp_body).expect("valid response JSON");
        let content = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap();
        let schema_val = parse_json(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut check = JsonConstraint::new(JsonSchema::from_json(&schema_val).unwrap());
        assert!(
            check.advance_checked(content),
            "constrained output violated schema prefix: {content:?}"
        );

        // 3. Invalid response_format -> 400 Bad Request
        let bad_body = r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"bogus"}}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{bad_body}",
            bad_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, _) = split_http_response(&raw);
        assert!(status.contains("400 Bad Request"), "unexpected status: {status}");
    }

    #[test]
    fn test_dense_chat_completions_accepts_multimodal_image_url() {
        let (tf, tok) = tiny_transformer_and_tok();
        let state = Arc::new(ServeState {
            model: ServeModel::Fp32(tf),
            tok,
            model_id: "helium-vlm-tiny".to_string(),
            rag: None,
            rag_top_k: 3,
        });

        let img = vision::RgbImage::new(2, 2, vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]).unwrap();
        let uri = format!("data:image/bmp;base64,{}", vision::encode_base64(&img.to_bmp()));
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"Describe:"}},{{"type":"image_url","image_url":{{"url":"{uri}","detail":"low"}}}}]}}],"max_tokens":4,"temperature":0.0}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let raw = send_http_request(state, &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}, body: {resp_body}");
        let j = parse_json(resp_body).expect("valid response JSON");
        assert!(j.get("choices").and_then(JsonValue::as_arr).is_some());
    }

    #[test]
    fn test_http_chat_completions_vlm_jpeg_splicing() {
        let tok = Tokenizer::Helium(helium_tokenizer::BpeTokenizer::byte_level());
        let cfg = ModelConfig {
            dim: 32,
            hidden_dim: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 256,
            ..ModelConfig::nano(tok.vocab_size())
        };
        let tf = Transformer::new(cfg, 42).expect("tiny transformer init");
        let mut vcfg = vision::VisionConfig::tiny_fixture();
        vcfg.lm_hidden_size = 32; // match LLM dim=32 (produces 4 visual tokens)
        let vision_enc = vision::VisionEncoder::new(vcfg, 7).expect("tiny vision encoder");

        let state = Arc::new(
            ServeState {
                model: ServeModel::Fp32(tf),
                tok,
                model_id: "helium-vlm-jpeg".to_string(),
                rag: None,
                rag_top_k: 3,
            }
            .with_vision_encoder(vision_enc),
        );
        assert!(state.vision_encoder().is_some());

        // Encode an 8x8 RGB image as Baseline JPEG and embed as data:image/jpeg;base64,...
        let mut pixels = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                pixels.push((x * 32) as u8);
                pixels.push((y * 32) as u8);
                pixels.push(180);
            }
        }
        let img = vision::RgbImage::new(8, 8, pixels).unwrap();
        let jpeg_bytes = vision::encode_jpeg_minimal(&img);
        assert_eq!(&jpeg_bytes[..2], &[0xff, 0xd8]);
        let uri = format!("data:image/jpeg;base64,{}", vision::encode_base64(&jpeg_bytes));

        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"What is this?"}},{{"type":"image_url","image_url":{{"url":"{uri}"}}}}]}}],"max_tokens":4,"temperature":0.0}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}, body: {resp_body}");
        let j = parse_json(resp_body).expect("valid response JSON");
        assert!(j.get("choices").and_then(JsonValue::as_arr).is_some());
        let vlm_prompt_tokens = j
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);

        // Compare against text-only request: VLM prompt_tokens must include the 4 spliced visual tokens
        let text_body = r#"{"messages":[{"role":"user","content":"What is this?"}],"max_tokens":4,"temperature":0.0}"#;
        let text_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{text_body}",
            text_body.len()
        );
        let raw_text = send_http_request(state, &text_req);
        let (status_t, resp_t) = split_http_response(&raw_text);
        assert!(status_t.contains("200 OK"), "unexpected status: {status_t}");
        let jt = parse_json(resp_t).expect("valid text response JSON");
        let text_prompt_tokens = jt
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        assert_eq!(
            vlm_prompt_tokens,
            text_prompt_tokens + 4,
            "expected VLM prompt_tokens ({vlm_prompt_tokens}) == text_prompt_tokens ({text_prompt_tokens}) + 4 visual tokens"
        );
    }

    #[test]
    fn test_http_embeddings_single_and_batch_unit_norm() {
        let (tf, tok) = tiny_transformer_and_tok();
        let dim = tf.config.dim;
        let state = Arc::new(ServeState {
            model: ServeModel::Q8(QuantizedTransformer::from_transformer(&tf)),
            tok,
            model_id: "helium-embed-test".to_string(),
            rag: None,
            rag_top_k: 3,
        });

        // 1. Single string input
        let single_body = r#"{"model":"helium-embed-test","input":"superfluid helium"}"#;
        let req = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{single_body}",
            single_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}, body: {resp_body}");
        let j = parse_json(resp_body).expect("valid embeddings JSON");
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("list"));
        assert_eq!(
            j.get("model").and_then(JsonValue::as_str),
            Some("helium-embed-test")
        );
        let data = j.get("data").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0].get("object").and_then(JsonValue::as_str), Some("embedding"));
        assert_eq!(data[0].get("index").and_then(JsonValue::as_usize), Some(0));
        let emb: Vec<f32> = data[0]
            .get("embedding")
            .and_then(JsonValue::as_arr)
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(emb.len(), dim);
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        let usage = j.get("usage").unwrap();
        let pt = usage.get("prompt_tokens").and_then(JsonValue::as_usize).unwrap();
        let tt = usage.get("total_tokens").and_then(JsonValue::as_usize).unwrap();
        assert!(pt > 0);
        assert_eq!(pt, tt);

        // 2. Array of strings input
        let batch_body = r#"{"model":"helium-embed-test","input":["alpha beta","gamma delta epsilon"]}"#;
        let req = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{batch_body}",
            batch_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, resp_body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}, body: {resp_body}");
        let j = parse_json(resp_body).expect("valid batch embeddings JSON");
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("list"));
        let data = j.get("data").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(data.len(), 2);
        for (expected_idx, item) in data.iter().enumerate() {
            assert_eq!(item.get("object").and_then(JsonValue::as_str), Some("embedding"));
            assert_eq!(item.get("index").and_then(JsonValue::as_usize), Some(expected_idx));
            let v: Vec<f32> = item
                .get("embedding")
                .and_then(JsonValue::as_arr)
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(v.len(), dim);
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-4, "expected unit norm at index {expected_idx}, got {n}");
        }
        let batch_usage = j.get("usage").unwrap();
        let bpt = batch_usage.get("prompt_tokens").and_then(JsonValue::as_usize).unwrap();
        let btt = batch_usage.get("total_tokens").and_then(JsonValue::as_usize).unwrap();
        assert!(bpt > pt);
        assert_eq!(bpt, btt);
    }

    #[test]
    fn test_http_responses_endpoint_streaming_and_non_streaming() {
        let tok = Tokenizer::Helium(helium_tokenizer::BpeTokenizer::byte_level());
        let cfg = ModelConfig {
            dim: 32,
            hidden_dim: 64,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 256,
            ..ModelConfig::nano(tok.vocab_size())
        };
        let tf = Transformer::new(cfg, 42).expect("tiny transformer init");
        let state = Arc::new(ServeState {
            model: ServeModel::Q8(QuantizedTransformer::from_transformer(&tf)),
            tok,
            model_id: "qwen3-tiny-test".to_string(),
            rag: None,
            rag_top_k: 3,
        });

        // 1. Non-streaming POST /v1/responses with string input
        let resp_body_req = r#"{"model":"qwen3-tiny-test","instructions":"Be brief.","input":"Say hello","max_output_tokens":4,"temperature":0.0}"#;
        let req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{resp_body_req}",
            resp_body_req.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        let (status, body) = split_http_response(&raw);
        assert!(status.contains("200 OK"), "unexpected status: {status}, body: {body}");
        let j = parse_json(body).expect("valid responses JSON");
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("response"));
        assert_eq!(j.get("status").and_then(JsonValue::as_str), Some("completed"));
        assert_eq!(j.get("model").and_then(JsonValue::as_str), Some("qwen3-tiny-test"));
        let output = j.get("output").and_then(JsonValue::as_arr).unwrap();
        assert!(!output.is_empty());
        assert!(j.get("output_text").and_then(JsonValue::as_str).is_some());
        let usage = j.get("usage").unwrap();
        assert!(usage.get("input_tokens").and_then(JsonValue::as_usize).unwrap_or(0) > 0);

        // 2. Streaming SSE POST /v1/responses with array input + tools
        let stream_req_body = r#"{"model":"qwen3-tiny-test","stream":true,"input":[{"role":"user","content":[{"type":"input_text","text":"List files"}]}],"tools":[{"type":"function","name":"attempt_completion","description":"Finish task","parameters":{"type":"object","properties":{"result":{"type":"string"}},"required":["result"]}}],"max_output_tokens":4,"temperature":0.0}"#;
        let req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{stream_req_body}",
            stream_req_body.len()
        );
        let raw = send_http_request(Arc::clone(&state), &req);
        assert!(raw.starts_with("HTTP/1.1 200 OK"), "unexpected raw: {raw}");
        assert!(raw.contains("Content-Type: text/event-stream"));
        assert!(raw.contains("event: response.created"));
        assert!(raw.contains("event: response.output_text.done"));
        assert!(raw.contains("event: response.completed"));

        // 3. Invalid JSON -> 400 Bad Request
        let bad_req = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n{bad";
        let raw = send_http_request(state, bad_req);
        let (status, _) = split_http_response(&raw);
        assert!(status.contains("400 Bad Request"), "unexpected status: {status}");
    }

    #[test]
    fn test_extract_rag_query_strips_roo_environment_details() {
        let roo = "<task>How does kalloc_type work?</task>\n<environment_details>\n# VSCode Open Tabs\ncrates/x.rs\n</environment_details>";
        assert_eq!(extract_rag_query(roo), "How does kalloc_type work?");
        let no_task = "Explain PPL\n<environment_details>files...</environment_details>";
        assert_eq!(extract_rag_query(no_task), "Explain PPL");
        assert_eq!(extract_rag_query("plain question"), "plain question");
    }

    #[test]
    fn test_format_responses_prompt_injects_rag_for_roo_task() {
        let dir = std::env::temp_dir().join(format!("hsf_rag_resp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("kalloc_type.md"),
            "XNU kalloc_type isolates kernel heap allocations by type signature into randomized bucketed zones.",
        )
        .unwrap();
        std::fs::write(dir.join("vscode.md"), "VSCode Open Tabs lists editor files and terminals.").unwrap();
        let idx = RagIndex::build_from_path(&dir, 1200).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let body = r#"{"instructions":"You are Roo.","input":[{"role":"user","content":[{"type":"input_text","text":"<task>How does kalloc_type isolate the kernel heap?</task>\n<environment_details>VSCode Open Tabs VSCode Open Tabs VSCode Open Tabs</environment_details>"}]}]}"#;
        let json = parse_json(body).unwrap();
        let prompt = format_responses_prompt(&json, ModelDialect::Qwen, Some(&idx), 2);
        assert!(prompt.contains("randomized bucketed zones"), "RAG chunk missing:\n{prompt}");
        let without = format_responses_prompt(&json, ModelDialect::Qwen, None, 2);
        assert!(!without.contains("randomized bucketed zones"));
    }

    #[test]
    fn test_bearer_auth_and_prometheus_metrics() {
        assert!(check_bearer_auth(Some("Bearer secret-123"), None, "secret-123"));
        assert!(check_bearer_auth(Some("bearer secret-123"), None, "secret-123"));
        assert!(check_bearer_auth(None, Some("secret-123"), "secret-123"));
        assert!(!check_bearer_auth(Some("Bearer wrong"), None, "secret-123"));
        assert!(!check_bearer_auth(Some("Basic secret-123"), None, "secret-123"));
        assert!(!check_bearer_auth(None, None, "secret-123"));
        assert!(ct_eq_bytes(b"abc", b"abc"));
        assert!(!ct_eq_bytes(b"abc", b"abd"));
        assert!(!ct_eq_bytes(b"abc", b"ab"));
        let metrics = format_prometheus_metrics();
        assert!(metrics.contains("helium_requests_total"));
        assert!(metrics.contains("helium_requests_auth_failed_total"));
        assert!(metrics.contains("helium_requests_in_flight"));
    }
}
