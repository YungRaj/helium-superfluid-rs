//! `helium moe serve`: OpenAI-compatible server backed by the Qwen3-MoE runtime.
//!
//! The device model lives on ONE worker thread (GPU state is not shared across threads); HTTP threads
//! (helium-serve's `serve_engine`) format the prompt with the model's chat template, send a job to the worker
//! and receive generated tokens in chunks of `stream_chunk` tokens. When multiple requests are queued at once
//! (up to `eng.max_batch`, non-speculative), the worker dynamically batches them into a single `generate_batch`
//! pass and dispatches tokens/finish reasons back to each request's channel cleanly.

use super::chat::{render_tools_system_block, ChatTemplate, MoeTokenizer, Msg, TemplateFamily, ThinkMode, ThinkSplitter};
use super::data::augment_with_rag_min;
use super::engine::Engine;
use helium_core::json::{parse_json, JsonValue};
use helium_core::vision::{decode_base64, RgbImage, VisionConfig, VisionEncoder};
use helium_core::{RagIndex, Rng, SamplerConfig};
use helium_moe::deepseek::DeepSeekV3Model;
use helium_moe::deepseek_gpu::{DeepSeekV3BackendRunner, DeepSeekV3PipeRunner, DeepSeekV4BackendRunner, DeepSeekV4PipeRunner};
use helium_moe::deepseek_v4::DeepSeekV4Model;
use helium_moe::gemma::GemmaModel;
use helium_moe::gemma_gpu::{speculative_generate_gemma, GemmaBackendRunner, GemmaPipeRunner};
use helium_moe::gpu::{Backend, HostBackend, Input, SpeculativeStats};
use helium_moe::{LinearFormat, LoraSet};
use helium_serve::engine::{
    extract_qwen_tool_calls, find_tool_call_open, parse_chat_request, parse_gen_params, parse_responses_request,
    tool_call_open_prefix_keep, write_responses_json, write_responses_sse, ImageInput,
};
use helium_serve::{ChatEngine, ChatRequest, ChatResult, Delta, GenParams, JsonConstraint, ResponseFormat};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Atomic prefix-cache counters shared between the model worker thread and HTTP `/health` handlers.
#[derive(Default)]
pub struct PrefixCacheCounters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub saved_prefill_tokens: AtomicU64,
    pub total_prefill_tokens: AtomicU64,
}

fn sync_prefix_stats<B: Backend>(eng: &Engine<B>, counters: Option<&PrefixCacheCounters>) {
    if let Some(c) = counters {
        let (hits, misses, saved, total) = eng.model.prefix_cache_stats();
        c.hits.store(hits, Ordering::Relaxed);
        c.misses.store(misses, Ordering::Relaxed);
        c.saved_prefill_tokens.store(saved, Ordering::Relaxed);
        c.total_prefill_tokens.store(total, Ordering::Relaxed);
    }
}

pub enum Ev {
    Toks(Vec<i32>),
    Done { finished: bool },
    Err(String),
}

pub struct Job {
    pub prompt: Vec<i32>,
    pub visual_spans: Vec<(usize, Vec<f32>)>,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub response_format: ResponseFormat,
    /// Optional LoRA adapter target (`None` = default, `Some("base")` = base model, `Some(name)` = registered adapter).
    pub adapter: Option<String>,
    pub events: Sender<Ev>,
}

struct ActiveJob {
    ctx: Vec<i32>,
    visual_spans: Vec<(usize, Vec<f32>)>,
    max_new: usize,
    produced: usize,
    sampler: SamplerConfig,
    seed: u64,
    iter: u64,
    response_format: ResponseFormat,
    adapter: Option<String>,
    events: Sender<Ev>,
}

impl ActiveJob {
    fn left(&self) -> usize {
        self.max_new.saturating_sub(self.produced)
    }
}

/// Validate a queued job before admitting it to the active batch so a bad or oversized prompt
/// returns an error cleanly without failing the rest of the batch.
fn admit_job<B: Backend>(eng: &Engine<B>, job: Job) -> Option<ActiveJob> {
    if job.prompt.is_empty() {
        let _ = job.events.send(Ev::Err("empty prompt".into()));
        return None;
    }
    let max_ctx = eng.cfg.max_position_embeddings;
    if job.prompt.len() >= max_ctx {
        let _ = job.events.send(Ev::Err(format!(
            "prompt has {} tokens; context limit is {}",
            job.prompt.len(),
            max_ctx
        )));
        return None;
    }
    let vocab = eng.cfg.vocab_size as i32;
    if let Some(&bad) = job.prompt.iter().find(|&&t| t < 0 || t >= vocab) {
        let _ = job.events.send(Ev::Err(format!("prompt token {bad} out of range (vocab {vocab})")));
        return None;
    }
    let max_new = job.max_new.min(max_ctx - job.prompt.len());
    if max_new == 0 {
        let _ = job.events.send(Ev::Done { finished: false });
        return None;
    }
    Some(ActiveJob {
        ctx: job.prompt,
        visual_spans: job.visual_spans,
        max_new,
        produced: 0,
        sampler: job.sampler,
        seed: job.seed,
        iter: 0,
        response_format: job.response_format,
        adapter: job.adapter,
        events: job.events,
    })
}

fn build_vocab_table(tok: &MoeTokenizer, vocab_size: usize) -> Vec<String> {
    let n = tok.vocab_size().min(vocab_size);
    let mut v: Vec<String> = (0..n).map(|id| tok.decode(&[id as i32])).collect();
    if v.len() < vocab_size {
        v.resize(vocab_size, String::new());
    }
    v
}

/// Run constrained JSON decoding step-by-step on `Engine<B>` using `forward_logits` + `JsonConstraint`.
fn run_constrained_job<B: Backend>(eng: &mut Engine<B>, job: &mut ActiveJob) {
    let Some(mut constraint) = JsonConstraint::from_response_format(&job.response_format) else {
        return;
    };
    let vocab = build_vocab_table(&eng.tok, eng.cfg.vocab_size);
    let mut rng = Rng::new(job.seed);
    let mut finished = false;

    for _ in 0..job.max_new {
        let seq = job.ctx.len();
        if seq > eng.max_seq || seq >= eng.cfg.max_position_embeddings {
            break;
        }
        let toks_u32: Vec<u32> = job.ctx.iter().map(|&t| t as u32).collect();
        let logits = match eng.model.forward_logits(Input::Tokens(&toks_u32), 1, seq) {
            Ok(l) => l,
            Err(e) => {
                let _ = job.events.send(Ev::Err(e));
                return;
            }
        };
        let v = eng.cfg.vocab_size;
        let mut last = logits[logits.len() - v..].to_vec();
        constraint.mask_logits(&vocab, &mut last);
        let next = helium_core::sample_token(&last, &job.ctx, &job.sampler, &mut rng);
        job.ctx.push(next);
        job.produced += 1;
        if job.events.send(Ev::Toks(vec![next])).is_err() {
            return;
        }
        if eng.stops.contains(&next) {
            finished = true;
            break;
        }
        if let Some(tok_str) = vocab.get(next as usize) {
            constraint.advance(tok_str);
        }
        if constraint.is_finished_delimited() {
            finished = true;
            break;
        }
    }
    let _ = job.events.send(Ev::Done { finished });
}

fn apply_job_adapter<B: Backend>(
    eng: &mut Engine<B>,
    adapter: Option<&str>,
    default_lora: Option<&LoraSet>,
) -> Result<(), String> {
    match adapter {
        Some("base") => {
            eng.model.select_lora_adapter(None)?;
            Ok(())
        }
        Some(name) => {
            eng.model.select_lora_adapter(Some(name))?;
            Ok(())
        }
        None => {
            if let Some(def) = default_lora {
                if eng.model.active_adapter_name().is_some() || !eng.model.lora_enabled() {
                    eng.model.set_lora(def)?;
                    eng.model.set_lora_enabled(true);
                }
            } else if !eng.model.registered_adapters().is_empty() {
                eng.model.select_lora_adapter(None)?;
            }
            Ok(())
        }
    }
}

/// Worker loop: runs jobs with continuous / dynamic request batching until every sender is dropped.
#[allow(dead_code)]
pub fn worker_loop<B: Backend>(eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize) {
    worker_loop_with_options(eng, jobs, stream_chunk, None, false);
}

/// Worker loop with optional shared prefix-cache observability counters.
#[allow(dead_code)]
pub fn worker_loop_with_stats<B: Backend>(
    eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize, stats: Option<&PrefixCacheCounters>,
) {
    worker_loop_with_options(eng, jobs, stream_chunk, stats, false);
}

/// Worker loop with optional shared prefix-cache counters and default-adapter preservation.
///
/// Uses true iteration-level continuous batching + chunked prefill ([`helium_moe::gpu::ContinuousBatchSession`])
/// for unconstrained non-speculative requests: KV pages remain resident across SSE streaming chunks,
/// newly arriving requests are admitted mid-decode on the very next iteration, long prompts are
/// chunk-prefilled so active decode streams never stall, and finished/cancelled requests reclaim
/// KV pages immediately.
pub fn worker_loop_with_options<B: Backend>(
    eng: &mut Engine<B>,
    jobs: Receiver<Job>,
    stream_chunk: usize,
    stats: Option<&PrefixCacheCounters>,
    has_default_adapter: bool,
) {
    struct CbJob {
        events: Sender<Ev>,
        pending_toks: Vec<i32>,
    }

    let default_lora = if has_default_adapter && !eng.model.registered_adapters().is_empty() {
        eng.model.lora().ok()
    } else {
        None
    };
    let max_batch = eng.max_batch.max(1);
    let prefill_chunk = std::env::var("HSF_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(512);

    let mut pending: std::collections::VecDeque<ActiveJob> = std::collections::VecDeque::new();
    let mut sess: Option<helium_moe::gpu::ContinuousBatchSession> = None;
    let mut cb_jobs: std::collections::HashMap<usize, CbJob> = std::collections::HashMap::new();
    let mut cb_adapter: Option<Option<String>> = None;
    let mut disconnected = false;

    loop {
        // Block for the first request when completely idle.
        while pending.is_empty() && cb_jobs.is_empty() {
            match jobs.recv() {
                Ok(job) => {
                    if let Some(aj) = admit_job(eng, job) {
                        pending.push_back(aj);
                    }
                }
                Err(_) => return,
            }
        }

        // Non-blocking drain of newly arrived requests on every single iteration so incoming
        // requests join active decode batches immediately (iteration-level continuous batching).
        if !disconnected {
            while pending.len() + cb_jobs.len() < max_batch.saturating_mul(4).max(8) {
                match jobs.try_recv() {
                    Ok(job) => {
                        if let Some(aj) = admit_job(eng, job) {
                            pending.push_back(aj);
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        // If no continuous-batch sequences are live, handle any constrained JSON or speculative job first.
        if cb_jobs.is_empty() {
            if let Some(cidx) = pending.iter().position(|j| !matches!(j.response_format, ResponseFormat::Text)) {
                let mut job = pending.remove(cidx).unwrap();
                sess = None;
                cb_adapter = None;
                if let Err(e) = apply_job_adapter(eng, job.adapter.as_deref(), default_lora.as_ref()) {
                    let _ = job.events.send(Ev::Err(e));
                    continue;
                }
                run_constrained_job(eng, &mut job);
                continue;
            }
            if eng.draft.is_some() {
                let mut job = pending.pop_front().unwrap();
                sess = None;
                cb_adapter = None;
                if let Err(e) = apply_job_adapter(eng, job.adapter.as_deref(), default_lora.as_ref()) {
                    let _ = job.events.send(Ev::Err(e));
                    continue;
                }
                let mut keep = true;
                while keep && job.left() > 0 {
                    let left = job.left();
                    let n = if stream_chunk == 0 { left } else { stream_chunk.min(left) };
                    let seed = job.seed.wrapping_add(job.iter.wrapping_mul(0x9E37_79B9));
                    let res = eng.generate_speculative(&job.ctx, n, &job.sampler, seed).map(|(g, _)| g);
                    job.iter += 1;
                    match res {
                        Ok(g) => {
                            job.produced += g.tokens.len();
                            job.ctx.extend_from_slice(&g.tokens);
                            let done = g.finished || job.produced >= job.max_new || g.tokens.is_empty();
                            if job.events.send(Ev::Toks(g.tokens)).is_err() {
                                keep = false;
                            } else if done {
                                let _ = job.events.send(Ev::Done { finished: g.finished });
                                keep = false;
                            }
                        }
                        Err(e) => {
                            let _ = job.events.send(Ev::Err(e));
                            keep = false;
                        }
                    }
                }
                continue;
            }
        }

        // Admit compatible unconstrained Text jobs into the live ContinuousBatchSession.
        let mut idx = 0usize;
        while idx < pending.len() {
            if !matches!(pending[idx].response_format, ResponseFormat::Text) {
                idx += 1;
                continue;
            }
            // Never mix different LoRA adapters in the same active continuous batch.
            if let Some(ref active_adp) = cb_adapter {
                if !cb_jobs.is_empty() && &pending[idx].adapter != active_adp {
                    idx += 1;
                    continue;
                }
            }
            let need_len = pending[idx].ctx.len().saturating_add(pending[idx].max_new);
            let want_max_seq = need_len.max(eng.max_seq).min(eng.cfg.max_position_embeddings);
            if cb_jobs.is_empty() {
                let target_adp = pending[idx].adapter.clone();
                if let Err(e) = apply_job_adapter(eng, target_adp.as_deref(), default_lora.as_ref()) {
                    let bad = pending.remove(idx).unwrap();
                    let _ = bad.events.send(Ev::Err(e));
                    continue;
                }
                cb_adapter = Some(target_adp);
                let need_new_sess = sess
                    .as_ref()
                    .map(|s| s.max_seq_len() < want_max_seq || s.max_seqs() < max_batch)
                    .unwrap_or(true);
                if need_new_sess {
                    match eng.model.start_continuous_session(max_batch, want_max_seq, prefill_chunk) {
                        Ok(s) => sess = Some(s),
                        Err(e) => {
                            let bad = pending.remove(idx).unwrap();
                            let _ = bad.events.send(Ev::Err(e));
                            continue;
                        }
                    }
                }
            }
            let can_admit = sess
                .as_ref()
                .is_some_and(|s| eng.model.continuous_can_admit(s, pending[idx].ctx.len(), pending[idx].max_new));
            if !can_admit {
                if cb_jobs.is_empty() {
                    // Single request doesn't fit even on an empty session — fail it cleanly instead of spinning.
                    let bad = pending.remove(idx).unwrap();
                    let _ = bad.events.send(Ev::Err(format!(
                        "request ({} prompt + {} max_new tokens) exceeds KV cache capacity",
                        bad.ctx.len(),
                        bad.max_new
                    )));
                    continue;
                }
                idx += 1;
                continue;
            }
            let job = pending.remove(idx).unwrap();
            let s = sess.as_mut().unwrap();
            match eng.model.continuous_admit_with_embeds(s, job.ctx, job.visual_spans, job.max_new, job.sampler, job.seed, eng.stops.clone()) {
                Ok(handle) => {
                    sync_prefix_stats(eng, stats);
                    cb_jobs.insert(handle, CbJob { events: job.events, pending_toks: Vec::new() });
                }
                Err(e) => {
                    let _ = job.events.send(Ev::Err(e));
                }
            }
        }

        if cb_jobs.is_empty() {
            continue;
        }

        // Run ONE continuous-batching iteration (bounded chunked prefill + CUDA/HIP Graph batched decode).
        let step_res = {
            let s = sess.as_mut().unwrap();
            eng.model.continuous_step(s)
        };
        sync_prefix_stats(eng, stats);
        match step_res {
            Ok(events) => {
                for ev in events {
                    let mut remove_handle = false;
                    let mut client_gone = false;
                    if let Some(cj) = cb_jobs.get_mut(&ev.handle) {
                        cj.pending_toks.push(ev.token);
                        let should_flush = ev.finished || (stream_chunk > 0 && cj.pending_toks.len() >= stream_chunk);
                        if should_flush && !cj.pending_toks.is_empty() {
                            let toks = std::mem::take(&mut cj.pending_toks);
                            if cj.events.send(Ev::Toks(toks)).is_err() {
                                client_gone = true;
                                remove_handle = true;
                            }
                        }
                        if ev.finished && !client_gone {
                            let _ = cj.events.send(Ev::Done { finished: eng.stops.contains(&ev.token) });
                            remove_handle = true;
                        }
                    }
                    if client_gone {
                        if let Some(s) = sess.as_mut() {
                            let _ = eng.model.continuous_retire(s, ev.handle, false);
                        }
                    }
                    if remove_handle {
                        cb_jobs.remove(&ev.handle);
                    }
                }
                // Retire any handle whose session slot ended without emitting a final event (e.g. KV limit).
                let dead: Vec<usize> = {
                    let s = sess.as_ref().unwrap();
                    if s.is_empty() {
                        cb_jobs.keys().copied().collect()
                    } else {
                        Vec::new()
                    }
                };
                for h in dead {
                    if let Some(mut cj) = cb_jobs.remove(&h) {
                        if !cj.pending_toks.is_empty() {
                            let _ = cj.events.send(Ev::Toks(std::mem::take(&mut cj.pending_toks)));
                        }
                        let _ = cj.events.send(Ev::Done { finished: false });
                    }
                }
            }
            Err(e) => {
                for (_, cj) in cb_jobs.drain() {
                    let _ = cj.events.send(Ev::Err(e.clone()));
                }
                sess = None;
                cb_adapter = None;
            }
        }
        if cb_jobs.is_empty() {
            cb_adapter = None;
        }
    }
}

/// HTTP-side handle implementing [`ChatEngine`].
pub struct MoeChat {
    pub tx: Mutex<Sender<Job>>,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    /// Registered named LoRA adapters available for per-request hot-swapping.
    pub adapters: Vec<String>,
    pub backend: String,
    pub max_ctx: usize,
    pub hidden_size: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub rag_max_chars: usize,
    pub rag_min_score: f32,
    pub default_repetition_penalty: f32,
    pub system: Option<String>,
    pub vision: Option<Arc<VisionEncoder>>,
    pub prefix_stats: Arc<PrefixCacheCounters>,
}

impl MoeChat {
    /// Return all model IDs advertised by `GET /v1/models`: base `model_id` plus `<model_id>:<name>` and `<name>`
    /// for every registered LoRA adapter.
    pub fn list_models(&self) -> Vec<String> {
        let mut out = vec![self.model_id.clone()];
        for name in &self.adapters {
            let qualified = format!("{}:{name}", self.model_id);
            if !out.contains(&qualified) {
                out.push(qualified);
            }
            if !out.contains(name) {
                out.push(name.clone());
            }
        }
        out
    }

    /// Resolve a requested OpenAI `"model"` field into `(job_adapter, response_model_id)`.
    pub fn resolve_model(&self, req_model: Option<&str>) -> Result<(Option<String>, String), String> {
        let Some(m) = req_model.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok((None, self.model_id.clone()));
        };
        if m == "base" {
            return Ok((Some("base".to_string()), "base".to_string()));
        }
        if m == self.model_id {
            return Ok((None, self.model_id.clone()));
        }
        let prefixed = m
            .strip_prefix(&format!("{}:", self.model_id))
            .or_else(|| m.strip_prefix("base:"));
        if let Some(name) = prefixed {
            if self.adapters.iter().any(|a| a == name) {
                return Ok((Some(name.to_string()), m.to_string()));
            }
            return Err(format!(
                "unknown adapter '{name}' in model '{m}' (available: {})",
                self.list_models().join(", ")
            ));
        }
        if self.adapters.iter().any(|a| a == m) {
            return Ok((Some(m.to_string()), m.to_string()));
        }
        if !self.adapters.is_empty() {
            return Err(format!(
                "unknown model '{m}' (available: {})",
                self.list_models().join(", ")
            ));
        }
        Ok((None, self.model_id.clone()))
    }

    fn run(
        &self,
        prompt_ids: Vec<i32>,
        visual_spans: Vec<(usize, Vec<f32>)>,
        p: &GenParams,
        think: Option<(bool, bool)>,
        response_format: ResponseFormat,
        adapter: Option<String>,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!("prompt has {} tokens; context limit is {}", prompt_ids.len(), self.max_ctx));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let rep_pen = p.repetition_penalty.unwrap_or(self.default_repetition_penalty).clamp(0.5, 2.0);
        let sampler = SamplerConfig { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, min_p: 0.0, repetition_penalty: rep_pen };
        let (etx, erx) = channel();
        self.tx
            .lock()
            .map_err(|_| "worker lock poisoned")?
            .send(Job { prompt: prompt_ids.clone(), visual_spans, max_new, sampler, seed: p.seed, response_format, adapter, events: etx })
            .map_err(|_| "model worker is not running")?;
        let (starts_in, enabled) = think.unwrap_or((false, false));
        let mut split = ThinkSplitter::new(starts_in, enabled);
        let mut toks: Vec<i32> = Vec::new();
        let mut emitted = 0usize; // bytes of decoded text already pushed through the splitter
        let (mut content, mut reasoning) = (String::new(), String::new());
        let hold = p.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut pending = String::new(); // content held back for stop-string detection
        let mut finish = "length".to_string();
        let mut alive = true;
        let mut stop_hit = false;
        let mut emit = |pieces: Vec<(bool, String)>, flush: bool, content: &mut String, reasoning: &mut String, pending: &mut String, stop_hit: &mut bool, alive: &mut bool| {
            for (is_r, t) in pieces {
                if is_r {
                    reasoning.push_str(&t);
                    if *alive {
                        *alive = on_delta(Delta::Reasoning(&t));
                    }
                } else {
                    pending.push_str(&t);
                }
            }
            if let Some(pos) = p.stop.iter().filter_map(|s| pending.find(s.as_str())).min() {
                pending.truncate(pos);
                *stop_hit = true;
            }
            let keep = if *stop_hit || flush { 0 } else { hold.saturating_sub(1) };
            let mut cut = pending.len().saturating_sub(keep);
            while cut > 0 && !pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let out: String = pending.drain(..cut).collect();
                content.push_str(&out);
                if *alive {
                    *alive = on_delta(Delta::Content(&out));
                }
            }
        };
        loop {
            let ev = erx.recv().map_err(|_| "model worker stopped")?;
            match ev {
                Ev::Toks(t) => {
                    toks.extend_from_slice(&t);
                    let end = if toks.last().is_some_and(|x| self.stops.contains(x)) { toks.len() - 1 } else { toks.len() };
                    let text = self.tok.decode(&toks[..end]);
                    // hold back an incomplete UTF-8 sequence (decoded as U+FFFD)
                    let mut safe = text.len();
                    if text.ends_with('\u{FFFD}') {
                        safe = text.trim_end_matches('\u{FFFD}').len();
                    }
                    if safe > emitted && text.is_char_boundary(emitted) {
                        let pieces = split.feed(&text[emitted..safe]);
                        emitted = safe;
                        emit(pieces, false, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
                    }
                    if stop_hit || !alive {
                        finish = "stop".into();
                        break; // dropping the receiver stops the worker at its next chunk
                    }
                }
                Ev::Done { finished } => {
                    if finished {
                        finish = "stop".into();
                    }
                    break;
                }
                Ev::Err(e) => return Err(e),
            }
        }
        if !stop_hit {
            let pieces = split.finish();
            emit(pieces, true, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
        }
        let reasoning = if enabled && !reasoning.trim().is_empty() { Some(reasoning.trim_matches('\n').to_string()) } else { None };
        Ok(ChatResult { content, reasoning, prompt_tokens: prompt_ids.len(), completion_tokens: toks.len(), finish_reason: finish })
    }
}

fn decode_image_input(img: &ImageInput) -> Result<RgbImage, String> {
    let url = img.url.trim();
    if url.starts_with("data:") {
        RgbImage::decode_data_uri(url)
    } else if std::path::Path::new(url).is_file() {
        let bytes = std::fs::read(url).map_err(|e| format!("read image '{url}': {e}"))?;
        RgbImage::decode(&bytes)
    } else {
        let bytes = decode_base64(url).map_err(|e| format!("image_url decode failed: {e}"))?;
        RgbImage::decode(&bytes)
    }
}

fn encode_images_context(
    images: &[ImageInput],
    vision: Option<&VisionEncoder>,
    lm_hidden_size: usize,
) -> Result<String, String> {
    if images.is_empty() {
        return Ok(String::new());
    }
    let fallback_enc = if vision.is_none() {
        let mut vcfg = VisionConfig::tiny_fixture();
        vcfg.lm_hidden_size = lm_hidden_size.max(8);
        Some(VisionEncoder::new(vcfg, 42)?)
    } else {
        None
    };
    let enc = vision.or(fallback_enc.as_ref()).expect("vision encoder");
    let mut lines = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let rgb = decode_image_input(img)?;
        let emb = enc.encode_image(&rgb)?;
        let n_vis = emb.shape.first().copied().unwrap_or(0);
        let dim = emb.shape.get(1).copied().unwrap_or(0);
        let emb_norm = emb
            .data
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let n_pix = (rgb.width * rgb.height).max(1) as f64;
        let (mut r_sum, mut g_sum, mut b_sum) = (0.0f64, 0.0f64, 0.0f64);
        for chunk in rgb.data.chunks_exact(3) {
            r_sum += chunk[0] as f64 / 255.0;
            g_sum += chunk[1] as f64 / 255.0;
            b_sum += chunk[2] as f64 / 255.0;
        }
        lines.push(format!(
            "[image#{}: {}x{}, visual_tokens={}, dim={}, emb_norm={:.3}, avg_rgb=({:.2},{:.2},{:.2})]",
            idx + 1,
            rgb.width,
            rgb.height,
            n_vis,
            dim,
            emb_norm,
            r_sum / n_pix,
            g_sum / n_pix,
            b_sum / n_pix
        ));
    }
    Ok(lines.join("\n"))
}

#[allow(clippy::too_many_arguments)]
fn build_chat_prompt(
    req: &ChatRequest,
    system: Option<&str>,
    rag: Option<&RagIndex>,
    rag_top_k: usize,
    rag_max_chars: usize,
    rag_min_score: f32,
    tmpl: &ChatTemplate,
    default_think: bool,
    vision: Option<&VisionEncoder>,
    lm_hidden_size: usize,
) -> Result<String, String> {
    let mut msgs: Vec<Msg> = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let mut content = m.content.clone();
        if !m.images.is_empty() {
            let vis_ctx = encode_images_context(&m.images, vision, lm_hidden_size)?;
            if !vis_ctx.is_empty() {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&vis_ctx);
            }
        }
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            for tc in &m.tool_calls {
                if !content.is_empty() {
                    content.push('\n');
                }
                let args_val = if helium_core::json::parse_json(&tc.arguments).is_ok() {
                    tc.arguments.clone()
                } else {
                    format!(
                        "\"{}\"",
                        tc.arguments.replace('\\', "\\\\").replace('"', "\\\"")
                    )
                };
                content.push_str(&format!(
                    "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
                    tc.name.replace('\\', "\\\\").replace('"', "\\\""),
                    args_val
                ));
            }
        }
        msgs.push(Msg { role: m.role.clone(), content, reasoning: m.reasoning.clone() });
    }
    if let Some(s) = system {
        if msgs.first().is_none_or(|m| m.role != "system") {
            msgs.insert(0, Msg::new("system", s));
        }
    }
    if !req.tools.is_empty() {
        let tools_block = if tmpl.family == TemplateFamily::Gemma4 {
            let mut decls = String::new();
            for raw in &req.tools {
                if let Ok(v) = parse_json(raw) {
                    decls.push_str(&helium_serve::template::format_gemma4_declaration(&v));
                }
            }
            if decls.is_empty() {
                render_tools_system_block(&req.tools)
            } else {
                decls
            }
        } else {
            render_tools_system_block(&req.tools)
        };
        if !tools_block.is_empty() {
            if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
                if !sys.content.is_empty() && tmpl.family != TemplateFamily::Gemma4 {
                    sys.content.push_str("\n\n");
                }
                sys.content.push_str(&tools_block);
            } else {
                msgs.insert(0, Msg::new("system", &tools_block));
            }
        }
    }
    if let Some(guidance) = req.response_format.prompt_guidance() {
        if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
            if !sys.content.is_empty() {
                sys.content.push_str("\n\n");
            }
            sys.content.push_str(&guidance);
        } else {
            msgs.insert(0, Msg::new("system", &guidance));
        }
    }
    let rag_best = augment_with_rag_min(&mut msgs, rag, rag_top_k, rag_max_chars, rag_min_score);
    if rag.is_some() && rag_min_score > 0.0 && rag_best < rag_min_score {
        eprintln!("[moe serve] RAG skipped (best={rag_best:.3} < min={rag_min_score:.3})");
    }
    let think = if matches!(req.response_format, ResponseFormat::Text) {
        req.enable_thinking.unwrap_or(default_think)
    } else {
        false
    };
    let rendered = tmpl.prompt(&msgs, think);
    if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(std::path::Path::new(&dir).join("last_prompt.txt"), &rendered);
    }
    Ok(rendered)
}

impl MoeChat {
    pub fn chat_with_adapter(
        &self,
        adapter: Option<String>,
        req: &ChatRequest,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        let mut visual_spans: Vec<(usize, Vec<f32>)> = Vec::new();
        let has_images = req.messages.iter().any(|m| !m.images.is_empty());
        let use_true_embeds = has_images
            && self.vision.as_deref().is_some_and(|v| v.config.lm_hidden_size == self.hidden_size);
        let prompt = build_chat_prompt(
            req,
            self.system.as_deref(),
            self.rag.as_ref(),
            self.rag_top_k,
            self.rag_max_chars,
            self.rag_min_score,
            &self.tmpl,
            self.default_think,
            if use_true_embeds { None } else { self.vision.as_deref() },
            self.hidden_size,
        )?;
        let mut ids = self.tok.encode(&prompt);
        if use_true_embeds {
            let enc = self.vision.as_deref().unwrap();
            let mut prefix_placeholders: Vec<i32> = Vec::new();
            for img_in in req.messages.iter().flat_map(|m| m.images.iter()) {
                let rgb = decode_image_input(img_in)?;
                let vis_t = enc.encode_image(&rgb)?;
                let n_vis = vis_t.shape[0];
                let start_idx = prefix_placeholders.len();
                prefix_placeholders.resize(start_idx + n_vis, 0);
                visual_spans.push((start_idx, vis_t.data));
            }
            if !prefix_placeholders.is_empty() {
                prefix_placeholders.extend_from_slice(&ids);
                ids = prefix_placeholders;
            }
        }
        let constrained = !matches!(req.response_format, ResponseFormat::Text);
        let req_think = req.enable_thinking.unwrap_or(self.default_think);
        let enabled = !constrained && self.tmpl.mode != ThinkMode::Off && (req_think || self.tmpl.family == TemplateFamily::Gemma4);
        let think = if !enabled { None } else { Some((req_think && self.tmpl.starts_in_think(), true)) };
        let res = self.run(ids, visual_spans, &req.params, think, req.response_format.clone(), adapter, on_delta)?;
        if let Ok(dir) = std::env::var("HSF_DUMP_REQUESTS") {
            // raw generated text (reasoning re-wrapped in <think>) for harnesses that grade tool-call format
            let raw = match res.reasoning.as_deref() {
                Some(r) if !r.is_empty() => format!("<think>\n{r}\n</think>\n\n{}", res.content),
                _ => res.content.clone(),
            };
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(std::path::Path::new(&dir).join("last_output.txt"), raw);
        }
        Ok(res)
    }

    pub fn complete_with_adapter(
        &self,
        adapter: Option<String>,
        prompt: &str,
        params: &GenParams,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), Vec::new(), params, None, ResponseFormat::Text, adapter, on_delta)
    }
}

impl ChatEngine for MoeChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        let hits = self.prefix_stats.hits.load(Ordering::Relaxed);
        let misses = self.prefix_stats.misses.load(Ordering::Relaxed);
        let saved = self.prefix_stats.saved_prefill_tokens.load(Ordering::Relaxed);
        let adapters_json = if self.adapters.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = self.adapters.iter().map(|a| format!("\"{}\"", json_escape(a))).collect();
            format!(",\"adapters\":[{}]", items.join(","))
        };
        let vision_json = if self.vision.is_some() { ",\"vision\":true" } else { "" };
        format!(
            "\"backend\":\"{}\",\"family\":\"qwen3_moe\",\"max_context\":{},\"prefix_cache_hits\":{},\"prefix_cache_misses\":{},\"saved_prefill_tokens\":{}{}{}",
            self.backend, self.max_ctx, hits, misses, saved, adapters_json, vision_json
        )
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.chat_with_adapter(None, req, on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.complete_with_adapter(None, prompt, params, on_delta)
    }
}

/// Shared trait for OpenAI-compatible HTTP serving with per-request Multi-LoRA adapter routing.
trait MultiLoraChatEngine: ChatEngine + Send + Sync {
    fn list_models(&self) -> Vec<String>;
    fn resolve_model(&self, req_model: Option<&str>) -> Result<(Option<String>, String), String>;
    fn chat_with_adapter(
        &self,
        adapter: Option<String>,
        req: &ChatRequest,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String>;
    fn complete_with_adapter(
        &self,
        adapter: Option<String>,
        prompt: &str,
        params: &GenParams,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String>;
}

impl MultiLoraChatEngine for MoeChat {
    fn list_models(&self) -> Vec<String> {
        MoeChat::list_models(self)
    }
    fn resolve_model(&self, req_model: Option<&str>) -> Result<(Option<String>, String), String> {
        MoeChat::resolve_model(self, req_model)
    }
    fn chat_with_adapter(
        &self,
        adapter: Option<String>,
        req: &ChatRequest,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        MoeChat::chat_with_adapter(self, adapter, req, on_delta)
    }
    fn complete_with_adapter(
        &self,
        adapter: Option<String>,
        prompt: &str,
        params: &GenParams,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        MoeChat::complete_with_adapter(self, adapter, prompt, params, on_delta)
    }
}

// ------------------------------------------------------------------------------------------------ Multi-LoRA HTTP Server

const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

fn json_escape(s: &str) -> String {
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

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn request_id() -> String {
    static C: AtomicU64 = AtomicU64::new(0);
    let n = C.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    format!("{:x}{:04x}", t ^ 0x9E37_79B9_7F4A_7C15, n & 0xffff)
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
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
            }
        }
    }

    if method == "OPTIONS" {
        let _ = stream.write_all(
            b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
        );
        let _ = stream.flush();
        return None;
    }
    if !matches!(method, "GET" | "POST") {
        write_http_json(stream, "405 Method Not Allowed", "{\"error\":\"method not allowed\"}");
        return None;
    }
    if content_len > MAX_HTTP_BODY_BYTES {
        write_http_json(stream, "413 Payload Too Large", "{\"error\":\"request body exceeds 4MB limit\"}");
        return None;
    }
    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"incomplete body\"}");
        return None;
    }
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Some((method.to_string(), path.to_string(), body))
}

fn sse(stream: &mut TcpStream, payload: &str) -> bool {
    let ok = stream.write_all(format!("data: {payload}\n\n").as_bytes()).is_ok();
    let _ = stream.flush();
    ok
}

fn usage_json(r: &ChatResult) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
        r.prompt_tokens,
        r.completion_tokens,
        r.prompt_tokens + r.completion_tokens
    )
}

fn handle_moe_chat<E: MultiLoraChatEngine>(stream: &mut TcpStream, engine: &E, body: &str) {
    let req = match parse_chat_request(body) {
        Ok(r) => r,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };
    let json = parse_json(body).ok();
    let req_model = json.as_ref().and_then(|j| j.get("model").and_then(JsonValue::as_str));
    let (adapter, resp_model) = match engine.resolve_model(req_model) {
        Ok(x) => x,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };
    let is_stream = json.as_ref().and_then(|j| j.get("stream").and_then(JsonValue::as_bool)).unwrap_or(false);
    let id = format!("chatcmpl-{}", request_id());
    let created = now_secs();
    let model = json_escape(&resp_model);
    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let head = format!(
            "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}"
        );
        if !sse(stream, &head) {
            return;
        }
        let mut alive = true;
        let mut pending = String::new();
        let mut buffering_tool = false;
        let mut saw_content_delta = false;
        let res = {
            let mut on_delta = |d: Delta| -> bool {
                match d {
                    Delta::Reasoning(t) => {
                        if t.is_empty() {
                            return alive;
                        }
                        let c = format!(
                            "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}",
                            json_escape(t)
                        );
                        alive = sse(stream, &c);
                        alive
                    }
                    Delta::Content(t) => {
                        if t.is_empty() {
                            return alive;
                        }
                        saw_content_delta = true;
                        pending.push_str(t);
                        if !buffering_tool {
                            if let Some(pos) = find_tool_call_open(&pending) {
                                if pos > 0 {
                                    let prefix = &pending[..pos];
                                    let c = format!(
                                        "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                                        json_escape(prefix)
                                    );
                                    alive = sse(stream, &c);
                                }
                                pending.drain(..pos);
                                buffering_tool = true;
                            } else {
                                let keep = tool_call_open_prefix_keep(&pending);
                                let emit_len = pending.len() - keep;
                                if emit_len > 0 {
                                    let piece = &pending[..emit_len];
                                    let c = format!(
                                        "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                                        json_escape(piece)
                                    );
                                    alive = sse(stream, &c);
                                    pending.drain(..emit_len);
                                }
                            }
                        }
                        alive
                    }
                }
            };
            engine.chat_with_adapter(adapter, &req, &mut on_delta)
        };
        match res {
            Ok(r) => {
                let (extra_text, tool_calls) = if buffering_tool {
                    extract_qwen_tool_calls(&pending)
                } else if !saw_content_delta {
                    extract_qwen_tool_calls(&r.content)
                } else {
                    (std::mem::take(&mut pending), Vec::new())
                };
                if alive && !extra_text.is_empty() {
                    let c = format!(
                        "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                        json_escape(&extra_text)
                    );
                    alive = sse(stream, &c);
                }
                if alive && !tool_calls.is_empty() {
                    let tc_items: Vec<String> = tool_calls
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
                        "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}",
                        tc_items.join(",")
                    );
                    let _ = sse(stream, &tc_chunk);
                }
                let finish_reason = if !tool_calls.is_empty() { "tool_calls" } else { r.finish_reason.as_str() };
                let fin = format!(
                    "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                    json_escape(finish_reason),
                    usage_json(&r)
                );
                let _ = sse(stream, &fin);
            }
            Err(e) => {
                let _ = sse(stream, &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e)));
            }
        }
        let _ = sse(stream, "[DONE]");
    } else {
        match engine.chat_with_adapter(adapter, &req, &mut |_| true) {
            Ok(r) => {
                let (visible, tool_calls) = extract_qwen_tool_calls(&r.content);
                let reasoning = match &r.reasoning {
                    Some(s) => format!(",\"reasoning_content\":\"{}\"", json_escape(s)),
                    None => String::new(),
                };
                let (content_json, tool_calls_json, finish_reason) = if tool_calls.is_empty() {
                    (format!("\"{}\"", json_escape(&r.content)), String::new(), r.finish_reason.as_str())
                } else {
                    let c = if visible.is_empty() {
                        "null".to_string()
                    } else {
                        format!("\"{}\"", json_escape(&visible))
                    };
                    let tc_items: Vec<String> = tool_calls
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
                    (c, format!(",\"tool_calls\":[{}]", tc_items.join(",")), "tool_calls")
                };
                let b = format!(
                    "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reasoning}{tool_calls_json}}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                    json_escape(finish_reason),
                    usage_json(&r)
                );
                write_http_json(stream, "200 OK", &b);
            }
            Err(e) => write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e))),
        }
    }
}

fn handle_moe_completion<E: MultiLoraChatEngine>(stream: &mut TcpStream, engine: &E, body: &str) {
    let Ok(json) = parse_json(body) else {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };
    let req_model = json.get("model").and_then(JsonValue::as_str);
    let (adapter, resp_model) = match engine.resolve_model(req_model) {
        Ok(x) => x,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };
    let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("").to_string();
    if prompt.is_empty() {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"empty prompt\"}");
        return;
    }
    let params = parse_gen_params(&json, 128);
    let id = format!("cmpl-{}", request_id());
    let created = now_secs();
    let model = json_escape(&resp_model);
    match engine.complete_with_adapter(adapter, &prompt, &params, &mut |_| true) {
        Ok(r) => {
            let b = format!(
                "{{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                json_escape(&r.content),
                json_escape(&r.finish_reason),
                usage_json(&r)
            );
            write_http_json(stream, "200 OK", &b);
        }
        Err(e) => write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e))),
    }
}

fn handle_moe_responses<E: MultiLoraChatEngine>(stream: &mut TcpStream, engine: &E, body: &str) {
    let default_model = engine.model_id();
    let (req, has_attempt_completion, has_ask_followup) = match parse_responses_request(body, &default_model) {
        Ok(v) => v,
        Err(e) => {
            write_http_json(
                stream,
                "400 Bad Request",
                &format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                    json_escape(&e)
                ),
            );
            return;
        }
    };
    let json = parse_json(body).ok();
    let req_model = json.as_ref().and_then(|j| j.get("model").and_then(JsonValue::as_str));
    let (adapter, resp_model) = match engine.resolve_model(req_model) {
        Ok(x) => x,
        Err(e) => {
            write_http_json(
                stream,
                "400 Bad Request",
                &format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                    json_escape(&e)
                ),
            );
            return;
        }
    };
    let is_stream = json
        .as_ref()
        .and_then(|j| j.get("stream").and_then(JsonValue::as_bool))
        .unwrap_or(false);
    if is_stream {
        write_responses_sse(stream, &resp_model, has_attempt_completion, has_ask_followup, |on_delta| {
            engine.chat_with_adapter(adapter, &req, on_delta)
        });
    } else {
        match engine.chat_with_adapter(adapter, &req, &mut |_| true) {
            Ok(r) => write_responses_json(stream, &resp_model, &r, has_attempt_completion, has_ask_followup),
            Err(e) => write_http_json(
                stream,
                "500 Internal Server Error",
                &format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}",
                    json_escape(&e)
                ),
            ),
        }
    }
}

fn handle_moe_client<E: MultiLoraChatEngine>(mut stream: TcpStream, engine: Arc<E>) {
    let Some((method, raw_path, body)) = read_http_request(&mut stream) else {
        return;
    };
    let path = raw_path
        .strip_prefix("/v1/v1/")
        .map(|rest| format!("/v1/{rest}"))
        .unwrap_or(raw_path);
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let extra = engine.health_fields();
            let sep = if extra.is_empty() { "" } else { "," };
            write_http_json(&mut stream, "200 OK", &format!("{{\"status\":\"ok\"{sep}{extra}}}"));
        }
        ("GET", "/v1/models") => {
            let items: Vec<String> = engine
                .list_models()
                .iter()
                .map(|m| format!("{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"helium-superfluid\"}}", json_escape(m)))
                .collect();
            let b = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
            write_http_json(&mut stream, "200 OK", &b);
        }
        ("POST", "/v1/chat/completions") => handle_moe_chat(&mut stream, engine.as_ref(), &body),
        ("POST", "/v1/responses") => handle_moe_responses(&mut stream, engine.as_ref(), &body),
        ("POST", "/v1/completions") => handle_moe_completion(&mut stream, engine.as_ref(), &body),
        _ => write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}"),
    }
}

fn serve_multi_lora_listener<E: MultiLoraChatEngine + 'static>(
    listener: TcpListener,
    engine: Arc<E>,
    max_requests: Option<usize>,
) -> Result<(), String> {
    let mut handles = Vec::new();
    for (i, stream) in listener.incoming().enumerate() {
        let Ok(stream) = stream else { continue };
        let e = Arc::clone(&engine);
        let h = std::thread::spawn(move || handle_moe_client(stream, e));
        if let Some(m) = max_requests {
            handles.push(h);
            if i + 1 >= m {
                break;
            }
        }
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

/// Serve a [`MoeChat`] engine with multi-LoRA per-request adapter routing on an already-bound listener.
pub fn serve_moe_engine_listener(
    listener: TcpListener,
    engine: Arc<MoeChat>,
    max_requests: Option<usize>,
) -> Result<(), String> {
    serve_multi_lora_listener(listener, engine, max_requests)
}

/// Bind `addr` (e.g. `127.0.0.1:8080`) and serve `engine` with multi-LoRA routing forever.
pub fn serve_moe_engine(addr: &str, engine: Arc<MoeChat>) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let dialect = helium_serve::get_serve_dialect()
        .map(helium_serve::ModelDialect::as_str)
        .unwrap_or("auto");
    if engine.adapters.is_empty() {
        println!(
            "[Helium Serve] Listening on http://{addr} (model={}, dialect={dialect})",
            engine.model_id
        );
    } else {
        println!(
            "[Helium Serve] Listening on http://{addr} (model={}, dialect={dialect}, adapters=[{}])",
            engine.model_id,
            engine.adapters.join(", ")
        );
    }
    println!("  OpenAI Base URL: http://{addr}/v1");
    serve_moe_engine_listener(listener, engine, None)
}

/// Serve a [`DeepSeekChat`] engine with multi-LoRA per-request adapter routing and vision support on an already-bound listener.
pub fn serve_deepseek_engine_listener(
    listener: TcpListener,
    engine: Arc<DeepSeekChat>,
    max_requests: Option<usize>,
) -> Result<(), String> {
    serve_multi_lora_listener(listener, engine, max_requests)
}

/// Bind `addr` (e.g. `127.0.0.1:8080`) and serve `engine` (DeepSeek-V2/V3/V4) with multi-LoRA routing forever.
pub fn serve_deepseek_engine(addr: &str, engine: Arc<DeepSeekChat>) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    let dialect = helium_serve::get_serve_dialect()
        .map(helium_serve::ModelDialect::as_str)
        .unwrap_or("deepseek");
    if engine.adapters.is_empty() {
        println!(
            "[Helium Serve] Listening on http://{addr} (model={}, dialect={dialect})",
            engine.model_id
        );
    } else {
        println!(
            "[Helium Serve] Listening on http://{addr} (model={}, dialect={dialect}, adapters=[{}])",
            engine.model_id,
            engine.adapters.join(", ")
        );
    }
    println!("  OpenAI Base URL: http://{addr}/v1");
    serve_deepseek_engine_listener(listener, engine, None)
}

struct ActiveDsReq {
    ctx: Vec<u32>,
    visual_spans: Vec<(usize, Vec<f32>)>,
    produced: usize,
    max_new: usize,
    sampler: SamplerConfig,
    seed: u64,
    iter: u64,
    stops: Vec<u32>,
    vocab: Vec<String>,
    adapter: Option<String>,
    constraint: Option<JsonConstraint>,
    done_delim: bool,
    tx: Sender<Result<Option<u32>, String>>,
}

/// Shared continuous-serving worker loop for DeepSeek-V3, DeepSeek-V4, and Gemma 2/3/4 runners.
///
/// When `>= 2` compatible unconstrained requests targeting the same adapter are queued, dispatches
/// them together via `run_batch` (true `B > 1` multi-sequence batched GPU decode, amortizing HBM
/// weight reads by `B×`). Single requests, constrained JSON jobs, speculative decoding, and
/// multimodal `visual_spans` requests use `run_gen` with prefix-cache reuse and immediate disconnect
/// cancellation.
#[allow(clippy::too_many_arguments)]
fn run_ds_quant_worker_loop<S, FSelect, FGen, FBatch>(
    jrx: Receiver<DsQuantReq>,
    chunk_tokens: usize,
    state: &mut S,
    mut select_adapter: FSelect,
    mut run_gen: FGen,
    mut run_batch: FBatch,
) where
    FSelect: FnMut(&mut S, Option<&str>) -> Result<(), String>,
    FGen: FnMut(
        &mut S,
        &[u32],
        &[(usize, Vec<f32>)],
        usize,
        &SamplerConfig,
        u64,
        &[u32],
        Option<&mut dyn FnMut(&mut [f32])>,
        &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, String>,
    FBatch: FnMut(
        &mut S,
        &[&[u32]],
        &[usize],
        &[SamplerConfig],
        &[u64],
        &[&[u32]],
        &mut [Box<dyn FnMut(u32) -> bool + '_>],
        usize,
        &mut dyn FnMut() -> Option<ActiveDsReq>,
    ) -> Option<Result<Vec<Vec<u32>>, String>>,
{
    let max_batch = std::env::var("HSF_DS_MAX_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(8);
    let mut queue: std::collections::VecDeque<ActiveDsReq> = std::collections::VecDeque::new();
    let mut disconnected = false;
    let to_active = |req: DsQuantReq| ActiveDsReq {
        ctx: req.prompt,
        visual_spans: req.visual_spans,
        produced: 0,
        max_new: req.max_new,
        sampler: req.sampler,
        seed: req.seed,
        iter: 0,
        stops: req.stops,
        vocab: req.vocab,
        adapter: req.adapter,
        constraint: JsonConstraint::from_response_format(&req.response_format),
        done_delim: false,
        tx: req.tx,
    };

    loop {
        while queue.is_empty() {
            match jrx.recv() {
                Ok(req) => queue.push_back(to_active(req)),
                Err(_) => return,
            }
        }
        if !disconnected {
            while let Ok(req) = jrx.try_recv() {
                queue.push_back(to_active(req));
            }
            if let Err(TryRecvError::Disconnected) = jrx.try_recv() {
                disconnected = true;
            }
        }

        // True B>1 batched GPU decode fast path when >= 2 compatible unconstrained requests are queued.
        let can_batch_head = queue.len() >= 2
            && queue[0].constraint.is_none()
            && queue[0].visual_spans.is_empty();
        if can_batch_head {
            let target_adp = queue[0].adapter.clone();
            let mut batch_reqs: Vec<ActiveDsReq> = Vec::with_capacity(max_batch);
            let mut i = 0;
            while i < queue.len() && batch_reqs.len() < max_batch {
                if queue[i].adapter == target_adp
                    && queue[i].constraint.is_none()
                    && queue[i].visual_spans.is_empty()
                {
                    batch_reqs.push(queue.remove(i).unwrap());
                } else {
                    i += 1;
                }
            }
            if batch_reqs.len() >= 2 {
                if let Err(e) = select_adapter(state, target_adp.as_deref()) {
                    for r in batch_reqs {
                        let _ = r.tx.send(Err(e.clone()));
                    }
                    continue;
                }
                let prompts: Vec<&[u32]> = batch_reqs.iter().map(|r| r.ctx.as_slice()).collect();
                let max_news: Vec<usize> = batch_reqs.iter().map(|r| r.max_new.saturating_sub(r.produced)).collect();
                let samplers: Vec<SamplerConfig> = batch_reqs.iter().map(|r| r.sampler.clone()).collect();
                let seeds: Vec<u64> = batch_reqs
                    .iter()
                    .map(|r| r.seed.wrapping_add(r.iter.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                    .collect();
                let stop_lists: Vec<&[u32]> = batch_reqs.iter().map(|r| r.stops.as_slice()).collect();
                let txs: Vec<Sender<Result<Option<u32>, String>>> = batch_reqs.iter().map(|r| r.tx.clone()).collect();
                let mut cbs: Vec<Box<dyn FnMut(u32) -> bool>> = txs
                    .into_iter()
                    .map(|tx| Box::new(move |tok: u32| tx.send(Ok(Some(tok))).is_ok()) as Box<dyn FnMut(u32) -> bool>)
                    .collect();
                let mut poll_compat = || -> Option<ActiveDsReq> {
                    if !disconnected {
                        while let Ok(r) = jrx.try_recv() {
                            queue.push_back(to_active(r));
                        }
                        if let Err(TryRecvError::Disconnected) = jrx.try_recv() {
                            disconnected = true;
                        }
                    }
                    let pos = queue.iter().position(|r| {
                        r.adapter == target_adp && r.constraint.is_none() && r.visual_spans.is_empty()
                    })?;
                    queue.remove(pos)
                };
                if let Some(res) = run_batch(
                    state,
                    &prompts,
                    &max_news,
                    &samplers,
                    &seeds,
                    &stop_lists,
                    &mut cbs,
                    max_batch,
                    &mut poll_compat,
                ) {
                    match res {
                        Ok(_) => {
                            for r in batch_reqs {
                                let _ = r.tx.send(Ok(None));
                            }
                        }
                        Err(e) => {
                            for r in batch_reqs {
                                let _ = r.tx.send(Err(e.clone()));
                            }
                        }
                    }
                    continue;
                }
                // Runner does not support true B>1 batching (e.g., V4 or Pipe): push back to front and interleave.
                for r in batch_reqs.into_iter().rev() {
                    queue.push_front(r);
                }
            } else if let Some(r) = batch_reqs.pop() {
                queue.push_front(r);
            }
        }

        let mut req = queue.pop_front().unwrap();
        if let Err(e) = select_adapter(state, req.adapter.as_deref()) {
            let _ = req.tx.send(Err(e));
            continue;
        }
        let left = req.max_new.saturating_sub(req.produced);
        if left == 0 {
            let _ = req.tx.send(Ok(None));
            continue;
        }
        let slice_n = if !queue.is_empty() && req.constraint.is_none() && req.visual_spans.is_empty() && chunk_tokens > 0 {
            chunk_tokens.min(left)
        } else {
            left
        };
        let seed = req.seed.wrapping_add(req.iter.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        req.iter += 1;
        let constraint_cell = std::cell::RefCell::new(req.constraint.take());
        let vocab = &req.vocab;
        let mut mask_fn = |logits: &mut [f32]| {
            if let Some(ref c) = *constraint_cell.borrow() {
                c.mask_logits(vocab, logits);
            }
        };
        let on_logits: Option<&mut dyn FnMut(&mut [f32])> = if !vocab.is_empty() { Some(&mut mask_fn) } else { None };
        let mut done_delim = req.done_delim;
        let mut client_alive = true;
        let mut hit_stop = false;
        let mut produced_now = Vec::new();
        let mut cb = |tok: u32| {
            if done_delim || !client_alive {
                return;
            }
            if let Some(ref mut c) = *constraint_cell.borrow_mut() {
                if let Some(ts) = vocab.get(tok as usize) {
                    c.advance(ts);
                }
                if c.is_finished_delimited() {
                    done_delim = true;
                }
            }
            if req.stops.contains(&tok) {
                hit_stop = true;
            }
            produced_now.push(tok);
            if req.tx.send(Ok(Some(tok))).is_err() {
                client_alive = false;
            }
        };
        let res = run_gen(state, &req.ctx, &req.visual_spans, slice_n, &req.sampler, seed, &req.stops, on_logits, &mut cb);
        req.constraint = constraint_cell.into_inner();
        req.done_delim = done_delim;
        req.visual_spans.clear();
        match res {
            Ok(_) => {
                if !client_alive {
                    continue;
                }
                req.produced += produced_now.len();
                req.ctx.extend_from_slice(&produced_now);
                let finished = hit_stop || done_delim || produced_now.is_empty() || req.produced >= req.max_new;
                if finished {
                    let _ = req.tx.send(Ok(None));
                } else {
                    queue.push_back(req);
                }
            }
            Err(e) => {
                let _ = req.tx.send(Err(e));
            }
        }
    }
}

struct DsQuantReq {
    prompt: Vec<u32>,
    visual_spans: Vec<(usize, Vec<f32>)>,
    max_new: usize,
    sampler: SamplerConfig,
    seed: u64,
    stops: Vec<u32>,
    response_format: ResponseFormat,
    vocab: Vec<String>,
    adapter: Option<String>,
    tx: Sender<Result<Option<u32>, String>>,
}

/// Thread-safe handle to a worker thread owning a quantized DeepSeek-V3 or DeepSeek-V4 `Backend` runner.
pub struct DsQuantHandle {
    tx: Mutex<Option<Sender<DsQuantReq>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    vocab_size: usize,
    hidden_size: usize,
    model_type: String,
    kv_compression: f64,
    max_pos: usize,
    adapters: Vec<String>,
    last_spec_stats: Arc<Mutex<Option<SpeculativeStats>>>,
}

impl Drop for DsQuantHandle {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            guard.take();
        }
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl DsQuantHandle {
    #[allow(dead_code)]
    pub fn spawn_v3(path: std::path::PathBuf) -> Result<Self, String> {
        Self::spawn_v3_with_options(path, Vec::new(), 256)
    }

    pub fn spawn_v3_with_options(
        path: std::path::PathBuf,
        adapters: Vec<(String, std::path::PathBuf)>,
        prefix_cache_mb: usize,
    ) -> Result<Self, String> {
        Self::spawn_v3_with_backend(path, adapters, prefix_cache_mb, vec![0], None, LinearFormat::F32, || {
            Ok(HostBackend::new(1))
        })
    }

    /// Spawn a DeepSeek-V2/V3 worker on any `Backend` (single-device or multi-GPU GPipe when `devices.len() > 1`).
    pub fn spawn_v3_with_backend<B: helium_moe::gpu::Backend + 'static>(
        path: std::path::PathBuf,
        adapters: Vec<(String, std::path::PathBuf)>,
        prefix_cache_mb: usize,
        devices: Vec<usize>,
        split: Option<Vec<usize>>,
        fmt: LinearFormat,
        mut make_backend: impl FnMut() -> Result<B, String> + Send + 'static,
    ) -> Result<Self, String> {
        enum V3Runner<B: helium_moe::gpu::Backend> {
            Single(DeepSeekV3BackendRunner<B>),
            Pipe(DeepSeekV3PipeRunner<B>),
        }
        let (rtx, rrx) = channel();
        let (jtx, jrx) = channel::<DsQuantReq>();
        let worker = std::thread::spawn(move || {
            let loaded: Result<V3Runner<B>, String> = if devices.len() > 1 {
                let mut bes = Vec::with_capacity(devices.len());
                for _ in 0..devices.len() {
                    match make_backend() {
                        Ok(b) => bes.push(b),
                        Err(e) => {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                }
                if path.is_dir() {
                    DeepSeekV3PipeRunner::from_hf_dir_sharded_with_devices(&path, fmt, bes, &devices, split.as_deref(), 0, 0.0, 42)
                        .map(V3Runner::Pipe)
                } else {
                    DeepSeekV3PipeRunner::from_hsfq_sharded_with_devices(&path, bes, &devices, split.as_deref(), 0, 0.0, 42)
                        .map(V3Runner::Pipe)
                }
            } else {
                let be = match make_backend() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = rtx.send(Err(e));
                        return;
                    }
                };
                if path.is_dir() {
                    DeepSeekV3BackendRunner::load_hf_dir(be, &path, fmt).map(V3Runner::Single)
                } else {
                    DeepSeekV3BackendRunner::load_hsfq(be, &path).map(V3Runner::Single)
                }
            };
            let mut runner = match loaded {
                Ok(mut r) => {
                    match &mut r {
                        V3Runner::Single(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                        V3Runner::Pipe(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                    }
                    for (name, apath) in &adapters {
                        let reg = match &mut r {
                            V3Runner::Single(x) => x.register_lora_adapter(name, apath),
                            V3Runner::Pipe(x) => x.register_lora_adapter(name, apath),
                        };
                        match reg {
                            Ok(id) => {
                                eprintln!(
                                    "[moe serve] registered DeepSeek-V3 LoRA adapter '{name}' (id={id}) from {}",
                                    apath.display()
                                );
                            }
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        }
                    }
                    if !adapters.is_empty() {
                        let sel = match &mut r {
                            V3Runner::Single(x) => x.select_lora_adapter(None),
                            V3Runner::Pipe(x) => x.select_lora_adapter(None),
                        };
                        if let Err(e) = sel {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                    let info = match &r {
                        V3Runner::Single(x) => (
                            x.cfg.vocab_size,
                            x.cfg.hidden_size,
                            x.cfg.model_type.clone(),
                            x.cfg.kv_compression_ratio(),
                            x.cfg.max_position_embeddings,
                            x.registered_adapters(),
                        ),
                        V3Runner::Pipe(x) => (
                            x.cfg.vocab_size,
                            x.cfg.hidden_size,
                            x.cfg.model_type.clone(),
                            x.cfg.kv_compression_ratio(),
                            x.cfg.max_position_embeddings,
                            x.registered_adapters(),
                        ),
                    };
                    let _ = rtx.send(Ok(info));
                    r
                }
                Err(e) => {
                    let _ = rtx.send(Err(e));
                    return;
                }
            };
            let ds_chunk = std::env::var("HSF_DS_BATCH_CHUNK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if prefix_cache_mb > 0 { 16 } else { 0 });
            run_ds_quant_worker_loop(
                jrx,
                ds_chunk,
                &mut runner,
                |runner, adp| {
                    let has_adapters = match runner {
                        V3Runner::Single(x) => !x.registered_adapters().is_empty(),
                        V3Runner::Pipe(x) => !x.registered_adapters().is_empty(),
                    };
                    if has_adapters || adp.is_some() {
                        match runner {
                            V3Runner::Single(x) => x.select_lora_adapter(adp).map(|_| ()),
                            V3Runner::Pipe(x) => x.select_lora_adapter(adp).map(|_| ()),
                        }
                    } else {
                        Ok(())
                    }
                },
                |runner, prompt, visual_spans, max_new, sampler, seed, stops, on_logits, cb| match runner {
                    V3Runner::Single(x) if !visual_spans.is_empty() => {
                        x.generate_with_embeds(prompt, visual_spans, max_new, sampler, seed, stops, on_logits, cb)
                    }
                    V3Runner::Single(x) => x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb),
                    V3Runner::Pipe(x) => x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb),
                },
                |runner, prompts, max_news, samplers, seeds, stop_lists, cbs, max_batch, poll_compat| match runner {
                    V3Runner::Single(x) => {
                        let mut poll_v3 = || {
                            let r = poll_compat()?;
                            let tx_tok = r.tx.clone();
                            let tx_done = r.tx;
                            Some(helium_moe::deepseek_gpu::V3BatchReq {
                                prompt: r.ctx,
                                max_new: r.max_new.saturating_sub(r.produced),
                                sampler: r.sampler,
                                seed: r.seed,
                                stops: r.stops,
                                on_token: Box::new(move |tok| tx_tok.send(Ok(Some(tok))).is_ok()),
                                on_done: Some(Box::new(move |res| match res {
                                    Ok(()) => { let _ = tx_done.send(Ok(None)); }
                                    Err(e) => { let _ = tx_done.send(Err(e)); }
                                })),
                            })
                        };
                        Some(x.generate_batch_continuous(prompts, max_news, samplers, seeds, stop_lists, cbs, max_batch, &mut poll_v3))
                    }
                    V3Runner::Pipe(_) => None,
                },
            );
        });
        let init = rrx.recv().map_err(|_| "deepseek-v3 worker exited".to_string());
        let (vocab_size, hidden_size, model_type, kv_compression, max_pos, adapters) = match init {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => { let _ = worker.join(); return Err(e); }
            Err(e) => { let _ = worker.join(); return Err(e); }
        };
        Ok(Self {
            tx: Mutex::new(Some(jtx)),
            worker: Mutex::new(Some(worker)),
            vocab_size,
            hidden_size,
            model_type,
            kv_compression,
            max_pos,
            adapters,
            last_spec_stats: Arc::new(Mutex::new(None)),
        })
    }

    #[allow(dead_code)]
    pub fn spawn_v4(path: std::path::PathBuf) -> Result<Self, String> {
        Self::spawn_v4_with_options(path, Vec::new(), 256)
    }

    pub fn spawn_v4_with_options(
        path: std::path::PathBuf,
        adapters: Vec<(String, std::path::PathBuf)>,
        prefix_cache_mb: usize,
    ) -> Result<Self, String> {
        Self::spawn_v4_with_backend(path, adapters, prefix_cache_mb, vec![0], None, LinearFormat::F32, || {
            Ok(HostBackend::new(1))
        })
    }

    pub fn spawn_v4_with_backend<B: Backend + 'static>(
        path: std::path::PathBuf,
        adapters: Vec<(String, std::path::PathBuf)>,
        prefix_cache_mb: usize,
        devices: Vec<usize>,
        split: Option<Vec<usize>>,
        fmt: LinearFormat,
        mut make_backend: impl FnMut() -> Result<B, String> + Send + 'static,
    ) -> Result<Self, String> {
        enum V4Runner<B: Backend> {
            Single(DeepSeekV4BackendRunner<B>),
            Pipe(DeepSeekV4PipeRunner<B>),
        }
        let (rtx, rrx) = channel();
        let (jtx, jrx) = channel::<DsQuantReq>();
        let worker = std::thread::spawn(move || {
            let loaded: Result<V4Runner<B>, String> = if devices.len() > 1 {
                let mut bes = Vec::with_capacity(devices.len());
                for _ in 0..devices.len() {
                    match make_backend() {
                        Ok(b) => bes.push(b),
                        Err(e) => {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                }
                if path.is_dir() {
                    DeepSeekV4PipeRunner::from_hf_dir_sharded_with_devices(&path, fmt, bes, &devices, split.as_deref(), 0, 0.0, 42)
                        .map(V4Runner::Pipe)
                } else {
                    DeepSeekV4PipeRunner::from_hsfq_sharded_with_devices(&path, bes, &devices, split.as_deref(), 0, 0.0, 42)
                        .map(V4Runner::Pipe)
                }
            } else {
                let be = match make_backend() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = rtx.send(Err(e));
                        return;
                    }
                };
                if path.is_dir() {
                    DeepSeekV4BackendRunner::load_hf_dir(be, &path, fmt).map(V4Runner::Single)
                } else {
                    DeepSeekV4BackendRunner::load_hsfq(be, &path).map(V4Runner::Single)
                }
            };
            let mut runner = match loaded {
                Ok(mut r) => {
                    match &mut r {
                        V4Runner::Single(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                        V4Runner::Pipe(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                    }
                    for (name, apath) in &adapters {
                        let reg = match &mut r {
                            V4Runner::Single(x) => x.register_lora_adapter(name, apath),
                            V4Runner::Pipe(x) => x.register_lora_adapter(name, apath),
                        };
                        match reg {
                            Ok(id) => {
                                eprintln!(
                                    "[moe serve] registered DeepSeek-V4 LoRA adapter '{name}' (id={id}) from {}",
                                    apath.display()
                                );
                            }
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        }
                    }
                    if !adapters.is_empty() {
                        let sel = match &mut r {
                            V4Runner::Single(x) => x.select_lora_adapter(None),
                            V4Runner::Pipe(x) => x.select_lora_adapter(None),
                        };
                        if let Err(e) = sel {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                    let (cfg, registered) = match &r {
                        V4Runner::Single(x) => (&x.cfg, x.registered_adapters()),
                        V4Runner::Pipe(x) => (&x.cfg, x.registered_adapters()),
                    };
                    let _ = rtx.send(Ok((
                        cfg.vocab_size,
                        cfg.hidden_size,
                        cfg.model_type.clone(),
                        cfg.kv_compression_ratio(),
                        cfg.max_position_embeddings,
                        registered,
                    )));
                    r
                }
                Err(e) => {
                    let _ = rtx.send(Err(e));
                    return;
                }
            };
            let ds_chunk = std::env::var("HSF_DS_BATCH_CHUNK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if prefix_cache_mb > 0 { 16 } else { 0 });
            run_ds_quant_worker_loop(
                jrx,
                ds_chunk,
                &mut runner,
                |runner, adp| {
                    let has_adapters = match runner {
                        V4Runner::Single(x) => !x.registered_adapters().is_empty(),
                        V4Runner::Pipe(x) => !x.registered_adapters().is_empty(),
                    };
                    if has_adapters || adp.is_some() {
                        match runner {
                            V4Runner::Single(x) => x.select_lora_adapter(adp).map(|_| ()),
                            V4Runner::Pipe(x) => x.select_lora_adapter(adp).map(|_| ()),
                        }
                    } else {
                        Ok(())
                    }
                },
                |runner, prompt, _visual_spans, max_new, sampler, seed, stops, on_logits, cb| match runner {
                    V4Runner::Single(x) => x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb),
                    V4Runner::Pipe(x) => x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb),
                },
                |runner, prompts, max_news, samplers, seeds, stop_lists, cbs, _max_batch, _poll_compat| match runner {
                    V4Runner::Single(x) => Some(x.generate_batch_concurrent(prompts, max_news, samplers, seeds, stop_lists, cbs)),
                    V4Runner::Pipe(_) => None,
                },
            );
        });
        let init = rrx.recv().map_err(|_| "deepseek-v4 worker exited".to_string());
        let (vocab_size, hidden_size, model_type, kv_compression, max_pos, adapters) = match init {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => { let _ = worker.join(); return Err(e); }
            Err(e) => { let _ = worker.join(); return Err(e); }
        };
        Ok(Self {
            tx: Mutex::new(Some(jtx)),
            worker: Mutex::new(Some(worker)),
            vocab_size,
            hidden_size,
            model_type,
            kv_compression,
            max_pos,
            adapters,
            last_spec_stats: Arc::new(Mutex::new(None)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_gemma_with_backend<B: Backend + 'static>(
        path: std::path::PathBuf,
        default_adapter: Option<std::path::PathBuf>,
        adapters: Vec<(String, std::path::PathBuf)>,
        draft_model: Option<std::path::PathBuf>,
        spec_k: usize,
        prefix_cache_mb: usize,
        devices: Vec<usize>,
        split: Option<Vec<usize>>,
        fmt: LinearFormat,
        mut make_backend: impl FnMut() -> Result<B, String> + Send + 'static,
    ) -> Result<Self, String> {
        enum GemmaRunner<B: Backend> {
            Single(GemmaBackendRunner<B>),
            Pipe(GemmaPipeRunner<B>),
        }
        fn resolve_adapter_file(p: &std::path::Path) -> std::path::PathBuf {
            if p.is_dir() {
                if p.join("adapter_model.safetensors").is_file() {
                    p.join("adapter_model.safetensors")
                } else if p.join("lora.safetensors").is_file() {
                    p.join("lora.safetensors")
                } else {
                    p.join("adapter.safetensors")
                }
            } else {
                p.to_path_buf()
            }
        }
        let (rtx, rrx) = channel();
        let (jtx, jrx) = channel::<DsQuantReq>();
        let last_spec_stats: Arc<Mutex<Option<SpeculativeStats>>> = Arc::new(Mutex::new(None));
        let stats_sink = Arc::clone(&last_spec_stats);
        let worker = std::thread::spawn(move || {
            let loaded: Result<GemmaRunner<B>, String> = if devices.len() > 1 {
                if draft_model.is_some() {
                    let _ = rtx.send(Err("Gemma speculative decoding (--draft-model) requires a single-device target".into()));
                    return;
                }
                let mut bes = Vec::with_capacity(devices.len());
                for _ in 0..devices.len() {
                    match make_backend() {
                        Ok(b) => bes.push(b),
                        Err(e) => {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                }
                if path.is_dir() {
                    GemmaPipeRunner::from_hf_dir_sharded_with_devices(&path, fmt, bes, &devices, split.as_deref(), 0, 0.0, false, 42)
                        .map(GemmaRunner::Pipe)
                } else {
                    GemmaPipeRunner::from_hsfq_sharded_with_devices(&path, bes, &devices, split.as_deref(), 0, 0.0, false, 42)
                        .map(GemmaRunner::Pipe)
                }
            } else {
                let be = match make_backend() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = rtx.send(Err(e));
                        return;
                    }
                };
                if path.is_dir() {
                    GemmaBackendRunner::load_hf_dir(be, &path, fmt).map(GemmaRunner::Single)
                } else {
                    GemmaBackendRunner::load_hsfq(be, &path).map(GemmaRunner::Single)
                }
            };
            let mut draft_runner: Option<GemmaBackendRunner<B>> = None;
            let runner = match loaded {
                Ok(mut r) => {
                    match &mut r {
                        GemmaRunner::Single(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                        GemmaRunner::Pipe(x) => x.set_prefix_cache_mb(prefix_cache_mb),
                    }
                    if let Some(ref ap) = default_adapter {
                        let file = resolve_adapter_file(ap);
                        let res = match &mut r {
                            GemmaRunner::Single(x) => x.load_lora(&file),
                            GemmaRunner::Pipe(x) => x.load_lora(&file),
                        };
                        match res {
                            Ok(()) => eprintln!("[moe gemma] loaded LoRA adapter {}", file.display()),
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        }
                    }
                    for (name, apath) in &adapters {
                        let file = resolve_adapter_file(apath);
                        let reg = match &mut r {
                            GemmaRunner::Single(x) => x.register_lora_adapter(name, &file),
                            GemmaRunner::Pipe(x) => x.register_lora_adapter(name, &file),
                        };
                        match reg {
                            Ok(id) => {
                                eprintln!(
                                    "[moe serve] registered Gemma LoRA adapter '{name}' (id={id}) from {}",
                                    file.display()
                                );
                            }
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        }
                    }
                    if !adapters.is_empty() && default_adapter.is_none() {
                        let sel = match &mut r {
                            GemmaRunner::Single(x) => x.select_lora_adapter(None),
                            GemmaRunner::Pipe(x) => x.select_lora_adapter(None),
                        };
                        if let Err(e) = sel {
                            let _ = rtx.send(Err(e));
                            return;
                        }
                    }
                    if let Some(ref dpath) = draft_model {
                        let t0_d = std::time::Instant::now();
                        let dbe = match make_backend() {
                            Ok(b) => b,
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        };
                        let d_loaded = if dpath.is_dir() {
                            GemmaBackendRunner::load_hf_dir(dbe, dpath, fmt)
                        } else {
                            GemmaBackendRunner::load_hsfq(dbe, dpath)
                        };
                        match d_loaded {
                            Ok(dr) => {
                                let tvocab = match &r {
                                    GemmaRunner::Single(x) => x.cfg.vocab_size,
                                    GemmaRunner::Pipe(x) => x.cfg.vocab_size,
                                };
                                if dr.cfg.vocab_size != tvocab {
                                    let _ = rtx.send(Err(format!(
                                        "Gemma draft vocab ({}) != target vocab ({tvocab})",
                                        dr.cfg.vocab_size
                                    )));
                                    return;
                                }
                                eprintln!(
                                    "[moe gemma] loaded draft {} ({} layers, vocab {}) in {:.2}s | spec-k {}",
                                    dpath.display(),
                                    dr.cfg.num_hidden_layers,
                                    dr.cfg.vocab_size,
                                    t0_d.elapsed().as_secs_f64(),
                                    spec_k.max(1)
                                );
                                draft_runner = Some(dr);
                            }
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        }
                    }
                    let (cfg, registered) = match &r {
                        GemmaRunner::Single(x) => (&x.cfg, x.registered_adapters()),
                        GemmaRunner::Pipe(x) => (&x.cfg, x.registered_adapters()),
                    };
                    let _ = rtx.send(Ok((
                        cfg.vocab_size,
                        cfg.hidden_size,
                        cfg.model_type.clone(),
                        1.0,
                        cfg.max_position_embeddings,
                        registered,
                    )));
                    r
                }
                Err(e) => {
                    let _ = rtx.send(Err(e));
                    return;
                }
            };
            let ds_chunk = std::env::var("HSF_DS_BATCH_CHUNK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if prefix_cache_mb > 0 && draft_runner.is_none() { 16 } else { 0 });
            let mut gstate = (runner, draft_runner);
            run_ds_quant_worker_loop(
                jrx,
                ds_chunk,
                &mut gstate,
                |(runner, _), adp| {
                    let has_adapters = match runner {
                        GemmaRunner::Single(x) => !x.registered_adapters().is_empty(),
                        GemmaRunner::Pipe(x) => !x.registered_adapters().is_empty(),
                    };
                    if has_adapters || adp.is_some() {
                        match runner {
                            GemmaRunner::Single(x) => x.select_lora_adapter(adp).map(|_| ()),
                            GemmaRunner::Pipe(x) => x.select_lora_adapter(adp).map(|_| ()),
                        }
                    } else {
                        Ok(())
                    }
                },
                |(runner, draft_runner), prompt, visual_spans, max_new, sampler, seed, stops, on_logits, cb| match (runner, draft_runner) {
                    (GemmaRunner::Single(x), Some(d)) => {
                        match speculative_generate_gemma(x, d, prompt, max_new, spec_k.max(1), sampler, seed, stops, on_logits, cb) {
                            Ok((toks, st)) => {
                                if let Ok(mut g) = stats_sink.lock() {
                                    *g = Some(st);
                                }
                                Ok(toks)
                            }
                            Err(e) => Err(e),
                        }
                    }
                    (GemmaRunner::Single(x), None) if !visual_spans.is_empty() => {
                        if let Ok(mut g) = stats_sink.lock() {
                            *g = None;
                        }
                        x.generate_with_embeds(prompt, visual_spans, max_new, sampler, seed, stops, on_logits, cb)
                    }
                    (GemmaRunner::Single(x), None) => {
                        if let Ok(mut g) = stats_sink.lock() {
                            *g = None;
                        }
                        x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb)
                    }
                    (GemmaRunner::Pipe(x), _) => {
                        if let Ok(mut g) = stats_sink.lock() {
                            *g = None;
                        }
                        x.generate_with_prefix_cache(prompt, max_new, sampler, seed, stops, on_logits, cb)
                    }
                },
                |(runner, draft_runner), prompts, max_news, samplers, seeds, stop_lists, cbs, max_batch, poll_compat| match (runner, draft_runner) {
                    (GemmaRunner::Single(x), None) => {
                        if let Ok(mut g) = stats_sink.lock() {
                            *g = None;
                        }
                        let mut poll_g = || {
                            let r = poll_compat()?;
                            let tx_tok = r.tx.clone();
                            let tx_done = r.tx;
                            Some(helium_moe::gemma_gpu::GemmaBatchReq {
                                prompt: r.ctx,
                                max_new: r.max_new.saturating_sub(r.produced),
                                sampler: r.sampler,
                                seed: r.seed,
                                stops: r.stops,
                                on_token: Box::new(move |tok| tx_tok.send(Ok(Some(tok))).is_ok()),
                                on_done: Some(Box::new(move |res| match res {
                                    Ok(()) => { let _ = tx_done.send(Ok(None)); }
                                    Err(e) => { let _ = tx_done.send(Err(e)); }
                                })),
                            })
                        };
                        Some(x.generate_batch_continuous(prompts, max_news, samplers, seeds, stop_lists, cbs, max_batch, &mut poll_g))
                    }
                    _ => None,
                },
            );
        });
        let init = rrx.recv().map_err(|_| "gemma worker exited".to_string());
        let (vocab_size, hidden_size, model_type, kv_compression, max_pos, adapters) = match init {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => { let _ = worker.join(); return Err(e); }
            Err(e) => { let _ = worker.join(); return Err(e); }
        };
        Ok(Self {
            tx: Mutex::new(Some(jtx)),
            worker: Mutex::new(Some(worker)),
            vocab_size,
            hidden_size,
            model_type,
            kv_compression,
            max_pos,
            adapters,
            last_spec_stats,
        })
    }

    pub fn last_spec_stats(&self) -> Option<SpeculativeStats> {
        self.last_spec_stats.lock().ok().and_then(|g| *g)
    }

    pub fn registered_adapters(&self) -> Vec<String> {
        self.adapters.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        prompt: &[u32],
        visual_spans: Vec<(usize, Vec<f32>)>,
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        adapter: Option<String>,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        let (tx, rx) = channel();
        self.tx
            .lock()
            .map_err(|_| "deepseek worker lock poisoned")?
            .as_ref()
            .ok_or("deepseek worker stopped")?
            .send(DsQuantReq {
                prompt: prompt.to_vec(),
                visual_spans,
                max_new,
                sampler: sampler.clone(),
                seed,
                stops: stops.to_vec(),
                response_format: response_format.clone(),
                vocab: vocab.to_vec(),
                adapter,
                tx,
            })
            .map_err(|_| "deepseek worker stopped")?;
        let mut out = Vec::new();
        while let Ok(msg) = rx.recv() {
            match msg? {
                Some(tok) => {
                    out.push(tok);
                    on_token(tok);
                }
                None => break,
            }
        }
        Ok(out)
    }
}

/// DeepSeek / Gemma model backend for HTTP serving (V2/V3/V4 & Gemma 1/2/3/4, FP32 HF dir or quantized `.hsfq`).
pub enum DeepSeekServeModel {
    V3Fp32(DeepSeekV3Model),
    V4Fp32(DeepSeekV4Model),
    GemmaFp32(GemmaModel),
    Quant(DsQuantHandle),
}

impl DeepSeekServeModel {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::V3Fp32(m) => m.cfg.vocab_size,
            Self::V4Fp32(m) => m.cfg.vocab_size,
            Self::GemmaFp32(m) => m.cfg.vocab_size,
            Self::Quant(q) => q.vocab_size,
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            Self::V3Fp32(m) => m.cfg.hidden_size,
            Self::V4Fp32(m) => m.cfg.hidden_size,
            Self::GemmaFp32(m) => m.cfg.hidden_size,
            Self::Quant(q) => q.hidden_size,
        }
    }

    pub fn registered_adapters(&self) -> Vec<String> {
        match self {
            Self::Quant(q) => q.registered_adapters(),
            Self::V3Fp32(_) | Self::V4Fp32(_) | Self::GemmaFp32(_) => Vec::new(),
        }
    }

    pub fn last_spec_stats(&self) -> Option<SpeculativeStats> {
        match self {
            Self::Quant(q) => q.last_spec_stats(),
            Self::V3Fp32(_) | Self::V4Fp32(_) | Self::GemmaFp32(_) => None,
        }
    }

    pub fn model_type(&self) -> String {
        match self {
            Self::V3Fp32(m) => m.cfg.model_type.clone(),
            Self::V4Fp32(m) => m.cfg.model_type.clone(),
            Self::GemmaFp32(m) => m.cfg.model_type.clone(),
            Self::Quant(q) => q.model_type.clone(),
        }
    }

    pub fn kv_compression_ratio(&self) -> f64 {
        match self {
            Self::V3Fp32(m) => m.cfg.kv_compression_ratio(),
            Self::V4Fp32(m) => m.cfg.kv_compression_ratio(),
            Self::GemmaFp32(_) => 1.0,
            Self::Quant(q) => q.kv_compression,
        }
    }

    pub fn max_position_embeddings(&self) -> usize {
        match self {
            Self::V3Fp32(m) => m.cfg.max_position_embeddings,
            Self::V4Fp32(m) => m.cfg.max_position_embeddings,
            Self::GemmaFp32(m) => m.cfg.max_position_embeddings,
            Self::Quant(q) => q.max_pos,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_format(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        self.generate_with_format_and_adapter(prompt, max_new, sampler, seed, stops, response_format, vocab, None, on_token)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_format_and_adapter(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        adapter: Option<String>,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        self.generate_with_format_adapter_and_embeds(prompt, Vec::new(), max_new, sampler, seed, stops, response_format, vocab, adapter, on_token)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_format_adapter_and_embeds(
        &self,
        prompt: &[u32],
        visual_spans: Vec<(usize, Vec<f32>)>,
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        adapter: Option<String>,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        match self {
            Self::Quant(q) => q.generate(prompt, visual_spans, max_new, sampler, seed, stops, response_format, vocab, adapter, on_token),
            Self::V3Fp32(_) | Self::V4Fp32(_) | Self::GemmaFp32(_) => {
                if let Some(a) = adapter.as_deref().filter(|a| *a != "base") {
                    return Err(format!("adapter '{a}' requires quantized/runner backend"));
                }
                let constraint_cell = std::cell::RefCell::new(JsonConstraint::from_response_format(response_format));
                let mut mask_fn = |logits: &mut [f32]| {
                    if let Some(ref c) = *constraint_cell.borrow() {
                        c.mask_logits(vocab, logits);
                    }
                };
                let on_logits: Option<&mut dyn FnMut(&mut [f32])> = if !vocab.is_empty() { Some(&mut mask_fn) } else { None };
                let mut done_delim = false;
                let mut cb = |tok: u32| {
                    if done_delim {
                        return;
                    }
                    if let Some(ref mut c) = *constraint_cell.borrow_mut() {
                        if let Some(ts) = vocab.get(tok as usize) {
                            c.advance(ts);
                        }
                        if c.is_finished_delimited() {
                            done_delim = true;
                        }
                    }
                    on_token(tok);
                };
                match self {
                    Self::V3Fp32(m) => m.generate_with_sampler_constrained(prompt, max_new, sampler, seed, stops, on_logits, &mut cb),
                    Self::V4Fp32(m) => m.generate_with_sampler(prompt, max_new, sampler, seed, stops, on_logits, &mut cb),
                    Self::GemmaFp32(m) => Ok(m.generate_with_sampler_constrained(prompt, max_new, sampler, seed, stops, None, on_logits, &mut cb)),
                    Self::Quant(_) => unreachable!(),
                }
            }
        }
    }
}

/// HTTP-side handle implementing [`ChatEngine`] for DeepSeek-V2 / V3 / V4 models (HF dir or `.hsfq`).
pub struct DeepSeekChat {
    pub model: DeepSeekServeModel,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    /// Registered named LoRA adapters available for per-request hot-swapping.
    pub adapters: Vec<String>,
    pub backend: String,
    pub max_ctx: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub rag_max_chars: usize,
    pub rag_min_score: f32,
    pub default_repetition_penalty: f32,
    pub system: Option<String>,
    pub vision: Option<Arc<VisionEncoder>>,
}

impl DeepSeekChat {
    /// Return all model IDs advertised by `GET /v1/models`: base `model_id` plus `<model_id>:<name>` and `<name>`
    /// for every registered LoRA adapter.
    pub fn list_models(&self) -> Vec<String> {
        let mut out = vec![self.model_id.clone()];
        for name in &self.adapters {
            let qualified = format!("{}:{name}", self.model_id);
            if !out.contains(&qualified) {
                out.push(qualified);
            }
            if !out.contains(name) {
                out.push(name.clone());
            }
        }
        out
    }

    /// Resolve a requested OpenAI `"model"` field into `(job_adapter, response_model_id)`.
    pub fn resolve_model(&self, req_model: Option<&str>) -> Result<(Option<String>, String), String> {
        let Some(m) = req_model.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok((None, self.model_id.clone()));
        };
        if m == "base" {
            return Ok((Some("base".to_string()), "base".to_string()));
        }
        if m == self.model_id {
            return Ok((None, self.model_id.clone()));
        }
        let prefixed = m
            .strip_prefix(&format!("{}:", self.model_id))
            .or_else(|| m.strip_prefix("base:"));
        if let Some(name) = prefixed {
            if self.adapters.iter().any(|a| a == name) {
                return Ok((Some(name.to_string()), m.to_string()));
            }
            return Err(format!(
                "unknown adapter '{name}' in model '{m}' (available: {})",
                self.list_models().join(", ")
            ));
        }
        if self.adapters.iter().any(|a| a == m) {
            return Ok((Some(m.to_string()), m.to_string()));
        }
        if !self.adapters.is_empty() {
            return Err(format!(
                "unknown model '{m}' (available: {})",
                self.list_models().join(", ")
            ));
        }
        Ok((None, self.model_id.clone()))
    }

    fn run(
        &self,
        prompt_ids: Vec<i32>,
        visual_spans: Vec<(usize, Vec<f32>)>,
        p: &GenParams,
        think: Option<(bool, bool)>,
        response_format: &ResponseFormat,
        adapter: Option<String>,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!(
                "prompt has {} tokens; context limit is {}",
                prompt_ids.len(),
                self.max_ctx
            ));
        }
        let vocab_sz = self.model.vocab_size();
        let vocab = vocab_sz as i32;
        if let Some(&bad) = prompt_ids.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(format!("prompt token {bad} out of range (vocab {vocab})"));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let rep_pen = p.repetition_penalty.unwrap_or(self.default_repetition_penalty).clamp(0.5, 2.0);
        let sampler = SamplerConfig {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: 0.0,
            repetition_penalty: rep_pen,
        };
        let prompt_u32: Vec<u32> = prompt_ids.iter().map(|&t| t as u32).collect();
        let stops_u32: Vec<u32> = self.stops.iter().filter_map(|&t| u32::try_from(t).ok()).collect();

        let (starts_in, enabled) = think.unwrap_or((false, false));
        let mut split = ThinkSplitter::new(starts_in, enabled);
        let mut toks: Vec<i32> = Vec::new();
        let mut emitted = 0usize;
        let (mut content, mut reasoning) = (String::new(), String::new());
        let hold = p.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut pending = String::new();
        let mut alive = true;
        let mut stop_hit = false;
        let mut finished_by_stop_tok = false;

        let mut emit = |pieces: Vec<(bool, String)>,
                        flush: bool,
                        content: &mut String,
                        reasoning: &mut String,
                        pending: &mut String,
                        stop_hit: &mut bool,
                        alive: &mut bool| {
            for (is_r, t) in pieces {
                if is_r {
                    reasoning.push_str(&t);
                    if *alive {
                        *alive = on_delta(Delta::Reasoning(&t));
                    }
                } else {
                    pending.push_str(&t);
                }
            }
            if let Some(pos) = p.stop.iter().filter_map(|s| pending.find(s.as_str())).min() {
                pending.truncate(pos);
                *stop_hit = true;
            }
            let keep = if *stop_hit || flush { 0 } else { hold.saturating_sub(1) };
            let mut cut = pending.len().saturating_sub(keep);
            while cut > 0 && !pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let out: String = pending.drain(..cut).collect();
                content.push_str(&out);
                if *alive {
                    *alive = on_delta(Delta::Content(&out));
                }
            }
        };

        let vocab_table = if !matches!(response_format, ResponseFormat::Text) {
            build_vocab_table(&self.tok, vocab_sz)
        } else {
            Vec::new()
        };

        self.model.generate_with_format_adapter_and_embeds(
            &prompt_u32,
            visual_spans,
            max_new,
            &sampler,
            p.seed,
            &stops_u32,
            response_format,
            &vocab_table,
            adapter,
            |tok| {
                if stop_hit || !alive {
                    return;
                }
                let ti = tok as i32;
                toks.push(ti);
                if self.stops.contains(&ti) {
                    finished_by_stop_tok = true;
                    return;
                }
                let text = self.tok.decode(&toks);
                let mut safe = text.len();
                if text.ends_with('\u{FFFD}') {
                    safe = text.trim_end_matches('\u{FFFD}').len();
                }
                if safe > emitted && text.is_char_boundary(emitted) {
                    let pieces = split.feed(&text[emitted..safe]);
                    emitted = safe;
                    emit(pieces, false, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
                }
            },
        )?;

        if !stop_hit {
            let pieces = split.finish();
            emit(pieces, true, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
        }
        let finish = if finished_by_stop_tok || stop_hit || !alive {
            "stop".to_string()
        } else {
            "length".to_string()
        };
        let reasoning = if enabled && !reasoning.trim().is_empty() {
            Some(reasoning.trim_matches('\n').to_string())
        } else {
            None
        };
        Ok(ChatResult {
            content,
            reasoning,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: toks.len(),
            finish_reason: finish,
        })
    }

    pub fn chat_with_adapter(
        &self,
        adapter: Option<String>,
        req: &ChatRequest,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        // When a VisionEncoder matching the LM hidden size is loaded and the request contains
        // images, run GPU-accelerated SigLIP forward and splice true visual embeddings directly
        // into the LM input stream (`inputs_embeds`) instead of text-summary injection.
        let mut visual_spans: Vec<(usize, Vec<f32>)> = Vec::new();
        let lm_h = self.model.hidden_size();
        let has_images = req.messages.iter().any(|m| !m.images.is_empty());
        let use_true_embeds = has_images
            && self.vision.as_deref().is_some_and(|v| v.config.lm_hidden_size == lm_h);
        let prompt = build_chat_prompt(
            req,
            self.system.as_deref(),
            self.rag.as_ref(),
            self.rag_top_k,
            self.rag_max_chars,
            self.rag_min_score,
            &self.tmpl,
            self.default_think,
            if use_true_embeds { None } else { self.vision.as_deref() },
            lm_h,
        )?;
        let mut ids = self.tok.encode(&prompt);
        if use_true_embeds {
            let enc = self.vision.as_deref().unwrap();
            let mut prefix_placeholders: Vec<i32> = Vec::new();
            for img_in in req.messages.iter().flat_map(|m| m.images.iter()) {
                let rgb = decode_image_input(img_in)?;
                let vis_t = enc.encode_image(&rgb)?;
                let n_vis = vis_t.shape[0];
                let start_idx = prefix_placeholders.len();
                prefix_placeholders.resize(start_idx + n_vis, 0);
                visual_spans.push((start_idx, vis_t.data));
            }
            if !prefix_placeholders.is_empty() {
                prefix_placeholders.extend_from_slice(&ids);
                ids = prefix_placeholders;
            }
        }
        let constrained = !matches!(req.response_format, ResponseFormat::Text);
        let req_think = req.enable_thinking.unwrap_or(self.default_think);
        let enabled = !constrained && self.tmpl.mode != ThinkMode::Off && (req_think || self.tmpl.family == TemplateFamily::Gemma4);
        let think = if !enabled { None } else { Some((req_think && self.tmpl.starts_in_think(), true)) };
        self.run(ids, visual_spans, &req.params, think, &req.response_format, adapter, on_delta)
    }

    pub fn complete_with_adapter(
        &self,
        adapter: Option<String>,
        prompt: &str,
        params: &GenParams,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), Vec::new(), params, None, &ResponseFormat::Text, adapter, on_delta)
    }
}

impl ChatEngine for DeepSeekChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        let adapters_json = if self.adapters.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = self.adapters.iter().map(|a| format!("\"{}\"", json_escape(a))).collect();
            format!(",\"adapters\":[{}]", items.join(","))
        };
        let vision_json = if self.vision.is_some() { ",\"vision\":true" } else { "" };
        format!(
            "\"backend\":\"{}\",\"family\":\"{}\",\"max_context\":{},\"mla_kv_compression\":{:.2}{}{}",
            json_escape(&self.backend),
            self.model.model_type(),
            self.max_ctx,
            self.model.kv_compression_ratio(),
            adapters_json,
            vision_json
        )
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.chat_with_adapter(None, req, on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.complete_with_adapter(None, prompt, params, on_delta)
    }
}

impl MultiLoraChatEngine for DeepSeekChat {
    fn list_models(&self) -> Vec<String> {
        DeepSeekChat::list_models(self)
    }
    fn resolve_model(&self, req_model: Option<&str>) -> Result<(Option<String>, String), String> {
        DeepSeekChat::resolve_model(self, req_model)
    }
    fn chat_with_adapter(
        &self,
        adapter: Option<String>,
        req: &ChatRequest,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        DeepSeekChat::chat_with_adapter(self, adapter, req, on_delta)
    }
    fn complete_with_adapter(
        &self,
        adapter: Option<String>,
        prompt: &str,
        params: &GenParams,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        DeepSeekChat::complete_with_adapter(self, adapter, prompt, params, on_delta)
    }
}
