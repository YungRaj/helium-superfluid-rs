//! `helium moe serve`: OpenAI-compatible server backed by the Qwen3-MoE runtime.
//!
//! The device model lives on ONE worker thread (GPU state is not shared across threads); HTTP threads
//! (helium-serve's `serve_engine`) format the prompt with the model's chat template, send a job to the worker
//! and receive generated tokens in chunks of `stream_chunk` tokens. When multiple requests are queued at once
//! (up to `eng.max_batch`, non-speculative), the worker dynamically batches them into a single `generate_batch`
//! pass and dispatches tokens/finish reasons back to each request's channel cleanly.

use super::chat::{render_tools_system_block, ChatTemplate, MoeTokenizer, Msg, ThinkMode, ThinkSplitter};
use super::data::augment_with_rag;
use super::engine::Engine;
use helium_core::{RagIndex, SamplerConfig};
use helium_moe::deepseek::DeepSeekV3Model;
use helium_moe::gpu::Backend;
use helium_serve::{ChatEngine, ChatRequest, ChatResult, Delta, GenParams};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Mutex;

pub enum Ev {
    Toks(Vec<i32>),
    Done { finished: bool },
    Err(String),
}

pub struct Job {
    pub prompt: Vec<i32>,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub events: Sender<Ev>,
}

struct ActiveJob {
    ctx: Vec<i32>,
    max_new: usize,
    produced: usize,
    sampler: SamplerConfig,
    seed: u64,
    iter: u64,
    events: Sender<Ev>,
}

impl ActiveJob {
    fn left(&self) -> usize {
        self.max_new.saturating_sub(self.produced)
    }
}

fn sampler_eq(a: &SamplerConfig, b: &SamplerConfig) -> bool {
    a.temperature.to_bits() == b.temperature.to_bits()
        && a.top_k == b.top_k
        && a.top_p.to_bits() == b.top_p.to_bits()
        && a.min_p.to_bits() == b.min_p.to_bits()
        && a.repetition_penalty.to_bits() == b.repetition_penalty.to_bits()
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
        max_new,
        produced: 0,
        sampler: job.sampler,
        seed: job.seed,
        iter: 0,
        events: job.events,
    })
}

/// Worker loop: runs jobs with continuous / dynamic request batching until every sender is dropped.
pub fn worker_loop<B: Backend>(eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize) {
    let max_batch = eng.max_batch.max(1);
    let mut active: Vec<ActiveJob> = Vec::with_capacity(max_batch);
    let mut disconnected = false;

    loop {
        // Block for the first request when idle.
        while active.is_empty() {
            match jobs.recv() {
                Ok(job) => {
                    if let Some(aj) = admit_job(eng, job) {
                        active.push(aj);
                    }
                }
                Err(_) => return,
            }
        }

        // Immediately drain up to `max_batch - active.len()` additional ready requests (non-speculative only).
        if eng.draft.is_none() && !disconnected {
            while active.len() < max_batch {
                match jobs.try_recv() {
                    Ok(job) => {
                        if let Some(aj) = admit_job(eng, job) {
                            active.push(aj);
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

        // Single-request path (zero extra latency; also used when speculative decoding is active).
        if active.len() == 1 || eng.draft.is_some() {
            let mut keep = true;
            {
                let job = &mut active[0];
                let left = job.left();
                let n = if stream_chunk == 0 { left } else { stream_chunk.min(left) };
                let seed = job.seed.wrapping_add(job.iter.wrapping_mul(0x9E37_79B9));
                let res = if eng.draft.is_some() {
                    eng.generate_speculative(&job.ctx, n, &job.sampler, seed).map(|(g, _)| g)
                } else {
                    eng.generate(std::slice::from_ref(&job.ctx), n, &job.sampler, seed).map(|mut v| v.remove(0))
                };
                job.iter += 1;
                match res {
                    Ok(g) => {
                        job.produced += g.tokens.len();
                        job.ctx.extend_from_slice(&g.tokens);
                        let done = g.finished || job.produced >= job.max_new || g.tokens.is_empty();
                        if job.events.send(Ev::Toks(g.tokens)).is_err() {
                            keep = false; // client went away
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
            if !keep {
                active.remove(0);
            }
            continue;
        }

        // Batched path (`active.len() >= 2`, non-speculative):
        // Group active requests by compatible `SamplerConfig` so every request honors its own sampling params.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (idx, job) in active.iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|g| sampler_eq(&active[g[0]].sampler, &job.sampler)) {
                g.push(idx);
            } else {
                groups.push(vec![idx]);
            }
        }

        let mut keep = vec![true; active.len()];
        for group in groups {
            let sampler = active[group[0]].sampler.clone();
            let longest = group.iter().map(|&i| active[i].ctx.len()).max().unwrap_or(0);
            let ctx_headroom = eng.cfg.max_position_embeddings.saturating_sub(longest).max(1);
            let batch_n = group
                .iter()
                .map(|&i| {
                    let left = active[i].left();
                    if stream_chunk == 0 { left } else { stream_chunk.min(left) }
                })
                .max()
                .unwrap_or(0)
                .min(ctx_headroom);
            if batch_n == 0 {
                for &i in &group {
                    let _ = active[i].events.send(Ev::Done { finished: false });
                    keep[i] = false;
                }
                continue;
            }
            let seed = active[group[0]].seed.wrapping_add(active[group[0]].iter.wrapping_mul(0x9E37_79B9));
            let prompts: Vec<Vec<i32>> = group.iter().map(|&i| active[i].ctx.clone()).collect();
            let res = eng.generate(&prompts, batch_n, &sampler, seed);
            for &i in &group {
                active[i].iter += 1;
            }
            match res {
                Ok(outs) => {
                    for (&i, mut g) in group.iter().zip(outs) {
                        let job = &mut active[i];
                        let left = job.left();
                        let truncated = g.tokens.len() > left;
                        if truncated {
                            g.tokens.truncate(left);
                        }
                        let finished = if truncated {
                            g.tokens.last().is_some_and(|t| eng.stops.contains(t))
                        } else {
                            g.finished
                        };
                        job.produced += g.tokens.len();
                        job.ctx.extend_from_slice(&g.tokens);
                        let done = finished || job.produced >= job.max_new || g.tokens.is_empty();
                        if job.events.send(Ev::Toks(g.tokens)).is_err() {
                            keep[i] = false; // client went away
                        } else if done {
                            let _ = job.events.send(Ev::Done { finished });
                            keep[i] = false;
                        }
                    }
                }
                Err(e) => {
                    for &i in &group {
                        let _ = active[i].events.send(Ev::Err(e.clone()));
                        keep[i] = false;
                    }
                }
            }
        }

        let mut idx = 0;
        active.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }
}

/// HTTP-side handle implementing [`ChatEngine`].
pub struct MoeChat {
    pub tx: Mutex<Sender<Job>>,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    pub backend: String,
    pub max_ctx: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub system: Option<String>,
}

impl MoeChat {
    fn run(&self, prompt_ids: Vec<i32>, p: &GenParams, think: Option<(bool, bool)>, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!("prompt has {} tokens; context limit is {}", prompt_ids.len(), self.max_ctx));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let sampler = SamplerConfig { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, min_p: 0.0, repetition_penalty: 1.0 };
        let (etx, erx) = channel();
        self.tx
            .lock()
            .map_err(|_| "worker lock poisoned")?
            .send(Job { prompt: prompt_ids.clone(), max_new, sampler, seed: p.seed, events: etx })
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

fn build_chat_prompt(
    req: &ChatRequest,
    system: Option<&str>,
    rag: Option<&RagIndex>,
    rag_top_k: usize,
    tmpl: &ChatTemplate,
    default_think: bool,
) -> String {
    let mut msgs: Vec<Msg> = req
        .messages
        .iter()
        .map(|m| {
            let mut content = m.content.clone();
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
            Msg { role: m.role.clone(), content, reasoning: m.reasoning.clone() }
        })
        .collect();
    if let Some(s) = system {
        if msgs.first().is_none_or(|m| m.role != "system") {
            msgs.insert(0, Msg::new("system", s));
        }
    }
    if !req.tools.is_empty() {
        let tools_block = render_tools_system_block(&req.tools);
        if !tools_block.is_empty() {
            if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
                if !sys.content.is_empty() {
                    sys.content.push_str("\n\n");
                }
                sys.content.push_str(&tools_block);
            } else {
                msgs.insert(0, Msg::new("system", &tools_block));
            }
        }
    }
    augment_with_rag(&mut msgs, rag, rag_top_k, 1500);
    let think = req.enable_thinking.unwrap_or(default_think);
    tmpl.prompt(&msgs, think)
}

impl ChatEngine for MoeChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        format!("\"backend\":\"{}\",\"family\":\"qwen3_moe\",\"max_context\":{}", self.backend, self.max_ctx)
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        let prompt = build_chat_prompt(req, self.system.as_deref(), self.rag.as_ref(), self.rag_top_k, &self.tmpl, self.default_think);
        let ids = self.tok.encode(&prompt);
        let enabled = self.tmpl.mode != ThinkMode::Off;
        self.run(ids, &req.params, Some((self.tmpl.starts_in_think(), enabled)), on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), params, None, on_delta)
    }
}

/// HTTP-side handle implementing [`ChatEngine`] for DeepSeek-V2 / V3 / R1 models (compressed MLA KV cache).
pub struct DeepSeekChat {
    pub model: DeepSeekV3Model,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    pub max_ctx: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub system: Option<String>,
}

impl DeepSeekChat {
    fn run(
        &self,
        prompt_ids: Vec<i32>,
        p: &GenParams,
        think: Option<(bool, bool)>,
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
        let vocab = self.model.cfg.vocab_size as i32;
        if let Some(&bad) = prompt_ids.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(format!("prompt token {bad} out of range (vocab {vocab})"));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let sampler = SamplerConfig {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: 0.0,
            repetition_penalty: 1.0,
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

        self.model.generate_with_sampler(&prompt_u32, max_new, &sampler, p.seed, &stops_u32, |tok| {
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
        })?;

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
}

impl ChatEngine for DeepSeekChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        format!(
            "\"backend\":\"cpu\",\"family\":\"{}\",\"max_context\":{},\"mla_kv_compression\":{:.2}",
            self.model.cfg.model_type,
            self.max_ctx,
            self.model.cfg.kv_compression_ratio()
        )
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        let prompt = build_chat_prompt(req, self.system.as_deref(), self.rag.as_ref(), self.rag_top_k, &self.tmpl, self.default_think);
        let ids = self.tok.encode(&prompt);
        let enabled = self.tmpl.mode != ThinkMode::Off;
        self.run(ids, &req.params, Some((self.tmpl.starts_in_think(), enabled)), on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), params, None, on_delta)
    }
}
