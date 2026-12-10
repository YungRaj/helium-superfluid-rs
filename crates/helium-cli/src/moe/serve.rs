//! `helium moe serve`: OpenAI-compatible server backed by the Qwen3-MoE runtime.
//!
//! The device model lives on ONE worker thread (GPU state is not shared across threads); HTTP threads
//! (helium-serve's `serve_engine`) format the prompt with the model's chat template, send a job to the worker
//! and receive generated tokens in chunks of `stream_chunk` tokens (each chunk is one `generate_batch` call that
//! re-prefills the context, which keeps the runtime API simple while giving real incremental streaming).

use super::chat::{ChatTemplate, Msg, MoeTokenizer, ThinkMode, ThinkSplitter};
use super::data::augment_with_rag;
use super::engine::Engine;
use helium_core::{RagIndex, SamplerConfig};
use helium_moe::gpu::Backend;
use helium_serve::{ChatEngine, ChatRequest, ChatResult, Delta, GenParams};
use std::sync::mpsc::{channel, Receiver, Sender};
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

/// Worker loop: runs jobs until every sender is dropped.
pub fn worker_loop<B: Backend>(eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize) {
    while let Ok(job) = jobs.recv() {
        let mut ctx = job.prompt.clone();
        let mut produced = 0usize;
        let mut iter = 0u64;
        loop {
            let left = job.max_new - produced;
            let n = if stream_chunk == 0 { left } else { stream_chunk.min(left) };
            let seed = job.seed.wrapping_add(iter.wrapping_mul(0x9E37_79B9));
            let res = if eng.draft.is_some() {
                eng.generate_speculative(&ctx, n, &job.sampler, seed).map(|(g, _)| g)
            } else {
                eng.generate(std::slice::from_ref(&ctx), n, &job.sampler, seed).map(|mut v| v.remove(0))
            };
            iter += 1;
            match res {
                Ok(g) => {
                    produced += g.tokens.len();
                    ctx.extend_from_slice(&g.tokens);
                    let done = g.finished || produced >= job.max_new || g.tokens.is_empty();
                    if job.events.send(Ev::Toks(g.tokens)).is_err() {
                        break; // client went away
                    }
                    if done {
                        let _ = job.events.send(Ev::Done { finished: g.finished });
                        break;
                    }
                }
                Err(e) => {
                    let _ = job.events.send(Ev::Err(e));
                    break;
                }
            }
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

impl ChatEngine for MoeChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        format!("\"backend\":\"{}\",\"family\":\"qwen3_moe\",\"max_context\":{}", self.backend, self.max_ctx)
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        let mut msgs: Vec<Msg> = req.messages.iter().map(|m| Msg { role: m.role.clone(), content: m.content.clone(), reasoning: m.reasoning.clone() }).collect();
        if let Some(s) = &self.system {
            if msgs.first().is_none_or(|m| m.role != "system") {
                msgs.insert(0, Msg::new("system", s));
            }
        }
        augment_with_rag(&mut msgs, self.rag.as_ref(), self.rag_top_k, 1500);
        let think = req.enable_thinking.unwrap_or(self.default_think);
        let prompt = self.tmpl.prompt(&msgs, think);
        let ids = self.tok.encode(&prompt);
        let enabled = self.tmpl.mode != ThinkMode::Off;
        self.run(ids, &req.params, Some((self.tmpl.starts_in_think(), enabled)), on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), params, None, on_delta)
    }
}
