//! Model-agnostic OpenAI-compatible serving path.
//!
//! The original [`crate::serve`] path is hard-wired to the dense `Transformer` (`ServeModel`). This module
//! exposes the same HTTP/1.1 + SSE surface (`/health`, `/v1/models`, `/v1/chat/completions` streaming and
//! non-streaming, `/v1/completions`) on top of any [`ChatEngine`], so other model families (e.g. the
//! Qwen3-MoE QLoRA runtime in `helium moe serve`) plug in without touching the dense server. The engine owns
//! prompt formatting (chat template), tokenization and generation; this module owns HTTP, JSON and SSE.

use crate::{json_escape, read_http_request, write_http_json};
use helium_core::json::{parse_json, JsonValue};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// One chat message (OpenAI schema subset).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// `reasoning_content` of a previous assistant turn, if the client sent it back.
    pub reasoning: Option<String>,
}

/// Sampling / length parameters of a request.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    /// Stop strings (generation ends before the first occurrence).
    pub stop: Vec<String>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { max_tokens: 256, temperature: 0.7, top_p: 0.95, top_k: 0, seed: 42, stop: Vec::new() }
    }
}

/// Parsed `/v1/chat/completions` request.
#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub params: GenParams,
    /// `chat_template_kwargs.enable_thinking` (vLLM convention) or top-level `enable_thinking`.
    pub enable_thinking: Option<bool>,
}

/// Streaming delta produced by an engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Delta<'a> {
    Content(&'a str),
    Reasoning(&'a str),
}

/// Final result of a generation.
#[derive(Clone, Debug, Default)]
pub struct ChatResult {
    pub content: String,
    pub reasoning: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// `"stop"` or `"length"`.
    pub finish_reason: String,
}

/// A model that can answer chat / completion requests. Implementations must be thread-safe (the server
/// runs one thread per connection); a single-device model typically serializes requests onto a worker thread.
pub trait ChatEngine: Send + Sync {
    fn model_id(&self) -> String;
    /// Extra JSON fields for `/health` (without braces), e.g. `"backend":"cuda","params":123`.
    fn health_fields(&self) -> String {
        String::new()
    }
    /// Run a chat request. `on_delta` receives incremental text; returning `false` aborts generation
    /// (client went away).
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String>;
    /// Raw text completion (no chat template).
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String>;
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static C: AtomicU64 = AtomicU64::new(0);
    let n = C.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    format!("{:x}{:04x}", t ^ 0x9E37_79B9_7F4A_7C15, n & 0xffff)
}

/// Parse the generation parameters shared by both endpoints.
pub fn parse_gen_params(json: &JsonValue, default_max: usize) -> GenParams {
    let d = GenParams::default();
    let stop = match json.get("stop") {
        Some(JsonValue::Str(s)) => vec![s.clone()],
        Some(JsonValue::Array(a)) => a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    };
    GenParams {
        max_tokens: json
            .get("max_completion_tokens")
            .or_else(|| json.get("max_tokens"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(default_max),
        temperature: json.get("temperature").and_then(JsonValue::as_f64).map(|v| v as f32).unwrap_or(d.temperature),
        top_p: json.get("top_p").and_then(JsonValue::as_f64).map(|v| v as f32).unwrap_or(d.top_p),
        top_k: json.get("top_k").and_then(JsonValue::as_usize).unwrap_or(0),
        seed: json.get("seed").and_then(JsonValue::as_f64).map(|v| v as u64).unwrap_or(d.seed),
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
    }
}

/// Parse an OpenAI chat request body.
pub fn parse_chat_request(body: &str) -> Result<ChatRequest, String> {
    let json = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let msgs = json.get("messages").and_then(JsonValue::as_arr).ok_or("missing messages")?;
    let mut messages = Vec::new();
    for m in msgs {
        let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("user").to_string();
        // content may be a string or an array of {type:"text", text}
        let content = match m.get("content") {
            Some(JsonValue::Str(s)) => s.clone(),
            Some(JsonValue::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(JsonValue::as_str))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        let reasoning = m.get("reasoning_content").and_then(JsonValue::as_str).map(|s| s.to_string());
        messages.push(ChatMessage { role, content, reasoning });
    }
    let enable_thinking = json
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| json.get("enable_thinking"))
        .and_then(JsonValue::as_bool);
    Ok(ChatRequest { messages, params: parse_gen_params(&json, 512), enable_thinking })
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

fn handle_chat(stream: &mut TcpStream, engine: &dyn ChatEngine, body: &str) {
    let req = match parse_chat_request(body) {
        Ok(r) => r,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };
    let is_stream = parse_json(body).ok().and_then(|j| j.get("stream").and_then(JsonValue::as_bool)).unwrap_or(false);
    let id = format!("chatcmpl-{}", request_id());
    let created = now_secs();
    let model = json_escape(&engine.model_id());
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
        let res = {
            let mut on_delta = |d: Delta| -> bool {
                let (k, t) = match d {
                    Delta::Content(t) => ("content", t),
                    Delta::Reasoning(t) => ("reasoning_content", t),
                };
                if t.is_empty() {
                    return alive;
                }
                let c = format!(
                    "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{k}\":\"{}\"}},\"finish_reason\":null}}]}}",
                    json_escape(t)
                );
                alive = sse(stream, &c);
                alive
            };
            engine.chat(&req, &mut on_delta)
        };
        match res {
            Ok(r) => {
                let fin = format!(
                    "{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                    json_escape(&r.finish_reason),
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
        match engine.chat(&req, &mut |_| true) {
            Ok(r) => {
                let reasoning = match &r.reasoning {
                    Some(s) => format!(",\"reasoning_content\":\"{}\"", json_escape(s)),
                    None => String::new(),
                };
                let b = format!(
                    "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{reasoning}}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                    json_escape(&r.content),
                    json_escape(&r.finish_reason),
                    usage_json(&r)
                );
                write_http_json(stream, "200 OK", &b);
            }
            Err(e) => write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e))),
        }
    }
}

fn handle_completion(stream: &mut TcpStream, engine: &dyn ChatEngine, body: &str) {
    let Ok(json) = parse_json(body) else {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"invalid JSON\"}");
        return;
    };
    let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("").to_string();
    if prompt.is_empty() {
        write_http_json(stream, "400 Bad Request", "{\"error\":\"empty prompt\"}");
        return;
    }
    let params = parse_gen_params(&json, 128);
    let id = format!("cmpl-{}", request_id());
    let created = now_secs();
    let model = json_escape(&engine.model_id());
    match engine.complete(&prompt, &params, &mut |_| true) {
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

fn handle_engine_client(mut stream: TcpStream, engine: Arc<dyn ChatEngine>) {
    let Some((method, path, body)) = read_http_request(&mut stream) else {
        return;
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let extra = engine.health_fields();
            let sep = if extra.is_empty() { "" } else { "," };
            write_http_json(&mut stream, "200 OK", &format!("{{\"status\":\"ok\"{sep}{extra}}}"));
        }
        ("GET", "/v1/models") => {
            let b = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"helium-superfluid\"}}]}}",
                json_escape(&engine.model_id())
            );
            write_http_json(&mut stream, "200 OK", &b);
        }
        ("POST", "/v1/chat/completions") => handle_chat(&mut stream, engine.as_ref(), &body),
        ("POST", "/v1/completions") => handle_completion(&mut stream, engine.as_ref(), &body),
        _ => write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}"),
    }
}

/// Serve `engine` on an already-bound listener. `max_requests` stops after that many connections (tests).
pub fn serve_engine_listener(listener: TcpListener, engine: Arc<dyn ChatEngine>, max_requests: Option<usize>) -> Result<(), String> {
    let mut handles = Vec::new();
    for (i, stream) in listener.incoming().enumerate() {
        let Ok(stream) = stream else { continue };
        let e = Arc::clone(&engine);
        let h = std::thread::spawn(move || handle_engine_client(stream, e));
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

/// Bind `addr` (e.g. `127.0.0.1:8080`) and serve `engine` forever.
pub fn serve_engine(addr: &str, engine: Arc<dyn ChatEngine>) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    println!("[Helium Serve] Listening on http://{addr} (model={})", engine.model_id());
    println!("  OpenAI Base URL: http://{addr}/v1");
    serve_engine_listener(listener, engine, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    struct Echo;
    impl ChatEngine for Echo {
        fn model_id(&self) -> String {
            "echo".into()
        }
        fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
            let last = req.messages.last().map(|m| m.content.clone()).unwrap_or_default();
            on_delta(Delta::Reasoning("hmm"));
            for w in last.split_inclusive(' ') {
                if !on_delta(Delta::Content(w)) {
                    break;
                }
            }
            Ok(ChatResult { content: last, reasoning: Some("hmm".into()), prompt_tokens: 3, completion_tokens: 2, finish_reason: "stop".into() })
        }
        fn complete(&self, prompt: &str, _: &GenParams, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
            Ok(ChatResult { content: prompt.to_uppercase(), finish_reason: "length".into(), ..Default::default() })
        }
    }

    fn post(addr: &str, path: &str, body: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn parses_requests() {
        let r = parse_chat_request(
            r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"max_tokens":7,"temperature":0,"stop":"X","chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[1].content, "ab");
        assert_eq!(r.params.max_tokens, 7);
        assert_eq!(r.params.temperature, 0.0);
        assert_eq!(r.params.stop, vec!["X".to_string()]);
        assert_eq!(r.enable_thinking, Some(false));
    }

    #[test]
    fn serves_chat_stream_and_completion() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(Echo), Some(3)).unwrap());
        let r = post(&addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hello there"}]}"#);
        assert!(r.starts_with("HTTP/1.1 200 OK"));
        let body = &r[r.find("\r\n\r\n").unwrap() + 4..];
        let j = parse_json(body).unwrap();
        let msg = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0].get("message").unwrap();
        assert_eq!(msg.get("content").and_then(JsonValue::as_str), Some("hello there"));
        assert_eq!(msg.get("reasoning_content").and_then(JsonValue::as_str), Some("hmm"));
        assert_eq!(j.get("usage").and_then(|u| u.get("total_tokens")).and_then(JsonValue::as_usize), Some(5));

        let r = post(&addr, "/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"a b"}]}"#);
        assert!(r.contains("text/event-stream"));
        let datas: Vec<&str> = r.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(*datas.last().unwrap(), "[DONE]");
        let mut content = String::new();
        for d in &datas[..datas.len() - 1] {
            let j = parse_json(d).unwrap();
            let delta = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0].get("delta").unwrap().clone();
            if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
                content.push_str(c);
            }
        }
        assert_eq!(content, "a b");
        assert!(r.contains("\"finish_reason\":\"stop\""));

        let r = post(&addr, "/v1/completions", r#"{"prompt":"abc"}"#);
        assert!(r.contains("\"text\":\"ABC\"") && r.contains("\"finish_reason\":\"length\""));
        th.join().unwrap();
    }
}
