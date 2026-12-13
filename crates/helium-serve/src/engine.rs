//! Model-agnostic OpenAI-compatible serving path.
//!
//! The original [`crate::serve`] path is hard-wired to the dense `Transformer` (`ServeModel`). This module
//! exposes the same HTTP/1.1 + SSE surface (`/health`, `/v1/models`, `/v1/chat/completions` streaming and
//! non-streaming, `/v1/completions`) on top of any [`ChatEngine`], so other model families (e.g. the
//! Qwen3-MoE QLoRA runtime in `helium moe serve`) plug in without touching the dense server. The engine owns
//! prompt formatting (chat template), tokenization and generation; this module owns HTTP, JSON and SSE.

use crate::schema::ResponseFormat;
use crate::{json_escape, read_http_request, write_http_json};
use helium_core::json::{parse_json, JsonValue};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// One tool call parsed from an assistant message (either incoming history or generated `<tool_call>`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments string (per the OpenAI spec).
    pub arguments: String,
}

/// One multimodal image attachment parsed from an OpenAI `image_url` content part.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageInput {
    /// Image URL or `data:image/<fmt>;base64,...` data URI.
    pub url: String,
    /// Optional OpenAI detail hint (`"auto"`, `"low"`, `"high"`).
    pub detail: Option<String>,
}

impl ImageInput {
    /// Decode a `data:image/<fmt>;base64,...` URI into an `RgbImage`.
    pub fn decode_rgb(&self) -> Result<helium_core::vision::RgbImage, String> {
        helium_core::vision::RgbImage::decode_data_uri(&self.url)
    }

    /// Decode this image attachment and encode it into visual token embeddings
    /// `[num_visual_tokens, lm_hidden_size]` via `encoder`.
    pub fn encode_with(
        &self,
        encoder: &helium_core::vision::VisionEncoder,
    ) -> Result<helium_core::Tensor, String> {
        let img = self.decode_rgb()?;
        encoder.encode_image(&img)
    }
}

/// One chat message (OpenAI schema subset, including multimodal `image_url` parts).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// `reasoning_content` of a previous assistant turn, if the client sent it back.
    pub reasoning: Option<String>,
    /// `tool_call_id` for `role: "tool"` messages.
    pub tool_call_id: Option<String>,
    /// `tool_calls` on previous `role: "assistant"` turns.
    pub tool_calls: Vec<ParsedToolCall>,
    /// Multimodal image attachments extracted from OpenAI `content` arrays.
    pub images: Vec<ImageInput>,
}

impl ChatMessage {
    /// Decode and encode all attached images in this message into visual token embeddings
    /// (`[num_visual_tokens, lm_hidden_size]` per image) using `encoder`.
    pub fn encode_images(
        &self,
        encoder: &helium_core::vision::VisionEncoder,
    ) -> Result<Vec<helium_core::Tensor>, String> {
        self.images.iter().map(|img| img.encode_with(encoder)).collect()
    }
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
    /// Compact JSON strings of tool definitions from the OpenAI `"tools"` array.
    pub tools: Vec<String>,
    /// Requested structured output format (`text`, `json_object`, or `json_schema`).
    pub response_format: ResponseFormat,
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
    /// Compute an L2-normalized embedding vector and token count for `input`.
    fn embed(&self, _input: &str) -> Result<(Vec<f32>, usize), String> {
        Err("embeddings not supported".into())
    }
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

/// Serialize a `JsonValue` back into compact, deterministic JSON.
fn json_to_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => if *b { "true" } else { "false" }.into(),
        JsonValue::Number(n) => {
            if !n.is_finite() {
                "null".into()
            } else if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonValue::Str(s) => format!("\"{}\"", json_escape(s)),
        JsonValue::Array(arr) => {
            let items: Vec<String> = arr.iter().map(json_to_string).collect();
            format!("[{}]", items.join(","))
        }
        JsonValue::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            let pairs: Vec<String> = keys
                .into_iter()
                .map(|k| format!("\"{}\":{}", json_escape(k), json_to_string(&map[k])))
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
    }
}

/// Extract one or more Qwen3 `<tool_call>...</tool_call>` blocks from assistant text.
///
/// Returns `(remaining_visible_content, parsed_tool_calls)` where each tool call's `arguments`
/// is formatted as a JSON string per the OpenAI specification.
pub fn extract_qwen_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_open[..end].trim();
        let parsed = parse_json(inner).ok().and_then(|v| {
            let name = v.get("name").and_then(JsonValue::as_str)?.to_string();
            let arguments = match v.get("arguments") {
                Some(JsonValue::Str(s)) => s.clone(),
                Some(arg_val) => json_to_string(arg_val),
                None => "{}".to_string(),
            };
            Some((name, arguments))
        });
        if let Some((name, arguments)) = parsed {
            let id = format!("call_{}", calls.len());
            calls.push(ParsedToolCall { id, name, arguments });
        } else {
            visible.push_str(&rest[start..start + OPEN.len() + end + CLOSE.len()]);
        }
        rest = &after_open[end + CLOSE.len()..];
    }
    visible.push_str(rest);
    if calls.is_empty() {
        (text.to_string(), calls)
    } else {
        (visible.trim().to_string(), calls)
    }
}

/// Extract plain text and any `image_url` attachments from an OpenAI message `"content"` field
/// (supports both legacy `"content": "..."` strings and multimodal content part arrays).
pub(crate) fn extract_content_and_images(content_val: Option<&JsonValue>) -> (String, Vec<ImageInput>) {
    match content_val {
        Some(JsonValue::Str(s)) => (s.clone(), Vec::new()),
        Some(JsonValue::Array(parts)) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for p in parts {
                let ptype = p.get("type").and_then(JsonValue::as_str);
                match ptype {
                    Some("image_url") => {
                        if let Some(img_val) = p.get("image_url") {
                            match img_val {
                                JsonValue::Str(u) => images.push(ImageInput {
                                    url: u.clone(),
                                    detail: None,
                                }),
                                JsonValue::Object(_) => {
                                    if let Some(u) = img_val.get("url").and_then(JsonValue::as_str) {
                                        let detail = img_val
                                            .get("detail")
                                            .and_then(JsonValue::as_str)
                                            .map(|s| s.to_string());
                                        images.push(ImageInput {
                                            url: u.to_string(),
                                            detail,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {
                        if let Some(t) = p.get("text").and_then(JsonValue::as_str) {
                            text.push_str(t);
                        }
                    }
                }
            }
            (text, images)
        }
        _ => (String::new(), Vec::new()),
    }
}

/// Parse an OpenAI chat request body.
pub fn parse_chat_request(body: &str) -> Result<ChatRequest, String> {
    let json = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let msgs = json.get("messages").and_then(JsonValue::as_arr).ok_or("missing messages")?;
    let mut messages = Vec::new();
    for m in msgs {
        let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("user").to_string();
        let (content, images) = extract_content_and_images(m.get("content"));
        let reasoning = m.get("reasoning_content").and_then(JsonValue::as_str).map(|s| s.to_string());
        let tool_call_id = m.get("tool_call_id").and_then(JsonValue::as_str).map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(JsonValue::as_arr) {
            for (idx, tc) in tcs.iter().enumerate() {
                let f = tc.get("function").unwrap_or(tc);
                let Some(name) = f.get("name").and_then(JsonValue::as_str) else {
                    continue;
                };
                let id = tc
                    .get("id")
                    .and_then(JsonValue::as_str)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("call_{idx}"));
                let arguments = match f.get("arguments") {
                    Some(JsonValue::Str(s)) => s.clone(),
                    Some(v) => json_to_string(v),
                    None => "{}".to_string(),
                };
                tool_calls.push(ParsedToolCall { id, name: name.to_string(), arguments });
            }
        }
        messages.push(ChatMessage { role, content, reasoning, tool_call_id, tool_calls, images });
    }
    let enable_thinking = json
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| json.get("enable_thinking"))
        .and_then(JsonValue::as_bool);
    let tools = match json.get("tools").and_then(JsonValue::as_arr) {
        Some(arr) => arr.iter().map(json_to_string).collect(),
        None => Vec::new(),
    };
    let response_format = match json.get("response_format") {
        Some(rf) => ResponseFormat::parse(rf)?,
        None => ResponseFormat::Text,
    };
    Ok(ChatRequest {
        messages,
        params: parse_gen_params(&json, 512),
        enable_thinking,
        tools,
        response_format,
    })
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
        const OPEN_TAG: &str = "<tool_call>";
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
                            if let Some(pos) = pending.find(OPEN_TAG) {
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
                                let keep = (1..OPEN_TAG.len())
                                    .rev()
                                    .find(|&k| {
                                        pending.len() >= k
                                            && pending.is_char_boundary(pending.len() - k)
                                            && OPEN_TAG.starts_with(&pending[pending.len() - k..])
                                    })
                                    .unwrap_or(0);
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
            engine.chat(&req, &mut on_delta)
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
        match engine.chat(&req, &mut |_| true) {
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

fn handle_embeddings(stream: &mut TcpStream, engine: &dyn ChatEngine, body: &str) {
    let inputs = match crate::parse_embedding_inputs(body) {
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
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    for text in &inputs {
        if text.is_empty() {
            write_http_json(stream, "400 Bad Request", "{\"error\":\"empty input\"}");
            return;
        }
        match engine.embed(text) {
            Ok((vec, n_toks)) => {
                vectors.push(vec);
                total_tokens += n_toks;
            }
            Err(e) => {
                let status = if e.contains("not supported") {
                    "501 Not Implemented"
                } else {
                    "500 Internal Server Error"
                };
                write_http_json(
                    stream,
                    status,
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return;
            }
        }
    }
    let resp = crate::format_embeddings_response(&engine.model_id(), &vectors, total_tokens);
    write_http_json(stream, "200 OK", &resp);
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
        ("POST", "/v1/embeddings") => handle_embeddings(&mut stream, engine.as_ref(), &body),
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

    #[test]
    fn parses_tools_and_multi_turn_tool_messages() {
        let body = r#"{
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Read Cargo.toml"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"Cargo.toml\"}"
                            }
                        }
                    ]
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "[package]\nname = \"helium\""}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        }
                    }
                }
            ]
        }"#;
        let r = parse_chat_request(body).unwrap();
        assert_eq!(r.tools.len(), 1);
        let parsed_tool = parse_json(&r.tools[0]).unwrap();
        assert_eq!(
            parsed_tool.get("function").and_then(|f| f.get("name")).and_then(JsonValue::as_str),
            Some("read_file")
        );
        assert_eq!(r.messages.len(), 4);
        assert_eq!(r.messages[2].role, "assistant");
        assert_eq!(r.messages[2].content, "");
        assert_eq!(r.messages[2].tool_calls.len(), 1);
        assert_eq!(r.messages[2].tool_calls[0].id, "call_0");
        assert_eq!(r.messages[2].tool_calls[0].name, "read_file");
        assert_eq!(r.messages[2].tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
        assert_eq!(r.messages[3].role, "tool");
        assert_eq!(r.messages[3].tool_call_id.as_deref(), Some("call_0"));
        assert_eq!(r.messages[3].content, "[package]\nname = \"helium\"");
    }

    #[test]
    fn extracts_qwen_tool_calls() {
        // 1. Plain text (no tool call)
        let (vis, calls) = extract_qwen_tool_calls("Just a normal response.");
        assert_eq!(vis, "Just a normal response.");
        assert!(calls.is_empty());

        // 2. Single tool call
        let (vis, calls) = extract_qwen_tool_calls(
            r#"<tool_call>{"name":"read_file","arguments":{"path":"Cargo.toml"}}</tool_call>"#,
        );
        assert_eq!(vis, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"Cargo.toml"}"#);

        // 3. Multiple tool calls + nested JSON arguments + leading text
        let (vis, calls) = extract_qwen_tool_calls(
            "Let me inspect both.\n<tool_call>\n{\"name\":\"search\",\"arguments\":{\"query\":\"moe\",\"filters\":{\"ext\":[\"rs\",\"toml\"],\"limit\":5,\"exact\":true}}}\n</tool_call>\n<tool_call>\n{\"name\":\"echo\",\"arguments\":\"{\\\"msg\\\":\\\"hi\\\"}\"}\n</tool_call>",
        );
        assert_eq!(vis, "Let me inspect both.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "search");
        let args0 = parse_json(&calls[0].arguments).unwrap();
        assert_eq!(args0.get("query").and_then(JsonValue::as_str), Some("moe"));
        let filters = args0.get("filters").unwrap();
        assert_eq!(filters.get("limit").and_then(JsonValue::as_usize), Some(5));
        assert_eq!(filters.get("exact").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(calls[1].id, "call_1");
        assert_eq!(calls[1].name, "echo");
        assert_eq!(calls[1].arguments, r#"{"msg":"hi"}"#);
    }

    #[test]
    fn serves_tool_calls_non_streaming_and_streaming() {
        struct ToolMock;
        impl ChatEngine for ToolMock {
            fn model_id(&self) -> String {
                "qwen3-mock".into()
            }
            fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                if last == "with_text" {
                    let full = "Checking file.\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>";
                    for chunk in ["Checking ", "file.\n<tool_", "call>{\"name\":\"read_file\",", "\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>"] {
                        if !on_delta(Delta::Content(chunk)) {
                            break;
                        }
                    }
                    Ok(ChatResult { content: full.into(), reasoning: None, prompt_tokens: 10, completion_tokens: 8, finish_reason: "stop".into() })
                } else {
                    let full = r#"<tool_call>{"name":"read_file","arguments":{"path":"Cargo.toml"}}</tool_call>"#;
                    for chunk in ["<to", "ol_call>", r#"{"name":"read_file","#, r#""arguments":{"path":"Cargo.toml"}}"#, "</tool_call>"] {
                        if !on_delta(Delta::Content(chunk)) {
                            break;
                        }
                    }
                    Ok(ChatResult { content: full.into(), reasoning: None, prompt_tokens: 10, completion_tokens: 6, finish_reason: "stop".into() })
                }
            }
            fn complete(&self, _: &str, _: &GenParams, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                Ok(ChatResult::default())
            }
        }

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(ToolMock), Some(3)).unwrap());

        // 1. Non-streaming pure tool call -> content: null, finish_reason: "tool_calls"
        let r = post(&addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"pure"}]}"#);
        assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
        let j = parse_json(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let ch = &j.get("choices").and_then(JsonValue::as_arr).unwrap()[0];
        assert_eq!(ch.get("finish_reason").and_then(JsonValue::as_str), Some("tool_calls"));
        let msg = ch.get("message").unwrap();
        assert!(matches!(msg.get("content"), Some(JsonValue::Null)));
        let tcs = msg.get("tool_calls").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].get("id").and_then(JsonValue::as_str), Some("call_0"));
        assert_eq!(tcs[0].get("type").and_then(JsonValue::as_str), Some("function"));
        let func = tcs[0].get("function").unwrap();
        assert_eq!(func.get("name").and_then(JsonValue::as_str), Some("read_file"));
        assert_eq!(func.get("arguments").and_then(JsonValue::as_str), Some(r#"{"path":"Cargo.toml"}"#));

        // 2. Non-streaming with leading text -> content preserved, tool_calls present
        let r = post(&addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"with_text"}]}"#);
        let j = parse_json(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let ch = &j.get("choices").and_then(JsonValue::as_arr).unwrap()[0];
        assert_eq!(ch.get("finish_reason").and_then(JsonValue::as_str), Some("tool_calls"));
        assert_eq!(ch.get("message").and_then(|m| m.get("content")).and_then(JsonValue::as_str), Some("Checking file."));

        // 3. SSE streaming tool call -> delta.tool_calls emitted, no raw <tool_call> leaked, finish_reason: "tool_calls", ends with [DONE]
        let r = post(&addr, "/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"with_text"}]}"#);
        assert!(r.contains("text/event-stream"));
        let datas: Vec<&str> = r.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(*datas.last().unwrap(), "[DONE]");
        let mut streamed_text = String::new();
        let mut saw_tool_call = false;
        let mut finish_reason = String::new();
        for d in &datas[..datas.len() - 1] {
            let jc = parse_json(d).unwrap();
            let ch = &jc.get("choices").and_then(JsonValue::as_arr).unwrap()[0];
            if let Some(fr) = ch.get("finish_reason").and_then(JsonValue::as_str) {
                finish_reason = fr.to_string();
            }
            let delta = ch.get("delta").unwrap();
            if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
                streamed_text.push_str(c);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(JsonValue::as_arr) {
                saw_tool_call = true;
                assert_eq!(tcs.len(), 1);
                assert_eq!(tcs[0].get("index").and_then(JsonValue::as_usize), Some(0));
                assert_eq!(tcs[0].get("id").and_then(JsonValue::as_str), Some("call_0"));
                assert_eq!(tcs[0].get("type").and_then(JsonValue::as_str), Some("function"));
                let f = tcs[0].get("function").unwrap();
                assert_eq!(f.get("name").and_then(JsonValue::as_str), Some("read_file"));
                assert_eq!(f.get("arguments").and_then(JsonValue::as_str), Some(r#"{"path":"Cargo.toml"}"#));
            }
        }
        assert_eq!(streamed_text, "Checking file.\n");
        assert!(!streamed_text.contains("<tool_call>"));
        assert!(saw_tool_call);
        assert_eq!(finish_reason, "tool_calls");

        th.join().unwrap();
    }

    #[test]
    fn parses_response_format_in_chat_request() {
        let r_obj = parse_chat_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        assert_eq!(r_obj.response_format, ResponseFormat::JsonObject);

        let r_schema = parse_chat_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"answer","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}}"#,
        )
        .unwrap();
        match r_schema.response_format {
            ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            } => {
                assert_eq!(name, "answer");
                assert!(strict);
                assert_eq!(schema.required, vec!["ok"]);
                assert!(!schema.additional_properties);
            }
            other => panic!("expected JsonSchema, got {other:?}"),
        }

        let r_bad = parse_chat_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"invalid"}}"#,
        );
        assert!(r_bad.is_err());
    }

    #[test]
    fn parses_and_serves_multimodal_image_url_requests() {
        use helium_core::vision::{encode_base64, RgbImage, VisionConfig, VisionEncoder};

        // Create a 4x4 BMP image and wrap in a data URI
        let mut pixels = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4 {
            for x in 0..4 {
                pixels.push((x * 60) as u8);
                pixels.push((y * 60) as u8);
                pixels.push(128u8);
            }
        }
        let img = RgbImage::new(4, 4, pixels).unwrap();
        let data_uri = format!("data:image/bmp;base64,{}", encode_base64(&img.to_bmp()));

        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"What is in this image?"}},{{"type":"image_url","image_url":{{"url":"{data_uri}","detail":"auto"}}}}]}}]}}"#
        );

        // 1. Parse request & verify text + image attachment + VisionEncoder encoding
        let req = parse_chat_request(&body).unwrap();
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].content, "What is in this image?");
        assert_eq!(req.messages[0].images.len(), 1);
        assert_eq!(req.messages[0].images[0].detail.as_deref(), Some("auto"));
        let decoded = req.messages[0].images[0].decode_rgb().unwrap();
        assert_eq!(decoded, img);

        let vcfg = VisionConfig::tiny_fixture();
        let encoder = VisionEncoder::new(vcfg.clone(), 99).unwrap();
        let embs = req.messages[0].encode_images(&encoder).unwrap();
        assert_eq!(embs.len(), 1);
        assert_eq!(embs[0].shape, vec![vcfg.num_visual_tokens(), vcfg.lm_hidden_size]);
        assert!(embs[0].data.iter().all(|v| v.is_finite()));

        // 2. End-to-end HTTP 200 through serve_engine_listener with a multimodal engine
        struct VisionMock(VisionEncoder);
        impl ChatEngine for VisionMock {
            fn model_id(&self) -> String {
                "helium-vlm".into()
            }
            fn chat(&self, req: &ChatRequest, _on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                let msg = req.messages.last().ok_or("no messages")?;
                let vis = msg.encode_images(&self.0)?;
                Ok(ChatResult {
                    content: format!("saw {} image(s), tokens={}, text={}", vis.len(), vis[0].shape[0], msg.content),
                    reasoning: None,
                    prompt_tokens: 12,
                    completion_tokens: 6,
                    finish_reason: "stop".into(),
                })
            }
            fn complete(&self, _: &str, _: &GenParams, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                Ok(ChatResult::default())
            }
        }

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(VisionMock(encoder)), Some(1)).unwrap());

        let resp = post(&addr, "/v1/chat/completions", &body);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        let j = parse_json(&resp[resp.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let content = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap();
        assert_eq!(content, "saw 1 image(s), tokens=4, text=What is in this image?");
        th.join().unwrap();
    }

    #[test]
    fn serves_embeddings_single_and_batch_and_default_unsupported() {
        struct EmbedMock;
        impl ChatEngine for EmbedMock {
            fn model_id(&self) -> String {
                "embed-mock".into()
            }
            fn chat(&self, _: &ChatRequest, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                Ok(ChatResult::default())
            }
            fn complete(&self, _: &str, _: &GenParams, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                Ok(ChatResult::default())
            }
            fn embed(&self, input: &str) -> Result<(Vec<f32>, usize), String> {
                let mut v = vec![input.len() as f32, 1.0, 2.0, 3.0];
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                Ok((v, input.split_whitespace().count().max(1)))
            }
        }

        // 1. Engine with embed() override serves single & batch inputs with HTTP 200 and unit-norm vectors
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(EmbedMock), Some(2)).unwrap());

        let r1 = post(&addr, "/v1/embeddings", r#"{"model":"embed-mock","input":"hello world"}"#);
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");
        let j1 = parse_json(&r1[r1.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(j1.get("object").and_then(JsonValue::as_str), Some("list"));
        assert_eq!(j1.get("model").and_then(JsonValue::as_str), Some("embed-mock"));
        let d1 = j1.get("data").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(d1.len(), 1);
        assert_eq!(d1[0].get("object").and_then(JsonValue::as_str), Some("embedding"));
        assert_eq!(d1[0].get("index").and_then(JsonValue::as_usize), Some(0));
        let e1: Vec<f32> = d1[0]
            .get("embedding")
            .and_then(JsonValue::as_arr)
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(e1.len(), 4);
        assert!((e1.iter().map(|x| x * x).sum::<f32>().sqrt() - 1.0).abs() < 1e-4);
        assert_eq!(j1.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_usize), Some(2));
        assert_eq!(j1.get("usage").and_then(|u| u.get("total_tokens")).and_then(JsonValue::as_usize), Some(2));

        let r2 = post(&addr, "/v1/embeddings", r#"{"model":"embed-mock","input":["one","two three four"]}"#);
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");
        let j2 = parse_json(&r2[r2.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let d2 = j2.get("data").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(d2.len(), 2);
        assert_eq!(d2[0].get("index").and_then(JsonValue::as_usize), Some(0));
        assert_eq!(d2[1].get("index").and_then(JsonValue::as_usize), Some(1));
        assert_eq!(j2.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_usize), Some(4));
        assert_eq!(j2.get("usage").and_then(|u| u.get("total_tokens")).and_then(JsonValue::as_usize), Some(4));
        th.join().unwrap();

        // 2. Engine using default embed() returns 501 Not Implemented
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(Echo), Some(1)).unwrap());
        let r3 = post(&addr, "/v1/embeddings", r#"{"input":"hello"}"#);
        assert!(r3.starts_with("HTTP/1.1 501 Not Implemented"), "{r3}");
        th.join().unwrap();
    }
}
