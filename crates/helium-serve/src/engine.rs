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
    /// Optional per-request repetition penalty (`None` = use server default / 1.0).
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
    /// Stop strings (generation ends before the first occurrence).
    pub stop: Vec<String>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { max_tokens: 256, temperature: 0.7, top_p: 0.95, top_k: 0, repetition_penalty: None, seed: 42, stop: Vec::new() }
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
        temperature: json.get("temperature").and_then(JsonValue::as_f64).map(|v| v as f32).unwrap_or_else(|| {
            let has_tools = json.get("tools").and_then(JsonValue::as_arr).is_some_and(|a| !a.is_empty());
            if has_tools { 0.1 } else { d.temperature }
        }),
        top_p: json.get("top_p").and_then(JsonValue::as_f64).map(|v| v as f32).unwrap_or(d.top_p),
        top_k: json.get("top_k").and_then(JsonValue::as_usize).unwrap_or(0),
        repetition_penalty: json
            .get("repetition_penalty")
            .and_then(JsonValue::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(0.5, 2.0)),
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

/// Opening delimiters that begin a native model tool-call block across supported families:
/// Qwen3 / GLM-4 (`<tool_call>`), Gemma 4 (`<|tool_call>`, `<|call:`), and DeepSeek-V3/V4 (`<｜tool▁...`).
pub const TOOL_CALL_OPEN_TAGS: &[&str] = &[
    "<tool_call>",
    "<|tool_call>",
    "<|call:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
];

/// Return the earliest byte offset in `s` where any supported tool-call opening tag begins.
pub fn find_tool_call_open(s: &str) -> Option<usize> {
    TOOL_CALL_OPEN_TAGS.iter().filter_map(|tag| s.find(tag)).min()
}

/// Return how many trailing bytes of `s` could be a partial prefix of any tool-call opening tag
/// (so SSE streaming holds back only those bytes until the next token resolves whether a tool call started).
pub fn tool_call_open_prefix_keep(s: &str) -> usize {
    let mut keep = 0usize;
    for tag in TOOL_CALL_OPEN_TAGS {
        let max_k = (tag.len() - 1).min(s.len());
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && tag.starts_with(&s[s.len() - k..]) {
                keep = keep.max(k);
                break;
            }
        }
    }
    keep
}

/// Parse GLM-4.7 style `<tool_call>func_name\n<arg_key>k</arg_key><arg_value>v</arg_value>\n</tool_call>` inner body.
fn parse_glm_xml_tool_call(inner: &str) -> Option<(String, String)> {
    let first_key = inner.find("<arg_key>")?;
    let name = inner[..first_key].trim();
    if name.is_empty() || name.contains('{') || name.contains('<') {
        return None;
    }
    let mut rest = &inner[first_key..];
    let mut pairs: Vec<(String, String)> = Vec::new();
    while let Some(ks) = rest.find("<arg_key>") {
        let after_k = &rest[ks + "<arg_key>".len()..];
        let ke = after_k.find("</arg_key>")?;
        let key = after_k[..ke].trim().to_string();
        let after_ke = &after_k[ke + "</arg_key>".len()..];
        let vs = after_ke.find("<arg_value>")?;
        let after_v = &after_ke[vs + "<arg_value>".len()..];
        let ve = after_v.find("</arg_value>")?;
        let val_raw = after_v[..ve].trim();
        let val_json = if parse_json(val_raw).is_ok() {
            val_raw.to_string()
        } else {
            format!("\"{}\"", json_escape(val_raw))
        };
        pairs.push((key, val_json));
        rest = &after_v[ve + "</arg_value>".len()..];
    }
    if pairs.is_empty() {
        return None;
    }
    let mut args = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            args.push(',');
        }
        args.push('"');
        args.push_str(&json_escape(k));
        args.push_str("\":");
        args.push_str(v);
    }
    args.push('}');
    Some((name.to_string(), args))
}

/// Extract DeepSeek-V3/V4 native `<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>` blocks.
fn extract_deepseek_tool_calls(text: &str) -> Option<(String, Vec<ParsedToolCall>)> {
    const CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
    const CALL_END: &str = "<｜tool▁call▁end｜>";
    const SEP: &str = "<｜tool▁sep｜>";
    if !text.contains(CALL_BEGIN) {
        return None;
    }
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(CALL_BEGIN) {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + CALL_BEGIN.len()..];
        let Some(end) = after_open.find(CALL_END) else {
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_open[..end].trim();
        let parsed = if let Some(sep_i) = inner.find(SEP) {
            let after_sep = inner[sep_i + SEP.len()..].trim();
            // Format A: `function<｜tool▁sep｜>name\n```json\n{...}\n```` or `name\n{...}`
            // Format B: `name<｜tool▁sep｜>{...}`
            let before_sep = inner[..sep_i].trim();
            if before_sep != "function" && !before_sep.is_empty() && after_sep.starts_with('{') {
                let args = parse_json(after_sep).ok().map(|v| json_to_string(&v)).unwrap_or_else(|| after_sep.to_string());
                Some((before_sep.to_string(), args))
            } else {
                let nl = after_sep.find(|c: char| c == '\n' || c == '{' || c == '`');
                let (name, body) = match nl {
                    Some(idx) => (after_sep[..idx].trim(), after_sep[idx..].trim()),
                    None => (after_sep.trim(), "{}"),
                };
                let cleaned = body
                    .trim_start_matches("```json")
                    .trim_start_matches("```")
                    .trim_end_matches("```")
                    .trim();
                if name.is_empty() {
                    None
                } else {
                    let args = if cleaned.is_empty() {
                        "{}".to_string()
                    } else if let Ok(v) = parse_json(cleaned) {
                        json_to_string(&v)
                    } else {
                        cleaned.to_string()
                    };
                    Some((name.to_string(), args))
                }
            }
        } else {
            None
        };
        if let Some((name, arguments)) = parsed {
            let id = format!("call_{}", calls.len());
            calls.push(ParsedToolCall { id, name, arguments });
        } else {
            visible.push_str(&rest[start..start + CALL_BEGIN.len() + end + CALL_END.len()]);
        }
        rest = &after_open[end + CALL_END.len()..];
    }
    visible.push_str(rest);
    if calls.is_empty() {
        return None;
    }
    let cleaned_vis = visible
        .replace("<｜tool▁calls▁begin｜>", "")
        .replace("<｜tool▁calls▁end｜>", "");
    Some((cleaned_vis.trim().to_string(), calls))
}

/// Extract one or more native tool-call blocks across Qwen3 (`<tool_call>{...}</tool_call>`),
/// GLM-4.7 (`<tool_call>name\n<arg_key>...</arg_value></tool_call>`), Gemma 4 (`<|tool_call>call:...|>`
/// and `<|call:...<call|>`), and DeepSeek-V3/V4 (`<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>`).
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
        let parsed = parse_json(inner)
            .ok()
            .and_then(|v| {
                let name = v.get("name").and_then(JsonValue::as_str)?.to_string();
                let arguments = match v.get("arguments") {
                    Some(JsonValue::Str(s)) => s.clone(),
                    Some(arg_val) => json_to_string(arg_val),
                    None => "{}".to_string(),
                };
                Some((name, arguments))
            })
            .or_else(|| parse_glm_xml_tool_call(inner));
        if let Some((name, arguments)) = parsed {
            let id = format!("call_{}", calls.len());
            calls.push(ParsedToolCall { id, name, arguments });
        } else {
            visible.push_str(&rest[start..start + OPEN.len() + end + CLOSE.len()]);
        }
        rest = &after_open[end + CLOSE.len()..];
    }
    visible.push_str(rest);
    if calls.is_empty() && (text.contains("<|tool_call>") || text.contains("<|call:")) {
        let normalized = if text.contains("<|call:") && !text.contains("<|tool_call>") {
            text.replace("<|call:", "<|tool_call>call:").replace("<call|>", "<tool_call|>")
        } else {
            text.to_string()
        };
        let parsed = crate::template::parse_assistant_output(&normalized);
        if !parsed.tool_calls.is_empty() {
            for (i, tc) in parsed.tool_calls.into_iter().enumerate() {
                calls.push(ParsedToolCall {
                    id: format!("call_{i}"),
                    name: tc.name,
                    arguments: tc.arguments,
                });
            }
            return (parsed.content.trim().to_string(), calls);
        }
    }
    if calls.is_empty() {
        if let Some((vis, ds_calls)) = extract_deepseek_tool_calls(text) {
            return (vis, ds_calls);
        }
    }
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
                    Some("image_url") | Some("input_image") => {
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

/// Parse an OpenAI Responses API (`POST /v1/responses`) request body into a [`ChatRequest`]
/// plus `(has_attempt_completion, has_ask_followup)` tool presence flags.
pub fn parse_responses_request(body: &str, default_model: &str) -> Result<(ChatRequest, bool, bool), String> {
    let _ = default_model;
    let json = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let mut messages = Vec::new();

    if let Some(instr) = json.get("instructions").and_then(JsonValue::as_str) {
        if !instr.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: instr.to_string(),
                ..Default::default()
            });
        }
    }

    match json.get("input") {
        Some(JsonValue::Str(s)) => {
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: s.clone(),
                ..Default::default()
            });
        }
        Some(JsonValue::Array(items)) => {
            for (idx, item) in items.iter().enumerate() {
                let item_type = item
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("message");
                if item_type == "function_call_output" {
                    let output = match item.get("output") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(v) => json_to_string(v),
                        None => String::new(),
                    };
                    let call_id = item
                        .get("call_id")
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    messages.push(ChatMessage {
                        role: "tool".to_string(),
                        content: output,
                        tool_call_id: call_id,
                        ..Default::default()
                    });
                } else if item_type == "function_call" {
                    let id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_hsf_{idx}"));
                    let name = item
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let arguments = match item.get("arguments") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(v) => json_to_string(v),
                        None => "{}".to_string(),
                    };
                    messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: String::new(),
                        tool_calls: vec![ParsedToolCall { id, name, arguments }],
                        ..Default::default()
                    });
                } else {
                    let raw_role = item
                        .get("role")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("user");
                    let role = if raw_role == "developer" { "system" } else { raw_role };
                    let (content, images) = extract_content_and_images(item.get("content"));
                    if !content.is_empty() || !images.is_empty() {
                        messages.push(ChatMessage {
                            role: role.to_string(),
                            content,
                            images,
                            ..Default::default()
                        });
                    }
                }
            }
        }
        None => return Err("missing input".into()),
        _ => return Err("invalid input (expected string or array)".into()),
    }

    let enable_thinking = json
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| json.get("enable_thinking"))
        .and_then(JsonValue::as_bool);

    let tools_arr = json.get("tools").and_then(JsonValue::as_arr);
    let tools = match tools_arr {
        Some(arr) => arr.iter().map(json_to_string).collect(),
        None => Vec::new(),
    };
    let has_tool = |target: &str| -> bool {
        tools_arr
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

    let response_format = match json.get("response_format") {
        Some(rf) => ResponseFormat::parse(rf)?,
        None => ResponseFormat::Text,
    };

    let mut params = parse_gen_params(&json, 512);
    if let Some(mot) = json.get("max_output_tokens").and_then(JsonValue::as_usize) {
        params.max_tokens = mot;
    }

    Ok((
        ChatRequest {
            messages,
            params,
            enable_thinking,
            tools,
            response_format,
        },
        has_attempt_completion,
        has_ask_followup,
    ))
}

fn resolve_responses_tool_calls(
    parsed: &crate::template::ParsedAssistantOutput,
    has_attempt_completion: bool,
    has_ask_followup: bool,
) -> Vec<crate::template::ParsedToolCall> {
    if !parsed.tool_calls.is_empty() {
        return parsed.tool_calls.clone();
    }
    let trimmed = parsed.content.trim();
    if !trimmed.is_empty() && (has_attempt_completion || has_ask_followup) {
        if trimmed.ends_with('?') && has_ask_followup {
            return vec![crate::template::ParsedToolCall {
                id: "call_hsf_0".to_string(),
                name: "ask_followup_question".to_string(),
                arguments: format!(
                    "{{\"question\":\"{}\",\"follow_up\":[{{\"text\":\"Continue\"}}]}}",
                    json_escape(trimmed)
                ),
            }];
        } else if has_attempt_completion {
            return vec![crate::template::ParsedToolCall {
                id: "call_hsf_0".to_string(),
                name: "attempt_completion".to_string(),
                arguments: format!("{{\"result\":\"{}\"}}", json_escape(trimmed)),
            }];
        }
    }
    Vec::new()
}

/// Write a non-streaming OpenAI Responses API (`POST /v1/responses`) JSON response.
pub fn write_responses_json(
    stream: &mut TcpStream,
    model_id: &str,
    result: &ChatResult,
    has_attempt_completion: bool,
    has_ask_followup: bool,
) {
    let parsed = crate::template::parse_assistant_output(&result.content);
    let text_esc = json_escape(&parsed.content);
    let model_esc = json_escape(model_id);
    let resolved_calls = resolve_responses_tool_calls(&parsed, has_attempt_completion, has_ask_followup);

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
        "{{\"id\":\"resp-hsf\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"{model_esc}\",\"output\":[{}],\"output_text\":\"{text_esc}\",\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{}}}}}",
        output_items.join(","),
        result.prompt_tokens,
        result.completion_tokens,
        result.prompt_tokens + result.completion_tokens
    );
    write_http_json(stream, "200 OK", &resp_body);
}

/// Stream an OpenAI Responses API (`POST /v1/responses`) SSE response while running `run_chat`.
pub fn write_responses_sse(
    stream: &mut TcpStream,
    model_id: &str,
    has_attempt_completion: bool,
    has_ask_followup: bool,
    run_chat: impl FnOnce(&mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String>,
) {
    let model_esc = json_escape(model_id);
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

    let mut full_text = String::new();
    let mut pending = String::new();
    let mut buffering_tool = false;
    let mut alive = true;

    let res = {
        let mut on_delta = |d: Delta| -> bool {
            match d {
                Delta::Reasoning(_) => alive,
                Delta::Content(t) => {
                    if t.is_empty() {
                        return alive;
                    }
                    full_text.push_str(t);
                    pending.push_str(t);
                    if !buffering_tool {
                        let p_trim = pending.trim_start();
                        if p_trim.starts_with('{')
                            || find_tool_call_open(&pending).is_some()
                            || pending.contains("<|tool_call|>")
                            || pending.contains("[TOOL_CALLS]")
                            || pending.contains("<|python_tag|>")
                            || pending.contains("<｜tool")
                            || pending.contains("```")
                        {
                            buffering_tool = true;
                        } else if !pending.ends_with('<')
                            && !pending.ends_with('`')
                            && !pending.contains("<|")
                            && !pending.contains("<t")
                            && !pending.contains("<｜")
                            && !pending.contains("[T")
                            && !p_trim.is_empty()
                        {
                            let delta_ev = format!(
                                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                                json_escape(&pending)
                            );
                            alive = stream.write_all(delta_ev.as_bytes()).is_ok();
                            let _ = stream.flush();
                            pending.clear();
                        }
                    }
                    alive
                }
            }
        };
        run_chat(&mut on_delta)
    };

    match res {
        Ok(r) => {
            if !alive {
                return;
            }
            let raw_text = if full_text.is_empty() { r.content.as_str() } else { full_text.as_str() };
            let parsed = crate::template::parse_assistant_output(raw_text);
            let text_esc = json_escape(&parsed.content);
            let resolved_calls =
                resolve_responses_tool_calls(&parsed, has_attempt_completion, has_ask_followup);

            if !buffering_tool && !pending.is_empty() && resolved_calls.is_empty() {
                let delta_ev = format!(
                    "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg-hsf\",\"output_index\":0,\"content_index\":0,\"delta\":\"{}\"}}\n\n",
                    json_escape(&pending)
                );
                let _ = stream.write_all(delta_ev.as_bytes());
                let _ = stream.flush();
            }

            let prompt_tokens = r.prompt_tokens;
            let comp_tokens = r.completion_tokens;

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
        }
        Err(e) => {
            let err_ev = format!(
                "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"message\":\"{}\"}}}}\n\n",
                json_escape(&e)
            );
            let _ = stream.write_all(err_ev.as_bytes());
            let _ = stream.flush();
        }
    }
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

fn handle_responses(stream: &mut TcpStream, engine: &dyn ChatEngine, body: &str) {
    let model_id = engine.model_id();
    let (req, has_attempt_completion, has_ask_followup) = match parse_responses_request(body, &model_id) {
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
    let is_stream = parse_json(body)
        .ok()
        .and_then(|j| j.get("stream").and_then(JsonValue::as_bool))
        .unwrap_or(false);
    if is_stream {
        write_responses_sse(stream, &model_id, has_attempt_completion, has_ask_followup, |on_delta| {
            engine.chat(&req, on_delta)
        });
    } else {
        match engine.chat(&req, &mut |_| true) {
            Ok(r) => write_responses_json(stream, &model_id, &r, has_attempt_completion, has_ask_followup),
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

fn handle_engine_client(mut stream: TcpStream, engine: Arc<dyn ChatEngine>) {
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
            let b = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"helium-superfluid\"}}]}}",
                json_escape(&engine.model_id())
            );
            write_http_json(&mut stream, "200 OK", &b);
        }
        ("POST", "/v1/chat/completions") => handle_chat(&mut stream, engine.as_ref(), &body),
        ("POST", "/v1/responses") => handle_responses(&mut stream, engine.as_ref(), &body),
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

        // 4. Gemma 4 native <|tool_call>call:name{...}<tool_call|> and <|call:name{...}<call|>
        let (vis_g4, calls_g4) = extract_qwen_tool_calls(
            "Inspecting binary.\n<|tool_call>call:decompile_fn{addr:<|\"|>0x401000<|\"|>,depth:2}<tool_call|>",
        );
        assert_eq!(vis_g4, "Inspecting binary.");
        assert_eq!(calls_g4.len(), 1);
        assert_eq!(calls_g4[0].name, "decompile_fn");
        let args_g4 = parse_json(&calls_g4[0].arguments).unwrap();
        assert_eq!(args_g4.get("addr").and_then(JsonValue::as_str), Some("0x401000"));
        assert_eq!(args_g4.get("depth").and_then(JsonValue::as_usize), Some(2));

        let (vis_g4b, calls_g4b) = extract_qwen_tool_calls(
            "<|call:list_symbols{filter:<|\"|>parse<|\"|>}<call|>",
        );
        assert_eq!(vis_g4b, "");
        assert_eq!(calls_g4b.len(), 1);
        assert_eq!(calls_g4b[0].name, "list_symbols");
        let args_g4b = parse_json(&calls_g4b[0].arguments).unwrap();
        assert_eq!(args_g4b.get("filter").and_then(JsonValue::as_str), Some("parse"));

        // 5. GLM-4.7 XML-argument <tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
        let (vis_glm, calls_glm) = extract_qwen_tool_calls(
            "Running check.\n<tool_call>run_shell\n<arg_key>cmd</arg_key><arg_value>clang -fsanitize=address test.c</arg_value>\n<arg_key>timeout</arg_key><arg_value>10</arg_value>\n</tool_call>",
        );
        assert_eq!(vis_glm, "Running check.");
        assert_eq!(calls_glm.len(), 1);
        assert_eq!(calls_glm[0].name, "run_shell");
        let args_glm = parse_json(&calls_glm[0].arguments).unwrap();
        assert_eq!(args_glm.get("cmd").and_then(JsonValue::as_str), Some("clang -fsanitize=address test.c"));
        assert_eq!(args_glm.get("timeout").and_then(JsonValue::as_usize), Some(10));

        // 6. DeepSeek-V3/V4 native <｜tool▁call▁begin｜>...<｜tool▁call▁end｜>
        let (vis_ds, calls_ds) = extract_qwen_tool_calls(
            "Checking xref.\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>find_xrefs\n```json\n{\"symbol\":\"memcpy\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        );
        assert_eq!(vis_ds, "Checking xref.");
        assert_eq!(calls_ds.len(), 1);
        assert_eq!(calls_ds[0].name, "find_xrefs");
        let args_ds = parse_json(&calls_ds[0].arguments).unwrap();
        assert_eq!(args_ds.get("symbol").and_then(JsonValue::as_str), Some("memcpy"));

        // 7. Streaming open-tag detection & prefix holdback across families
        assert_eq!(find_tool_call_open("hi <|tool_call>call:f{}"), Some(3));
        assert_eq!(find_tool_call_open("hi <|call:f{}"), Some(3));
        assert_eq!(find_tool_call_open("hi <｜tool▁call▁begin｜>"), Some(3));
        assert_eq!(tool_call_open_prefix_keep("hello <|tool_"), "<|tool_".len());
        assert_eq!(tool_call_open_prefix_keep("hello <|ca"), "<|ca".len());
        assert_eq!(tool_call_open_prefix_keep("hello <｜tool"), "<｜tool".len());
        assert_eq!(tool_call_open_prefix_keep("hello world"), 0);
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

    #[test]
    fn parses_responses_request_and_input_variants() {
        let body = r#"{
            "model": "qwen3-30b",
            "instructions": "You are a helpful coding agent.",
            "input": [
                {"type": "message", "role": "developer", "content": "Be concise."},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read Cargo.toml"}]},
                {"type": "function_call", "call_id": "fc_1", "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"},
                {"type": "function_call_output", "call_id": "fc_1", "output": "[package]\nname = \"helium\""}
            ],
            "tools": [
                {"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "function", "name": "attempt_completion", "parameters": {"type": "object", "properties": {"result": {"type": "string"}}}},
                {"type": "function", "name": "ask_followup_question", "parameters": {"type": "object", "properties": {"question": {"type": "string"}}}}
            ],
            "max_output_tokens": 128,
            "temperature": 0.25,
            "top_p": 0.9,
            "response_format": {"type": "json_object"}
        }"#;
        let (req, has_ac, has_af) = parse_responses_request(body, "default-model").unwrap();
        assert!(has_ac);
        assert!(has_af);
        assert_eq!(req.messages.len(), 5);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, "You are a helpful coding agent.");
        assert_eq!(req.messages[1].role, "system");
        assert_eq!(req.messages[1].content, "Be concise.");
        assert_eq!(req.messages[2].role, "user");
        assert_eq!(req.messages[2].content, "Read Cargo.toml");
        assert_eq!(req.messages[3].role, "assistant");
        assert_eq!(req.messages[3].tool_calls.len(), 1);
        assert_eq!(req.messages[3].tool_calls[0].id, "fc_1");
        assert_eq!(req.messages[3].tool_calls[0].name, "read_file");
        assert_eq!(req.messages[4].role, "tool");
        assert_eq!(req.messages[4].tool_call_id.as_deref(), Some("fc_1"));
        assert_eq!(req.tools.len(), 3);
        assert_eq!(req.params.max_tokens, 128);
        assert!((req.params.temperature - 0.25).abs() < 1e-5);
        assert!((req.params.top_p - 0.9).abs() < 1e-5);
        assert_eq!(req.response_format, ResponseFormat::JsonObject);

        let (req_str, has_ac2, has_af2) =
            parse_responses_request(r#"{"input":"hello","max_tokens":32}"#, "default-model").unwrap();
        assert!(!has_ac2 && !has_af2);
        assert_eq!(req_str.messages.len(), 1);
        assert_eq!(req_str.messages[0].role, "user");
        assert_eq!(req_str.messages[0].content, "hello");
        assert_eq!(req_str.params.max_tokens, 32);
    }

    #[test]
    fn serves_responses_json_sse_function_calls_and_v1_v1_normalization() {
        struct ResponsesMock;
        impl ChatEngine for ResponsesMock {
            fn model_id(&self) -> String {
                "qwen3-responses-mock".into()
            }
            fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                let last = req.messages.last().map(|m| m.content.as_str()).unwrap_or("");
                let full = match last {
                    "call_tool" => {
                        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>"
                    }
                    "plain_done" => "All tests pass.",
                    "plain_ask" => "Which file should I inspect?",
                    other => other,
                };
                for chunk in full.as_bytes().chunks(7) {
                    let s = std::str::from_utf8(chunk).unwrap();
                    if !on_delta(Delta::Content(s)) {
                        break;
                    }
                }
                Ok(ChatResult {
                    content: full.to_string(),
                    reasoning: None,
                    prompt_tokens: 11,
                    completion_tokens: 7,
                    finish_reason: "stop".into(),
                })
            }
            fn complete(&self, _: &str, _: &GenParams, _: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
                Ok(ChatResult::default())
            }
        }

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || serve_engine_listener(l, Arc::new(ResponsesMock), Some(5)).unwrap());

        // 1. Non-streaming JSON with tool call
        let r1 = post(&addr, "/v1/responses", r#"{"input":"call_tool","stream":false}"#);
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");
        let j1 = parse_json(&r1[r1.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(j1.get("object").and_then(JsonValue::as_str), Some("response"));
        assert_eq!(j1.get("status").and_then(JsonValue::as_str), Some("completed"));
        assert_eq!(j1.get("model").and_then(JsonValue::as_str), Some("qwen3-responses-mock"));
        let out1 = j1.get("output").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(out1.len(), 1);
        assert_eq!(out1[0].get("type").and_then(JsonValue::as_str), Some("function_call"));
        assert_eq!(out1[0].get("name").and_then(JsonValue::as_str), Some("read_file"));
        assert_eq!(out1[0].get("arguments").and_then(JsonValue::as_str), Some(r#"{"path":"Cargo.toml"}"#));
        assert_eq!(j1.get("usage").and_then(|u| u.get("total_tokens")).and_then(JsonValue::as_usize), Some(18));

        // 2. Streaming SSE with function_call (raw <tool_call> suppressed from output_text.delta)
        let r2 = post(&addr, "/v1/responses", r#"{"input":"call_tool","stream":true}"#);
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");
        assert!(r2.contains("text/event-stream"), "{r2}");
        assert!(r2.contains("event: response.created"), "{r2}");
        assert!(r2.contains("event: response.output_item.added"), "{r2}");
        assert!(r2.contains("event: response.content_part.added"), "{r2}");
        assert!(r2.contains("event: response.output_text.done"), "{r2}");
        assert!(r2.contains("event: response.content_part.done"), "{r2}");
        assert!(r2.contains("event: response.output_item.done"), "{r2}");
        assert!(r2.contains("event: response.function_call_arguments.done"), "{r2}");
        assert!(r2.contains("event: response.completed"), "{r2}");
        assert!(!r2.contains("event: response.output_text.delta"), "raw tool_call must not leak into output_text.delta: {r2}");
        assert!(r2.contains("\"name\":\"read_file\""), "{r2}");

        // 3. Streaming SSE with Roo Code attempt_completion fallback
        let r3 = post(
            &addr,
            "/v1/responses",
            r#"{"input":"plain_done","stream":true,"tools":[{"type":"function","name":"attempt_completion"}]}"#,
        );
        assert!(r3.starts_with("HTTP/1.1 200 OK"), "{r3}");
        assert!(r3.contains("event: response.function_call_arguments.done"), "{r3}");
        assert!(r3.contains("\"name\":\"attempt_completion\""), "{r3}");

        // 4. Non-streaming JSON with ask_followup_question fallback
        let r4 = post(
            &addr,
            "/v1/responses",
            r#"{"input":"plain_ask","stream":false,"tools":[{"type":"function","name":"ask_followup_question"}]}"#,
        );
        assert!(r4.starts_with("HTTP/1.1 200 OK"), "{r4}");
        let j4 = parse_json(&r4[r4.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let out4 = j4.get("output").and_then(JsonValue::as_arr).unwrap();
        assert!(out4.iter().any(|item| {
            item.get("type").and_then(JsonValue::as_str) == Some("function_call")
                && item.get("name").and_then(JsonValue::as_str) == Some("ask_followup_question")
        }));

        // 5. /v1/v1/responses path normalization
        let r5 = post(&addr, "/v1/v1/responses", r#"{"input":"hello normalized"}"#);
        assert!(r5.starts_with("HTTP/1.1 200 OK"), "{r5}");
        let j5 = parse_json(&r5[r5.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(j5.get("output_text").and_then(JsonValue::as_str), Some("hello normalized"));

        th.join().unwrap();
    }
}
