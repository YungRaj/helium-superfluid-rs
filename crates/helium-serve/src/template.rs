//! Unified `ModelDialect` / `ChatTemplate` layer for Helium Superfluid.
//!
//! Supports prompt formatting (with full JSON tool schemas), thinking-token extraction,
//! multi-call tool parsing, and stop-token selection across:
//! - Qwen (Qwen2.5 / Qwen3)
//! - DeepSeek (DeepSeek-V3 / R1 / V4)
//! - Llama-3
//! - Mistral / Mixtral
//! - Helium (native HSF ChatML + `<|tool_call|>`)

use crate::{json_escape, json_value_to_string};
use helium_core::json::{parse_json, JsonValue};
use helium_tokenizer::Tokenizer;

/// Supported chat/tool-calling dialects across major open-weight model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelDialect {
    /// Qwen2.5 / Qwen3 ChatML with `<tools>` / `<tool_call>` / `<tool_response>` XML tags.
    Qwen,
    /// DeepSeek-V3 / R1 / V4 with fullwidth `<｜User｜>` / `<｜Assistant｜>` and `<｜tool▁call▁begin｜>` tags.
    DeepSeek,
    /// Llama-3 with `<|start_header_id|>` / `<|eot_id|>` / `<|python_tag|>` / `<|eom_id|>` tags.
    Llama3,
    /// Mistral / Mixtral with `[INST]` / `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` / `[TOOL_RESULTS]` tags.
    Mistral,
    /// Native Helium Superfluid ChatML with `<|tool_call|>` / `<|tool_result|>` tags.
    Helium,
}

impl ModelDialect {
    /// Parse a CLI `--chat-template` value into an optional dialect override.
    ///
    /// Returns `Ok(None)` for `"auto"`, `Ok(Some(dialect))` for recognized names,
    /// or `Err(msg)` for unknown values.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Option<Self>, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "qwen" | "qwen2" | "qwen2.5" | "qwen3" => Ok(Some(Self::Qwen)),
            "deepseek" | "deepseek-v3" | "deepseek-r1" | "deepseek-v4" => Ok(Some(Self::DeepSeek)),
            "llama" | "llama3" | "llama-3" => Ok(Some(Self::Llama3)),
            "mistral" | "mixtral" => Ok(Some(Self::Mistral)),
            "helium" | "hsf" => Ok(Some(Self::Helium)),
            other => Err(format!(
                "unknown chat template '{other}' (expected: auto, qwen, deepseek, llama3, mistral, helium)"
            )),
        }
    }

    /// Return the canonical lowercase name of this dialect.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::DeepSeek => "deepseek",
            Self::Llama3 => "llama3",
            Self::Mistral => "mistral",
            Self::Helium => "helium",
        }
    }
}

/// A single parsed function/tool invocation extracted from model output or supplied in history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Unique call identifier (e.g. `"call_hsf_0"`).
    pub id: String,
    /// Function / tool name.
    pub name: String,
    /// Compact JSON string representing the arguments object.
    pub arguments: String,
}

/// Normalized chat message shared across `/v1/chat/completions` and `/v1/responses`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedMessage {
    /// Message role: `"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Text content (may contain `<|image|>` placeholders for VLM splicing).
    pub content: String,
    /// Tool calls emitted by an `"assistant"` turn.
    pub tool_calls: Vec<ParsedToolCall>,
    /// Optional `tool_call_id` for a `"tool"` result turn.
    pub tool_call_id: Option<String>,
    /// Optional tool name for a `"tool"` result turn.
    pub tool_name: Option<String>,
}

impl NormalizedMessage {
    /// Create a plain text message with no tool calls or tool metadata.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }
}

/// Structured result of parsing an assistant completion across all supported dialects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    /// Visible assistant text with thinking blocks and structured tool calls stripped.
    pub content: String,
    /// Extracted reasoning / chain-of-thought from `<think>...</think>` or `<|thought|>...<|/thought|>`.
    pub reasoning: Option<String>,
    /// All extracted tool calls in order of appearance.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Check whether `tok` recognizes `needle` as a dedicated special/vocab token.
fn tokenizer_has_token(tok: &Tokenizer, needle: &str) -> bool {
    match tok {
        Tokenizer::Hf(hf) => {
            if hf.token_to_id.contains_key(needle)
                || hf.added_tokens.iter().any(|(s, _)| s == needle)
            {
                return true;
            }
        }
        Tokenizer::Helium(_) => {
            if helium_tokenizer::SPECIAL_TOKENS.contains(&needle) {
                return true;
            }
        }
    }
    let ids = tok.encode(needle);
    ids.len() == 1 && tok.decode(&ids) == needle
}

/// Auto-detect the best [`ModelDialect`] from `model_id` hints and tokenizer special tokens.
pub fn detect_dialect(model_id: &str, tok: &Tokenizer) -> ModelDialect {
    let lower = model_id.to_ascii_lowercase();

    if lower.contains("deepseek")
        || tokenizer_has_token(tok, "<｜User｜>")
        || tokenizer_has_token(tok, "<｜begin▁of▁sentence｜>")
    {
        return ModelDialect::DeepSeek;
    }

    if lower.contains("llama") || tokenizer_has_token(tok, "<|start_header_id|>") {
        return ModelDialect::Llama3;
    }

    if lower.contains("mistral")
        || lower.contains("mixtral")
        || tokenizer_has_token(tok, "[TOOL_CALLS]")
    {
        return ModelDialect::Mistral;
    }

    let has_im_start = tokenizer_has_token(tok, "<|im_start|>");
    let has_hsf_tool = tokenizer_has_token(tok, "<|tool_call|>");

    if lower.contains("qwen") || (has_im_start && !has_hsf_tool) {
        return ModelDialect::Qwen;
    }

    if has_hsf_tool || lower.contains("helium") {
        return ModelDialect::Helium;
    }

    ModelDialect::Qwen
}

/// Return dialect-specific end-of-turn stop token strings.
pub fn stop_token_strings(dialect: ModelDialect) -> &'static [&'static str] {
    match dialect {
        ModelDialect::Qwen => &["<|im_end|>", "<|endoftext|>"],
        ModelDialect::DeepSeek => &["<｜end▁of▁sentence｜>", "<|eos_token|>"],
        ModelDialect::Llama3 => &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
        ModelDialect::Mistral => &["</s>"],
        ModelDialect::Helium => &["<|im_end|>", "<|eos|>"],
    }
}

/// Collect all token IDs that should terminate generation for `dialect` under `tok`.
pub fn stop_token_ids(dialect: ModelDialect, tok: &Tokenizer) -> Vec<i32> {
    let mut ids = vec![tok.eos_id()];
    if matches!(dialect, ModelDialect::Qwen | ModelDialect::Helium) {
        let im_end = tok.im_end_id();
        if !ids.contains(&im_end) {
            ids.push(im_end);
        }
    }
    for &s in stop_token_strings(dialect) {
        let found = match tok {
            Tokenizer::Hf(hf) => hf
                .token_to_id
                .get(s)
                .copied()
                .or_else(|| hf.added_tokens.iter().find(|(k, _)| k == s).map(|(_, id)| *id)),
            Tokenizer::Helium(_) => {
                let enc = tok.encode(s);
                if enc.len() == 1 && tok.decode(&enc) == s {
                    Some(enc[0])
                } else {
                    None
                }
            }
        };
        if let Some(id) = found {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

/// Normalize a tool's `arguments` string so it is valid compact JSON when embedded in prompts.
fn normalize_args_for_prompt(args: &str) -> String {
    let trimmed = args.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if let Ok(v) = parse_json(trimmed) {
        json_value_to_string(&v)
    } else {
        format!("\"{}\"", json_escape(trimmed))
    }
}

/// Render a prompt in the exact format expected by `dialect`, embedding full JSON tool schemas.
/// Qwen3 hard switch for reasoning, as in the official chat template's `enable_thinking=false`: an empty
/// `<think>\n\n</think>\n\n` block is placed right after the assistant generation header, so the model answers
/// directly. Only applies to the Qwen dialect and only when the prompt ends with that header; `None` / `Some(true)`
/// leave the prompt untouched (the model decides, which is the existing behaviour, e.g. for Roo Code).
pub fn apply_thinking_switch(dialect: ModelDialect, mut prompt: String, enable_thinking: Option<bool>) -> String {
    if dialect == ModelDialect::Qwen && enable_thinking == Some(false) && prompt.ends_with("<|im_start|>assistant\n") {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    prompt
}

/// `chat_template_kwargs.enable_thinking` (vLLM / SGLang convention) or a top-level `enable_thinking`.
pub fn enable_thinking_flag(json: &JsonValue) -> Option<bool> {
    json.get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| json.get("enable_thinking"))
        .and_then(JsonValue::as_bool)
}

pub fn format_prompt(
    dialect: ModelDialect,
    messages: &[NormalizedMessage],
    tools: &[JsonValue],
    extra_system: Option<&str>,
) -> String {
    let mut sys_parts: Vec<String> = Vec::new();
    let mut conv: Vec<&NormalizedMessage> = Vec::with_capacity(messages.len());

    for m in messages {
        if m.role == "system" || m.role == "developer" {
            if !m.content.is_empty() {
                sys_parts.push(m.content.clone());
            }
        } else {
            conv.push(m);
        }
    }
    if let Some(extra) = extra_system {
        if !extra.is_empty() {
            sys_parts.push(extra.to_string());
        }
    }
    let sys_text = sys_parts.join("\n\n");
    let tool_jsons: Vec<String> = tools.iter().map(json_value_to_string).collect();

    match dialect {
        ModelDialect::Qwen => format_qwen(&sys_text, &conv, &tool_jsons),
        ModelDialect::DeepSeek => format_deepseek(&sys_text, &conv, &tool_jsons),
        ModelDialect::Llama3 => format_llama3(&sys_text, &conv, &tool_jsons),
        ModelDialect::Mistral => format_mistral(&sys_text, &conv, &tool_jsons),
        ModelDialect::Helium => format_helium(&sys_text, &conv, &tool_jsons),
    }
}

fn format_qwen(sys_text: &str, conv: &[&NormalizedMessage], tool_jsons: &[String]) -> String {
    let mut out = String::new();
    if !sys_text.is_empty() || !tool_jsons.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !sys_text.is_empty() {
            out.push_str(sys_text);
        }
        if !tool_jsons.is_empty() {
            if !sys_text.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for tj in tool_jsons {
                out.push_str(tj);
                out.push('\n');
            }
            out.push_str(
                "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
            );
        }
        out.push_str("<|im_end|>\n");
    }

    for m in conv {
        match m.role.as_str() {
            "tool" => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                }
                for (i, tc) in m.tool_calls.iter().enumerate() {
                    if !m.content.is_empty() || i > 0 {
                        out.push('\n');
                    }
                    let args = normalize_args_for_prompt(&tc.arguments);
                    out.push_str(&format!(
                        "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {args}}}\n</tool_call>",
                        json_escape(&tc.name)
                    ));
                }
                out.push_str("<|im_end|>\n");
            }
            role => {
                out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content));
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn format_deepseek(sys_text: &str, conv: &[&NormalizedMessage], tool_jsons: &[String]) -> String {
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    if !sys_text.is_empty() {
        out.push_str(sys_text);
    }
    if !tool_jsons.is_empty() {
        if !sys_text.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("You have access to the following tools:\n");
        for tj in tool_jsons {
            out.push_str(tj);
            out.push('\n');
        }
        out.push_str(
            "To call a tool, respond using:\n\
             <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜><name>\n```json\n<arguments-json>\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        );
    }
    if !sys_text.is_empty() || !tool_jsons.is_empty() {
        out.push('\n');
    }

    for m in conv {
        match m.role.as_str() {
            "tool" => {
                out.push_str("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>");
                out.push_str(&m.content);
                out.push_str("<｜tool▁output▁end｜><｜tool▁outputs▁end｜>");
            }
            "assistant" => {
                out.push_str("<｜Assistant｜>");
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                }
                if !m.tool_calls.is_empty() {
                    out.push_str("<｜tool▁calls▁begin｜>");
                    for tc in &m.tool_calls {
                        let args = normalize_args_for_prompt(&tc.arguments);
                        out.push_str(&format!(
                            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>{}\n```json\n{args}\n```<｜tool▁call▁end｜>",
                            tc.name
                        ));
                    }
                    out.push_str("<｜tool▁calls▁end｜>");
                }
                out.push_str("<｜end▁of▁sentence｜>");
            }
            _ => {
                out.push_str("<｜User｜>");
                out.push_str(&m.content);
            }
        }
    }
    out.push_str("<｜Assistant｜>");
    out
}

fn format_llama3(sys_text: &str, conv: &[&NormalizedMessage], tool_jsons: &[String]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    if !sys_text.is_empty() || !tool_jsons.is_empty() {
        out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
        if !sys_text.is_empty() {
            out.push_str(sys_text);
        }
        if !tool_jsons.is_empty() {
            if !sys_text.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("Environment: ipython\n\nYou have access to the following functions:\n");
            for tj in tool_jsons {
                out.push_str(tj);
                out.push('\n');
            }
            out.push_str(
                "To call a function, respond with:\n\
                 <|python_tag|>{\"name\":\"<function-name>\",\"parameters\":<args-json-object>}<|eom_id|>",
            );
        }
        out.push_str("<|eot_id|>");
    }

    for m in conv {
        match m.role.as_str() {
            "tool" => {
                out.push_str("<|start_header_id|>ipython<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            "assistant" => {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                }
                if !m.tool_calls.is_empty() {
                    for (i, tc) in m.tool_calls.iter().enumerate() {
                        if !m.content.is_empty() || i > 0 {
                            out.push('\n');
                        }
                        let args = normalize_args_for_prompt(&tc.arguments);
                        out.push_str(&format!(
                            "<|python_tag|>{{\"name\":\"{}\",\"parameters\":{args}}}",
                            json_escape(&tc.name)
                        ));
                    }
                    out.push_str("<|eom_id|>");
                } else {
                    out.push_str("<|eot_id|>");
                }
            }
            role => {
                out.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                    m.content
                ));
            }
        }
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn format_mistral(sys_text: &str, conv: &[&NormalizedMessage], tool_jsons: &[String]) -> String {
    let mut out = String::from("<s>");
    let mut injected_prefix = false;

    let write_prefix = |buf: &mut String| {
        if !tool_jsons.is_empty() {
            buf.push_str("[AVAILABLE_TOOLS] [");
            buf.push_str(&tool_jsons.join(","));
            buf.push_str("] [/AVAILABLE_TOOLS] ");
        }
        if !sys_text.is_empty() {
            buf.push_str(sys_text);
            buf.push_str("\n\n");
        }
    };

    for m in conv {
        match m.role.as_str() {
            "tool" => {
                out.push_str(&format!(
                    "[TOOL_RESULTS] [{{\"content\":\"{}\"}}] [/TOOL_RESULTS]",
                    json_escape(&m.content)
                ));
            }
            "assistant" => {
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                    if !m.tool_calls.is_empty() {
                        out.push(' ');
                    }
                }
                if !m.tool_calls.is_empty() {
                    let calls: Vec<String> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            let args = normalize_args_for_prompt(&tc.arguments);
                            format!(
                                "{{\"name\":\"{}\",\"arguments\":{args}}}",
                                json_escape(&tc.name)
                            )
                        })
                        .collect();
                    out.push_str(&format!("[TOOL_CALLS] [{}]", calls.join(",")));
                }
                out.push_str("</s>");
            }
            _ => {
                out.push_str("[INST] ");
                if !injected_prefix {
                    write_prefix(&mut out);
                    injected_prefix = true;
                }
                out.push_str(&m.content);
                out.push_str(" [/INST]");
            }
        }
    }

    if !injected_prefix && (!tool_jsons.is_empty() || !sys_text.is_empty()) {
        out.push_str("[INST] ");
        write_prefix(&mut out);
        out.push_str("[/INST]");
    }
    out
}

fn format_helium(sys_text: &str, conv: &[&NormalizedMessage], tool_jsons: &[String]) -> String {
    let mut out = String::new();
    if !sys_text.is_empty() || !tool_jsons.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !sys_text.is_empty() {
            out.push_str(sys_text);
        }
        if !tool_jsons.is_empty() {
            if !sys_text.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("Available tools:\n");
            for tj in tool_jsons {
                out.push_str(tj);
                out.push('\n');
            }
            out.push_str(
                "Emit tool calls inside <|tool_call|>{\"name\":\"...\",\"arguments\":{...}}<|/tool_call|>.",
            );
        }
        out.push_str("<|im_end|>\n");
    }

    for m in conv {
        match m.role.as_str() {
            "tool" => {
                out.push_str("<|im_start|>user\n<|tool_result|>\n");
                out.push_str(&m.content);
                out.push_str("\n<|/tool_result|><|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if !m.content.is_empty() {
                    out.push_str(&m.content);
                    if !m.tool_calls.is_empty() {
                        out.push('\n');
                    }
                }
                for tc in &m.tool_calls {
                    let args = normalize_args_for_prompt(&tc.arguments);
                    out.push_str(&format!(
                        "<|tool_call|>{{\"name\":\"{}\",\"arguments\":{args}}}<|/tool_call|>\n",
                        json_escape(&tc.name)
                    ));
                }
                out.push_str("<|im_end|>\n");
            }
            role => {
                out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content));
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Extract the byte length of a balanced JSON container (`{...}` or `[...]`) starting at `s[0]`.
fn scan_balanced_json(s: &str) -> Option<usize> {
    let mut chars = s.char_indices();
    let (_, open) = chars.next()?;
    let close = match open {
        '{' => '}',
        '[' => ']',
        _ => return None,
    };
    let mut depth = 1usize;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in chars {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx + ch.len_utf8());
            }
        }
    }
    None
}

/// Normalize a parsed JSON value representing tool arguments into a compact valid JSON string.
fn normalize_arguments_value(val: &JsonValue) -> String {
    match val {
        JsonValue::Str(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if let Ok(parsed) = parse_json(trimmed) {
                json_value_to_string(&parsed)
            } else {
                json_value_to_string(val)
            }
        }
        other => json_value_to_string(other),
    }
}

/// Parse a JSON object into `(name, normalized_arguments_json)`.
fn parse_tool_call_object(v: &JsonValue) -> Option<(String, String)> {
    let obj = v.as_obj()?;
    // Support OpenAI nested {"function": {"name": ..., "arguments": ...}} as well as flat
    let target = obj
        .get("function")
        .and_then(JsonValue::as_obj)
        .unwrap_or(obj);
    let name = target.get("name").and_then(JsonValue::as_str)?.to_string();
    let args = if let Some(a) = target.get("arguments").or_else(|| target.get("parameters")) {
        normalize_arguments_value(a)
    } else {
        // Flat format: {"name": "list_dir", "path": "crates"} -> {"path":"crates"}
        let mut rest = std::collections::HashMap::new();
        for (k, val) in target {
            if k != "name" && k != "id" && k != "type" {
                rest.insert(k.clone(), val.clone());
            }
        }
        if rest.is_empty() {
            "{}".to_string()
        } else {
            json_value_to_string(&JsonValue::Object(rest))
        }
    };
    Some((name, args))
}

fn parse_tool_call_json_str(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if let Ok(v) = parse_json(trimmed) {
        if let Some(pair) = parse_tool_call_object(&v) {
            return Some(pair);
        }
    }
    // Try scanning a balanced JSON object within `trimmed`
    if let Some(brace) = trimmed.find('{') {
        if let Some(len) = scan_balanced_json(&trimmed[brace..]) {
            if let Ok(v) = parse_json(&trimmed[brace..brace + len]) {
                if let Some(pair) = parse_tool_call_object(&v) {
                    return Some(pair);
                }
            }
        }
    }
    None
}

/// Strip all `(open_tag, close_tag)` blocks from `text`, appending inner contents to `out`.
fn extract_tagged_blocks(text: &str, open_tag: &str, close_tag: &str, out: &mut Vec<String>) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(open_tag) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + open_tag.len()..];
        if let Some(end) = after.find(close_tag) {
            let inner = after[..end].trim();
            if !inner.is_empty() {
                out.push(inner.to_string());
            }
            rest = &after[end + close_tag.len()..];
        } else {
            // Unclosed tag: treat the rest as reasoning, but stop at the first tool-call tag so a
            // valid `<tool_call>` emitted without closing `</think>` is still parsed as a tool call.
            let cut = ["<tool_call>", "<|tool_call|>"]
                .iter()
                .filter_map(|t| after.find(t))
                .min()
                .unwrap_or(after.len());
            let inner = after[..cut].trim();
            if !inner.is_empty() {
                out.push(inner.to_string());
            }
            rest = &after[cut..];
            break;
        }
    }
    cleaned.push_str(rest);
    cleaned
}

fn extract_xml_tool_calls(
    text: &str,
    open_tag: &str,
    close_tag: &str,
    calls: &mut Vec<(String, String)>,
) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(open_tag) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + open_tag.len()..];
        let (body, next_rest) = if let Some(end) = after.find(close_tag) {
            (&after[..end], &after[end + close_tag.len()..])
        } else if after.trim_end().ends_with('}') {
            (after, "")
        } else {
            // Not a complete tool call; preserve text
            cleaned.push_str(open_tag);
            rest = after;
            continue;
        };
        if let Some(parsed) = parse_tool_call_json_str(body) {
            calls.push(parsed);
        } else {
            // Preserve unparseable block
            cleaned.push_str(open_tag);
            cleaned.push_str(body);
            if next_rest.len() < after.len() {
                cleaned.push_str(close_tag);
            }
        }
        rest = next_rest;
    }
    cleaned.push_str(rest);
    cleaned
}

fn extract_deepseek_tool_calls(text: &str, calls: &mut Vec<(String, String)>) -> String {
    const CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
    const CALL_END: &str = "<｜tool▁call▁end｜>";
    const SEP: &str = "<｜tool▁sep｜>";

    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    let mut found_any = false;
    while let Some(start) = rest.find(CALL_BEGIN) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + CALL_BEGIN.len()..];
        let (body, next_rest) = if let Some(end) = after.find(CALL_END) {
            (&after[..end], &after[end + CALL_END.len()..])
        } else {
            (after, "")
        };
        if let Some(sep_pos) = body.find(SEP) {
            let after_sep = &body[sep_pos + SEP.len()..];
            let (name_raw, args_part) = match after_sep.find('\n') {
                Some(nl) => (after_sep[..nl].trim(), after_sep[nl + 1..].trim()),
                None => (after_sep.trim(), "{}"),
            };
            if !name_raw.is_empty() {
                // Strip optional ```json ... ``` fence
                let json_candidate = if let Some(fence) = args_part.find("```") {
                    let after_f = &args_part[fence + 3..];
                    let body_f = after_f
                        .find('\n')
                        .map(|nl| &after_f[nl + 1..])
                        .unwrap_or(after_f);
                    body_f.find("```").map(|e| body_f[..e].trim()).unwrap_or(body_f.trim())
                } else {
                    args_part
                };
                let args = normalize_args_for_prompt(json_candidate);
                calls.push((name_raw.to_string(), args));
                found_any = true;
                rest = next_rest;
                continue;
            }
        }
        cleaned.push_str(CALL_BEGIN);
        cleaned.push_str(body);
        if next_rest.len() < after.len() {
            cleaned.push_str(CALL_END);
        }
        rest = next_rest;
    }
    cleaned.push_str(rest);
    if found_any {
        cleaned = cleaned
            .replace("<｜tool▁calls▁begin｜>", "")
            .replace("<｜tool▁calls▁end｜>", "");
    }
    cleaned
}

fn extract_mistral_tool_calls(text: &str, calls: &mut Vec<(String, String)>) -> String {
    const TAG: &str = "[TOOL_CALLS]";
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(TAG) {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + TAG.len()..];
        let trimmed = after.trim_start();
        let ws_len = after.len() - trimmed.len();
        if trimmed.starts_with('[') {
            if let Some(arr_len) = scan_balanced_json(trimmed) {
                if let Ok(JsonValue::Array(items)) = parse_json(&trimmed[..arr_len]) {
                    let mut parsed_any = false;
                    for item in &items {
                        if let Some(pair) = parse_tool_call_object(item) {
                            calls.push(pair);
                            parsed_any = true;
                        }
                    }
                    if parsed_any {
                        rest = &after[ws_len + arr_len..];
                        continue;
                    }
                }
            }
        } else if trimmed.starts_with('{') {
            if let Some(obj_len) = scan_balanced_json(trimmed) {
                if let Ok(val) = parse_json(&trimmed[..obj_len]) {
                    if let Some(pair) = parse_tool_call_object(&val) {
                        calls.push(pair);
                        rest = &after[ws_len + obj_len..];
                        continue;
                    }
                }
            }
        }
        cleaned.push_str(TAG);
        rest = after;
    }
    cleaned.push_str(rest);
    cleaned
}

fn extract_llama3_tool_calls(text: &str, calls: &mut Vec<(String, String)>) -> String {
    const TAG: &str = "<|python_tag|>";
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(TAG) {
        cleaned.push_str(&rest[..start]);
        let mut after = &rest[start + TAG.len()..];
        let mut consumed_any = false;
        loop {
            let trimmed = after.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
            if !trimmed.starts_with('{') {
                break;
            }
            let Some(obj_len) = scan_balanced_json(trimmed) else {
                break;
            };
            let Ok(val) = parse_json(&trimmed[..obj_len]) else {
                break;
            };
            let Some(pair) = parse_tool_call_object(&val) else {
                break;
            };
            calls.push(pair);
            consumed_any = true;
            after = &trimmed[obj_len..];
        }
        if consumed_any {
            if let Some(rem) = after.trim_start().strip_prefix("<|eom_id|>") {
                after = rem;
            }
            rest = after;
        } else {
            cleaned.push_str(TAG);
            rest = &rest[start + TAG.len()..];
        }
    }
    cleaned.push_str(rest);
    cleaned
}

fn extract_fenced_tool_calls(text: &str, calls: &mut Vec<(String, String)>) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(fence) = rest.find("```") {
        let after = &rest[fence + 3..];
        let Some(nl) = after.find('\n') else {
            break;
        };
        let body_rest = &after[nl + 1..];
        let Some(end) = body_rest.find("```") else {
            break;
        };
        let inner = body_rest[..end].trim();
        let mut matched = false;
        if let Ok(v) = parse_json_lenient(inner) {
            match &v {
                JsonValue::Object(_) => {
                    if v.get("name").and_then(JsonValue::as_str).is_some()
                        && (v.get("arguments").is_some() || v.get("parameters").is_some())
                    {
                        if let Some(pair) = parse_tool_call_object(&v) {
                            calls.push(pair);
                            matched = true;
                        }
                    }
                }
                JsonValue::Array(arr) => {
                    let mut batch = Vec::new();
                    for item in arr {
                        if item.get("name").and_then(JsonValue::as_str).is_some()
                            && (item.get("arguments").is_some() || item.get("parameters").is_some())
                        {
                            if let Some(pair) = parse_tool_call_object(item) {
                                batch.push(pair);
                            }
                        }
                    }
                    if !batch.is_empty() {
                        calls.extend(batch);
                        matched = true;
                    }
                }
                _ => {}
            }
        }
        if matched {
            cleaned.push_str(&rest[..fence]);
        } else {
            cleaned.push_str(&rest[..fence + 3 + nl + 1 + end + 3]);
        }
        rest = &body_rest[end + 3..];
    }
    cleaned.push_str(rest);
    cleaned
}

/// Repair unquoted JS-style object keys (e.g. `include_header: true` -> `"include_header": true`)
/// and trailing commas before `}` or `]` so small local models' minor JSON typos still execute cleanly.
fn repair_lenient_json(input: &str) -> String {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 32);
    let mut i = 0;
    let mut in_str = false;
    let mut escaped = false;
    while i < n {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let prev_non_ws = out.trim_end().as_bytes().last().copied();
            if matches!(prev_non_ws, Some(b'{') | Some(b',')) {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-') {
                    i += 1;
                }
                let mut j = i;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < n && bytes[j] == b':' {
                    out.push('"');
                    out.push_str(&input[start..i]);
                    out.push('"');
                    continue;
                } else {
                    out.push_str(&input[start..i]);
                    continue;
                }
            }
        }
        if b == b',' {
            let mut j = i + 1;
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && (bytes[j] == b'}' || bytes[j] == b']') {
                i += 1;
                continue;
            }
        }
        out.push(b as char);
        i += 1;
    }
    out
}

fn parse_json_lenient(s: &str) -> Result<JsonValue, String> {
    parse_json(s).or_else(|_| parse_json(&repair_lenient_json(s)))
}

/// Extract bare `{ "name": "...", "arguments": { ... } }` tool-call JSON objects emitted without tags/fences.
fn extract_bare_json_tool_calls(text: &str, calls: &mut Vec<(String, String)>) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(brace) = rest.find('{') {
        let candidate = &rest[brace..];
        if let Some(obj_len) = scan_balanced_json(candidate) {
            let slice = &candidate[..obj_len];
            if let Ok(val) = parse_json_lenient(slice) {
                if val.get("name").and_then(JsonValue::as_str).is_some()
                    && (val.get("arguments").is_some() || val.get("parameters").is_some())
                {
                    if let Some(pair) = parse_tool_call_object(&val) {
                        cleaned.push_str(&rest[..brace]);
                        calls.push(pair);
                        rest = &candidate[obj_len..];
                        continue;
                    }
                }
            }
        }
        cleaned.push_str(&rest[..brace + 1]);
        rest = &rest[brace + 1..];
    }
    cleaned.push_str(rest);
    cleaned
}

/// Parse raw assistant output across all 5 dialects, extracting thinking blocks and all tool calls.
pub fn parse_assistant_output(raw: &str) -> ParsedAssistantOutput {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let text = extract_tagged_blocks(raw, "<think>", "</think>", &mut reasoning_parts);
    let text = extract_tagged_blocks(&text, "<|thought|>", "<|/thought|>", &mut reasoning_parts);

    let mut raw_calls: Vec<(String, String)> = Vec::new();
    let text = extract_xml_tool_calls(&text, "<tool_call>", "</tool_call>", &mut raw_calls);
    let text = extract_xml_tool_calls(&text, "<|tool_call|>", "<|/tool_call|>", &mut raw_calls);
    let text = extract_deepseek_tool_calls(&text, &mut raw_calls);
    let text = extract_mistral_tool_calls(&text, &mut raw_calls);
    let text = extract_llama3_tool_calls(&text, &mut raw_calls);

    let text = if raw_calls.is_empty() {
        extract_fenced_tool_calls(&text, &mut raw_calls)
    } else {
        text
    };
    let text = if raw_calls.is_empty() {
        extract_bare_json_tool_calls(&text, &mut raw_calls)
    } else {
        text
    };

    let tool_calls: Vec<ParsedToolCall> = raw_calls
        .into_iter()
        .enumerate()
        .map(|(idx, (name, arguments))| ParsedToolCall {
            id: format!("call_hsf_{idx}"),
            name,
            arguments,
        })
        .collect();

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };

    ParsedAssistantOutput {
        content: text.trim().to_string(),
        reasoning,
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helium_tokenizer::{BpeTokenizer, HfTokenizer};
    use std::collections::HashMap;

    #[test]
    fn test_thinking_switch_matches_qwen3_template() {
        let msgs = vec![NormalizedMessage { role: "user".into(), content: "2+2?".into(), tool_calls: vec![], tool_call_id: None, tool_name: None }];
        let base = format_prompt(ModelDialect::Qwen, &msgs, &[], None);
        assert!(base.ends_with("<|im_start|>assistant\n"));
        // off -> empty think block appended (official Qwen3 enable_thinking=false rendering)
        let off = apply_thinking_switch(ModelDialect::Qwen, base.clone(), Some(false));
        assert_eq!(off, format!("{base}<think>\n\n</think>\n\n"));
        // on / absent -> unchanged (model decides; existing behaviour for Roo Code)
        assert_eq!(apply_thinking_switch(ModelDialect::Qwen, base.clone(), Some(true)), base);
        assert_eq!(apply_thinking_switch(ModelDialect::Qwen, base.clone(), None), base);
        // other dialects untouched
        let ll = format_prompt(ModelDialect::Llama3, &msgs, &[], None);
        assert_eq!(apply_thinking_switch(ModelDialect::Llama3, ll.clone(), Some(false)), ll);
        // flag parsing: vLLM kwargs, top-level, absent
        let j = |s: &str| parse_json(s).unwrap();
        assert_eq!(enable_thinking_flag(&j(r#"{"chat_template_kwargs":{"enable_thinking":false}}"#)), Some(false));
        assert_eq!(enable_thinking_flag(&j(r#"{"enable_thinking":true}"#)), Some(true));
        assert_eq!(enable_thinking_flag(&j(r#"{"model":"x"}"#)), None);
    }

    #[test]
    fn test_thinking_switch_matches_qwen3_template() {
        let msgs = vec![NormalizedMessage { role: "user".into(), content: "2+2?".into(), ..Default::default() }];
        let base = format_prompt(ModelDialect::Qwen, &msgs, &[], None);
        assert!(base.ends_with("<|im_start|>assistant\n"));
        // off -> empty think block appended (official Qwen3 enable_thinking=false rendering)
        let off = apply_thinking_switch(ModelDialect::Qwen, base.clone(), Some(false));
        assert_eq!(off, format!("{base}<think>\n\n</think>\n\n"));
        // on / absent -> unchanged (model decides; existing behaviour for Roo Code)
        assert_eq!(apply_thinking_switch(ModelDialect::Qwen, base.clone(), Some(true)), base);
        assert_eq!(apply_thinking_switch(ModelDialect::Qwen, base.clone(), None), base);
        // other dialects untouched
        let ll = format_prompt(ModelDialect::Llama3, &msgs, &[], None);
        assert_eq!(apply_thinking_switch(ModelDialect::Llama3, ll.clone(), Some(false)), ll);
        // flag parsing: vLLM kwargs, top-level, absent
        let j = |s: &str| parse_json(s).unwrap();
        assert_eq!(enable_thinking_flag(&j(r#"{"chat_template_kwargs":{"enable_thinking":false}}"#)), Some(false));
        assert_eq!(enable_thinking_flag(&j(r#"{"enable_thinking":true}"#)), Some(true));
        assert_eq!(enable_thinking_flag(&j(r#"{"model":"x"}"#)), None);
    }

    fn sample_tools() -> Vec<JsonValue> {
        let j = parse_json(
            r#"[{"type":"function","function":{"name":"read_file","description":"Read a file from disk","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path"}},"required":["path"]}}}]"#,
        )
        .unwrap();
        j.as_arr().unwrap().to_vec()
    }

    #[test]
    fn test_unclosed_think_does_not_swallow_tool_call() {
        let raw = "<think> <tool_call> {\"name\": \"attempt_completion\", \"arguments\": {\"result\": \"done\"}} </tool_call>";
        let p = parse_assistant_output(raw);
        assert_eq!(p.tool_calls.len(), 1, "tool call must survive an unclosed <think>: {p:?}");
        assert_eq!(p.tool_calls[0].name, "attempt_completion");
        let raw2 = "<think>\nplanning the answer\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.c\"}}\n</tool_call>";
        let p2 = parse_assistant_output(raw2);
        assert_eq!(p2.tool_calls.len(), 1);
        assert_eq!(p2.reasoning.as_deref(), Some("planning the answer"));
        // Unclosed think with no tool call still becomes reasoning only.
        let p3 = parse_assistant_output("<think>\nstill thinking");
        assert!(p3.tool_calls.is_empty());
        assert_eq!(p3.reasoning.as_deref(), Some("still thinking"));
    }

    fn sample_messages() -> Vec<NormalizedMessage> {
        vec![
            NormalizedMessage::text("system", "You are a helpful coding assistant."),
            NormalizedMessage::text("user", "Inspect Cargo.toml"),
            NormalizedMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ParsedToolCall {
                    id: "call_0".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into(),
                }],
                tool_call_id: None,
                tool_name: None,
            },
            NormalizedMessage {
                role: "tool".into(),
                content: "[workspace]\nmembers = []".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("call_0".into()),
                tool_name: Some("read_file".into()),
            },
        ]
    }

    fn make_hf_tok_with_specials(specials: &[&str]) -> Tokenizer {
        let mut token_to_id = HashMap::new();
        let mut added_tokens = Vec::new();
        let mut vocab = Vec::new();
        for (i, &s) in specials.iter().enumerate() {
            token_to_id.insert(s.to_string(), i as i32);
            added_tokens.push((s.to_string(), i as i32));
            vocab.push(s.as_bytes().to_vec());
        }
        Tokenizer::Hf(HfTokenizer {
            vocab,
            token_to_id,
            merge_ranks: HashMap::new(),
            added_tokens,
            byte_to_unicode: [' '; 256],
            unicode_to_byte: HashMap::new(),
            is_metaspace: false,
            eos_id: 0,
            bos_id: 0,
            im_start_id: None,
            im_end_id: None,
        })
    }

    #[test]
    fn test_dialect_from_str() {
        assert_eq!(ModelDialect::from_str("auto").unwrap(), None);
        assert_eq!(ModelDialect::from_str("qwen").unwrap(), Some(ModelDialect::Qwen));
        assert_eq!(ModelDialect::from_str("qwen2").unwrap(), Some(ModelDialect::Qwen));
        assert_eq!(ModelDialect::from_str("qwen3").unwrap(), Some(ModelDialect::Qwen));
        assert_eq!(ModelDialect::from_str("deepseek").unwrap(), Some(ModelDialect::DeepSeek));
        assert_eq!(ModelDialect::from_str("llama").unwrap(), Some(ModelDialect::Llama3));
        assert_eq!(ModelDialect::from_str("llama3").unwrap(), Some(ModelDialect::Llama3));
        assert_eq!(ModelDialect::from_str("mistral").unwrap(), Some(ModelDialect::Mistral));
        assert_eq!(ModelDialect::from_str("helium").unwrap(), Some(ModelDialect::Helium));
        assert!(ModelDialect::from_str("invalid_family").is_err());
    }

    #[test]
    fn test_detect_dialect_model_ids_and_tokens() {
        let helium_tok = Tokenizer::Helium(BpeTokenizer::byte_level());
        assert_eq!(detect_dialect("helium-superfluid", &helium_tok), ModelDialect::Helium);
        assert_eq!(detect_dialect("Qwen2.5-7B-Instruct", &helium_tok), ModelDialect::Qwen);
        assert_eq!(detect_dialect("DeepSeek-R1-Distill", &helium_tok), ModelDialect::DeepSeek);
        assert_eq!(detect_dialect("Meta-Llama-3.1-8B", &helium_tok), ModelDialect::Llama3);
        assert_eq!(detect_dialect("Mistral-7B-Instruct", &helium_tok), ModelDialect::Mistral);
        assert_eq!(detect_dialect("Mixtral-8x7B", &helium_tok), ModelDialect::Mistral);

        // Token-based detection with generic model_id
        let ds_tok = make_hf_tok_with_specials(&["<｜begin▁of▁sentence｜>", "<｜User｜>"]);
        assert_eq!(detect_dialect("local-model", &ds_tok), ModelDialect::DeepSeek);

        let llama_tok = make_hf_tok_with_specials(&["<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>"]);
        assert_eq!(detect_dialect("local-model", &llama_tok), ModelDialect::Llama3);

        let mistral_tok = make_hf_tok_with_specials(&["<s>", "</s>", "[TOOL_CALLS]"]);
        assert_eq!(detect_dialect("local-model", &mistral_tok), ModelDialect::Mistral);

        let qwen_tok = make_hf_tok_with_specials(&["<|im_start|>", "<|im_end|>"]);
        assert_eq!(detect_dialect("local-model", &qwen_tok), ModelDialect::Qwen);

        let empty_tok = make_hf_tok_with_specials(&["<eos>"]);
        assert_eq!(detect_dialect("unknown-weights", &empty_tok), ModelDialect::Qwen);
    }

    #[test]
    fn test_format_prompt_all_five_dialects_embed_full_json_schemas() {
        let tools = sample_tools();
        let msgs = sample_messages();

        // 1. Qwen
        let p_qwen = format_prompt(ModelDialect::Qwen, &msgs, &tools, None);
        assert!(p_qwen.contains("<|im_start|>system\n"));
        assert!(p_qwen.contains("<tools>\n"));
        assert!(p_qwen.contains("\"description\":\"Read a file from disk\""));
        assert!(p_qwen.contains("\"required\":[\"path\"]"));
        assert!(p_qwen.contains("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\":\"Cargo.toml\"}}\n</tool_call>"));
        assert!(p_qwen.contains("<|im_start|>user\n<tool_response>\n[workspace]\nmembers = []\n</tool_response><|im_end|>"));
        assert!(p_qwen.ends_with("<|im_start|>assistant\n"));

        // 2. DeepSeek
        let p_ds = format_prompt(ModelDialect::DeepSeek, &msgs, &tools, None);
        assert!(p_ds.starts_with("<｜begin▁of▁sentence｜>"));
        assert!(p_ds.contains("\"description\":\"Read a file from disk\""));
        assert!(p_ds.contains("<｜User｜>Inspect Cargo.toml"));
        assert!(p_ds.contains("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n{\"path\":\"Cargo.toml\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"));
        assert!(p_ds.contains("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>[workspace]\nmembers = []<｜tool▁output▁end｜><｜tool▁outputs▁end｜>"));
        assert!(p_ds.ends_with("<｜Assistant｜>"));

        // 3. Llama3
        let p_llama = format_prompt(ModelDialect::Llama3, &msgs, &tools, None);
        assert!(p_llama.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"));
        assert!(p_llama.contains("\"description\":\"Read a file from disk\""));
        assert!(p_llama.contains("<|python_tag|>{\"name\":\"read_file\",\"parameters\":{\"path\":\"Cargo.toml\"}}<|eom_id|>"));
        assert!(p_llama.contains("<|start_header_id|>ipython<|end_header_id|>\n\n[workspace]\nmembers = []<|eot_id|>"));
        assert!(p_llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        // 4. Mistral
        let p_mistral = format_prompt(ModelDialect::Mistral, &msgs, &tools, None);
        assert!(p_mistral.contains("[AVAILABLE_TOOLS] ["));
        assert!(p_mistral.contains("\"description\":\"Read a file from disk\""));
        assert!(p_mistral.contains("[/AVAILABLE_TOOLS]"));
        assert!(p_mistral.contains("[TOOL_CALLS] [{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}]"));
        assert!(p_mistral.contains("[TOOL_RESULTS] [{\"content\":\"[workspace]\\nmembers = []\"}] [/TOOL_RESULTS]"));

        // 5. Helium
        let p_helium = format_prompt(ModelDialect::Helium, &msgs, &tools, None);
        assert!(p_helium.contains("\"description\":\"Read a file from disk\""));
        assert!(p_helium.contains("<|tool_call|>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}<|/tool_call|>"));
        assert!(p_helium.contains("<|tool_result|>\n[workspace]\nmembers = []\n<|/tool_result|>"));
        assert!(p_helium.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_parse_assistant_output_all_dialects_thinking_and_parallel_calls() {
        // 1. Qwen with <think> and two parallel tool calls
        let qwen_raw = "<think>Need to read two files.</think>\nLet me check both.\n\
            <tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>\n\
            <tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"b.rs\"}}\n</tool_call>";
        let parsed = parse_assistant_output(qwen_raw);
        assert_eq!(parsed.reasoning.as_deref(), Some("Need to read two files."));
        assert_eq!(parsed.content, "Let me check both.");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "read_file");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(parsed.tool_calls[1].id, "call_hsf_1");
        assert_eq!(parsed.tool_calls[1].arguments, r#"{"path":"b.rs"}"#);

        // 2. Helium with <|thought|> and <|tool_call|>
        let helium_raw = "<|thought|>Plan step 1<|/thought|><|tool_call|>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}<|/tool_call|>";
        let parsed = parse_assistant_output(helium_raw);
        assert_eq!(parsed.reasoning.as_deref(), Some("Plan step 1"));
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"cmd":"ls"}"#);

        // 3. DeepSeek with multiple calls
        let ds_raw = "<think>checking</think><｜tool▁calls▁begin｜>\
            <｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{\"q\": \"helium\"}\n```<｜tool▁call▁end｜>\
            <｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir\n```json\n{\"path\": \".\"}\n```<｜tool▁call▁end｜>\
            <｜tool▁calls▁end｜>";
        let parsed = parse_assistant_output(ds_raw);
        assert_eq!(parsed.reasoning.as_deref(), Some("checking"));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "search");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"q":"helium"}"#);
        assert_eq!(parsed.tool_calls[1].name, "list_dir");
        assert_eq!(parsed.tool_calls[1].arguments, r#"{"path":"."}"#);

        // 4. Mistral array of calls
        let mistral_raw = r#"[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Tokyo"}},{"name":"get_time","arguments":{"tz":"JST"}}]"#;
        let parsed = parse_assistant_output(mistral_raw);
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"city":"Tokyo"}"#);
        assert_eq!(parsed.tool_calls[1].name, "get_time");
        assert_eq!(parsed.tool_calls[1].arguments, r#"{"tz":"JST"}"#);

        // 5. Llama-3 python_tag with "parameters"
        let llama_raw = r#"<|python_tag|>{"name": "calc", "parameters": {"expr": "2+2"}}<|eom_id|>"#;
        let parsed = parse_assistant_output(llama_raw);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "calc");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"expr":"2+2"}"#);

        // 6. Fallback fenced ```json block
        let fenced_raw = "Sure, running now:\n```json\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"TODO\"}}\n```";
        let parsed = parse_assistant_output(fenced_raw);
        assert_eq!(parsed.content, "Sure, running now:");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "grep");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"pattern":"TODO"}"#);
    }

    #[test]
    fn test_stop_token_strings_non_empty() {
        for d in [
            ModelDialect::Qwen,
            ModelDialect::DeepSeek,
            ModelDialect::Llama3,
            ModelDialect::Mistral,
            ModelDialect::Helium,
        ] {
            assert!(!stop_token_strings(d).is_empty());
        }
    }

    #[test]
    fn test_bare_json_and_unquoted_keys_tool_call() {
        let raw = r#"{
  "name": "read_file",
  "arguments": {
    "path": "crates/helium-kernels/cpp/helium_cuda.cu",
    "mode": "indentation",
    "offset": 1,
    "limit": 200,
    "indentation": {
      "anchor_line": 1,
      "max_lines": 200,
      include_header: true,
      include_siblings: false,
      max_levels: 1
    }
  }
}"#;
        let out = parse_assistant_output(raw);
        assert!(out.content.is_empty(), "content should be stripped: {:?}", out.content);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "read_file");
        let parsed_args = parse_json(&out.tool_calls[0].arguments).expect("valid repaired JSON");
        assert_eq!(
            parsed_args.get("path").and_then(JsonValue::as_str),
            Some("crates/helium-kernels/cpp/helium_cuda.cu")
        );
        assert_eq!(
            parsed_args
                .get("indentation")
                .and_then(|v| v.get("include_header"))
                .and_then(JsonValue::as_bool),
            Some(true)
        );
    }
}
