//! Zero-dependency HTTP/1.1 client and remote OpenAI-compatible agent loop (`helium agent --server <url>`).
//!
//! Uses `std::net::TcpStream` only — no external crates. Supports `Content-Length`,
//! `Transfer-Encoding: chunked`, real-time Server-Sent Events (`stream: true`),
//! optional `Authorization: Bearer <key>`, parallel read-only tool execution via
//! `std::thread::scope`, persistent JSON session save/resume, interactive diff/command
//! approval, OpenAI `tools` / `tool_calls`, and fallback `<tool_call>` / `<|tool_call|>` XML parsing.

use crate::mcp::{McpManager, McpServerConfig, McpToolDef};
use crate::repl::{
    compact_messages, estimate_messages_chars, UndoStack, DEFAULT_AUTO_COMPACT_CHARS,
    DEFAULT_COMPACT_KEEP_RECENT,
};
use crate::session::{json_escape, json_to_compact_string, AgentMessage, AgentSession, AgentToolCall};
use crate::{
    execute_tool, execute_tool_with_approval, is_readonly_tool, load_skills,
    prompt_terminal_approval, resolve_safe_path, AgentConfig, ApprovalDecision, ApprovalMode,
    ApprovalRequest, ApproveFn, ToolCall,
};
use helium_core::json::{parse_json, JsonValue};
use helium_core::RagIndex;
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::Duration;

/// Configuration for running `helium agent` against a remote OpenAI-compatible HTTP server.
#[derive(Clone, Debug)]
pub struct RemoteAgentConfig {
    /// Base URL or full chat completions endpoint (e.g. `http://127.0.0.1:8080` or `http://127.0.0.1:8080/v1/chat/completions`).
    pub server_url: String,
    /// Model name sent in the `"model"` field of `/v1/chat/completions`.
    pub model: String,
    /// Optional Bearer API key sent in `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Stream tokens in real time via SSE (`"stream": true`). Defaults to `true`.
    pub stream: bool,
    /// Optional JSON file path for saving and resuming conversation history.
    pub session_path: Option<PathBuf>,
    /// Optional stdio MCP servers to connect on startup and expose as OpenAI tools.
    pub mcp_servers: Vec<McpServerConfig>,
    /// Allow the model to invoke the built-in read-only `spawn_subagent` tool.
    /// Defaults to `true` for top-level agents and `false` for child subagents.
    pub allow_subagents: bool,
    /// Character budget threshold for automatic conversation compaction (`0` disables auto-compaction).
    /// Defaults to [`DEFAULT_AUTO_COMPACT_CHARS`] (64,000 chars ≈ 16k tokens).
    pub auto_compact_chars: usize,
    /// Restrict tool definitions and execution to read-only workspace tools (used by child subagents).
    pub readonly_only: bool,
    /// Shared agent loop & workspace configuration.
    pub agent: AgentConfig,
}

impl Default for RemoteAgentConfig {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:8080".to_string(),
            model: "helium-superfluid".to_string(),
            api_key: None,
            stream: true,
            session_path: None,
            mcp_servers: Vec::new(),
            allow_subagents: true,
            auto_compact_chars: DEFAULT_AUTO_COMPACT_CHARS,
            readonly_only: false,
            agent: AgentConfig::default(),
        }
    }
}

/// Reassembled assistant response from an SSE streaming or JSON chat completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseResponse {
    pub content: Option<String>,
    pub tool_calls: Vec<AgentToolCall>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedUrl {
    pub host: String,
    pub port: u16,
    pub path: String,
}

pub(crate) fn parse_chat_url(raw: &str) -> Result<ParsedUrl, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("server URL is empty".into());
    }
    if trimmed.starts_with("https://") {
        return Err(
            "HTTPS is not supported by the zero-dependency std::net client; use an http:// URL"
                .into(),
        );
    }
    let rest = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(format!("invalid server URL '{raw}': missing host"));
    }
    let (host, port) = if let Some(bracket_end) = authority.find(']') {
        // IPv6 literal like [::1]:8080
        let h = &authority[..=bracket_end];
        let after = &authority[bracket_end + 1..];
        let p = if let Some(port_str) = after.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port in URL '{raw}'"))?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let p = port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port '{port_str}' in URL '{raw}'"))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };

    let clean_path = raw_path.trim_end_matches('/');
    let path = match clean_path {
        "" => "/v1/chat/completions".to_string(),
        "/v1" => "/v1/chat/completions".to_string(),
        other => other.to_string(),
    };

    Ok(ParsedUrl { host, port, path })
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder implementing [`Read`].
struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            done: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        while self.remaining == 0 {
            let mut size_line = String::new();
            let n = self.inner.read_line(&mut size_line)?;
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
            if size_hex.is_empty() {
                continue;
            }
            let chunk_len = usize::from_str_radix(size_hex, 16).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid chunked size '{size_hex}'"),
                )
            })?;
            if chunk_len == 0 {
                // Drain optional trailing headers until blank line.
                loop {
                    let mut trailer = String::new();
                    if self.inner.read_line(&mut trailer).unwrap_or(0) == 0
                        || trailer.trim().is_empty()
                    {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
            self.remaining = chunk_len;
        }
        let to_read = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..to_read])?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining -= n;
        if self.remaining == 0 {
            // Consume the trailing CRLF after the chunk payload.
            let mut crlf = String::new();
            let _ = self.inner.read_line(&mut crlf);
        }
        Ok(n)
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut chunked = ChunkedReader::new(reader);
    let mut out = Vec::new();
    chunked
        .read_to_end(&mut out)
        .map_err(|e| format!("failed reading chunked body: {e}"))?;
    Ok(out)
}

struct HttpResponseHead {
    status_code: u16,
    content_length: Option<usize>,
    is_chunked: bool,
    content_type: String,
    addr: String,
    path: String,
}

fn send_http_post(
    server_url: &str,
    api_key: Option<&str>,
    body: &str,
    accept: &str,
) -> Result<(BufReader<TcpStream>, HttpResponseHead), String> {
    let url = parse_chat_url(server_url)?;
    let addr = format!("{}:{}", url.host, url.port);
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let auth_hdr = match api_key {
        Some(k) if !k.is_empty() => format!("Authorization: Bearer {k}\r\n"),
        _ => String::new(),
    };
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: {}\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        url.path,
        url.host,
        url.port,
        accept,
        auth_hdr,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("failed sending HTTP request: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("failed flushing HTTP request: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader
        .read_line(&mut status_line)
        .map_err(|e| format!("failed reading HTTP status line: {e}"))?
        == 0
    {
        return Err("empty HTTP response from server".into());
    }
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {}", status_line.trim()))?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut content_type = String::new();
    loop {
        let mut hdr = String::new();
        let n = reader
            .read_line(&mut hdr)
            .map_err(|e| format!("failed reading HTTP headers: {e}"))?;
        if n == 0 || hdr.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.trim().split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().ok();
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
        }
    }

    Ok((
        reader,
        HttpResponseHead {
            status_code,
            content_length,
            is_chunked,
            content_type,
            addr,
            path: url.path,
        },
    ))
}

fn read_full_body<R: BufRead>(reader: &mut R, head: &HttpResponseHead) -> Result<String, String> {
    let body_bytes = if head.is_chunked {
        read_chunked_body(reader)?
    } else if let Some(len) = head.content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("failed reading HTTP body ({len} bytes): {e}"))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed reading HTTP body to EOF: {e}"))?;
        buf
    };
    Ok(String::from_utf8_lossy(&body_bytes).into_owned())
}

/// Perform a blocking HTTP/1.1 JSON POST request using `std::net::TcpStream`.
pub fn http_post_json(
    server_url: &str,
    api_key: Option<&str>,
    body: &str,
) -> Result<String, String> {
    let (mut reader, head) = send_http_post(server_url, api_key, body, "application/json")?;
    let resp_text = read_full_body(&mut reader, &head)?;
    if !(200..300).contains(&head.status_code) {
        return Err(format!(
            "HTTP {} from {}{}: {resp_text}",
            head.status_code, head.addr, head.path
        ));
    }
    Ok(resp_text)
}

fn consume_sse_stream<R: BufRead>(
    reader: &mut R,
    on_token: &mut dyn FnMut(&str),
) -> Result<SseResponse, String> {
    let mut content_buf = String::new();
    let mut tool_calls_by_idx: BTreeMap<usize, AgentToolCall> = BTreeMap::new();

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading SSE frame: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }
        let Ok(json) = parse_json(payload) else {
            continue;
        };
        let Some(first_choice) = json
            .get("choices")
            .and_then(JsonValue::as_arr)
            .and_then(|arr| arr.first())
        else {
            continue;
        };
        let Some(delta) = first_choice
            .get("delta")
            .or_else(|| first_choice.get("message"))
        else {
            continue;
        };

        if let Some(piece) = delta.get("content").and_then(JsonValue::as_str) {
            if !piece.is_empty() {
                content_buf.push_str(piece);
                on_token(piece);
            }
        }

        if let Some(tcs) = delta.get("tool_calls").and_then(JsonValue::as_arr) {
            for (pos, tc) in tcs.iter().enumerate() {
                let idx = tc
                    .get("index")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(pos);
                let entry = tool_calls_by_idx.entry(idx).or_insert_with(|| AgentToolCall {
                    id: String::new(),
                    name: String::new(),
                    arguments: String::new(),
                });
                if let Some(id) = tc.get("id").and_then(JsonValue::as_str) {
                    if !id.is_empty() && entry.id.is_empty() {
                        entry.id = id.to_string();
                    }
                }
                let f = tc.get("function").unwrap_or(tc);
                if let Some(name) = f.get("name").and_then(JsonValue::as_str) {
                    if !name.is_empty() {
                        if entry.name.is_empty() {
                            entry.name = name.to_string();
                        } else if entry.name != name {
                            entry.name.push_str(name);
                        }
                    }
                }
                if let Some(args) = f.get("arguments").and_then(JsonValue::as_str) {
                    entry.arguments.push_str(args);
                }
            }
        }
    }

    let mut tool_calls: Vec<AgentToolCall> = tool_calls_by_idx
        .into_iter()
        .filter_map(|(idx, mut tc)| {
            if tc.name.is_empty() {
                return None;
            }
            if tc.id.is_empty() {
                tc.id = format!("call_{idx}");
            }
            if tc.arguments.is_empty() {
                tc.arguments = "{}".to_string();
            }
            Some(tc)
        })
        .collect();

    let mut content = if content_buf.is_empty() {
        None
    } else {
        Some(content_buf)
    };

    if tool_calls.is_empty() {
        if let Some(ref text) = content {
            let (vis, xml_calls) = extract_xml_tool_calls(text);
            if !xml_calls.is_empty() {
                content = if vis.is_empty() { None } else { Some(vis) };
                tool_calls = xml_calls;
            }
        }
    }

    Ok(SseResponse {
        content,
        tool_calls,
    })
}

/// Perform an HTTP/1.1 JSON POST expecting Server-Sent Events (`stream: true`), invoking
/// `on_token` for each streamed text delta and reassembling split `delta.tool_calls`.
///
/// Falls back cleanly if the server returns a non-streaming `application/json` response.
pub fn http_post_json_sse(
    server_url: &str,
    api_key: Option<&str>,
    body: &str,
    on_token: &mut dyn FnMut(&str),
) -> Result<SseResponse, String> {
    let (mut reader, head) = send_http_post(
        server_url,
        api_key,
        body,
        "text/event-stream, application/json",
    )?;
    if !(200..300).contains(&head.status_code) {
        let resp_text = read_full_body(&mut reader, &head)?;
        return Err(format!(
            "HTTP {} from {}{}: {resp_text}",
            head.status_code, head.addr, head.path
        ));
    }

    let is_sse = head
        .content_type
        .to_ascii_lowercase()
        .contains("text/event-stream");
    if !is_sse {
        let resp_text = read_full_body(&mut reader, &head)?;
        let (content, tool_calls) = parse_assistant_response(&resp_text)?;
        if let Some(ref text) = content {
            if !text.is_empty() {
                on_token(text);
            }
        }
        return Ok(SseResponse {
            content,
            tool_calls,
        });
    }

    if head.is_chunked {
        let mut chunked_lines = BufReader::new(ChunkedReader::new(reader));
        consume_sse_stream(&mut chunked_lines, on_token)
    } else {
        consume_sse_stream(&mut reader, on_token)
    }
}

/// Build the OpenAI `tools` JSON array describing `helium-agent`'s sandboxed workspace tools.
pub fn openai_tool_definitions(include_rag: bool) -> String {
    openai_tool_definitions_with_mcp(include_rag, &[])
}

/// Build the OpenAI `tools` JSON array including both built-in workspace tools and any
/// discovered MCP server tools (with `spawn_subagent` enabled).
pub fn openai_tool_definitions_with_mcp(include_rag: bool, mcp_tools: &[McpToolDef]) -> String {
    openai_tool_definitions_with_options(include_rag, mcp_tools, true, false)
}

/// Build the OpenAI `tools` JSON array with explicit control over RAG, MCP tools,
/// `spawn_subagent`, and read-only subagent mode.
pub fn openai_tool_definitions_with_options(
    include_rag: bool,
    mcp_tools: &[McpToolDef],
    allow_subagents: bool,
    readonly_only: bool,
) -> String {
    let mut defs: Vec<String> = vec![
        r#"{"type":"function","function":{"name":"read_file","description":"Read a file relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"}},"required":["path"],"additionalProperties":false}}}"#.to_string(),
        r#"{"type":"function","function":{"name":"list_dir","description":"List entries in a directory relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative directory path (default '.')"}},"additionalProperties":false}}}"#.to_string(),
        r#"{"type":"function","function":{"name":"find_files","description":"Recursively list workspace files, optionally filtered by substring.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Optional substring filter"}},"additionalProperties":false}}}"#.to_string(),
        r#"{"type":"function","function":{"name":"grep_search","description":"Search files in the workspace for a literal pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Literal search pattern"},"path":{"type":"string","description":"Optional relative directory to search"}},"required":["pattern"],"additionalProperties":false}}}"#.to_string(),
    ];
    if !readonly_only {
        defs.push(
            r#"{"type":"function","function":{"name":"write_file","description":"Write or overwrite a file relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"},"content":{"type":"string","description":"Full file contents"}},"required":["path","content"],"additionalProperties":false}}}"#.to_string(),
        );
        defs.push(
            r#"{"type":"function","function":{"name":"edit_file","description":"Replace the first occurrence of target text in a file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"},"target":{"type":"string","description":"Exact text to replace"},"replacement":{"type":"string","description":"Replacement text"}},"required":["path","target","replacement"],"additionalProperties":false}}}"#.to_string(),
        );
        defs.push(
            r#"{"type":"function","function":{"name":"run_command","description":"Execute a shell command inside the workspace directory.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to execute"}},"required":["command"],"additionalProperties":false}}}"#.to_string(),
        );
    }
    if include_rag {
        defs.push(
            r#"{"type":"function","function":{"name":"rag_search","description":"Search the configured RAG index for relevant code or documentation.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Search query"}},"required":["pattern"],"additionalProperties":false}}}"#.to_string(),
        );
    }
    if allow_subagents && !readonly_only {
        defs.push(
            r#"{"type":"function","function":{"name":"spawn_subagent","description":"Spawn an isolated read-only child subagent to investigate a focused task in the workspace and return a concise summary.","parameters":{"type":"object","properties":{"task":{"type":"string","description":"Clear research or inspection task for the subagent"},"role":{"type":"string","description":"Optional specialist role label (e.g. 'Codebase Researcher')"}},"required":["task"],"additionalProperties":false}}}"#.to_string(),
        );
    }
    if !readonly_only {
        for tool in mcp_tools {
            defs.push(tool.to_openai_tool_json());
        }
    }
    format!("[{}]", defs.join(","))
}

fn extract_xml_tool_calls(text: &str) -> (String, Vec<AgentToolCall>) {
    let mut calls = Vec::new();
    let mut visible = String::new();
    let mut rest = text;

    while !rest.is_empty() {
        let next_std = rest
            .find("<tool_call>")
            .map(|p| (p, "<tool_call>", "</tool_call>"));
        let next_hsf = rest
            .find("<|tool_call|>")
            .map(|p| (p, "<|tool_call|>", "<|/tool_call|>"));
        let chosen = match (next_std, next_hsf) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some((pos, open_tag, close_tag)) = chosen else {
            visible.push_str(rest);
            break;
        };
        visible.push_str(&rest[..pos]);
        let after = &rest[pos + open_tag.len()..];
        let Some(end) = after.find(close_tag) else {
            visible.push_str(&rest[pos..]);
            break;
        };
        let inner = after[..end].trim();
        if let Ok(v) = parse_json(inner) {
            if let Some(name) = v.get("name").and_then(JsonValue::as_str) {
                let arguments = match v.get("arguments") {
                    Some(JsonValue::Str(s)) => s.clone(),
                    Some(arg_val) => json_to_compact_string(arg_val),
                    None => inner.to_string(),
                };
                calls.push(AgentToolCall {
                    id: format!("call_xml_{}", calls.len()),
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        rest = &after[end + close_tag.len()..];
    }

    if calls.is_empty() {
        // Fallback for models that emit fenced ```json {"name": "...", "arguments": {...}} ``` blocks.
        let mut scan = text;
        let mut stripped = String::new();
        while let Some(fence) = scan.find("```") {
            let after_fence = &scan[fence + 3..];
            let Some(nl) = after_fence.find('\n') else {
                stripped.push_str(scan);
                scan = "";
                break;
            };
            let lang = after_fence[..nl].trim().to_ascii_lowercase();
            let body = &after_fence[nl + 1..];
            let Some(end_fence) = body.find("```") else {
                stripped.push_str(scan);
                scan = "";
                break;
            };
            let inner = body[..end_fence].trim();
            let mut matched = false;
            if lang.is_empty() || lang == "json" {
                if let Ok(v) = parse_json(inner) {
                    if let (Some(name), Some(arg_v)) = (v.get("name").and_then(JsonValue::as_str), v.get("arguments")) {
                        let arguments = match arg_v {
                            JsonValue::Str(s) => s.clone(),
                            other => json_to_compact_string(other),
                        };
                        calls.push(AgentToolCall {
                            id: format!("call_json_{}", calls.len()),
                            name: name.to_string(),
                            arguments,
                        });
                        matched = true;
                    }
                }
            }
            if matched {
                stripped.push_str(&scan[..fence]);
            } else {
                stripped.push_str(&scan[..fence + 3 + nl + 1 + end_fence + 3]);
            }
            scan = &body[end_fence + 3..];
        }
        if !calls.is_empty() {
            stripped.push_str(scan);
            return (stripped.trim().to_string(), calls);
        }
    }

    (visible.trim().to_string(), calls)
}

fn parse_assistant_response(body: &str) -> Result<(Option<String>, Vec<AgentToolCall>), String> {
    let json = parse_json(body).map_err(|e| format!("invalid JSON response from server: {e}"))?;
    let choices = json
        .get("choices")
        .and_then(JsonValue::as_arr)
        .ok_or("server response missing 'choices' array")?;
    let first = choices.first().ok_or("server response has empty 'choices'")?;
    let msg = first
        .get("message")
        .ok_or("server response choice missing 'message'")?;

    let content = msg
        .get("content")
        .and_then(JsonValue::as_str)
        .map(|s| s.to_string());

    let mut calls = Vec::new();
    if let Some(tcs) = msg.get("tool_calls").and_then(JsonValue::as_arr) {
        for (idx, tc) in tcs.iter().enumerate() {
            if let Ok(parsed_tc) = AgentToolCall::from_json(tc, idx) {
                calls.push(parsed_tc);
            }
        }
    }

    if calls.is_empty() {
        if let Some(ref text) = content {
            let (vis, xml_calls) = extract_xml_tool_calls(text);
            if !xml_calls.is_empty() {
                let clean_content = if vis.is_empty() { None } else { Some(vis) };
                return Ok((clean_content, xml_calls));
            }
        }
    }

    Ok((content, calls))
}

fn remote_call_to_tool_call(rc: &AgentToolCall) -> ToolCall {
    let parsed = parse_json(&rc.arguments).ok();
    // Handle both flat {"path":"..."} and nested {"name":"...","arguments":{"path":"..."}}
    let args_obj = parsed.as_ref().and_then(|v| {
        v.get("arguments")
            .filter(|a| a.as_obj().is_some())
            .or(Some(v))
    });

    let get_str = |key: &str| -> Option<String> {
        args_obj
            .and_then(|o| o.get(key))
            .and_then(JsonValue::as_str)
            .map(|s| s.to_string())
    };

    ToolCall {
        name: rc.name.clone(),
        path: get_str("path"),
        content: get_str("content"),
        target: get_str("target"),
        replacement: get_str("replacement"),
        pattern: get_str("pattern"),
        command: get_str("command"),
    }
}

fn execute_spawn_subagent(cfg: &RemoteAgentConfig, rc: &AgentToolCall) -> String {
    if !cfg.allow_subagents || cfg.readonly_only {
        return "error: nested spawn_subagent is disabled".to_string();
    }
    let parsed = parse_json(&rc.arguments).ok();
    let args_obj = parsed.as_ref().and_then(|v| {
        v.get("arguments")
            .filter(|a| a.as_obj().is_some())
            .or(Some(v))
    });
    let get_str = |key: &str| -> Option<String> {
        args_obj
            .and_then(|o| o.get(key))
            .and_then(JsonValue::as_str)
            .map(|s| s.to_string())
    };

    let Some(task) = get_str("task").filter(|t| !t.trim().is_empty()) else {
        return "error: missing 'task' argument for spawn_subagent".to_string();
    };
    let role = get_str("role");

    let mut child_agent = cfg.agent.clone();
    child_agent.max_turns = cfg.agent.max_turns.clamp(1, 6);
    child_agent.approval_mode = ApprovalMode::AutoApprove;
    child_agent.mcp_servers.clear();

    let child_cfg = RemoteAgentConfig {
        server_url: cfg.server_url.clone(),
        model: cfg.model.clone(),
        api_key: cfg.api_key.clone(),
        stream: false,
        session_path: None,
        mcp_servers: Vec::new(),
        allow_subagents: false,
        auto_compact_chars: cfg.auto_compact_chars,
        readonly_only: true,
        agent: child_agent,
    };

    let child_prompt = match role {
        Some(ref r) if !r.trim().is_empty() => format!(
            "[Subagent Role: {}]\n{}\n\nInspect the workspace using read-only tools and return a concise summary.",
            r.trim(),
            task
        ),
        _ => format!(
            "{task}\n\nInspect the workspace using read-only tools and return a concise summary."
        ),
    };

    let mut deny_approver = |_: &ApprovalRequest| ApprovalDecision::Deny;
    match run_agent_remote_with_hooks(&child_prompt, &child_cfg, &mut |_| {}, &mut deny_approver) {
        Ok(summary) if !summary.trim().is_empty() => summary,
        Ok(_) => "(subagent completed with empty summary)".to_string(),
        Err(err) => format!("error: subagent failed: {err}"),
    }
}

fn execute_readonly_call(
    cfg: &RemoteAgentConfig,
    rc: &AgentToolCall,
    parsed: &ToolCall,
    rag: Option<&RagIndex>,
) -> String {
    if rc.name == "spawn_subagent" {
        execute_spawn_subagent(cfg, rc)
    } else {
        execute_tool(&cfg.agent.workspace, parsed, rag, cfg.agent.rag_top_k)
    }
}

/// Execute a batch of tool calls from one assistant turn.
///
/// Consecutive built-in read-only tools (`read_file`, `list_dir`, `list_files`, `find_files`,
/// `grep_search`, `rag_search`, `spawn_subagent`) run concurrently via `std::thread::scope`,
/// while mutating tools (`write_file`, `edit_file`, `run_command`) and external MCP tools run
/// serially with interactive approval when [`ApprovalMode::Prompt`] is active.
/// Returned results always match the exact original `tool_calls` order.
fn execute_tool_batch(
    cfg: &RemoteAgentConfig,
    tool_calls: &[AgentToolCall],
    rag: Option<&RagIndex>,
    mcp: &mut McpManager,
    approval_mode: &mut ApprovalMode,
    approver: &mut ApproveFn<'_>,
    mut undo_stack: Option<&mut UndoStack>,
) -> Vec<String> {
    let workspace = cfg.agent.workspace.as_path();
    let rag_top_k = cfg.agent.rag_top_k;
    let parsed_calls: Vec<ToolCall> = tool_calls.iter().map(remote_call_to_tool_call).collect();
    let mut results = Vec::with_capacity(tool_calls.len());
    let mut i = 0;

    while i < tool_calls.len() {
        if !cfg.readonly_only && mcp.has_tool(&tool_calls[i].name) {
            let rc = &tool_calls[i];
            if *approval_mode == ApprovalMode::Prompt {
                let req = ApprovalRequest {
                    tool_name: rc.name.clone(),
                    summary: format!("MCP tool {}: {}", rc.name, rc.arguments),
                    preview: format!("{}({})", rc.name, rc.arguments),
                };
                match approver(&req) {
                    ApprovalDecision::Approve => {}
                    ApprovalDecision::ApproveAll => {
                        *approval_mode = ApprovalMode::AutoApprove;
                    }
                    ApprovalDecision::Deny => {
                        results.push(format!("denied by user: {}", req.summary));
                        i += 1;
                        continue;
                    }
                }
            }
            let res = match mcp.call_tool(&rc.name, &rc.arguments) {
                Ok(out) => out,
                Err(err) => format!("error: {err}"),
            };
            results.push(res);
            i += 1;
        } else if is_readonly_tool(&parsed_calls[i].name) {
            let start = i;
            while i < tool_calls.len()
                && (cfg.readonly_only || !mcp.has_tool(&tool_calls[i].name))
                && is_readonly_tool(&parsed_calls[i].name)
            {
                i += 1;
            }
            let batch_len = i - start;
            if batch_len == 1 {
                let res = execute_readonly_call(cfg, &tool_calls[start], &parsed_calls[start], rag);
                results.push(res);
            } else {
                let batch_results: Vec<String> = std::thread::scope(|s| {
                    let handles: Vec<_> = tool_calls[start..i]
                        .iter()
                        .zip(parsed_calls[start..i].iter())
                        .map(|(rc, call)| {
                            s.spawn(move || execute_readonly_call(cfg, rc, call, rag))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| "error: tool worker thread panicked".into())
                        })
                        .collect()
                });
                results.extend(batch_results);
            }
        } else if cfg.readonly_only {
            results.push(format!(
                "error: tool '{}' is disabled in read-only subagent mode",
                parsed_calls[i].name
            ));
            i += 1;
        } else {
            let mut recorded_undo = false;
            if matches!(parsed_calls[i].name.as_str(), "write_file" | "edit_file") {
                if let (Some(stack), Some(rel)) = (undo_stack.as_deref_mut(), &parsed_calls[i].path)
                {
                    if let Ok(resolved) = resolve_safe_path(workspace, rel) {
                        stack.record_before_write(&resolved);
                        recorded_undo = true;
                    }
                }
            }
            let res = execute_tool_with_approval(
                workspace,
                &parsed_calls[i],
                rag,
                rag_top_k,
                approval_mode,
                approver,
            );
            if recorded_undo && !res.starts_with("ok:") {
                if let Some(stack) = undo_stack.as_deref_mut() {
                    stack.discard_last();
                }
            }
            results.push(res);
            i += 1;
        }
    }

    results
}

/// Run the multi-turn ReAct tool-calling loop for a single user turn on an existing [`AgentSession`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_remote_session_turn(
    cfg: &RemoteAgentConfig,
    session: &mut AgentSession,
    rag: Option<&RagIndex>,
    mcp: &mut McpManager,
    approval_mode: &mut ApprovalMode,
    approver: &mut ApproveFn<'_>,
    mut undo_stack: Option<&mut UndoStack>,
    on_token: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let tools_json = openai_tool_definitions_with_options(
        rag.is_some(),
        mcp.all_tools(),
        cfg.allow_subagents,
        cfg.readonly_only,
    );
    let mut final_output = String::new();

    for _turn in 0..cfg.agent.max_turns {
        if cfg.auto_compact_chars > 0
            && estimate_messages_chars(&session.messages) > cfg.auto_compact_chars
        {
            compact_messages(&mut session.messages, DEFAULT_COMPACT_KEEP_RECENT);
        }

        let msgs_json: Vec<String> = session.messages.iter().map(AgentMessage::to_json).collect();
        let req_body = format!(
            "{{\"model\":\"{}\",\"messages\":[{}],\"tools\":{},\"max_tokens\":{},\"temperature\":{},\"top_p\":{},\"stream\":{}}}",
            json_escape(&cfg.model),
            msgs_json.join(","),
            tools_json,
            cfg.agent.max_new_tokens,
            cfg.agent.sampler.temperature,
            cfg.agent.sampler.top_p,
            if cfg.stream { "true" } else { "false" },
        );

        let (content, tool_calls) = if cfg.stream {
            let mut turn_streamed = false;
            let resp = http_post_json_sse(
                &cfg.server_url,
                cfg.api_key.as_deref(),
                &req_body,
                &mut |piece| {
                    turn_streamed = true;
                    on_token(piece);
                },
            )?;
            if turn_streamed && !resp.tool_calls.is_empty() {
                on_token("\n");
            }
            (resp.content, resp.tool_calls)
        } else {
            let resp_body = http_post_json(&cfg.server_url, cfg.api_key.as_deref(), &req_body)?;
            let (content, tool_calls) = parse_assistant_response(&resp_body)?;
            if let Some(ref text) = content {
                if !text.is_empty() {
                    on_token(text);
                    if !tool_calls.is_empty() {
                        on_token("\n");
                    }
                }
            }
            (content, tool_calls)
        };

        if tool_calls.is_empty() {
            final_output = content.clone().unwrap_or_default();
            session.messages.push(AgentMessage {
                role: "assistant".to_string(),
                content,
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
            if let Some(ref path) = cfg.session_path {
                session.save(path)?;
            }
            break;
        }

        session.messages.push(AgentMessage {
            role: "assistant".to_string(),
            content,
            tool_call_id: None,
            tool_calls: tool_calls.clone(),
        });

        for rc in &tool_calls {
            println!("[tool_call] {}({})", rc.name, rc.arguments);
        }
        let _ = io::stdout().flush();

        let results = execute_tool_batch(
            cfg,
            &tool_calls,
            rag,
            mcp,
            approval_mode,
            approver,
            undo_stack.as_deref_mut(),
        );

        for (rc, result) in tool_calls.iter().zip(results.into_iter()) {
            println!("[tool_result] {result}");
            let _ = io::stdout().flush();
            session.messages.push(AgentMessage {
                role: "tool".to_string(),
                content: Some(result),
                tool_call_id: Some(rc.id.clone()),
                tool_calls: Vec::new(),
            });
        }

        if let Some(ref path) = cfg.session_path {
            session.save(path)?;
        }
    }

    Ok(final_output)
}

/// Run the autonomous multi-turn coding agent against a remote OpenAI-compatible HTTP server,
/// streaming tokens to stdout and prompting on stdin when [`ApprovalMode::Prompt`] is active.
pub fn run_agent_remote(user_prompt: &str, cfg: &RemoteAgentConfig) -> Result<String, String> {
    let mut printed_any = false;
    let mut on_token = |piece: &str| {
        print!("{piece}");
        let _ = io::stdout().flush();
        printed_any = true;
    };
    let mut approver = prompt_terminal_approval;
    let res = run_agent_remote_with_hooks(user_prompt, cfg, &mut on_token, &mut approver);
    if printed_any {
        println!();
    }
    res
}

/// Run the remote agent loop with injectable streaming token and approval callbacks.
pub fn run_agent_remote_with_hooks(
    user_prompt: &str,
    cfg: &RemoteAgentConfig,
    on_token: &mut dyn FnMut(&str),
    approver: &mut ApproveFn<'_>,
) -> Result<String, String> {
    let skills_ctx = load_skills(cfg.agent.skills_dir.as_deref());
    let rag = match &cfg.agent.rag_index {
        Some(p) => Some(RagIndex::load(p)?),
        None => None,
    };
    let rag_ctx = rag
        .as_ref()
        .map(|idx| idx.format_context(user_prompt, cfg.agent.rag_top_k, 1400))
        .unwrap_or_default();

    let mut mcp_configs = if cfg.readonly_only {
        Vec::new()
    } else {
        let mut cfgs = cfg.mcp_servers.clone();
        cfgs.extend(cfg.agent.mcp_servers.iter().cloned());
        cfgs
    };
    let mut mcp = if mcp_configs.is_empty() {
        McpManager::empty()
    } else {
        McpManager::connect_all(&mcp_configs)?
    };
    mcp_configs.clear();

    let system_prompt = if cfg.readonly_only {
        format!(
            "You are a focused read-only research subagent for Helium Superfluid. Use the provided read-only tools to inspect the workspace and return a concise summary.{skills_ctx}{rag_ctx}"
        )
    } else {
        format!(
            "You are Helium Superfluid, an autonomous coding AI. Use the provided tools to inspect, edit, and verify files in the workspace before answering.{skills_ctx}{rag_ctx}"
        )
    };
    let ws_display = cfg.agent.workspace.display().to_string();

    let mut session = match &cfg.session_path {
        Some(path) if path.exists() => {
            let mut loaded = AgentSession::load(path)?;
            loaded.model = cfg.model.clone();
            loaded.server = cfg.server_url.clone();
            loaded.workspace = ws_display;
            loaded.messages.push(AgentMessage {
                role: "user".to_string(),
                content: Some(user_prompt.to_string()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
            loaded
        }
        _ => {
            let mut fresh = AgentSession::new(&cfg.model, &cfg.server_url, ws_display);
            fresh.messages = vec![
                AgentMessage {
                    role: "system".to_string(),
                    content: Some(system_prompt),
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                },
                AgentMessage {
                    role: "user".to_string(),
                    content: Some(user_prompt.to_string()),
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                },
            ];
            fresh
        }
    };

    let mut approval_mode = cfg.agent.approval_mode;
    run_remote_session_turn(
        cfg,
        &mut session,
        rag.as_ref(),
        &mut mcp,
        &mut approval_mode,
        approver,
        None,
        on_token,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{preview_edit_diff, ApprovalDecision, ApprovalRequest};
    use std::fs;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "helium_agent_remote_test_{}_{}",
                std::process::id(),
                name
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn read_mock_http_request(stream: &TcpStream) -> (String, String) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        reader.read_line(&mut req_line).unwrap();
        let mut content_len = 0usize;
        let mut auth_header = String::new();
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).unwrap() == 0 || h.trim().is_empty() {
                break;
            }
            if let Some((k, v)) = h.trim().split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                } else if k.eq_ignore_ascii_case("authorization") {
                    auth_header = v.trim().to_string();
                }
            }
        }
        let mut body = vec![0u8; content_len];
        reader.read_exact(&mut body).unwrap();
        (auth_header, String::from_utf8_lossy(&body).into_owned())
    }

    fn write_chunk(stream: &mut TcpStream, payload: &str) {
        let header = format!("{:x}\r\n", payload.len());
        stream.write_all(header.as_bytes()).unwrap();
        stream.write_all(payload.as_bytes()).unwrap();
        stream.write_all(b"\r\n").unwrap();
        stream.flush().unwrap();
    }

    #[test]
    fn test_parse_chat_url_variants() {
        let u1 = parse_chat_url("http://127.0.0.1:8080").unwrap();
        assert_eq!(u1.host, "127.0.0.1");
        assert_eq!(u1.port, 8080);
        assert_eq!(u1.path, "/v1/chat/completions");

        let u2 = parse_chat_url("http://localhost:9000/v1").unwrap();
        assert_eq!(u2.host, "localhost");
        assert_eq!(u2.port, 9000);
        assert_eq!(u2.path, "/v1/chat/completions");

        let u3 = parse_chat_url("http://127.0.0.1:8080/v1/chat/completions").unwrap();
        assert_eq!(u3.path, "/v1/chat/completions");

        let u4 = parse_chat_url("127.0.0.1:1234").unwrap();
        assert_eq!(u4.host, "127.0.0.1");
        assert_eq!(u4.port, 1234);

        assert!(parse_chat_url("https://api.example.com/v1").is_err());
    }

    #[test]
    fn test_remote_agent_tool_call_roundtrip_and_chunked_transfer() {
        let ws = TempDirGuard::new("roundtrip");
        fs::write(ws.0.join("hello.txt"), "superfluid_secret_42").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let req = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(req);

                if turn == 0 {
                    // Turn 1: return OpenAI structured tool_calls response with Content-Length
                    let resp_body = r#"{"id":"chatcmpl-1","object":"chat.completion","model":"mock-moe","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_read_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"hello.txt\"}"}}]},"finish_reason":"tool_calls"}]}"#;
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    stream.write_all(http.as_bytes()).unwrap();
                } else {
                    // Turn 2: return final assistant message using Transfer-Encoding: chunked
                    let resp_body = r#"{"id":"chatcmpl-2","object":"chat.completion","model":"mock-moe","choices":[{"index":0,"message":{"role":"assistant","content":"The file contains superfluid_secret_42."},"finish_reason":"stop"}]}"#;
                    let mid = resp_body.len() / 2;
                    let p1 = &resp_body[..mid];
                    let p2 = &resp_body[mid..];
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                        p1.len(),
                        p1,
                        p2.len(),
                        p2
                    );
                    stream.write_all(http.as_bytes()).unwrap();
                }
                stream.flush().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-moe".to_string(),
            api_key: Some("test-secret-key".to_string()),
            stream: false,
            session_path: None,
            mcp_servers: Vec::new(),
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let result = run_agent_remote("Read hello.txt and report its contents.", &cfg)
            .expect("remote agent roundtrip failed");
        server.join().expect("mock server thread panicked");

        assert_eq!(result, "The file contains superfluid_secret_42.");

        let reqs = captured_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        // Verify Authorization header and OpenAI tools schema on turn 1
        assert_eq!(reqs[0].0, "Bearer test-secret-key");
        let req0 = parse_json(&reqs[0].1).unwrap();
        assert_eq!(req0.get("model").and_then(JsonValue::as_str), Some("mock-moe"));
        assert!(req0.get("tools").and_then(JsonValue::as_arr).unwrap().len() >= 7);

        // Verify turn 2 includes role: "tool" with tool_call_id and file content
        let req1 = parse_json(&reqs[1].1).unwrap();
        let msgs1 = req1.get("messages").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(msgs1.len(), 4);
        assert_eq!(
            msgs1[2].get("role").and_then(JsonValue::as_str),
            Some("assistant")
        );
        assert_eq!(msgs1[3].get("role").and_then(JsonValue::as_str), Some("tool"));
        assert_eq!(
            msgs1[3].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_read_1")
        );
        assert_eq!(
            msgs1[3].get("content").and_then(JsonValue::as_str),
            Some("superfluid_secret_42")
        );
    }

    #[test]
    fn test_sse_streaming_deltas_and_split_tool_calls() {
        let ws = TempDirGuard::new("sse_streaming");
        fs::write(ws.0.join("note.txt"), "helium_sse_ok").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let (_, body) = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(body);

                let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                stream.write_all(headers.as_bytes()).unwrap();
                stream.flush().unwrap();

                if turn == 0 {
                    // Stream both text deltas AND split tool_calls argument fragments across chunks
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Checking \"}}]}\n\n",
                    );
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"content\":\"note.txt...\"}}]}\n\n",
                    );
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_sse_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n",
                    );
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"note.txt\\\"}\"}}]}}]}\n\n",
                    );
                    write_chunk(&mut stream, "data: [DONE]\n\n");
                } else {
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Found \"}}]}\n\n",
                    );
                    write_chunk(
                        &mut stream,
                        "data: {\"choices\":[{\"delta\":{\"content\":\"helium_sse_ok!\"}}]}\n\n",
                    );
                    write_chunk(&mut stream, "data: [DONE]\n\n");
                }
                stream.write_all(b"0\r\n\r\n").unwrap();
                stream.flush().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-sse".to_string(),
            stream: true,
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut tokens: Vec<String> = Vec::new();
        let mut auto_approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let result = run_agent_remote_with_hooks(
            "Inspect note.txt",
            &cfg,
            &mut |tok| tokens.push(tok.to_string()),
            &mut auto_approver,
        )
        .expect("SSE roundtrip failed");
        server.join().expect("server thread panicked");

        assert_eq!(result, "Found helium_sse_ok!");
        assert_eq!(
            tokens,
            vec!["Checking ", "note.txt...", "\n", "Found ", "helium_sse_ok!"]
        );

        let reqs = captured_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let req0 = parse_json(&reqs[0]).unwrap();
        assert_eq!(req0.get("stream").and_then(JsonValue::as_bool), Some(true));
        let req1 = parse_json(&reqs[1]).unwrap();
        let msgs1 = req1.get("messages").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(
            msgs1[3].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_sse_1")
        );
        assert_eq!(
            msgs1[3].get("content").and_then(JsonValue::as_str),
            Some("helium_sse_ok")
        );
    }

    #[test]
    fn test_parallel_readonly_tool_execution_preserves_order() {
        let ws = TempDirGuard::new("parallel_tools");
        fs::write(ws.0.join("alpha.txt"), "CONTENT_ALPHA").unwrap();
        fs::write(ws.0.join("beta.txt"), "CONTENT_BETA_NEEDLE").unwrap();
        fs::write(ws.0.join("gamma.txt"), "CONTENT_GAMMA").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let (_, body) = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(body);

                let resp_body = if turn == 0 {
                    r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_p0","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"alpha.txt\"}"}},{"id":"call_p1","type":"function","function":{"name":"grep_search","arguments":"{\"pattern\":\"NEEDLE\"}"}},{"id":"call_p2","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"gamma.txt\"}"}}]}}]}"#
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"All 3 read in order."}}]}"#
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                stream.write_all(http.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-parallel".to_string(),
            stream: true, // Also exercises clean fallback on application/json
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut tokens = String::new();
        let mut approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let out = run_agent_remote_with_hooks(
            "Read 3 things",
            &cfg,
            &mut |t| tokens.push_str(t),
            &mut approver,
        )
        .expect("parallel tool run failed");
        server.join().unwrap();

        assert_eq!(out, "All 3 read in order.");
        assert_eq!(tokens, "All 3 read in order.");

        let reqs = captured_reqs.lock().unwrap();
        let req1 = parse_json(&reqs[1]).unwrap();
        let msgs = req1.get("messages").and_then(JsonValue::as_arr).unwrap();
        // system(0), user(1), assistant(2), tool(3), tool(4), tool(5)
        assert_eq!(msgs.len(), 6);
        assert_eq!(
            msgs[3].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_p0")
        );
        assert_eq!(
            msgs[3].get("content").and_then(JsonValue::as_str),
            Some("CONTENT_ALPHA")
        );
        assert_eq!(
            msgs[4].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_p1")
        );
        assert!(msgs[4]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("beta.txt:1: CONTENT_BETA_NEEDLE"));
        assert_eq!(
            msgs[5].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_p2")
        );
        assert_eq!(
            msgs[5].get("content").and_then(JsonValue::as_str),
            Some("CONTENT_GAMMA")
        );
    }

    #[test]
    fn test_session_save_and_resume_across_invocations() {
        let ws = TempDirGuard::new("session_resume");
        let session_file = ws.0.join("sessions/chat.json");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let (_, body) = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(body);

                let resp_body = if turn == 0 {
                    r#"{"choices":[{"message":{"role":"assistant","content":"First answer saved."}}]}"#
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"Resumed answer!"}}]}"#
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                stream.write_all(http.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-session".to_string(),
            stream: false,
            session_path: Some(session_file.clone()),
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let out1 = run_agent_remote_with_hooks("Turn one prompt", &cfg, &mut |_| {}, &mut approver)
            .expect("first run failed");
        assert_eq!(out1, "First answer saved.");
        assert!(session_file.exists());

        let out2 = run_agent_remote_with_hooks("Turn two prompt", &cfg, &mut |_| {}, &mut approver)
            .expect("second run failed");
        assert_eq!(out2, "Resumed answer!");
        server.join().unwrap();

        // Second request must include the full prior conversation history (system, user1, assistant1, user2)
        let reqs = captured_reqs.lock().unwrap();
        let req2 = parse_json(&reqs[1]).unwrap();
        let msgs2 = req2.get("messages").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(msgs2.len(), 4);
        assert_eq!(
            msgs2[1].get("content").and_then(JsonValue::as_str),
            Some("Turn one prompt")
        );
        assert_eq!(
            msgs2[2].get("content").and_then(JsonValue::as_str),
            Some("First answer saved.")
        );
        assert_eq!(
            msgs2[3].get("content").and_then(JsonValue::as_str),
            Some("Turn two prompt")
        );

        let saved = AgentSession::load(&session_file).unwrap();
        assert_eq!(saved.messages.len(), 5);
        assert_eq!(saved.messages[4].content.as_deref(), Some("Resumed answer!"));
    }

    #[test]
    fn test_approval_mode_prompt_deny_and_approve_with_diff() {
        let ws = TempDirGuard::new("approval_mode");
        fs::write(ws.0.join("code.rs"), "fn main() {\n    let x = 1;\n}\n").unwrap();

        // Verify preview_edit_diff directly
        let diff = preview_edit_diff("a\nb\nc\n", "a\nB\nc\n", "test.txt");
        assert!(diff.contains("--- a/test.txt"));
        assert!(diff.contains("+++ b/test.txt"));
        assert!(diff.contains("-b"));
        assert!(diff.contains("+B"));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let (_, body) = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(body);

                let resp_body = if turn == 0 {
                    // Ask to write_file (denied), run_command (denied), and edit_file (approved)
                    r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_w","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"blocked.txt\",\"content\":\"should not exist\"}"}},{"id":"call_cmd","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"touch should_not_exist.flag\"}"}},{"id":"call_e","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"code.rs\",\"target\":\"let x = 1;\",\"replacement\":\"let x = 42;\"}"}}]}}]}"#
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"Done respecting approvals."}}]}"#
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                stream.write_all(http.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-approve".to_string(),
            stream: false,
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                approval_mode: ApprovalMode::Prompt,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut seen_requests: Vec<ApprovalRequest> = Vec::new();
        let mut approver = |req: &ApprovalRequest| {
            seen_requests.push(req.clone());
            match req.tool_name.as_str() {
                "write_file" | "run_command" => ApprovalDecision::Deny,
                "edit_file" => ApprovalDecision::Approve,
                _ => ApprovalDecision::Deny,
            }
        };

        let out = run_agent_remote_with_hooks(
            "Make changes",
            &cfg,
            &mut |_| {},
            &mut approver,
        )
        .expect("approval run failed");
        server.join().unwrap();

        assert_eq!(out, "Done respecting approvals.");
        // Denied write_file & run_command must NOT touch disk
        assert!(!ws.0.join("blocked.txt").exists());
        assert!(!ws.0.join("should_not_exist.flag").exists());
        // Approved edit_file MUST have written cleanly
        assert_eq!(
            fs::read_to_string(ws.0.join("code.rs")).unwrap(),
            "fn main() {\n    let x = 42;\n}\n"
        );

        // Verify approval previews
        assert_eq!(seen_requests.len(), 3);
        assert!(seen_requests[0].preview.contains("+should not exist"));
        assert_eq!(seen_requests[1].preview, "$ touch should_not_exist.flag");
        assert!(seen_requests[2].preview.contains("-    let x = 1;"));
        assert!(seen_requests[2].preview.contains("+    let x = 42;"));

        // Verify denied tool results sent back to model
        let reqs = captured_reqs.lock().unwrap();
        let req1 = parse_json(&reqs[1]).unwrap();
        let msgs = req1.get("messages").and_then(JsonValue::as_arr).unwrap();
        assert!(msgs[3]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("denied by user"));
        assert!(msgs[4]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("denied by user"));
        assert_eq!(
            msgs[5].get("content").and_then(JsonValue::as_str),
            Some("ok: edited code.rs")
        );
    }

    #[test]
    fn test_xml_tool_call_fallback_parsing() {
        let resp = r#"{"choices":[{"message":{"role":"assistant","content":"Checking.\n<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}</tool_call>"}}]}"#;
        let (content, calls) = parse_assistant_response(resp).unwrap();
        assert_eq!(content.as_deref(), Some("Checking."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_dir");
        assert_eq!(calls[0].arguments, r#"{"path":"."}"#);
    }

    #[test]
    fn test_remote_agent_e2e_with_stdio_mcp_server_and_approval() {
        let ws = TempDirGuard::new("mcp_e2e");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        let server = std::thread::spawn(move || {
            for turn in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let (_, body) = read_mock_http_request(&stream);
                reqs_clone.lock().unwrap().push(body);

                let resp_body = if turn == 0 {
                    // Turn 1: invoke both an approved MCP tool and a denied MCP tool
                    r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_mcp_1","type":"function","function":{"name":"mcp__demo__echo_tag","arguments":"{\"text\":\"superfluid_mcp\"}"}},{"id":"call_mcp_2","type":"function","function":{"name":"mcp__demo__fail_tool","arguments":"{}"}}]}}]}"#
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"MCP returned MCP_TAG[superfluid_mcp] and fail_tool was denied."}}]}"#
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                stream.write_all(http.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let mcp_cfg = crate::mcp::tests::mock_mcp_server_config("demo");
        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-mcp-model".to_string(),
            stream: false,
            mcp_servers: vec![mcp_cfg],
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                approval_mode: ApprovalMode::Prompt,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut seen_approvals: Vec<String> = Vec::new();
        let mut approver = |req: &ApprovalRequest| {
            seen_approvals.push(req.tool_name.clone());
            if req.tool_name == "mcp__demo__echo_tag" {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::Deny
            }
        };

        let out = run_agent_remote_with_hooks(
            "Call the MCP echo tool.",
            &cfg,
            &mut |_| {},
            &mut approver,
        )
        .expect("MCP E2E run failed");
        server.join().unwrap();

        assert_eq!(
            out,
            "MCP returned MCP_TAG[superfluid_mcp] and fail_tool was denied."
        );
        assert_eq!(
            seen_approvals,
            vec!["mcp__demo__echo_tag", "mcp__demo__fail_tool"]
        );

        let reqs = captured_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 2);

        // Turn 1 request must include the MCP tool schemas alongside built-in tools
        let req0 = parse_json(&reqs[0]).unwrap();
        let tools = req0.get("tools").and_then(JsonValue::as_arr).unwrap();
        let tool_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t.get("function")?.get("name")?.as_str())
            .collect();
        assert!(tool_names.contains(&"read_file"));
        assert!(tool_names.contains(&"mcp__demo__echo_tag"));
        assert!(tool_names.contains(&"mcp__demo__fail_tool"));

        // Turn 2 request must include the MCP tool output and denial as role: "tool"
        let req1 = parse_json(&reqs[1]).unwrap();
        let msgs = req1.get("messages").and_then(JsonValue::as_arr).unwrap();
        // system(0), user(1), assistant(2), tool(3), tool(4)
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[3].get("role").and_then(JsonValue::as_str), Some("tool"));
        assert_eq!(
            msgs[3].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_mcp_1")
        );
        assert_eq!(
            msgs[3].get("content").and_then(JsonValue::as_str),
            Some("MCP_TAG[superfluid_mcp]")
        );
        assert_eq!(msgs[4].get("role").and_then(JsonValue::as_str), Some("tool"));
        assert_eq!(
            msgs[4].get("tool_call_id").and_then(JsonValue::as_str),
            Some("call_mcp_2")
        );
        assert!(msgs[4]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("denied by user"));
    }

    #[test]
    fn test_spawn_subagent_parallel_readonly_e2e() {
        let ws = TempDirGuard::new("spawn_subagent_parallel");
        fs::write(ws.0.join("alpha.rs"), "pub const ALPHA: u32 = 111;").unwrap();
        fs::write(ws.0.join("beta.rs"), "pub const BETA: u32 = 222;").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        // Expect 6 total HTTP requests:
        // - Parent turn 0 -> invokes 2 parallel spawn_subagent calls
        // - Child A turn 0 -> read_file("alpha.rs"), Child A turn 1 -> summary
        // - Child B turn 0 -> read_file("beta.rs"), Child B turn 1 -> summary
        // - Parent turn 1 -> final synthesized answer
        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            for _ in 0..6 {
                let (mut stream, _) = listener.accept().expect("accept");
                let reqs_ref = Arc::clone(&reqs_clone);
                handlers.push(std::thread::spawn(move || {
                    let (_, body) = read_mock_http_request(&stream);
                    reqs_ref.lock().unwrap().push(body.clone());

                    let req = parse_json(&body).unwrap();
                    let msgs = req.get("messages").and_then(JsonValue::as_arr).unwrap();
                    let user_text = msgs
                        .get(1)
                        .and_then(|m| m.get("content"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let has_tool_result = msgs
                        .iter()
                        .any(|m| m.get("role").and_then(JsonValue::as_str) == Some("tool"));

                    let resp_body = if user_text.contains("Investigate alpha.rs") {
                        if !has_tool_result {
                            r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c_alpha","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"alpha.rs\"}"}}]}}]}"#
                        } else {
                            r#"{"choices":[{"message":{"role":"assistant","content":"Summary A: ALPHA=111"}}]}"#
                        }
                    } else if user_text.contains("Investigate beta.rs") {
                        if !has_tool_result {
                            r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c_beta","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"beta.rs\"}"}}]}}]}"#
                        } else {
                            r#"{"choices":[{"message":{"role":"assistant","content":"Summary B: BETA=222"}}]}"#
                        }
                    } else if !has_tool_result {
                        // Parent turn 0: invoke 2 parallel spawn_subagent calls
                        r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"sub_1","type":"function","function":{"name":"spawn_subagent","arguments":"{\"task\":\"Investigate alpha.rs\",\"role\":\"Alpha Researcher\"}"}},{"id":"sub_2","type":"function","function":{"name":"spawn_subagent","arguments":"{\"task\":\"Investigate beta.rs\",\"role\":\"Beta Researcher\"}"}}]}}]}"#
                    } else {
                        r#"{"choices":[{"message":{"role":"assistant","content":"Combined findings: ALPHA=111 and BETA=222."}}]}"#
                    };

                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    stream.write_all(http.as_bytes()).unwrap();
                    stream.flush().unwrap();
                }));
            }
            for h in handlers {
                h.join().unwrap();
            }
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-subagent".to_string(),
            stream: false,
            allow_subagents: true,
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let out = run_agent_remote_with_hooks(
            "Analyze alpha.rs and beta.rs using subagents.",
            &cfg,
            &mut |_| {},
            &mut approver,
        )
        .expect("spawn_subagent E2E failed");
        server.join().unwrap();

        assert_eq!(out, "Combined findings: ALPHA=111 and BETA=222.");

        let reqs = captured_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 6);

        // Verify child requests only received read-only tools (no write_file/edit_file/run_command/spawn_subagent)
        let mut child_req_count = 0usize;
        let mut saw_parent_final = false;
        for raw in reqs.iter() {
            let v = parse_json(raw).unwrap();
            let msgs = v.get("messages").and_then(JsonValue::as_arr).unwrap();
            let user_text = msgs
                .get(1)
                .and_then(|m| m.get("content"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let tools = v.get("tools").and_then(JsonValue::as_arr).unwrap();
            let tool_names: Vec<&str> = tools
                .iter()
                .filter_map(|t| t.get("function")?.get("name")?.as_str())
                .collect();

            if user_text.contains("Investigate alpha.rs") || user_text.contains("Investigate beta.rs")
            {
                child_req_count += 1;
                assert!(tool_names.contains(&"read_file"));
                assert!(tool_names.contains(&"grep_search"));
                assert!(!tool_names.contains(&"write_file"));
                assert!(!tool_names.contains(&"edit_file"));
                assert!(!tool_names.contains(&"run_command"));
                assert!(!tool_names.contains(&"spawn_subagent"));
            } else {
                assert!(tool_names.contains(&"spawn_subagent"));
                if msgs.len() == 5 {
                    saw_parent_final = true;
                    assert_eq!(
                        msgs[3].get("tool_call_id").and_then(JsonValue::as_str),
                        Some("sub_1")
                    );
                    assert_eq!(
                        msgs[3].get("content").and_then(JsonValue::as_str),
                        Some("Summary A: ALPHA=111")
                    );
                    assert_eq!(
                        msgs[4].get("tool_call_id").and_then(JsonValue::as_str),
                        Some("sub_2")
                    );
                    assert_eq!(
                        msgs[4].get("content").and_then(JsonValue::as_str),
                        Some("Summary B: BETA=222")
                    );
                }
            }
        }
        assert_eq!(child_req_count, 4);
        assert!(saw_parent_final);
    }

    #[test]
    fn test_auto_compaction_triggers_when_history_exceeds_threshold() {
        let ws = TempDirGuard::new("auto_compact");
        let session_file = ws.0.join("long_session.json");

        // Pre-populate a session whose message footprint exceeds auto_compact_chars (400)
        let mut seed_session =
            AgentSession::new("mock-compact", "http://127.0.0.1:0", ws.0.display().to_string());
        seed_session.messages = vec![
            AgentMessage {
                role: "system".into(),
                content: Some("System prompt preserved.".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some(format!("Early user message 1: {}", "A".repeat(160))),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some(format!("Early assistant reply 1: {}", "B".repeat(160))),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Recent user 2".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("Recent assistant 2".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Recent user 3".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("Recent assistant 3".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        ];
        seed_session.save(&session_file).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured);

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let (_, body) = read_mock_http_request(&stream);
            cap_clone.lock().unwrap().push(body);
            let resp_body =
                r#"{"choices":[{"message":{"role":"assistant","content":"Compacted OK."}}]}"#;
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(http.as_bytes()).unwrap();
            stream.flush().unwrap();
        });

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "mock-compact".to_string(),
            stream: false,
            session_path: Some(session_file),
            auto_compact_chars: 300,
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 2,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let out = run_agent_remote_with_hooks("Latest question", &cfg, &mut |_| {}, &mut approver)
            .expect("auto-compaction run failed");
        server.join().unwrap();
        assert_eq!(out, "Compacted OK.");

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        let req0 = parse_json(&reqs[0]).unwrap();
        let msgs = req0.get("messages").and_then(JsonValue::as_arr).unwrap();
        // Leading system prompt preserved
        assert_eq!(
            msgs[0].get("content").and_then(JsonValue::as_str),
            Some("System prompt preserved.")
        );
        // Second message is the compacted summary
        assert!(msgs[1]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .contains("[Compacted Conversation Summary]"));
        // Latest user question preserved at the end
        assert_eq!(
            msgs.last().unwrap().get("content").and_then(JsonValue::as_str),
            Some("Latest question")
        );
        // Total messages compacted from 8 down to 6 (system + summary + 4 recent)
        assert_eq!(msgs.len(), 6);
    }
}
