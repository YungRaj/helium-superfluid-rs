//! Zero-dependency HTTP/1.1 client and remote OpenAI-compatible agent loop (`helium agent --server <url>`).
//!
//! Uses `std::net::TcpStream` only — no external crates. Supports `Content-Length` and
//! `Transfer-Encoding: chunked`, optional `Authorization: Bearer <key>`, OpenAI `tools` / `tool_calls`,
//! and fallback `<tool_call>` / `<|tool_call|>` XML tag parsing.

use crate::{execute_tool, load_skills, AgentConfig, ToolCall};
use helium_core::json::{parse_json, JsonValue};
use helium_core::RagIndex;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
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
    /// Shared agent loop & workspace configuration.
    pub agent: AgentConfig,
}

impl Default for RemoteAgentConfig {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:8080".to_string(),
            model: "helium-superfluid".to_string(),
            api_key: None,
            agent: AgentConfig::default(),
        }
    }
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

fn json_to_compact_string(v: &JsonValue) -> String {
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
            let items: Vec<String> = arr.iter().map(json_to_compact_string).collect();
            format!("[{}]", items.join(","))
        }
        JsonValue::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            let pairs: Vec<String> = keys
                .into_iter()
                .map(|k| format!("\"{}\":{}", json_escape(k), json_to_compact_string(&map[k])))
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| format!("failed reading chunk size: {e}"))?;
        if n == 0 {
            break;
        }
        let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            continue;
        }
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunked size '{size_hex}'"))?;
        if chunk_len == 0 {
            // Drain optional trailing headers until blank line.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer).unwrap_or(0) == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        let mut chunk = vec![0u8; chunk_len];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| format!("failed reading chunk payload: {e}"))?;
        out.extend_from_slice(&chunk);
        // Consume trailing CRLF after chunk payload.
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(out)
}

/// Perform a blocking HTTP/1.1 JSON POST request using `std::net::TcpStream`.
pub fn http_post_json(
    server_url: &str,
    api_key: Option<&str>,
    body: &str,
) -> Result<String, String> {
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
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        url.path,
        url.host,
        url.port,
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
            }
        }
    }

    let body_bytes = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_length {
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

    let resp_text = String::from_utf8_lossy(&body_bytes).into_owned();
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "HTTP {status_code} from {addr}{}: {resp_text}",
            url.path
        ));
    }
    Ok(resp_text)
}

#[derive(Clone, Debug)]
struct RemoteToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Clone, Debug)]
struct RemoteMessage {
    role: String,
    content: Option<String>,
    tool_call_id: Option<String>,
    tool_calls: Vec<RemoteToolCall>,
}

impl RemoteMessage {
    fn to_json(&self) -> String {
        let mut fields = vec![format!("\"role\":\"{}\"", json_escape(&self.role))];
        match &self.content {
            Some(c) => fields.push(format!("\"content\":\"{}\"", json_escape(c))),
            None => fields.push("\"content\":null".to_string()),
        }
        if let Some(ref id) = self.tool_call_id {
            fields.push(format!("\"tool_call_id\":\"{}\"", json_escape(id)));
        }
        if !self.tool_calls.is_empty() {
            let items: Vec<String> = self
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
            fields.push(format!("\"tool_calls\":[{}]", items.join(",")));
        }
        format!("{{{}}}", fields.join(","))
    }
}

/// Build the OpenAI `tools` JSON array describing `helium-agent`'s sandboxed workspace tools.
pub fn openai_tool_definitions(include_rag: bool) -> String {
    let mut defs = vec![
        r#"{"type":"function","function":{"name":"read_file","description":"Read a file relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"}},"required":["path"],"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"write_file","description":"Write or overwrite a file relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"},"content":{"type":"string","description":"Full file contents"}},"required":["path","content"],"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"edit_file","description":"Replace the first occurrence of target text in a file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative file path"},"target":{"type":"string","description":"Exact text to replace"},"replacement":{"type":"string","description":"Replacement text"}},"required":["path","target","replacement"],"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"list_dir","description":"List entries in a directory relative to the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Relative directory path (default '.')"}},"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"find_files","description":"Recursively list workspace files, optionally filtered by substring.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Optional substring filter"}},"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"grep_search","description":"Search files in the workspace for a literal pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Literal search pattern"},"path":{"type":"string","description":"Optional relative directory to search"}},"required":["pattern"],"additionalProperties":false}}}"#,
        r#"{"type":"function","function":{"name":"run_command","description":"Execute a shell command inside the workspace directory.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to execute"}},"required":["command"],"additionalProperties":false}}}"#,
    ];
    if include_rag {
        defs.push(
            r#"{"type":"function","function":{"name":"rag_search","description":"Search the configured RAG index for relevant code or documentation.","parameters":{"type":"object","properties":{"pattern":{"type":"string","description":"Search query"}},"required":["pattern"],"additionalProperties":false}}}"#,
        );
    }
    format!("[{}]", defs.join(","))
}

fn extract_xml_tool_calls(text: &str) -> (String, Vec<RemoteToolCall>) {
    let mut calls = Vec::new();
    let mut visible = String::new();
    let mut rest = text;

    while !rest.is_empty() {
        let next_std = rest.find("<tool_call>").map(|p| (p, "<tool_call>", "</tool_call>"));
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
                calls.push(RemoteToolCall {
                    id: format!("call_xml_{}", calls.len()),
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        rest = &after[end + close_tag.len()..];
    }

    (visible.trim().to_string(), calls)
}

fn parse_assistant_response(body: &str) -> Result<(Option<String>, Vec<RemoteToolCall>), String> {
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
                Some(v) => json_to_compact_string(v),
                None => "{}".to_string(),
            };
            calls.push(RemoteToolCall {
                id,
                name: name.to_string(),
                arguments,
            });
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

fn remote_call_to_tool_call(rc: &RemoteToolCall) -> ToolCall {
    let parsed = parse_json(&rc.arguments).ok();
    // Handle both flat {"path":"..."} and nested {"name":"...","arguments":{"path":"..."}}
    let args_obj = parsed
        .as_ref()
        .and_then(|v| v.get("arguments").filter(|a| a.as_obj().is_some()).or(Some(v)));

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

/// Run the autonomous multi-turn coding agent against a remote OpenAI-compatible HTTP server.
pub fn run_agent_remote(user_prompt: &str, cfg: &RemoteAgentConfig) -> Result<String, String> {
    let skills_ctx = load_skills(cfg.agent.skills_dir.as_deref());
    let rag = match &cfg.agent.rag_index {
        Some(p) => Some(RagIndex::load(p)?),
        None => None,
    };
    let rag_ctx = rag
        .as_ref()
        .map(|idx| idx.format_context(user_prompt, cfg.agent.rag_top_k, 1400))
        .unwrap_or_default();

    let system_prompt = format!(
        "You are Helium Superfluid, an autonomous coding AI. Use the provided tools to inspect, edit, and verify files in the workspace before answering.{skills_ctx}{rag_ctx}"
    );
    let tools_json = openai_tool_definitions(rag.is_some());

    let mut messages = vec![
        RemoteMessage {
            role: "system".to_string(),
            content: Some(system_prompt),
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
        RemoteMessage {
            role: "user".to_string(),
            content: Some(user_prompt.to_string()),
            tool_call_id: None,
            tool_calls: Vec::new(),
        },
    ];

    let mut final_output = String::new();
    for _turn in 0..cfg.agent.max_turns {
        let msgs_json: Vec<String> = messages.iter().map(RemoteMessage::to_json).collect();
        let req_body = format!(
            "{{\"model\":\"{}\",\"messages\":[{}],\"tools\":{},\"max_tokens\":{},\"temperature\":{},\"top_p\":{},\"stream\":false}}",
            json_escape(&cfg.model),
            msgs_json.join(","),
            tools_json,
            cfg.agent.max_new_tokens,
            cfg.agent.sampler.temperature,
            cfg.agent.sampler.top_p,
        );

        let resp_body = http_post_json(&cfg.server_url, cfg.api_key.as_deref(), &req_body)?;
        let (content, tool_calls) = parse_assistant_response(&resp_body)?;

        if let Some(ref text) = content {
            if !text.is_empty() {
                println!("{text}");
                let _ = io::stdout().flush();
            }
        }

        if tool_calls.is_empty() {
            final_output = content.unwrap_or_default();
            break;
        }

        messages.push(RemoteMessage {
            role: "assistant".to_string(),
            content,
            tool_call_id: None,
            tool_calls: tool_calls.clone(),
        });

        for rc in &tool_calls {
            println!("[tool_call] {}({})", rc.name, rc.arguments);
            let _ = io::stdout().flush();
            let call = remote_call_to_tool_call(rc);
            let result = execute_tool(&cfg.agent.workspace, &call, rag.as_ref(), cfg.agent.rag_top_k);
            println!("[tool_result] {result}");
            let _ = io::stdout().flush();
            messages.push(RemoteMessage {
                role: "tool".to_string(),
                content: Some(result),
                tool_call_id: Some(rc.id.clone()),
                tool_calls: Vec::new(),
            });
        }
    }

    Ok(final_output)
}

#[cfg(test)]
mod tests {
    use super::*;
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
                let body_str = String::from_utf8_lossy(&body).into_owned();
                reqs_clone.lock().unwrap().push((auth_header, body_str));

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
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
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
        assert_eq!(msgs1[2].get("role").and_then(JsonValue::as_str), Some("assistant"));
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
    fn test_xml_tool_call_fallback_parsing() {
        let resp = r#"{"choices":[{"message":{"role":"assistant","content":"Checking.\n<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}</tool_call>"}}]}"#;
        let (content, calls) = parse_assistant_response(resp).unwrap();
        assert_eq!(content.as_deref(), Some("Checking."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_dir");
        assert_eq!(calls[0].arguments, r#"{"path":"."}"#);
    }
}
