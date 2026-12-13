//! Pure-Rust, zero-crate Model Context Protocol (MCP) stdio JSON-RPC 2.0 client.
//!
//! Uses `std::process::{Command, Stdio}` and `helium_core::json` only — no external
//! crates. Speaks newline-delimited JSON-RPC 2.0 over child process stdin/stdout and
//! also tolerates LSP-style `Content-Length:` framed responses.

use crate::session::{json_escape, json_to_compact_string};
use helium_core::json::{parse_json, JsonValue};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread;
use std::time::Duration;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_INPUT_SCHEMA: &str = r#"{"type":"object","properties":{}}"#;
const MAX_SKIPPED_MESSAGES: usize = 1024;
const MAX_TOOL_LIST_PAGES: usize = 32;

/// Configuration for spawning and connecting to a stdio MCP server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpServerConfig {
    /// Logical server name (used to namespace tools as `mcp__<name>__<tool>`).
    pub name: String,
    /// Executable command to spawn.
    pub command: String,
    /// Arguments passed to `command`.
    pub args: Vec<String>,
    /// Extra environment variables passed to the child process.
    pub env: Vec<(String, String)>,
}

impl McpServerConfig {
    /// Parse a CLI `--mcp-server` specification.
    ///
    /// Supported forms:
    /// - `"cmd arg1 arg2"` (server name derived from `cmd` basename)
    /// - `"name=cmd arg1 arg2"` (explicit server name)
    /// - Supports single quotes, double quotes, and backslash escapes.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("empty --mcp-server specification".into());
        }

        let first_ws = trimmed
            .find(|c: char| c.is_whitespace())
            .unwrap_or(trimmed.len());
        let first_chunk = &trimmed[..first_ws];

        let (explicit_name, cmd_part) = if let Some(eq_idx) = first_chunk.find('=') {
            let candidate = &first_chunk[..eq_idx];
            if !candidate.is_empty()
                && candidate
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                (Some(candidate.to_string()), trimmed[eq_idx + 1..].trim())
            } else {
                (None, trimmed)
            }
        } else {
            (None, trimmed)
        };

        let words = split_shell_words(cmd_part)?;
        if words.is_empty() {
            return Err(format!("missing command in --mcp-server spec '{spec}'"));
        }
        let command = words[0].clone();
        let args = words[1..].to_vec();

        let name = match explicit_name {
            Some(n) => sanitize_identifier(&n),
            None => {
                let stem = Path::new(&command)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mcp");
                sanitize_identifier(stem)
            }
        };

        Ok(Self {
            name,
            command,
            args,
            env: Vec::new(),
        })
    }
}

/// Tool definition discovered from a connected MCP server via `tools/list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpToolDef {
    /// Logical server name that owns this tool.
    pub server_name: String,
    /// Original tool name reported by the MCP server.
    pub name: String,
    /// Namespaced OpenAI function tool name (`mcp__<server>__<tool>`).
    pub qualified_name: String,
    /// Human-readable description of the tool.
    pub description: String,
    /// Compact JSON Schema string describing the tool's input parameters.
    pub input_schema_json: String,
}

impl McpToolDef {
    /// Convert this MCP tool definition into an OpenAI `tools` function entry JSON string.
    pub fn to_openai_tool_json(&self) -> String {
        let params = if self.input_schema_json.trim().is_empty() {
            DEFAULT_INPUT_SCHEMA
        } else {
            self.input_schema_json.trim()
        };
        format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}",
            json_escape(&self.qualified_name),
            json_escape(&self.description),
            params,
        )
    }
}

/// Connected stdio JSON-RPC 2.0 MCP client wrapping a single child process.
pub struct McpClient {
    name: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    tools: Vec<McpToolDef>,
}

impl McpClient {
    /// Spawn the configured MCP server, complete the `initialize` / `notifications/initialized`
    /// handshake, and discover its tools via `tools/list`.
    pub fn connect(cfg: &McpServerConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "failed to spawn MCP server '{}' ({}): {e}",
                cfg.name, cfg.command
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("MCP server '{}' missing piped stdin", cfg.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("MCP server '{}' missing piped stdout", cfg.name))?;

        let mut client = Self {
            name: sanitize_identifier(&cfg.name),
            child,
            stdin: Some(stdin),
            stdout: BufReader::new(stdout),
            next_id: 1,
            tools: Vec::new(),
        };

        // 1. JSON-RPC `initialize` request
        let init_params = format!(
            "{{\"protocolVersion\":\"{}\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"helium-agent\",\"version\":\"0.1.0\"}}}}",
            MCP_PROTOCOL_VERSION
        );
        let _init_resp = client
            .send_request("initialize", &init_params)
            .map_err(|e| format!("MCP server '{}' initialize failed: {e}", client.name))?;

        // 2. JSON-RPC `notifications/initialized` notification
        client
            .send_notification("notifications/initialized", None)
            .map_err(|e| {
                format!(
                    "MCP server '{}' notifications/initialized failed: {e}",
                    client.name
                )
            })?;

        // 3. Discover tools via `tools/list`
        client.refresh_tools()?;

        Ok(client)
    }

    /// Logical name of this MCP server.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tools discovered from this server.
    pub fn tools(&self) -> &[McpToolDef] {
        &self.tools
    }

    /// Query `tools/list` (including cursor pagination if returned) and refresh cached tools.
    pub fn refresh_tools(&mut self) -> Result<&[McpToolDef], String> {
        let mut discovered = Vec::new();
        let mut cursor: Option<String> = None;

        for _ in 0..MAX_TOOL_LIST_PAGES {
            let params = match &cursor {
                Some(c) => format!("{{\"cursor\":\"{}\"}}", json_escape(c)),
                None => "{}".to_string(),
            };
            let result = self
                .send_request("tools/list", &params)
                .map_err(|e| format!("MCP server '{}' tools/list failed: {e}", self.name))?;

            if let Some(arr) = result.get("tools").and_then(JsonValue::as_arr) {
                for item in arr {
                    let Some(raw_name) = item.get("name").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let description = item
                        .get("description")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    let schema_val = item
                        .get("inputSchema")
                        .or_else(|| item.get("input_schema"));
                    let input_schema_json = match schema_val {
                        Some(v @ JsonValue::Object(_)) => json_to_compact_string(v),
                        _ => DEFAULT_INPUT_SCHEMA.to_string(),
                    };
                    let qualified_name = format!(
                        "mcp__{}__{}",
                        sanitize_identifier(&self.name),
                        sanitize_identifier(raw_name)
                    );
                    discovered.push(McpToolDef {
                        server_name: self.name.clone(),
                        name: raw_name.to_string(),
                        qualified_name,
                        description,
                        input_schema_json,
                    });
                }
            }

            let next = result
                .get("nextCursor")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            match next {
                Some(c) => cursor = Some(c),
                None => break,
            }
        }

        self.tools = discovered;
        Ok(&self.tools)
    }

    /// Invoke a tool on this MCP server via `tools/call` and return its concatenated text output.
    ///
    /// Returns `Err` if the transport fails, the server returns a JSON-RPC error, or the tool
    /// result sets `"isError": true`.
    pub fn call_tool(&mut self, tool_name: &str, args_json: &str) -> Result<String, String> {
        let trimmed = args_json.trim();
        let compact_args = if trimmed.is_empty() {
            "{}".to_string()
        } else {
            let parsed = parse_json(trimmed)
                .map_err(|e| format!("invalid JSON arguments for MCP tool '{tool_name}': {e}"))?;
            match parsed {
                JsonValue::Null => "{}".to_string(),
                other => json_to_compact_string(&other),
            }
        };

        let params = format!(
            "{{\"name\":\"{}\",\"arguments\":{}}}",
            json_escape(tool_name),
            compact_args
        );
        let result = self.send_request("tools/call", &params)?;

        let is_error = result
            .get("isError")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let text = extract_tool_call_text(&result);
        if is_error {
            let msg = if text.is_empty() {
                "tool returned isError=true".to_string()
            } else {
                text
            };
            return Err(format!("MCP tool '{tool_name}' failed: {msg}"));
        }
        Ok(text)
    }

    fn write_frame(&mut self, payload: &str) -> Result<(), String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| format!("MCP server '{}' stdin is closed", self.name))?;
        stdin
            .write_all(payload.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("failed writing to MCP server '{}': {e}", self.name))
    }

    fn send_notification(&mut self, method: &str, params_json: Option<&str>) -> Result<(), String> {
        let msg = match params_json {
            Some(p) => format!(
                "{{\"jsonrpc\":\"2.0\",\"method\":\"{}\",\"params\":{}}}",
                json_escape(method),
                p
            ),
            None => format!(
                "{{\"jsonrpc\":\"2.0\",\"method\":\"{}\"}}",
                json_escape(method)
            ),
        };
        self.write_frame(&msg)
    }

    fn send_request(&mut self, method: &str, params_json: &str) -> Result<JsonValue, String> {
        let id = self.next_id;
        self.next_id += 1;
        let req = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"{}\",\"params\":{}}}",
            id,
            json_escape(method),
            params_json
        );
        self.write_frame(&req)?;

        for _ in 0..MAX_SKIPPED_MESSAGES {
            let msg = self.read_json_message()?;
            let Some(resp_id) = msg.get("id") else {
                // Server-initiated notification — ignore and keep reading.
                continue;
            };
            let id_matches = match resp_id {
                JsonValue::Number(n) => (*n as u64) == id,
                JsonValue::Str(s) => s.parse::<u64>().ok() == Some(id),
                JsonValue::Null => continue,
                _ => false,
            };
            if !id_matches {
                continue;
            }
            if let Some(err) = msg.get("error") {
                if !matches!(err, JsonValue::Null) {
                    let code = err
                        .get("code")
                        .and_then(JsonValue::as_f64)
                        .map(|n| n as i64)
                        .unwrap_or(-1);
                    let message = err
                        .get("message")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown JSON-RPC error");
                    return Err(format!("JSON-RPC error {code}: {message}"));
                }
            }
            return Ok(msg.get("result").cloned().unwrap_or(JsonValue::Null));
        }

        Err(format!(
            "MCP server '{}' exceeded max skipped messages waiting for response id={id}",
            self.name
        ))
    }

    /// Read one JSON-RPC message from stdout, supporting both newline-delimited JSON
    /// and LSP-style `Content-Length: <N>\r\n\r\n<payload>` framing.
    fn read_json_message(&mut self) -> Result<JsonValue, String> {
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("failed reading from MCP server '{}': {e}", self.name))?;
            if n == 0 {
                return Err(format!("MCP server '{}' closed stdout (EOF)", self.name));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            // Tolerate LSP-style `Content-Length:` framing.
            if let Some((hdr_key, hdr_val)) = trimmed.split_once(':') {
                if hdr_key.trim().eq_ignore_ascii_case("content-length") {
                    let content_len: usize = hdr_val.trim().parse().map_err(|_| {
                        format!(
                            "MCP server '{}' sent invalid Content-Length: '{trimmed}'",
                            self.name
                        )
                    })?;
                    // Consume remaining headers up to the blank separator line.
                    loop {
                        let mut hdr = String::new();
                        let hn = self.stdout.read_line(&mut hdr).map_err(|e| {
                            format!("failed reading MCP headers from '{}': {e}", self.name)
                        })?;
                        if hn == 0 || hdr.trim().is_empty() {
                            break;
                        }
                    }
                    let mut buf = vec![0u8; content_len];
                    self.stdout.read_exact(&mut buf).map_err(|e| {
                        format!(
                            "failed reading {content_len}-byte MCP frame from '{}': {e}",
                            self.name
                        )
                    })?;
                    let body = String::from_utf8_lossy(&buf);
                    return parse_json(&body).map_err(|e| {
                        format!("invalid JSON in MCP Content-Length frame from '{}': {e}", self.name)
                    });
                }
            }

            // Standard newline-delimited JSON-RPC 2.0.
            return parse_json(trimmed).map_err(|e| {
                format!(
                    "invalid JSON-RPC line from MCP server '{}': {e} (line: {trimmed})",
                    self.name
                )
            });
        }
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        // Close stdin first so well-behaved stdio MCP servers exit cleanly on EOF.
        let _ = self.stdin.take();
        for _ in 0..10 {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Manages `0..N` connected [`McpClient`] instances and routes tool calls by qualified name.
pub struct McpManager {
    clients: Vec<McpClient>,
    tools: Vec<McpToolDef>,
    route: HashMap<String, (usize, String)>,
}

impl McpManager {
    /// Create an empty manager with no connected MCP servers.
    pub fn empty() -> Self {
        Self {
            clients: Vec::new(),
            tools: Vec::new(),
            route: HashMap::new(),
        }
    }

    /// Connect all configured MCP servers and aggregate their discovered tools.
    pub fn connect_all(configs: &[McpServerConfig]) -> Result<Self, String> {
        let mut mgr = Self::empty();
        let mut used_names: HashMap<String, usize> = HashMap::new();

        for cfg in configs {
            let mut unique_cfg = cfg.clone();
            let base = sanitize_identifier(&cfg.name);
            let count = used_names.entry(base.clone()).or_insert(0);
            *count += 1;
            if *count > 1 {
                unique_cfg.name = format!("{base}_{}", *count);
            } else {
                unique_cfg.name = base;
            }

            let client = McpClient::connect(&unique_cfg)?;
            let client_idx = mgr.clients.len();
            for tool in client.tools() {
                mgr.route.insert(
                    tool.qualified_name.clone(),
                    (client_idx, tool.name.clone()),
                );
                mgr.tools.push(tool.clone());
            }
            mgr.clients.push(client);
        }

        Ok(mgr)
    }

    /// Returns `true` if no MCP servers are connected.
    pub fn is_empty(&self) -> bool {
        self.clients.is_empty()
    }

    /// Number of connected MCP servers.
    pub fn server_count(&self) -> usize {
        self.clients.len()
    }

    /// All tools discovered across every connected MCP server.
    pub fn all_tools(&self) -> &[McpToolDef] {
        &self.tools
    }

    /// Returns `true` if `name` matches a discovered MCP tool's `qualified_name`.
    pub fn has_tool(&self, name: &str) -> bool {
        self.route.contains_key(name)
    }

    /// Invoke an MCP tool by its `qualified_name` with a JSON object string of arguments.
    pub fn call_tool(&mut self, qualified_name: &str, args_json: &str) -> Result<String, String> {
        let Some(&(client_idx, ref raw_name)) = self.route.get(qualified_name) else {
            return Err(format!("unknown MCP tool '{qualified_name}'"));
        };
        let raw_name = raw_name.clone();
        self.clients[client_idx].call_tool(&raw_name, args_json)
    }
}

fn extract_tool_call_text(result: &JsonValue) -> String {
    if let Some(arr) = result.get("content").and_then(JsonValue::as_arr) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(txt) = item.get("text").and_then(JsonValue::as_str) {
                parts.push(txt.to_string());
            } else if let Some(res_txt) = item
                .get("resource")
                .and_then(|r| r.get("text"))
                .and_then(JsonValue::as_str)
            {
                parts.push(res_txt.to_string());
            } else {
                parts.push(json_to_compact_string(item));
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    if let Some(s) = result.as_str() {
        return s.to_string();
    }
    json_to_compact_string(result)
}

fn sanitize_identifier(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "mcp".to_string()
    } else {
        trimmed.to_string()
    }
}

fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            ' ' | '\t' | '\n' | '\r' => {
                if in_token {
                    words.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            '\'' => {
                in_token = true;
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == '\'' {
                        closed = true;
                        break;
                    }
                    cur.push(c);
                }
                if !closed {
                    return Err("unterminated single quote in --mcp-server spec".into());
                }
            }
            '"' => {
                in_token = true;
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '"' {
                        closed = true;
                        break;
                    }
                    if c == '\\' {
                        match chars.next() {
                            Some('"') => cur.push('"'),
                            Some('\\') => cur.push('\\'),
                            Some('n') => cur.push('\n'),
                            Some('t') => cur.push('\t'),
                            Some(other) => {
                                cur.push('\\');
                                cur.push(other);
                            }
                            None => {
                                return Err("unterminated escape in --mcp-server spec".into());
                            }
                        }
                    } else {
                        cur.push(c);
                    }
                }
                if !closed {
                    return Err("unterminated double quote in --mcp-server spec".into());
                }
            }
            '\\' => {
                in_token = true;
                match chars.next() {
                    Some(escaped) => cur.push(escaped),
                    None => cur.push('\\'),
                }
            }
            other => {
                in_token = true;
                cur.push(other);
            }
        }
    }

    if in_token {
        words.push(cur);
    }
    Ok(words)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Pure POSIX `sh` mock MCP server (zero Python, zero external crates).
    /// Handles `initialize`, `notifications/initialized`, `tools/list`, and `tools/call`.
    pub(crate) fn mock_mcp_server_config(name: &str) -> McpServerConfig {
        let script = r#"
while IFS= read -r line; do
  id=${line#*\"id\":}
  id=${id%%,*}
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"mock-sh-mcp","version":"1.0"}}}\n' "$id"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo_tag","description":"Echo text wrapped in a superfluid tag.","inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},{"name":"fail_tool","description":"Always returns an MCP tool error.","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      case "$line" in
        *'"name":"echo_tag"'*)
          val=${line#*\"text\":\"}
          val=${val%%\"*}
          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"MCP_TAG[%s]"}],"isError":false}}\n' "$id" "$val"
          ;;
        *'"name":"fail_tool"'*)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"intentional_boom"}],"isError":true}}\n' "$id"
          ;;
        *)
          printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"unknown tool"}}\n' "$id"
          ;;
      esac
      ;;
  esac
done
"#;
        McpServerConfig {
            name: name.to_string(),
            command: "sh".to_string(),
            args: vec!["-c".to_string(), script.to_string()],
            env: Vec::new(),
        }
    }

    #[test]
    fn test_parse_mcp_server_config_variants() {
        let c1 = McpServerConfig::parse("npx -y @modelcontextprotocol/server-filesystem /tmp")
            .unwrap();
        assert_eq!(c1.name, "npx");
        assert_eq!(c1.command, "npx");
        assert_eq!(
            c1.args,
            vec!["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
        );

        let c2 = McpServerConfig::parse("fs=/usr/local/bin/mcp-fs --root '/tmp/my dir'").unwrap();
        assert_eq!(c2.name, "fs");
        assert_eq!(c2.command, "/usr/local/bin/mcp-fs");
        assert_eq!(c2.args, vec!["--root", "/tmp/my dir"]);

        let c3 = McpServerConfig::parse(r#"demo=sh -c "echo \"hi\"""#).unwrap();
        assert_eq!(c3.name, "demo");
        assert_eq!(c3.command, "sh");
        assert_eq!(c3.args, vec!["-c", "echo \"hi\""]);

        assert!(McpServerConfig::parse("").is_err());
        assert!(McpServerConfig::parse("sh -c 'unterminated").is_err());
    }

    #[test]
    fn test_mcp_client_lifecycle_tools_list_call_and_drop() {
        let cfg = mock_mcp_server_config("demo");
        let mut client = McpClient::connect(&cfg).expect("connect mock MCP server");

        assert_eq!(client.name(), "demo");
        let tools = client.tools();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "echo_tag");
        assert_eq!(tools[0].qualified_name, "mcp__demo__echo_tag");
        assert!(tools[0].description.contains("superfluid"));

        // Verify OpenAI tool JSON serialization parses cleanly.
        let openai_json = tools[0].to_openai_tool_json();
        let parsed = parse_json(&openai_json).expect("valid OpenAI tool JSON");
        assert_eq!(parsed.get("type").and_then(JsonValue::as_str), Some("function"));
        let func = parsed.get("function").unwrap();
        assert_eq!(
            func.get("name").and_then(JsonValue::as_str),
            Some("mcp__demo__echo_tag")
        );
        assert_eq!(
            func.get("parameters")
                .and_then(|p| p.get("type"))
                .and_then(JsonValue::as_str),
            Some("object")
        );

        // Verify successful tools/call
        let out = client
            .call_tool("echo_tag", r#"{"text":"helium_42"}"#)
            .expect("call echo_tag");
        assert_eq!(out, "MCP_TAG[helium_42]");

        // Verify isError: true surfaces as Err
        let err = client
            .call_tool("fail_tool", "{}")
            .expect_err("fail_tool should return Err");
        assert!(err.contains("intentional_boom"), "got: {err}");

        // Clean shutdown on Drop (no panic / no zombie)
        drop(client);
    }

    #[test]
    fn test_mcp_client_tolerates_content_length_framing() {
        let script = r#"
while IFS= read -r line; do
  id=${line#*\"id\":}
  id=${id%%,*}
  case "$line" in
    *'"method":"initialize"'*)
      body=$(printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}' "$id")
      printf 'Content-Length: %d\r\n\r\n%s' "${#body}" "$body"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *'"method":"tools/list"'*)
      body=$(printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping","description":"Ping tool","inputSchema":{"type":"object","properties":{}}}]}}' "$id")
      printf 'Content-Length: %d\r\n\r\n%s' "${#body}" "$body"
      ;;
    *'"method":"tools/call"'*)
      body=$(printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"pong_cl"}]}}' "$id")
      printf 'Content-Length: %d\r\n\r\n%s' "${#body}" "$body"
      ;;
  esac
done
"#;
        let cfg = McpServerConfig {
            name: "lsp_framed".to_string(),
            command: "sh".to_string(),
            args: vec!["-c".to_string(), script.to_string()],
            env: Vec::new(),
        };
        let mut mgr = McpManager::connect_all(&[cfg]).expect("connect LSP-framed MCP server");
        assert_eq!(mgr.server_count(), 1);
        assert!(mgr.has_tool("mcp__lsp_framed__ping"));
        let res = mgr.call_tool("mcp__lsp_framed__ping", "{}").unwrap();
        assert_eq!(res, "pong_cl");
    }

    #[test]
    fn test_mcp_manager_multiple_servers_and_name_dedup() {
        let c1 = mock_mcp_server_config("svc");
        let c2 = mock_mcp_server_config("svc");
        let mut mgr = McpManager::connect_all(&[c1, c2]).expect("connect 2 servers");
        assert_eq!(mgr.server_count(), 2);
        assert!(mgr.has_tool("mcp__svc__echo_tag"));
        assert!(mgr.has_tool("mcp__svc_2__echo_tag"));
        assert_eq!(
            mgr.call_tool("mcp__svc__echo_tag", r#"{"text":"one"}"#)
                .unwrap(),
            "MCP_TAG[one]"
        );
        assert_eq!(
            mgr.call_tool("mcp__svc_2__echo_tag", r#"{"text":"two"}"#)
                .unwrap(),
            "MCP_TAG[two]"
        );
    }
}
