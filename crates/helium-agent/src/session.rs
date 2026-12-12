//! Persistent JSON session state for `helium agent --session <path.json>`.
//!
//! Zero external dependencies — uses `helium_core::json` for parsing and pure-Rust
//! JSON serialization with full string escaping.

use helium_core::json::{parse_json, JsonValue};
use std::fs;
use std::path::Path;

/// Current on-disk schema version for [`AgentSession`].
pub const SESSION_VERSION: u32 = 1;

/// Escape a string for safe inclusion inside a JSON string literal.
pub(crate) fn json_escape(s: &str) -> String {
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

/// A single OpenAI-compatible function tool call recorded in an assistant turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl AgentToolCall {
    /// Serialize this tool call in OpenAI `tool_calls` element JSON format.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments)
        )
    }

    /// Deserialize a tool call from a parsed [`JsonValue`].
    pub fn from_json(v: &JsonValue, fallback_idx: usize) -> Result<Self, String> {
        let f = v.get("function").unwrap_or(v);
        let name = f
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "tool_call missing 'name'".to_string())?
            .to_string();
        let id = v
            .get("id")
            .and_then(JsonValue::as_str)
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("call_{fallback_idx}"));
        let arguments = match f.get("arguments") {
            Some(JsonValue::Str(s)) => s.clone(),
            Some(JsonValue::Null) | None => "{}".to_string(),
            Some(other) => json_to_compact_string(other),
        };
        Ok(Self {
            id,
            name,
            arguments,
        })
    }
}

/// A single message in an agent conversation (`system`, `user`, `assistant`, or `tool`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentMessage {
    pub role: String,
    pub content: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<AgentToolCall>,
}

impl AgentMessage {
    /// Serialize this message in OpenAI Chat Completions JSON format.
    pub fn to_json(&self) -> String {
        let mut fields = vec![format!("\"role\":\"{}\"", json_escape(&self.role))];
        match &self.content {
            Some(c) => fields.push(format!("\"content\":\"{}\"", json_escape(c))),
            None => fields.push("\"content\":null".to_string()),
        }
        if let Some(ref id) = self.tool_call_id {
            fields.push(format!("\"tool_call_id\":\"{}\"", json_escape(id)));
        }
        if !self.tool_calls.is_empty() {
            let items: Vec<String> = self.tool_calls.iter().map(AgentToolCall::to_json).collect();
            fields.push(format!("\"tool_calls\":[{}]", items.join(",")));
        }
        format!("{{{}}}", fields.join(","))
    }

    /// Deserialize a message from a parsed [`JsonValue`].
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let role = v
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "session message missing 'role'".to_string())?
            .to_string();
        let content = match v.get("content") {
            Some(JsonValue::Str(s)) => Some(s.clone()),
            Some(JsonValue::Null) | None => None,
            Some(_) => return Err("session message 'content' must be string or null".into()),
        };
        let tool_call_id = match v.get("tool_call_id") {
            Some(JsonValue::Str(s)) => Some(s.clone()),
            Some(JsonValue::Null) | None => None,
            Some(_) => return Err("session message 'tool_call_id' must be string or null".into()),
        };
        let mut tool_calls = Vec::new();
        if let Some(arr) = v.get("tool_calls").and_then(JsonValue::as_arr) {
            for (idx, tc) in arr.iter().enumerate() {
                tool_calls.push(AgentToolCall::from_json(tc, idx)?);
            }
        }
        Ok(Self {
            role,
            content,
            tool_call_id,
            tool_calls,
        })
    }
}

/// Serializable agent session storing metadata and full multi-turn conversation history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentSession {
    pub version: u32,
    pub model: String,
    pub server: String,
    pub workspace: String,
    pub messages: Vec<AgentMessage>,
}

impl AgentSession {
    /// Create a new empty session with the given metadata.
    pub fn new(
        model: impl Into<String>,
        server: impl Into<String>,
        workspace: impl Into<String>,
    ) -> Self {
        Self {
            version: SESSION_VERSION,
            model: model.into(),
            server: server.into(),
            workspace: workspace.into(),
            messages: Vec::new(),
        }
    }

    /// Serialize this session to pretty-formatted JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"version\": {},\n", self.version));
        out.push_str(&format!("  \"model\": \"{}\",\n", json_escape(&self.model)));
        out.push_str(&format!("  \"server\": \"{}\",\n", json_escape(&self.server)));
        out.push_str(&format!(
            "  \"workspace\": \"{}\",\n",
            json_escape(&self.workspace)
        ));
        out.push_str("  \"messages\": [");
        if !self.messages.is_empty() {
            out.push('\n');
            for (i, msg) in self.messages.iter().enumerate() {
                out.push_str("    ");
                out.push_str(&msg.to_json());
                if i + 1 < self.messages.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }

    /// Deserialize a session from a JSON string.
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let root = parse_json(raw).map_err(|e| format!("invalid session JSON: {e}"))?;
        let version = root
            .get("version")
            .and_then(JsonValue::as_f64)
            .map(|n| n as u32)
            .unwrap_or(SESSION_VERSION);
        let model = root
            .get("model")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        let server = root
            .get("server")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        let workspace = root
            .get("workspace")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        let msgs_arr = root
            .get("messages")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| "session JSON missing 'messages' array".to_string())?;
        let mut messages = Vec::with_capacity(msgs_arr.len());
        for m in msgs_arr {
            messages.push(AgentMessage::from_json(m)?);
        }
        Ok(Self {
            version,
            model,
            server,
            workspace,
            messages,
        })
    }

    /// Save this session to `path` as JSON, creating parent directories if needed.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating session dir {}: {e}", parent.display()))?;
            }
        }
        fs::write(path, self.to_json())
            .map_err(|e| format!("failed writing session {}: {e}", path.display()))
    }

    /// Load a session from `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed reading session {}: {e}", path.display()))?;
        Self::from_json(&raw)
    }
}

pub(crate) fn json_to_compact_string(v: &JsonValue) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_session_save_load_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "helium_session_roundtrip_{}.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);

        let mut session = AgentSession::new("qwen3-coder", "http://127.0.0.1:8080", "/tmp/ws");
        session.messages = vec![
            AgentMessage {
                role: "system".into(),
                content: Some("You are Helium.\nUse \"tools\" carefully\\safely.".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Edit main.rs\twith unicode: \u{03BB} & control \x07".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: None,
                tool_call_id: None,
                tool_calls: vec![
                    AgentToolCall {
                        id: "call_1".into(),
                        name: "read_file".into(),
                        arguments: "{\"path\":\"src/main.rs\"}".into(),
                    },
                    AgentToolCall {
                        id: "call_2".into(),
                        name: "write_file".into(),
                        arguments: "{\"path\":\"out.txt\",\"content\":\"line1\\n\\\"quoted\\\"\\nline2\"}".into(),
                    },
                ],
            },
            AgentMessage {
                role: "tool".into(),
                content: Some("fn main() {\n    println!(\"hi\");\n}\n".into()),
                tool_call_id: Some("call_1".into()),
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "tool".into(),
                content: Some("ok: wrote 24 bytes to out.txt".into()),
                tool_call_id: Some("call_2".into()),
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("All done!\r\nSecond line.".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        ];

        session.save(&path).expect("save session");
        let loaded = AgentSession::load(&path).expect("load session");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded, session);
    }
}
