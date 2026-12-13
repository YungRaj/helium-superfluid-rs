//! Interactive multi-turn terminal coding REPL, slash commands, undo stack, and context compaction.
//!
//! Zero external dependencies — uses `std` and `helium_agent` primitives only.

use crate::client::{run_remote_session_turn, RemoteAgentConfig};
use crate::mcp::{McpManager, McpToolDef};
use crate::session::{AgentMessage, AgentSession};
use crate::{load_skills, prompt_terminal_approval, ApproveFn};
use helium_core::RagIndex;
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

/// Default character threshold before automatic conversation compaction triggers (~16k tokens).
pub const DEFAULT_AUTO_COMPACT_CHARS: usize = 64_000;

/// Default number of most-recent messages preserved verbatim during compaction.
pub const DEFAULT_COMPACT_KEEP_RECENT: usize = 4;

/// In-memory pre-edit file snapshot stack supporting `/undo` rollback of `write_file` / `edit_file`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UndoStack {
    entries: Vec<(PathBuf, Option<Vec<u8>>)>,
}

impl UndoStack {
    /// Create an empty undo stack.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Number of recorded undo snapshots.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no snapshots are currently recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Snapshot the current on-disk contents of `path` (`None` if the file does not exist yet).
    pub fn record_before_write(&mut self, path: &Path) {
        let prev = fs::read(path).ok();
        self.entries.push((path.to_path_buf(), prev));
    }

    /// Discard the most recently pushed snapshot without modifying disk (e.g. if the edit failed).
    pub(crate) fn discard_last(&mut self) {
        self.entries.pop();
    }

    /// Roll back the most recent file mutation, restoring previous bytes or deleting a newly created file.
    pub fn undo_last(&mut self) -> Result<String, String> {
        let Some((path, prev)) = self.entries.pop() else {
            return Err("nothing to undo".into());
        };
        match prev {
            Some(bytes) => {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| {
                            format!("failed creating parent dir {}: {e}", parent.display())
                        })?;
                    }
                }
                fs::write(&path, &bytes)
                    .map_err(|e| format!("failed restoring {}: {e}", path.display()))?;
                Ok(format!(
                    "restored {} ({} bytes)",
                    path.display(),
                    bytes.len()
                ))
            }
            None => {
                if path.exists() {
                    fs::remove_file(&path)
                        .map_err(|e| format!("failed removing {}: {e}", path.display()))?;
                }
                Ok(format!("removed newly created file {}", path.display()))
            }
        }
    }
}

/// Estimate total serialized character footprint of a message history.
pub fn estimate_messages_chars(messages: &[AgentMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            let content_len = m.content.as_deref().map_or(0, str::len);
            let tc_len: usize = m
                .tool_calls
                .iter()
                .map(|tc| tc.name.len() + tc.arguments.len())
                .sum();
            m.role.len() + content_len + tc_len
        })
        .sum()
}

/// Estimate token usage (`chars / 4`) for a message history.
pub fn estimate_messages_tokens(messages: &[AgentMessage]) -> usize {
    estimate_messages_chars(messages) / 4
}

fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let single = s
        .replace('\r', " ")
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut out = String::new();
    for (i, ch) in single.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Compact older middle messages into a single concise `[Compacted Conversation Summary]` message,
/// preserving the leading `system` prompt (if any) and the `keep_recent` most recent messages.
///
/// Returns the number of messages that were compacted (0 if the conversation was already short).
pub fn compact_messages(messages: &mut Vec<AgentMessage>, keep_recent: usize) -> usize {
    let start: usize = if messages.first().map(|m| m.role.as_str()) == Some("system") {
        1
    } else {
        0
    };

    if messages.len() <= start.saturating_add(keep_recent) {
        return 0;
    }

    let mut split_idx = messages.len() - keep_recent;
    // Never orphan a `role: "tool"` response from its preceding assistant `tool_calls` message.
    while split_idx > start && messages[split_idx].role == "tool" {
        split_idx -= 1;
    }
    if split_idx <= start {
        return 0;
    }

    let middle = &messages[start..split_idx];
    let compacted_count = middle.len();

    let mut summary = format!(
        "[Compacted Conversation Summary]\nCompacted {compacted_count} earlier messages:\n"
    );
    const MAX_SUMMARY_CHARS: usize = 2400;

    for (idx, msg) in middle.iter().enumerate() {
        let mut entry = format!("- [{}]", msg.role);
        if !msg.tool_calls.is_empty() {
            let names: Vec<&str> = msg.tool_calls.iter().map(|tc| tc.name.as_str()).collect();
            entry.push_str(&format!(" called tools: {}", names.join(", ")));
        }
        if let Some(ref c) = msg.content {
            let snippet = truncate_single_line(c, 120);
            if !snippet.is_empty() {
                if !msg.tool_calls.is_empty() {
                    entry.push_str(" | ");
                } else {
                    entry.push(' ');
                }
                entry.push_str(&snippet);
            }
        }
        entry.push('\n');

        if summary.len() + entry.len() > MAX_SUMMARY_CHARS {
            let remaining = compacted_count - idx;
            summary.push_str(&format!("... (+{remaining} more compacted messages)\n"));
            break;
        }
        summary.push_str(&entry);
    }

    let summary_msg = AgentMessage {
        role: "system".to_string(),
        content: Some(summary.trim_end().to_string()),
        tool_call_id: None,
        tool_calls: Vec::new(),
    };

    messages.splice(start..split_idx, std::iter::once(summary_msg));
    compacted_count
}

/// Parsed REPL slash command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashAction {
    Model(String),
    Mcp,
    Compact,
    Undo,
    Save(Option<PathBuf>),
    Clear,
    Help,
    Exit,
    Unknown(String),
}

/// Result of handling an input line as a potential REPL slash command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashOutcome {
    /// Input was not a slash command and should be sent to the model.
    NotACommand,
    /// Slash command was handled; print the returned message and continue the REPL loop.
    Continue(String),
    /// User requested exiting the REPL (`/exit` or `/quit`).
    Exit,
}

/// Parse a line into a [`SlashAction`] if it starts with `/`.
pub fn parse_slash_command(line: &str) -> Option<SlashAction> {
    let trimmed = line.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("").trim();

    let action = match cmd {
        "/model" => SlashAction::Model(arg.to_string()),
        "/mcp" => SlashAction::Mcp,
        "/compact" => SlashAction::Compact,
        "/undo" => SlashAction::Undo,
        "/save" => {
            if arg.is_empty() {
                SlashAction::Save(None)
            } else {
                SlashAction::Save(Some(PathBuf::from(arg)))
            }
        }
        "/clear" => SlashAction::Clear,
        "/help" => SlashAction::Help,
        "/exit" | "/quit" => SlashAction::Exit,
        other => SlashAction::Unknown(other.to_string()),
    };
    Some(action)
}

/// Execute a slash command against live REPL state without requiring stdin/stdout.
pub fn handle_slash_command(
    line: &str,
    cfg: &mut RemoteAgentConfig,
    session: &mut AgentSession,
    undo_stack: &mut UndoStack,
    mcp_tools: &[McpToolDef],
) -> SlashOutcome {
    let Some(action) = parse_slash_command(line) else {
        return SlashOutcome::NotACommand;
    };

    match action {
        SlashAction::Model(name) => {
            if name.is_empty() {
                SlashOutcome::Continue(format!(
                    "current model: {} (usage: /model <name>)",
                    cfg.model
                ))
            } else {
                cfg.model = name.clone();
                session.model = name.clone();
                SlashOutcome::Continue(format!("switched model to '{name}'"))
            }
        }
        SlashAction::Mcp => {
            if mcp_tools.is_empty() {
                SlashOutcome::Continue("no MCP servers or tools connected".to_string())
            } else {
                let mut by_server: BTreeMap<&str, Vec<&McpToolDef>> = BTreeMap::new();
                for t in mcp_tools {
                    by_server.entry(t.server_name.as_str()).or_default().push(t);
                }
                let mut out = format!(
                    "connected MCP servers ({}), tools ({}):",
                    by_server.len(),
                    mcp_tools.len()
                );
                for (srv, tools) in by_server {
                    out.push_str(&format!("\n  [{srv}]"));
                    for t in tools {
                        if t.description.is_empty() {
                            out.push_str(&format!("\n    - {}", t.qualified_name));
                        } else {
                            out.push_str(&format!(
                                "\n    - {}: {}",
                                t.qualified_name,
                                truncate_single_line(&t.description, 80)
                            ));
                        }
                    }
                }
                SlashOutcome::Continue(out)
            }
        }
        SlashAction::Compact => {
            let compacted = compact_messages(&mut session.messages, DEFAULT_COMPACT_KEEP_RECENT);
            if compacted == 0 {
                SlashOutcome::Continue(format!(
                    "nothing to compact ({} messages, ~{} est. tokens)",
                    session.messages.len(),
                    estimate_messages_tokens(&session.messages)
                ))
            } else {
                SlashOutcome::Continue(format!(
                    "compacted {compacted} messages ({} remaining, ~{} est. tokens)",
                    session.messages.len(),
                    estimate_messages_tokens(&session.messages)
                ))
            }
        }
        SlashAction::Undo => match undo_stack.undo_last() {
            Ok(msg) => SlashOutcome::Continue(format!("undo: {msg}")),
            Err(err) => SlashOutcome::Continue(format!("undo: {err}")),
        },
        SlashAction::Save(path_opt) => {
            let target = path_opt
                .or_else(|| cfg.session_path.clone())
                .unwrap_or_else(|| cfg.agent.workspace.join("helium-session.json"));
            match session.save(&target) {
                Ok(()) => SlashOutcome::Continue(format!(
                    "saved session ({} messages) to {}",
                    session.messages.len(),
                    target.display()
                )),
                Err(e) => SlashOutcome::Continue(format!("save failed: {e}")),
            }
        }
        SlashAction::Clear => {
            if session.messages.first().map(|m| m.role.as_str()) == Some("system") {
                session.messages.truncate(1);
            } else {
                session.messages.clear();
            }
            SlashOutcome::Continue("conversation history cleared".to_string())
        }
        SlashAction::Help => SlashOutcome::Continue(
            concat!(
                "Commands:\n",
                "  /model <name>   Switch target model or Multi-LoRA adapter live\n",
                "  /mcp            List connected MCP servers and discovered tools\n",
                "  /compact        Compact older conversation turns into a summary\n",
                "  /undo           Roll back the last write_file / edit_file change\n",
                "  /save [path]    Save conversation session to JSON\n",
                "  /clear          Reset conversation history (keeps system prompt)\n",
                "  /help           Show this help message\n",
                "  /exit | /quit   Exit the interactive REPL"
            )
            .to_string(),
        ),
        SlashAction::Exit => SlashOutcome::Exit,
        SlashAction::Unknown(cmd) => {
            SlashOutcome::Continue(format!("unknown command '{cmd}' (type /help for commands)"))
        }
    }
}

/// Run the interactive multi-turn terminal coding REPL against a remote OpenAI-compatible server.
///
/// Generic over `reader: BufRead` and `writer: Write` so both live terminal stdio and
/// deterministic unit tests can drive the full REPL loop.
pub fn run_agent_repl<R: BufRead, W: Write>(
    cfg: &RemoteAgentConfig,
    reader: &mut R,
    writer: &mut W,
) -> Result<AgentSession, String> {
    let mut approver = prompt_terminal_approval;
    run_agent_repl_with_approver(cfg, reader, writer, &mut approver)
}

/// Run the interactive remote agent REPL with an injectable approval callback.
pub fn run_agent_repl_with_approver<R: BufRead, W: Write>(
    cfg: &RemoteAgentConfig,
    reader: &mut R,
    writer: &mut W,
    approver: &mut ApproveFn<'_>,
) -> Result<AgentSession, String> {
    let mut live_cfg = cfg.clone();
    let skills_ctx = load_skills(live_cfg.agent.skills_dir.as_deref());
    let rag = match &live_cfg.agent.rag_index {
        Some(p) => Some(RagIndex::load(p)?),
        None => None,
    };

    let mut mcp_configs = live_cfg.mcp_servers.clone();
    mcp_configs.extend(live_cfg.agent.mcp_servers.iter().cloned());
    let mut mcp = if mcp_configs.is_empty() {
        McpManager::empty()
    } else {
        McpManager::connect_all(&mcp_configs)?
    };

    let system_prompt = format!(
        "You are Helium Superfluid, an autonomous coding AI. Use the provided tools to inspect, edit, and verify files in the workspace before answering.{skills_ctx}"
    );
    let ws_display = live_cfg.agent.workspace.display().to_string();

    let mut session = match &live_cfg.session_path {
        Some(path) if path.exists() => {
            let mut loaded = AgentSession::load(path)?;
            loaded.model = live_cfg.model.clone();
            loaded.server = live_cfg.server_url.clone();
            loaded.workspace = ws_display;
            loaded
        }
        _ => {
            let mut fresh = AgentSession::new(&live_cfg.model, &live_cfg.server_url, ws_display);
            fresh.messages.push(AgentMessage {
                role: "system".to_string(),
                content: Some(system_prompt),
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
            fresh
        }
    };

    let mut undo_stack = UndoStack::new();
    let mut approval_mode = live_cfg.agent.approval_mode;

    let _ = writeln!(
        writer,
        "Helium Superfluid Interactive Agent REPL | server={} | model={} | workspace={}",
        live_cfg.server_url,
        live_cfg.model,
        live_cfg.agent.workspace.display()
    );
    let _ = writeln!(
        writer,
        "Commands: /model <name> | /mcp | /compact | /undo | /save [path] | /clear | /help | /exit"
    );
    let _ = writer.flush();

    loop {
        let _ = write!(writer, "\nyou> ");
        let _ = writer.flush();

        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading REPL input: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match handle_slash_command(
            trimmed,
            &mut live_cfg,
            &mut session,
            &mut undo_stack,
            mcp.all_tools(),
        ) {
            SlashOutcome::Exit => {
                let _ = writeln!(writer, "bye!");
                let _ = writer.flush();
                break;
            }
            SlashOutcome::Continue(msg) => {
                let _ = writeln!(writer, "{msg}");
                let _ = writer.flush();
                continue;
            }
            SlashOutcome::NotACommand => {}
        }

        session.messages.push(AgentMessage {
            role: "user".to_string(),
            content: Some(trimmed.to_string()),
            tool_call_id: None,
            tool_calls: Vec::new(),
        });

        let _ = write!(writer, "helium> ");
        let _ = writer.flush();

        let turn_res = {
            let mut on_token = |piece: &str| {
                let _ = write!(writer, "{piece}");
                let _ = writer.flush();
            };
            run_remote_session_turn(
                &live_cfg,
                &mut session,
                rag.as_ref(),
                &mut mcp,
                &mut approval_mode,
                approver,
                Some(&mut undo_stack),
                &mut on_token,
            )
        };

        match turn_res {
            Ok(_) => {
                let _ = writeln!(writer);
            }
            Err(err) => {
                let _ = writeln!(writer, "\n[error] {err}");
            }
        }
        let _ = writer.flush();
    }

    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentConfig, ApprovalDecision, ApprovalRequest};
    use helium_core::json::{parse_json, JsonValue};
    use std::io::{BufReader, Cursor, Read};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "helium_agent_repl_test_{}_{}",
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

    fn read_http_body(stream: &TcpStream) -> String {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        reader.read_line(&mut req_line).unwrap();
        let mut content_len = 0usize;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).unwrap() == 0 || h.trim().is_empty() {
                break;
            }
            if let Some((k, v)) = h.trim().split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; content_len];
        reader.read_exact(&mut body).unwrap();
        String::from_utf8_lossy(&body).into_owned()
    }

    fn write_json_response(stream: &mut TcpStream, resp_body: &str) {
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp_body.len(),
            resp_body
        );
        stream.write_all(http.as_bytes()).unwrap();
        stream.flush().unwrap();
    }

    #[test]
    fn test_undo_stack_restores_edited_and_removes_created_files() {
        let ws = TempDirGuard::new("undo_stack");
        let existing = ws.0.join("existing.txt");
        let created = ws.0.join("created.txt");
        fs::write(&existing, "original content").unwrap();

        let mut stack = UndoStack::new();
        assert!(stack.is_empty());
        assert!(stack.undo_last().is_err());

        // 1. Edit existing file
        stack.record_before_write(&existing);
        fs::write(&existing, "modified content").unwrap();
        assert_eq!(fs::read_to_string(&existing).unwrap(), "modified content");

        // 2. Create brand new file
        stack.record_before_write(&created);
        fs::write(&created, "brand new").unwrap();
        assert!(created.exists());
        assert_eq!(stack.len(), 2);

        // Undo #1 -> removes newly created file
        let msg1 = stack.undo_last().unwrap();
        assert!(msg1.contains("removed newly created file"));
        assert!(!created.exists());

        // Undo #2 -> restores original file content
        let msg2 = stack.undo_last().unwrap();
        assert!(msg2.contains("restored"));
        assert_eq!(fs::read_to_string(&existing).unwrap(), "original content");
        assert!(stack.is_empty());
    }

    #[test]
    fn test_compact_messages_preserves_system_and_recent_turns() {
        let mut msgs = vec![
            AgentMessage {
                role: "system".into(),
                content: Some("System instructions".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Old question 1".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("Old answer 1".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Old question 2".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("Old answer 2".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "user".into(),
                content: Some("Recent question".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
            AgentMessage {
                role: "assistant".into(),
                content: Some("Recent answer".into()),
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        ];

        let compacted = compact_messages(&mut msgs, 2);
        assert_eq!(compacted, 4);
        // system(0), compacted_summary(1), recent_user(2), recent_assistant(3)
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].content.as_deref(), Some("System instructions"));
        let summary = msgs[1].content.as_deref().unwrap();
        assert!(summary.contains("[Compacted Conversation Summary]"));
        assert!(summary.contains("Old question 1"));
        assert!(summary.contains("Old answer 2"));
        assert_eq!(msgs[2].content.as_deref(), Some("Recent question"));
        assert_eq!(msgs[3].content.as_deref(), Some("Recent answer"));
    }

    #[test]
    fn test_repl_interactive_slash_commands_and_undo_e2e() {
        let ws = TempDirGuard::new("repl_e2e");
        let existing = ws.0.join("app.rs");
        fs::write(&existing, "fn main() { println!(\"v1\"); }\n").unwrap();
        let save_path = ws.0.join("saved_session.json");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        let captured_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&captured_reqs);

        // Expect 4 HTTP requests:
        // Req 0: Turn 1 (edit app.rs + write new.txt via tool_calls)
        // Req 1: Turn 1 final assistant answer
        // Req 2: Turn 2 after /model adapter-lora-v2
        // Req 3: Turn 3 after /clear
        let server = std::thread::spawn(move || {
            for idx in 0..4 {
                let (mut stream, _) = listener.accept().expect("accept");
                let body = read_http_body(&stream);
                reqs_clone.lock().unwrap().push(body);

                let resp = match idx {
                    0 => r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"edit_file","arguments":"{\"path\":\"app.rs\",\"target\":\"v1\",\"replacement\":\"v2\"}"}},{"id":"c2","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"new.txt\",\"content\":\"hello_new\"}"}}]}}]}"#,
                    1 => r#"{"choices":[{"message":{"role":"assistant","content":"Updated app.rs and created new.txt."}}]}"#,
                    2 => r#"{"choices":[{"message":{"role":"assistant","content":"Switched model acknowledged."}}]}"#,
                    _ => r#"{"choices":[{"message":{"role":"assistant","content":"Fresh after clear."}}]}"#,
                };
                write_json_response(&mut stream, resp);
            }
        });

        let script = format!(
            "Update app.rs and create new.txt\n\
             /undo\n\
             /undo\n\
             /model adapter-lora-v2\n\
             Hello on new model\n\
             /compact\n\
             /save {}\n\
             /clear\n\
             Fresh prompt\n\
             /mcp\n\
             /help\n\
             /exit\n",
            save_path.display()
        );
        let mut reader = Cursor::new(script.into_bytes());
        let mut output_buf: Vec<u8> = Vec::new();

        let cfg = RemoteAgentConfig {
            server_url: format!("http://{addr}"),
            model: "base-model".to_string(),
            stream: false,
            agent: AgentConfig {
                workspace: ws.0.clone(),
                max_turns: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut auto_approver = |_: &ApprovalRequest| ApprovalDecision::Approve;
        let final_session =
            run_agent_repl_with_approver(&cfg, &mut reader, &mut output_buf, &mut auto_approver)
                .expect("REPL failed");
        server.join().unwrap();

        let out_text = String::from_utf8(output_buf).unwrap();

        // Both /undo calls should have rolled back new.txt (deleted) and app.rs (restored to v1)
        assert!(!ws.0.join("new.txt").exists(), "new.txt should be deleted by /undo");
        assert_eq!(
            fs::read_to_string(&existing).unwrap(),
            "fn main() { println!(\"v1\"); }\n"
        );
        assert!(out_text.contains("removed newly created file"));
        assert!(out_text.contains("restored"));
        assert!(out_text.contains("switched model to 'adapter-lora-v2'"));
        assert!(out_text.contains("compacted"));
        assert!(out_text.contains("saved session"));
        assert!(out_text.contains("conversation history cleared"));
        assert!(out_text.contains("bye!"));

        // Saved session file must exist and contain compacted summary
        let loaded = AgentSession::load(&save_path).expect("load saved session");
        assert_eq!(loaded.model, "adapter-lora-v2");
        assert!(loaded
            .messages
            .iter()
            .any(|m| m
                .content
                .as_deref()
                .unwrap_or("")
                .contains("[Compacted Conversation Summary]")));

        // Verify live /model switch actually sent new model name to server on Req 2,
        // and /clear reset history before Req 3 (only system + "Fresh prompt")
        let reqs = captured_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 4);
        let req0 = parse_json(&reqs[0]).unwrap();
        assert_eq!(req0.get("model").and_then(JsonValue::as_str), Some("base-model"));
        let req2 = parse_json(&reqs[2]).unwrap();
        assert_eq!(
            req2.get("model").and_then(JsonValue::as_str),
            Some("adapter-lora-v2")
        );
        let req3 = parse_json(&reqs[3]).unwrap();
        let msgs3 = req3.get("messages").and_then(JsonValue::as_arr).unwrap();
        assert_eq!(msgs3.len(), 2);
        assert_eq!(
            msgs3[1].get("content").and_then(JsonValue::as_str),
            Some("Fresh prompt")
        );

        // Final session has system + Fresh prompt + Fresh after clear
        assert_eq!(final_session.messages.len(), 3);
    }
}
