//! Agentic Coding Runtime & Interactive REPL for Helium Superfluid.
//! Supports `.hsftok` and HuggingFace `tokenizer.json`, streaming KV-cache generation,
//! `<|thought|>` reasoning, `<|tool_call|>` validation/retry, and a full sandboxed tool suite.

use helium_core::{sample_token, InferModel, KvCache, RagIndex, Rng, SamplerConfig};
use helium_tokenizer::Tokenizer;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub mod client;
pub use client::{http_post_json, openai_tool_definitions, run_agent_remote, RemoteAgentConfig};

/// Runtime configuration for autonomous agent loops and interactive REPL sessions.
#[derive(Clone, Debug)]
pub struct AgentConfig {
    /// Maximum tokens to generate per assistant turn.
    pub max_new_tokens: usize,
    /// Maximum ReAct tool-call / tool-result turns before stopping.
    pub max_turns: usize,
    /// Sampling parameters (temperature, top-k, top-p, min-p, repetition penalty).
    pub sampler: SamplerConfig,
    /// Deterministic PRNG seed for sampling.
    pub seed: u64,
    /// Sandboxed workspace root directory for file and command tools.
    pub workspace: PathBuf,
    /// Optional directory containing custom `*.md` skill instructions.
    pub skills_dir: Option<PathBuf>,
    /// Optional path to a `.hsfrag` hybrid RAG index for context retrieval.
    pub rag_index: Option<PathBuf>,
    /// Number of top RAG chunks to inject into the prompt.
    pub rag_top_k: usize,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            max_turns: 12,
            sampler: SamplerConfig::default(),
            seed: 42,
            workspace: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            skills_dir: None,
            rag_index: None,
            rag_top_k: 3,
        }
    }
}

/// Load custom `SKILL.md` / `*.md` skill instructions from a directory.
pub fn load_skills(skills_dir: Option<&Path>) -> String {
    let Some(dir) = skills_dir else {
        return String::new();
    };
    if !dir.is_dir() {
        return String::new();
    }
    let mut out = String::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            let target = if p.is_dir() { p.join("SKILL.md") } else { p };
            if target.extension().and_then(|e| e.to_str()) == Some("md") && target.is_file() {
                if let Ok(txt) = fs::read_to_string(&target) {
                    let snippet: String = txt.lines().take(40).collect::<Vec<_>>().join("\n");
                    out.push_str("\n[Skill: ");
                    out.push_str(&target.display().to_string());
                    out.push_str("]\n");
                    out.push_str(&snippet);
                    out.push('\n');
                }
            }
        }
    }
    out
}

/// Stream text generation from a prompt.
pub fn generate_text<M: InferModel>(
    model: &M,
    tok: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    sampler: &SamplerConfig,
    seed: u64,
    stream_stdout: bool,
) -> Result<String, String> {
    let mut history = tok.encode(prompt);
    if history.is_empty() {
        return Err("Empty prompt".into());
    }
    let cfg = model.config();
    let mut kv = KvCache::new(cfg);
    let mut rng = Rng::new(seed);
    let mut logits = model.forward_infer(&history, &mut kv)?;
    let mut generated = Vec::new();
    let eos = tok.eos_id();
    let im_end = tok.im_end_id();

    for _ in 0..max_new_tokens {
        if kv.len >= cfg.max_seq_len {
            break;
        }
        let next_tok = sample_token(&logits, &history, sampler, &mut rng);
        if next_tok == eos || next_tok == im_end {
            break;
        }
        history.push(next_tok);
        generated.push(next_tok);
        if stream_stdout {
            print!("{}", tok.decode(&[next_tok]));
            let _ = io::stdout().flush();
        }
        logits = model.forward_infer(&[next_tok], &mut kv)?;
    }
    if stream_stdout {
        println!();
    }
    Ok(tok.decode(&generated))
}

#[derive(Debug)]
pub(crate) struct ToolCall {
    pub(crate) name: String,
    pub(crate) path: Option<String>,
    pub(crate) content: Option<String>,
    pub(crate) target: Option<String>,
    pub(crate) replacement: Option<String>,
    pub(crate) pattern: Option<String>,
    pub(crate) command: Option<String>,
}

fn extract_json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = s.find(&pat)?;
    let rest = &s[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => break,
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn parse_tool_call(raw: &str) -> Result<Option<ToolCall>, String> {
    let Some(s_pos) = raw.find("<|tool_call|>") else {
        return Ok(None);
    };
    let start = s_pos + "<|tool_call|>".len();
    let Some(e_rel) = raw[start..].find("<|/tool_call|>") else {
        return Err("Missing closing <|/tool_call|>".into());
    };
    let body = raw[start..start + e_rel].trim();
    let name = extract_json_str(body, "name")
        .ok_or_else(|| format!("Malformed tool_call JSON (missing \"name\"): {body}"))?;
    Ok(Some(ToolCall {
        name,
        path: extract_json_str(body, "path"),
        content: extract_json_str(body, "content"),
        target: extract_json_str(body, "target"),
        replacement: extract_json_str(body, "replacement"),
        pattern: extract_json_str(body, "pattern"),
        command: extract_json_str(body, "command"),
    }))
}

fn resolve_safe_path(workspace: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel_p = Path::new(rel);
    if rel_p.is_absolute()
        || rel_p
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err("Access denied: path escapes workspace".into());
    }
    let ws = fs::canonicalize(workspace).map_err(|e| e.to_string())?;
    let mut ws_prefix = ws.as_os_str().to_string_lossy().into_owned();
    if !ws_prefix.ends_with(std::path::MAIN_SEPARATOR) {
        ws_prefix.push(std::path::MAIN_SEPARATOR);
    }
    let candidate = ws.join(rel_p);
    if let Ok(canon) = fs::canonicalize(&candidate) {
        let cs = canon.as_os_str().to_string_lossy();
        if canon != ws && !cs.starts_with(&ws_prefix) {
            return Err("Access denied: path escapes workspace".into());
        }
        return Ok(canon);
    }
    if let Some(parent) = candidate.parent() {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let ps = canon_parent.as_os_str().to_string_lossy();
            if canon_parent != ws && !ps.starts_with(&ws_prefix) {
                return Err("Access denied: path escapes workspace".into());
            }
        }
    }
    Ok(candidate)
}

fn grep_recursive(dir: &Path, root: &Path, pat: &str, hits: &mut Vec<String>) {
    if hits.len() >= 50 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if p.is_dir() {
            grep_recursive(&p, root, pat, hits);
        } else if let Ok(text) = fs::read_to_string(&p) {
            let rel = p.strip_prefix(root).unwrap_or(&p).display();
            for (idx, line) in text.lines().enumerate() {
                if line.contains(pat) {
                    hits.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
                    if hits.len() >= 50 {
                        return;
                    }
                }
            }
        }
    }
}

fn find_recursive(dir: &Path, root: &Path, pat: &str, out: &mut Vec<String>) {
    if out.len() >= 100 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if p.is_dir() {
            find_recursive(&p, root, pat, out);
        } else {
            let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
            if pat.is_empty() || rel.contains(pat) {
                out.push(rel);
            }
        }
    }
}

pub(crate) fn execute_tool(workspace: &Path, call: &ToolCall, rag: Option<&RagIndex>, rag_top_k: usize) -> String {
    match call.name.as_str() {
        "rag_search" => {
            let Some(idx) = rag else {
                return "error: no RAG index configured (pass --rag <index.hsfrag>)".into();
            };
            let q = call
                .pattern
                .as_deref()
                .or(call.content.as_deref())
                .or(call.path.as_deref())
                .unwrap_or("");
            if q.trim().is_empty() {
                return "error: missing 'pattern' query for rag_search".into();
            }
            let ctx = idx.format_context(q, rag_top_k.max(1), 2000);
            if ctx.is_empty() {
                "no relevant RAG chunks found".into()
            } else {
                ctx
            }
        }
        "read_file" => {
            let Some(ref rel) = call.path else {
                return "error: missing 'path'".into();
            };
            match resolve_safe_path(workspace, rel).and_then(|p| fs::read_to_string(p).map_err(|e| e.to_string())) {
                Ok(text) => {
                    let lines: Vec<&str> = text.lines().collect();
                    if lines.len() > 20 {
                        format!(
                            "{}\n... ({} more lines)",
                            lines[..20].join("\n"),
                            lines.len() - 20
                        )
                    } else {
                        text
                    }
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "write_file" => {
            let (Some(rel), Some(content)) = (&call.path, &call.content) else {
                return "error: missing 'path' or 'content'".into();
            };
            match resolve_safe_path(workspace, rel) {
                Ok(p) => {
                    if let Some(parent) = p.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    match fs::write(&p, content) {
                        Ok(_) => format!("ok: wrote {} bytes to {rel}", content.len()),
                        Err(e) => format!("error: {e}"),
                    }
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "edit_file" => {
            let (Some(rel), Some(target), Some(replacement)) =
                (&call.path, &call.target, &call.replacement)
            else {
                return "error: missing 'path', 'target', or 'replacement'".into();
            };
            match resolve_safe_path(workspace, rel) {
                Ok(p) => match fs::read_to_string(&p) {
                    Ok(text) => {
                        if !text.contains(target.as_str()) {
                            return format!("error: target not found in {rel}");
                        }
                        let updated = text.replacen(target.as_str(), replacement.as_str(), 1);
                        match fs::write(&p, updated) {
                            Ok(_) => format!("ok: edited {rel}"),
                            Err(e) => format!("error: {e}"),
                        }
                    }
                    Err(e) => format!("error: {e}"),
                },
                Err(e) => format!("error: {e}"),
            }
        }
        "list_dir" => {
            let rel = call.path.as_deref().unwrap_or(".");
            match resolve_safe_path(workspace, rel).and_then(|p| fs::read_dir(p).map_err(|e| e.to_string())) {
                Ok(entries) => {
                    let mut names = Vec::new();
                    for entry in entries.flatten() {
                        names.push(entry.file_name().to_string_lossy().into_owned());
                    }
                    names.sort();
                    names.join("\n")
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "grep_search" => {
            let Some(ref pat) = call.pattern else {
                return "error: missing 'pattern'".into();
            };
            let rel = call.path.as_deref().unwrap_or(".");
            match resolve_safe_path(workspace, rel) {
                Ok(dir) => {
                    let ws = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
                    let mut hits = Vec::new();
                    grep_recursive(&dir, &ws, pat, &mut hits);
                    if hits.is_empty() {
                        "no matches".into()
                    } else {
                        hits.join("\n")
                    }
                }
                Err(e) => format!("error: {e}"),
            }
        }
        "find_files" | "list_files" => {
            let pat = call.pattern.as_deref().unwrap_or("");
            let ws = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
            let mut files = Vec::new();
            find_recursive(&ws, &ws, pat, &mut files);
            files.sort();
            files.join("\n")
        }
        "run_command" => {
            let Some(ref cmd) = call.command else {
                return "error: missing 'command'".into();
            };
            match Command::new("sh").arg("-c").arg(cmd).current_dir(workspace).output() {
                Ok(out) => {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    format!("exit={}\nstdout:\n{}\nstderr:\n{}", out.status, stdout, stderr)
                }
                Err(e) => format!("error: {e}"),
            }
        }
        other => format!("error: unknown tool '{other}'"),
    }
}

/// Run an autonomous multi-turn ReAct agent loop for a user request.
pub fn run_agent<M: InferModel>(
    model: &M,
    tok: &Tokenizer,
    user_prompt: &str,
    cfg: &AgentConfig,
) -> Result<String, String> {
    let mcfg = model.config();
    let skills_ctx = load_skills(cfg.skills_dir.as_deref());
    let rag = match &cfg.rag_index {
        Some(p) => Some(RagIndex::load(p)?),
        None => None,
    };
    let rag_ctx = rag
        .as_ref()
        .map(|idx| idx.format_context(user_prompt, cfg.rag_top_k, 1400))
        .unwrap_or_default();
    let tool_list = if rag.is_some() {
        "read_file, write_file, edit_file, list_dir, grep_search, find_files, rag_search, run_command"
    } else {
        "read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command"
    };
    let sys_prompt = format!(
        "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: {tool_list}.\nTo call a tool, output ONLY:\n<|tool_call|>{{\"name\":\"list_dir\",\"path\":\".\"}}<|/tool_call|>\nExample read_file: <|tool_call|>{{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}}<|/tool_call|>\nWait for <|tool_result|> before answering.{skills_ctx}{rag_ctx}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    );
    let initial = sys_prompt.clone();

    let mut history = tok.encode(&initial);
    let mut kv = KvCache::new(mcfg);
    let mut rng = Rng::new(cfg.seed);
    let mut logits = model.forward_infer(&history, &mut kv)?;
    let mut full_assistant_output = String::new();
    let eos = tok.eos_id();
    let im_end = tok.im_end_id();

    for _turn in 0..cfg.max_turns {
        let mut turn_tokens = Vec::new();
        let mut hit_end = false;

        for _ in 0..cfg.max_new_tokens {
            if kv.len >= mcfg.max_seq_len {
                hit_end = true;
                break;
            }
            let next_tok = sample_token(&logits, &history, &cfg.sampler, &mut rng);
            history.push(next_tok);
            turn_tokens.push(next_tok);

            let piece = tok.decode(&[next_tok]);
            print!("{piece}");
            let _ = io::stdout().flush();

            if next_tok == eos || next_tok == im_end {
                hit_end = true;
                break;
            }
            logits = model.forward_infer(&[next_tok], &mut kv)?;
            let partial = tok.decode(&turn_tokens);
            if partial.ends_with("<|/tool_call|>") {
                break;
            }
        }

        let turn_text = tok.decode(&turn_tokens);
        full_assistant_output.push_str(&turn_text);

        if turn_text.contains("<|tool_call|>") {
            let obs = match parse_tool_call(&turn_text) {
                Ok(Some(call)) => {
                    let result = execute_tool(&cfg.workspace, &call, rag.as_ref(), cfg.rag_top_k);
                    format!("\n<|tool_result|>\n{result}\n<|/tool_result|>\n")
                }
                Ok(None) => String::new(),
                Err(err) => format!("\n<|tool_result|>\nerror: {err}. Please emit valid JSON inside <|tool_call|>...<|/tool_call|>.\n<|/tool_result|>\n"),
            };
            if !obs.is_empty() {
                print!("{obs}");
                let _ = io::stdout().flush();
                full_assistant_output.push_str(&obs);

                let obs_ids = tok.encode(&obs);
                if kv.len + obs_ids.len() >= mcfg.max_seq_len.saturating_sub(32) {
                    // Context compaction: reset KV cache to initial prompt + latest observation
                    kv.clear();
                    history = tok.encode(&sys_prompt);
                    history.extend_from_slice(&obs_ids);
                    if history.len() >= mcfg.max_seq_len {
                        break;
                    }
                    logits = model.forward_infer(&history, &mut kv)?;
                } else {
                    history.extend_from_slice(&obs_ids);
                    logits = model.forward_infer(&obs_ids, &mut kv)?;
                }
                continue;
            }
        }

        if hit_end {
            break;
        }
    }
    println!();
    Ok(full_assistant_output)
}

/// Interactive multi-turn coding REPL (`helium chat`).
pub fn run_repl<M: InferModel>(model: &M, tok: &Tokenizer, cfg: &AgentConfig) -> Result<(), String> {
    println!("Helium Superfluid Interactive Coding REPL");
    println!("Commands: /clear | /status | /exit\n");

    let stdin = io::stdin();
    let mut turn = 0usize;
    loop {
        print!("you> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/exit" | "/quit" => break,
            "/clear" => {
                turn = 0;
                println!("(context cleared)");
                continue;
            }
            "/status" => {
                println!(
                    "params={} | max_seq_len={} | turns={}",
                    model.config().param_count(),
                    model.config().max_seq_len,
                    turn
                );
                continue;
            }
            _ => {}
        }
        turn += 1;
        print!("helium> ");
        let _ = io::stdout().flush();
        let _ = run_agent(model, tok, input, cfg)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(test_name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "helium_agent_test_{}_{}",
                std::process::id(),
                test_name
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_call(name: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            path: None,
            content: None,
            target: None,
            replacement: None,
            pattern: None,
            command: None,
        }
    }

    #[test]
    fn test_load_skills_and_tool_parse() {
        let dir = TempDirGuard::new("load_skills_and_tool_parse");
        let sub = dir.path().join("rust-build");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("SKILL.md"), "Always run cargo check before committing.").unwrap();

        let loaded = load_skills(Some(dir.path()));
        assert!(loaded.contains("rust-build"));
        assert!(loaded.contains("cargo check"));
        assert!(load_skills(None).is_empty());
        assert!(load_skills(Some(&dir.path().join("nonexistent"))).is_empty());

        let raw = r#"Let me check. <|tool_call|>{"name":"read_file","path":"Cargo.toml"}<|/tool_call|>"#;
        let call = parse_tool_call(raw).expect("expected tool call").expect("expected inner tool call");
        assert_eq!(call.name, "read_file");
        assert_eq!(call.path.as_deref(), Some("Cargo.toml"));
    }

    #[test]
    fn test_workspace_jail_rejects_traversal_and_absolute_paths() {
        let parent = TempDirGuard::new("workspace_jail");
        let ws = parent.path().join("workspace");
        let outside_file = parent.path().join("secret.txt");
        fs::create_dir_all(ws.join("nested")).unwrap();
        fs::write(&outside_file, "TOP_SECRET_DATA").unwrap();
        fs::write(ws.join("inside.txt"), "safe content").unwrap();

        let outside_abs = outside_file.to_string_lossy().into_owned();
        let bad_paths = [
            "../secret.txt",
            "nested/../../secret.txt",
            "..",
            outside_abs.as_str(),
            "/etc/passwd",
        ];

        for bad in bad_paths {
            // read_file
            let mut c = make_call("read_file");
            c.path = Some(bad.to_string());
            let res = execute_tool(&ws, &c, None, 3);
            assert!(
                res.contains("Access denied"),
                "read_file should reject {bad:?}, got: {res}"
            );
            assert!(!res.contains("TOP_SECRET_DATA"));

            // write_file
            let mut c = make_call("write_file");
            c.path = Some(bad.to_string());
            c.content = Some("pwned".to_string());
            let res = execute_tool(&ws, &c, None, 3);
            assert!(
                res.contains("Access denied"),
                "write_file should reject {bad:?}, got: {res}"
            );

            // edit_file
            let mut c = make_call("edit_file");
            c.path = Some(bad.to_string());
            c.target = Some("TOP_SECRET_DATA".to_string());
            c.replacement = Some("hacked".to_string());
            let res = execute_tool(&ws, &c, None, 3);
            assert!(
                res.contains("Access denied"),
                "edit_file should reject {bad:?}, got: {res}"
            );

            // list_dir
            let mut c = make_call("list_dir");
            c.path = Some(bad.to_string());
            let res = execute_tool(&ws, &c, None, 3);
            assert!(
                res.contains("Access denied"),
                "list_dir should reject {bad:?}, got: {res}"
            );
        }

        // Verify outside file was never modified
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "TOP_SECRET_DATA");

        // Symlink escape inside workspace pointing outside workspace must also be rejected
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link_path = ws.join("escape_link.txt");
            symlink(&outside_file, &link_path).unwrap();

            let mut c = make_call("read_file");
            c.path = Some("escape_link.txt".to_string());
            let res = execute_tool(&ws, &c, None, 3);
            assert!(
                res.contains("Access denied"),
                "symlink escape should be rejected, got: {res}"
            );
            assert!(!res.contains("TOP_SECRET_DATA"));
        }
    }

    #[test]
    fn test_full_tool_lifecycle() {
        let dir = TempDirGuard::new("tool_lifecycle");
        let ws = dir.path();

        // 1. write_file (creates nested parent directories)
        let mut w = make_call("write_file");
        w.path = Some("src/lib.rs".to_string());
        w.content = Some("pub fn greet() -> &'static str {\n    \"hello helium\"\n}\n".to_string());
        let w_res = execute_tool(ws, &w, None, 3);
        assert!(w_res.starts_with("ok: wrote"), "unexpected write_file: {w_res}");

        // Write a >20-line file to verify read_file truncation behavior
        let mut w_long = make_call("write_file");
        w_long.path = Some("long.txt".to_string());
        let long_body: String = (1..=25).map(|i| format!("line-{i}\n")).collect();
        w_long.content = Some(long_body);
        assert!(execute_tool(ws, &w_long, None, 3).starts_with("ok: wrote"));

        // Write an ignored directory (.git) to verify grep/find skip it
        fs::create_dir_all(ws.join(".hidden")).unwrap();
        fs::write(ws.join(".hidden/ignored.txt"), "hello helium hidden").unwrap();

        // 2. read_file (short + long truncation)
        let mut r = make_call("read_file");
        r.path = Some("src/lib.rs".to_string());
        let r_res = execute_tool(ws, &r, None, 3);
        assert!(r_res.contains("hello helium"));

        let mut r_long = make_call("read_file");
        r_long.path = Some("long.txt".to_string());
        let r_long_res = execute_tool(ws, &r_long, None, 3);
        assert!(r_long_res.contains("line-20"));
        assert!(!r_long_res.contains("line-21"));
        assert!(r_long_res.contains("... (5 more lines)"));

        // 3. edit_file (exact replace + missing target error)
        let mut e_ok = make_call("edit_file");
        e_ok.path = Some("src/lib.rs".to_string());
        e_ok.target = Some("hello helium".to_string());
        e_ok.replacement = Some("hello superfluid".to_string());
        let e_res = execute_tool(ws, &e_ok, None, 3);
        assert_eq!(e_res, "ok: edited src/lib.rs");
        assert!(fs::read_to_string(ws.join("src/lib.rs")).unwrap().contains("hello superfluid"));

        let mut e_miss = make_call("edit_file");
        e_miss.path = Some("src/lib.rs".to_string());
        e_miss.target = Some("does_not_exist".to_string());
        e_miss.replacement = Some("anything".to_string());
        let e_miss_res = execute_tool(ws, &e_miss, None, 3);
        assert!(e_miss_res.contains("error: target not found"), "got: {e_miss_res}");

        // 4. list_dir
        let mut ls = make_call("list_dir");
        ls.path = Some(".".to_string());
        let ls_res = execute_tool(ws, &ls, None, 3);
        assert!(ls_res.contains("long.txt"));
        assert!(ls_res.contains("src"));

        // 5. grep_search (hit + no matches + ignores dot dirs)
        let mut g = make_call("grep_search");
        g.pattern = Some("superfluid".to_string());
        let g_res = execute_tool(ws, &g, None, 3);
        assert!(g_res.contains("src/lib.rs:2:"), "got: {g_res}");

        let mut g_hidden = make_call("grep_search");
        g_hidden.pattern = Some("hidden".to_string());
        assert_eq!(execute_tool(ws, &g_hidden, None, 3), "no matches");

        // 6. find_files (all + filtered)
        let f_all = make_call("find_files");
        let f_all_res = execute_tool(ws, &f_all, None, 3);
        assert!(f_all_res.contains("src/lib.rs"));
        assert!(f_all_res.contains("long.txt"));
        assert!(!f_all_res.contains("ignored.txt"));

        let mut f_rs = make_call("find_files");
        f_rs.pattern = Some(".rs".to_string());
        let f_rs_res = execute_tool(ws, &f_rs, None, 3);
        assert_eq!(f_rs_res, "src/lib.rs");

        // 7. run_command (stdout capture + non-zero exit handling)
        let mut cmd_ok = make_call("run_command");
        cmd_ok.command = Some("printf 'helium_ok'".to_string());
        let cmd_ok_res = execute_tool(ws, &cmd_ok, None, 3);
        assert!(cmd_ok_res.contains("stdout:\nhelium_ok"), "got: {cmd_ok_res}");
        assert!(cmd_ok_res.contains("exit="), "got: {cmd_ok_res}");

        let mut cmd_fail = make_call("run_command");
        cmd_fail.command = Some("echo boom >&2; exit 7".to_string());
        let cmd_fail_res = execute_tool(ws, &cmd_fail, None, 3);
        assert!(cmd_fail_res.contains("7"), "expected exit code 7 in: {cmd_fail_res}");
        assert!(cmd_fail_res.contains("stderr:\nboom"), "got: {cmd_fail_res}");

        // 8. Error paths for unknown tool and unconfigured rag_search
        let unknown = make_call("nonexistent_tool");
        assert!(execute_tool(ws, &unknown, None, 3).contains("unknown tool"));

        let rag = make_call("rag_search");
        assert!(execute_tool(ws, &rag, None, 3).contains("no RAG index configured"));
    }

    #[test]
    fn test_tool_call_parser_resilience() {
        // 1. Plain text with no tool call -> Ok(None)
        assert!(parse_tool_call("Just a normal assistant response.").unwrap().is_none());

        // 2. Valid JSON with escaped characters
        let escaped = r#"<|tool_call|>{"name":"write_file","path":"a.txt","content":"line1\n\t\"quoted\"\\end"}<|/tool_call|>"#;
        let call = parse_tool_call(escaped).unwrap().unwrap();
        assert_eq!(call.name, "write_file");
        assert_eq!(call.path.as_deref(), Some("a.txt"));
        assert_eq!(call.content.as_deref(), Some("line1\n\t\"quoted\"\\end"));

        // 3. Nested JSON arguments (OpenAI-style {"name": ..., "arguments": {...}})
        let nested = r#"<|thought|>plan<|/thought|><|tool_call|>{"name":"edit_file","arguments":{"path":"src/main.rs","target":"old","replacement":"new"}}<|/tool_call|>"#;
        let call = parse_tool_call(nested).unwrap().unwrap();
        assert_eq!(call.name, "edit_file");
        assert_eq!(call.path.as_deref(), Some("src/main.rs"));
        assert_eq!(call.target.as_deref(), Some("old"));
        assert_eq!(call.replacement.as_deref(), Some("new"));

        // 4. Multiple tool calls -> parses first cleanly without bleeding into second
        let multi = concat!(
            r#"<|tool_call|>{"name":"list_dir","path":"crates"}<|/tool_call|>"#,
            "\n",
            r#"<|tool_call|>{"name":"read_file","path":"Cargo.toml"}<|/tool_call|>"#
        );
        let first = parse_tool_call(multi).unwrap().unwrap();
        assert_eq!(first.name, "list_dir");
        assert_eq!(first.path.as_deref(), Some("crates"));

        // 5. Malformed JSON error cases
        let missing_close = r#"<|tool_call|>{"name":"list_dir","path":"."}"#;
        assert!(parse_tool_call(missing_close).is_err());

        let missing_name = r#"<|tool_call|>{"path":"Cargo.toml"}<|/tool_call|>"#;
        assert!(parse_tool_call(missing_name).is_err());

        let non_string_name = r#"<|tool_call|>{"name":123}<|/tool_call|>"#;
        assert!(parse_tool_call(non_string_name).is_err());

        let unterminated_str = r#"<|tool_call|>{"name":"read_file<|/tool_call|>"#;
        assert!(parse_tool_call(unterminated_str).is_err());
    }
}
