//! Agentic Coding Runtime & Interactive REPL for Helium Superfluid.
//! Supports `.hsftok` and HuggingFace `tokenizer.json`, streaming KV-cache generation,
//! `<|thought|>` reasoning, `<|tool_call|>` validation/retry, and a full sandboxed tool suite.

use helium_core::{sample_token, InferModel, KvCache, RagIndex, Rng, SamplerConfig};
use helium_tokenizer::Tokenizer;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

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
struct ToolCall {
    name: String,
    path: Option<String>,
    content: Option<String>,
    target: Option<String>,
    replacement: Option<String>,
    pattern: Option<String>,
    command: Option<String>,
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

fn execute_tool(workspace: &Path, call: &ToolCall, rag: Option<&RagIndex>, rag_top_k: usize) -> String {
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
        "find_files" => {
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

    #[test]
    fn test_load_skills_and_tool_parse() {
        let dir = std::env::temp_dir().join("helium_test_skills_dir");
        let sub = dir.join("rust-build");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("SKILL.md"), "Always run cargo check before committing.").unwrap();

        let loaded = load_skills(Some(&dir));
        assert!(loaded.contains("rust-build"));
        assert!(loaded.contains("cargo check"));
        let _ = std::fs::remove_dir_all(&dir);

        let raw = r#"Let me check. <|tool_call|>{"name":"read_file","path":"Cargo.toml"}<|/tool_call|>"#;
        let call = parse_tool_call(raw).expect("expected tool call").expect("expected inner tool call");
        assert_eq!(call.name, "read_file");
        assert_eq!(call.path.as_deref(), Some("Cargo.toml"));
    }
}
