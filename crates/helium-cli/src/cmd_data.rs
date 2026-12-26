//! Data preparation, tokenization, CPT packing, RAG indexing/querying, and benchmark fetching commands.

use crate::args::{get_arg, has_flag, load_tokenizer_from_args};
use crate::bench;
use helium_core::json::{parse_json, JsonValue};
use helium_core::RagIndex;
use helium_tokenizer::{BpeTokenizer, Tokenizer};
use helium_train::{collect_corpus_text, pack_cpt_corpus, CptPackConfig, TokenDataset};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);
    let vocab_size: usize = get_arg(args, "--vocab-size")
        .unwrap_or_else(|| "2048".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let sample_mb: usize = get_arg(args, "--sample-mb")
        .unwrap_or_else(|| "32".into())
        .parse()
        .map_err(|e| format!("--sample-mb: {e}"))?;
    println!("Collecting a balanced {sample_mb} MB sample from {}...", data_path.display());
    let text = helium_train::collect_corpus_text_balanced(&data_path, sample_mb * 1024 * 1024)?;
    println!("Training byte-level BPE tokenizer (target vocab_size={vocab_size}) on {} bytes...", text.len());
    let t0 = Instant::now();
    let tok = BpeTokenizer::train(&text, vocab_size);
    tok.save(&out_path)?;
    println!(
        "Saved tokenizer (vocab_size={}, {} merges) to {} in {:.2}s",
        tok.vocab_size(),
        tok.merges.len(),
        out_path.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

pub fn cmd_prepare(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);

    let tok = Tokenizer::load_auto(&tok_path)?;
    let max_mb: usize = get_arg(args, "--max-mb")
        .unwrap_or_else(|| "2048".into())
        .parse()
        .map_err(|e| format!("--max-mb: {e}"))?;
    let text = collect_corpus_text(&data_path, max_mb * 1024 * 1024)?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let t0 = Instant::now();
    let ids = tok.encode_parallel(&text, threads);
    println!(
        "Encoded {:.1} MB -> {} tokens ({:.2} bytes/token) in {:.1}s using {threads} threads",
        text.len() as f64 / 1e6,
        ids.len(),
        text.len() as f64 / ids.len().max(1) as f64,
        t0.elapsed().as_secs_f32()
    );
    let ds = TokenDataset { tokens: ids };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    ds.save_bin(&out_path)?;
    println!("Prepared {} tokens -> {}", ds.tokens.len(), out_path.display());
    Ok(())
}

pub fn cmd_pack_cpt(args: &[String]) -> Result<(), String> {
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <cpt.bin>")?);
    let tok = load_tokenizer_from_args(args)?;
    let cfg = CptPackConfig {
        code_dir: get_arg(args, "--data").map(PathBuf::from),
        packs_jsonl: get_arg(args, "--packs").map(PathBuf::from),
        rag_index: get_arg(args, "--rag").map(PathBuf::from),
        rag_top_k: get_arg(args, "--rag-top-k")
            .and_then(|v| v.parse().ok())
            .unwrap_or(2),
        ic_cpt_order: !has_flag(args, "--no-ic-cpt"),
        normalize_hex: !has_flag(args, "--raw-hex"),
        ..Default::default()
    };
    let t0 = Instant::now();
    let (ds, doc_count) = pack_cpt_corpus(&cfg, &tok)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    ds.save_bin(&out_path)?;
    println!(
        "[Helium Pack-CPT] packed {} causal docs -> {} tokens ({}) in {:.2}s",
        doc_count,
        ds.tokens.len(),
        out_path.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn json_escape_str(s: &str) -> String {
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

pub(crate) fn parse_embed_server_url(url: &str) -> Result<(String, String), String> {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.starts_with("https://") {
        return Err("HTTPS is not supported for --embed-server (use http://host:port)".into());
    }
    let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    if without_scheme.is_empty() {
        return Err("Empty --embed-server URL".into());
    }
    let (host_port, path) = match without_scheme.find('/') {
        Some(idx) => {
            let hp = &without_scheme[..idx];
            let p = &without_scheme[idx..];
            let target = if p.ends_with("/v1/embeddings") {
                p.to_string()
            } else {
                format!("{p}/v1/embeddings")
            };
            (hp.to_string(), target)
        }
        None => (without_scheme.to_string(), "/v1/embeddings".to_string()),
    };
    if host_port.is_empty() {
        return Err(format!("Invalid --embed-server host in '{url}'"));
    }
    Ok((host_port, path))
}

pub(crate) fn fetch_embedding_http(server_url: &str, input: &str) -> Result<Vec<f32>, String> {
    let (host_port, path) = parse_embed_server_url(server_url)?;
    let mut stream = TcpStream::connect(&host_port)
        .map_err(|e| format!("Failed to connect to embed server {host_port}: {e}"))?;

    let body = format!(
        "{{\"model\":\"helium\",\"input\":\"{}\"}}",
        json_escape_str(input)
    );
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Failed to send request to {host_port}: {e}"))?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("Failed to read response from {host_port}: {e}"))?;

    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("Malformed HTTP response from {host_port}"))?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!(
            "Embed server returned {status_line}: {}",
            resp_body.trim()
        ));
    }

    let j = parse_json(resp_body).map_err(|e| format!("Invalid JSON from embed server: {e}"))?;
    let emb_arr = j
        .get("data")
        .and_then(JsonValue::as_arr)
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("embedding"))
        .and_then(JsonValue::as_arr)
        .ok_or("Missing data[0].embedding in /v1/embeddings response")?;
    if emb_arr.is_empty() {
        return Err("Empty embedding vector returned by embed server".into());
    }
    let mut vec = Vec::with_capacity(emb_arr.len());
    for v in emb_arr {
        let f = v
            .as_f64()
            .ok_or("Non-numeric element in /v1/embeddings vector")? as f32;
        vec.push(f);
    }
    Ok(vec)
}

pub fn cmd_rag(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    match sub {
        "index" => {
            let data = PathBuf::from(get_arg(&args[1..], "--data").ok_or("Missing --data <path>")?);
            let out = PathBuf::from(get_arg(&args[1..], "--out").ok_or("Missing --out <index.hsfrag>")?);
            let max_chars: usize = get_arg(&args[1..], "--chunk-chars")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1600);
            let embed_server = get_arg(&args[1..], "--embed-server");
            let t0 = Instant::now();
            let idx = if let Some(ref server_url) = embed_server {
                RagIndex::build_from_path_with_embedder(&data, max_chars, |text| {
                    fetch_embedding_http(server_url, text)
                })?
            } else {
                RagIndex::build_from_path(&data, max_chars)?
            };
            idx.save(&out)?;
            if idx.has_neural_embeddings() {
                println!(
                    "[Helium RAG] indexed {} chunks (neural embed_dim={}) from {} -> {} in {:.2}s",
                    idx.chunks.len(),
                    idx.embed_dim(),
                    data.display(),
                    out.display(),
                    t0.elapsed().as_secs_f32()
                );
            } else {
                println!(
                    "[Helium RAG] indexed {} chunks from {} -> {} in {:.2}s",
                    idx.chunks.len(),
                    data.display(),
                    out.display(),
                    t0.elapsed().as_secs_f32()
                );
            }
            Ok(())
        }
        "query" => {
            let idx_path = PathBuf::from(
                get_arg(&args[1..], "--index")
                    .or_else(|| get_arg(&args[1..], "--rag"))
                    .ok_or("Missing --index <index.hsfrag>")?,
            );
            let query = get_arg(&args[1..], "--query").ok_or("Missing --query <text>")?;
            let top_k: usize = get_arg(&args[1..], "--top-k")
                .and_then(|v| v.parse().ok())
                .unwrap_or(5);
            let embed_server = get_arg(&args[1..], "--embed-server");
            let idx = RagIndex::load(&idx_path)?;
            let hits = if let Some(ref server_url) = embed_server {
                idx.search_with_embedder(
                    &query,
                    |q| fetch_embedding_http(server_url, q),
                    top_k,
                )?
            } else {
                idx.search(&query, top_k)
            };
            println!(
                "[Helium RAG] {} hits (out of {} indexed chunks):",
                hits.len(),
                idx.chunks.len()
            );
            for (rank, h) in hits.iter().enumerate() {
                println!(
                    "\n#{} score={:.3} (bm25={:.2}, dense={:.2}) | {}:L{}-L{} [{}]\n{}",
                    rank + 1,
                    h.score,
                    h.bm25_score,
                    h.dense_score,
                    h.chunk.source,
                    h.chunk.start_line,
                    h.chunk.end_line,
                    h.chunk.symbol,
                    h.chunk.text
                );
            }
            Ok(())
        }
        _ => Err("Usage: `helium rag index --data <path> --out <idx.hsfrag> [--embed-server http://host:port]` or `helium rag query --index <idx.hsfrag> --query <text> [--embed-server http://host:port]`".into()),
    }
}

pub fn cmd_fetch_bench(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| "artifacts/bench".into()));
    let limit: usize = get_arg(args, "--limit")
        .unwrap_or_else(|| "1000".into())
        .parse()
        .map_err(|e| format!("--limit: {e}"))?;
    bench::cmd_fetch_bench(&out, get_arg(args, "--tasks").as_deref(), limit)
}

// ============================================================================
// `helium pull <hf-repo> [file.gguf]` — Zero-Dependency HuggingFace GGUF Pull
// ============================================================================

pub(crate) fn validate_hf_repo(repo: &str) -> Result<(), String> {
    if repo.is_empty() || repo.contains("..") || repo.starts_with('/') {
        return Err(format!("Invalid HuggingFace repo '{repo}' (expected <org>/<name>)"));
    }
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(format!("Invalid HuggingFace repo '{repo}' (expected <org>/<name>)"));
    }
    Ok(())
}

pub(crate) fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

pub(crate) fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

pub(crate) fn hf_resolve_url(endpoint: &str, repo: &str, rev: &str, file: &str) -> String {
    format!("{}/{}/resolve/{}/{}", endpoint.trim_end_matches('/'), repo, rev, file)
}

pub(crate) fn hf_tree_api_url(endpoint: &str, repo: &str, rev: &str) -> String {
    format!("{}/api/models/{}/tree/{}", endpoint.trim_end_matches('/'), repo, rev)
}

pub(crate) fn default_gguf_cache_path(repo: &str, file: &str) -> PathBuf {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let slug = repo.replace('/', "--");
    let fname = Path::new(file)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(file);
    home.join(".cache")
        .join("helium")
        .join("models")
        .join(slug)
        .join(fname)
}

pub(crate) fn resolve_pull_dest(repo: &str, file: &str, out_override: Option<&str>) -> PathBuf {
    match out_override {
        Some(out) => {
            let p = PathBuf::from(out);
            if p.is_dir() || out.ends_with('/') || out.ends_with(std::path::MAIN_SEPARATOR) {
                let fname = Path::new(file)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(file);
                p.join(fname)
            } else {
                p
            }
        }
        None => default_gguf_cache_path(repo, file),
    }
}

pub(crate) fn parse_hf_tree_gguf_files(json_str: &str) -> Result<Vec<(String, u64)>, String> {
    let val = helium_core::json::parse_json(json_str)?;
    let arr = val
        .as_arr()
        .ok_or("Unexpected HuggingFace API response (expected JSON array)")?;
    let mut files = Vec::new();
    for item in arr {
        let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
            continue;
        };
        if !path.to_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_f64())
            .or_else(|| item.get("size").and_then(|v| v.as_f64()))
            .unwrap_or(0.0) as u64;
        files.push((path.to_string(), size));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

pub(crate) fn select_best_gguf(files: &[(String, u64)]) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let score = |name: &str| -> u32 {
        let low = name.to_lowercase();
        let split_penalty = if low.contains("-00001-of-") || low.contains("-00002-of-") {
            100
        } else {
            0
        };
        let rank = if low.contains("q4_k_m") {
            0
        } else if low.contains("q4_k_s") {
            1
        } else if low.contains("q4_k") {
            2
        } else if low.contains("q4_0") {
            3
        } else if low.contains("q5_k_m") {
            4
        } else if low.contains("q8_0") {
            5
        } else if low.contains("q6_k") {
            6
        } else {
            20
        };
        rank + split_penalty
    };
    files
        .iter()
        .min_by_key(|(name, _)| score(name))
        .map(|(name, _)| name.clone())
}

fn is_valid_gguf_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == *b"GGUF"
}

fn curl_fetch_text(url: &str, token: Option<&str>) -> Result<String, String> {
    let mut child = Command::new("curl")
        .args(["-sS", "-L", "--fail", "--connect-timeout", "30", "-K", "-"])
        .arg(url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to launch curl: {e}"))?;
    {
        let mut sin = child.stdin.take().ok_or("curl stdin unavailable")?;
        if let Some(t) = token {
            let _ = writeln!(sin, "header = \"Authorization: Bearer {}\"", t.replace('"', ""));
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "curl {} failed ({}): {}",
            url,
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| format!("Invalid UTF-8 response from {url}: {e}"))
}

fn curl_download_gguf(url: &str, dest: &Path, token: Option<&str>) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
    }
    let part = dest.with_file_name(format!(
        "{}.part",
        dest.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
    ));

    let mut child = Command::new("curl")
        .args([
            "-L",
            "--fail",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "30",
            "-C",
            "-",
            "-#",
            "-K",
            "-",
            "-o",
        ])
        .arg(&part)
        .arg(url)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("Failed to launch curl: {e}"))?;
    {
        let mut sin = child.stdin.take().ok_or("curl stdin unavailable")?;
        if let Some(t) = token {
            let _ = writeln!(sin, "header = \"Authorization: Bearer {}\"", t.replace('"', ""));
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        // `-C -` on an already complete `.part` returns HTTP 416: accept it if GGUF magic validates.
        if is_valid_gguf_file(&part) {
            fs::rename(&part, dest).map_err(|e| e.to_string())?;
            return Ok(());
        }
        return Err(format!("curl download failed ({status}) for {url}"));
    }
    if !is_valid_gguf_file(&part) {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "Downloaded file from {url} is not a valid GGUF binary (missing 'GGUF' magic header)"
        ));
    }
    fs::rename(&part, dest).map_err(|e| format!("Failed to move {} -> {}: {e}", part.display(), dest.display()))?;
    Ok(())
}

fn format_bytes_human(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn cmd_pull(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--out" || a == "--rev" {
            i += 2;
            continue;
        }
        if a.starts_with("--") {
            i += 1;
            continue;
        }
        positional.push(args[i].clone());
        i += 1;
    }

    let repo = positional.first().ok_or(
        "Usage: helium pull <hf-repo> [file.gguf] [--auto] [--out <path>] [--rev main] [--force]",
    )?;
    validate_hf_repo(repo)?;

    let rev = get_arg(args, "--rev").unwrap_or_else(|| "main".into());
    let out_override = get_arg(args, "--out");
    let auto_pick = has_flag(args, "--auto");
    let force = has_flag(args, "--force");
    let endpoint = hf_endpoint();
    let token = hf_token();

    let file = if let Some(f) = positional.get(1) {
        if f.contains("..") || f.starts_with('/') {
            return Err(format!("Refusing suspicious file path '{f}'"));
        }
        f.clone()
    } else {
        let api_url = hf_tree_api_url(&endpoint, repo, &rev);
        println!("[Helium Pull] listing GGUF files in {repo} ({rev})...");
        let body = curl_fetch_text(&api_url, token.as_deref())?;
        let ggufs = parse_hf_tree_gguf_files(&body)?;
        if ggufs.is_empty() {
            return Err(format!("No .gguf files found in {repo} (rev={rev})"));
        }
        if auto_pick {
            let best = select_best_gguf(&ggufs).ok_or("No suitable .gguf file found")?;
            println!("[Helium Pull] --auto selected: {best}");
            best
        } else {
            println!("Available GGUF files in {repo}:");
            for (idx, (name, size)) in ggufs.iter().enumerate() {
                if *size > 0 {
                    println!("  {:2}. {:<58} ({})", idx + 1, name, format_bytes_human(*size));
                } else {
                    println!("  {:2}. {}", idx + 1, name);
                }
            }
            let suggested = select_best_gguf(&ggufs).unwrap_or_else(|| ggufs[0].0.clone());
            println!("\nDownload one with:");
            println!("  helium pull {repo} {suggested}");
            println!("  helium pull {repo} --auto");
            return Ok(());
        }
    };

    let dest = resolve_pull_dest(repo, &file, out_override.as_deref());
    let url = hf_resolve_url(&endpoint, repo, &rev, &file);

    if !force && is_valid_gguf_file(&dest) {
        let sz = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        println!(
            "[Helium Pull] already cached: {} ({})",
            dest.display(),
            format_bytes_human(sz)
        );
    } else {
        println!("[Helium Pull] downloading {url}");
        println!("[Helium Pull] destination -> {}", dest.display());
        let t0 = Instant::now();
        curl_download_gguf(&url, &dest, token.as_deref())?;
        let sz = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        println!(
            "[Helium Pull] downloaded {} ({}) in {:.1}s",
            dest.display(),
            format_bytes_human(sz),
            t0.elapsed().as_secs_f32()
        );
    }

    println!("\nReady to run:");
    println!(
        "  helium generate --gguf {} --prompt \"Explain what a mutex is in Rust in two sentences:\" --max-tokens 128",
        dest.display()
    );
    println!("  helium chat     --gguf {}", dest.display());
    Ok(())
}

// ============================================================================
// `helium fetch-data` — Zero-Python HuggingFace Dataset Fetcher & Shard Packer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DatasetSpec {
    pub dataset: String,
    pub config: String,
    pub split: String,
    pub column: String,
    pub is_sft_messages: bool,
}

pub(crate) fn resolve_dataset_preset(
    name: &str,
    config_override: Option<&str>,
    split_override: Option<&str>,
    col_override: Option<&str>,
    force_sft_jsonl: bool,
) -> DatasetSpec {
    let (ds, cfg, split, col, sft) = match name.to_lowercase().as_str() {
        "tinystories" | "tiny-stories" => (
            "roneneldan/TinyStories",
            "default",
            "train",
            "text",
            false,
        ),
        "fineweb-edu" | "fineweb" => (
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            "train",
            "text",
            false,
        ),
        "cosmopedia" | "cosmopedia-v2" => (
            "HuggingFaceTB/smollm-corpus",
            "cosmopedia-v2",
            "train",
            "text",
            false,
        ),
        "python-edu" => (
            "HuggingFaceTB/smollm-corpus",
            "python-edu",
            "train",
            "text",
            false,
        ),
        "smoltalk" => (
            "HuggingFaceTB/smoltalk",
            "all",
            "train",
            "messages",
            true,
        ),
        _ => (name, "default", "train", "text", false),
    };
    DatasetSpec {
        dataset: ds.to_string(),
        config: config_override.unwrap_or(cfg).to_string(),
        split: split_override.unwrap_or(split).to_string(),
        column: col_override.unwrap_or(col).to_string(),
        is_sft_messages: force_sft_jsonl || sft,
    }
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

pub(crate) fn parse_hf_rows_response(
    json_str: &str,
    column: &str,
    is_sft_messages: bool,
) -> Result<(Vec<String>, usize), String> {
    let val = parse_json(json_str)?;
    let rows = val
        .get("rows")
        .and_then(JsonValue::as_arr)
        .ok_or_else(|| "Unexpected datasets-server response (missing 'rows' array)".to_string())?;
    let mut out = Vec::with_capacity(rows.len());
    for entry in rows {
        let Some(row) = entry.get("row") else {
            continue;
        };
        if is_sft_messages {
            let Some(msgs) = row.get(column).and_then(JsonValue::as_arr) else {
                continue;
            };
            let mut parts = Vec::with_capacity(msgs.len());
            for m in msgs {
                let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("");
                let content = m.get("content").and_then(JsonValue::as_str).unwrap_or("");
                if !role.is_empty() && !content.is_empty() {
                    parts.push(format!(
                        "{{\"role\":\"{}\",\"content\":\"{}\"}}",
                        json_escape_str(role),
                        json_escape_str(content)
                    ));
                }
            }
            if !parts.is_empty() {
                out.push(format!("{{\"messages\":[{}]}}", parts.join(",")));
            }
        } else if let Some(text) = row.get(column).and_then(JsonValue::as_str) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    Ok((out, rows.len()))
}

pub fn cmd_fetch_data(args: &[String]) -> Result<(), String> {
    let ds_arg = get_arg(args, "--dataset")
        .ok_or("Missing --dataset <tinystories|fineweb-edu|cosmopedia|smoltalk|org/repo>")?;
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <corpus.txt|sft.jsonl>")?);
    let max_mb: f64 = get_arg(args, "--max-mb")
        .unwrap_or_else(|| "10".into())
        .parse()
        .map_err(|e| format!("invalid --max-mb: {e}"))?;
    let max_rows: usize = get_arg(args, "--max-rows")
        .unwrap_or_else(|| "100000".into())
        .parse()
        .map_err(|e| format!("invalid --max-rows: {e}"))?;
    let start_offset: usize = get_arg(args, "--offset")
        .unwrap_or_else(|| "0".into())
        .parse()
        .map_err(|e| format!("invalid --offset: {e}"))?;

    let spec = resolve_dataset_preset(
        &ds_arg,
        get_arg(args, "--config").as_deref(),
        get_arg(args, "--split").as_deref(),
        get_arg(args, "--column").as_deref(),
        has_flag(args, "--sft-jsonl"),
    );

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
    }

    let token = hf_token();
    let max_bytes = (max_mb * 1024.0 * 1024.0) as usize;
    let mut file = File::create(&out_path)
        .map_err(|e| format!("Failed to create {}: {e}", out_path.display()))?;

    println!(
        "[Helium Fetch-Data] dataset={} config={} split={} col={} -> {} (limit {:.1} MB / {} rows)",
        spec.dataset,
        spec.config,
        spec.split,
        spec.column,
        out_path.display(),
        max_mb,
        max_rows
    );

    let t0 = Instant::now();
    let mut offset = start_offset;
    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    let page_len = 100usize;

    while total_rows < max_rows && total_bytes < max_bytes {
        let req_len = page_len.min(max_rows - total_rows);
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={}&length={}",
            url_encode_query(&spec.dataset),
            url_encode_query(&spec.config),
            url_encode_query(&spec.split),
            offset,
            req_len
        );

        let mut body = None;
        let mut last_err = String::new();
        for attempt in 0..3 {
            match curl_fetch_text(&url, token.as_deref()) {
                Ok(b) => {
                    body = Some(b);
                    break;
                }
                Err(e) => {
                    last_err = e;
                    if attempt < 2 {
                        std::thread::sleep(std::time::Duration::from_millis(500 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        let Some(json_str) = body else {
            if total_rows > 0 {
                println!(
                    "[Helium Fetch-Data] warning: stopped early at offset {offset} after transient error: {last_err}"
                );
                break;
            }
            return Err(format!("Failed to fetch dataset rows from {url}: {last_err}"));
        };

        let (records, raw_count) = parse_hf_rows_response(&json_str, &spec.column, spec.is_sft_messages)?;
        if raw_count == 0 {
            break;
        }
        for rec in &records {
            let sep = if spec.is_sft_messages { "\n" } else { "\n\n" };
            file.write_all(rec.as_bytes())
                .and_then(|_| file.write_all(sep.as_bytes()))
                .map_err(|e| format!("Failed writing {}: {e}", out_path.display()))?;
            total_bytes += rec.len() + sep.len();
            total_rows += 1;
            if total_bytes >= max_bytes || total_rows >= max_rows {
                break;
            }
        }
        offset += raw_count;
        if total_rows % 1000 < page_len {
            println!(
                "  fetched {:>6} rows | {:>6.2} MB | {:.1}s",
                total_rows,
                total_bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f32()
            );
        }
        if raw_count < req_len {
            break;
        }
    }
    file.flush().map_err(|e| format!("Flush failed: {e}"))?;
    println!(
        "[Helium Fetch-Data] done: {} rows ({:.2} MB) -> {} in {:.1}s",
        total_rows,
        total_bytes as f64 / (1024.0 * 1024.0),
        out_path.display(),
        t0.elapsed().as_secs_f32()
    );

    // Optional direct tokenization into `<out>.bin` when `--tok <path>` is passed (non-SFT only).
    if let Some(tok_p) = get_arg(args, "--tok") {
        if !spec.is_sft_messages {
            let tok = Tokenizer::load_auto(&PathBuf::from(tok_p))?;
            let text = fs::read_to_string(&out_path)
                .map_err(|e| format!("Failed to read {}: {e}", out_path.display()))?;
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let ids = tok.encode_parallel(&text, threads);
            let bin_out = out_path.with_extension("bin");
            let ds = TokenDataset { tokens: ids };
            ds.save_bin(&bin_out)?;
            println!(
                "[Helium Fetch-Data] tokenized {} tokens -> {}",
                ds.tokens.len(),
                bin_out.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fetch_data_presets_and_parser() {
        let s1 = resolve_dataset_preset("tinystories", None, None, None, false);
        assert_eq!(s1.dataset, "roneneldan/TinyStories");
        assert_eq!(s1.column, "text");
        assert!(!s1.is_sft_messages);

        let s2 = resolve_dataset_preset("fineweb-edu", None, None, None, false);
        assert_eq!(s2.dataset, "HuggingFaceFW/fineweb-edu");
        assert_eq!(s2.config, "sample-10BT");

        let s3 = resolve_dataset_preset("smoltalk", None, None, None, false);
        assert_eq!(s3.dataset, "HuggingFaceTB/smoltalk");
        assert!(s3.is_sft_messages);

        let text_json = r#"{"rows":[{"row":{"text":"Once upon a time."}},{"row":{"text":"   "}},{"row":{"text":"Second story."}}]}"#;
        let (rows, raw) = parse_hf_rows_response(text_json, "text", false).unwrap();
        assert_eq!(raw, 3);
        assert_eq!(rows, vec!["Once upon a time.", "Second story."]);

        let sft_json = r#"{"rows":[{"row":{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}}]}"#;
        let (sft_rows, raw2) = parse_hf_rows_response(sft_json, "messages", true).unwrap();
        assert_eq!(raw2, 1);
        assert_eq!(
            sft_rows[0],
            r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}"#
        );
    }

    #[test]
    fn test_pull_repo_validation_and_urls() {
        assert!(validate_hf_repo("Qwen/Qwen2.5-0.5B-Instruct-GGUF").is_ok());
        assert!(validate_hf_repo("Qwen").is_err());
        assert!(validate_hf_repo("../a/b").is_err());
        assert!(validate_hf_repo("/a/b").is_err());
        assert!(validate_hf_repo("a/b/c").is_err());

        assert_eq!(
            hf_resolve_url(
                "https://huggingface.co",
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
                "main",
                "qwen2.5-0.5b-instruct-q4_k_m.gguf"
            ),
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        );
        assert_eq!(
            hf_tree_api_url("https://huggingface.co/", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "main"),
            "https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main"
        );
    }

    #[test]
    fn test_pull_cache_path_and_auto_selection() {
        let p = default_gguf_cache_path(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        );
        let s = p.to_string_lossy();
        assert!(
            s.ends_with(".cache/helium/models/Qwen--Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            "unexpected cache path: {s}"
        );

        let custom_file = resolve_pull_dest(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "model.gguf",
            Some("/tmp/custom.gguf"),
        );
        assert_eq!(custom_file, PathBuf::from("/tmp/custom.gguf"));

        let custom_dir = resolve_pull_dest(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "sub/model.gguf",
            Some("/tmp/dir/"),
        );
        assert_eq!(custom_dir, PathBuf::from("/tmp/dir/model.gguf"));

        let tree_json = r#"[
            {"path": "README.md", "size": 1234},
            {"path": "model-q8_0.gguf", "lfs": {"size": 600000000}},
            {"path": "model-q4_k_m.gguf", "lfs": {"size": 350000000}},
            {"path": "model-f16.gguf", "size": 1000000000}
        ]"#;
        let files = parse_hf_tree_gguf_files(tree_json).unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(
            select_best_gguf(&files).as_deref(),
            Some("model-q4_k_m.gguf")
        );
    }

    #[test]
    fn test_embed_server_url_and_http_client() {
        assert_eq!(
            parse_embed_server_url("http://127.0.0.1:8080").unwrap(),
            ("127.0.0.1:8080".to_string(), "/v1/embeddings".to_string())
        );
        assert_eq!(
            parse_embed_server_url("http://127.0.0.1:8080/v1/embeddings").unwrap(),
            ("127.0.0.1:8080".to_string(), "/v1/embeddings".to_string())
        );
        assert!(parse_embed_server_url("https://example.com").is_err());

        // End-to-end pure-Rust TcpStream client against an ephemeral local mock server
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let th = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("POST /v1/embeddings HTTP/1.1"));
            assert!(req.contains("\"input\":\"hello world\""));
            let body = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.6,0.8]}],"model":"helium","usage":{"prompt_tokens":2,"total_tokens":2}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let vec = fetch_embedding_http(&format!("http://{addr}"), "hello world").unwrap();
        assert_eq!(vec.len(), 2);
        assert!((vec[0] - 0.6).abs() < 1e-5);
        assert!((vec[1] - 0.8).abs() < 1e-5);
        th.join().unwrap();
    }
}
