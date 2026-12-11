//! Data preparation, tokenization, CPT packing, RAG indexing/querying, and benchmark fetching commands.

use crate::args::{get_arg, has_flag, load_tokenizer_from_args};
use crate::bench;
use helium_core::RagIndex;
use helium_tokenizer::{BpeTokenizer, Tokenizer};
use helium_train::{collect_corpus_text, pack_cpt_corpus, CptPackConfig, TokenDataset};
use std::fs::{self, File};
use std::io::{Read, Write};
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

pub fn cmd_rag(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    match sub {
        "index" => {
            let data = PathBuf::from(get_arg(&args[1..], "--data").ok_or("Missing --data <path>")?);
            let out = PathBuf::from(get_arg(&args[1..], "--out").ok_or("Missing --out <index.hsfrag>")?);
            let max_chars: usize = get_arg(&args[1..], "--chunk-chars")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1600);
            let t0 = Instant::now();
            let idx = RagIndex::build_from_path(&data, max_chars)?;
            idx.save(&out)?;
            println!(
                "[Helium RAG] indexed {} chunks from {} -> {} in {:.2}s",
                idx.chunks.len(),
                data.display(),
                out.display(),
                t0.elapsed().as_secs_f32()
            );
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
            let idx = RagIndex::load(&idx_path)?;
            let hits = idx.search(&query, top_k);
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
        _ => Err("Usage: `helium rag index --data <path> --out <idx.hsfrag>` or `helium rag query --index <idx.hsfrag> --query <text>`".into()),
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
