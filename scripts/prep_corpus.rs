//! Pure-Rust Open Dataset Fetcher for Helium Superfluid Pretraining & SFT.
//! Fetches:
//!   - HuggingFaceFW/fineweb-edu (sample-10BT) -> educational English pretraining text
//!   - sahil2801/CodeAlpaca-20k                -> ChatML code instruction SFT
//!   - openai/gsm8k (main)                     -> ChatML step-by-step math reasoning SFT
//!
//! Compile & run:
//!   rustc -O scripts/prep_corpus.rs -o target/prep_corpus
//!   ./target/prep_corpus [--fineweb-pages 40] [--codealpaca-pages 30] [--gsm8k-pages 15]

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Command;

const SYS_AGENT: &str = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";

fn get_arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn fetch_url(url: &str) -> Option<String> {
    let out = Command::new("curl")
        .args(["-sS", "--fail", "--max-time", "30", url])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

/// Extract a JSON string field starting at `start_idx` inside a `"row":{...}` chunk.
fn extract_json_field(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let pos = s.find(&pat)? + pat.len();
    let mut out = String::new();
    let mut chars = s[pos..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('/') => out.push('/'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let fineweb_pages = get_arg_usize(&args, "--fineweb-pages", 40);
    let codealpaca_pages = get_arg_usize(&args, "--codealpaca-pages", 30);
    let gsm8k_pages = get_arg_usize(&args, "--gsm8k-pages", 15);
    let out_corpus = args
        .windows(2)
        .find(|w| w[0] == "--corpus-dir")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "/workspace/corpus".to_string());

    let fw_dir = Path::new(&out_corpus).join("fineweb_edu");
    fs::create_dir_all(&fw_dir).unwrap();
    fs::create_dir_all("artifacts").unwrap();

    // 1. Fetch FineWeb-Edu pretraining text
    let fw_file = File::create(fw_dir.join("fineweb_edu.txt")).unwrap();
    let mut fw_w = BufWriter::new(fw_file);
    let mut fw_docs = 0usize;
    for page in 0..fineweb_pages {
        let offset = page * 100;
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW/fineweb-edu&config=sample-10BT&split=train&offset={offset}&length=100"
        );
        if let Some(body) = fetch_url(&url) {
            for chunk in body.split("\"row\":{") .skip(1) {
                if let Some(text) = extract_json_field(chunk, "text") {
                    if text.len() >= 100 {
                        writeln!(fw_w, "{text}\n").unwrap();
                        fw_docs += 1;
                    }
                }
            }
        }
        if (page + 1) % 50 == 0 || page + 1 == fineweb_pages {
            println!("[prep_corpus] FineWeb-Edu progress: {}/{} pages ({fw_docs} docs)", page + 1, fineweb_pages);
        }
    }
    fw_w.flush().unwrap();
    println!("[prep_corpus] FineWeb-Edu: {fw_docs} documents -> {}/fineweb_edu/fineweb_edu.txt", out_corpus);

    // 2. Build merged SFT dataset: grounded agent trajectories + CodeAlpaca-20k + GSM8K
    let sft_out = File::create("artifacts/rich_sft_all.txt").unwrap();
    let mut sw = BufWriter::new(sft_out);
    let mut sft_count = 0usize;

    // Include grounded agent trajectories once (deduplicated) alongside CodeAlpaca-20k + GSM8K
    if let Ok(agent_sft) = fs::read_to_string("artifacts/rich_sft.txt") {
        let trimmed = agent_sft.trim();
        if !trimmed.is_empty() {
            let n_rec = trimmed.split("\n---\n").count();
            writeln!(sw, "{trimmed}\n---").unwrap();
            sft_count += n_rec;
        }
    }

    let mut seen = HashSet::new();
    let mut ca_count = 0usize;
    for page in 0..codealpaca_pages {
        let offset = page * 100;
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=sahil2801/CodeAlpaca-20k&config=default&split=train&offset={offset}&length=100"
        );
        if let Some(body) = fetch_url(&url) {
            for chunk in body.split("\"row\":{").skip(1) {
                let instr = extract_json_field(chunk, "instruction").unwrap_or_default();
                let inp = extract_json_field(chunk, "input").unwrap_or_default();
                let out = extract_json_field(chunk, "output").unwrap_or_default();
                if instr.is_empty() || out.is_empty() {
                    continue;
                }
                let user = if inp.trim().is_empty() {
                    instr
                } else {
                    format!("{instr}\n\nInput:\n{inp}")
                };
                if user.len() + out.len() > 850 || !seen.insert(user.clone()) {
                    continue;
                }
                writeln!(
                    sw,
                    "{SYS_AGENT}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<|thought|>I can answer this directly without tools.<|/thought|>\n{out}<|im_end|>\n---"
                )
                .unwrap();
                ca_count += 1;
                sft_count += 1;
            }
        }
    }

    let mut gsm_count = 0usize;
    for page in 0..gsm8k_pages {
        let offset = page * 100;
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=train&offset={offset}&length=100"
        );
        if let Some(body) = fetch_url(&url) {
            for chunk in body.split("\"row\":{").skip(1) {
                let q = extract_json_field(chunk, "question").unwrap_or_default();
                let a = extract_json_field(chunk, "answer").unwrap_or_default();
                if q.is_empty() || a.is_empty() || q.len() + a.len() > 850 || !seen.insert(q.clone()) {
                    continue;
                }
                let (reasoning, final_ans) = if let Some((r, f)) = a.split_once("\n#### ") {
                    (r.trim(), f.trim())
                } else {
                    (a.trim(), "")
                };
                let asst = if final_ans.is_empty() {
                    format!("<|thought|>{reasoning}<|/thought|>\n{reasoning}")
                } else {
                    format!("<|thought|>{reasoning}<|/thought|>\nAnswer: {final_ans}")
                };
                writeln!(
                    sw,
                    "{SYS_AGENT}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>\n---"
                )
                .unwrap();
                gsm_count += 1;
                sft_count += 1;
            }
        }
    }
    sw.flush().unwrap();
    println!(
        "[prep_corpus] SFT total={sft_count} (CodeAlpaca={ca_count}, GSM8K={gsm_count}, plus grounded agent trajectories) -> artifacts/rich_sft_all.txt"
    );
}
