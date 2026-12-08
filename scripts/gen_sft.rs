//! Generates a balanced, grounded ChatML + Agentic Tool-Use + Coding Q&A SFT dataset.
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const SYS: &str = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";

fn write_ex(w: &mut BufWriter<File>, user: &str, assistant: &str, count: &mut usize) {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let rec = format!("{SYS}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>");
    let mut guard = SEEN.get_or_init(|| Mutex::new(HashSet::new())).lock().unwrap();
    if !guard.insert(rec.clone()) {
        return;
    }
    writeln!(w, "{rec}\n---").unwrap();
    *count += 1;
}

fn write_dpo(
    dw: &mut BufWriter<File>,
    user: &str,
    chosen: &str,
    rejected: &str,
    dpo_count: &mut usize,
) {
    let prompt = format!("{SYS}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    writeln!(
        dw,
        "{{\"prompt\":\"{}\",\"chosen\":\"{}\",\"rejected\":\"{}\"}}",
        json_esc(&prompt),
        json_esc(chosen),
        json_esc(rejected)
    )
    .unwrap();
    *dpo_count += 1;
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_files(&p, out);
        } else if matches!(
            p.extension().and_then(|s| s.to_str()),
            Some("rs" | "cpp" | "h" | "toml" | "md")
        ) {
            out.push(p);
        }
    }
}

fn json_esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn main() {
    std::fs::create_dir_all("artifacts").unwrap();
    let f = File::create("artifacts/rich_sft.txt").unwrap();
    let mut w = BufWriter::new(f);
    let df = File::create("artifacts/dpo_pairs.jsonl").unwrap();
    let mut dw = BufWriter::new(df);
    let mut count = 0usize;
    let mut dpo_count = 0usize;

    // 1. Grounded read_file + grep_search across root & workspace files
    let mut files = Vec::new();
    for root_f in ["Cargo.toml", "README.md"] {
        let p = PathBuf::from(root_f);
        if p.is_file() {
            files.push(p);
        }
    }
    collect_files(Path::new("crates"), &mut files);
    collect_files(Path::new("scripts"), &mut files);
    files.sort();

    let read_templates = [
        "Read {} and summarize its purpose.",
        "Open {} and tell me what it defines.",
        "Inspect {} and list its contents.",
        "Check {}.",
        "Inspect {}.",
    ];
    for p in &files {
        let rel = p.display().to_string();
        let Ok(content) = fs::read_to_string(p) else { continue };
        let preview_lines: Vec<&str> = content.lines().take(6).collect();
        let raw_preview: String = preview_lines.join("\n");
        let preview = raw_preview
            .replace("<|tool_call|>", "[tool_call]")
            .replace("<|/tool_call|>", "[/tool_call]")
            .replace("<|im_start|>", "[im_start]")
            .replace("<|im_end|>", "[im_end]");
        let mut syms: Vec<String> = Vec::new();
        for l in &preview_lines {
            let t = l.trim();
            if let Some(rest) = t
                .strip_prefix("pub mod ")
                .or_else(|| t.strip_prefix("pub struct "))
                .or_else(|| t.strip_prefix("pub enum "))
                .or_else(|| t.strip_prefix("pub trait "))
                .or_else(|| t.strip_prefix("pub fn "))
            {
                let name = rest.split([';', '{', '(', '<', ' ']).next().unwrap_or("").trim();
                if !name.is_empty() {
                    syms.push(name.to_string());
                }
            } else if let Some(rest) = t.strip_prefix("name = \"") {
                let name = rest.split('"').next().unwrap_or("");
                if !name.is_empty() {
                    syms.push(name.to_string());
                }
            }
        }
        let grounded = if syms.is_empty() {
            let first = preview_lines.first().copied().unwrap_or("").trim();
            format!("`{rel}` starts with `{first}` ({} shown lines).", preview_lines.len())
        } else {
            format!("From `<|tool_result|>`, `{rel}` defines `{}`.", syms.join("`, `"))
        };
        for tmpl in &read_templates {
            let prompt = tmpl.replace("{}", &rel);
            let call = format!("<|thought|>I will read `{rel}` using `read_file`.<|/thought|>\n<|tool_call|>{{\"name\":\"read_file\",\"path\":\"{rel}\"}}<|/tool_call|>");
            let asst = format!("{call}\n<|tool_result|>\n{preview}\n<|/tool_result|>\n{grounded}");
            write_ex(&mut w, &prompt, &asst, &mut count);

            let wrong_path = if rel == "Cargo.toml" { "crates/helium-core/src/optim.rs" } else { "Cargo.toml" };
            write_dpo(
                &mut dw,
                &prompt,
                &call,
                &format!("<|thought|>I will read `{wrong_path}`.<|/thought|>\n<|tool_call|>{{\"name\":\"read_file\",\"path\":\"{wrong_path}\"}}<|/tool_call|>"),
                &mut dpo_count,
            );
            write_dpo(
                &mut dw,
                &prompt,
                &call,
                "<|thought|>Reading file.<|/thought>\n<|tool_call|>{\"name\":\"read_file\",a.cpp\"}<|/tool_call|>",
                &mut dpo_count,
            );
        }

        let mut grep_hits = 0usize;
        for line in content.lines() {
            let t = line.trim();
            if t.starts_with("pub fn ")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
                || t.starts_with("pub trait ")
                || t.starts_with("void hsf_")
            {
                let sym: String = t.split(['(', '{', '<']).next().unwrap_or(t).trim().to_string();
                let crate_dir = if rel.starts_with("crates/") {
                    rel.split('/').take(2).collect::<Vec<_>>().join("/")
                } else {
                    ".".to_string()
                };
                for q in [
                    format!("Search for `{sym}` in {crate_dir}."),
                    format!("Find where `{sym}` is defined in {crate_dir}."),
                ] {
                    let call = format!(
                        "<|thought|>I will search for `{sym}` using `grep_search`.<|/thought|>\n<|tool_call|>{{\"name\":\"grep_search\",\"path\":\"{crate_dir}\",\"pattern\":\"{}\"}}<|/tool_call|>",
                        json_esc(&sym)
                    );
                    let asst = format!("{call}\n<|tool_result|>\n{rel}: {t}\n<|/tool_result|>\n`{sym}` is defined in `{rel}`.");
                    write_ex(&mut w, &q, &asst, &mut count);
                    write_dpo(
                        &mut dw,
                        &q,
                        &call,
                        "<|thought|>Searching.<|/thought>\n<|tool_call|>{\"name\":\"read_file\",a.cpp\"}<|/tool_call|>",
                        &mut dpo_count,
                    );
                }
                grep_hits += 1;
                if grep_hits >= 4 {
                    break;
                }
            }
        }
    }

    // 2. list_dir across workspace (balanced weight)
    let dirs = [
        (".", "Cargo.lock\nCargo.toml\nREADME.md\nartifacts\ncrates\nscripts\ntarget"),
        ("crates", "helium-agent\nhelium-cli\nhelium-core\nhelium-kernels\nhelium-serve\nhelium-tokenizer\nhelium-train"),
        ("crates/helium-core/src", "checkpoint.rs\nconfig.rs\njson.rs\nlib.rs\nlora.rs\nmodel.rs\nmoe.rs\noptim.rs\nsafetensors.rs\nsampler.rs\ntensor.rs"),
        ("crates/helium-kernels/cpp", "helium_cuda.cu\nhelium_kernels.cpp\nhelium_kernels.h\nhelium_metal.mm\nhelium_tpu.cpp"),
        ("scripts", "gen_sft.rs\nrun_pod_bake.rs\nrunpod_train.sh"),
    ];
    for _ in 0..2 {
        for (dir, listing) in dirs {
            for q in [
                format!("List the files in {dir}."),
                format!("What files are inside {dir}?"),
                format!("Show the directory contents of {dir}."),
            ] {
                let asst = format!(
                    "<|thought|>I will list `{dir}` using `list_dir`.<|/thought|>\n<|tool_call|>{{\"name\":\"list_dir\",\"path\":\"{dir}\"}}<|/tool_call|>\n<|tool_result|>\n{listing}\n<|/tool_result|>\n`{dir}` contains:\n{listing}"
                );
                write_ex(&mut w, &q, &asst, &mut count);
            }
        }
    }

    // 3. run_command & find_files (balanced weight)
    for _ in 0..4 {
        for (q, cmd, out, ans) in [
            ("Check the Rust compiler version.", "rustc --version", "exit=exit status: 0\nstdout:\nrustc 1.97.0-nightly", "The installed Rust compiler is `rustc 1.97.0-nightly`."),
            ("Run cargo --version using run_command.", "cargo --version", "exit=exit status: 0\nstdout:\ncargo 1.97.0-nightly", "`cargo --version` reports `cargo 1.97.0-nightly`."),
            ("Run the workspace tests.", "cargo test --workspace --release", "exit=exit status: 0\nstdout:\ntest result: ok. 13 passed; 0 failed", "All 13 workspace tests passed (`cargo test --workspace --release`)."),
            ("Check git status.", "git status -s", "exit=exit status: 0\nstdout:\n", "The git working tree is clean."),
            ("Run cargo check.", "cargo check --workspace", "exit=exit status: 0\nstdout:\nFinished dev profile", "`cargo check --workspace` succeeded with no errors."),
        ] {
            let call = format!("<|thought|>I will run `{cmd}` using `run_command`.<|/thought|>\n<|tool_call|>{{\"name\":\"run_command\",\"command\":\"{cmd}\"}}<|/tool_call|>");
            let asst = format!("{call}\n<|tool_result|>\n{out}\n<|/tool_result|>\n{ans}");
            write_ex(&mut w, q, &asst, &mut count);
            write_dpo(
                &mut dw,
                q,
                &call,
                "<|thought|>Running.<|/thought>\n<|tool_call|>{\"name\":\"list_dir_dir_dir_dir\",\"path\":\".\"}<|/tool_call|>",
                &mut dpo_count,
            );
        }
        for pat in [".rs", ".cpp", ".toml"] {
            let q = format!("Find all `{pat}` files in the repository.");
            let asst = format!("<|thought|>I will search for `{pat}` files using `find_files`.<|/thought|>\n<|tool_call|>{{\"name\":\"find_files\",\"pattern\":\"{pat}\"}}<|/tool_call|>\n<|tool_result|>\ncrates/helium-core/src/lib.rs\n<|/tool_result|>\nFound matching `{pat}` files including `crates/helium-core/src/lib.rs`.");
            write_ex(&mut w, &q, &asst, &mut count);
        }
    }

    // 4. Direct Q&A (balanced weight)
    let qa = [
        ("What is Helium Superfluid?", "Helium Superfluid is a from-scratch Rust and C++20 framework for pretraining, fine-tuning, serving, and running agentic LLMs."),
        ("Explain what a Transformer does.", "A Transformer processes sequences of tokens using self-attention and feed-forward layers, predicting the next token distribution from the final hidden state."),
        ("What is RMSNorm?", "RMSNorm normalizes each hidden vector by its root-mean-square magnitude and scales by a learned weight vector, omitting mean subtraction for speed."),
        ("What is RoPE?", "RoPE (Rotary Position Embedding) rotates pairs of query and key dimensions by position-dependent angles, encoding relative token positions directly into attention."),
        ("What is Grouped-Query Attention?", "Grouped-Query Attention (GQA) shares key and value heads across groups of query heads, reducing KV-cache memory while preserving quality."),
        ("What is SwiGLU?", "SwiGLU is a gated MLP activation defined as `silu(gate) * up`, improving language model perplexity over standard ReLU or GELU."),
        ("What is LoRA?", "LoRA freezes base weights and trains low-rank adapter matrices A and B (`W + (alpha/r) * B * A`), cutting fine-tuning memory drastically."),
        ("Write an iterative Fibonacci function in Rust.", "```rust\npub fn fib(n: usize) -> usize {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n```"),
        ("Write a binary search function in Rust.", "```rust\npub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] == target { return Some(mid); }\n        if arr[mid] < target { lo = mid + 1; } else { hi = mid; }\n    }\n    None\n}\n```"),
        ("Write a Rust function to check if a number is prime.", "```rust\npub fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    let mut d = 2;\n    while d * d <= n {\n        if n % d == 0 { return false; }\n        d += 1;\n    }\n    true\n}\n```"),
        ("Write an iterative factorial function in Rust.", "```rust\npub fn factorial(n: u64) -> u64 {\n    (1..=n).product()\n}\n```"),
        ("Write a Rust function to reverse a string.", "```rust\npub fn reverse_str(s: &str) -> String {\n    s.chars().rev().collect()\n}\n```"),
        ("Write a Rust function to count word frequencies.", "```rust\nuse std::collections::HashMap;\npub fn word_freq(s: &str) -> HashMap<&str, usize> {\n    let mut m = HashMap::new();\n    for w in s.split_whitespace() { *m.entry(w).or_insert(0) += 1; }\n    m\n}\n```"),
        ("Write a Rust function to compute GCD using Euclid's algorithm.", "```rust\npub fn gcd(mut a: u64, mut b: u64) -> u64 {\n    while b != 0 { let t = a % b; a = b; b = t; }\n    a\n}\n```"),
        ("Write a Rust function to flatten a nested vector.", "```rust\npub fn flatten<T>(vv: Vec<Vec<T>>) -> Vec<T> {\n    vv.into_iter().flatten().collect()\n}\n```"),
    ];
    for (q, a) in qa {
        let asst = format!("<|thought|>I can answer this directly without tools.<|/thought|>\n{a}");
        write_ex(&mut w, q, &asst, &mut count);
    }

    // 5. Synthetic unmemorizable trajectories forcing prompt-to-tool and tool_result grounding
    let syn_modules = [
        ("crates/alpha/src/cache.rs", "crates/alpha", "LruCache", "pub struct LruCache { cap: usize }"),
        ("crates/beta/src/router.rs", "crates/beta", "RouteTable", "pub struct RouteTable { entries: Vec<String> }"),
        ("src/net/codec.rs", "src/net", "decode_frame", "pub fn decode_frame(buf: &[u8]) -> Option<usize>"),
        ("services/auth/token.rs", "services/auth", "verify_sig", "pub fn verify_sig(tok: &str) -> bool"),
        ("lib/math/matrix.rs", "lib/math", "mat_mul", "pub fn mat_mul(a: &[f32], b: &[f32]) -> Vec<f32>"),
        ("crates/storage/src/wal.rs", "crates/storage", "WalWriter", "pub struct WalWriter { fd: i32 }"),
        ("crates/scheduler/src/queue.rs", "crates/scheduler", "TaskQueue", "pub struct TaskQueue { len: usize }"),
        ("src/parser/lexer.rs", "src/parser", "next_token", "pub fn next_token(src: &str) -> Option<&str>"),
    ];
    for (fpath, fdir, sym, sig) in syn_modules {
        for q in [
            format!("Read {fpath} and summarize what it defines."),
            format!("Inspect {fpath}."),
        ] {
            let asst = format!(
                "<|thought|>I will read `{fpath}` using `read_file`.<|/thought|>\n<|tool_call|>{{\"name\":\"read_file\",\"path\":\"{fpath}\"}}<|/tool_call|>\n<|tool_result|>\n{sig}\n<|/tool_result|>\n`{fpath}` defines `{sym}` (`{sig}`)."
            );
            write_ex(&mut w, &q, &asst, &mut count);
        }
        for q in [
            format!("Find where `{sym}` is defined in {fdir}."),
            format!("Search for `{sym}` in {fdir}."),
        ] {
            let asst = format!(
                "<|thought|>I will search for `{sym}` in `{fdir}` using `grep_search`.<|/thought|>\n<|tool_call|>{{\"name\":\"grep_search\",\"path\":\"{fdir}\",\"pattern\":\"{sym}\"}}<|/tool_call|>\n<|tool_result|>\n{fpath}: {sig}\n<|/tool_result|>\n`{sym}` is defined in `{fpath}`."
            );
            write_ex(&mut w, &q, &asst, &mut count);
        }
        for q in [
            format!("List the files in {fdir}."),
            format!("What files are inside {fdir}?"),
        ] {
            let fname = fpath.rsplit('/').next().unwrap_or(fpath);
            let asst = format!(
                "<|thought|>I will list `{fdir}` using `list_dir`.<|/thought|>\n<|tool_call|>{{\"name\":\"list_dir\",\"path\":\"{fdir}\"}}<|/tool_call|>\n<|tool_result|>\n{fname}\n<|/tool_result|>\n`{fdir}` contains `{fname}`."
            );
            write_ex(&mut w, &q, &asst, &mut count);
        }
    }

    w.flush().unwrap();
    dw.flush().unwrap();
    println!("Generated {count} grounded trajectories in artifacts/rich_sft.txt and {dpo_count} DPO pairs in artifacts/dpo_pairs.jsonl");
}
