//! Generates 500+ diverse ChatML + Agentic Tool-Use + Coding Q&A SFT trajectories.
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const SYS: &str = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";

fn write_ex(w: &mut BufWriter<File>, user: &str, assistant: &str, count: &mut usize) {
    writeln!(w, "{SYS}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>\n---").unwrap();
    *count += 1;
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
    let mut count = 0usize;

    // 1. Real workspace file read_file + grep_search trajectories (varied phrasings)
    let mut files = Vec::new();
    collect_files(Path::new("crates"), &mut files);
    files.sort();

    let read_templates = [
        "Read {} and summarize its purpose.",
        "Inspect the contents of {}.",
        "Open {} and tell me what it defines.",
        "Show me what is inside {}.",
        "Check {} in the workspace.",
    ];
    for (idx, p) in files.iter().enumerate() {
        let rel = p.display().to_string();
        let Ok(content) = fs::read_to_string(p) else { continue };
        let preview: String = content.lines().take(12).collect::<Vec<_>>().join("\n");
        let first_line = content.lines().next().unwrap_or("").trim();
        for tmpl in &read_templates {
            let prompt = tmpl.replace("{}", &rel);
            let asst = format!(
                "<|thought|>I will read `{rel}` using `read_file`.<|/thought|>\n<|tool_call|>{{\"name\":\"read_file\",\"path\":\"{rel}\"}}<|/tool_call|>\n<|tool_result|>\n{preview}\n<|/tool_result|>\n`{rel}` starts with `{}` and contains {} lines.",
                first_line.replace('`', ""),
                content.lines().count()
            );
            write_ex(&mut w, &prompt, &asst, &mut count);
        }

        // Extract pub fn / pub struct for grep_search trajectories
        for line in content.lines() {
            let t = line.trim();
            if t.starts_with("pub fn ") || t.starts_with("pub struct ") || t.starts_with("void hsf_") {
                let sym: String = t.split(['(', '{', '<']).next().unwrap_or(t).trim().to_string();
                let crate_dir = rel.split('/').take(2).collect::<Vec<_>>().join("/");
                for q in [
                    format!("Search for `{sym}` in {crate_dir}."),
                    format!("Where is `{sym}` defined?"),
                    format!("Find `{sym}` in the codebase."),
                ] {
                    let asst = format!(
                        "<|thought|>I will search for `{sym}` using `grep_search`.<|/thought|>\n<|tool_call|>{{\"name\":\"grep_search\",\"path\":\"{crate_dir}\",\"pattern\":\"{}\"}}<|/tool_call|>\n<|tool_result|>\n{rel}: {t}\n<|/tool_result|>\n`{sym}` is defined in `{rel}`.",
                        json_esc(&sym)
                    );
                    write_ex(&mut w, &q, &asst, &mut count);
                }
                if idx % 2 == 0 {
                    break;
                }
            }
        }
    }

    // 2. list_dir & find_files across crates and workspace
    let dirs = [
        (".", "Cargo.lock\nCargo.toml\nREADME.md\nartifacts\ncrates\nscripts\ntarget"),
        ("crates", "helium-agent\nhelium-cli\nhelium-core\nhelium-kernels\nhelium-serve\nhelium-tokenizer\nhelium-train"),
        ("crates/helium-core/src", "checkpoint.rs\nconfig.rs\njson.rs\nlib.rs\nlora.rs\nmodel.rs\nmoe.rs\noptim.rs\nsafetensors.rs\nsampler.rs\ntensor.rs"),
        ("crates/helium-kernels/cpp", "helium_cuda.cu\nhelium_kernels.cpp\nhelium_kernels.h\nhelium_metal.mm\nhelium_tpu.cpp"),
        ("scripts", "gen_sft.rs\nrun_pod_bake.rs\nrunpod_train.sh"),
    ];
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

    // 3. run_command trajectories
    for (q, cmd, out, ans) in [
        ("Check the Rust compiler version.", "rustc --version", "exit=exit status: 0\nstdout:\nrustc 1.97.0-nightly", "The installed Rust compiler is `rustc 1.97.0-nightly`."),
        ("Run the workspace tests.", "cargo test --workspace", "exit=exit status: 0\nstdout:\ntest result: ok. 8 passed; 0 failed", "All 8 workspace tests passed (`cargo test --workspace`)."),
        ("Check git status.", "git status -s", "exit=exit status: 0\nstdout:\n", "The git working tree is clean."),
        ("Build the release binary.", "cargo build --release", "exit=exit status: 0\nstdout:\nFinished release profile", "The release build succeeded (`cargo build --release`)."),
        ("Run cargo check.", "cargo check --workspace", "exit=exit status: 0\nstdout:\nFinished dev profile", "`cargo check --workspace` succeeded with no errors."),
    ] {
        let asst = format!("<|thought|>I will run `{cmd}` using `run_command`.<|/thought|>\n<|tool_call|>{{\"name\":\"run_command\",\"command\":\"{cmd}\"}}<|/tool_call|>\n<|tool_result|>\n{out}\n<|/tool_result|>\n{ans}");
        write_ex(&mut w, q, &asst, &mut count);
    }

    // 4. Direct Q&A (Rust, C++, LLM architecture, algorithms) - repeated with varied phrasings
    let qa = [
        ("What is Helium Superfluid?", "Helium Superfluid is a from-scratch Rust and C++20 framework for pretraining, fine-tuning, serving, and running agentic LLMs."),
        ("Explain what a Transformer does.", "A Transformer processes sequences of tokens using self-attention and feed-forward layers, predicting the next token distribution from the final hidden state."),
        ("What is RMSNorm?", "RMSNorm normalizes each hidden vector by its root-mean-square magnitude and scales by a learned weight vector, omitting mean subtraction for speed."),
        ("What is RoPE?", "RoPE (Rotary Position Embedding) rotates pairs of query and key dimensions by position-dependent angles, encoding relative token positions directly into attention."),
        ("What is Grouped-Query Attention?", "Grouped-Query Attention (GQA) shares key and value heads across groups of query heads, reducing KV-cache memory while preserving quality."),
        ("What is SwiGLU?", "SwiGLU is a gated MLP activation defined as `silu(gate) * up`, improving language model perplexity over standard ReLU or GELU."),
        ("What is LoRA?", "LoRA freezes base weights and trains low-rank adapter matrices A and B (`W + (alpha/r) * B * A`), cutting fine-tuning memory drastically."),
        ("What is AdamW?", "AdamW maintains first and second moment estimates of gradients while applying decoupled weight decay directly to parameters."),
        ("How does KV caching speed up inference?", "KV caching stores previously computed key and value tensors so each new decoded token only attends over cached keys/values instead of recomputing the whole prefix."),
        ("Write an iterative Fibonacci function in Rust.", "```rust\npub fn fib(n: usize) -> usize {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n```"),
        ("Write a binary search function in Rust.", "```rust\npub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] == target { return Some(mid); }\n        if arr[mid] < target { lo = mid + 1; } else { hi = mid; }\n    }\n    None\n}\n```"),
        ("Write a prime checker in Rust.", "```rust\npub fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    let mut i = 2;\n    while i * i <= n {\n        if n % i == 0 { return false; }\n        i += 1;\n    }\n    true\n}\n```"),
    ];
    for (q, a) in qa {
        let asst = format!("<|thought|>I can answer this directly.<|/thought|>\n{a}");
        write_ex(&mut w, q, &asst, &mut count);
    }

    w.flush().unwrap();
    println!("Generated {count} trajectories in artifacts/rich_sft.txt");
}
