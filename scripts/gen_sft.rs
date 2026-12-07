//! Generates a diverse, high-quality ChatML + Agentic Tool-Use + Coding Q&A SFT corpus.
use std::fs::File;
use std::io::{BufWriter, Write};

const SYS: &str = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";

fn write_ex(w: &mut BufWriter<File>, user: &str, assistant: &str) {
    writeln!(w, "{SYS}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>\n---").unwrap();
}

fn main() {
    std::fs::create_dir_all("artifacts").unwrap();
    let f = File::create("artifacts/rich_sft.txt").unwrap();
    let mut w = BufWriter::new(f);

    // 1. list_dir variations
    for (prompt, path, listing, summary) in [
        ("List the files in this workspace.", ".", "Cargo.lock\nCargo.toml\nREADME.md\nartifacts\ncrates\nscripts\ntarget", "The workspace root contains `Cargo.lock`, `Cargo.toml`, `README.md`, `artifacts`, `crates`, `scripts`, and `target`."),
        ("What files are in the root directory?", ".", "Cargo.lock\nCargo.toml\nREADME.md\ncrates\nscripts", "The root directory has `Cargo.lock`, `Cargo.toml`, `README.md`, `crates`, and `scripts`."),
        ("Show me what is inside the crates folder.", "crates", "helium-agent\nhelium-cli\nhelium-core\nhelium-kernels\nhelium-serve\nhelium-tokenizer\nhelium-train", "Inside `crates/`, there are 7 workspace crates: `helium-agent`, `helium-cli`, `helium-core`, `helium-kernels`, `helium-serve`, `helium-tokenizer`, and `helium-train`."),
        ("List the contents of crates/helium-core/src.", "crates/helium-core/src", "checkpoint.rs\nconfig.rs\njson.rs\nlib.rs\nlora.rs\nmodel.rs\nmoe.rs\noptim.rs\nsafetensors.rs\nsampler.rs\ntensor.rs", "`crates/helium-core/src` contains `checkpoint.rs`, `config.rs`, `json.rs`, `lib.rs`, `lora.rs`, `model.rs`, `moe.rs`, `optim.rs`, `safetensors.rs`, `sampler.rs`, and `tensor.rs`."),
        ("What scripts exist in scripts/?", "scripts", "run_pod_bake.rs\nrunpod_train.sh", "The `scripts/` directory contains `run_pod_bake.rs` and `runpod_train.sh`."),
    ] {
        let asst = format!("<|thought|>I should list `{path}` using `list_dir`.<|/thought|>\n<|tool_call|>{{\"name\":\"list_dir\",\"path\":\"{path}\"}}<|/tool_call|>\n<|tool_result|>\n{listing}\n<|/tool_result|>\n{summary}");
        write_ex(&mut w, prompt, &asst);
    }

    // 2. read_file variations
    for (prompt, path, content, answer) in [
        ("Read Cargo.toml and tell me what crates are in the workspace.", "Cargo.toml", "[workspace]\nmembers = [\n    \"crates/helium-kernels\",\n    \"crates/helium-tokenizer\",\n    \"crates/helium-core\",\n    \"crates/helium-train\",\n    \"crates/helium-agent\",\n    \"crates/helium-serve\",\n    \"crates/helium-cli\",\n]", "The workspace in `Cargo.toml` includes 7 crates: `helium-kernels`, `helium-tokenizer`, `helium-core`, `helium-train`, `helium-agent`, `helium-serve`, and `helium-cli`."),
        ("Inspect Cargo.toml.", "Cargo.toml", "[workspace]\nresolver = \"2\"\n[profile.release]\nopt-level = 3\nlto = \"thin\"", "`Cargo.toml` uses Cargo resolver v2 and configures the release profile with `opt-level = 3` and `lto = \"thin\"`."),
        ("Read crates/helium-core/Cargo.toml.", "crates/helium-core/Cargo.toml", "[package]\nname = \"helium-core\"\n[dependencies]\nhelium-kernels = { path = \"../helium-kernels\" }", "`helium-core` depends only on `helium-kernels`."),
        ("What is in crates/helium-serve/Cargo.toml?", "crates/helium-serve/Cargo.toml", "[package]\nname = \"helium-serve\"\n[dependencies]\nhelium-core = { path = \"../helium-core\" }\nhelium-kernels = { path = \"../helium-kernels\" }\nhelium-tokenizer = { path = \"../helium-tokenizer\" }", "`helium-serve` depends on `helium-core`, `helium-kernels`, and `helium-tokenizer`."),
        ("Check README.md to see what Helium Superfluid is.", "README.md", "# Helium Superfluid (`hsf`)\nFrom-scratch Rust + C++20 infrastructure for pretraining, SFT, and inference.", "According to `README.md`, Helium Superfluid is a from-scratch Rust + C++20 framework for LLM pretraining, SFT, and inference."),
    ] {
        let asst = format!("<|thought|>I will read `{path}` using `read_file`.<|/thought|>\n<|tool_call|>{{\"name\":\"read_file\",\"path\":\"{path}\"}}<|/tool_call|>\n<|tool_result|>\n{content}\n<|/tool_result|>\n{answer}");
        write_ex(&mut w, prompt, &asst);
    }

    // 3. grep_search & find_files variations
    for (prompt, path, pat, hits, answer) in [
        ("Search for Transformer in crates/helium-core.", "crates/helium-core", "pub struct Transformer", "crates/helium-core/src/model.rs:31: pub struct Transformer {", "`pub struct Transformer` is defined in `crates/helium-core/src/model.rs` at line 31."),
        ("Find where AdamW is defined.", "crates/helium-core", "pub struct AdamW", "crates/helium-core/src/optim.rs:28: pub struct AdamW {", "`pub struct AdamW` is defined in `crates/helium-core/src/optim.rs`."),
        ("Search for hsf_sgemm in crates/helium-kernels.", "crates/helium-kernels", "hsf_sgemm", "crates/helium-kernels/cpp/helium_kernels.h:19: void hsf_sgemm(", "`hsf_sgemm` is declared in `crates/helium-kernels/cpp/helium_kernels.h`."),
        ("Where is KvCache defined?", "crates/helium-core", "pub struct KvCache", "crates/helium-core/src/model.rs:39: pub struct KvCache {", "`KvCache` is defined in `crates/helium-core/src/model.rs`."),
        ("Search for train_lora in crates/helium-train.", "crates/helium-train", "pub fn train_lora", "crates/helium-train/src/lib.rs:730: pub fn train_lora(", "`train_lora` is implemented in `crates/helium-train/src/lib.rs`."),
    ] {
        let asst = format!("<|thought|>I will use `grep_search` to find `{pat}` in `{path}`.<|/thought|>\n<|tool_call|>{{\"name\":\"grep_search\",\"path\":\"{path}\",\"pattern\":\"{pat}\"}}<|/tool_call|>\n<|tool_result|>\n{hits}\n<|/tool_result|>\n{answer}");
        write_ex(&mut w, prompt, &asst);
    }

    // 4. run_command variations
    for (prompt, cmd, out, answer) in [
        ("Check the Rust compiler version.", "rustc --version", "exit=exit status: 0\nstdout:\nrustc 1.97.0-nightly", "The installed Rust compiler is `rustc 1.97.0-nightly`."),
        ("Run cargo test on helium-tokenizer.", "cargo test -p helium-tokenizer", "exit=exit status: 0\nstdout:\ntest result: ok. 1 passed; 0 failed", "`cargo test -p helium-tokenizer` passed (1 passed, 0 failed)."),
        ("Check git status.", "git status -s", "exit=exit status: 0\nstdout:\n", "The working tree is clean according to `git status -s`."),
        ("Run cargo check on the workspace.", "cargo check --workspace", "exit=exit status: 0\nstdout:\nFinished dev profile", "`cargo check --workspace` succeeded with no errors."),
    ] {
        let asst = format!("<|thought|>I will run `{cmd}` using `run_command`.<|/thought|>\n<|tool_call|>{{\"name\":\"run_command\",\"command\":\"{cmd}\"}}<|/tool_call|>\n<|tool_result|>\n{out}\n<|/tool_result|>\n{answer}");
        write_ex(&mut w, prompt, &asst);
    }

    // 5. Direct Q&A (no tool call needed) - English + Rust + LLM concepts
    for (q, a) in [
        ("What is Helium Superfluid?", "Helium Superfluid is a from-scratch Rust and C++20 framework for pretraining, fine-tuning, serving, and running agentic LLMs."),
        ("Explain what a Transformer does.", "A Transformer processes sequences of tokens using self-attention and feed-forward layers. Each token attends to previous tokens (with causal masking) to build contextual representations, then projects the final hidden state to vocabulary logits to predict the next token."),
        ("What is RMSNorm?", "RMSNorm (Root Mean Square Layer Normalization) normalizes a vector by its root-mean-square magnitude and scales by a learned weight vector, omitting mean subtraction for faster computation."),
        ("What is RoPE?", "RoPE (Rotary Position Embedding) encodes token positions by rotating pairs of query and key dimensions by position-dependent angles, giving attention natural relative-position awareness."),
        ("What is Grouped-Query Attention (GQA)?", "Grouped-Query Attention shares key and value heads across groups of query heads, reducing KV-cache memory during inference while preserving model quality."),
        ("What is SwiGLU?", "SwiGLU is a gated activation function defined as `silu(gate) * up`, where `silu(x) = x * sigmoid(x)`. It improves Transformer language model performance over standard ReLU or GELU MLPs."),
        ("What is LoRA?", "LoRA (Low-Rank Adaptation) freezes the pretrained base weights and trains small low-rank matrices A and B (`W + alpha/r * B * A`), drastically reducing memory and compute for fine-tuning."),
        ("Write a Rust function to compute Fibonacci iteratively.", "Here is an iterative Fibonacci function in Rust:\n```rust\npub fn fib(n: usize) -> usize {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n```"),
        ("Write a Rust function to reverse a string.", "Here is a Rust function to reverse a string:\n```rust\npub fn reverse_str(s: &str) -> String {\n    s.chars().rev().collect()\n}\n```"),
        ("Write a Rust function to check if a number is prime.", "Here is a prime checker in Rust:\n```rust\npub fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    let mut i = 2;\n    while i * i <= n {\n        if n % i == 0 { return false; }\n        i += 1;\n    }\n    true\n}\n```"),
        ("How does KV caching speed up inference?", "During autoregressive decoding, keys and values for all prior tokens remain unchanged. Caching them avoids recomputing K and V for the entire prefix at each step, reducing per-token complexity from O(N^2) to O(N)."),
        ("What is AdamW?", "AdamW is an optimizer that maintains exponential moving averages of gradients (m) and squared gradients (v), while applying weight decay directly to parameters decoupled from the adaptive gradient step."),
    ] {
        let asst = format!("<|thought|>This is a conceptual/coding question that I can answer directly without calling a tool.<|/thought|>\n{a}");
        write_ex(&mut w, q, &asst);
    }

    // 6. Multi-step tool chain example
    write_ex(
        &mut w,
        "Find all files in crates/helium-serve and read its Cargo.toml.",
        "<|thought|>First I will list `crates/helium-serve` using `list_dir`.<|/thought|>\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\"crates/helium-serve\"}<|/tool_call|>\n<|tool_result|>\nCargo.toml\nsrc\n<|/tool_result|>\n<|thought|>Now I will read `crates/helium-serve/Cargo.toml`.<|/thought|>\n<|tool_call|>{\"name\":\"read_file\",\"path\":\"crates/helium-serve/Cargo.toml\"}<|/tool_call|>\n<|tool_result|>\n[package]\nname = \"helium-serve\"\nversion.workspace = true\n<|/tool_result|>\n`crates/helium-serve` contains `Cargo.toml` and `src/`, and its package name is `helium-serve`."
    );

    w.flush().unwrap();
    println!("Generated artifacts/rich_sft.txt");
}
