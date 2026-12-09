//! Pure-Rust RunPod NVIDIA GPU Baking Orchestrator for Helium Superfluid.
//! Compile & run:
//!   rustc -O scripts/run_pod_bake.rs -o target/run_pod_bake
//!   ./target/run_pod_bake --preset small --steps 600 --vocab-size 4096 --max-cost 0.80

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";

fn load_api_key(repo_root: &Path) -> Result<String, String> {
    if let Ok(key) = env::var("RUNPOD_API_KEY") {
        let t = key.trim();
        if !t.is_empty() {
            return Ok(t.to_string());
        }
    }
    for p in [
        repo_root.join(".runpod_api_key"),
        repo_root.parent().unwrap_or(repo_root).join("hydrogen-rust/.runpod_api_key"),
    ] {
        if p.is_file() {
            let t = fs::read_to_string(&p).map_err(|e| e.to_string())?.trim().to_string();
            if !t.is_empty() {
                return Ok(t);
            }
        }
    }
    Err("Missing RUNPOD_API_KEY or .runpod_api_key".into())
}

fn load_ssh_key() -> Result<(String, String), String> {
    let home = env::var("HOME").unwrap_or_else(|_| "/root".into());
    for name in ["id_ed25519", "id_rsa"] {
        let priv_p = PathBuf::from(&home).join(".ssh").join(name);
        let pub_p = PathBuf::from(&home).join(".ssh").join(format!("{name}.pub"));
        if priv_p.is_file() && pub_p.is_file() {
            let pub_k = fs::read_to_string(&pub_p).map_err(|e| e.to_string())?.trim().to_string();
            return Ok((priv_p.display().to_string(), pub_k));
        }
    }
    Err("No ~/.ssh/id_ed25519(.pub) or id_rsa(.pub) found".into())
}

fn gql(api_key: &str, body_json: &str) -> Result<String, String> {
    let out = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            GRAPHQL_URL,
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {api_key}"),
            "-d",
            body_json,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("RunPod HTTP error: {}", String::from_utf8_lossy(&out.stderr)));
    }
    let resp = String::from_utf8_lossy(&out.stdout).into_owned();
    if resp.contains("\"errors\"") && !resp.contains("\"errors\":[]") {
        return Err(format!("RunPod GraphQL error: {resp}"));
    }
    Ok(resp)
}

fn extract_json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let pos = s.find(&pat)? + pat.len();
    let end = s[pos..].find('"')?;
    Some(s[pos..pos + end].to_string())
}

fn extract_json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let pos = s.find(&pat)? + pat.len();
    let rest = s[pos..].trim_start();
    let end = rest.find([',', '}', ']']).unwrap_or(rest.len());
    rest[..end].trim().parse().ok()
}

fn terminate_pod(api_key: &str, pod_id: &str) {
    println!("[helium-runpod] Terminating pod {pod_id}...");
    let q = format!("{{\"query\":\"mutation {{ podTerminate(input: {{podId: \\\"{pod_id}\\\"}}) }}\"}}");
    if gql(api_key, &q).is_err() {
        let sq = format!("{{\"query\":\"mutation {{ podStop(input: {{podId: \\\"{pod_id}\\\"}}) {{ id }} }}\"}}");
        let _ = gql(api_key, &sq);
    } else {
        println!("[helium-runpod] Pod {pod_id} terminated.");
    }
}

fn deploy_pod(api_key: &str, max_cost: f64, min_vram_gb: f64, min_mem_gb: usize, gpu_filter: &str, pub_key: &str) -> Result<String, String> {
    let q = "{\"query\":\"query { gpuTypes { id memoryInGb secureCloud lowestPrice(input: {gpuCount: 1, secureCloud: true, supportPublicIp: true}) { uninterruptablePrice stockStatus } } }\"}";
    let resp = gql(api_key, q)?;

    let mut candidates: Vec<(f64, String)> = Vec::new();
    for chunk in resp.split("{\"id\":\"") {
        if let Some(end_id) = chunk.find('"') {
            let gid = &chunk[..end_id];
            if !gid.starts_with("NVIDIA") || !chunk.contains("\"secureCloud\":true") {
                continue;
            }
            if !gpu_filter.is_empty() && !gid.contains(gpu_filter) {
                continue;
            }
            let vram = extract_json_num(chunk, "memoryInGb").unwrap_or(0.0);
            if vram < min_vram_gb {
                continue;
            }
            if let Some(price) = extract_json_num(chunk, "uninterruptablePrice") {
                if price <= max_cost
                    && (chunk.contains("\"High\"") || chunk.contains("\"Medium\"") || chunk.contains("\"Low\""))
                {
                    candidates.push((price, gid.to_string()));
                }
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    if candidates.is_empty() {
        return Err(format!("No NVIDIA GPU >= {min_vram_gb}GB VRAM available under ${max_cost:.2}/hr"));
    }

    let escaped_pub = pub_key.replace('"', "\\\"");
    for (price, gid) in candidates.into_iter().take(6) {
        for cloud in ["SECURE", "ALL"] {
            println!("[helium-runpod] Deploying {gid} ({cloud}, ~${price:.2}/hr <= ${max_cost:.2}/hr)...");
            let body = format!(
                "{{\"query\":\"mutation($input: PodFindAndDeployOnDemandInput!) {{ podFindAndDeployOnDemand(input: $input) {{ id desiredStatus }} }}\",\"variables\":{{\"input\":{{\"cloudType\":\"{cloud}\",\"supportPublicIp\":true,\"gpuCount\":1,\"volumeInGb\":0,\"containerDiskInGb\":60,\"minVcpuCount\":8,\"minMemoryInGb\":{min_mem_gb},\"gpuTypeId\":\"{gid}\",\"name\":\"helium_superfluid_bake\",\"imageName\":\"runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404\",\"ports\":\"22/tcp\",\"volumeMountPath\":\"/workspace\",\"env\":[{{\"key\":\"PUBLIC_KEY\",\"value\":\"{escaped_pub}\"}}]}}}}}}"
            );
            match gql(api_key, &body) {
                Ok(r) => {
                    if let Some(id) = extract_json_str(&r, "id") {
                        return Ok(id);
                    }
                }
                Err(e) => eprintln!("[helium-runpod] {gid} ({cloud}) failed: {e}"),
            }
        }
    }
    Err("Failed to deploy any RunPod GPU".into())
}

fn wait_for_ssh(api_key: &str, pod_id: &str, priv_key: &str) -> Result<(String, u16), String> {
    let deadline = Instant::now() + Duration::from_secs(300);
    let q = format!(
        "{{\"query\":\"query {{ pod(input: {{podId: \\\"{pod_id}\\\"}}) {{ desiredStatus runtime {{ ports {{ ip isIpPublic privatePort publicPort }} }} }} }}\"}}"
    );
    while Instant::now() < deadline {
        let resp = gql(api_key, &q)?;
        if !resp.contains("\"desiredStatus\":\"RUNNING\"") {
            return Err(format!("Pod {pod_id} exited unexpectedly"));
        }
        for seg in resp.split('{') {
            if seg.contains("\"privatePort\":22") && seg.contains("\"isIpPublic\":true") {
                if let (Some(ip), Some(port)) = (extract_json_str(seg, "ip"), extract_json_num(seg, "publicPort")) {
                    let p = port as u16;
                    let ok = Command::new("ssh")
                        .args([
                            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                            "-o", "ConnectTimeout=5", "-o", "BatchMode=yes",
                            "-p", &p.to_string(), "-i", priv_key, &format!("root@{ip}"), "echo READY",
                        ])
                        .output()
                        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("READY"))
                        .unwrap_or(false);
                    if ok {
                        return Ok((ip, p));
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_secs(4));
    }
    Err("Timed out waiting for SSH".into())
}

fn ssh_run(ip: &str, port: u16, priv_key: &str, cmd: &str) -> Result<(), String> {
    let st = Command::new("ssh")
        .args([
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
            "-o", "ConnectTimeout=20",
            "-p", &port.to_string(), "-i", priv_key, &format!("root@{ip}"), cmd,
        ])
        .status()
        .map_err(|e| e.to_string())?;
    if !st.success() {
        return Err(format!("Remote command failed with exit {}", st));
    }
    Ok(())
}

fn ssh_capture(ip: &str, port: u16, priv_key: &str, cmd: &str) -> Result<String, String> {
    let out = Command::new("ssh")
        .args([
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
            "-o", "ConnectTimeout=20",
            "-p", &port.to_string(), "-i", priv_key, &format!("root@{ip}"), cmd,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("SSH capture failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn get_arg(args: &[String], flag: &str, default: &str) -> String {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let preset = get_arg(&args, "--preset", "small");
    let steps = get_arg(&args, "--steps", "600");
    let hf_model = get_arg(&args, "--hf-model", "");
    let fineweb_mb = get_arg(&args, "--fineweb-mb", "1500");
    let cosmo_mb = get_arg(&args, "--cosmo-mb", "800");
    let owm_mb = get_arg(&args, "--owm-mb", "150");
    let code_mb = get_arg(&args, "--code-mb", "400");
    let tok_sample_mb = get_arg(&args, "--tok-sample-mb", "64");
    // Recipe defaults: WSD with 1-sqrt cooldown to ~0 (min_lr = lr/100), ~3% warmup, sparse checkpoints.
    let train_flags = get_arg(
        &args,
        "--train-flags",
        "--lr 1e-3 --min-lr 1e-5 --schedule wsd --wsd-decay 0.2 --warmup 500 --weight-decay 0.1 --eval-every 1000 --eval-batches 8 --save-every 1000",
    );
    // Up-weight the (small) Rust / systems-code shards so the coding domain is not drowned out by web text.
    let mix_weights = get_arg(
        &args,
        "--mix-weights",
        "helium=4,book=3,serde=3,ripgrep=3,tokio=3,rust_crates=3,rust_extra=3,cpp_cuda=1.5,python_code=1.5",
    );
    let bench_limit = get_arg(&args, "--bench-limit", "1000");
    let arch_flags = get_arg(&args, "--arch-flags", "");
    let resume_base = get_arg(&args, "--resume-base", "");
    let sft_data = get_arg(&args, "--sft-data", "artifacts/rich_sft.txt");
    let tok_local = get_arg(&args, "--tok", "artifacts/helium_gpu.hsftok");
    let tag = get_arg(&args, "--tag", "");
    let sft_steps: usize = get_arg(&args, "--sft-steps", "0").parse().unwrap_or(0);
    let dpo_steps: usize = get_arg(&args, "--dpo-steps", "0").parse().unwrap_or(0);
    let grpo_steps: usize = get_arg(&args, "--grpo-steps", "0").parse().unwrap_or(0);
    let gpu_filter = get_arg(&args, "--gpu-filter", "");
    let no_grad_ckpt = args.iter().any(|a| a == "--no-grad-checkpoint");
    let vocab_size = get_arg(&args, "--vocab-size", "8192");
    let batch_size = get_arg(&args, "--batch-size", if preset == "coder-1b" { "2" } else { "4" });
    let seq_len = get_arg(&args, "--seq-len", "256");
    let max_cost: f64 = get_arg(&args, "--max-cost", "1.20").parse().unwrap_or(1.20);
    let min_vram: f64 = get_arg(&args, "--min-vram", if preset == "coder-1b" { "24" } else { "8" }).parse().unwrap_or(24.0);
    let min_mem: usize = get_arg(&args, "--min-mem", if preset == "coder-1b" { "48" } else { "16" }).parse().unwrap_or(48);

    let repo_root = env::current_dir().expect("cwd");
    let api_key = load_api_key(&repo_root).expect("RunPod API key");
    let (priv_key, pub_key) = load_ssh_key().expect("SSH key");

    let pod_id = deploy_pod(&api_key, max_cost, min_vram, min_mem, &gpu_filter, &pub_key).expect("deploy_pod");
    let res = (|| -> Result<(), String> {
        let (ip, port) = wait_for_ssh(&api_key, &pod_id, &priv_key)?;
        println!("[helium-runpod] SSH ready at root@{ip}:{port}");
        ssh_run(&ip, port, &priv_key, "mkdir -p /workspace/helium")?;

        let tar = Command::new("tar")
            .env("COPYFILE_DISABLE", "1")
            .args(["-C", &repo_root.display().to_string(), "--exclude=target", "--exclude=artifacts", "--exclude=models", "--exclude=.git", "-czf", "-", "."])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let ssh_untar = Command::new("ssh")
            .args([
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-p", &port.to_string(), "-i", &priv_key, &format!("root@{ip}"),
                "tar --no-same-owner -C /workspace/helium -xzf -",
            ])
            .stdin(tar.stdout.unwrap())
            .status()
            .map_err(|e| e.to_string())?;
        if !ssh_untar.success() {
            return Err("Failed to upload workspace".into());
        }

        let gc_flag = if no_grad_ckpt { "" } else { " --grad-checkpoint" };
        let sft_file_name = Path::new(&sft_data)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rich_sft.txt");
        let sft_remote = if resume_base.is_empty() {
            sft_data.clone()
        } else {
            format!("artifacts/{sft_file_name}")
        };
        let base_remote = if resume_base.is_empty() {
            format!("artifacts/helium_{preset}_base.hsf")
        } else {
            let bn = Path::new(&resume_base)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("base.hsf");
            format!("artifacts/{bn}")
        };

        if !resume_base.is_empty() {
            ssh_run(&ip, port, &priv_key, "mkdir -p /workspace/helium/artifacts")?;
            for local_p in [&resume_base, &tok_local, &sft_data] {
                let st = Command::new("scp")
                    .args([
                        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
                        "-P", &port.to_string(), "-i", &priv_key,
                        local_p,
                        &format!("root@{ip}:/workspace/helium/artifacts/"),
                    ])
                    .status()
                    .map_err(|e| e.to_string())?;
                if !st.success() {
                    return Err(format!("Failed to upload {local_p}"));
                }
            }
        }

        let arch_arg = if arch_flags.is_empty() {
            String::new()
        } else {
            format!(" {arch_flags}")
        };
        let sft_cmd = if sft_steps > 0 {
            format!(
                " && ./target/release/helium preflight --preset {preset}{arch_arg} --tok artifacts/helium_gpu.hsftok --sft {sft_remote} --sft-steps {sft_steps} --batch-size {batch_size} --seq-len 512 --dry-run && ./target/release/helium sft --backend cuda --data {sft_remote} --tok artifacts/helium_gpu.hsftok --resume {base_remote} --preset {preset}{arch_arg} --batch-size {batch_size} --seq-len 512{gc_flag} --steps {sft_steps} --eval-every 100 --lr 2e-4 --log-every 50 --out artifacts/helium_{preset}_agent{tag}.hsf"
            )
        } else {
            String::new()
        };
        let dpo_cmd = if dpo_steps > 0 && sft_steps > 0 {
            format!(
                " && ./target/release/helium dpo --backend cuda --ckpt artifacts/helium_{preset}_agent{tag}.hsf --data artifacts/dpo_pairs.jsonl --tok artifacts/helium_gpu.hsftok --steps {dpo_steps} --lr 1e-5 --beta 0.1 --out artifacts/helium_{preset}_dpo{tag}.hsf"
            )
        } else {
            String::new()
        };
        let grpo_cmd = if grpo_steps > 0 && sft_steps > 0 {
            format!(
                " && ./target/release/helium grpo-agent --backend cuda --ckpt artifacts/helium_{preset}_agent{tag}.hsf --sft-anchor {sft_remote} --tok artifacts/helium_gpu.hsftok --steps {grpo_steps} --lr 3e-5 --out artifacts/helium_{preset}_rl{tag}.hsf"
            )
        } else {
            String::new()
        };

        let train_or_resume = if !hf_model.is_empty() {
            let cpt_steps = get_arg(&args, "--cpt-steps", "15");
            let sft_n = if sft_steps > 0 { sft_steps } else { 300 };
            let hf_dpo_cmd = if dpo_steps > 0 {
                format!(
                    " && ./target/release/helium dpo --backend cuda --ckpt artifacts/hf_sft.hsf --data artifacts/dpo_pairs.jsonl --tok models/hf_base --steps {dpo_steps} --lr 1e-5 --beta 0.1 --out artifacts/hf_dpo.hsf"
                )
            } else {
                String::new()
            };
            let rl_in = if dpo_steps > 0 { "artifacts/hf_dpo.hsf" } else { "artifacts/hf_sft.hsf" };
            let hf_grpo_cmd = if grpo_steps > 0 {
                format!(
                    " && ./target/release/helium grpo-agent --backend cuda --ckpt {rl_in} --sft-anchor artifacts/rich_sft.txt --tok models/hf_base --steps {grpo_steps} --lr 2e-5 --out artifacts/hf_rl.hsf"
                )
            } else {
                format!(" && cp {rl_in} artifacts/hf_rl.hsf")
            };
            format!(
                "mkdir -p models/hf_base artifacts/hf_exported{tag} && \
                for f in config.json tokenizer.json model.safetensors; do curl -sSL --fail \"https://huggingface.co/{hf_model}/resolve/main/$f\" -o \"models/hf_base/$f\"; done && \
                rustc -O scripts/gen_sft.rs -o target/gen_sft && ./target/gen_sft && \
                ./target/release/helium inspect --hf-dir models/hf_base && \
                ./target/release/helium rag index --data crates --out artifacts/helium_rag.hsfrag && \
                ./target/release/helium pack-cpt --data crates --rag artifacts/helium_rag.hsfrag --tok models/hf_base --out artifacts/hf_cpt.bin && \
                ./target/release/helium cpt --backend cuda --hf-dir models/hf_base --bin artifacts/hf_cpt.bin --schedule wsd --freeze-embeddings --l2sp 1e-4 --steps {cpt_steps} --batch-size 2 --seq-len 256 --log-every 5 --out artifacts/hf_cpt.hsf && \
                ./target/release/helium sft --backend cuda --hf-dir models/hf_base --resume artifacts/hf_cpt.hsf --data artifacts/rich_sft.txt --batch-size {batch_size} --seq-len 512 --steps {sft_n} --eval-every 100 --lr 5e-5 --log-every 25 --out artifacts/hf_sft.hsf{hf_dpo_cmd}{hf_grpo_cmd} && \
                ./target/release/helium export-hf --ckpt artifacts/hf_rl.hsf --out artifacts/hf_exported{tag} --dtype bf16"
            )
        } else if !resume_base.is_empty() {
            format!("true{sft_cmd}{dpo_cmd}{grpo_cmd}")
        } else {
            let mix_arg = if mix_weights.is_empty() { String::new() } else { format!(" --mix-weights {mix_weights}") };
            format!(
                "mkdir -p /workspace/corpus/cpp_cuda /workspace/corpus/rust_crates /workspace/corpus/rust_extra artifacts/shards artifacts/evals && cp -r crates /workspace/corpus/helium && \
                rustc -O scripts/gen_sft.rs -o target/gen_sft && ./target/gen_sft && \
                ./target/release/helium fetch-bench --out artifacts/bench --limit {bench_limit} && \
                rustc -O --edition 2021 scripts/prep_corpus.rs -o target/prep_corpus && ./target/prep_corpus --corpus-dir /workspace/corpus --bench-dir artifacts/bench --fineweb-mb {fineweb_mb} --cosmo-mb {cosmo_mb} --owm-mb {owm_mb} --code-mb {code_mb} --download-par 3 --codealpaca-rows 4000 --gsm8k-rows 2000 && \
                ( git clone --depth 1 https://github.com/BurntSushi/ripgrep.git /workspace/corpus/ripgrep || true ) && \
                ( git clone --depth 1 https://github.com/serde-rs/serde.git /workspace/corpus/serde || true ) && \
                ( git clone --depth 1 https://github.com/rust-lang/book.git /workspace/corpus/rust-book || true ) && \
                ( git clone --depth 1 https://github.com/rust-lang/nomicon.git /workspace/corpus/nomicon || true ) && \
                ( git clone --depth 1 https://github.com/tokio-rs/tokio.git /workspace/corpus/tokio || true ) && \
                ( git clone --depth 1 https://github.com/clap-rs/clap.git /workspace/corpus/rust_crates/clap || true ) && \
                ( git clone --depth 1 https://github.com/dtolnay/syn.git /workspace/corpus/rust_crates/syn || true ) && \
                ( git clone --depth 1 https://github.com/hyperium/hyper.git /workspace/corpus/rust_extra/hyper || true ) && \
                ( git clone --depth 1 https://github.com/tokio-rs/axum.git /workspace/corpus/rust_extra/axum || true ) && \
                ( git clone --depth 1 https://github.com/rust-lang/cargo.git /workspace/corpus/rust_extra/cargo || true ) && \
                ( git clone --depth 1 https://github.com/ratatui/ratatui.git /workspace/corpus/rust_extra/ratatui || true ) && \
                ( git clone --depth 1 https://github.com/sharkdp/bat.git /workspace/corpus/rust_extra/bat || true ) && \
                ( git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /workspace/corpus/cpp_cuda/llama.cpp || true ) && \
                ( git clone --depth 1 https://github.com/karpathy/llm.c.git /workspace/corpus/cpp_cuda/llm.c || true ) && \
                ./target/release/helium tokenize --data /workspace/corpus --sample-mb {tok_sample_mb} --vocab-size {vocab_size} --out artifacts/helium_gpu.hsftok && \
                ./target/release/helium prepare --data /workspace/corpus/helium --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_00_helium.bin && \
                ./target/release/helium prepare --data /workspace/corpus/rust-book --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_01_book.bin && \
                ./target/release/helium prepare --data /workspace/corpus/serde --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_02_serde.bin && \
                ./target/release/helium prepare --data /workspace/corpus/ripgrep --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_03_ripgrep.bin && \
                ./target/release/helium prepare --data /workspace/corpus/tokio --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_04_tokio.bin && \
                ./target/release/helium prepare --data /workspace/corpus/rust_crates --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_05_rust_crates.bin && \
                ./target/release/helium prepare --data /workspace/corpus/cpp_cuda --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_06_cpp_cuda.bin && \
                ./target/release/helium prepare --data /workspace/corpus/fineweb_edu --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_07_fineweb_edu.bin && \
                ./target/release/helium prepare --data /workspace/corpus/rust_extra --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_08_rust_extra.bin && \
                ./target/release/helium prepare --data /workspace/corpus/nomicon --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_09_nomicon_val.bin && \
                ./target/release/helium prepare --data /workspace/corpus/cosmopedia --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_10_cosmopedia.bin && \
                ./target/release/helium prepare --data /workspace/corpus/open_web_math --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_11_open_web_math.bin && \
                ./target/release/helium prepare --data /workspace/corpus/python_code --tok artifacts/helium_gpu.hsftok --out artifacts/shards/shard_12_python_code.bin && \
                ( ./target/release/helium preflight --preset {preset}{arch_arg} --tok artifacts/helium_gpu.hsftok --bin artifacts/shards{mix_arg} --steps {steps} --batch-size {batch_size} --seq-len {seq_len} --est-tok-s 44000 {train_flags} --dry-run || true ) && \
                HSF_CUDA_PROFILE=1 ./target/release/helium train --backend cuda --bin artifacts/shards{mix_arg} --tok artifacts/helium_gpu.hsftok --preset {preset}{arch_arg} --batch-size {batch_size} --seq-len {seq_len}{gc_flag} {train_flags} --steps {steps} --log-every 100 --out artifacts/helium_{preset}_base{tag}.hsf && \
                ./target/release/helium eval-base --backend cuda --ckpt artifacts/helium_{preset}_base{tag}.hsf --tok artifacts/helium_gpu.hsftok --tasks artifacts/bench --limit {bench_limit} --json-out artifacts/evals/helium_{preset}_base{tag}.json{sft_cmd}{dpo_cmd}{grpo_cmd}"
            )
        };

        let remote_cmd = format!(
            "set -euo pipefail; export PATH=\"/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH\"; \
            if ! command -v cargo >/dev/null 2>&1; then curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain nightly; export PATH=\"$HOME/.cargo/bin:$PATH\"; fi; \
            if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq g++; fi; \
            if ! command -v nvcc >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq nvidia-cuda-toolkit; fi; \
            cd /workspace/helium && cargo build --release --no-default-features --features cuda && \
            ./target/release/helium cuda-selftest && \
            {train_or_resume}"
        );
        // Write remote_cmd into /workspace/helium/bake.sh synchronously, then launch detached via nohup
        let uploader = Command::new("ssh")
            .args([
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
                "-p", &port.to_string(), "-i", &priv_key, &format!("root@{ip}"),
                "cat > /workspace/helium/bake.sh && chmod +x /workspace/helium/bake.sh",
            ])
            .stdin(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                use std::io::Write;
                if let Some(mut sin) = child.stdin.take() {
                    sin.write_all(remote_cmd.as_bytes())?;
                }
                child.wait()
            })
            .map_err(|e| format!("Failed to upload bake.sh: {e}"))?;
        if !uploader.success() {
            return Err("Failed to upload bake.sh".into());
        }
        // NOTE: `rm ...;` (not `&&`) so that only the fully-redirected nohup command is backgrounded.
        // With `a && nohup b > log &` bash backgrounds the whole `&&` list in a subshell that keeps
        // the SSH session's stdout open, so this call would block for the entire bake, logs would
        // never stream, and a single dropped connection would make us terminate the pod mid-run.
        ssh_run(
            &ip,
            port,
            &priv_key,
            "rm -f /workspace/bake.exit /workspace/bake.log; nohup bash -c 'bash /workspace/helium/bake.sh; echo $? > /workspace/bake.exit' > /workspace/bake.log 2>&1 < /dev/null & echo $! > /workspace/bake.pid",
        )?;

        let mut printed_lines = 0usize;
        let mut consecutive_ssh_errs = 0usize;
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let poll_cmd = format!(
                "tail -n +{} /workspace/bake.log 2>/dev/null || true; if [ -f /workspace/bake.exit ]; then echo \"__BAKE_EXIT__:$(cat /workspace/bake.exit)\"; fi",
                printed_lines + 1
            );
            match ssh_capture(&ip, port, &priv_key, &poll_cmd) {
                Ok(out) => {
                    consecutive_ssh_errs = 0;
                    let mut exit_code: Option<i32> = None;
                    for line in out.lines() {
                        if let Some(code_str) = line.strip_prefix("__BAKE_EXIT__:") {
                            exit_code = code_str.trim().parse().ok();
                        } else {
                            println!("{line}");
                            printed_lines += 1;
                        }
                    }
                    if let Some(code) = exit_code {
                        if code != 0 {
                            return Err(format!("Remote bake exited with code {code}"));
                        }
                        break;
                    }
                }
                Err(e) => {
                    consecutive_ssh_errs += 1;
                    eprintln!("[helium-runpod] Transient SSH poll error ({consecutive_ssh_errs}/10): {e}");
                    if consecutive_ssh_errs >= 10 {
                        return Err("Lost SSH connectivity for 10 consecutive polls".into());
                    }
                }
            }
        }

        let out_dir = repo_root.join("artifacts");
        fs::create_dir_all(out_dir.join("evals")).map_err(|e| e.to_string())?;
        let mut downloads = if !hf_model.is_empty() {
            fs::create_dir_all(out_dir.join(format!("hf_exported{tag}"))).map_err(|e| e.to_string())?;
            vec![
                format!("hf_exported{tag}/model.safetensors"),
                format!("hf_exported{tag}/config.json"),
                "helium_rag.hsfrag".to_string(),
            ]
        } else if resume_base.is_empty() {
            vec![
                format!("helium_{preset}_base{tag}.hsf"),
                format!("helium_{preset}_base{tag}.metrics.jsonl"),
                format!("evals/helium_{preset}_base{tag}.json"),
                "helium_gpu.hsftok".to_string(),
                "rich_sft_all.txt".to_string(),
            ]
        } else {
            Vec::new()
        };
        if hf_model.is_empty() && sft_steps > 0 {
            downloads.push(format!("helium_{preset}_agent{tag}.hsf"));
        }
        if hf_model.is_empty() && dpo_steps > 0 && sft_steps > 0 {
            downloads.push(format!("helium_{preset}_dpo{tag}.hsf"));
        }
        if hf_model.is_empty() && grpo_steps > 0 && sft_steps > 0 {
            downloads.push(format!("helium_{preset}_rl{tag}.hsf"));
        }
        for fname in downloads {
            let st = Command::new("scp")
                .args([
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
                    "-P", &port.to_string(), "-i", &priv_key,
                    &format!("root@{ip}:/workspace/helium/artifacts/{fname}"),
                    &out_dir.join(&fname).display().to_string(),
                ])
                .status()
                .map_err(|e| e.to_string())?;
            if !st.success() {
                return Err(format!("scp failed for {fname}"));
            }
        }
        Ok(())
    })();

    terminate_pod(&api_key, &pod_id);
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
