//! Helium pod VALIDATION orchestrator (RunPod): ONE pod, hard wall-clock limit, always terminated.
//!
//! Compile (std only, no crates):
//!   rustc --edition 2021 -O scripts/run_pod_validate.rs -o target/run_pod_validate
//! Plan only (no network, prints the remote script):
//!   ./target/run_pod_validate --gpu-filter "RTX 4090" --max-cost 0.80 --max-minutes 40 --ledger artifacts/pod_ledger.csv --dry-run
//! Run:
//!   ./target/run_pod_validate --gpu-filter "RTX 4090" --max-cost 0.80 --container-disk-gb 60 --max-minutes 40 \
//!       --ledger artifacts/pod_ledger.csv
//!   ./target/run_pod_validate --gpu-filter L40S --max-cost 1.10 --container-disk-gb 160 --max-minutes 100 \
//!       --ledger artifacts/pod_ledger.csv --hf-model Qwen/Qwen3-30B-A3B
//!
//! What it does: deploys exactly one pod (refuses if a `helium_validate*` pod already exists or if another
//! instance holds the local lock), uploads the repo (excluding target/ artifacts/ models/ .git/), writes a
//! staged remote script, launches it fully detached (`rm -f ...; nohup ... > log 2>&1 < /dev/null &`, so the
//! SSH session returns immediately), streams the log by polling `tail -n +N`, and enforces `--max-minutes`
//! from BEFORE the deploy call. The pod is terminated on success, failure, timeout, Ctrl-C / SIGTERM / SIGHUP
//! and panics (Drop guard), and the termination is verified. At exit it prints elapsed time and estimated
//! cost (hourly price x hours) and appends a CSV line to `--ledger`.
//!
//! Stages (`--stages`, comma separated, run in order; a failing stage is reported and later stages still run
//! unless `--fail-fast`; `build` failing always aborts):
//!   build            cargo build --release --features cuda (helium CLI + qwen3moe_gpu example)
//!   kernels          qwen3moe_gpu kernels (QLoRA / MoE / training-runtime / attention / decode self-tests + benches)
//!   moe-selftest     qwen3moe_gpu selftest (variants 0 and 1, forced 2-way split on one GPU, expert LoRA)
//!   moe-selftest-2gpu  selftest --devices 0,1 (only with --gpu-count 2)
//!   gen-tiny         qwen3moe_gpu generate --tiny (batched decode + GRPO-style groups)
//!   dense-selftest   helium cuda-selftest (dense trainer)
//!   cli-smoke        helium moe fixture -> eval / generate / sft / dpo / grpo / serve on the tiny model (CUDA)
//!   unit             cargo test --release -p helium-moe --features cuda
//!   train-bench      qwen3moe_gpu train-bench on the real model (needs --hf-model)
//!   hf-download hf-convert hf-eval hf-generate hf-sft hf-grpo hf-serve   (real model; added by --hf-model)
//!   hf-stream-convert  `helium moe convert --hf-repo` (download shards with curl + convert as they arrive +
//!                    delete consumed shards); replaces hf-download+hf-convert with --stream-convert, and by
//!                    default when the checkpoint is > 100 GB (index.json total_size, fetched locally with curl)
//! With --gpu-count 2 every real-model stage gets `--devices 0,1` (automatic layer split) and the default stages
//! include the 2-GPU self-tests (incl. expert LoRA). Real-model stages run under `timeout` scaled with the
//! checkpoint size, use short runs for > 100 GB models, and a background nvidia-smi sampler prints the peak
//! per-GPU memory of every stage.
//! Default: build,kernels,moe-selftest,gen-tiny,dense-selftest,cli-smoke (+ the hf-* stages and train-bench
//! when --hf-model is given).

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
const POD_NAME: &str = "helium_validate";

// ------------------------------------------------------------------------------------------------ signals

static STOP: AtomicBool = AtomicBool::new(false);
static STOP_SIG: AtomicI32 = AtomicI32::new(0);

extern "C" fn on_signal(sig: i32) {
    STOP.store(true, Ordering::SeqCst);
    STOP_SIG.store(sig, Ordering::SeqCst);
}

extern "C" {
    fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
}

fn install_signal_handlers() {
    // SIGHUP=1, SIGINT=2, SIGTERM=15 (same numbers on Linux and macOS)
    for s in [1, 2, 15] {
        unsafe {
            signal(s, on_signal);
        }
    }
}

fn stopped() -> bool {
    STOP.load(Ordering::SeqCst)
}

// ------------------------------------------------------------------------------------------------ helpers (adapted from run_pod_bake.rs)

fn load_api_key(repo_root: &Path) -> Result<String, String> {
    if let Ok(key) = env::var("RUNPOD_API_KEY") {
        let t = key.trim();
        if !t.is_empty() {
            return Ok(t.to_string());
        }
    }
    for p in [repo_root.join(".runpod_api_key"), repo_root.parent().unwrap_or(repo_root).join("hydrogen-rust/.runpod_api_key")] {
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

/// Wait for a child with a deadline; kill it on deadline / Ctrl-C.
fn wait_child(mut child: Child, deadline: Instant, what: &str) -> Result<std::process::Output, String> {
    let mut out_s = child.stdout.take();
    let mut err_s = child.stderr.take();
    let ro = std::thread::spawn(move || {
        let mut b = Vec::new();
        if let Some(s) = out_s.as_mut() {
            let _ = std::io::Read::read_to_end(s, &mut b);
        }
        b
    });
    let re = std::thread::spawn(move || {
        let mut b = Vec::new();
        if let Some(s) = err_s.as_mut() {
            let _ = std::io::Read::read_to_end(s, &mut b);
        }
        b
    });
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = ro.join().unwrap_or_default();
                let stderr = re.join().unwrap_or_default();
                return Ok(std::process::Output { status, stdout, stderr });
            }
            Ok(None) => {
                if stopped() || Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{what}: {}", if stopped() { "interrupted" } else { "hit the wall-clock deadline" }));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(format!("{what}: {e}")),
        }
    }
}

fn run_capture(cmd: &mut Command, deadline: Instant, what: &str) -> Result<std::process::Output, String> {
    let child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("{what}: {e}"))?;
    wait_child(child, deadline, what)
}

fn gql(api_key: &str, body_json: &str, deadline: Instant) -> Result<String, String> {
    let out = run_capture(
        Command::new("curl").args([
            "-sS",
            "--max-time",
            "60",
            "-X",
            "POST",
            GRAPHQL_URL,
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {api_key}"),
            "-d",
            body_json,
        ]),
        deadline,
        "curl",
    )?;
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

fn ssh_base(ip: &str, port: u16, key: &str) -> Vec<String> {
    [
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
        "-p", &port.to_string(), "-i", key, &format!("root@{ip}"),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn ssh_capture(ip: &str, port: u16, key: &str, cmd: &str, deadline: Instant) -> Result<String, String> {
    let mut a = ssh_base(ip, port, key);
    a.push(cmd.to_string());
    // a single remote command never needs more than 2 minutes (everything long runs detached)
    let d = deadline.min(Instant::now() + Duration::from_secs(120));
    let out = run_capture(Command::new("ssh").args(&a), d, "ssh")?;
    if !out.status.success() {
        return Err(format!("ssh `{}` failed ({}): {}", cmd.chars().take(60).collect::<String>(), out.status, String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn ssh_write_file(ip: &str, port: u16, key: &str, remote: &str, content: &str, deadline: Instant) -> Result<(), String> {
    let mut a = ssh_base(ip, port, key);
    a.push(format!("cat > {remote}"));
    let mut child = Command::new("ssh").args(&a).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    {
        let mut sin = child.stdin.take().ok_or("ssh stdin")?;
        sin.write_all(content.as_bytes()).map_err(|e| e.to_string())?;
    }
    let out = wait_child(child, deadline.min(Instant::now() + Duration::from_secs(120)), "ssh write")?;
    if !out.status.success() {
        return Err(format!("writing {remote} failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn get_all(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2).filter(|w| w[0] == flag).map(|w| w[1].clone()).collect()
}

fn utc_now() -> String {
    let s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    // civil-from-days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

// ------------------------------------------------------------------------------------------------ pod lifecycle

struct Pod {
    api_key: String,
    id: String,
    gpu: String,
    hourly: f64,
    terminated: bool,
}

impl Pod {
    fn terminate(&mut self) {
        if self.terminated {
            return;
        }
        println!("[validate] terminating pod {} ...", self.id);
        // termination must not be blocked by the run deadline: give it its own budget
        for attempt in 1..=6 {
            let d = Instant::now() + Duration::from_secs(90);
            let q = format!("{{\"query\":\"mutation {{ podTerminate(input: {{podId: \\\"{}\\\"}}) }}\"}}", self.id);
            let _ = gql_nostop(&self.api_key, &q, d);
            std::thread::sleep(Duration::from_secs(3));
            let check = format!("{{\"query\":\"query {{ pod(input: {{podId: \\\"{}\\\"}}) {{ id desiredStatus }} }}\"}}", self.id);
            match gql_nostop(&self.api_key, &check, Instant::now() + Duration::from_secs(60)) {
                Ok(r) if r.contains("\"pod\":null") || r.contains("TERMINATED") => {
                    println!("[validate] pod {} terminated (verified).", self.id);
                    self.terminated = true;
                    return;
                }
                Ok(r) => eprintln!("[validate] terminate attempt {attempt}: pod still listed: {}", r.chars().take(200).collect::<String>()),
                Err(e) => eprintln!("[validate] terminate attempt {attempt}: {e}"),
            }
            std::thread::sleep(Duration::from_secs(5 * attempt));
        }
        eprintln!("\n!!!!! COULD NOT VERIFY TERMINATION OF POD {} — TERMINATE IT MANUALLY IN THE RUNPOD CONSOLE !!!!!\n", self.id);
    }
}

impl Drop for Pod {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// GraphQL call that ignores the Ctrl-C flag (used for cleanup).
fn gql_nostop(api_key: &str, body: &str, deadline: Instant) -> Result<String, String> {
    let child = Command::new("curl")
        .args(["-sS", "--max-time", "60", "-X", "POST", GRAPHQL_URL, "-H", "Content-Type: application/json", "-H", &format!("Authorization: Bearer {api_key}"), "-d", body])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let _ = deadline;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let r = String::from_utf8_lossy(&out.stdout).into_owned();
    if r.contains("\"errors\"") && !r.contains("\"errors\":[]") {
        return Err(r);
    }
    Ok(r)
}

fn existing_validate_pods(api_key: &str, deadline: Instant) -> Result<Vec<String>, String> {
    let r = gql(api_key, "{\"query\":\"query { myself { pods { id name desiredStatus } } }\"}", deadline)?;
    let mut out = Vec::new();
    for seg in r.split("{\"id\":\"").skip(1) {
        let id = seg.split('"').next().unwrap_or("").to_string();
        if seg.contains(&format!("\"name\":\"{POD_NAME}")) && !seg.contains("TERMINATED") {
            out.push(id);
        }
    }
    Ok(out)
}

/// Terminate any `helium_validate*` pod (used when a deploy call failed in an unknown state).
fn cleanup_orphans(api_key: &str) {
    let r = gql_nostop(api_key, "{\"query\":\"query { myself { pods { id name desiredStatus } } }\"}", Instant::now() + Duration::from_secs(60));
    if let Ok(r) = r {
        for seg in r.split("{\"id\":\"").skip(1) {
            let id = seg.split('"').next().unwrap_or("").to_string();
            if seg.contains(&format!("\"name\":\"{POD_NAME}")) && !id.is_empty() {
                eprintln!("[validate] found pod {id} named {POD_NAME} after a failed deploy; terminating it");
                let mut p = Pod { api_key: api_key.to_string(), id, gpu: String::new(), hourly: 0.0, terminated: false };
                p.terminate();
            }
        }
    } else {
        eprintln!("[validate] WARNING: could not list pods after a failed deploy; check the RunPod console for '{POD_NAME}' pods");
    }
}

struct DeployCfg {
    gpu_filter: String,
    gpu_count: usize,
    max_cost: f64,
    min_vram: f64,
    min_mem: usize,
    min_vcpu: usize,
    disk_gb: usize,
    image: String,
    cloud: String,
}

/// Deploy ONE pod; candidates are tried cheapest-first until one deploy call returns a pod id.
fn deploy_pod(api_key: &str, c: &DeployCfg, pub_key: &str, deadline: Instant) -> Result<Pod, String> {
    let q = format!(
        "{{\"query\":\"query {{ gpuTypes {{ id displayName memoryInGb secureCloud communityCloud lowestPrice(input: {{gpuCount: {}, secureCloud: {}, supportPublicIp: true}}) {{ uninterruptablePrice stockStatus }} }} }}\"}}",
        c.gpu_count,
        c.cloud != "COMMUNITY"
    );
    let resp = gql(api_key, &q, deadline)?;
    let mut cands: Vec<(f64, String)> = Vec::new();
    for chunk in resp.split("{\"id\":\"").skip(1) {
        let Some(end) = chunk.find('"') else { continue };
        let gid = &chunk[..end];
        let disp = extract_json_str(chunk, "displayName").unwrap_or_default();
        if !gid.starts_with("NVIDIA") {
            continue;
        }
        if !c.gpu_filter.is_empty() && !gid.contains(&c.gpu_filter) && !disp.contains(&c.gpu_filter) {
            continue;
        }
        if extract_json_num(chunk, "memoryInGb").unwrap_or(0.0) < c.min_vram {
            continue;
        }
        let in_stock = chunk.contains("\"High\"") || chunk.contains("\"Medium\"") || chunk.contains("\"Low\"");
        // NOTE: lowestPrice(input: {gpuCount: N}) already returns the TOTAL hourly price for N GPUs
        // (verified: 8x A100-SXM = 17.52 = 8 x 2.19), so it must not be multiplied by gpu_count again.
        if let Some(total) = extract_json_num(chunk, "uninterruptablePrice") {
            let hourly = total;
            if total > 0.0 && hourly <= c.max_cost && in_stock {
                cands.push((hourly, gid.to_string()));
            }
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    if cands.is_empty() {
        return Err(format!("no in-stock NVIDIA GPU matching '{}' (x{}, >= {} GB) under ${:.2}/hr", c.gpu_filter, c.gpu_count, c.min_vram, c.max_cost));
    }
    let esc = pub_key.replace('"', "\\\"");
    for (hourly, gid) in cands.into_iter().take(4) {
        if stopped() || Instant::now() >= deadline {
            break;
        }
        println!("[validate] deploying {gid} x{} ({}, ~${hourly:.3}/hr <= ${:.2}/hr) ...", c.gpu_count, c.cloud, c.max_cost);
        let body = format!(
            "{{\"query\":\"mutation($input: PodFindAndDeployOnDemandInput!) {{ podFindAndDeployOnDemand(input: $input) {{ id desiredStatus costPerHr }} }}\",\"variables\":{{\"input\":{{\"cloudType\":\"{}\",\"supportPublicIp\":true,\"gpuCount\":{},\"volumeInGb\":0,\"containerDiskInGb\":{},\"minVcpuCount\":{},\"minMemoryInGb\":{},\"gpuTypeId\":\"{gid}\",\"name\":\"{POD_NAME}\",\"imageName\":\"{}\",\"ports\":\"22/tcp\",\"volumeMountPath\":\"/workspace\",\"env\":[{{\"key\":\"PUBLIC_KEY\",\"value\":\"{esc}\"}}]}}}}}}",
            c.cloud, c.gpu_count, c.disk_gb, c.min_vcpu, c.min_mem, c.image
        );
        match gql(api_key, &body, deadline) {
            Ok(r) => {
                if let Some(id) = extract_json_str(&r, "id") {
                    let price = extract_json_num(&r, "costPerHr").filter(|p| *p > 0.0).unwrap_or(hourly);
                    return Ok(Pod { api_key: api_key.to_string(), id, gpu: gid, hourly: price, terminated: false });
                }
                eprintln!("[validate] {gid}: no pod id in response: {}", r.chars().take(300).collect::<String>());
            }
            Err(e) => eprintln!("[validate] {gid}: {e}"),
        }
    }
    Err("failed to deploy a pod".into())
}

fn wait_for_ssh(pod: &Pod, priv_key: &str, deadline: Instant, big_disk: bool) -> Result<(String, u16), String> {
    // large container disks take longer to provision
    let ssh_deadline = deadline.min(Instant::now() + Duration::from_secs(if big_disk { 1200 } else { 600 }));
    let q = format!("{{\"query\":\"query {{ pod(input: {{podId: \\\"{}\\\"}}) {{ desiredStatus runtime {{ ports {{ ip isIpPublic privatePort publicPort }} }} }} }}\"}}", pod.id);
    while Instant::now() < ssh_deadline && !stopped() {
        let resp = gql(&pod.api_key, &q, ssh_deadline)?;
        if !resp.contains("\"desiredStatus\":\"RUNNING\"") {
            return Err(format!("pod {} is not RUNNING: {}", pod.id, resp.chars().take(200).collect::<String>()));
        }
        for seg in resp.split('{') {
            if seg.contains("\"privatePort\":22") && seg.contains("\"isIpPublic\":true") {
                if let (Some(ip), Some(port)) = (extract_json_str(seg, "ip"), extract_json_num(seg, "publicPort")) {
                    let p = port as u16;
                    if ssh_capture(&ip, p, priv_key, "echo READY", ssh_deadline).map(|o| o.contains("READY")).unwrap_or(false) {
                        return Ok((ip, p));
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_secs(5));
    }
    Err("timed out waiting for SSH".into())
}

// ------------------------------------------------------------------------------------------------ remote script

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

struct Plan {
    stages: Vec<String>,
    hf_model: String,
    hf_revision: String,
    gpu_count: usize,
    fail_fast: bool,
    extra: Vec<String>,
    sft_steps: usize,
    seq: usize,
    /// HF checkpoint size in GB (index.json total_size; 0 = unknown).
    model_gb: f64,
}

impl Plan {
    /// `--devices` flag for real-model stages (auto layer split over all GPUs).
    fn dev(&self) -> String {
        if self.gpu_count > 1 {
            format!(" --devices {}", (0..self.gpu_count).map(|d| d.to_string()).collect::<Vec<_>>().join(","))
        } else {
            String::new()
        }
    }
    /// Large model (> 100 GB of weights): shorter runs, longer timeouts.
    fn big(&self) -> bool {
        self.model_gb > 100.0
    }
    /// Per-stage timeout (seconds) scaled with the checkpoint size (30B ~ 61 GB -> 1x).
    fn tmo(&self, base_min: f64) -> u64 {
        // load time grows with size, run sizes shrink for big models: sub-linear scaling
        let scale = (self.model_gb / 61.0).clamp(1.0, 16.0).sqrt();
        (base_min * scale * 60.0) as u64
    }
}

const SFT_DATA: &str = r#"{"messages":[{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"The capital of France is Paris."}]}
{"messages":[{"role":"user","content":"Write a Rust function that adds two i32 values."},{"role":"assistant","content":"```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```"}]}
{"messages":[{"role":"user","content":"What is 17 * 3?"},{"role":"assistant","content":"17 * 3 = 51."}]}
{"messages":[{"role":"user","content":"Name a memory-safety bug class in C."},{"role":"assistant","content":"A classic example is a heap buffer overflow: writing past the end of a heap allocation."}]}
{"messages":[{"role":"user","content":"Translate 'good morning' to German."},{"role":"assistant","content":"Guten Morgen."}]}
{"messages":[{"role":"user","content":"What does `unsafe` mean in Rust?"},{"role":"assistant","content":"`unsafe` marks code where the compiler cannot verify memory safety, so the programmer must uphold the invariants."}]}
{"messages":[{"role":"user","content":"Is 91 prime?"},{"role":"assistant","content":"No. 91 = 7 * 13."}]}
{"messages":[{"role":"user","content":"Give one use of a mutex."},{"role":"assistant","content":"A mutex serializes access to shared data so only one thread mutates it at a time."}]}
"#;

const GRPO_DATA: &str = r#"{"prompt":"What is 12 + 30? Reply with only the number.","answer":"42"}
{"prompt":"What is 9 * 8? Reply with only the number.","answer":"72"}
{"prompt":"What is 100 - 37? Reply with only the number.","answer":"63"}
{"prompt":"What is 144 / 12? Reply with only the number.","answer":"12"}
"#;

const DPO_DATA: &str = r#"{"prompt":"Say hello politely.","chosen":"Hello! How can I help you today?","rejected":"what"}
{"prompt":"What is 2+2?","chosen":"2 + 2 = 4.","rejected":"2 + 2 = 5."}
"#;

fn remote_script(p: &Plan) -> String {
    let mut s = String::new();
    s.push_str("#!/usr/bin/env bash\nset -uo pipefail\nexport PATH=\"/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH\"\nexport CARGO_TERM_COLOR=never\ncd /workspace/helium\nFAILED=\"\"\nT_ALL=$SECONDS\n");
    s.push_str(&format!("FAIL_FAST={}\nexport HF_REPO={} HF_REV={}\n", if p.fail_fast { 1 } else { 0 }, shell_quote(&p.hf_model), shell_quote(&p.hf_revision)));
    s.push_str(
        r#"stage() {
  local name="$1"; shift
  echo "=== STAGE $name START $(date -u +%H:%M:%S)"
  local t0=$SECONDS
  local m0=$(wc -l < /workspace/gpumem.log 2>/dev/null || echo 0)
  ( set -e; "$@" )
  local rc=$?
  tail -n +$((m0+1)) /workspace/gpumem.log 2>/dev/null | awk -F', *' 'NF>=2 {if ($2>m[$1]) m[$1]=$2} END {s=""; for (g in m) s=s" gpu"g"="m[g]"MiB"; if (s!="") print "=== peak GPU memory during stage:"s}'
  if [ $rc -eq 0 ]; then echo "=== STAGE $name OK $((SECONDS-t0))s"; else echo "=== STAGE $name FAIL rc=$rc $((SECONDS-t0))s"; FAILED="$FAILED $name"; if [ "$FAIL_FAST" = 1 ] || [ "$name" = build ]; then echo "=== ABORT"; exit 1; fi; fi
}
H=./target/release/helium
G=./target/release/examples/qwen3moe_gpu
M=/workspace/models/hf
Q=/workspace/models/model.hsfq
export H G M Q
echo "=== host: $(nproc) vCPU, $(free -g | awk '/Mem:/{print $2}') GB RAM, disk: $(df -h /workspace | tail -1 | awk '{print $4}') free"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > /workspace/gpumem.log 2>/dev/null & )
"#,
    );
    s.push_str("cat > /workspace/sft.jsonl <<'HSF_EOF'\n");
    s.push_str(SFT_DATA);
    s.push_str("HSF_EOF\ncat > /workspace/grpo.jsonl <<'HSF_EOF'\n");
    s.push_str(GRPO_DATA);
    s.push_str("HSF_EOF\ncat > /workspace/dpo.jsonl <<'HSF_EOF'\n");
    s.push_str(DPO_DATA);
    s.push_str("HSF_EOF\ncat README.md docs/*.md > /workspace/eval.txt\n");
    for st in &p.stages {
        let body: String = match st.as_str() {
            "build" => r#"stage build bash -c '
  set -euo pipefail
  if ! command -v cargo >/dev/null 2>&1; then curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable; fi
  export PATH="$HOME/.cargo/bin:$PATH"
  if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq g++; fi
  if ! command -v nvcc >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq nvidia-cuda-toolkit; fi
  nvcc --version | tail -1; cargo --version
  cargo build --release --no-default-features --features cuda -p helium-cli
  cargo build --release --no-default-features --features cuda -p helium-moe --example qwen3moe_gpu'"#
                .to_string(),
            "kernels" => "stage kernels $G kernels".into(),
            "moe-selftest" => "stage moe-selftest bash -c '$G selftest && $G selftest --variant 1 && $G selftest --devices 0,0 --split 2,2 && $G selftest --expert-lora'".into(),
            "moe-selftest-2gpu" => "stage moe-selftest-2gpu bash -c '$G selftest --devices 0,1 --split 2,2 && $G selftest --devices 0,1 --split 1,3 --variant 1 && $G selftest --devices 0,1 --expert-lora && $G selftest --devices 0,1 --split 3,1 --variant 1 --expert-lora'".into(),
            "gen-tiny" => "stage gen-tiny bash -c '$G generate --tiny --n-prompts 8 --prompt-len 64 --max-new 64 && $G generate --tiny --group 4 --max-new 64 --temperature 1'".into(),
            "dense-selftest" => "stage dense-selftest $H cuda-selftest".into(),
            "cli-smoke" => r#"stage cli-smoke bash -c '
  set -euo pipefail
  F=/workspace/fx; rm -rf $F; $H moe fixture --out $F
  $H moe eval --backend cuda --model $F --text /workspace/eval.txt --ctx 128 --max-windows 8 --batch 2 --prompt "hello"
  $H moe generate --backend cuda --model $F --prompt "hi" --max-new 16 --n 4 --temperature 1
  $H moe sft --backend cuda --model $F --data /workspace/sft.jsonl --out /workspace/fx_sft --steps 6 --batch 2 --seq 256 --lr 1e-3 --eval-frac 0.25 --eval-every 3
  $H moe dpo --backend cuda --model $F --data /workspace/dpo.jsonl --out /workspace/fx_dpo --steps 3 --pairs 2 --seq 128 --adapter /workspace/fx_sft/adapter.safetensors
  $H moe grpo --backend cuda --model $F --prompts /workspace/grpo.jsonl --out /workspace/fx_grpo --steps 2 --group 4 --prompts-per-step 2 --max-new 16 --micro 8 --reward exact
  ( $H moe serve --backend cuda --model $F --port 18080 --max-ctx 512 > /workspace/fx_serve.log 2>&1 & echo $! > /workspace/fx_serve.pid )
  trap "kill $(cat /workspace/fx_serve.pid) 2>/dev/null || true" EXIT
  for i in $(seq 1 60); do curl -s localhost:18080/health >/dev/null && break; sleep 1; done
  curl -sS --fail-with-body --max-time 60 localhost:18080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}"; echo
  curl -sS --fail-with-body -N --max-time 60 localhost:18080/v1/chat/completions -H "Content-Type: application/json" -d "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}" | tail -3 | tee /workspace/fx_stream.txt
  ! grep -q "\"error\"" /workspace/fx_stream.txt'"#
                .to_string(),
            "unit" => "stage unit cargo test --release --no-default-features --features cuda -p helium-moe".into(),
            "hf-download" => r#"stage hf-download bash -c '
  set -euo pipefail
  mkdir -p $M
  AUTH=(); if [ -n "${HF_TOKEN:-}" ]; then AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
  curl -sSL --fail "${AUTH[@]}" "https://huggingface.co/api/models/$HF_REPO/tree/$HF_REV" -o /workspace/hf_tree.json
  grep -o "\"path\":\"[^\"]*\"" /workspace/hf_tree.json | sed "s/\"path\":\"//; s/\"$//" | grep -E "(\.json|\.safetensors|\.jinja|\.txt)$" > /workspace/hf_files.txt
  echo "files: $(tr "\n" " " < /workspace/hf_files.txt)"
  t0=$SECONDS
  xargs -P 8 -I{} curl -sSL --fail --retry 5 --retry-delay 3 -C - "${AUTH[@]}" -o "$M/{}" "https://huggingface.co/$HF_REPO/resolve/$HF_REV/{}" < /workspace/hf_files.txt
  du -sh $M; echo "download took $((SECONDS-t0))s"
  test -f $M/config.json && test -f $M/tokenizer.json'"#
                .to_string(),
            "hf-convert" => format!("stage hf-convert timeout {} bash -c '$H moe convert --model $M --out $Q && $H moe plan --model $Q --seq {seq}{dev} --gpu-mem-gb $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk \"{{print int(\\$1/1024)}}\") && rm -f $M/*.safetensors'", p.tmo(30.0), seq = p.seq, dev = p.dev()),
            "hf-stream-convert" => format!(
                "stage hf-stream-convert timeout {} bash -c 'mkdir -p /workspace/models && $H moe convert --hf-repo \"$HF_REPO\" --revision \"$HF_REV\" --out $Q --download-dir /workspace/models/dl --keep 3 --dl-jobs 4 && ls -la /workspace/models && df -h /workspace | tail -1 && $H moe plan --model $Q --seq {seq}{dev} --gpu-mem-gb $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk \"{{print int(\\$1/1024)}}\")'",
                // budget: download at >= 200 MB/s + 15 min
                (p.model_gb.max(60.0) / 0.2 + 900.0) as u64,
                seq = p.seq,
                dev = p.dev()
            ),
            "hf-eval" => {
                let (w, mn) = if p.big() { (4, 16) } else { (8, 24) };
                format!("stage hf-eval timeout {} $H moe eval --backend cuda --model $Q{} --text /workspace/eval.txt --ctx {seq} --max-windows {w} --batch 1 --prompt \"The capital of France is\" --raw --max-new {mn}", p.tmo(10.0), p.dev(), seq = p.seq)
            }
            "hf-generate" => {
                let (a, b) = if p.big() { (64, 128) } else { (160, 400) };
                format!("stage hf-generate timeout {} bash -c '$H moe generate --backend cuda --model $Q{d} --prompt \"Write a Rust function that reverses a string.\" --max-new {a} --temperature 0 --no-think && $H moe generate --backend cuda --model $Q{d} --prompt \"What is 23 * 19?\" --max-new {b} --temperature 0.6 --show-think --n 2'", p.tmo(10.0), d = p.dev())
            }
            "hf-sft" => {
                let (steps, seq) = if p.big() { (p.sft_steps.min(4), 1024) } else { (p.sft_steps, 512) };
                format!("stage hf-sft timeout {} $H moe sft --backend cuda --model $Q{} --data /workspace/sft.jsonl --out /workspace/hf_sft --steps {steps} --batch 1 --grad-accum 2 --seq {seq} --lr 1e-4 --warmup 1 --eval-frac 0.25 --eval-every {} --no-think", p.tmo(12.0), p.dev(), (steps / 2).max(1))
            }
            "hf-grpo" => {
                let (steps, group, mn) = if p.big() { (1, 2, 32) } else { (2, 4, 64) };
                format!("stage hf-grpo timeout {} $H moe grpo --backend cuda --model $Q{} --adapter /workspace/hf_sft/adapter.safetensors --prompts /workspace/grpo.jsonl --out /workspace/hf_grpo --steps {steps} --group {group} --prompts-per-step 2 --max-new {mn} --max-prompt 256 --micro {group} --no-think --reward exact --lr 1e-5", p.tmo(10.0), p.dev())
            }
            "hf-serve" => format!(
                r#"stage hf-serve timeout {} bash -c '
  set -euo pipefail
  ( $H moe serve --backend cuda --model $Q{} --port 18081 --max-ctx 4096 > /workspace/hf_serve.log 2>&1 & echo $! > /workspace/hf_serve.pid )
  trap "kill $(cat /workspace/hf_serve.pid) 2>/dev/null || true" EXIT
  for i in $(seq 1 1800); do curl -s localhost:18081/health >/dev/null && break; sleep 1; done
  grep -E "loaded|gpu [0-9]" /workspace/hf_serve.log || true
  curl -sS --fail-with-body --max-time 600 localhost:18081/v1/chat/completions -H "Content-Type: application/json" -d "{{\"messages\":[{{\"role\":\"user\",\"content\":\"Say hi in five words.\"}}],\"max_tokens\":64,\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}"; echo'"#,
                p.tmo(12.0),
                p.dev()
            ),
            "train-bench" => format!("stage train-bench timeout {} $G train-bench --model $Q{} --batch 1 --seq {} --steps {}", p.tmo(10.0), p.dev(), p.seq, if p.big() { 2 } else { 3 }),
            other => format!("echo \"=== unknown stage {other} (skipped)\""),
        };
        s.push_str(&body);
        s.push('\n');
    }
    for (i, e) in p.extra.iter().enumerate() {
        s.push_str(&format!("stage extra{} bash -c {}\n", i + 1, shell_quote(e)));
    }
    let _ = p.gpu_count;
    s.push_str("echo \"=== ALL DONE in $((SECONDS-T_ALL))s; failed stages:${FAILED:- none}\"\nif [ -n \"$FAILED\" ]; then exit 1; fi\nexit 0\n");
    s
}

// ------------------------------------------------------------------------------------------------ main

/// Total checkpoint size (GB) from `model.safetensors.index.json` on the Hub (0 if unavailable).
fn hf_total_gb(repo: &str, rev: &str) -> f64 {
    let url = format!("https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json");
    let child = Command::new("curl").args(["-sSL", "--fail", "--max-time", "30", "-K", "-", &url]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn();
    let Ok(mut child) = child else { return 0.0 };
    if let Some(mut sin) = child.stdin.take() {
        if let Ok(t) = env::var("HF_TOKEN") {
            let _ = writeln!(sin, "header = \"Authorization: Bearer {}\"", t.trim().replace('"', ""));
        }
    }
    let Ok(out) = child.wait_with_output() else { return 0.0 };
    if !out.status.success() {
        eprintln!("[validate] could not fetch {url}; assuming a small single-file checkpoint");
        return 0.0;
    }
    extract_json_num(&String::from_utf8_lossy(&out.stdout), "total_size").map(|b| b / 1e9).unwrap_or(0.0)
}

struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn acquire_lock(repo: &Path) -> Result<Lock, String> {
    let dir = repo.join("target");
    let _ = fs::create_dir_all(&dir);
    let p = dir.join("run_pod_validate.lock");
    if let Ok(old) = fs::read_to_string(&p) {
        let pid = old.trim();
        let alive = Command::new("kill").args(["-0", pid]).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false);
        if alive {
            return Err(format!("another run_pod_validate (pid {pid}) is active ({}); refusing to start a second pod", p.display()));
        }
    }
    fs::write(&p, std::process::id().to_string()).map_err(|e| e.to_string())?;
    Ok(Lock(p))
}

fn append_ledger(path: &Path, line: &str) {
    if let Some(d) = path.parent() {
        let _ = fs::create_dir_all(d);
    }
    let new = !path.exists();
    match fs::OpenOptions::new().create(true).append(true).open(path) {
        Ok(mut f) => {
            if new {
                let _ = writeln!(f, "utc_start,pod_id,gpu,gpu_count,usd_per_hr,minutes,est_cost_usd,status,stages,tag");
            }
            let _ = writeln!(f, "{line}");
            println!("[validate] ledger += {line}");
        }
        Err(e) => eprintln!("[validate] cannot write ledger {}: {e}", path.display()),
    }
}

fn usage() -> ! {
    eprintln!("usage: run_pod_validate --max-cost <usd/hr> --max-minutes <N> --ledger <file.csv> [--gpu-filter <substr>] [--gpu-count 1|2]");
    eprintln!("         [--container-disk-gb 60] [--min-vram 24] [--min-mem 32] [--min-vcpu 8] [--cloud SECURE|COMMUNITY|ALL] [--image <img>]");
    eprintln!("         [--stages a,b,c] [--hf-model <org/repo>] [--hf-revision main] [--seq 2048] [--sft-steps 10] [--extra-cmd <sh>]...");
    eprintln!("         [--max-total <usd>] [--fail-fast] [--poll-secs 20] [--tag <t>] [--dry-run]   (see the header of scripts/run_pod_validate.rs)");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
    }
    let max_cost: f64 = match get_arg(&args, "--max-cost").and_then(|v| v.parse().ok()) {
        Some(v) if v > 0.0 => v,
        _ => usage(),
    };
    let mut max_minutes: f64 = match get_arg(&args, "--max-minutes").and_then(|v| v.parse().ok()) {
        Some(v) if v > 0.0 => v,
        _ => usage(),
    };
    let ledger = match get_arg(&args, "--ledger") {
        Some(l) => PathBuf::from(l),
        None => usage(),
    };
    let gpu_count: usize = get_arg(&args, "--gpu-count").and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 8);
    let hf_model = get_arg(&args, "--hf-model").unwrap_or_default();
    if let Some(total) = get_arg(&args, "--max-total").and_then(|v| v.parse::<f64>().ok()) {
        // never let the wall-clock cap exceed the total budget at the max hourly price
        max_minutes = max_minutes.min(total / max_cost * 60.0);
    }
    let hf_revision = get_arg(&args, "--hf-revision").unwrap_or_else(|| "main".into());
    // checkpoint size from the public index.json (one small curl; also in --dry-run) -> streaming convert,
    // timeouts and run sizes
    let model_gb = if hf_model.is_empty() { 0.0 } else { hf_total_gb(&hf_model, &hf_revision) };
    let stream_convert = if args.iter().any(|a| a == "--no-stream-convert") {
        false
    } else {
        args.iter().any(|a| a == "--stream-convert") || model_gb > 100.0
    };
    let mut stages: Vec<String> = match get_arg(&args, "--stages") {
        Some(s) => s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        None => {
            let mut v: Vec<String> = ["build", "kernels", "moe-selftest", "gen-tiny", "dense-selftest", "cli-smoke"].iter().map(|s| s.to_string()).collect();
            if gpu_count > 1 {
                v.insert(3, "moe-selftest-2gpu".into());
            }
            if !hf_model.is_empty() {
                if stream_convert {
                    v.push("hf-stream-convert".into());
                } else {
                    v.extend(["hf-download", "hf-convert"].iter().map(|s| s.to_string()));
                }
                v.extend(["hf-eval", "hf-generate", "train-bench", "hf-sft", "hf-grpo", "hf-serve"].iter().map(|s| s.to_string()));
            }
            v
        }
    };
    if stages.first().map(|s| s.as_str()) != Some("build") {
        stages.insert(0, "build".into());
    }
    if stages.iter().any(|s| s == "hf-download" || s == "hf-stream-convert") && hf_model.is_empty() {
        eprintln!("--hf-model is required for the hf-download / hf-stream-convert stages");
        std::process::exit(2);
    }
    let plan = Plan {
        stages: stages.clone(),
        hf_model: if hf_model.is_empty() { "Qwen/Qwen3-30B-A3B".into() } else { hf_model.clone() },
        hf_revision,
        gpu_count,
        fail_fast: args.iter().any(|a| a == "--fail-fast"),
        extra: get_all(&args, "--extra-cmd"),
        sft_steps: get_arg(&args, "--sft-steps").and_then(|v| v.parse().ok()).unwrap_or(10),
        seq: get_arg(&args, "--seq").and_then(|v| v.parse().ok()).unwrap_or(2048),
        model_gb,
    };
    if !hf_model.is_empty() {
        println!(
            "[validate] {hf_model}: {:.1} GB bf16 checkpoint -> {} convert{}",
            model_gb,
            if stream_convert { "streaming" } else { "download-then" },
            if plan.big() { "; large-model run sizes (seq 2048, short runs) and scaled stage timeouts" } else { "" }
        );
    }
    let dc = DeployCfg {
        gpu_filter: get_arg(&args, "--gpu-filter").unwrap_or_default(),
        gpu_count,
        max_cost,
        min_vram: get_arg(&args, "--min-vram").and_then(|v| v.parse().ok()).unwrap_or(24.0),
        min_mem: get_arg(&args, "--min-mem").and_then(|v| v.parse().ok()).unwrap_or(32),
        min_vcpu: get_arg(&args, "--min-vcpu").and_then(|v| v.parse().ok()).unwrap_or(8),
        disk_gb: get_arg(&args, "--container-disk-gb").and_then(|v| v.parse().ok()).unwrap_or(60),
        image: get_arg(&args, "--image").unwrap_or_else(|| "runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404".into()),
        cloud: get_arg(&args, "--cloud").unwrap_or_else(|| "SECURE".into()),
    };
    let poll = Duration::from_secs(get_arg(&args, "--poll-secs").and_then(|v| v.parse().ok()).unwrap_or(20).max(5));
    let downloads = get_all(&args, "--download");
    let tag = get_arg(&args, "--tag").unwrap_or_default();
    let script = remote_script(&plan);
    println!(
        "[validate] plan: gpu '{}' x{} <= ${:.2}/hr, disk {} GB, HARD LIMIT {:.1} min (worst case ${:.2}), stages: {}",
        dc.gpu_filter,
        gpu_count,
        max_cost,
        dc.disk_gb,
        max_minutes,
        max_cost * max_minutes / 60.0,
        stages.join(",")
    );
    if args.iter().any(|a| a == "--dry-run") {
        println!("----- remote validate.sh -----\n{script}----- end -----\n[validate] dry run: nothing deployed.");
        return;
    }

    install_signal_handlers();
    let repo_root = env::current_dir().expect("cwd");
    let _lock = match acquire_lock(&repo_root) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    let api_key = load_api_key(&repo_root).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1)
    });
    let (priv_key, pub_key) = load_ssh_key().unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1)
    });
    let started = Instant::now();
    let utc_start = utc_now();
    let deadline = started + Duration::from_secs_f64(max_minutes * 60.0);
    match existing_validate_pods(&api_key, deadline) {
        Ok(v) if !v.is_empty() => {
            eprintln!("Error: {} '{POD_NAME}' pod(s) already exist ({}); terminate them first. Refusing to start another.", v.len(), v.join(", "));
            std::process::exit(1);
        }
        Ok(_) => {}
        Err(e) => {
            eprintln!("Error: cannot list existing pods ({e}); refusing to deploy blind.");
            std::process::exit(1);
        }
    }

    let mut pod = match deploy_pod(&api_key, &dc, &pub_key, deadline) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {e}");
            // a deploy call that was interrupted / timed out may still have created a pod server-side
            cleanup_orphans(&api_key);
            append_ledger(&ledger, &format!("{utc_start},-,-,{gpu_count},0,0,0,deploy_failed,{},{tag}", stages.join("|")));
            std::process::exit(1);
        }
    };
    println!("[validate] pod {} ({} x{}, ${:.3}/hr) deployed after {:.0}s", pod.id, pod.gpu, gpu_count, pod.hourly, started.elapsed().as_secs_f64());

    let log_dir = repo_root.join("artifacts").join("pod_validate");
    let local_log = log_dir.join(format!("{}{}{}.log", utc_start.replace(':', ""), if tag.is_empty() { "" } else { "_" }, tag));
    let res = (|| -> Result<(), String> {
        let (ip, port) = wait_for_ssh(&pod, &priv_key, deadline, dc.disk_gb > 150)?;
        println!("[validate] SSH ready: ssh -p {port} root@{ip}  (+{:.0}s)", started.elapsed().as_secs_f64());
        ssh_capture(&ip, port, &priv_key, "mkdir -p /workspace/helium /workspace/models", deadline)?;
        // upload the repo (tar | ssh), bounded by the deadline
        let tar = Command::new("tar")
            .env("COPYFILE_DISABLE", "1")
            .args(["-C", &repo_root.display().to_string(), "--exclude=target", "--exclude=artifacts", "--exclude=models", "--exclude=.git", "-czf", "-", "."])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut a = ssh_base(&ip, port, &priv_key);
        a.push("tar --no-same-owner -C /workspace/helium -xzf -".into());
        let untar = Command::new("ssh").args(&a).stdin(tar.stdout.ok_or("tar stdout")?).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
        let out = wait_child(untar, deadline, "upload")?;
        if !out.status.success() {
            return Err(format!("upload failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        println!("[validate] repo uploaded (+{:.0}s)", started.elapsed().as_secs_f64());
        ssh_write_file(&ip, port, &priv_key, "/workspace/helium/validate.sh", &script, deadline)?;
        if let Ok(tok) = env::var("HF_TOKEN") {
            ssh_write_file(&ip, port, &priv_key, "/workspace/.hf_token", &tok, deadline)?;
        }
        // fully detached launch: `rm ...;` then a single nohup'ed command with all fds redirected, so this
        // SSH call returns immediately and a dropped connection cannot kill the run
        ssh_capture(
            &ip,
            port,
            &priv_key,
            "rm -f /workspace/validate.exit /workspace/validate.log; nohup bash -c 'if [ -f /workspace/.hf_token ]; then export HF_TOKEN=$(cat /workspace/.hf_token); rm -f /workspace/.hf_token; fi; bash /workspace/helium/validate.sh; echo $? > /workspace/validate.exit' > /workspace/validate.log 2>&1 < /dev/null & echo launched",
            deadline,
        )?;
        let _ = fs::create_dir_all(&log_dir);
        let mut logf = fs::File::create(&local_log).ok();
        let mut printed = 0usize;
        let mut errs = 0usize;
        let mut next_poll = Instant::now();
        loop {
            while Instant::now() < next_poll {
                if stopped() {
                    return Err(format!("interrupted by signal {}", STOP_SIG.load(Ordering::SeqCst)));
                }
                if Instant::now() >= deadline {
                    return Err(format!("HARD LIMIT of {max_minutes:.1} min reached"));
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            next_poll = Instant::now() + poll;
            let cmd = format!("tail -n +{} /workspace/validate.log 2>/dev/null | head -n 4000; if [ -f /workspace/validate.exit ]; then echo \"__EXIT__:$(cat /workspace/validate.exit)\"; fi", printed + 1);
            match ssh_capture(&ip, port, &priv_key, &cmd, deadline) {
                Ok(out) => {
                    errs = 0;
                    let mut code = None;
                    let lines: Vec<&str> = out.lines().collect();
                    let has_exit = lines.last().is_some_and(|l| l.starts_with("__EXIT__:"));
                    for l in &lines {
                        if let Some(c) = l.strip_prefix("__EXIT__:") {
                            code = c.trim().parse::<i32>().ok();
                        } else {
                            println!("{l}");
                            if let Some(f) = logf.as_mut() {
                                let _ = writeln!(f, "{l}");
                            }
                            printed += 1;
                        }
                    }
                    // only finish once the whole log has been streamed (the head -n cap may truncate a poll)
                    if let (Some(c), true) = (code, has_exit && lines.len() < 4001) {
                        let el = started.elapsed().as_secs_f64() / 60.0;
                        println!("[validate] remote script exited with {c} after {el:.1} min");
                        if c == 0 {
                            for spec in &downloads {
                                if let Some((rem, loc)) = spec.split_once(':') {
                                    let lp = Path::new(loc);
                                    if let Some(par) = lp.parent() { let _ = fs::create_dir_all(par); }
                                    println!("[validate] downloading {rem} -> {loc} ...");
                                    let st = Command::new("scp")
                                        .args([
                                            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                                            "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                                            "-r", "-P", &port.to_string(), "-i", &priv_key,
                                            &format!("root@{ip}:{rem}"), loc,
                                        ])
                                        .status()
                                        .map_err(|e| format!("scp {rem}: {e}"))?;
                                    if !st.success() {
                                        eprintln!("[validate] WARNING: scp failed for {rem} -> {loc}");
                                    }
                                }
                            }
                            return Ok(());
                        }
                        return Err(format!("remote validation failed (exit {c}); see {}", local_log.display()));
                    }
                    if code.is_some() {
                        next_poll = Instant::now();
                    }
                }
                Err(e) => {
                    errs += 1;
                    eprintln!("[validate] poll error {errs}/12: {e}");
                    if errs >= 12 {
                        return Err("lost SSH connectivity for 12 consecutive polls".into());
                    }
                }
            }
        }
    })();

    pod.terminate();
    let minutes = started.elapsed().as_secs_f64() / 60.0;
    let cost = pod.hourly * minutes / 60.0;
    let status = match &res {
        Ok(()) => "ok".to_string(),
        Err(e) if e.contains("HARD LIMIT") => "timeout".into(),
        Err(e) if e.contains("interrupted") => "interrupted".into(),
        Err(_) => "failed".into(),
    };
    println!("[validate] elapsed {minutes:.1} min | ${:.3}/hr | estimated cost ${cost:.3} | status {status} | log {}", pod.hourly, local_log.display());
    append_ledger(&ledger, &format!("{utc_start},{},{},{gpu_count},{:.4},{minutes:.2},{cost:.4},{status},{},{tag}", pod.id, pod.gpu.replace(',', " "), pod.hourly, stages.join("|")));
    if let Err(e) = res {
        eprintln!("Error: {e}");
        drop(pod);
        std::process::exit(1);
    }
}
