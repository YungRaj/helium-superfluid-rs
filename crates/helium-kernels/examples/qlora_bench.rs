//! NF4 tensor-core GEMM benchmark (old v1 vs new v2 kernel) at Qwen3-MoE layer shapes + QLoRA self-test.
//!   cargo run --release --no-default-features --features cuda -p helium-kernels --example qlora_bench -- \
//!       [tokens hidden inter experts top_k bm iters]
//! Without arguments: self-test, then Qwen3-30B-A3B (H 2048, I 768) and Qwen3-235B-A22B (H 4096, I 1536)
//! with E 128, k 8 at T = 2048 / 4096, row tiles auto / 64 / 128. Prints per-mode ms, TFLOP/s, speedup and
//! the v1-vs-v2 max abs difference (expected 0: the kernels are bit-identical).
use helium_kernels::{qlora_bench_moe, qlora_selftest, QLORA_BENCH_MODES, QLORA_SELFTEST_N, QLORA_SELFTEST_NAMES, QLORA_SELFTEST_TOLS};

fn run(t: usize, h: usize, i: usize, e: usize, k: usize, bm: usize, iters: usize) -> Result<(), String> {
    let Some((modes, bm_used, pad)) = qlora_bench_moe(t, h, i, e, k, iters, bm)? else {
        return Err("CUDA unavailable / device < sm_80".into());
    };
    println!("T {t} H {h} I {i} E {e} k {k} | bm {bm_used} (requested {bm}) | padded/real rows {pad:.3}");
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for (n, m) in QLORA_BENCH_MODES.iter().zip(modes.iter()) {
        println!(
            "  {n:<16} v1 {:>8.3} ms {:>6.1} TFLOP/s | v2 {:>8.3} ms {:>6.1} TFLOP/s | x{:.2} | max|v2-v1| {:.1e}",
            m.v1_ms, m.v1_tflops, m.v2_ms, m.v2_tflops, m.v1_ms / m.v2_ms, m.max_abs_diff
        );
    }
    for m in &modes[..4] {
        s1 += m.v1_ms;
        s2 += m.v2_ms;
    }
    println!("  grouped MoE GEMMs fwd+bwd: v1 {s1:.3} ms, v2 {s2:.3} ms, x{:.2}", s1 / s2);
    Ok(())
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    if args.len() >= 5 {
        let g = |i: usize, d: usize| args.get(i).copied().unwrap_or(d);
        if let Err(e) = run(args[0], args[1], args[2], args[3], args[4], g(5, 0), g(6, 20)) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    match qlora_selftest(42) {
        Ok(Some(errs)) => {
            let mut ok = true;
            for j in 0..QLORA_SELFTEST_N - 1 {
                let pass = errs[j] < QLORA_SELFTEST_TOLS[j];
                ok &= pass;
                println!("selftest {:<18} {:.3e} {}", QLORA_SELFTEST_NAMES[j], errs[j], if pass { "ok" } else { "FAIL" });
            }
            println!("selftest: {}", if ok { "PASS" } else { "FAIL" });
        }
        Ok(None) => {
            eprintln!("CUDA unavailable / device < sm_80");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("selftest error: {e}");
            std::process::exit(1);
        }
    }
    for &(h, i) in &[(2048usize, 768usize), (4096, 1536)] {
        for &t in &[2048usize, 4096] {
            for &bm in &[0usize, 64, 128] {
                if let Err(e) = run(t, h, i, 128, 8, bm, 20) {
                    eprintln!("error: {e}");
                }
            }
        }
    }
}
