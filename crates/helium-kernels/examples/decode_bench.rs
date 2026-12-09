//! GPU decode-kernel benchmark + self-test (paged KV cache, decode / prefill attention, sampling).
//!   cargo run --release --no-default-features --features cuda -p helium-kernels --example decode_bench -- \
//!       [n_seqs ctx n_heads n_kv_heads head_dim prefill_len vocab iters]
//! Without arguments: self-test, then a small sweep of Qwen3-MoE-like shapes (hd 128, GQA 8 / 16).
use helium_kernels::decode_gpu::{decode_bench, decode_selftest, DECODE_SELFTEST_N, DECODE_SELFTEST_NAMES, DECODE_SELFTEST_TOLS};

fn run(a: [usize; 8]) -> Result<(), String> {
    let [n, ctx, h, kvh, hd, pf, v, it] = a;
    let Some(ms) = decode_bench(n, ctx, h, kvh, hd, pf, v, it)? else {
        return Err("CUDA unavailable".into());
    };
    // decode attention reads every cached K and V once: n * ctx * kvh * hd * 2 (K+V) * 2 bytes (bf16)
    let kv_bytes = (n * ctx * kvh * hd * 4) as f64;
    let flops_pf = 4.0 * (n * pf * h * hd) as f64 * (ctx as f64 + pf as f64 / 2.0);
    println!(
        "seqs {n:>3} ctx {ctx:>5} H {h:>2} KVH {kvh} hd {hd} | append {:.4} ms | decode {:.4} ms ({:.0} GB/s), 1 split {:.4} ms ({:.0} GB/s) | rope {:.4} ms | prefill {pf}x{n} {:.3} ms ({:.1} TFLOP/s) | sample V={v} {:.3} ms, greedy {:.3} ms, logprobs {:.3} ms",
        ms[0],
        ms[1],
        kv_bytes / (ms[1] as f64 * 1e6),
        ms[2],
        kv_bytes / (ms[2] as f64 * 1e6),
        ms[3],
        ms[4],
        if ms[4] > 0.0 { flops_pf / (ms[4] as f64 * 1e9) } else { 0.0 },
        ms[5],
        ms[6],
        ms[7]
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<usize> = std::env::args().skip(1).map(|s| s.parse::<usize>().map_err(|e| format!("{s}: {e}"))).collect::<Result<_, _>>()?;
    if args.len() == 8 {
        return run([args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]]);
    }
    match decode_selftest(1234)? {
        None => {
            println!("decode kernels: CUDA unavailable");
            return Ok(());
        }
        Some(e) => {
            let mut ok = true;
            for i in 0..DECODE_SELFTEST_N {
                let pass = i == DECODE_SELFTEST_N - 1 || e[i] < DECODE_SELFTEST_TOLS[i] || e[i] == -1.0;
                ok &= pass;
                println!("  {:<16} {:.3e} {}", DECODE_SELFTEST_NAMES[i], e[i], if pass { "" } else { "FAIL" });
            }
            if !ok || e[DECODE_SELFTEST_N - 1] != 1.0 {
                return Err("decode self-test failed".into());
            }
        }
    }
    for a in [
        [8, 2048, 32, 4, 128, 512, 151936, 20],
        [64, 2048, 32, 4, 128, 256, 151936, 20],
        [64, 8192, 32, 4, 128, 0, 151936, 10],
        [16, 4096, 64, 4, 128, 512, 151936, 10],
        [256, 1024, 32, 4, 128, 0, 151936, 10],
    ] {
        run(a)?;
    }
    Ok(())
}
