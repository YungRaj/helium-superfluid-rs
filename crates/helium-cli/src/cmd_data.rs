//! Data preparation, tokenization, CPT packing, RAG indexing/querying, and benchmark fetching commands.

use crate::args::{get_arg, has_flag, load_tokenizer_from_args};
use crate::bench;
use helium_core::RagIndex;
use helium_tokenizer::{BpeTokenizer, Tokenizer};
use helium_train::{collect_corpus_text, pack_cpt_corpus, CptPackConfig, TokenDataset};
use std::fs;
use std::path::PathBuf;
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
