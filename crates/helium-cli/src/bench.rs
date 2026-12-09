//! Base-model capability benchmarks for Helium Superfluid.
//!
//! * `helium fetch-bench` downloads standard zero-shot multiple-choice benchmarks (HellaSwag,
//!   ARC-Easy, ARC-Challenge, PIQA, SciQ, OpenBookQA, WinoGrande) from the Hugging Face
//!   datasets-server API and converts them into a uniform JSONL format.
//! * `helium eval-base` scores a checkpoint on those tasks with the standard log-likelihood
//!   protocol (pick the continuation with the highest log-probability; `acc` uses the raw sum,
//!   `acc_norm` divides by the continuation's byte length), and measures tokenizer-independent
//!   **bits-per-byte** on held-out text so models with different vocabularies can be compared.
//!
//! Uniform task format (one JSON object per line):
//! `{"task":"arc_easy","pairs":[["<context>","<continuation>"], ...],"label":2}`

use helium_core::json::{parse_json, JsonValue};
use helium_core::Transformer;
use helium_tokenizer::Tokenizer;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// One multiple-choice example: candidate `(context, continuation)` pairs and the gold index.
pub struct McExample {
    /// Candidate `(context, continuation)` pairs.
    pub pairs: Vec<(String, String)>,
    /// Index of the correct candidate.
    pub label: usize,
}

/// Benchmark definitions: (task name, dataset, config, split, chance accuracy).
const TASKS: &[(&str, &str, &str, &str, f32)] = &[
    ("hellaswag", "Rowan/hellaswag", "default", "validation", 0.25),
    ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test", 0.25),
    ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", 0.25),
    ("piqa", "baber/piqa", "default", "validation", 0.50),
    ("sciq", "allenai/sciq", "default", "test", 0.25),
    ("openbookqa", "allenai/openbookqa", "main", "test", 0.25),
    ("winogrande", "allenai/winogrande", "winogrande_xl", "validation", 0.50),
];

fn chance_for(task: &str) -> f32 {
    TASKS.iter().find(|t| t.0 == task).map(|t| t.4).unwrap_or(0.0)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn str_field<'a>(row: &'a JsonValue, key: &str) -> &'a str {
    row.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

/// lm-evaluation-harness style HellaSwag text cleanup.
fn hellaswag_preprocess(text: &str) -> String {
    let t = text.trim().replace(" [title]", ". ");
    let mut out = String::with_capacity(t.len());
    let mut depth = 0usize;
    for c in t.chars() {
        match c {
            '[' => depth += 1,
            ']' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.replace("  ", " ")
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Convert one datasets-server row into a uniform multiple-choice example.
fn convert_row(task: &str, row: &JsonValue) -> Option<McExample> {
    let mc = |ctx: String, conts: Vec<String>, label: usize| -> Option<McExample> {
        if conts.len() < 2 || label >= conts.len() {
            return None;
        }
        Some(McExample { pairs: conts.into_iter().map(|c| (ctx.clone(), c)).collect(), label })
    };
    match task {
        "hellaswag" => {
            let ctx = format!(
                "{}: {} {}",
                str_field(row, "activity_label"),
                str_field(row, "ctx_a"),
                capitalize(str_field(row, "ctx_b"))
            );
            let endings: Vec<String> = row
                .get("endings")?
                .as_arr()?
                .iter()
                .filter_map(|e| e.as_str())
                .map(|e| format!(" {}", hellaswag_preprocess(e)))
                .collect();
            let label: usize = str_field(row, "label").parse().ok()?;
            mc(hellaswag_preprocess(&ctx), endings, label)
        }
        "arc_easy" | "arc_challenge" | "openbookqa" => {
            let q = if task == "openbookqa" { str_field(row, "question_stem") } else { str_field(row, "question") };
            let choices = row.get("choices")?;
            let texts: Vec<String> = choices
                .get("text")?
                .as_arr()?
                .iter()
                .filter_map(|e| e.as_str())
                .map(|e| format!(" {e}"))
                .collect();
            let labels: Vec<&str> = choices.get("label")?.as_arr()?.iter().filter_map(|e| e.as_str()).collect();
            let key = str_field(row, "answerKey");
            let label = labels.iter().position(|l| *l == key)?;
            let ctx = if task == "openbookqa" { q.to_string() } else { format!("Question: {q}\nAnswer:") };
            mc(ctx, texts, label)
        }
        "piqa" => {
            let ctx = format!("Question: {}\nAnswer:", str_field(row, "goal"));
            let conts = vec![format!(" {}", str_field(row, "sol1")), format!(" {}", str_field(row, "sol2"))];
            let label = row.get("label")?.as_usize()?;
            mc(ctx, conts, label)
        }
        "sciq" => {
            let ctx = format!("{}\nQuestion: {}\nAnswer:", str_field(row, "support").trim(), str_field(row, "question"));
            let conts = vec![
                format!(" {}", str_field(row, "distractor1")),
                format!(" {}", str_field(row, "distractor2")),
                format!(" {}", str_field(row, "distractor3")),
                format!(" {}", str_field(row, "correct_answer")),
            ];
            mc(ctx.trim_start().to_string(), conts, 3)
        }
        "winogrande" => {
            // Partial scoring: contexts differ (option substituted), continuation is shared.
            let sentence = str_field(row, "sentence");
            let idx = sentence.find('_')?;
            let cont = format!(" {}", sentence[idx + 1..].trim());
            let prefix = &sentence[..idx];
            let pairs = vec![
                (format!("{prefix}{}", str_field(row, "option1")), cont.clone()),
                (format!("{prefix}{}", str_field(row, "option2")), cont),
            ];
            let label: usize = str_field(row, "answer").parse::<usize>().ok()?.checked_sub(1)?;
            Some(McExample { pairs, label })
        }
        _ => None,
    }
}

fn fetch_rows(dataset: &str, config: &str, split: &str, offset: usize, length: usize) -> Result<JsonValue, String> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    );
    for attempt in 0..5 {
        let out = Command::new("curl")
            .args(["-sS", "--fail", "--max-time", "60", &url])
            .output()
            .map_err(|e| format!("curl: {e}"))?;
        if out.status.success() {
            let body = String::from_utf8_lossy(&out.stdout);
            return parse_json(&body);
        }
        std::thread::sleep(std::time::Duration::from_millis(500 << attempt));
    }
    Err(format!("Failed to fetch {url}"))
}

/// `helium fetch-bench --out <dir> [--tasks a,b] [--limit N]`
pub fn cmd_fetch_bench(out_dir: &Path, tasks: Option<&str>, limit: usize) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let wanted: Vec<&str> = tasks.map(|t| t.split(',').map(str::trim).collect()).unwrap_or_default();
    for &(task, dataset, config, split, _) in TASKS {
        if !wanted.is_empty() && !wanted.contains(&task) {
            continue;
        }
        let path = out_dir.join(format!("{task}.jsonl"));
        let mut f = std::io::BufWriter::new(fs::File::create(&path).map_err(|e| e.to_string())?);
        let (mut written, mut offset, mut failures) = (0usize, 0usize, 0usize);
        while written < limit {
            let page = match fetch_rows(dataset, config, split, offset, 100) {
                Ok(p) => {
                    failures = 0;
                    p
                }
                Err(e) => {
                    // Skip a transiently failing page rather than aborting the whole download.
                    failures += 1;
                    eprintln!("[fetch-bench] warning: {e}");
                    if failures >= 3 {
                        break;
                    }
                    offset += 100;
                    continue;
                }
            };
            let rows = page.get("rows").and_then(|r| r.as_arr()).unwrap_or(&[]);
            if rows.is_empty() {
                break;
            }
            for r in rows {
                let Some(row) = r.get("row") else { continue };
                if let Some(ex) = convert_row(task, row) {
                    let pairs: Vec<String> = ex
                        .pairs
                        .iter()
                        .map(|(c, x)| format!("[\"{}\",\"{}\"]", json_escape(c), json_escape(x)))
                        .collect();
                    writeln!(f, "{{\"task\":\"{task}\",\"pairs\":[{}],\"label\":{}}}", pairs.join(","), ex.label)
                        .map_err(|e| e.to_string())?;
                    written += 1;
                    if written >= limit {
                        break;
                    }
                }
            }
            offset += rows.len();
        }
        f.flush().map_err(|e| e.to_string())?;
        println!("[fetch-bench] {task:<14} {written:>6} examples -> {}", path.display());
    }
    Ok(())
}

/// Load uniform-format MC examples from a `.jsonl` file.
pub fn load_mc_file(path: &Path) -> Result<Vec<McExample>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let v = parse_json(line)?;
        let label = v.get("label").and_then(|l| l.as_usize()).ok_or("missing label")?;
        let mut pairs = Vec::new();
        for p in v.get("pairs").and_then(|p| p.as_arr()).ok_or("missing pairs")? {
            let a = p.as_arr().ok_or("pair must be an array")?;
            if a.len() != 2 {
                return Err("pair must have 2 elements".into());
            }
            pairs.push((a[0].as_str().unwrap_or("").to_string(), a[1].as_str().unwrap_or("").to_string()));
        }
        out.push(McExample { pairs, label });
    }
    Ok(out)
}

/// Sum of log-probabilities (nats) of `cont` tokens given `ctx` tokens.
fn continuation_logprob(model: &Transformer, ctx: &[i32], cont: &[i32]) -> f64 {
    let max_len = model.config.max_seq_len.max(2);
    let mut seq: Vec<i32> = ctx.iter().chain(cont.iter()).copied().collect();
    let mut n_cont = cont.len();
    if seq.len() > max_len + 1 {
        let drop = seq.len() - (max_len + 1);
        seq.drain(..drop);
        n_cont = n_cont.min(seq.len() - 1);
    }
    if seq.len() < 2 || n_cont == 0 {
        return f64::NEG_INFINITY;
    }
    let inputs = &seq[..seq.len() - 1];
    let mut targets: Vec<i32> = seq[1..].to_vec();
    let first_cont = targets.len() - n_cont;
    for t in targets.iter_mut().take(first_cont) {
        *t = -100;
    }
    let (mean, valid) = model.forward_loss(inputs, &targets, 1, inputs.len(), -100);
    -(mean as f64) * valid as f64
}

/// Per-task benchmark result.
pub struct TaskScore {
    /// Task name.
    pub task: String,
    /// Number of examples scored.
    pub n: usize,
    /// Accuracy using raw summed log-likelihood.
    pub acc: f32,
    /// Accuracy using byte-length-normalized log-likelihood.
    pub acc_norm: f32,
}

/// Score `examples` with the log-likelihood multiple-choice protocol.
pub fn score_mc(model: &Transformer, tok: &Tokenizer, task: &str, examples: &[McExample]) -> TaskScore {
    let (mut correct, mut correct_norm) = (0usize, 0usize);
    for ex in examples {
        let mut best = (f64::NEG_INFINITY, 0usize);
        let mut best_norm = (f64::NEG_INFINITY, 0usize);
        for (i, (ctx, cont)) in ex.pairs.iter().enumerate() {
            let ctx_ids = tok.encode(ctx);
            let cont_ids = tok.encode(cont);
            let lp = continuation_logprob(model, &ctx_ids, &cont_ids);
            let lp_norm = lp / cont.len().max(1) as f64;
            if lp > best.0 {
                best = (lp, i);
            }
            if lp_norm > best_norm.0 {
                best_norm = (lp_norm, i);
            }
        }
        correct += usize::from(best.1 == ex.label);
        correct_norm += usize::from(best_norm.1 == ex.label);
    }
    let n = examples.len().max(1) as f32;
    TaskScore {
        task: task.to_string(),
        n: examples.len(),
        acc: correct as f32 / n,
        acc_norm: correct_norm as f32 / n,
    }
}

/// Tokenizer-independent bits-per-byte over non-overlapping `seq_len` windows of `text`.
/// Returns `(bits_per_byte, token_level_loss, tokens_scored)`.
pub fn bits_per_byte(model: &Transformer, tok: &Tokenizer, text: &str, seq_len: usize, max_windows: usize) -> (f64, f64, usize) {
    let ids = tok.encode(text);
    let seq_len = seq_len.min(model.config.max_seq_len).max(8);
    let (mut nll, mut bytes, mut tokens) = (0.0f64, 0usize, 0usize);
    let mut start = 0usize;
    let mut windows = 0usize;
    while start + seq_len + 1 <= ids.len() && windows < max_windows {
        let inputs = &ids[start..start + seq_len];
        let targets = &ids[start + 1..start + seq_len + 1];
        let (mean, valid) = model.forward_loss(inputs, targets, 1, seq_len, -100);
        nll += mean as f64 * valid as f64;
        tokens += valid;
        bytes += tok.decode(targets).len();
        start += seq_len;
        windows += 1;
    }
    let bpb = nll / std::f64::consts::LN_2 / bytes.max(1) as f64;
    (bpb, nll / tokens.max(1) as f64, tokens)
}

/// `helium eval-base`: run all benchmark files in `tasks_dir` (and optional bits-per-byte texts).
#[allow(clippy::too_many_arguments)]
pub fn cmd_eval_base(
    model: &Transformer,
    tok: &Tokenizer,
    step: usize,
    tasks_path: Option<&Path>,
    limit: usize,
    bpb_paths: &[PathBuf],
    seq_len: usize,
    json_out: Option<&Path>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let mut scores = Vec::new();
    if let Some(tp) = tasks_path {
        let mut files: Vec<PathBuf> = if tp.is_dir() {
            fs::read_dir(tp)
                .map_err(|e| e.to_string())?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl"))
                .collect()
        } else {
            vec![tp.to_path_buf()]
        };
        files.sort();
        for f in files {
            let task = f.file_stem().and_then(|s| s.to_str()).unwrap_or("task").to_string();
            let mut ex = load_mc_file(&f)?;
            ex.truncate(limit);
            if ex.is_empty() {
                continue;
            }
            let ts = Instant::now();
            let s = score_mc(model, tok, &task, &ex);
            println!(
                "[eval-base] {:<14} n={:<5} acc={:>5.1}% acc_norm={:>5.1}% (chance {:>4.1}%) {:.1}s",
                s.task,
                s.n,
                100.0 * s.acc,
                100.0 * s.acc_norm,
                100.0 * chance_for(&s.task),
                ts.elapsed().as_secs_f32()
            );
            scores.push(s);
        }
    }
    let mut bpbs = Vec::new();
    for p in bpb_paths {
        let text = helium_train::collect_corpus_text(p, 2 * 1024 * 1024)?;
        let (bpb, loss, n) = bits_per_byte(model, tok, &text, seq_len, 64);
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("text").to_string();
        println!("[eval-base] bpb {:<18} bits/byte={:.4} | token_loss={:.4} | tokens={}", name, bpb, loss, n);
        bpbs.push((name, bpb, loss));
    }
    if !scores.is_empty() {
        let avg = scores.iter().map(|s| s.acc_norm).sum::<f32>() / scores.len() as f32;
        let avg_chance = scores.iter().map(|s| chance_for(&s.task)).sum::<f32>() / scores.len() as f32;
        println!(
            "[eval-base] step={} | params={} | mean acc_norm={:.1}% (mean chance {:.1}%) | {:.1}s",
            step,
            model.config.param_count(),
            100.0 * avg,
            100.0 * avg_chance,
            t0.elapsed().as_secs_f32()
        );
    }
    if let Some(out) = json_out {
        let t: Vec<String> = scores
            .iter()
            .map(|s| format!("\"{}\":{{\"n\":{},\"acc\":{:.4},\"acc_norm\":{:.4}}}", s.task, s.n, s.acc, s.acc_norm))
            .collect();
        let b: Vec<String> = bpbs
            .iter()
            .map(|(n, bpb, l)| format!("\"{}\":{{\"bpb\":{:.4},\"token_loss\":{:.4}}}", json_escape(n), bpb, l))
            .collect();
        let body = format!("{{\"step\":{step},\"tasks\":{{{}}},\"bpb\":{{{}}}}}\n", t.join(","), b.join(","));
        fs::write(out, body).map_err(|e| e.to_string())?;
        println!("[eval-base] wrote {}", out.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_rows_and_preprocess() {
        assert_eq!(hellaswag_preprocess("A man [title] runs.  Fast [header]"), "A man. runs. Fast ");
        let arc = parse_json(
            r#"{"question":"Q?","choices":{"text":["a","b","c"],"label":["A","B","C"]},"answerKey":"B"}"#,
        )
        .unwrap();
        let ex = convert_row("arc_easy", &arc).unwrap();
        assert_eq!(ex.label, 1);
        assert_eq!(ex.pairs[1], ("Question: Q?\nAnswer:".to_string(), " b".to_string()));
        let wino = parse_json(r#"{"sentence":"Tom beat Ann so _ won.","option1":"Tom","option2":"Ann","answer":"1"}"#).unwrap();
        let ex = convert_row("winogrande", &wino).unwrap();
        assert_eq!(ex.label, 0);
        assert_eq!(ex.pairs[0], ("Tom beat Ann so Tom".to_string(), " won.".to_string()));
    }
}
