//! Dataset loading + batching for `helium moe sft|dpo|grpo|eval`.
//!
//! Every training example becomes a token sequence plus a per-token "is target" mask. Model rows use the usual
//! shift: input `tokens[0..n-1]`, target `tokens[i+1]` at position `i` (or -100 when not trained). Batches
//! are right-padded (padding sits after every real token, so causal attention never sees it) with -100
//! targets, which the GPU runtime ignores.

use super::chat::{parse_messages, ChatTemplate, Msg, MoeTokenizer};
use helium_core::json::{parse_json, JsonValue};
use helium_core::RagIndex;

/// Tokenized example: `tokens` and `train[i]` = token `i` is a prediction target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Example {
    pub tokens: Vec<i32>,
    pub train: Vec<bool>,
}

impl Example {
    pub fn n_targets(&self) -> usize {
        self.train.iter().skip(1).filter(|&&t| t).count()
    }
    fn push(&mut self, ids: &[i32], train: bool) {
        self.tokens.extend_from_slice(ids);
        self.train.extend(std::iter::repeat_n(train, ids.len()));
    }
}

/// Options shared by the chat-formatted datasets.
#[derive(Clone)]
pub struct FormatOpts<'a> {
    pub tok: &'a MoeTokenizer,
    pub tmpl: &'a ChatTemplate,
    /// Train on every assistant turn (else only the final one).
    pub train_all_assistant: bool,
    /// Treat `prompt`/`completion` text as raw (no chat template), e.g. for base models.
    pub raw: bool,
    /// Render hybrid thinking templates with `enable_thinking` (`--no-think` sets `false`).
    pub enable_thinking: bool,
    pub rag: Option<&'a RagIndex>,
    pub rag_top_k: usize,
    pub rag_max_chars: usize,
    pub rag_min_score: f32,
    /// Probability `[0, 1]` of augmenting each SFT record with RAG when `rag` is set (RAFT dropout).
    pub rag_prob: f64,
    pub rag_seed: u64,
    pub system: Option<&'a str>,
}

/// Inject RAG context for the last user query into the system prompt (`--rag`).
#[allow(dead_code)]
pub fn augment_with_rag(msgs: &mut Vec<Msg>, rag: Option<&RagIndex>, top_k: usize, max_chars: usize) {
    let _ = augment_with_rag_min(msgs, rag, top_k, max_chars, 0.0);
}

/// Like [`augment_with_rag`], stripping IDE environment boilerplate from the query and skipping
/// injection when the best hit scores below `min_score`. Returns the best hit score.
pub fn augment_with_rag_min(
    msgs: &mut Vec<Msg>,
    rag: Option<&RagIndex>,
    top_k: usize,
    max_chars: usize,
    min_score: f32,
) -> f32 {
    let Some(idx) = rag else { return 0.0 };
    let Some(raw_q) = msgs.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()) else {
        return 0.0;
    };
    let clean_q = helium_serve::extract_rag_query(&raw_q);
    let q = if clean_q.trim().is_empty() { raw_q } else { clean_q };
    let (ctx, best) = idx.format_context_min(&q, top_k.max(1), max_chars, min_score);
    if ctx.is_empty() {
        return best;
    }
    if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
        sys.content = format!("{}\n\n{ctx}", sys.content);
    } else {
        msgs.insert(0, Msg::new("system", &ctx));
    }
    best
}

fn with_system(mut msgs: Vec<Msg>, system: Option<&str>) -> Vec<Msg> {
    if let Some(s) = system {
        if msgs.first().is_none_or(|m| m.role != "system") {
            msgs.insert(0, Msg::new("system", s));
        }
    }
    msgs
}

/// Tokenize a chat conversation (assistant-only targets).
pub fn encode_chat(o: &FormatOpts, msgs: &[Msg]) -> Example {
    encode_chat_with_rag_hit(o, msgs).0
}

fn encode_chat_with_rag_hit(o: &FormatOpts, msgs: &[Msg]) -> (Example, bool) {
    let mut m = with_system(msgs.to_vec(), o.system);
    let before = m.first().map(|x| (x.role.clone(), x.content.len()));
    let _ = augment_with_rag_min(&mut m, o.rag, o.rag_top_k, o.rag_max_chars, o.rag_min_score);
    let injected = o.rag.is_some() && m.first().map(|x| (x.role.clone(), x.content.len())) != before;
    let mut ex = Example::default();
    for (s, t) in o.tmpl.render(&m, false, o.enable_thinking, o.train_all_assistant) {
        ex.push(&o.tok.encode(&s), t);
    }
    (ex, injected)
}

fn message_or_text(v: &JsonValue) -> Option<String> {
    match v {
        JsonValue::Str(s) => Some(s.clone()),
        JsonValue::Object(_) => v.get("content").and_then(JsonValue::as_str).map(|s| s.to_string()),
        JsonValue::Array(a) => a.last().and_then(|m| m.get("content")).and_then(JsonValue::as_str).map(|s| s.to_string()),
        _ => None,
    }
}

/// Prompt messages of a `{prompt|messages, ...}` record.
pub fn prompt_messages(j: &JsonValue) -> Result<Vec<Msg>, String> {
    if let Some(m) = j.get("messages") {
        let mut msgs = parse_messages(m)?;
        // a trailing assistant turn is the target, not part of the prompt
        if msgs.last().is_some_and(|m| m.role == "assistant") {
            msgs.pop();
        }
        return Ok(msgs);
    }
    if let Some(p) = j.get("prompt") {
        return match p {
            JsonValue::Str(s) => Ok(vec![Msg::new("user", s)]),
            JsonValue::Array(_) => parse_messages(p),
            _ => Err("prompt must be a string or a message list".into()),
        };
    }
    Err("record needs \"prompt\" or \"messages\"".into())
}

/// Parse one SFT JSONL record: `{"messages": [...]}`, `{"prompt", "completion"|"response"}` or `{"text"}`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn encode_sft_record(o: &FormatOpts, line: &str) -> Result<Example, String> {
    encode_sft_record_with_rag_hit(o, line).map(|(ex, _)| ex)
}

fn encode_sft_record_with_rag_hit(o: &FormatOpts, line: &str) -> Result<(Example, bool), String> {
    let j = parse_json(line).map_err(|e| format!("bad JSON: {e}"))?;
    if let Some(m) = j.get("messages") {
        let msgs = parse_messages(m)?;
        if !msgs.iter().any(|m| m.role == "assistant") {
            return Err("conversation has no assistant turn".into());
        }
        return Ok(encode_chat_with_rag_hit(o, &msgs));
    }
    if let Some(t) = j.get("text").and_then(JsonValue::as_str) {
        let ids = o.tok.encode(t);
        return Ok((Example { train: vec![true; ids.len()], tokens: ids }, false));
    }
    let p = j.get("prompt").and_then(JsonValue::as_str).ok_or("record needs messages, text, or prompt+completion")?;
    let c = j.get("completion").or_else(|| j.get("response")).and_then(JsonValue::as_str).ok_or("missing completion/response")?;
    if o.raw {
        let mut ex = Example::default();
        ex.push(&o.tok.encode(p), false);
        ex.push(&o.tok.encode(c), true);
        return Ok((ex, false));
    }
    Ok(encode_chat_with_rag_hit(o, &[Msg::new("user", p), Msg::new("assistant", c)]))
}

fn rag_row_keep(seed: u64, row_idx: usize, prob: f64) -> bool {
    if prob >= 1.0 {
        return true;
    }
    if prob <= 0.0 {
        return false;
    }
    // SplitMix64 mixing on (seed ^ row_idx) -> deterministic uniform [0, 1)
    let mut z = seed.wrapping_add((row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) < prob
}

/// Load an SFT dataset: `.jsonl` records, or any other file as plain text (every token trained, split into
/// windows of `window` tokens).
/// Write the first `n` examples as decoded text, wrapping trained spans in `[[T]]...[[/T]]`, so the exact
/// training string can be diffed against the serving prompt (`--dump-examples`).
pub fn dump_examples(path: &std::path::Path, exs: &[Example], tok: &MoeTokenizer, n: usize) -> Result<(), String> {
    let mut out = String::new();
    for (i, ex) in exs.iter().take(n).enumerate() {
        out.push_str(&format!("===== example {i} ({} tokens, {} targets) =====\n", ex.tokens.len(), ex.n_targets()));
        let mut s = 0;
        while s < ex.tokens.len() {
            let t = ex.train[s];
            let mut e = s;
            while e < ex.tokens.len() && ex.train[e] == t {
                e += 1;
            }
            let text = tok.decode(&ex.tokens[s..e]);
            if t {
                out.push_str(&format!("[[T]]{text}[[/T]]"));
            } else {
                out.push_str(&text);
            }
            s = e;
        }
        out.push_str("\n\n");
    }
    std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load_sft(path: &std::path::Path, o: &FormatOpts, window: usize) -> Result<(Vec<Example>, usize), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut skipped = 0usize;
    let is_jsonl = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "jsonl" || e == "json") || raw.trim_start().starts_with('{');
    if is_jsonl {
        let o_norag = FormatOpts { rag: None, ..o.clone() };
        let (mut rag_injected, mut rag_low, mut rag_dropped) = (0usize, 0usize, 0usize);
        for (ln, line) in raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let use_rag = o.rag.is_some() && rag_row_keep(o.rag_seed, ln, o.rag_prob);
            if o.rag.is_some() && !use_rag {
                rag_dropped += 1;
            }
            let opts = if use_rag { o } else { &o_norag };
            match encode_sft_record_with_rag_hit(opts, line) {
                Ok((ex, hit)) if ex.n_targets() > 0 => {
                    if use_rag {
                        if hit { rag_injected += 1; } else { rag_low += 1; }
                    }
                    out.push(ex);
                }
                Ok(_) => skipped += 1,
                Err(e) => {
                    skipped += 1;
                    if skipped <= 5 {
                        eprintln!("[moe] {}:{}: skipped ({e})", path.display(), ln + 1);
                    }
                }
            }
        }
        if o.rag.is_some() && !out.is_empty() {
            eprintln!(
                "[moe] rag-sft: injected {rag_injected}/{} (low_score={rag_low}, dropped_prob={rag_dropped}, top_k={}, min_score={:.2}, prob={:.2})",
                out.len(),
                o.rag_top_k,
                o.rag_min_score,
                o.rag_prob
            );
        }
    } else {
        let ids = o.tok.encode(&raw);
        for c in ids.chunks(window.max(2)) {
            if c.len() >= 2 {
                out.push(Example { tokens: c.to_vec(), train: vec![true; c.len()] });
            }
        }
    }
    Ok((out, skipped))
}

/// A DPO pair: prompt + chosen / rejected full sequences (only response tokens are targets).
#[derive(Clone, Debug)]
pub struct DpoPair {
    pub chosen: Example,
    pub rejected: Example,
}

/// Parse `{prompt|messages, chosen, rejected}` (chosen / rejected: string, message, or message list whose
/// last message is the assistant answer).
pub fn encode_dpo_record(o: &FormatOpts, line: &str) -> Result<DpoPair, String> {
    let j = parse_json(line).map_err(|e| format!("bad JSON: {e}"))?;
    let c = j.get("chosen").and_then(message_or_text).ok_or("missing chosen")?;
    let r = j.get("rejected").and_then(message_or_text).ok_or("missing rejected")?;
    if o.raw {
        let p = j.get("prompt").and_then(JsonValue::as_str).ok_or("raw mode needs a string prompt")?;
        let pi = o.tok.encode(p);
        let mk = |resp: &str| {
            let mut ex = Example::default();
            ex.push(&pi, false);
            ex.push(&o.tok.encode(resp), true);
            ex
        };
        return Ok(DpoPair { chosen: mk(&c), rejected: mk(&r) });
    }
    let prompt = prompt_messages(&j)?;
    let fo = FormatOpts { train_all_assistant: false, ..o.clone() };
    let mk = |resp: &str| {
        let mut m = prompt.clone();
        m.push(Msg::new("assistant", resp));
        encode_chat(&fo, &m)
    };
    Ok(DpoPair { chosen: mk(&c), rejected: mk(&r) })
}

pub fn load_jsonl<T>(path: &std::path::Path, mut f: impl FnMut(&str) -> Result<T, String>) -> Result<Vec<T>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut bad = 0;
    for (ln, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match f(line) {
            Ok(x) => out.push(x),
            Err(e) => {
                bad += 1;
                if bad <= 5 {
                    eprintln!("[moe] {}:{}: skipped ({e})", path.display(), ln + 1);
                }
            }
        }
    }
    if out.is_empty() {
        return Err(format!("{}: no usable records", path.display()));
    }
    Ok(out)
}

/// A GRPO prompt.
#[derive(Clone, Debug)]
pub struct GrpoPrompt {
    pub tokens: Vec<i32>,
    pub sample: super::reward::RewardSample,
}

pub fn encode_grpo_record(o: &FormatOpts, line: &str, enable_thinking: bool) -> Result<GrpoPrompt, String> {
    let j = parse_json(line).map_err(|e| format!("bad JSON: {e}"))?;
    let answers = match j.get("answer").or_else(|| j.get("answers")) {
        Some(JsonValue::Str(s)) => vec![s.clone()],
        Some(JsonValue::Number(x)) => vec![format!("{x}")],
        Some(JsonValue::Array(a)) => a.iter().filter_map(|v| v.as_str().map(|s| s.to_string()).or_else(|| v.as_f64().map(|x| format!("{x}")))).collect(),
        _ => Vec::new(),
    };
    let (text, prompt_text) = if o.raw {
        let p = j.get("prompt").and_then(JsonValue::as_str).ok_or("raw mode needs a string prompt")?;
        (p.to_string(), p.to_string())
    } else {
        let mut msgs = with_system(prompt_messages(&j)?, o.system);
        let user = msgs.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
        let _ = augment_with_rag_min(&mut msgs, o.rag, o.rag_top_k, o.rag_max_chars, o.rag_min_score);
        (o.tmpl.prompt(&msgs, enable_thinking), user)
    };
    let tokens = o.tok.encode(&text);
    if tokens.is_empty() {
        return Err("empty prompt".into());
    }
    Ok(GrpoPrompt { tokens, sample: super::reward::RewardSample { prompt_text, answers, raw_json: line.to_string() } })
}

// ------------------------------------------------------------------------------------------------ batching

/// A padded `[rows, seq]` model batch.
#[derive(Clone, Debug, Default)]
pub struct RowBatch {
    pub tokens: Vec<u32>,
    pub targets: Vec<i32>,
    /// Optional per-position document IDs (`[rows * seq]`) for cross-document attention masking in packed rows.
    pub doc_ids: Option<Vec<i32>>,
    pub rows: usize,
    pub seq: usize,
}

/// Model input/target row of one example, truncated to `max_seq` positions.
pub fn example_row(ex: &Example, max_seq: usize) -> (Vec<u32>, Vec<i32>) {
    let n = ex.tokens.len().min(max_seq + 1);
    let mut inp = Vec::with_capacity(n.saturating_sub(1));
    let mut tg = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        inp.push(ex.tokens[i] as u32);
        tg.push(if ex.train[i + 1] { ex.tokens[i + 1] } else { -100 });
    }
    (inp, tg)
}

/// Pad rows to a common length (the longest row; or exactly `fixed` when given).
pub fn pad_rows(rows: &[(Vec<u32>, Vec<i32>)], pad: u32, fixed: Option<usize>) -> RowBatch {
    let seq = fixed.unwrap_or_else(|| rows.iter().map(|r| r.0.len()).max().unwrap_or(1)).max(1);
    let mut b = RowBatch { rows: rows.len(), seq, ..Default::default() };
    for (inp, tg) in rows {
        let n = inp.len().min(seq);
        b.tokens.extend_from_slice(&inp[..n]);
        b.targets.extend_from_slice(&tg[..n]);
        b.tokens.extend(std::iter::repeat_n(pad, seq - n));
        b.targets.extend(std::iter::repeat_n(-100, seq - n));
    }
    b
}

/// Pad rows (optionally carrying per-position `doc_ids`) to a common length.
pub fn pad_rows_with_docs(rows: &[(Vec<u32>, Vec<i32>, Option<Vec<i32>>)], pad: u32, fixed: Option<usize>) -> RowBatch {
    let seq = fixed.unwrap_or_else(|| rows.iter().map(|r| r.0.len()).max().unwrap_or(1)).max(1);
    let any_docs = rows.iter().any(|r| r.2.is_some());
    let mut b = RowBatch {
        rows: rows.len(),
        seq,
        doc_ids: if any_docs { Some(Vec::with_capacity(rows.len() * seq)) } else { None },
        ..Default::default()
    };
    for (inp, tg, dids) in rows {
        let n = inp.len().min(seq);
        b.tokens.extend_from_slice(&inp[..n]);
        b.targets.extend_from_slice(&tg[..n]);
        b.tokens.extend(std::iter::repeat_n(pad, seq - n));
        b.targets.extend(std::iter::repeat_n(-100, seq - n));
        if let Some(out_d) = b.doc_ids.as_mut() {
            if let Some(d) = dids {
                out_d.extend_from_slice(&d[..n]);
            } else {
                out_d.extend(std::iter::repeat_n(0i32, n));
            }
            out_d.extend(std::iter::repeat_n(-1i32, seq - n));
        }
    }
    b
}

/// Packing with per-token document IDs: concatenate examples into a stream and cut fixed rows of `seq`
/// positions, recording each token's source example index as `doc_id` so attention can mask across document
/// boundaries cleanly.
pub fn pack_examples_with_docs(exs: &[Example], seq: usize) -> Vec<(Vec<u32>, Vec<i32>, Vec<i32>)> {
    let mut stream = Example::default();
    let mut docs: Vec<i32> = Vec::new();
    for (doc_idx, e) in exs.iter().enumerate() {
        if e.tokens.is_empty() {
            continue;
        }
        stream.tokens.extend_from_slice(&e.tokens);
        // the first token of each example is never a target of the previous example's last token
        stream.train.push(false);
        stream.train.extend_from_slice(&e.train[1..]);
        docs.extend(std::iter::repeat_n(doc_idx as i32, e.tokens.len()));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < stream.tokens.len() {
        let end = (i + seq + 1).min(stream.tokens.len());
        let ex = Example { tokens: stream.tokens[i..end].to_vec(), train: stream.train[i..end].to_vec() };
        let row = example_row(&ex, seq);
        if row.1.iter().any(|&t| t != -100) {
            let row_docs = docs[i..i + row.0.len()].to_vec();
            out.push((row.0, row.1, row_docs));
        }
        i = end - 1;
        if end == stream.tokens.len() {
            break;
        }
    }
    out
}

/// Packing: concatenate examples into a stream and cut fixed rows of `seq` positions.
pub fn pack_examples(exs: &[Example], seq: usize) -> Vec<(Vec<u32>, Vec<i32>)> {
    pack_examples_with_docs(exs, seq).into_iter().map(|(inp, tg, _)| (inp, tg)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::chat::tiny_tokenizer_json;
    use helium_tokenizer::{HfTokenizer, Tokenizer};

    fn tok() -> MoeTokenizer {
        MoeTokenizer::new(Tokenizer::Hf(HfTokenizer::from_json_str(&tiny_tokenizer_json()).unwrap()))
    }

    #[test]
    fn sft_targets_only_assistant() {
        let t = tok();
        let tm = ChatTemplate::default();
        let o = FormatOpts { tok: &t, tmpl: &tm, train_all_assistant: true, raw: false, enable_thinking: true, rag: None, rag_top_k: 3, rag_max_chars: 1000, rag_min_score: 0.0, rag_prob: 1.0, rag_seed: 0, system: None };
        let ex = encode_sft_record(&o, r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}"#).unwrap();
        let trained: Vec<i32> = ex.tokens.iter().zip(&ex.train).filter(|(_, t)| **t).map(|(x, _)| *x).collect();
        assert_eq!(t.decode(&trained), "yo<|im_end|>");
        let (inp, tg) = example_row(&ex, 1000);
        assert_eq!(inp.len(), ex.tokens.len() - 1);
        let tgt: Vec<i32> = tg.iter().copied().filter(|&x| x != -100).collect();
        assert_eq!(t.decode(&tgt), "yo<|im_end|>");
        // prompt/completion + raw
        let o2 = FormatOpts { raw: true, ..o.clone() };
        let ex2 = encode_sft_record(&o2, r#"{"prompt":"a","completion":"b"}"#).unwrap();
        assert_eq!(ex2.n_targets(), 1);
        // system prompt injection
        let o3 = FormatOpts { system: Some("SYS"), ..o.clone() };
        let ex3 = encode_sft_record(&o3, r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}"#).unwrap();
        assert!(t.decode(&ex3.tokens).starts_with("<|im_start|>system\nSYS<|im_end|>"));
    }

    #[test]
    fn dpo_and_grpo_records() {
        let t = tok();
        let tm = ChatTemplate::default();
        let o = FormatOpts { tok: &t, tmpl: &tm, train_all_assistant: true, raw: false, enable_thinking: true, rag: None, rag_top_k: 3, rag_max_chars: 1000, rag_min_score: 0.0, rag_prob: 1.0, rag_seed: 0, system: None };
        let p = encode_dpo_record(&o, r#"{"prompt":"q","chosen":"good","rejected":[{"role":"user","content":"q"},{"role":"assistant","content":"bad"}]}"#).unwrap();
        let tr = |e: &Example| t.decode(&e.tokens.iter().zip(&e.train).filter(|(_, x)| **x).map(|(a, _)| *a).collect::<Vec<_>>());
        assert_eq!(tr(&p.chosen), "good<|im_end|>");
        assert_eq!(tr(&p.rejected), "bad<|im_end|>");
        // the shared prompt prefix is identical
        let n = p.chosen.train.iter().position(|&x| x).unwrap();
        assert_eq!(&p.chosen.tokens[..n], &p.rejected.tokens[..n]);
        let g = encode_grpo_record(&o, r#"{"prompt":"2+2?","answer":4}"#, false).unwrap();
        assert_eq!(g.sample.answers, vec!["4".to_string()]);
        assert!(t.decode(&g.tokens).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn padding_and_packing() {
        let a = Example { tokens: vec![1, 2, 3], train: vec![false, true, true] };
        let b = Example { tokens: vec![4, 5, 6, 7, 8], train: vec![false, false, true, true, true] };
        let rows = vec![example_row(&a, 10), example_row(&b, 10)];
        let pb = pad_rows(&rows, 0, None);
        assert_eq!(pb.seq, 4);
        assert_eq!(pb.tokens, vec![1, 2, 0, 0, 4, 5, 6, 7]);
        assert_eq!(pb.targets, vec![2, 3, -100, -100, -100, 6, 7, 8]);
        assert_eq!(pb.targets.iter().filter(|&&t| t != -100).count(), 5);
        let packed = pack_examples(&[a.clone(), b.clone()], 3);
        // stream: 1 2 3 4 5 6 7 8, train: f t t f f t t t
        assert_eq!(packed[0], (vec![1, 2, 3], vec![2, 3, -100]));
        assert_eq!(packed[1], (vec![4, 5, 6], vec![-100, 6, 7]));
        assert_eq!(packed[2], (vec![7], vec![8]));
        // packed doc_ids preserve per-example boundaries and pad tail with -1
        let packed_docs = pack_examples_with_docs(&[a.clone(), b.clone()], 4);
        assert_eq!(packed_docs[0].0, vec![1, 2, 3, 4]);
        assert_eq!(packed_docs[0].1, vec![2, 3, -100, -100]);
        assert_eq!(packed_docs[0].2, vec![0, 0, 0, 1]);
        assert_eq!(packed_docs[1].0, vec![5, 6, 7]);
        assert_eq!(packed_docs[1].2, vec![1, 1, 1]);
        let wrapped: Vec<(Vec<u32>, Vec<i32>, Option<Vec<i32>>)> =
            packed_docs.into_iter().map(|(i, t, d)| (i, t, Some(d))).collect();
        let pb_docs = pad_rows_with_docs(&wrapped, 0, Some(4));
        assert_eq!(pb_docs.doc_ids.as_deref(), Some(&[0, 0, 0, 1, 1, 1, 1, -1][..]));
        // truncation
        assert_eq!(example_row(&b, 2), (vec![4, 5], vec![-100, 6]));
    }

    #[test]
    fn rag_min_score_and_roo_env_stripping() {
        use helium_core::rag::RagChunk;
        let idx = RagIndex::from_chunks(vec![RagChunk {
            id: 0,
            source: "kalloc.md".into(),
            kind: "doc".into(),
            symbol: "kalloc_type".into(),
            start_line: 1,
            end_line: 4,
            text: "kalloc_type isolates XNU kernel heap allocations by type signature.".into(),
        }]);
        let mut on_msgs = vec![Msg::new(
            "user",
            "<task>\nHow does kalloc_type isolate XNU kernel heap allocations?\n</task>\n<environment_details>\nCargo.toml src/main.rs\n</environment_details>",
        )];
        let on_score = augment_with_rag_min(&mut on_msgs, Some(&idx), 2, 1500, 0.40);
        assert!(on_score >= 0.40, "expected on-topic score >= 0.40, got {on_score}");
        assert_eq!(on_msgs[0].role, "system");
        assert!(on_msgs[0].content.contains("kalloc.md"));

        let mut off_msgs = vec![Msg::new(
            "user",
            "<task>\nRead Cargo.toml and list all Rust workspace crates.\n</task>\n<environment_details>\nCargo.toml\n</environment_details>",
        )];
        let off_score = augment_with_rag_min(&mut off_msgs, Some(&idx), 2, 1500, 0.40);
        assert!(off_score < 0.40, "expected off-topic score < 0.40, got {off_score}");
        assert_eq!(off_msgs.len(), 1, "off-topic query must not inject a system RAG block");
    }

    #[test]
    fn raft_sft_prob_and_min_score() {
        use helium_core::rag::RagChunk;
        let t = tok();
        let tm = ChatTemplate::default();
        let idx = RagIndex::from_chunks(vec![RagChunk {
            id: 0,
            source: "kalloc.md".into(),
            kind: "doc".into(),
            symbol: "kalloc_type".into(),
            start_line: 1,
            end_line: 4,
            text: "kalloc_type isolates XNU kernel heap allocations by type signature.".into(),
        }]);
        let dir = std::env::temp_dir().join(format!("hsf_raft_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("raft.jsonl");
        let mut lines = String::new();
        for i in 0..20 {
            lines.push_str(&format!(
                "{{\"prompt\":\"How does kalloc_type isolate XNU kernel heap allocations ({i})?\",\"completion\":\"by type\"}}\n"
            ));
        }
        std::fs::write(&p, lines).unwrap();
        let base = FormatOpts {
            tok: &t, tmpl: &tm, train_all_assistant: true, raw: false, enable_thinking: true,
            rag: Some(&idx), rag_top_k: 2, rag_max_chars: 1500,
            rag_min_score: 0.40, rag_prob: 1.0, rag_seed: 42, system: None,
        };
        let count_rag = |exs: &[Example]| {
            exs.iter().filter(|e| t.decode(&e.tokens).contains("kalloc.md")).count()
        };
        let (all, _) = load_sft(&p, &base, 512).unwrap();
        assert_eq!(count_rag(&all), 20);
        let (none, _) = load_sft(&p, &FormatOpts { rag_prob: 0.0, ..base.clone() }, 512).unwrap();
        assert_eq!(count_rag(&none), 0);
        let (high_thresh, _) = load_sft(&p, &FormatOpts { rag_min_score: 0.99, ..base.clone() }, 512).unwrap();
        assert_eq!(count_rag(&high_thresh), 0);
        let (mixed, _) = load_sft(&p, &FormatOpts { rag_prob: 0.5, ..base.clone() }, 512).unwrap();
        let n_mixed = count_rag(&mixed);
        assert!(n_mixed > 0 && n_mixed < 20, "expected mixed RAFT injection, got {n_mixed}/20");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
