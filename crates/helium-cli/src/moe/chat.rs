//! Tokenization + Qwen chat template for the Qwen3-MoE CLI.
//!
//! * [`MoeTokenizer`] wraps `helium_tokenizer::Tokenizer`. For HF byte-level BPE (`tokenizer.json`) it adds
//!   the two pieces the generic loader lacks, matching HF `tokenizers` for Qwen2/Qwen3: special/added tokens
//!   are split out first (one linear scan), then the Qwen2 pre-tokenizer regex
//!   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!   (hand-coded, see [`qwen_pretokenize`]) splits text before BPE. Besides correctness this keeps BPE
//!   linear in the text length (the loader's merge loop is quadratic per segment).
//! * [`ChatTemplate`] renders ChatML the way Qwen3's `tokenizer_config.json` `chat_template` does
//!   (`<|im_start|>{role}\n{content}<|im_end|>\n`), including the Qwen3 thinking rules: reasoning is stripped
//!   from assistant turns before the last user query; the final assistant turn always carries a
//!   `<think>\n{reasoning}\n</think>\n\n` block (empty when there is no reasoning); `enable_thinking=false`
//!   appends `<think>\n\n</think>\n\n` to the generation prompt. Rendering returns segments tagged
//!   trainable / not trainable for assistant-only SFT loss.

use helium_core::json::{parse_json, JsonValue};
use helium_tokenizer::Tokenizer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------------------------------------ tokenizer

/// Split text like the Qwen2/Qwen3 `Split` pre-tokenizer regex (see module docs).
pub fn qwen_pretokenize(text: &str) -> Vec<&str> {
    pretokenize_digits(text, 1)
}

/// Split text like the Llama-3 pre-tokenizer regex: identical to Qwen2's except `\p{N}{1,3}` (digits are
/// grouped in runs of up to three).
pub fn llama3_pretokenize(text: &str) -> Vec<&str> {
    pretokenize_digits(text, 3)
}

fn pretokenize_digits(text: &str, max_digits: usize) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| -> char { cs[i].1 };
    let off = |i: usize| -> usize { if i < n { cs[i].0 } else { text.len() } };
    let is_l = |c: char| c.is_alphabetic();
    let is_n = |c: char| c.is_numeric();
    let is_s = |c: char| c.is_whitespace();
    let is_nl = |c: char| c == '\r' || c == '\n';
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = at(i);
        let mut end = None;
        // 1. contractions (case-insensitive), alternatives in regex order
        if c == '\'' {
            for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
                let k = suf.len();
                let ok = (0..k).all(|j| i + 1 + j < n && at(i + 1 + j).to_ascii_lowercase() == suf.as_bytes()[j] as char);
                if ok {
                    end = Some(i + 1 + k);
                    break;
                }
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if end.is_none() {
            let start_letters = if is_l(c) {
                Some(i)
            } else if !is_nl(c) && !is_n(c) && i + 1 < n && is_l(at(i + 1)) {
                Some(i + 1)
            } else {
                None
            };
            if let Some(mut j) = start_letters {
                while j < n && is_l(at(j)) {
                    j += 1;
                }
                end = Some(j);
            }
        }
        // 3. \p{N} (Qwen2) / \p{N}{1,3} (Llama-3)
        if end.is_none() && is_n(c) {
            let mut j = i + 1;
            while j < n && j - i < max_digits && is_n(at(j)) {
                j += 1;
            }
            end = Some(j);
        }
        // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        if end.is_none() {
            let p = |ch: char| !is_s(ch) && !is_l(ch) && !is_n(ch);
            let j0 = if c == ' ' && i + 1 < n && p(at(i + 1)) { i + 1 } else { i };
            if p(at(j0)) {
                let mut j = j0;
                while j < n && p(at(j)) {
                    j += 1;
                }
                while j < n && is_nl(at(j)) {
                    j += 1;
                }
                end = Some(j);
            }
        }
        // whitespace alternatives
        if end.is_none() && is_s(c) {
            let mut run_end = i;
            while run_end < n && is_s(at(run_end)) {
                run_end += 1;
            }
            // 5. \s*[\r\n]+ : longest whitespace prefix ending with a newline char
            if let Some(last_nl) = (i..run_end).rev().find(|&j| is_nl(at(j))) {
                end = Some(last_nl + 1);
            } else if run_end == n {
                // 6. \s+(?!\S) at end of text: whole run
                end = Some(run_end);
            } else if run_end - i >= 2 {
                // 6. followed by \S: leave the last whitespace char for the next token
                end = Some(run_end - 1);
            } else {
                // 7. \s+
                end = Some(run_end);
            }
        }
        let e = end.unwrap_or(i + 1).max(i + 1);
        out.push(&text[off(i)..off(e)]);
        i = e;
    }
    out
}

/// Tokenizer wrapper used by every `helium moe` command.
#[derive(Clone, Debug)]
pub struct MoeTokenizer {
    pub inner: Tokenizer,
    /// Added/special tokens (content, id), longest first.
    specials: Vec<(String, i32)>,
    all_specials_start_with_lt: bool,
    byte_level_hf: bool,
    /// Llama-3 tokenizer (`<|begin_of_text|>`): digits are pre-tokenized in runs of up to three.
    digits3: bool,
}

impl MoeTokenizer {
    pub fn new(inner: Tokenizer) -> Self {
        let (specials, byte_level_hf) = match &inner {
            Tokenizer::Hf(h) => (h.added_tokens.clone(), !h.is_metaspace),
            Tokenizer::TikToken(tt) => (tt.added_tokens.clone(), false),
            Tokenizer::Helium(_) => (
                helium_tokenizer::SPECIAL_TOKENS.iter().enumerate().map(|(i, s)| (s.to_string(), i as i32)).collect(),
                false,
            ),
        };
        let all_lt = specials.iter().all(|(s, _)| s.starts_with('<'));
        let digits3 = specials.iter().any(|(s, _)| {
            s == "<|begin_of_text|>" || s == "<｜begin▁of▁sentence｜>" || s == "[gMASK]"
        });
        Self { inner, specials, all_specials_start_with_lt: all_lt, byte_level_hf, digits3 }
    }

    /// Load from a `tokenizer.json`, an HF model dir, or a `.hsftok`.
    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self::new(Tokenizer::load_auto(path)?))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Id of a single (special) token string.
    pub fn token_id(&self, s: &str) -> Option<i32> {
        if let Some((_, id)) = self.specials.iter().find(|(t, _)| t == s) {
            return Some(*id);
        }
        match &self.inner {
            Tokenizer::Hf(h) => h.token_to_id.get(s).copied(),
            Tokenizer::TikToken(tt) => tt.token_id(s),
            Tokenizer::Helium(_) => None,
        }
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<i32>)> {
        let mut out = Vec::new();
        let mut seg = 0usize;
        let mut i = 0usize;
        let bytes = text.as_bytes();
        while i < text.len() {
            let candidate = if self.all_specials_start_with_lt { bytes[i] == b'<' } else { true };
            if candidate && text.is_char_boundary(i) {
                if let Some((s, id)) = self.specials.iter().find(|(s, _)| !s.is_empty() && text[i..].starts_with(s.as_str())) {
                    if seg < i {
                        out.push((&text[seg..i], None));
                    }
                    out.push((&text[i..i + s.len()], Some(*id)));
                    i += s.len();
                    seg = i;
                    continue;
                }
            }
            i += 1;
        }
        if seg < text.len() {
            out.push((&text[seg..], None));
        }
        out
    }

    /// Encode text (special tokens in the text are recognized).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        if !self.byte_level_hf {
            return self.inner.encode(text);
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut cache: HashMap<&str, Vec<i32>> = HashMap::new();
        for (seg, sp) in self.split_specials(text) {
            if let Some(id) = sp {
                out.push(id);
                continue;
            }
            let pieces = if self.digits3 { llama3_pretokenize(seg) } else { qwen_pretokenize(seg) };
            for piece in pieces {
                if let Some(v) = cache.get(piece) {
                    out.extend_from_slice(v);
                } else {
                    let v = self.inner.encode(piece);
                    out.extend_from_slice(&v);
                    cache.insert(piece, v);
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        self.inner.decode(ids)
    }
}

// ------------------------------------------------------------------------------------------------ template

/// How the model's template handles `<think>` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkMode {
    /// Qwen3 hybrid template (`enable_thinking` switch).
    Hybrid,
    /// Thinking-only template (generation prompt already opens `<think>\n`, e.g. Qwen3-*-Thinking-2507).
    Always,
    /// No thinking (e.g. Qwen3-*-Instruct-2507, base models / plain ChatML).
    Off,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Msg {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
}

impl Msg {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.into(), content: content.into(), reasoning: None }
    }
}

/// Split `<think>...</think>` or Gemma 4 `<|channel>thought\n...<channel|>` out of an assistant message.
pub fn split_think(content: &str) -> (Option<String>, String) {
    if let Some(p) = content.rfind("</think>") {
        let before = &content[..p];
        let after = &content[p + "</think>".len()..];
        let reasoning = before.rsplit("<think>").next().unwrap_or(before).trim_start_matches('\n').trim_end_matches('\n');
        (Some(reasoning.to_string()), after.trim_start_matches('\n').to_string())
    } else if let Some(th) = content.rfind("<|channel>thought") {
        let rest = &content[th + "<|channel>thought".len()..];
        if let Some(end) = rest.find("<channel|>") {
            let reasoning = rest[..end].trim_start_matches('\n').trim_end_matches('\n');
            let after = rest[end + "<channel|>".len()..].trim_start_matches('\n');
            (Some(reasoning.to_string()), after.to_string())
        } else {
            // Unclosed Gemma 4 thought block (e.g. hit max_tokens mid-thought): keep in reasoning, not final content.
            let reasoning = rest.trim_start_matches('\n').trim_end_matches('\n');
            (Some(reasoning.to_string()), String::new())
        }
    } else if let Some(p) = content.rfind("<channel|>") {
        let before = &content[..p];
        let after = &content[p + "<channel|>".len()..];
        let reasoning = before.trim_start_matches('\n').trim_end_matches('\n');
        (Some(reasoning.to_string()), after.trim_start_matches('\n').to_string())
    } else {
        (None, content.to_string())
    }
}

/// Render Qwen3's native `# Tools` system prompt block for the given tool JSON definitions.
pub fn render_tools_system_block(tools_json: &[String]) -> String {
    if tools_json.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools_json {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    out
}

/// Template family: Qwen ChatML, Llama-3, DeepSeek-V4/V2, GLM-4.7/5, Kimi, Gemma 1-3, or Gemma 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TemplateFamily {
    #[default]
    ChatMl,
    /// Llama-3 / 3.1 / 3.2 / 3.3 (`<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`).
    Llama3,
    /// DeepSeek-V4 (`<｜begin▁of▁sentence｜>{sys}<｜User｜>{u}<｜Assistant｜><think>...</think>{a}<｜end▁of▁sentence｜>`).
    DeepSeekV4,
    /// DeepSeek-V2-Lite-Chat (`<｜begin▁of▁sentence｜>{sys}\n\nUser: {u}\n\nAssistant: {a}<｜end▁of▁sentence｜>`).
    DeepSeekV2,
    /// GLM-4.7-Flash / GLM-5 / GLM-5.3 (`[gMASK]<sop><|system|>...<|user|>...<|assistant|><think>...</think>...`).
    Glm,
    /// Kimi / Moonlight / Kimi-K2 / Kimi-K2.5 (`<|im_user|>user<|im_middle|>...<|im_end|>`).
    Kimi,
    /// Gemma 1 / 2 / 3 (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n...<end_of_turn>\n`).
    Gemma,
    /// Gemma 4 (`<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n[<|channel>thought\n...<channel|>]...<turn|>\n`).
    Gemma4,
}

/// Chat template (Qwen ChatML family or Llama-3).
#[derive(Clone, Debug)]
pub struct ChatTemplate {
    pub mode: ThinkMode,
    /// Where the template came from (for logs).
    pub source: String,
    pub family: TemplateFamily,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self { mode: ThinkMode::Hybrid, source: "builtin qwen3".into(), family: TemplateFamily::ChatMl }
    }
}

/// System preamble the official Llama-3.1 template always emits.
const LLAMA31_PREAMBLE: &str = "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n";

impl ChatTemplate {
    /// Built-in DeepSeek-V4 template (hybrid thinking; matches `encoding/encoding_dsv4.py`).
    pub fn deepseek_v4() -> Self {
        Self { mode: ThinkMode::Hybrid, source: "builtin deepseek-v4".into(), family: TemplateFamily::DeepSeekV4 }
    }
    /// Built-in GLM-4.7 / GLM-5 template (hybrid thinking; `[gMASK]<sop><|user|>...<|assistant|><think>`).
    pub fn glm() -> Self {
        Self { mode: ThinkMode::Hybrid, source: "builtin glm".into(), family: TemplateFamily::Glm }
    }
    /// Built-in Kimi template (`<|im_user|>user<|im_middle|>...<|im_end|>`; `hybrid_think` for K2.5/K2-Thinking).
    pub fn kimi(hybrid_think: bool) -> Self {
        Self {
            mode: if hybrid_think { ThinkMode::Hybrid } else { ThinkMode::Off },
            source: "builtin kimi".into(),
            family: TemplateFamily::Kimi,
        }
    }
    /// Built-in Gemma 1 / 2 / 3 template (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`).
    pub fn gemma() -> Self {
        Self { mode: ThinkMode::Off, source: "builtin gemma".into(), family: TemplateFamily::Gemma }
    }
    /// Built-in Gemma 4 template (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`, hybrid thinking via `<|think|>` / `<|channel>thought`).
    pub fn gemma4(hybrid_think: bool) -> Self {
        Self {
            mode: if hybrid_think { ThinkMode::Hybrid } else { ThinkMode::Off },
            source: "builtin gemma4".into(),
            family: TemplateFamily::Gemma4,
        }
    }
    /// Detect from a `chat_template` Jinja string (as found in `tokenizer_config.json` or `chat_template.jinja`).
    pub fn from_jinja(t: &str, source: &str) -> Result<Self, String> {
        if t.contains("<|turn>") && t.contains("<turn|>") {
            let mode = if t.contains("<|think|>") || t.contains("<|channel>thought") || t.contains("enable_thinking") {
                ThinkMode::Hybrid
            } else {
                ThinkMode::Off
            };
            return Ok(Self { mode, source: source.into(), family: TemplateFamily::Gemma4 });
        }
        if t.contains("<start_of_turn>") && t.contains("<end_of_turn>") {
            return Ok(Self { mode: ThinkMode::Off, source: source.into(), family: TemplateFamily::Gemma });
        }
        if t.contains("[gMASK]<sop>") || (t.contains("<|user|>") && t.contains("<|assistant|>")) {
            let mode = if t.contains("<think>") || t.contains("</think>") {
                ThinkMode::Hybrid
            } else {
                ThinkMode::Off
            };
            return Ok(Self { mode, source: source.into(), family: TemplateFamily::Glm });
        }
        if t.contains("<|im_middle|>") && (t.contains("<|im_user|>") || t.contains("<|im_assistant|>")) {
            let mode = if t.contains("<think>") || t.contains("thinking") {
                ThinkMode::Hybrid
            } else {
                ThinkMode::Off
            };
            return Ok(Self { mode, source: source.into(), family: TemplateFamily::Kimi });
        }
        if t.contains("<|start_header_id|>") && t.contains("<|eot_id|>") {
            return Ok(Self { mode: ThinkMode::Off, source: source.into(), family: TemplateFamily::Llama3 });
        }
        if t.contains("'User: '") && t.contains("'Assistant:'") {
            return Ok(Self { mode: ThinkMode::Off, source: source.into(), family: TemplateFamily::DeepSeekV2 });
        }
        if !t.contains("<|im_start|>") || !t.contains("<|im_end|>") {
            return Err(format!("{source}: chat_template is not a recognized family (ChatML, Llama-3, DeepSeek, GLM, Kimi, Gemma, or Gemma4)"));
        }
        // the Jinja source contains the escape `\n` (backslash-n) inside string literals
        let opens_think = t.contains("assistant\\n<think>\\n'") || t.contains("assistant\n<think>\n'");
        let mode = if t.contains("enable_thinking") {
            ThinkMode::Hybrid
        } else if opens_think {
            ThinkMode::Always
        } else {
            ThinkMode::Off
        };
        Ok(Self { mode, source: source.into(), family: TemplateFamily::ChatMl })
    }

    /// Look for `chat_template.jinja` or `tokenizer_config.json` (`chat_template`) in `dir`; fall back to the
    /// built-in Qwen3 hybrid template.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let jinja = dir.join("chat_template.jinja");
        if jinja.is_file() {
            let t = std::fs::read_to_string(&jinja).map_err(|e| e.to_string())?;
            return Self::from_jinja(&t, &jinja.display().to_string());
        }
        let tc = dir.join("tokenizer_config.json");
        if tc.is_file() {
            let raw = std::fs::read_to_string(&tc).map_err(|e| e.to_string())?;
            let j = parse_json(&raw).map_err(|e| format!("{}: {e}", tc.display()))?;
            match j.get("chat_template") {
                Some(JsonValue::Str(t)) => return Self::from_jinja(t, &tc.display().to_string()),
                Some(JsonValue::Array(list)) => {
                    // [{name, template}, ...] -> "default"
                    for e in list {
                        if e.get("name").and_then(JsonValue::as_str) == Some("default") {
                            if let Some(t) = e.get("template").and_then(JsonValue::as_str) {
                                return Self::from_jinja(t, &tc.display().to_string());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if dir.join("encoding").join("encoding_dsv4.py").is_file() {
            return Ok(Self::deepseek_v4());
        }
        Ok(Self::default())
    }

    /// Render a conversation to `(text, trainable)` segments.
    ///
    /// * `train_all_assistant`: every assistant turn is trainable (else only the last message if it is an
    ///   assistant turn).
    /// * `add_generation_prompt`: append the assistant header (+ empty think block when
    ///   `enable_thinking == false` on a hybrid template, or `<think>\n` on a thinking-only template).
    pub fn render(&self, msgs: &[Msg], add_generation_prompt: bool, enable_thinking: bool, train_all_assistant: bool) -> Vec<(String, bool)> {
        if self.family == TemplateFamily::Llama3 {
            return self.render_llama3(msgs, add_generation_prompt, train_all_assistant);
        }
        if self.family == TemplateFamily::DeepSeekV4 {
            return self.render_deepseek_v4(msgs, add_generation_prompt, enable_thinking, train_all_assistant);
        }
        if self.family == TemplateFamily::DeepSeekV2 {
            return self.render_deepseek_v2(msgs, add_generation_prompt, train_all_assistant);
        }
        if self.family == TemplateFamily::Glm {
            return self.render_glm(msgs, add_generation_prompt, enable_thinking, train_all_assistant);
        }
        if self.family == TemplateFamily::Kimi {
            return self.render_kimi(msgs, add_generation_prompt, enable_thinking, train_all_assistant);
        }
        if self.family == TemplateFamily::Gemma {
            return self.render_gemma(msgs, add_generation_prompt, train_all_assistant);
        }
        if self.family == TemplateFamily::Gemma4 {
            return self.render_gemma4(msgs, add_generation_prompt, enable_thinking, train_all_assistant);
        }
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        // index of the last real user query (not a tool response)
        let last_query = msgs
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "user" && !(m.content.starts_with("<tool_response>") && m.content.ends_with("</tool_response>")))
            .map(|(i, _)| i);
        let n = msgs.len();
        for (i, m) in msgs.iter().enumerate() {
            match m.role.as_str() {
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (mut reasoning, mut content) = (m.reasoning.clone(), m.content.clone());
                    if reasoning.is_none() && self.mode != ThinkMode::Off {
                        let (r, c) = split_think(&m.content);
                        if r.is_some() {
                            reasoning = r;
                            content = c;
                        }
                    }
                    let after_query = last_query.is_none_or(|q| i > q);
                    let r = reasoning.unwrap_or_default();
                    push("<|im_start|>assistant\n".into(), false);
                    match self.mode {
                        ThinkMode::Off => push(m.content.clone(), trainable),
                        ThinkMode::Always if after_query => {
                            // generation prompt opens the block; the model writes reasoning + close tag
                            push("<think>\n".into(), false);
                            push(format!("{}\n</think>\n\n{}", r.trim_matches('\n'), content.trim_start_matches('\n')), trainable);
                        }
                        ThinkMode::Hybrid if after_query && (i + 1 == n || !r.is_empty()) => {
                            if r.trim_matches('\n').is_empty() {
                                // empty block == the no-think generation prompt -> context, not a target
                                push("<think>\n\n</think>\n\n".into(), false);
                                push(content.trim_start_matches('\n').to_string(), trainable);
                            } else {
                                push(format!("<think>\n{}\n</think>\n\n{}", r.trim_matches('\n'), content.trim_start_matches('\n')), trainable);
                            }
                        }
                        _ => push(content, trainable),
                    }
                    push("<|im_end|>".into(), trainable);
                    push("\n".into(), false);
                }
                "tool" => {
                    let first = i == 0 || msgs[i - 1].role != "tool";
                    let last = i + 1 == n || msgs[i + 1].role != "tool";
                    if first {
                        push("<|im_start|>user".into(), false);
                    }
                    push(format!("\n<tool_response>\n{}\n</tool_response>", m.content), false);
                    if last {
                        push("<|im_end|>\n".into(), false);
                    }
                }
                role => push(format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content), false),
            }
        }
        if add_generation_prompt {
            push("<|im_start|>assistant\n".into(), false);
            match self.mode {
                ThinkMode::Hybrid if !enable_thinking => push("<think>\n\n</think>\n\n".into(), false),
                ThinkMode::Always => push("<think>\n".into(), false),
                _ => {}
            }
        }
        seg
    }

    /// Prompt string for generation.
    pub fn prompt(&self, msgs: &[Msg], enable_thinking: bool) -> String {
        self.render(msgs, true, enable_thinking, false).into_iter().map(|(s, _)| s).collect()
    }

    /// Llama-3.1 rendering (matches the official template without tools): `<|begin_of_text|>`, a system block
    /// that always carries the date preamble, `<|start_header_id|>{role}<|end_header_id|>\n\n{content|trim}<|eot_id|>`
    /// per turn (`tool` -> `ipython`). Assistant content + `<|eot_id|>` are the trainable targets.
    fn render_llama3(&self, msgs: &[Msg], add_generation_prompt: bool, train_all_assistant: bool) -> Vec<(String, bool)> {
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        let (system, rest) = match msgs.first() {
            Some(m) if m.role == "system" => (m.content.trim().to_string(), &msgs[1..]),
            _ => (String::new(), msgs),
        };
        push(format!("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{LLAMA31_PREAMBLE}{system}<|eot_id|>"), false);
        let n = rest.len();
        for (i, m) in rest.iter().enumerate() {
            match m.role.as_str() {
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (_, content) = split_think(&m.content);
                    push("<|start_header_id|>assistant<|end_header_id|>\n\n".into(), false);
                    push(format!("{}<|eot_id|>", content.trim()), trainable);
                }
                "tool" => push(format!("<|start_header_id|>ipython<|end_header_id|>\n\n{}<|eot_id|>", m.content.trim()), false),
                role => push(format!("<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>", m.content.trim()), false),
            }
        }
        if add_generation_prompt {
            push("<|start_header_id|>assistant<|end_header_id|>\n\n".into(), false);
        }
        seg
    }

    /// DeepSeek-V4 rendering (matches `encoding/encoding_dsv4.py` with `drop_thinking=True`):
    /// `<｜begin▁of▁sentence｜>{system}<｜User｜>{u}<｜Assistant｜><think>...</think>{a}<｜end▁of▁sentence｜>`.
    /// Earlier assistant turns drop reasoning and emit `</think>` right after `<｜Assistant｜>`.
    fn render_deepseek_v4(
        &self,
        msgs: &[Msg],
        add_generation_prompt: bool,
        enable_thinking: bool,
        train_all_assistant: bool,
    ) -> Vec<(String, bool)> {
        const BOS: &str = "<｜begin▁of▁sentence｜>";
        const EOS: &str = "<｜end▁of▁sentence｜>";
        const USER: &str = "<｜User｜>";
        const ASST: &str = "<｜Assistant｜>";
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        // Merge consecutive `tool` / `user` messages into user blocks per `merge_tool_messages`.
        let mut merged: Vec<(&str, String, Option<String>)> = Vec::new();
        for m in msgs {
            match m.role.as_str() {
                "tool" => {
                    let blk = format!("<tool_result>{}</tool_result>", m.content);
                    if let Some((r, c, _)) = merged.last_mut().filter(|(r, _, _)| *r == "user_merged") {
                        c.push_str("\n\n");
                        c.push_str(&blk);
                        let _ = r;
                    } else {
                        merged.push(("user_merged", blk, None));
                    }
                }
                "user" => {
                    if let Some((_, c, _)) = merged.last_mut().filter(|(r, _, _)| *r == "user_merged") {
                        c.push_str("\n\n");
                        c.push_str(&m.content);
                    } else {
                        merged.push(("user", m.content.clone(), None));
                    }
                }
                role => merged.push((role, m.content.clone(), m.reasoning.clone())),
            }
        }
        let last_user_idx = merged
            .iter()
            .enumerate()
            .rev()
            .find(|(_, (r, _, _))| matches!(*r, "user" | "user_merged" | "developer"))
            .map(|(i, _)| i);

        push(BOS.into(), false);
        let n = merged.len();
        for (i, (role, content, reasoning)) in merged.iter().enumerate() {
            match *role {
                "system" => push(content.clone(), false),
                "user" | "user_merged" | "developer" => {
                    push(format!("{USER}{content}"), false);
                    let next_is_asst = i + 1 < n && merged[i + 1].0 == "assistant";
                    let is_last = i + 1 == n;
                    if next_is_asst || (is_last && add_generation_prompt) {
                        let open_think = enable_thinking && last_user_idx.is_none_or(|lu| i >= lu);
                        push(format!("{ASST}{}", if open_think { "<think>" } else { "</think>" }), false);
                    }
                }
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (mut r_opt, mut body) = (reasoning.clone(), content.clone());
                    if r_opt.is_none() {
                        let (r, c) = split_think(content);
                        if r.is_some() {
                            r_opt = r;
                            body = c;
                        }
                    }
                    let keep_think = enable_thinking && last_user_idx.is_none_or(|lu| i > lu);
                    if keep_think {
                        let r = r_opt.unwrap_or_default();
                        push(format!("{r}</think>{body}{EOS}"), trainable);
                    } else {
                        push(format!("{body}{EOS}"), trainable);
                    }
                }
                _ => push(content.clone(), false),
            }
        }
        seg
    }

    fn render_deepseek_v2(&self, msgs: &[Msg], add_generation_prompt: bool, train_all_assistant: bool) -> Vec<(String, bool)> {
        const BOS: &str = "<｜begin▁of▁sentence｜>";
        const EOS: &str = "<｜end▁of▁sentence｜>";
        let mut seg = Vec::new();
        seg.push((BOS.into(), false));
        let n = msgs.len();
        for (i, m) in msgs.iter().enumerate() {
            match m.role.as_str() {
                "system" => {
                    if !m.content.is_empty() {
                        seg.push((format!("{}\n\n", m.content), false));
                    }
                }
                "user" | "developer" => seg.push((format!("User: {}\n\n", m.content), false)),
                "assistant" => {
                    seg.push(("Assistant: ".into(), false));
                    seg.push((format!("{}{EOS}", m.content), train_all_assistant || i + 1 == n));
                }
                _ => seg.push((format!("{}\n\n", m.content), false)),
            }
        }
        if add_generation_prompt {
            seg.push(("Assistant:".into(), false));
        }
        seg
    }

    /// GLM-4.7-Flash / GLM-5 / GLM-5.3 rendering (`[gMASK]<sop><|system|>...<|user|>...<|assistant|><think>...</think>...`).
    fn render_glm(
        &self,
        msgs: &[Msg],
        add_generation_prompt: bool,
        enable_thinking: bool,
        train_all_assistant: bool,
    ) -> Vec<(String, bool)> {
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        let last_user_idx = msgs
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "user")
            .map(|(i, _)| i);

        push("[gMASK]<sop>".into(), false);
        let n = msgs.len();
        for (i, m) in msgs.iter().enumerate() {
            match m.role.as_str() {
                "system" => push(format!("<|system|>{}", m.content), false),
                "user" | "developer" => push(format!("<|user|>{}", m.content), false),
                "tool" => {
                    let first = i == 0 || msgs[i - 1].role != "tool";
                    if first {
                        push("<|observation|>".into(), false);
                    }
                    push(format!("<tool_response>{}</tool_response>", m.content), false);
                }
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (mut r_opt, mut body) = (m.reasoning.clone(), m.content.clone());
                    if r_opt.is_none() && self.mode != ThinkMode::Off {
                        let (r, c) = split_think(&m.content);
                        if r.is_some() {
                            r_opt = r;
                            body = c;
                        }
                    }
                    let after_last_user = last_user_idx.is_none_or(|lu| i > lu);
                    let keep_think = self.mode != ThinkMode::Off
                        && enable_thinking
                        && after_last_user
                        && r_opt.as_deref().is_some_and(|r| !r.trim().is_empty());
                    if self.mode == ThinkMode::Off {
                        push("<|assistant|>".into(), false);
                        push(body.trim().to_string(), trainable);
                    } else if keep_think {
                        let r = r_opt.unwrap_or_default();
                        push("<|assistant|><think>".into(), false);
                        push(format!("{}</think>{}", r.trim(), body.trim()), trainable);
                    } else {
                        push("<|assistant|></think>".into(), false);
                        push(body.trim().to_string(), trainable);
                    }
                    if i + 1 == n && !add_generation_prompt {
                        push("<|endoftext|>".into(), trainable);
                    }
                }
                _ => push(format!("<|user|>{}", m.content), false),
            }
        }
        if add_generation_prompt {
            if self.mode == ThinkMode::Off {
                push("<|assistant|>".into(), false);
            } else if enable_thinking {
                push("<|assistant|><think>".into(), false);
            } else {
                push("<|assistant|></think>".into(), false);
            }
        }
        seg
    }

    /// Kimi / Moonlight / Kimi-K2 / Kimi-K2.5 rendering:
    /// `<|im_system|>system<|im_middle|>{sys}<|im_end|><|im_user|>user<|im_middle|>{u}<|im_end|><|im_assistant|>assistant<|im_middle|>[<think>...</think>]{a}<|im_end|>`.
    fn render_kimi(
        &self,
        msgs: &[Msg],
        add_generation_prompt: bool,
        enable_thinking: bool,
        train_all_assistant: bool,
    ) -> Vec<(String, bool)> {
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        let last_user_idx = msgs
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "user")
            .map(|(i, _)| i);

        let n = msgs.len();
        for (i, m) in msgs.iter().enumerate() {
            match m.role.as_str() {
                "system" => push(format!("<|im_system|>system<|im_middle|>{}<|im_end|>", m.content), false),
                "user" | "developer" => push(format!("<|im_user|>user<|im_middle|>{}<|im_end|>", m.content), false),
                "tool" => push(format!("<|im_system|>tool<|im_middle|>{}<|im_end|>", m.content), false),
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (mut r_opt, mut body) = (m.reasoning.clone(), m.content.clone());
                    if r_opt.is_none() && self.mode != ThinkMode::Off {
                        let (r, c) = split_think(&m.content);
                        if r.is_some() {
                            r_opt = r;
                            body = c;
                        }
                    }
                    push("<|im_assistant|>assistant<|im_middle|>".into(), false);
                    let after_last_user = last_user_idx.is_none_or(|lu| i > lu);
                    if self.mode == ThinkMode::Off {
                        push(format!("{body}<|im_end|>"), trainable);
                    } else if enable_thinking && after_last_user && r_opt.as_deref().is_some_and(|r| !r.is_empty()) {
                        let r = r_opt.unwrap_or_default();
                        push("<think>".into(), false);
                        push(format!("{r}</think>{body}<|im_end|>"), trainable);
                    } else {
                        push("<think></think>".into(), false);
                        push(format!("{body}<|im_end|>"), trainable);
                    }
                }
                role => push(format!("<|im_system|>{role}<|im_middle|>{}<|im_end|>", m.content), false),
            }
        }
        if add_generation_prompt {
            push("<|im_assistant|>assistant<|im_middle|>".into(), false);
            if self.mode != ThinkMode::Off {
                if enable_thinking {
                    push("<think>".into(), false);
                } else {
                    push("<think></think>".into(), false);
                }
            }
        }
        seg
    }

    /// Gemma 1 / 2 / 3 rendering (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n...<end_of_turn>\n`).
    fn render_gemma(&self, msgs: &[Msg], add_generation_prompt: bool, train_all_assistant: bool) -> Vec<(String, bool)> {
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        push("<bos>".into(), false);
        let mut sys_parts: Vec<&str> = Vec::new();
        let mut conv: Vec<&Msg> = Vec::new();
        for m in msgs {
            if m.role == "system" || m.role == "developer" {
                if !m.content.is_empty() {
                    sys_parts.push(m.content.as_str());
                }
            } else {
                conv.push(m);
            }
        }
        let sys_prefix = sys_parts.join("\n\n");
        let mut injected = sys_prefix.is_empty();
        let n = conv.len();
        for (i, m) in conv.iter().enumerate() {
            match m.role.as_str() {
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    push("<start_of_turn>model\n".into(), false);
                    push(m.content.trim().to_string(), trainable);
                    push("<end_of_turn>".into(), trainable);
                    push("\n".into(), false);
                }
                "tool" => {
                    push("<start_of_turn>user\n".into(), false);
                    if !injected {
                        push(format!("{sys_prefix}\n\n"), false);
                        injected = true;
                    }
                    push(format!("<tool_response>\n{}\n</tool_response><end_of_turn>\n", m.content), false);
                }
                _ => {
                    push("<start_of_turn>user\n".into(), false);
                    if !injected {
                        push(format!("{sys_prefix}\n\n"), false);
                        injected = true;
                    }
                    push(format!("{}<end_of_turn>\n", m.content), false);
                }
            }
        }
        if !injected {
            push(format!("<start_of_turn>user\n{sys_prefix}<end_of_turn>\n"), false);
        }
        if add_generation_prompt {
            push("<start_of_turn>model\n".into(), false);
        }
        seg
    }

    /// Official Gemma 4 rendering (`<bos><|turn>system\n[<|think|>\n]...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n...<turn|>\n`).
    fn render_gemma4(
        &self,
        msgs: &[Msg],
        add_generation_prompt: bool,
        enable_thinking: bool,
        train_all_assistant: bool,
    ) -> Vec<(String, bool)> {
        let mut seg: Vec<(String, bool)> = Vec::new();
        let mut push = |s: String, t: bool| {
            if s.is_empty() {
                return;
            }
            match seg.last_mut() {
                Some((last, lt)) if *lt == t => last.push_str(&s),
                _ => seg.push((s, t)),
            }
        };
        push("<bos>".into(), false);
        let mut sys_parts: Vec<&str> = Vec::new();
        let mut conv: Vec<&Msg> = Vec::new();
        for m in msgs {
            if m.role == "system" || m.role == "developer" {
                if !m.content.is_empty() {
                    sys_parts.push(m.content.as_str());
                }
            } else {
                conv.push(m);
            }
        }
        let sys_text = sys_parts.join("\n\n");
        let emit_think_sys = self.mode != ThinkMode::Off && enable_thinking;
        if emit_think_sys || !sys_text.is_empty() {
            push("<|turn>system\n".into(), false);
            if emit_think_sys {
                push("<|think|>\n".into(), false);
            }
            if !sys_text.is_empty() {
                push(sys_text.trim().to_string(), false);
            }
            push("<turn|>\n".into(), false);
        }

        let last_user_idx = conv.iter().enumerate().rev().find(|(_, m)| m.role == "user").map(|(i, _)| i);
        let n = conv.len();
        for (i, m) in conv.iter().enumerate() {
            match m.role.as_str() {
                "assistant" => {
                    let trainable = train_all_assistant || i + 1 == n;
                    let (mut r_opt, mut body) = (m.reasoning.clone(), m.content.clone());
                    if r_opt.is_none() && self.mode != ThinkMode::Off {
                        let (r, c) = split_think(&m.content);
                        if r.is_some() {
                            r_opt = r;
                            body = c;
                        }
                    }
                    let after_last_user = last_user_idx.is_none_or(|lu| i > lu);
                    push("<|turn>model\n".into(), false);
                    if self.mode == ThinkMode::Off {
                        push(body.trim().to_string(), trainable);
                    } else if emit_think_sys && after_last_user && r_opt.as_deref().is_some_and(|r| !r.trim().is_empty()) {
                        let r = r_opt.unwrap_or_default();
                        push(format!("<|channel>thought\n{}\n<channel|>{}", r.trim(), body.trim()), trainable);
                    } else {
                        push("<|channel>thought\n<channel|>".into(), false);
                        push(body.trim().to_string(), trainable);
                    }
                    push("<turn|>".into(), trainable);
                    push("\n".into(), false);
                }
                "tool" => {
                    push(
                        format!("<|turn>user\n<|tool_response>response:tool{{value:<|\"|>{}<|\"|>}}<tool_response|><turn|>\n", m.content),
                        false,
                    );
                }
                role => {
                    push(format!("<|turn>{role}\n{}<turn|>\n", m.content.trim()), false);
                }
            }
        }
        if add_generation_prompt {
            // Official Gemma 4 chat_template.jinja always closes with `<|turn>model\n`:
            // thinking is controlled exclusively by whether `<|think|>\n` appears in the system turn.
            push("<|turn>model\n".into(), false);
        }
        seg
    }

    /// Whether generated text for this prompt starts inside a think block (reasoning first).
    pub fn starts_in_think(&self) -> bool {
        // DeepSeek-V4, GLM, and hybrid Kimi prompts emit `<think>` directly when thinking is enabled;
        // `ThinkSplitter::new` gates `in_think` on `starts_in_think && enabled`.
        self.mode == ThinkMode::Always
            || self.family == TemplateFamily::DeepSeekV4
            || (matches!(self.family, TemplateFamily::Glm | TemplateFamily::Kimi) && self.mode != ThinkMode::Off)
    }
}

/// Incremental splitter of generated text into reasoning / content (handles `<think>` / `</think>`
/// and Gemma 4 `<|channel>thought\n` / `<channel|>` tags that arrive split across chunks).
#[derive(Clone, Debug)]
pub struct ThinkSplitter {
    in_think: bool,
    gemma4_channel: bool,
    seen_any: bool,
    enabled: bool,
    buf: String,
}

impl ThinkSplitter {
    /// `starts_in_think`: the prompt already opened `<think>`; `enabled`: parse tags at all.
    pub fn new(starts_in_think: bool, enabled: bool) -> Self {
        Self { in_think: starts_in_think && enabled, gemma4_channel: false, seen_any: false, enabled, buf: String::new() }
    }

    /// Feed newly generated text; returns `(is_reasoning, text)` pieces ready to emit.
    pub fn feed(&mut self, s: &str) -> Vec<(bool, String)> {
        if !self.enabled {
            return vec![(false, s.to_string())];
        }
        self.buf.push_str(s);
        let mut out: Vec<(bool, String)> = Vec::new();
        loop {
            if self.in_think {
                let close_tag = if self.gemma4_channel { "<channel|>" } else { "</think>" };
                if let Some(p) = self.buf.find(close_tag) {
                    let before = self.buf[..p].to_string();
                    if !before.is_empty() {
                        out.push((true, before));
                    }
                    self.buf.drain(..p + close_tag.len());
                    self.in_think = false;
                    self.gemma4_channel = false;
                    let t = self.buf.trim_start_matches('\n').to_string();
                    self.buf = t;
                    self.seen_any = true;
                    continue;
                }
                let keep = (1..close_tag.len())
                    .rev()
                    .find(|&k| self.buf.len() >= k && self.buf.is_char_boundary(self.buf.len() - k) && close_tag.starts_with(&self.buf[self.buf.len() - k..]))
                    .unwrap_or(0);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    let piece: String = self.buf[..emit_len].to_string();
                    out.push((true, piece));
                    self.buf.drain(..emit_len);
                    self.seen_any = true;
                }
                break;
            } else {
                const TAG_Q: &str = "<think>";
                const TAG_G4: &str = "<|channel>thought";
                let found = match (self.buf.find(TAG_Q), self.buf.find(TAG_G4)) {
                    (Some(a), Some(b)) => if a <= b { Some((a, TAG_Q, false)) } else { Some((b, TAG_G4, true)) },
                    (Some(a), None) => Some((a, TAG_Q, false)),
                    (None, Some(b)) => Some((b, TAG_G4, true)),
                    (None, None) => None,
                };
                if let Some((p, tag, is_g4)) = found {
                    let before = self.buf[..p].to_string();
                    if self.seen_any || !before.trim().is_empty() {
                        out.push((false, self.buf[..p + tag.len()].to_string()));
                        self.buf.drain(..p + tag.len());
                        self.seen_any = true;
                        continue;
                    }
                    self.buf.drain(..p + tag.len());
                    if is_g4 && self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    }
                    self.in_think = true;
                    self.gemma4_channel = is_g4;
                    self.seen_any = true;
                    continue;
                }
                let keep_q = (1..TAG_Q.len())
                    .rev()
                    .find(|&k| self.buf.len() >= k && self.buf.is_char_boundary(self.buf.len() - k) && TAG_Q.starts_with(&self.buf[self.buf.len() - k..]))
                    .unwrap_or(0);
                let keep_g4 = (1..TAG_G4.len())
                    .rev()
                    .find(|&k| self.buf.len() >= k && self.buf.is_char_boundary(self.buf.len() - k) && TAG_G4.starts_with(&self.buf[self.buf.len() - k..]))
                    .unwrap_or(0);
                let keep = keep_q.max(keep_g4);
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    let piece: String = self.buf[..emit_len].to_string();
                    if !self.seen_any && piece.trim().is_empty() {
                        break;
                    }
                    out.push((false, piece));
                    self.buf.drain(..emit_len);
                    self.seen_any = true;
                }
                break;
            }
        }
        out
    }

    /// Flush the remaining buffer at the end of generation.
    pub fn finish(&mut self) -> Vec<(bool, String)> {
        let b = std::mem::take(&mut self.buf);
        if b.is_empty() { vec![] } else { vec![(self.in_think, b)] }
    }
}

/// Parse a JSON chat message array into [`Msg`]s.
pub fn parse_messages(v: &JsonValue) -> Result<Vec<Msg>, String> {
    let arr = v.as_arr().ok_or("messages must be an array")?;
    let mut out = Vec::new();
    for m in arr {
        let role = m.get("role").and_then(JsonValue::as_str).ok_or("message without role")?;
        let content = match m.get("content") {
            Some(JsonValue::Str(s)) => s.clone(),
            Some(JsonValue::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(JsonValue::as_str)).collect::<Vec<_>>().join(""),
            Some(JsonValue::Null) | None => String::new(),
            _ => return Err("message content must be a string".into()),
        };
        let reasoning = m.get("reasoning_content").or_else(|| m.get("reasoning")).and_then(JsonValue::as_str).map(|s| s.to_string());
        out.push(Msg { role: role.to_string(), content, reasoning });
    }
    Ok(out)
}

/// Stop token ids: `<|im_end|>`, `<|endoftext|>`, and `eos_token_id` from `generation_config.json` / the
/// model config.
pub fn stop_ids(tok: &MoeTokenizer, model_dir: Option<&Path>, cfg_eos: &[u32]) -> Vec<i32> {
    let mut v: Vec<i32> = Vec::new();
    for s in ["<|im_end|>", "<|endoftext|>", "[EOS]", "<|end_of_msg|>", "<end_of_turn>", "<turn|>", "<eos>"] {
        if let Some(id) = tok.token_id(s) {
            v.push(id);
        }
    }
    if tok.token_id("[gMASK]").is_some() {
        for s in ["<|user|>", "<|observation|>"] {
            if let Some(id) = tok.token_id(s) {
                v.push(id);
            }
        }
    }
    if let Tokenizer::Helium(_) = tok.inner {
        v.push(helium_tokenizer::EOS_ID);
        v.push(helium_tokenizer::IM_END_ID);
    }
    if let Some(d) = model_dir {
        for fname in ["generation_config.json", "config.json"] {
            if let Ok(raw) = std::fs::read_to_string(d.join(fname)) {
                if let Ok(j) = parse_json(&raw) {
                    let eos_val = j
                        .get("eos_token_id")
                        .or_else(|| j.get("text_config").and_then(|tc| tc.get("eos_token_id")));
                    match eos_val {
                        Some(JsonValue::Number(x)) => v.push(*x as i32),
                        Some(JsonValue::Array(a)) => v.extend(a.iter().filter_map(|x| x.as_f64()).map(|x| x as i32)),
                        _ => {}
                    }
                }
            }
        }
    }
    v.extend(cfg_eos.iter().map(|&x| x as i32));
    v.sort_unstable();
    v.dedup();
    v
}

/// Directory holding tokenizer / template files for a model path (`.hsfq` file -> its parent dir).
pub fn model_aux_dir(model: &Path) -> PathBuf {
    if model.is_dir() { model.to_path_buf() } else { model.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from(".")) }
}

// ------------------------------------------------------------------------------------------------ fixture

/// Special tokens of the tiny fixture tokenizer (ids follow the 256 byte tokens and 26 `Ġ<letter>` merges).
pub const TINY_SPECIALS: [&str; 7] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];

fn gpt2_byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).collect();
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec!['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        map[b as usize] = char::from_u32(c).unwrap();
    }
    map
}

fn jstr(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A tiny byte-level HF `tokenizer.json` (Qwen-style): 256 byte tokens, 26 merges `Ġ`+lowercase letter,
/// then [`TINY_SPECIALS`] (289 tokens total; fits the GPU fixture's 384-token vocab).
pub fn tiny_tokenizer_json() -> String {
    let map = gpt2_byte_chars();
    let mut vocab: Vec<(String, usize)> = (0..256).map(|b| (map[b].to_string(), b)).collect();
    let mut merges = Vec::new();
    for (k, l) in (b'a'..=b'z').enumerate() {
        let t = format!("\u{0120}{}", l as char);
        vocab.push((t, 256 + k));
        merges.push(format!("\u{0120} {}", l as char));
    }
    let base = 256 + 26;
    let added: Vec<String> = TINY_SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| format!("{{\"id\":{},\"content\":{},\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}", base + i, jstr(s)))
        .collect();
    let v: Vec<String> = vocab.iter().map(|(t, i)| format!("{}:{i}", jstr(t))).collect();
    let m: Vec<String> = merges.iter().map(|s| jstr(s)).collect();
    format!(
        "{{\"version\":\"1.0\",\"added_tokens\":[{}],\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}},\"decoder\":{{\"type\":\"ByteLevel\"}},\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[{}]}}}}",
        added.join(","),
        v.join(","),
        m.join(",")
    )
}

/// The Qwen3 hybrid-thinking chat template (abridged to the parts the CLI implements; enough for detection).
pub const QWEN3_TEMPLATE_SNIPPET: &str = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}";

/// Write `tokenizer.json`, `tokenizer_config.json` (chat template) and `generation_config.json` for the
/// tiny fixture into `dir`.
pub fn write_tiny_tokenizer(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("tokenizer.json"), tiny_tokenizer_json()).map_err(|e| e.to_string())?;
    let tc = format!(
        "{{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"chat_template\":{}}}",
        jstr(QWEN3_TEMPLATE_SNIPPET)
    );
    std::fs::write(dir.join("tokenizer_config.json"), tc).map_err(|e| e.to_string())?;
    let base = 256 + 26;
    std::fs::write(dir.join("generation_config.json"), format!("{{\"eos_token_id\":[{},{}]}}", base + 2, base)).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_matches_qwen_regex() {
        assert_eq!(qwen_pretokenize("Hello world"), vec!["Hello", " world"]);
        assert_eq!(qwen_pretokenize("I'm don't"), vec!["I", "'m", " don", "'t"]);
        assert_eq!(qwen_pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(qwen_pretokenize("x 123"), vec!["x", " ", "1", "2", "3"]);
        assert_eq!(llama3_pretokenize("x 1234567"), vec!["x", " ", "123", "456", "7"]);
        assert_eq!(llama3_pretokenize("0x00000001 ok"), vec!["0", "x", "000", "000", "01", " ok"]);
        assert_eq!(qwen_pretokenize("hi!!\n\nok"), vec!["hi", "!!\n\n", "ok"]);
        assert_eq!(qwen_pretokenize("a\n\n  b"), vec!["a", "\n\n", " ", " b"]);
        assert_eq!(qwen_pretokenize("end  "), vec!["end", "  "]);
        assert_eq!(qwen_pretokenize(" (x)"), vec![" (", "x", ")"]);
        assert_eq!(qwen_pretokenize("über café"), vec!["über", " café"]);
        assert_eq!(qwen_pretokenize("a\tb"), vec!["a", "\tb"]);
        assert_eq!(qwen_pretokenize("'S"), vec!["'S"]);
        assert_eq!(qwen_pretokenize("'x"), vec!["'x"]);
        assert_eq!(qwen_pretokenize(""), Vec::<&str>::new());
        let s = "fn main() {\n    println!(\"hi\");\n}\n";
        assert_eq!(qwen_pretokenize(s).concat(), s);
    }

    #[test]
    fn tiny_tokenizer_roundtrip_and_specials() {
        let t = MoeTokenizer::new(Tokenizer::Hf(helium_tokenizer::HfTokenizer::from_json_str(&tiny_tokenizer_json()).unwrap()));
        assert_eq!(t.vocab_size(), 289);
        let im_start = t.token_id("<|im_start|>").unwrap();
        let ids = t.encode("<|im_start|>user\nhi there<|im_end|>");
        assert_eq!(ids[0], im_start);
        assert_eq!(*ids.last().unwrap(), t.token_id("<|im_end|>").unwrap());
        // " t" merged into one token
        assert!(ids.contains(&(256 + (b't' - b'a') as i32)));
        assert_eq!(t.decode(&ids), "<|im_start|>user\nhi there<|im_end|>");
        let s = "Ünïcödé text — with 'quotes' and 42 numbers\n\n";
        assert_eq!(t.decode(&t.encode(s)), s);
    }

    #[test]
    fn llama3_template_matches_official_render_and_masks() {
        let t = ChatTemplate::from_jinja(
            "{{- bos_token }}{%- set date_string = \"26 Jul 2024\" %}<|start_header_id|>system<|end_header_id|>...<|eot_id|>",
            "llama31",
        )
        .unwrap();
        assert_eq!(t.family, TemplateFamily::Llama3);
        let msgs = [Msg::new("system", "S"), Msg::new("user", " U ")];
        assert_eq!(
            t.prompt(&msgs, false),
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        // no system message: the official template still emits the dated system block
        assert!(t.prompt(&[Msg::new("user", "hi")], false).starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge"));
        // training render: only the assistant answer + <|eot_id|> are targets
        let conv = [Msg::new("user", "q"), Msg::new("assistant", "a")];
        let segs = t.render(&conv, false, false, true);
        let trained: String = segs.iter().filter(|s| s.1).map(|s| s.0.as_str()).collect();
        assert_eq!(trained, "a<|eot_id|>");
        let all: String = segs.iter().map(|s| s.0.as_str()).collect();
        assert!(all.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\na<|eot_id|>"));
        // the generation prompt equals the training render's context prefix (train == serve)
        let prefix: String = segs.iter().take_while(|s| !s.1).map(|s| s.0.as_str()).collect();
        assert_eq!(prefix, t.prompt(&conv[..1], false));

        // Cross-crate parity: helium-serve's ModelDialect::Llama3 matches ChatTemplate::render_llama3 byte-for-byte
        // both with and without a system message (including RAG-injected system context).
        for case in [
            vec![Msg::new("user", "  hello world  ")],
            vec![Msg::new("system", " [Retrieved Context]\nfoo\n[/Retrieved Context] "), Msg::new("user", "question?")],
            vec![
                Msg::new("system", "Sys"),
                Msg::new("user", "Q1"),
                Msg::new("assistant", "A1"),
                Msg::new("user", "Q2"),
            ],
        ] {
            let norm: Vec<helium_serve::template::NormalizedMessage> = case
                .iter()
                .map(|m| helium_serve::template::NormalizedMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_name: None,
                })
                .collect();
            let serve_prompt = helium_serve::template::format_prompt(
                helium_serve::template::ModelDialect::Llama3,
                &norm,
                &[],
                None,
            );
            assert_eq!(
                serve_prompt,
                t.prompt(&case, false),
                "helium-serve Llama3 template drifted from helium-moe training template"
            );
        }
    }

    /// Real Llama-3.1 tokenizer check (runs when HSF_LLAMA3_TOK points at its tokenizer.json).
    #[test]
    fn llama3_real_tokenizer_digits_and_specials() {
        let Ok(p) = std::env::var("HSF_LLAMA3_TOK") else { return };
        let tok = MoeTokenizer::load(Path::new(&p)).unwrap();
        assert!(tok.digits3);
        // ids from the reference Llama-3 tokenizer
        assert_eq!(tok.encode("Hello world"), vec![9906, 1917]);
        assert_eq!(tok.encode("<|begin_of_text|><|eot_id|>"), vec![128000, 128009]);
        let ids = tok.encode(" 1234567");
        assert_eq!(tok.decode(&ids), " 1234567");
        assert_eq!(ids.len(), 4, "' ' + '123' + '456' + '7' -> {ids:?}");
        // Cross-crate parity: dense runtime's Tokenizer::Hf matches MoeTokenizer token-for-token on Llama-3.1
        for sample in [
            "Hello world",
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nCVE-2026-112415: 0x00000001 don't fail 1234567<|eot_id|>",
        ] {
            assert_eq!(tok.inner.encode(sample), tok.encode(sample), "HfTokenizer vs MoeTokenizer drift on {sample:?}");
        }
    }

    #[test]
    fn qwen3_template_rendering() {
        let t = ChatTemplate::default();
        let msgs = vec![Msg::new("system", "S"), Msg::new("user", "Q1"), Msg::new("assistant", "<think>\nr1\n</think>\n\nA1"), Msg::new("user", "Q2"), Msg::new("assistant", "A2")];
        let segs = t.render(&msgs, false, true, true);
        let full: String = segs.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(
            full,
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA2<|im_end|>\n"
        );
        let trained: String = segs.iter().filter(|(_, t)| *t).map(|(s, _)| s.as_str()).collect();
        assert_eq!(trained, "A1<|im_end|>A2<|im_end|>");
        // only-last training
        let trained_last: String = t.render(&msgs, false, true, false).iter().filter(|(_, t)| *t).map(|(s, _)| s.as_str()).collect();
        assert_eq!(trained_last, "A2<|im_end|>");
        // reasoning on the final turn is kept and trained
        let m2 = vec![Msg::new("user", "Q"), Msg { role: "assistant".into(), content: "A".into(), reasoning: Some("why".into()) }];
        let tr: String = t.render(&m2, false, true, true).iter().filter(|(_, t)| *t).map(|(s, _)| s.as_str()).collect();
        assert_eq!(tr, "<think>\nwhy\n</think>\n\nA<|im_end|>");
        // generation prompts
        assert_eq!(t.prompt(&[Msg::new("user", "hi")], true), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(t.prompt(&[Msg::new("user", "hi")], false), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        // template detection
        assert_eq!(ChatTemplate::from_jinja(QWEN3_TEMPLATE_SNIPPET, "x").unwrap().mode, ThinkMode::Hybrid);
        assert_eq!(ChatTemplate::from_jinja("<|im_start|>{{x}}<|im_end|>{{- '<|im_start|>assistant\\n<think>\\n' }}", "x").unwrap().mode, ThinkMode::Always);
        assert_eq!(ChatTemplate::from_jinja("<|im_start|>{{x}}<|im_end|>", "x").unwrap().mode, ThinkMode::Off);
        assert!(ChatTemplate::from_jinja("[INST]", "x").is_err());
        // tool turns
        let m3 = vec![Msg::new("user", "q"), Msg::new("tool", "r1"), Msg::new("tool", "r2")];
        let s: String = ChatTemplate { mode: ThinkMode::Off, source: String::new(), family: TemplateFamily::ChatMl }.render(&m3, false, true, true).into_iter().map(|x| x.0).collect();
        assert_eq!(s, "<|im_start|>user\nq<|im_end|>\n<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response><|im_end|>\n");
    }

    #[test]
    fn think_splitter_streams() {
        let collect = |chunks: &[&str], start: bool| {
            let mut sp = ThinkSplitter::new(start, true);
            let mut r = String::new();
            let mut c = String::new();
            for ch in chunks {
                for (is_r, t) in sp.feed(ch) {
                    if is_r { r.push_str(&t) } else { c.push_str(&t) }
                }
            }
            for (is_r, t) in sp.finish() {
                if is_r { r.push_str(&t) } else { c.push_str(&t) }
            }
            (r, c)
        };
        assert_eq!(collect(&["<thi", "nk>\nab", "c\n</th", "ink>\n\nHel", "lo"], false), ("\nabc\n".into(), "Hello".into()));
        assert_eq!(collect(&["Hello <think> x"], false), ("".into(), "Hello <think> x".into()));
        assert_eq!(collect(&["reason", "ing</think>\n\nans"], true), ("reasoning".into(), "ans".into()));
        assert_eq!(collect(&["plain answer"], false), ("".into(), "plain answer".into()));
        let (r, c) = collect(&["<think>\n\n</think>\n\nX"], false);
        assert_eq!(c, "X");
        assert!(r.trim().is_empty());
    }

    #[test]
    fn split_think_rules() {
        assert_eq!(split_think("<think>\nab\n</think>\n\nC"), (Some("ab".into()), "C".into()));
        assert_eq!(split_think("C"), (None, "C".into()));
    }

    #[test]
    fn deepseek_v4_template_matches_golden_fixture() {
        let tmpl = ChatTemplate::deepseek_v4();
        let msgs = vec![
            Msg::new("system", "You are a helpful assistant."),
            Msg::new("user", "Hello"),
            Msg {
                role: "assistant".into(),
                content: "Hi there! How can I help you?".into(),
                reasoning: Some("The user said hello, I should greet back.".into()),
            },
            Msg::new("user", "What is the capital of France?"),
            Msg {
                role: "assistant".into(),
                content: "The capital of France is Paris.".into(),
                reasoning: Some("The user asks about the capital of France. It is Paris.".into()),
            },
        ];
        let rendered: String = tmpl.render(&msgs, false, true, false).into_iter().map(|(s, _)| s).collect();
        assert_eq!(
            rendered,
            "<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think>The user asks about the capital of France. It is Paris.</think>The capital of France is Paris.<｜end▁of▁sentence｜>"
        );
        // Generation prompt (no-think)
        let prompt = tmpl.prompt(&msgs[..2], false);
        assert_eq!(prompt, "<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>");
        // Generation prompt (think)
        let prompt_t = tmpl.prompt(&msgs[..2], true);
        assert_eq!(prompt_t, "<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜><think>");
    }

    #[test]
    fn glm_and_kimi_chat_templates_detect_and_render() {
        let glm = ChatTemplate::from_jinja("[gMASK]<sop>{% for m in messages %}<|user|><|assistant|><think>{% endfor %}", "glm").unwrap();
        assert_eq!(glm.family, TemplateFamily::Glm);
        assert_eq!(glm.mode, ThinkMode::Hybrid);
        assert!(glm.starts_in_think());
        let msgs = vec![Msg::new("system", "Be brief."), Msg::new("user", "2+2?")];
        assert_eq!(glm.prompt(&msgs, true), "[gMASK]<sop><|system|>Be brief.<|user|>2+2?<|assistant|><think>");
        assert_eq!(glm.prompt(&msgs, false), "[gMASK]<sop><|system|>Be brief.<|user|>2+2?<|assistant|></think>");

        let kimi_off = ChatTemplate::from_jinja("<|im_user|>user<|im_middle|><|im_end|><|im_assistant|>assistant<|im_middle|>", "moonlight").unwrap();
        assert_eq!(kimi_off.family, TemplateFamily::Kimi);
        assert_eq!(kimi_off.mode, ThinkMode::Off);
        assert!(!kimi_off.starts_in_think());
        assert_eq!(
            kimi_off.prompt(&msgs, true),
            "<|im_system|>system<|im_middle|>Be brief.<|im_end|><|im_user|>user<|im_middle|>2+2?<|im_end|><|im_assistant|>assistant<|im_middle|>"
        );

        let kimi_think = ChatTemplate::from_jinja("<|im_user|>user<|im_middle|><|im_assistant|>assistant<|im_middle|><think>", "kimi25").unwrap();
        assert_eq!(kimi_think.family, TemplateFamily::Kimi);
        assert_eq!(kimi_think.mode, ThinkMode::Hybrid);
        assert!(kimi_think.starts_in_think());
        assert_eq!(
            kimi_think.prompt(&msgs, true),
            "<|im_system|>system<|im_middle|>Be brief.<|im_end|><|im_user|>user<|im_middle|>2+2?<|im_end|><|im_assistant|>assistant<|im_middle|><think>"
        );
        assert_eq!(
            kimi_think.prompt(&msgs, false),
            "<|im_system|>system<|im_middle|>Be brief.<|im_end|><|im_user|>user<|im_middle|>2+2?<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>"
        );
    }
}
