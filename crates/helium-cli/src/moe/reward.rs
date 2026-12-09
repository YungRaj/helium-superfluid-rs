//! Verifiable rewards for `helium moe grpo`.
//!
//! * `exact` — extract the final answer from the completion (after `</think>`; `\boxed{..}`, `<answer>..</answer>`,
//!   `#### x`, `Answer: x`, else the whole trimmed text) and compare with the sample's `answer` (string or list)
//!   after normalization (whitespace, case, trailing period, `$`, thousands separators; numeric equality).
//! * `regex:<pattern>` — 1 if the pattern matches the completion; when the sample has an `answer` and the
//!   pattern has a capture group, group 1 is compared with the answer like `exact`.
//! * `cmd:<program args..>` — runs the program with the completion on stdin and `HELIUM_PROMPT`,
//!   `HELIUM_ANSWER`, `HELIUM_SAMPLE` (raw JSON line) in the environment; the last stdout line must be a float.
//!   Non-zero exit, timeout or unparsable output -> the configured failure reward. This is the hook for
//!   external checkers (e.g. a vulnerability-research harness that compiles / runs a PoC).
//!
//! The regex engine is a small backtracking matcher (no external crates): literals, `.`, classes
//! `[a-z0-9_]` / `[^..]`, escapes `\d \w \s \D \W \S \b` and escaped metachars, anchors `^ $`, groups `(..)`,
//! `(?:..)`, alternation, quantifiers `* + ? {m} {m,} {m,n}` (+ lazy `?`), inline `(?i)` prefix.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------------------------------------ regex

#[derive(Clone, Debug)]
enum Node {
    Char(char),
    Any,
    Class(Vec<ClassItem>, bool),
    Start,
    End,
    WordB(bool),
    Group(Box<Node>, Option<usize>),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat(Box<Node>, usize, Option<usize>, bool),
}

#[derive(Clone, Debug)]
enum ClassItem {
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

impl ClassItem {
    fn matches(&self, c: char, ci: bool) -> bool {
        match *self {
            ClassItem::Range(a, b) => {
                (a <= c && c <= b) || (ci && { let l = c.to_ascii_lowercase(); let u = c.to_ascii_uppercase(); (a <= l && l <= b) || (a <= u && u <= b) })
            }
            ClassItem::Digit(neg) => c.is_ascii_digit() != neg,
            ClassItem::Word(neg) => (c.is_alphanumeric() || c == '_') != neg,
            ClassItem::Space(neg) => c.is_whitespace() != neg,
        }
    }
}

/// Compiled regular expression (see module docs for the supported syntax).
#[derive(Clone, Debug)]
pub struct Regex {
    root: Node,
    groups: usize,
    ci: bool,
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
    groups: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn alt(&mut self) -> Result<Node, String> {
        let mut alts = vec![self.concat()?];
        while self.peek() == Some('|') {
            self.i += 1;
            alts.push(self.concat()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Node::Alt(alts) })
    }
    fn concat(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quant(atom)?);
        }
        Ok(Node::Concat(items))
    }
    fn number(&mut self) -> Option<usize> {
        let st = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if st == self.i { None } else { self.s[st..self.i].iter().collect::<String>().parse().ok() }
    }
    fn quant(&mut self, atom: Node) -> Result<Node, String> {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                let save = self.i;
                self.i += 1;
                let Some(m) = self.number() else {
                    self.i = save;
                    return Ok(atom);
                };
                let mx = if self.peek() == Some(',') {
                    self.i += 1;
                    self.number()
                } else {
                    Some(m)
                };
                if self.peek() != Some('}') {
                    return Err("bad {m,n} quantifier".into());
                }
                if mx.is_some_and(|x| x < m) {
                    return Err("bad {m,n} range".into());
                }
                (m, mx)
            }
            _ => return Ok(atom),
        };
        self.i += 1;
        let greedy = if self.peek() == Some('?') {
            self.i += 1;
            false
        } else {
            true
        };
        if matches!(atom, Node::Start | Node::End | Node::WordB(_)) {
            return Err("quantifier on an anchor".into());
        }
        Ok(Node::Repeat(Box::new(atom), min, max, greedy))
    }
    fn escape_item(&mut self, in_class: bool) -> Result<ClassOrNode, String> {
        let c = self.peek().ok_or("trailing backslash")?;
        self.i += 1;
        Ok(match c {
            'd' => ClassOrNode::Item(ClassItem::Digit(false)),
            'D' => ClassOrNode::Item(ClassItem::Digit(true)),
            'w' => ClassOrNode::Item(ClassItem::Word(false)),
            'W' => ClassOrNode::Item(ClassItem::Word(true)),
            's' => ClassOrNode::Item(ClassItem::Space(false)),
            'S' => ClassOrNode::Item(ClassItem::Space(true)),
            'b' if !in_class => ClassOrNode::Node(Node::WordB(true)),
            'B' if !in_class => ClassOrNode::Node(Node::WordB(false)),
            'n' => ClassOrNode::Char('\n'),
            't' => ClassOrNode::Char('\t'),
            'r' => ClassOrNode::Char('\r'),
            c if c.is_ascii_alphanumeric() => return Err(format!("unsupported escape \\{c}")),
            c => ClassOrNode::Char(c),
        })
    }
    fn atom(&mut self) -> Result<Node, String> {
        let c = self.peek().ok_or("unexpected end")?;
        self.i += 1;
        Ok(match c {
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '(' => {
                let cap = if self.s[self.i..].starts_with(&['?', ':']) {
                    self.i += 2;
                    None
                } else {
                    self.groups += 1;
                    Some(self.groups - 1)
                };
                let inner = self.alt()?;
                if self.peek() != Some(')') {
                    return Err("missing )".into());
                }
                self.i += 1;
                Node::Group(Box::new(inner), cap)
            }
            '[' => {
                let neg = if self.peek() == Some('^') {
                    self.i += 1;
                    true
                } else {
                    false
                };
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    let c = self.peek().ok_or("missing ]")?;
                    if c == ']' && !first {
                        self.i += 1;
                        break;
                    }
                    first = false;
                    self.i += 1;
                    let lo = if c == '\\' {
                        match self.escape_item(true)? {
                            ClassOrNode::Item(it) => {
                                items.push(it);
                                continue;
                            }
                            ClassOrNode::Char(ch) => ch,
                            ClassOrNode::Node(_) => unreachable!(),
                        }
                    } else {
                        c
                    };
                    if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|&x| x != ']') {
                        self.i += 1;
                        let mut hi = self.peek().ok_or("bad range")?;
                        self.i += 1;
                        if hi == '\\' {
                            hi = match self.escape_item(true)? {
                                ClassOrNode::Char(ch) => ch,
                                _ => return Err("bad class range".into()),
                            };
                        }
                        if hi < lo {
                            return Err("reversed class range".into());
                        }
                        items.push(ClassItem::Range(lo, hi));
                    } else {
                        items.push(ClassItem::Range(lo, lo));
                    }
                }
                Node::Class(items, neg)
            }
            '\\' => match self.escape_item(false)? {
                ClassOrNode::Item(it) => Node::Class(vec![it], false),
                ClassOrNode::Char(ch) => Node::Char(ch),
                ClassOrNode::Node(n) => n,
            },
            '*' | '+' | '?' => return Err(format!("nothing to repeat before '{c}'")),
            c => Node::Char(c),
        })
    }
}

enum ClassOrNode {
    Item(ClassItem),
    Char(char),
    Node(Node),
}

type Caps = Vec<Option<(usize, usize)>>;

struct Matcher<'a> {
    s: &'a [char],
    ci: bool,
    steps: usize,
}

const MAX_STEPS: usize = 2_000_000;

impl<'a> Matcher<'a> {
    fn is_word(&self, i: usize) -> bool {
        i < self.s.len() && (self.s[i].is_alphanumeric() || self.s[i] == '_')
    }
    fn char_eq(&self, a: char, b: char) -> bool {
        a == b || (self.ci && a.to_lowercase().eq(b.to_lowercase()))
    }
    /// Match `n` at `i`, then call the continuation `k` with the end position.
    fn m(&mut self, n: &Node, i: usize, caps: &mut Caps, k: &mut dyn FnMut(&mut Self, usize, &mut Caps) -> bool) -> bool {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return false;
        }
        match n {
            Node::Char(c) => i < self.s.len() && self.char_eq(self.s[i], *c) && k(self, i + 1, caps),
            Node::Any => i < self.s.len() && self.s[i] != '\n' && k(self, i + 1, caps),
            Node::Class(items, neg) => {
                if i >= self.s.len() {
                    return false;
                }
                let c = self.s[i];
                let hit = items.iter().any(|it| it.matches(c, self.ci));
                hit != *neg && k(self, i + 1, caps)
            }
            Node::Start => i == 0 && k(self, i, caps),
            Node::End => i == self.s.len() && k(self, i, caps),
            Node::WordB(want) => {
                let b = (i > 0 && self.is_word(i - 1)) != self.is_word(i);
                b == *want && k(self, i, caps)
            }
            Node::Group(inner, cap) => {
                let cap = *cap;
                let start = i;
                self.m(inner, i, caps, &mut |me: &mut Self, e, caps: &mut Caps| {
                    if let Some(g) = cap {
                        let old = caps[g];
                        caps[g] = Some((start, e));
                        if k(me, e, caps) {
                            return true;
                        }
                        caps[g] = old;
                        false
                    } else {
                        k(me, e, caps)
                    }
                })
            }
            Node::Concat(items) => self.seq(items, 0, i, caps, k),
            Node::Alt(alts) => {
                for a in alts {
                    if self.m(a, i, caps, k) {
                        return true;
                    }
                }
                false
            }
            Node::Repeat(inner, min, max, greedy) => self.rep(inner, *min, *max, *greedy, 0, i, usize::MAX, caps, k),
        }
    }
    fn seq(&mut self, items: &[Node], j: usize, i: usize, caps: &mut Caps, k: &mut dyn FnMut(&mut Self, usize, &mut Caps) -> bool) -> bool {
        if j == items.len() {
            return k(self, i, caps);
        }
        self.m(&items[j], i, caps, &mut |me: &mut Self, e, caps: &mut Caps| me.seq(items, j + 1, e, caps, k))
    }
    #[allow(clippy::too_many_arguments)]
    fn rep(&mut self, inner: &Node, min: usize, max: Option<usize>, greedy: bool, count: usize, i: usize, last: usize, caps: &mut Caps, k: &mut dyn FnMut(&mut Self, usize, &mut Caps) -> bool) -> bool {
        let can_more = max.is_none_or(|m| count < m) && !(count >= min && last == i);
        let try_more = |me: &mut Self, caps: &mut Caps, k: &mut dyn FnMut(&mut Self, usize, &mut Caps) -> bool| {
            me.m(inner, i, caps, &mut |me2: &mut Self, e, caps: &mut Caps| {
                if e == i && count >= min {
                    return false; // zero-width iteration: stop looping
                }
                me2.rep(inner, min, max, greedy, count + 1, e, i, caps, k)
            })
        };
        if count < min {
            return can_more && try_more(self, caps, k);
        }
        if greedy {
            (can_more && try_more(self, caps, k)) || k(self, i, caps)
        } else {
            k(self, i, caps) || (can_more && try_more(self, caps, k))
        }
    }
}

impl Regex {
    pub fn new(pat: &str) -> Result<Self, String> {
        let (ci, body) = match pat.strip_prefix("(?i)") {
            Some(b) => (true, b),
            None => (false, pat),
        };
        let chars: Vec<char> = body.chars().collect();
        let mut p = Parser { s: &chars, i: 0, groups: 0 };
        let root = p.alt()?;
        if p.i != chars.len() {
            return Err(format!("regex: unexpected '{}' at {}", chars[p.i], p.i));
        }
        Ok(Self { root, groups: p.groups, ci })
    }

    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Leftmost match: `(start, end, captures)` in char offsets converted to byte offsets.
    pub fn find_captures<'t>(&self, text: &'t str) -> Option<Vec<Option<&'t str>>> {
        let chars: Vec<char> = text.chars().collect();
        let mut byte_off: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        byte_off.push(text.len());
        let mut m = Matcher { s: &chars, ci: self.ci, steps: 0 };
        for start in 0..=chars.len() {
            let mut caps: Caps = vec![None; self.groups];
            let mut end = None;
            let ok = m.m(&self.root, start, &mut caps, &mut |_, e, _| {
                end = Some(e);
                true
            });
            if ok {
                let e = end.unwrap();
                let mut out = vec![Some(&text[byte_off[start]..byte_off[e]])];
                for c in caps {
                    out.push(c.map(|(a, b)| &text[byte_off[a]..byte_off[b]]));
                }
                return Some(out);
            }
            if m.steps > MAX_STEPS {
                return None;
            }
        }
        None
    }

    #[cfg(test)]
    pub fn is_match(&self, text: &str) -> bool {
        self.find_captures(text).is_some()
    }
}

// ------------------------------------------------------------------------------------------------ rewards

/// Strip a leading `<think>...</think>` block (the answer follows it).
pub fn strip_reasoning(s: &str) -> &str {
    match s.rfind("</think>") {
        Some(p) => &s[p + "</think>".len()..],
        None => s,
    }
}

/// Extract the final answer from a completion (see module docs).
pub fn extract_answer(completion: &str) -> String {
    let s = strip_reasoning(completion);
    if let Some(p) = s.rfind("\\boxed{") {
        let rest = &s[p + 7..];
        let mut depth = 1;
        for (i, ch) in rest.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return rest[..i].trim().to_string();
                    }
                }
                _ => {}
            }
        }
    }
    if let (Some(a), Some(b)) = (s.rfind("<answer>"), s.rfind("</answer>")) {
        if a < b {
            return s[a + 8..b].trim().to_string();
        }
    }
    if let Some(p) = s.rfind("####") {
        return s[p + 4..].trim().lines().next().unwrap_or("").trim().to_string();
    }
    for key in ["Answer:", "answer:", "ANSWER:"] {
        if let Some(p) = s.rfind(key) {
            return s[p + key.len()..].trim().lines().next().unwrap_or("").trim().to_string();
        }
    }
    s.trim().to_string()
}

/// Normalize an answer for comparison.
pub fn normalize_answer(s: &str) -> String {
    let mut t = s.trim().trim_matches('$').trim().to_string();
    while t.ends_with('.') {
        t.pop();
    }
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    t
}

/// Answer equality: normalized strings, or numerically equal numbers (commas removed).
pub fn answers_match(pred: &str, gold: &str) -> bool {
    let (p, g) = (normalize_answer(pred), normalize_answer(gold));
    if p == g {
        return true;
    }
    let num = |x: &str| x.replace(',', "").parse::<f64>().ok();
    match (num(&p), num(&g)) {
        (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * b.abs().max(1.0),
        _ => false,
    }
}

/// One GRPO prompt with its reward metadata.
#[derive(Clone, Debug, Default)]
pub struct RewardSample {
    pub prompt_text: String,
    pub answers: Vec<String>,
    pub raw_json: String,
}

/// Reward function selected with `--reward`.
#[derive(Clone, Debug)]
pub enum Reward {
    Exact,
    Regex(Regex),
    Cmd { argv: Vec<String>, timeout: Duration, fail: f32 },
}

/// Split a command line into argv (whitespace separated, single / double quotes group).
pub fn split_command(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut q: Option<char> = None;
    let mut has = false;
    for ch in s.chars() {
        match q {
            Some(qc) if ch == qc => q = None,
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                q = Some(ch);
                has = true;
            }
            None if ch.is_whitespace() => {
                if has || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            None => cur.push(ch),
        }
    }
    if has || !cur.is_empty() {
        out.push(cur);
    }
    out
}

impl Reward {
    /// Parse `exact`, `regex:<pattern>` or `cmd:<program args>`.
    pub fn parse(spec: &str, timeout_s: f64, fail: f32) -> Result<Self, String> {
        if spec == "exact" || spec == "exact-match" {
            Ok(Reward::Exact)
        } else if let Some(p) = spec.strip_prefix("regex:") {
            Ok(Reward::Regex(Regex::new(p)?))
        } else if let Some(c) = spec.strip_prefix("cmd:") {
            let argv = split_command(c);
            if argv.is_empty() {
                return Err("--reward cmd: empty command".into());
            }
            Ok(Reward::Cmd { argv, timeout: Duration::from_secs_f64(timeout_s.max(0.1)), fail })
        } else {
            Err(format!("unknown reward '{spec}' (exact | regex:<pattern> | cmd:<program args>)"))
        }
    }

    #[allow(dead_code)]
    pub fn score(&self, completion: &str, s: &RewardSample) -> f32 {
        self.score_with_turns(completion, s, None)
    }

    pub fn score_with_turns(&self, completion: &str, s: &RewardSample, turns_used: Option<usize>) -> f32 {
        match self {
            Reward::Exact => {
                let a = extract_answer(completion);
                if s.answers.iter().any(|g| answers_match(&a, g)) { 1.0 } else { 0.0 }
            }
            Reward::Regex(re) => {
                let text = strip_reasoning(completion);
                match re.find_captures(text) {
                    None => 0.0,
                    Some(caps) => {
                        if !s.answers.is_empty() && re.groups() >= 1 {
                            let g = caps.get(1).copied().flatten().unwrap_or("");
                            if s.answers.iter().any(|a| answers_match(g, a)) { 1.0 } else { 0.0 }
                        } else {
                            1.0
                        }
                    }
                }
            }
            Reward::Cmd { argv, timeout, fail } => run_reward_cmd(argv, *timeout, completion, s, turns_used).unwrap_or(*fail),
        }
    }

    /// Score many completions (in parallel for external commands, at most `jobs` at a time).
    #[allow(dead_code)]
    pub fn score_all(&self, items: &[(String, &RewardSample)], jobs: usize) -> Vec<f32> {
        match self {
            Reward::Cmd { .. } => {
                let mut out = vec![0.0f32; items.len()];
                let stride = jobs.max(1);
                for (ci, chunk) in items.chunks(stride).enumerate() {
                    let res: Vec<f32> = std::thread::scope(|sc| {
                        let hs: Vec<_> = chunk.iter().map(|(c, s)| sc.spawn(move || self.score(c, s))).collect();
                        hs.into_iter().map(|h| h.join().unwrap_or(0.0)).collect()
                    });
                    out[ci * stride..ci * stride + res.len()].copy_from_slice(&res);
                }
                out
            }
            _ => items.iter().map(|(c, s)| self.score(c, s)).collect(),
        }
    }

    /// Score many multi-turn completions, setting `HELIUM_TURNS_USED` in the environment for `cmd:` rewards.
    pub fn score_all_with_turns(&self, items: &[(String, &RewardSample, usize)], jobs: usize) -> Vec<f32> {
        match self {
            Reward::Cmd { .. } => {
                let mut out = vec![0.0f32; items.len()];
                let stride = jobs.max(1);
                for (ci, chunk) in items.chunks(stride).enumerate() {
                    let res: Vec<f32> = std::thread::scope(|sc| {
                        let hs: Vec<_> = chunk.iter().map(|(c, s, t)| sc.spawn(move || self.score_with_turns(c, s, Some(*t)))).collect();
                        hs.into_iter().map(|h| h.join().unwrap_or(0.0)).collect()
                    });
                    out[ci * stride..ci * stride + res.len()].copy_from_slice(&res);
                }
                out
            }
            _ => items.iter().map(|(c, s, t)| self.score_with_turns(c, s, Some(*t))).collect(),
        }
    }
}

fn run_reward_cmd(argv: &[String], timeout: Duration, completion: &str, s: &RewardSample, turns_used: Option<usize>) -> Option<f32> {
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .env("HELIUM_PROMPT", &s.prompt_text)
        .env("HELIUM_ANSWER", s.answers.first().map(|x| x.as_str()).unwrap_or(""))
        .env("HELIUM_SAMPLE", &s.raw_json);
    if let Some(t) = turns_used {
        cmd.env("HELIUM_TURNS_USED", t.to_string());
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut sin = child.stdin.take()?;
        let data = completion.as_bytes().to_vec();
        // write from a thread so a program that does not read stdin cannot deadlock us
        std::thread::spawn(move || {
            let _ = sin.write_all(&data);
        });
    }
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = stdout.read_to_string(&mut buf);
        buf
    });
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if t0.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(_) => return None,
        }
    };
    let out = reader.join().ok()?;
    if !status.success() {
        return None;
    }
    let v: f32 = out.lines().rev().find(|l| !l.trim().is_empty())?.trim().parse().ok()?;
    v.is_finite().then_some(v)
}

// ------------------------------------------------------------------------------------------------ multi-turn tool runner

/// External tool command invoked between turns of multi-turn GRPO (`--tool-cmd`).
#[derive(Clone, Debug)]
pub struct ToolRunner {
    pub argv: Vec<String>,
    pub timeout: Duration,
}

/// Result of invoking `--tool-cmd` for one rollout turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolReply {
    /// First trimmed line of stdout was `__DONE__`: rollout is finished.
    Done,
    /// Tool feedback text to inject as a user/tool message before the next assistant turn.
    Feedback(String),
}

/// Inputs for one `--tool-cmd` invocation.
#[derive(Clone, Copy, Debug)]
pub struct ToolInput<'a> {
    pub completion: &'a str,
    pub sample: &'a RewardSample,
    /// 1-indexed assistant turn number.
    pub turn: usize,
    /// All assistant turns so far separated by `\n---\n`.
    pub history: &'a str,
}

impl ToolRunner {
    pub fn parse(cmd: &str, timeout_s: f64) -> Result<Self, String> {
        let argv = split_command(cmd);
        if argv.is_empty() {
            return Err("--tool-cmd: empty command".into());
        }
        Ok(Self { argv, timeout: Duration::from_secs_f64(timeout_s.max(0.1)) })
    }

    pub fn run_one(&self, completion: &str, s: &RewardSample, turn: usize, history: &str) -> ToolReply {
        run_tool_cmd(&self.argv, self.timeout, completion, s, turn, history)
    }

    /// Run `--tool-cmd` in parallel across active rollouts (at most `jobs` concurrent processes).
    pub fn run_all(&self, items: &[ToolInput<'_>], jobs: usize) -> Vec<ToolReply> {
        let mut out = vec![ToolReply::Done; items.len()];
        let stride = jobs.max(1);
        for (ci, chunk) in items.chunks(stride).enumerate() {
            let res: Vec<ToolReply> = std::thread::scope(|sc| {
                let hs: Vec<_> = chunk
                    .iter()
                    .map(|it| sc.spawn(move || self.run_one(it.completion, it.sample, it.turn, it.history)))
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| ToolReply::Feedback("[Tool panic]".into())))
                    .collect()
            });
            out[ci * stride..ci * stride + res.len()].clone_from_slice(&res);
        }
        out
    }
}

fn run_tool_cmd(argv: &[String], timeout: Duration, completion: &str, s: &RewardSample, turn: usize, history: &str) -> ToolReply {
    let Ok(mut child) = Command::new(&argv[0])
        .args(&argv[1..])
        .env("HELIUM_PROMPT", &s.prompt_text)
        .env("HELIUM_ANSWER", s.answers.first().map(|x| x.as_str()).unwrap_or(""))
        .env("HELIUM_SAMPLE", &s.raw_json)
        .env("HELIUM_TURN", turn.to_string())
        .env("HELIUM_HISTORY", history)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return ToolReply::Feedback("[Tool spawn error]".into());
    };
    if let Some(mut sin) = child.stdin.take() {
        let data = completion.as_bytes().to_vec();
        std::thread::spawn(move || {
            let _ = sin.write_all(&data);
        });
    }
    let Some(mut stdout) = child.stdout.take() else {
        return ToolReply::Feedback("[Tool stdout error]".into());
    };
    let reader = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = stdout.read_to_string(&mut buf);
        buf
    });
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if t0.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return ToolReply::Feedback("[Tool timeout]".into());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(_) => return ToolReply::Feedback("[Tool wait error]".into()),
        }
    };
    let out = reader.join().unwrap_or_default();
    if status.success() && out.lines().next().map(str::trim) == Some("__DONE__") {
        return ToolReply::Done;
    }
    let trimmed = out.trim_end_matches(['\r', '\n']);
    if !trimmed.is_empty() {
        ToolReply::Feedback(trimmed.to_string())
    } else if !status.success() {
        ToolReply::Feedback(format!("[Tool exited with status {}]", status.code().unwrap_or(-1)))
    } else {
        ToolReply::Feedback(String::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regex_engine() {
        let m = |p: &str, t: &str| Regex::new(p).unwrap().is_match(t);
        assert!(m("abc", "xxabcxx"));
        assert!(!m("^abc", "xabc"));
        assert!(m("^a.c$", "abc"));
        assert!(m("a[0-9]+b", "a123b"));
        assert!(!m("a[0-9]+b", "ab"));
        assert!(m("a[^0-9]b", "axb"));
        assert!(m("colou?r", "color") && m("colou?r", "colour"));
        assert!(m("(cat|dog)s?$", "dogs"));
        assert!(m("^\\d{3}-\\d{2,4}$", "123-4567"));
        assert!(!m("^\\d{3}-\\d{2,4}$", "123-45678"));
        assert!(m("\\bfoo\\b", "a foo b") && !m("\\bfoo\\b", "afoob"));
        assert!(m("(?i)HELLO", "say hello"));
        assert!(m("a\\.b", "a.b") && !m("a\\.b", "axb"));
        assert!(m("^(a*)*$", "aaaa"));
        assert!(m("x{2,}", "axxb") && !m("x{3,}", "axxb"));
        assert!(m("[\\w-]+@\\w+", "my-name@host"));
        let r = Regex::new("answer is (\\d+)").unwrap();
        assert_eq!(r.find_captures("the answer is 42.").unwrap()[1], Some("42"));
        let lazy = Regex::new("<(.+?)>").unwrap();
        assert_eq!(lazy.find_captures("<a><b>").unwrap()[1], Some("a"));
        assert!(Regex::new("(abc").is_err() && Regex::new("*a").is_err() && Regex::new("[z-a]").is_err());
        // catastrophic patterns terminate
        let t = "a".repeat(40) + "b";
        let _ = Regex::new("^(a+)+$").unwrap().is_match(&t);
    }

    #[test]
    fn answer_extraction_and_match() {
        assert_eq!(extract_answer("<think>1+1</think>\n\nso \\boxed{2}."), "2");
        assert_eq!(extract_answer("blah\n#### 1,234\n"), "1,234");
        assert_eq!(extract_answer("x <answer> Paris </answer>"), "Paris");
        assert_eq!(extract_answer("Answer: B\nmore"), "B");
        assert_eq!(extract_answer("  plain \n"), "plain");
        assert!(answers_match("1,234", "1234"));
        assert!(answers_match("Paris.", "paris"));
        assert!(answers_match("$3.50$", "3.5"));
        assert!(!answers_match("3", "4"));
        let s = RewardSample { answers: vec!["42".into()], ..Default::default() };
        assert_eq!(Reward::Exact.score("the answer: 42", &s), 1.0);
        assert_eq!(Reward::Exact.score("43", &s), 0.0);
        let r = Reward::parse("regex:=\\s*(\\d+)", 1.0, 0.0).unwrap();
        assert_eq!(r.score("x = 42", &s), 1.0);
        assert_eq!(r.score("x = 41", &s), 0.0);
        let r2 = Reward::parse("regex:^[A-Z]", 1.0, 0.0).unwrap();
        assert_eq!(r2.score("Yes", &RewardSample::default()), 1.0);
        assert!(Reward::parse("bogus", 1.0, 0.0).is_err());
    }

    #[test]
    fn split_command_quotes() {
        assert_eq!(split_command("prog -a 'b c' \"d e\" f"), vec!["prog", "-a", "b c", "d e", "f"]);
        assert_eq!(split_command("x ''"), vec!["x", ""]);
    }

    #[cfg(unix)]
    #[test]
    fn reward_command_protocol() {
        let s = RewardSample { prompt_text: "p".into(), answers: vec!["ok".into()], raw_json: "{}".into() };
        // reads stdin, compares with $HELIUM_ANSWER
        let r = Reward::parse("cmd:sh -c 'read x; if [ \"$x\" = \"$HELIUM_ANSWER\" ]; then echo 1.0; else echo 0.25; fi'", 5.0, -1.0).unwrap();
        assert_eq!(r.score("ok", &s), 1.0);
        assert_eq!(r.score("no", &s), 0.25);
        let items: Vec<(String, &RewardSample)> = vec![("ok".into(), &s), ("no".into(), &s), ("ok".into(), &s)];
        assert_eq!(r.score_all(&items, 2), vec![1.0, 0.25, 1.0]);
        // failure modes -> fail value
        assert_eq!(Reward::parse("cmd:sh -c 'exit 3'", 5.0, -1.0).unwrap().score("x", &s), -1.0);
        assert_eq!(Reward::parse("cmd:sh -c 'echo nan-ish'", 5.0, -1.0).unwrap().score("x", &s), -1.0);
        assert_eq!(Reward::parse("cmd:sh -c 'sleep 5; echo 1'", 0.2, -1.0).unwrap().score("x", &s), -1.0);
        assert_eq!(Reward::parse("cmd:/nonexistent/prog", 1.0, -2.0).unwrap().score("x", &s), -2.0);
        // HELIUM_TURNS_USED env var
        let rt = Reward::parse("cmd:sh -c 'echo $HELIUM_TURNS_USED'", 5.0, -1.0).unwrap();
        assert_eq!(rt.score_with_turns("x", &s, Some(3)), 3.0);
        assert_eq!(rt.score_all_with_turns(&[("x".into(), &s, 2), ("y".into(), &s, 4)], 2), vec![2.0, 4.0]);
    }

    #[cfg(unix)]
    #[test]
    fn tool_runner_protocol() {
        let s = RewardSample { prompt_text: "p".into(), answers: vec!["42".into()], raw_json: "{}".into() };
        let tr = ToolRunner::parse("sh -c 'read x; if [ \"$HELIUM_TURN\" = \"2\" ]; then echo __DONE__; else echo \"turn=$HELIUM_TURN in=$x hist=$HELIUM_HISTORY\"; fi'", 5.0).unwrap();
        let replies = tr.run_all(
            &[
                ToolInput { completion: "try1", sample: &s, turn: 1, history: "try1" },
                ToolInput { completion: "try2", sample: &s, turn: 2, history: "try1\n---\ntry2" },
            ],
            2,
        );
        assert_eq!(replies[0], ToolReply::Feedback("turn=1 in=try1 hist=try1".into()));
        assert_eq!(replies[1], ToolReply::Done);
    }
}
