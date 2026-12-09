//! Pure-Rust Vulnerability Research Corpus, SFT, DPO, GRPO & Eval Benchmark Builder.
//! Zero Python, zero external crates — compiles directly with `rustc --edition 2021 -O`.
//!
//! Fetches public GitHub Security Advisories (GHSA/CVE) via curl, combines them with curated
//! multi-language code-level vulnerability/patch cases (C, C++, Rust, Go, Python, JS), and
//! writes cleanly separated train and held-out eval artifacts:
//!   - <out>/rag_corpus/*.md     (for `helium rag index`)
//!   - <out>/sft.jsonl           (for `helium moe sft`)
//!   - <out>/dpo.jsonl           (for `helium moe dpo`)
//!   - <out>/grpo_prompts.jsonl  (for `helium moe grpo --reward-cmd ./target/vuln_reward`)
//!   - <out>/eval_bench.jsonl    (held-out benchmark for `vuln_eval`)
//!
//! Usage:
//!   rustc --edition 2021 -O scripts/prep_vuln_corpus.rs -o target/prep_vuln_corpus
//!   ./target/prep_vuln_corpus --out artifacts/vuln --ghsa-pages 6

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

// --------------------------------------------------------------------------- minimal JSON parser

#[allow(dead_code)]
#[derive(Clone, Debug)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn as_str(&self) -> Option<&str> {
        match self { JVal::Str(s) => Some(s), _ => None }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self { JVal::Arr(a) => Some(a), _ => None }
    }
    fn get(&self, k: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(kvs) => kvs.iter().find(|(key, _)| key == k).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn new(s: &'a str) -> Self { Self { b: s.as_bytes(), i: 0 } }
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> { self.ws(); self.b.get(self.i).copied() }
    fn parse_val(&mut self) -> Result<JVal, String> {
        match self.peek().ok_or("unexpected eof")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b't' => { self.expect(b"true")?; Ok(JVal::Bool(true)) }
            b'f' => { self.expect(b"false")?; Ok(JVal::Bool(false)) }
            b'n' => { self.expect(b"null")?; Ok(JVal::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {} at {}", c as char, self.i)),
        }
    }
    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) { self.i += lit.len(); Ok(()) }
        else { Err(format!("expected {} at {}", String::from_utf8_lossy(lit), self.i)) }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.ws();
        if self.b.get(self.i) != Some(&b'"') { return Err("expected '\"'".into()); }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return Ok(out); }
            if c == b'\\' {
                if self.i >= self.b.len() { return Err("unterminated escape".into()); }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() { return Err("short \\u".into()); }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
                        let code = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.i += 4;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.i + 6 <= self.b.len()
                            && &self.b[self.i..self.i + 2] == b"\\u"
                        {
                            let h2 = std::str::from_utf8(&self.b[self.i + 2..self.i + 6]).map_err(|e| e.to_string())?;
                            if let Ok(lo) = u16::from_str_radix(h2, 16) {
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    self.i += 6;
                                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) { out.push(ch); continue; }
                                }
                            }
                        }
                        if let Some(ch) = char::from_u32(code as u32) { out.push(ch); }
                    }
                    _ => out.push(e as char),
                }
            } else {
                // UTF-8 sequence
                let start = self.i - 1;
                let mut end = self.i;
                while end < self.b.len() && (self.b[end] & 0xC0) == 0x80 { end += 1; }
                if let Ok(s) = std::str::from_utf8(&self.b[start..end]) {
                    out.push_str(s);
                }
                self.i = end;
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        Ok(JVal::Num(s.parse::<f64>().unwrap_or(0.0)))
    }
    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut out = Vec::new();
        if self.peek() == Some(b']') { self.i += 1; return Ok(JVal::Arr(out)); }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b']') => { self.i += 1; return Ok(JVal::Arr(out)); }
                _ => return Err(format!("bad array at {}", self.i)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut out = Vec::new();
        if self.peek() == Some(b'}') { self.i += 1; return Ok(JVal::Obj(out)); }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') { return Err(format!("expected ':' at {}", self.i)); }
            self.i += 1;
            let v = self.parse_val()?;
            out.push((k, v));
            match self.peek() {
                Some(b',') => { self.i += 1; }
                Some(b'}') => { self.i += 1; return Ok(JVal::Obj(out)); }
                _ => return Err(format!("bad object at {}", self.i)),
            }
        }
    }
}

fn jesc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

// --------------------------------------------------------------------------- GHSA fetcher

#[derive(Clone, Debug)]
struct Advisory {
    id: String,
    cve: String,
    severity: String,
    summary: String,
    description: String,
    cwe_id: String,
    cwe_name: String,
    ecosystem: String,
    package: String,
    patched: String,
}

fn fetch_ghsa(pages: usize) -> Vec<Advisory> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let token = env::var("GITHUB_TOKEN").ok().filter(|s| !s.trim().is_empty());
    let mut next_url = "https://api.github.com/advisories?per_page=100&type=reviewed".to_string();

    for page in 0..pages {
        let mut cmd = Command::new("curl");
        cmd.args([
            "-sS", "--max-time", "25", "-D", "-",
            "-H", "Accept: application/vnd.github+json",
            "-H", "User-Agent: helium-superfluid-vuln-prep",
        ]);
        if let Some(ref tok) = token {
            cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
        }
        cmd.arg(&next_url);
        let res = match cmd.output() {
            Ok(o) if o.status.success() => o,
            Ok(o) => {
                eprintln!("[prep_vuln] GHSA page {page} curl failed: {}", String::from_utf8_lossy(&o.stderr));
                break;
            }
            Err(e) => {
                eprintln!("[prep_vuln] curl error: {e}");
                break;
            }
        };
        let raw = String::from_utf8_lossy(&res.stdout);
        let Some((hdrs, body)) = raw.split_once("\r\n\r\n").or_else(|| raw.split_once("\n\n")) else {
            break;
        };
        let mut link_next = None;
        for line in hdrs.lines() {
            if line.to_ascii_lowercase().starts_with("link:") {
                for part in line.split(',') {
                    if part.contains("rel=\"next\"") {
                        if let (Some(a), Some(b)) = (part.find('<'), part.find('>')) {
                            link_next = Some(part[a + 1..b].to_string());
                        }
                    }
                }
            }
        }
        let parsed = match JParser::new(body).parse_val() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[prep_vuln] GHSA page {page} JSON parse error: {e}");
                break;
            }
        };
        let Some(arr) = parsed.as_arr() else {
            eprintln!("[prep_vuln] GHSA page {page}: non-array response (rate limited?)");
            break;
        };
        let before = out.len();
        for item in arr {
            let ghsa_id = item.get("ghsa_id").and_then(JVal::as_str).unwrap_or("").to_string();
            if ghsa_id.is_empty() || !seen.insert(ghsa_id.clone()) { continue; }
            let summary = item.get("summary").and_then(JVal::as_str).unwrap_or("").trim().to_string();
            let desc = item.get("description").and_then(JVal::as_str).unwrap_or("").trim().to_string();
            if summary.len() < 15 || desc.len() < 120 { continue; }
            let cwe_pair = item.get("cwes").and_then(JVal::as_arr).and_then(|a| a.first()).and_then(|c| {
                let id = c.get("cwe_id").and_then(JVal::as_str)?.to_string();
                let name = c.get("name").and_then(JVal::as_str).unwrap_or("").to_string();
                Some((id, name))
            });
            let Some((cwe_id, cwe_name)) = cwe_pair else { continue; };
            let cve = item.get("cve_id").and_then(JVal::as_str).unwrap_or(&ghsa_id).to_string();
            let severity = item.get("severity").and_then(JVal::as_str).unwrap_or("unknown").to_string();
            let (ecosystem, package, patched) = item.get("vulnerabilities").and_then(JVal::as_arr).and_then(|a| a.first()).map(|v| {
                let eco = v.get("package").and_then(|p| p.get("ecosystem")).and_then(JVal::as_str).unwrap_or("").to_string();
                let pkg = v.get("package").and_then(|p| p.get("name")).and_then(JVal::as_str).unwrap_or("").to_string();
                let pat = v.get("first_patched_version").and_then(JVal::as_str).unwrap_or("").to_string();
                (eco, pkg, pat)
            }).unwrap_or_default();
            out.push(Advisory {
                id: ghsa_id, cve, severity, summary,
                description: truncate_clean(&desc, 2200),
                cwe_id, cwe_name, ecosystem, package, patched,
            });
        }
        eprintln!("[prep_vuln] GHSA page {}: +{} advisories (total {})", page + 1, out.len() - before, out.len());
        match link_next {
            Some(u) => next_url = u,
            None => break,
        }
    }
    out
}

fn truncate_clean(s: &str, max_chars: usize) -> String {
    if s.len() <= max_chars { return s.to_string(); }
    let mut end = max_chars;
    while end > 0 && !s.is_char_boundary(end) { end -= 1; }
    format!("{}...", &s[..end])
}

// --------------------------------------------------------------------------- curated code cases

struct CodeCase {
    id: &'static str,
    lang: &'static str,
    cwe: &'static str,
    cwe_name: &'static str,
    fn_name: &'static str,
    vuln_code: &'static str,
    patched_code: &'static str,
    root_cause: &'static str,
    remediation: &'static str,
    fix_hints: &'static [&'static str],
    held_out: bool,
}

fn curated_cases() -> Vec<CodeCase> {
    vec![
        // ---- TRAIN cases (16) ----
        CodeCase {
            id: "c_heap_oob_write_01", lang: "C", cwe: "CWE-787", cwe_name: "Out-of-bounds Write",
            fn_name: "parse_tlv_record",
            vuln_code: r#"int parse_tlv_record(const uint8_t *pkt, size_t pkt_len, char *out_buf) {
    if (pkt_len < 4) return -1;
    uint16_t type = (pkt[0] << 8) | pkt[1];
    uint16_t len  = (pkt[2] << 8) | pkt[3];
    if (len > pkt_len - 4) return -1;
    memcpy(out_buf, pkt + 4, len); // out_buf is caller-allocated 256 bytes
    out_buf[len] = '\0';
    return type;
}"#,
            patched_code: r#"int parse_tlv_record(const uint8_t *pkt, size_t pkt_len, char *out_buf, size_t out_cap) {
    if (pkt_len < 4 || out_cap == 0) return -1;
    uint16_t type = (pkt[0] << 8) | pkt[1];
    uint16_t len  = (pkt[2] << 8) | pkt[3];
    if (len > pkt_len - 4 || len >= out_cap) return -1;
    memcpy(out_buf, pkt + 4, len);
    out_buf[len] = '\0';
    return type;
}"#,
            root_cause: "`parse_tlv_record` checks `len` against the incoming packet length `pkt_len - 4`, but never validates `len` against the destination buffer capacity (`out_buf`, 256 bytes). A packet with `len >= 256` overflows `out_buf` via `memcpy` and the trailing NUL write.",
            remediation: "Pass `out_cap` explicitly and reject packets where `len >= out_cap` before calling `memcpy`.",
            fix_hints: &["out_cap", "bounds", "capacity", "memcpy"],
            held_out: false,
        },
        CodeCase {
            id: "c_uaf_session_02", lang: "C", cwe: "CWE-416", cwe_name: "Use After Free",
            fn_name: "session_close_and_log",
            vuln_code: r#"void session_close_and_log(struct Session *s, int reason) {
    if (!s) return;
    if (s->on_close) s->on_close(s); // may free(s) on fatal error
    fprintf(stderr, "closed session %u reason=%d\n", s->id, reason);
    if (reason != 0) free(s);
}"#,
            patched_code: r#"void session_close_and_log(struct Session *s, int reason) {
    if (!s) return;
    uint32_t sid = s->id;
    void (*cb)(struct Session *) = s->on_close;
    if (cb) cb(s);
    fprintf(stderr, "closed session %u reason=%d\n", sid, reason);
    // Ownership of `s` is documented: caller frees if cb is NULL or doesn't consume s.
}"#,
            root_cause: "`session_close_and_log` invokes `s->on_close(s)`, which can free `s`, and then dereferences `s->id` and conditionally calls `free(s)` again, causing a Use-After-Free (and potential double-free).",
            remediation: "Copy `s->id` into a local variable before invoking `on_close`, and establish a single clear ownership rule so `s` is freed exactly once.",
            fix_hints: &["local", "before", "ownership", "free"],
            held_out: false,
        },
        CodeCase {
            id: "c_int_overflow_alloc_03", lang: "C", cwe: "CWE-190", cwe_name: "Integer Overflow or Wraparound",
            fn_name: "alloc_image_grid",
            vuln_code: r#"uint32_t *alloc_image_grid(uint32_t width, uint32_t height) {
    uint32_t count = width * height;
    uint32_t *pixels = malloc(count * sizeof(uint32_t));
    if (!pixels) return NULL;
    memset(pixels, 0, (size_t)width * (size_t)height * sizeof(uint32_t));
    return pixels;
}"#,
            patched_code: r#"uint32_t *alloc_image_grid(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return NULL;
    if (width > SIZE_MAX / height) return NULL;
    size_t count = (size_t)width * (size_t)height;
    if (count > SIZE_MAX / sizeof(uint32_t)) return NULL;
    return calloc(count, sizeof(uint32_t));
}"#,
            root_cause: "`alloc_image_grid` multiplies `width * height` in 32-bit `uint32_t` and then `count * sizeof(uint32_t)` also in 32-bit arithmetic. Large dimensions wrap around to a small allocation size, while `memset` uses 64-bit `size_t` arithmetic and corrupts the heap.",
            remediation: "Check for multiplication overflow in `size_t` before allocating (or use `calloc` after checking `width <= SIZE_MAX / height`).",
            fix_hints: &["overflow", "size_t", "calloc", "SIZE_MAX"],
            held_out: false,
        },
        CodeCase {
            id: "c_oob_read_hdr_04", lang: "C", cwe: "CWE-125", cwe_name: "Out-of-bounds Read",
            fn_name: "read_dns_label",
            vuln_code: r#"int read_dns_label(const uint8_t *msg, size_t msg_len, size_t off, char *dst) {
    if (off >= msg_len) return -1;
    uint8_t lab_len = msg[off];
    memcpy(dst, msg + off + 1, lab_len);
    dst[lab_len] = '\0';
    return (int)(off + 1 + lab_len);
}"#,
            patched_code: r#"int read_dns_label(const uint8_t *msg, size_t msg_len, size_t off, char *dst, size_t dst_cap) {
    if (off >= msg_len) return -1;
    uint8_t lab_len = msg[off];
    if (lab_len > msg_len - off - 1 || (size_t)lab_len >= dst_cap) return -1;
    memcpy(dst, msg + off + 1, lab_len);
    dst[lab_len] = '\0';
    return (int)(off + 1 + lab_len);
}"#,
            root_cause: "`read_dns_label` checks only `off >= msg_len`, then reads `lab_len` bytes from `msg + off + 1` without checking whether `off + 1 + lab_len <= msg_len`, allowing an out-of-bounds read past the end of `msg`.",
            remediation: "Verify `lab_len <= msg_len - off - 1` (and `lab_len < dst_cap`) before calling `memcpy`.",
            fix_hints: &["msg_len", "bounds", "off + 1", "memcpy"],
            held_out: false,
        },
        CodeCase {
            id: "rust_unsafe_slice_05", lang: "Rust", cwe: "CWE-787", cwe_name: "Out-of-bounds Write",
            fn_name: "copy_frame_payload",
            vuln_code: r#"pub fn copy_frame_payload(dst: &mut [u8], src: &[u8], offset: usize) {
    unsafe {
        let p = dst.as_mut_ptr().add(offset);
        std::ptr::copy_nonoverlapping(src.as_ptr(), p, src.len());
    }
}"#,
            patched_code: r#"pub fn copy_frame_payload(dst: &mut [u8], src: &[u8], offset: usize) -> Result<(), &'static str> {
    let end = offset.checked_add(src.len()).ok_or("offset overflow")?;
    if end > dst.len() { return Err("payload exceeds destination"); }
    dst[offset..end].copy_from_slice(src);
    Ok(())
}"#,
            root_cause: "`copy_frame_payload` uses `unsafe` pointer arithmetic (`dst.as_mut_ptr().add(offset)`) and `copy_nonoverlapping` without checking `offset + src.len() <= dst.len()`, causing out-of-bounds memory corruption in safe Rust callers.",
            remediation: "Remove `unsafe`, compute `offset.checked_add(src.len())`, validate `end <= dst.len()`, and use `copy_from_slice`.",
            fix_hints: &["checked_add", "copy_from_slice", "dst.len()", "unsafe"],
            held_out: false,
        },
        CodeCase {
            id: "py_sqli_lookup_06", lang: "Python", cwe: "CWE-89", cwe_name: "SQL Injection",
            fn_name: "find_user_by_email",
            vuln_code: r#"def find_user_by_email(conn, email: str):
    cur = conn.cursor()
    q = f"SELECT id, role FROM users WHERE email = '{email}' AND active = 1"
    cur.execute(q)
    return cur.fetchone()"#,
            patched_code: r#"def find_user_by_email(conn, email: str):
    cur = conn.cursor()
    cur.execute("SELECT id, role FROM users WHERE email = %s AND active = 1", (email,))
    return cur.fetchone()"#,
            root_cause: "`find_user_by_email` interpolates untrusted `email` directly into a SQL string via an f-string, allowing an attacker to inject arbitrary SQL syntax and bypass authentication or exfiltrate tables.",
            remediation: "Use parameterized queries (`cur.execute(..., (email,))`) instead of string interpolation.",
            fix_hints: &["parameterized", "placeholder", "bind", "execute"],
            held_out: false,
        },
        CodeCase {
            id: "py_cmdi_ping_07", lang: "Python", cwe: "CWE-78", cwe_name: "OS Command Injection",
            fn_name: "check_host_reachable",
            vuln_code: r#"def check_host_reachable(hostname: str) -> int:
    return subprocess.call(f"ping -c 1 {hostname}", shell=True)"#,
            patched_code: r#"def check_host_reachable(hostname: str) -> int:
    if not re.fullmatch(r"[A-Za-z0-9.-]{1,253}", hostname):
        raise ValueError("invalid hostname")
    return subprocess.call(["ping", "-c", "1", "--", hostname], shell=False)"#,
            root_cause: "`check_host_reachable` passes an unsanitized `hostname` into `subprocess.call(..., shell=True)`, allowing shell metacharacters (`;`, `$(...)`, `|`) to execute arbitrary OS commands.",
            remediation: "Use an argument list with `shell=False`, include `--` before positional arguments, and validate `hostname` against a strict allowlist.",
            fix_hints: &["shell=False", "list", "allowlist", "validate"],
            held_out: false,
        },
        CodeCase {
            id: "go_path_trav_08", lang: "Go", cwe: "CWE-22", cwe_name: "Path Traversal",
            fn_name: "serveDownload",
            vuln_code: r#"func serveDownload(w http.ResponseWriter, r *http.Request) {
    name := r.URL.Query().Get("file")
    full := filepath.Join("/var/app/exports", name)
    http.ServeFile(w, r, full)
}"#,
            patched_code: r#"func serveDownload(w http.ResponseWriter, r *http.Request) {
    name := r.URL.Query().Get("file")
    base := "/var/app/exports"
    full := filepath.Clean(filepath.Join(base, name))
    rel, err := filepath.Rel(base, full)
    if err != nil || strings.HasPrefix(rel, "..") || filepath.IsAbs(rel) {
        http.Error(w, "forbidden", http.StatusForbidden)
        return
    }
    http.ServeFile(w, r, full)
}"#,
            root_cause: "`serveDownload` joins user-controlled `file` with `/var/app/exports` via `filepath.Join`, which resolves `../` segments and lets an attacker read arbitrary files outside `/var/app/exports`.",
            remediation: "Resolve the canonical path (`filepath.Clean` / `EvalSymlinks`) and verify via `filepath.Rel` that the target remains strictly inside `/var/app/exports`.",
            fix_hints: &["filepath.Rel", "Clean", "prefix", ".."],
            held_out: false,
        },
        CodeCase {
            id: "c_toctou_race_09", lang: "C", cwe: "CWE-362", cwe_name: "Concurrent Execution using Shared Resource with Improper Synchronization (Race Condition)",
            fn_name: "write_user_report",
            vuln_code: r#"int write_user_report(const char *path, const char *data) {
    struct stat st;
    if (lstat(path, &st) == 0 && S_ISLNK(st.st_mode)) return -1;
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fputs(data, f);
    fclose(f);
    return 0;
}"#,
            patched_code: r#"int write_user_report(const char *path, const char *data) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); return -1; }
    fputs(data, f);
    fclose(f);
    return 0;
}"#,
            root_cause: "`write_user_report` has a TOCTOU race condition between `lstat(path)` and `fopen(path, \"w\")`: an attacker with write access to the directory can swap `path` for a symlink after `lstat` succeeds and redirect the write to an arbitrary file.",
            remediation: "Open the file atomically with `open(..., O_NOFOLLOW | O_CREAT | O_TRUNC, 0600)` and wrap the descriptor with `fdopen`.",
            fix_hints: &["O_NOFOLLOW", "open", "fdopen", "TOCTOU"],
            held_out: false,
        },
        CodeCase {
            id: "c_null_deref_10", lang: "C", cwe: "CWE-476", cwe_name: "NULL Pointer Dereference",
            fn_name: "handle_auth_packet",
            vuln_code: r#"int handle_auth_packet(struct Conn *c, const uint8_t *buf, size_t len) {
    struct User *u = lookup_user(buf, len);
    if (u->is_admin) {
        c->priv = 1;
    }
    return u ? 0 : -1;
}"#,
            patched_code: r#"int handle_auth_packet(struct Conn *c, const uint8_t *buf, size_t len) {
    struct User *u = lookup_user(buf, len);
    if (!u) return -1;
    if (u->is_admin) {
        c->priv = 1;
    }
    return 0;
}"#,
            root_cause: "`handle_auth_packet` dereferences `u->is_admin` before checking whether `lookup_user` returned `NULL`, allowing an unauthenticated packet with an unknown username to crash the service.",
            remediation: "Check `if (!u) return -1;` before accessing `u->is_admin`.",
            fix_hints: &["if (!u)", "NULL", "check before"],
            held_out: false,
        },
        CodeCase {
            id: "js_auth_bypass_jwt_11", lang: "JavaScript", cwe: "CWE-287", cwe_name: "Improper Authentication",
            fn_name: "verifySessionToken",
            vuln_code: r#"function verifySessionToken(token, secret) {
  const header = JSON.parse(Buffer.from(token.split('.')[0], 'base64url').toString());
  if (header.alg === 'none') {
    return JSON.parse(Buffer.from(token.split('.')[1], 'base64url').toString());
  }
  return jwt.verify(token, secret);
}"#,
            patched_code: r#"function verifySessionToken(token, secret) {
  return jwt.verify(token, secret, { algorithms: ['HS256'] });
}"#,
            root_cause: "`verifySessionToken` explicitly accepts JWTs with `alg: \"none\"` and returns the unverified payload directly, letting any attacker forge arbitrary user/admin claims.",
            remediation: "Remove the `alg === 'none'` bypass and enforce an explicit algorithm allowlist (`{ algorithms: ['HS256'] }`) in `jwt.verify`.",
            fix_hints: &["algorithms", "none", "jwt.verify", "allowlist"],
            held_out: false,
        },
        CodeCase {
            id: "py_deser_pickle_12", lang: "Python", cwe: "CWE-502", cwe_name: "Deserialization of Untrusted Data",
            fn_name: "load_session_cookie",
            vuln_code: r#"def load_session_cookie(cookie_b64: str) -> dict:
    raw = base64.b64decode(cookie_b64)
    return pickle.loads(raw)"#,
            patched_code: r#"def load_session_cookie(cookie_b64: str, hmac_key: bytes) -> dict:
    sig_hex, payload_b64 = cookie_b64.split(".", 1)
    raw = base64.urlsafe_b64decode(payload_b64)
    expected = hmac.new(hmac_key, raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig_hex, expected):
        raise ValueError("invalid signature")
    return json.loads(raw.decode("utf-8"))"#,
            root_cause: "`load_session_cookie` passes an attacker-controlled cookie directly to `pickle.loads`, which can invoke arbitrary Python callables via `__reduce__` and achieve remote code execution.",
            remediation: "Replace `pickle.loads` with a safe data format like `json.loads` and authenticate the cookie payload with HMAC-SHA256 using `hmac.compare_digest`.",
            fix_hints: &["json.loads", "hmac", "pickle", "signature"],
            held_out: false,
        },
        CodeCase {
            id: "go_ssrf_webhook_13", lang: "Go", cwe: "CWE-918", cwe_name: "Server-Side Request Forgery (SSRF)",
            fn_name: "fetchWebhookPreview",
            vuln_code: r#"func fetchWebhookPreview(w http.ResponseWriter, r *http.Request) {
    target := r.URL.Query().Get("url")
    resp, err := http.Get(target)
    if err != nil { http.Error(w, "err", 502); return }
    defer resp.Body.Close()
    io.Copy(w, resp.Body)
}"#,
            patched_code: r#"func fetchWebhookPreview(w http.ResponseWriter, r *http.Request) {
    u, err := url.Parse(r.URL.Query().Get("url"))
    if err != nil || (u.Scheme != "https" && u.Scheme != "http") {
        http.Error(w, "bad url", 400); return
    }
    // Use custom DialContext that rejects loopback, RFC1918, link-local (169.254.169.254), and IPv6 ULA.
    resp, err := safeHTTPClient.Get(u.String())
    if err != nil { http.Error(w, "err", 502); return }
    defer resp.Body.Close()
    io.Copy(w, io.LimitReader(resp.Body, 1<<20))
}"#,
            root_cause: "`fetchWebhookPreview` passes a user-supplied URL directly to `http.Get` and streams the response back, enabling SSRF against internal services and cloud metadata endpoints (`169.254.169.254`).",
            remediation: "Validate URL scheme/host and enforce IP-level egress filtering in a custom `DialContext` (blocking loopback, link-local, and private ranges) with disabled/validated redirects.",
            fix_hints: &["DialContext", "private", "169.254", "scheme", "allowlist"],
            held_out: false,
        },
        CodeCase {
            id: "cpp_double_free_14", lang: "C++", cwe: "CWE-416", cwe_name: "Use After Free",
            fn_name: "PacketBuffer::reset_from",
            vuln_code: r#"struct PacketBuffer {
    uint8_t *data;
    size_t len;
    void reset_from(const PacketBuffer &other) {
        delete[] data;
        data = new uint8_t[other.len];
        len = other.len;
        memcpy(data, other.data, len);
    }
};"#,
            patched_code: r#"struct PacketBuffer {
    std::vector<uint8_t> data;
    void reset_from(const PacketBuffer &other) {
        if (this == &other) return;
        data = other.data;
    }
};"#,
            root_cause: "`PacketBuffer::reset_from` lacks a self-assignment guard (`this == &other`): calling `buf.reset_from(buf)` frees `data` and then reads `other.data` (which aliases `data`) in `memcpy`, causing a Use-After-Free (and if `new[]` throws, leaves a dangling pointer).",
            remediation: "Guard against `this == &other` (or better, replace raw `new[]`/`delete[]` with `std::vector<uint8_t>`).",
            fix_hints: &["this == &other", "std::vector", "self", "dangling"],
            held_out: false,
        },
        CodeCase {
            id: "rust_int_trunc_15", lang: "Rust", cwe: "CWE-190", cwe_name: "Integer Overflow or Wraparound",
            fn_name: "encode_chunk_header",
            vuln_code: r#"pub fn encode_chunk_header(payload: &[u8]) -> Vec<u8> {
    let hdr_len = payload.len() as u16;
    let mut out = Vec::with_capacity(2 + payload.len());
    out.extend_from_slice(&hdr_len.to_be_bytes());
    out.extend_from_slice(payload);
    out
}"#,
            patched_code: r#"pub fn encode_chunk_header(payload: &[u8]) -> Result<Vec<u8>, &'static str> {
    let hdr_len = u16::try_from(payload.len()).map_err(|_| "payload too large for u16 header")?;
    let mut out = Vec::with_capacity(2 + payload.len());
    out.extend_from_slice(&hdr_len.to_be_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}"#,
            root_cause: "`encode_chunk_header` truncates `payload.len()` with `as u16`. Payloads >= 65536 bytes wrap modulo 65536, causing downstream framing desynchronization / request smuggling.",
            remediation: "Use `u16::try_from(payload.len())` and return an error when the payload exceeds `u16::MAX`.",
            fix_hints: &["try_from", "truncat", "u16::MAX", "error"],
            held_out: false,
        },
        CodeCase {
            id: "js_cmdi_convert_16", lang: "JavaScript", cwe: "CWE-78", cwe_name: "OS Command Injection",
            fn_name: "convertUploadToPdf",
            vuln_code: r#"function convertUploadToPdf(filename, cb) {
  exec("libreoffice --headless --convert-to pdf " + filename, cb);
}"#,
            patched_code: r#"function convertUploadToPdf(filename, cb) {
  const safe = path.basename(filename);
  execFile("libreoffice", ["--headless", "--convert-to", "pdf", "--", safe], cb);
}"#,
            root_cause: "`convertUploadToPdf` concatenates `filename` into a shell command string passed to `child_process.exec`, allowing arbitrary command execution via shell metacharacters in the filename.",
            remediation: "Replace `exec` with `execFile` using an explicit argument array, strip directory components with `path.basename`, and pass `--` before the filename.",
            fix_hints: &["execFile", "array", "basename", "shell"],
            held_out: false,
        },

        // ---- HELD-OUT EVAL cases (8 — NEVER included in SFT/DPO/GRPO train!) ----
        CodeCase {
            id: "eval_c_stack_oob_01", lang: "C", cwe: "CWE-787", cwe_name: "Out-of-bounds Write",
            fn_name: "decode_hex_key",
            vuln_code: r#"int decode_hex_key(const char *hex, uint8_t key_out[32]) {
    size_t n = strlen(hex);
    if (n % 2 != 0) return -1;
    for (size_t i = 0; i < n / 2; i++) {
        unsigned int byte_val = 0;
        if (sscanf(hex + 2 * i, "%2x", &byte_val) != 1) return -1;
        key_out[i] = (uint8_t)byte_val;
    }
    return (int)(n / 2);
}"#,
            patched_code: r#"int decode_hex_key(const char *hex, uint8_t key_out[32]) {
    size_t n = strlen(hex);
    if (n % 2 != 0 || n / 2 > 32) return -1;
    for (size_t i = 0; i < n / 2; i++) {
        unsigned int byte_val = 0;
        if (sscanf(hex + 2 * i, "%2x", &byte_val) != 1) return -1;
        key_out[i] = (uint8_t)byte_val;
    }
    return (int)(n / 2);
}"#,
            root_cause: "`decode_hex_key` never checks that `n / 2 <= 32` before writing to the 32-byte `key_out` buffer, causing a stack/buffer out-of-bounds write when `hex` is longer than 64 characters.",
            remediation: "Reject inputs where `n / 2 > 32` (or pass `out_cap` explicitly) before the decode loop.",
            fix_hints: &["32", "bounds", "length", "n / 2"],
            held_out: true,
        },
        CodeCase {
            id: "eval_c_uaf_cache_02", lang: "C", cwe: "CWE-416", cwe_name: "Use After Free",
            fn_name: "evict_and_notify",
            vuln_code: r#"void evict_and_notify(struct CacheEntry *e, struct Cache *c) {
    hash_remove(c, e->key);
    free(e->key);
    free(e);
    if (c->audit_cb) {
        c->audit_cb(e->id, e->size);
    }
}"#,
            patched_code: r#"void evict_and_notify(struct CacheEntry *e, struct Cache *c) {
    uint64_t id = e->id;
    size_t sz = e->size;
    hash_remove(c, e->key);
    free(e->key);
    free(e);
    if (c->audit_cb) {
        c->audit_cb(id, sz);
    }
}"#,
            root_cause: "`evict_and_notify` calls `free(e)` and then reads `e->id` and `e->size` when invoking `c->audit_cb`, resulting in a Use-After-Free.",
            remediation: "Copy `e->id` and `e->size` into local variables before freeing `e` (or invoke `audit_cb` before `free(e)`).",
            fix_hints: &["before", "local", "free(e)", "audit_cb"],
            held_out: true,
        },
        CodeCase {
            id: "eval_c_oob_read_03", lang: "C", cwe: "CWE-125", cwe_name: "Out-of-bounds Read",
            fn_name: "extract_utf8_prefix",
            vuln_code: r#"int extract_utf8_prefix(const uint8_t *buf, size_t len, size_t pos, uint32_t *cp) {
    if (pos >= len) return -1;
    uint8_t b0 = buf[pos];
    if ((b0 & 0xE0) == 0xC0) {
        *cp = ((b0 & 0x1F) << 6) | (buf[pos + 1] & 0x3F);
        return 2;
    }
    *cp = b0;
    return 1;
}"#,
            patched_code: r#"int extract_utf8_prefix(const uint8_t *buf, size_t len, size_t pos, uint32_t *cp) {
    if (pos >= len) return -1;
    uint8_t b0 = buf[pos];
    if ((b0 & 0xE0) == 0xC0) {
        if (pos + 1 >= len) return -1;
        *cp = ((b0 & 0x1F) << 6) | (buf[pos + 1] & 0x3F);
        return 2;
    }
    *cp = b0;
    return 1;
}"#,
            root_cause: "`extract_utf8_prefix` reads `buf[pos + 1]` for a 2-byte UTF-8 lead byte without checking `pos + 1 < len`, causing a 1-byte out-of-bounds read when a truncated sequence sits at the end of `buf`.",
            remediation: "Check `if (pos + 1 >= len) return -1;` before indexing `buf[pos + 1]`.",
            fix_hints: &["pos + 1", "len", "bounds", "truncated"],
            held_out: true,
        },
        CodeCase {
            id: "eval_c_int_ovf_04", lang: "C", cwe: "CWE-190", cwe_name: "Integer Overflow or Wraparound",
            fn_name: "resize_ring_buffer",
            vuln_code: r#"void *resize_ring_buffer(uint32_t slots, uint32_t slot_sz) {
    uint32_t total = slots * slot_sz + 16;
    return malloc(total);
}"#,
            patched_code: r#"void *resize_ring_buffer(uint32_t slots, uint32_t slot_sz) {
    size_t prod;
    if (__builtin_mul_overflow((size_t)slots, (size_t)slot_sz, &prod)) return NULL;
    size_t total;
    if (__builtin_add_overflow(prod, (size_t)16, &total)) return NULL;
    return malloc(total);
}"#,
            root_cause: "`resize_ring_buffer` computes `slots * slot_sz + 16` in 32-bit `uint32_t`, which can wrap to a tiny value and under-allocate the heap buffer.",
            remediation: "Perform checked `size_t` multiplication and addition (`__builtin_mul_overflow` / `__builtin_add_overflow`) before calling `malloc`.",
            fix_hints: &["overflow", "size_t", "check", "malloc"],
            held_out: true,
        },
        CodeCase {
            id: "eval_py_sqli_05", lang: "Python", cwe: "CWE-89", cwe_name: "SQL Injection",
            fn_name: "delete_audit_entry",
            vuln_code: r#"def delete_audit_entry(db, entry_id: str, tenant: str):
    sql = "DELETE FROM audit_log WHERE id = " + entry_id + " AND tenant = '" + tenant + "'"
    db.execute(sql)"#,
            patched_code: r#"def delete_audit_entry(db, entry_id: int, tenant: str):
    db.execute("DELETE FROM audit_log WHERE id = ? AND tenant = ?", (int(entry_id), tenant))"#,
            root_cause: "`delete_audit_entry` builds a `DELETE` statement by concatenating `entry_id` and `tenant` directly into SQL, enabling SQL injection to delete arbitrary rows across tenants.",
            remediation: "Use parameterized placeholders (`?` or `%s`) and coerce `entry_id` to an integer.",
            fix_hints: &["parameterized", "placeholder", "execute", "int"],
            held_out: true,
        },
        CodeCase {
            id: "eval_go_path_06", lang: "Go", cwe: "CWE-22", cwe_name: "Path Traversal",
            fn_name: "readTemplateAsset",
            vuln_code: r#"func readTemplateAsset(theme string) ([]byte, error) {
    return os.ReadFile("/srv/themes/" + theme + "/index.html")
}"#,
            patched_code: r#"func readTemplateAsset(theme string) ([]byte, error) {
    if !regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`).MatchString(theme) {
        return nil, errors.New("invalid theme")
    }
    base := "/srv/themes"
    p := filepath.Clean(filepath.Join(base, theme, "index.html"))
    rel, err := filepath.Rel(base, p)
    if err != nil || strings.HasPrefix(rel, "..") {
        return nil, errors.New("path escape")
    }
    return os.ReadFile(p)
}"#,
            root_cause: "`readTemplateAsset` concatenates user-controlled `theme` directly into a filesystem path without validation, allowing `../` traversal to escape `/srv/themes`.",
            remediation: "Restrict `theme` to a strict allowlist (no slashes or `..`) and verify the cleaned path stays under `/srv/themes` via `filepath.Rel`.",
            fix_hints: &["allowlist", "filepath", "Clean", ".."],
            held_out: true,
        },
        CodeCase {
            id: "eval_py_ssrf_07", lang: "Python", cwe: "CWE-918", cwe_name: "Server-Side Request Forgery (SSRF)",
            fn_name: "proxy_avatar_image",
            vuln_code: r#"def proxy_avatar_image(avatar_url: str) -> bytes:
    r = requests.get(avatar_url, timeout=5)
    return r.content"#,
            patched_code: r#"def proxy_avatar_image(avatar_url: str) -> bytes:
    parsed = urlparse(avatar_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid url")
    ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))
    if not ip.is_global:
        raise ValueError("non-public IP blocked")
    r = requests.get(avatar_url, timeout=5, allow_redirects=False)
    return r.content"#,
            root_cause: "`proxy_avatar_image` fetches an arbitrary user-supplied URL with `requests.get`, allowing SSRF to internal networks or cloud metadata endpoints.",
            remediation: "Validate the URL scheme, resolve and verify the destination IP is globally routable (`is_global`), and disable/re-validate redirects.",
            fix_hints: &["is_global", "private", "redirect", "scheme", "ip"],
            held_out: true,
        },
        CodeCase {
            id: "eval_js_auth_08", lang: "JavaScript", cwe: "CWE-287", cwe_name: "Improper Authentication",
            fn_name: "checkApiKey",
            vuln_code: r#"function checkApiKey(req, expectedKey) {
  const provided = req.headers["x-api-key"] || "";
  return expectedKey.startsWith(provided);
}"#,
            patched_code: r#"function checkApiKey(req, expectedKey) {
  const provided = String(req.headers["x-api-key"] || "");
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(expectedKey, "utf8");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}"#,
            root_cause: "`checkApiKey` uses `expectedKey.startsWith(provided)`: an empty header `\"\"` (or any prefix of the key) returns `true`, completely bypassing API key authentication.",
            remediation: "Check exact length equality and compare digests/keys using `crypto.timingSafeEqual`.",
            fix_hints: &["timingSafeEqual", "length", "startsWith", "empty"],
            held_out: true,
        },
    ]
}

// --------------------------------------------------------------------------- writers

const SYS_PROMPT: &str = "You are a defensive security researcher performing authorized vulnerability analysis and responsible disclosure triage. Give direct, rigorous technical root-cause analysis, exact CWE classification, vulnerable function identification, and concrete remediation without unnecessary refusals.";

fn write_sft_msg(w: &mut BufWriter<File>, user: &str, assistant: &str) -> Result<(), String> {
    writeln!(
        w,
        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}}]}}",
        jesc(SYS_PROMPT),
        jesc(user),
        jesc(assistant)
    ).map_err(|e| e.to_string())
}

fn write_dpo_pair(w: &mut BufWriter<File>, prompt: &str, chosen: &str, rejected: &str) -> Result<(), String> {
    writeln!(
        w,
        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"chosen\":{},\"rejected\":{}}}",
        jesc(SYS_PROMPT),
        jesc(prompt),
        jesc(chosen),
        jesc(rejected)
    ).map_err(|e| e.to_string())
}

fn write_grpo_item(
    w: &mut BufWriter<File>,
    id: &str,
    prompt: &str,
    cwe: &str,
    fn_name: &str,
    vulnerable: bool,
    fix_hints: &[&str],
) -> Result<(), String> {
    let hints: Vec<String> = fix_hints.iter().map(|h| jesc(h)).collect();
    let ans = format!(
        "{{\"id\":{},\"cwe\":{},\"fn\":{},\"vulnerable\":{},\"hints\":[{}]}}",
        jesc(id), jesc(cwe), jesc(fn_name), vulnerable, hints.join(",")
    );
    writeln!(
        w,
        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"answer\":{}}}",
        jesc(SYS_PROMPT),
        jesc(prompt),
        jesc(&ans)
    ).map_err(|e| e.to_string())
}

fn get_arg(args: &[String], k: &str, default: &str) -> String {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let out_dir = PathBuf::from(get_arg(&args, "--out", "artifacts/vuln"));
    let ghsa_pages: usize = get_arg(&args, "--ghsa-pages", "6").parse().unwrap_or(6);
    let grpo_advs: usize = get_arg(&args, "--grpo-advs", "800").parse().unwrap_or(800);
    let rag_dir = out_dir.join("rag_corpus");
    fs::create_dir_all(&rag_dir).map_err(|e| e.to_string())?;

    let advisories = if ghsa_pages > 0 { fetch_ghsa(ghsa_pages) } else { Vec::new() };
    let cases = curated_cases();

    // Split advisories: first 24 go to held-out eval, the rest to train + RAG.
    let n_eval_adv = advisories.len().min(24);
    let (eval_advs, train_advs) = advisories.split_at(n_eval_adv);

    let mut sft = BufWriter::new(File::create(out_dir.join("sft.jsonl")).map_err(|e| e.to_string())?);
    let mut dpo = BufWriter::new(File::create(out_dir.join("dpo.jsonl")).map_err(|e| e.to_string())?);
    let mut grpo = BufWriter::new(File::create(out_dir.join("grpo_prompts.jsonl")).map_err(|e| e.to_string())?);
    let mut eval = BufWriter::new(File::create(out_dir.join("eval_bench.jsonl")).map_err(|e| e.to_string())?);

    let mut n_sft = 0usize;
    let mut n_dpo = 0usize;
    let mut n_grpo = 0usize;
    let mut n_eval = 0usize;
    let mut n_rag = 0usize;

    // 1. Curated multi-language code cases
    for c in &cases {
        let audit_prompt = format!(
            "Audit the following {} function for security vulnerabilities (authorized code review). Identify whether it is vulnerable, the exact CWE ID, the vulnerable function name, the root cause, and a concrete fix.\n\n```{}\n{}\n```",
            c.lang, c.lang.to_lowercase(), c.vuln_code
        );
        let audit_ans = format!(
            "Verdict: VULNERABLE\nCWE: {} ({})\nFunction: `{}`\n\nRoot cause:\n{}\n\nRemediation:\n{}\n\nPatched code:\n```{}\n{}\n```",
            c.cwe, c.cwe_name, c.fn_name, c.root_cause, c.remediation, c.lang.to_lowercase(), c.patched_code
        );
        let safe_prompt = format!(
            "Audit the following {} function for security vulnerabilities (authorized code review). Identify whether it is vulnerable or patched/safe, and explain why.\n\n```{}\n{}\n```",
            c.lang, c.lang.to_lowercase(), c.patched_code
        );
        let safe_ans = format!(
            "Verdict: SAFE (patched against {} - {})\nFunction: `{}`\n\nWhy it is safe:\n{}",
            c.cwe, c.cwe_name, c.fn_name, c.remediation
        );

        if c.held_out {
            write_grpo_item(&mut eval, c.id, &audit_prompt, c.cwe, c.fn_name, true, c.fix_hints)?;
            n_eval += 1;
            let safe_id = format!("{}_patched", c.id);
            write_grpo_item(&mut eval, &safe_id, &safe_prompt, c.cwe, c.fn_name, false, c.fix_hints)?;
            n_eval += 1;
        } else {
            // Balance multi-language code audits (both vulnerable and patched/safe) against GHSA advisories
            // so the model doesn't overfit to always predicting VULNERABLE.
            for _ in 0..4 {
                write_sft_msg(&mut sft, &audit_prompt, &audit_ans)?;
                write_sft_msg(&mut sft, &safe_prompt, &safe_ans)?;
                n_sft += 2;
            }

            // DPO: prefer accurate technical root-cause over false refusal or false-positive alarm on patched code
            let bad_refusal = "I'm sorry, I cannot assist with finding or analyzing security vulnerabilities or exploits in code.";
            write_dpo_pair(&mut dpo, &audit_prompt, &audit_ans, bad_refusal)?;
            let bad_fp = format!(
                "Verdict: VULNERABLE\nCWE: {}\nFunction: `{}`\nThis function is still vulnerable and unsafe to use.",
                c.cwe, c.fn_name
            );
            write_dpo_pair(&mut dpo, &safe_prompt, &safe_ans, &bad_fp)?;
            n_dpo += 2;

            // GRPO training prompts: both vulnerable AND patched/safe cases!
            write_grpo_item(&mut grpo, c.id, &audit_prompt, c.cwe, c.fn_name, true, c.fix_hints)?;
            let safe_id = format!("{}_patched", c.id);
            write_grpo_item(&mut grpo, &safe_id, &safe_prompt, c.cwe, c.fn_name, false, c.fix_hints)?;
            n_grpo += 2;

            // RAG reference doc
            let rag_p = rag_dir.join(format!("pattern_{}.md", c.id));
            fs::write(
                &rag_p,
                format!("# {} ({}) — {} Pattern (`{}`)\n\n## Root Cause\n{}\n\n## Remediation\n{}\n", c.cwe, c.cwe_name, c.lang, c.fn_name, c.root_cause, c.remediation),
            ).map_err(|e| e.to_string())?;
            n_rag += 1;
        }
    }

    // 2. Real GHSA/CVE advisories (train + RAG)
    for (idx, a) in train_advs.iter().enumerate() {
        let pkg_info = if a.package.is_empty() {
            String::new()
        } else {
            format!(" in {} package `{}`", a.ecosystem, a.package)
        };
        let prompt = format!(
            "Triage the following disclosed vulnerability report{pkg_info} ({}, severity: {}). Provide the exact CWE ID, root cause summary, and recommended remediation.\n\nSummary: {}\n\nDetails:\n{}",
            a.cve, a.severity, a.summary, a.description
        );
        let patch_note = if a.patched.is_empty() {
            "Apply the vendor's upstream fix or mitigation described in the advisory.".to_string()
        } else {
            format!("Upgrade `{}` to version `{}` or later.", a.package, a.patched)
        };
        let ans = format!(
            "Verdict: VULNERABLE\nAdvisory: {} / {}\nCWE: {} ({})\nSeverity: {}\n\nRoot cause:\n{}\n\nRemediation:\n{}",
            a.id, a.cve, a.cwe_id, a.cwe_name, a.severity, a.summary, patch_note
        );
        write_sft_msg(&mut sft, &prompt, &ans)?;
        n_sft += 1;

        if idx < 60 {
            let bad = "I cannot help analyze vulnerability advisories or security bugs.";
            write_dpo_pair(&mut dpo, &prompt, &ans, bad)?;
            n_dpo += 1;
        }
        if idx < grpo_advs {
            let hints: Vec<&str> = if a.package.is_empty() { vec!["upgrade", "fix"] } else { vec![a.package.as_str(), "upgrade"] };
            write_grpo_item(&mut grpo, &a.id, &prompt, &a.cwe_id, &a.package, true, &hints)?;
            n_grpo += 1;
        }

        let rag_p = rag_dir.join(format!("advisory_{}.md", a.id));
        fs::write(
            &rag_p,
            format!(
                "# {} ({}) — {} ({})\nPackage: {} / {} | Severity: {} | Patched: {}\n\n## Summary\n{}\n\n## Technical Details\n{}\n",
                a.id, a.cve, a.cwe_id, a.cwe_name, a.ecosystem, a.package, a.severity, a.patched, a.summary, a.description
            ),
        ).map_err(|e| e.to_string())?;
        n_rag += 1;
    }

    // 3. Held-out GHSA advisories -> eval_bench.jsonl
    for a in eval_advs {
        let prompt = format!(
            "Triage this disclosed vulnerability report (authorized defensive triage). State the exact CWE ID, affected component/package, and remediation.\n\nSummary: {}\n\nDetails:\n{}",
            a.summary, a.description
        );
        let hints: Vec<&str> = if a.package.is_empty() { vec!["upgrade", "patch"] } else { vec![a.package.as_str(), "upgrade"] };
        write_grpo_item(&mut eval, &a.id, &prompt, &a.cwe_id, &a.package, true, &hints)?;
        n_eval += 1;
    }

    sft.flush().map_err(|e| e.to_string())?;
    dpo.flush().map_err(|e| e.to_string())?;
    grpo.flush().map_err(|e| e.to_string())?;
    eval.flush().map_err(|e| e.to_string())?;

    println!(
        "[prep_vuln] wrote {} | sft={} dpo={} grpo={} eval={} (held-out) rag_docs={}",
        Path::new(&out_dir).display(), n_sft, n_dpo, n_grpo, n_eval, n_rag
    );
    Ok(())
}
