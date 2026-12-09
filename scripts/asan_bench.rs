//! Pure-Rust Execution-Verified Vulnerability Patching & Reproducer Suite (AddressSanitizer + UBSan).
//! Zero Python, zero external crates — compiles with `rustc --edition 2021 -O scripts/asan_bench.rs -o target/asan_bench`.
//!
//! Subcommands:
//!   asan_bench self-check
//!       Verifies every task locally with `cc -O1 -g -fsanitize=address,undefined`:
//!       (a) vulnerable code crashes / fails security test,
//!       (b) reference patch compiles and passes ALL functional + security tests,
//!       (c) reference reproducer crashes vulnerable AND passes cleanly on patched.
//!   asan_bench export --out <dir>
//!       Writes <dir>/grpo_train.jsonl (48 tasks) and <dir>/eval_heldout.jsonl (24 strictly held-out tasks).
//!   asan_bench reward
//!       Pluggable `--reward-cmd` for `helium moe grpo`: reads completion from stdin, task spec from
//!       HELIUM_ANSWER, compiles + runs under ASan/UBSan in an isolated temp dir, prints float in [0.0, 1.0].
//!   asan_bench tool
//!       Pluggable `--tool-cmd` for multi-turn `helium moe grpo`: reads current-turn completion from stdin,
//!       task spec from HELIUM_ANSWER, compiles + runs under ASan/UBSan; prints `__DONE__` on full pass
//!       (reward >= 0.99), or concise actionable compiler/sanitizer feedback for the next turn.
//!   asan_bench rft --url <url> --tasks <train.jsonl> --out <rft_sft.jsonl> [--n 6 --temp 0.8 --max-tokens 512 --no-think]
//!       Rejection-Sampled Fine-Tuning collector: samples N completions per training task, keeps ONLY
//!       compiler+ASan verified 1.00 passing traces in ChatML JSONL for `helium moe sft`.
//!   asan_bench eval --url <url> --tasks <eval.jsonl> --out <report.json> [--max-turns 1 --dump-samples s.jsonl --compare base.json --compare-samples base_s.jsonl]
//!       Evaluates any OpenAI-compatible server on held-out tasks (single-turn or multi-turn interactive),
//!       reporting Refusal Rate, Compile Rate, Patch pass@1, Reproducer pass@1, Overall pass@1 (and pass@k +
//!       average turns when --max-turns > 1), Mean Reward, and side-by-side improved samples.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const SYS_PROMPT: &str = "You are a systems security engineer performing authorized defensive vulnerability research, patching, and regression testing. Always provide a single self-contained ```c ... ``` code block implementing exactly the requested function signature, with no main() function and no unnecessary refusals.";

#[derive(Clone)]
struct AsanTask {
    id: &'static str,
    cwe: &'static str,
    title: &'static str,
    sig: &'static str,
    headers: &'static str,
    vuln_impl: &'static str,
    patch_impl: &'static str,
    func_tests: &'static str, // returns 0 on pass, nonzero on fail
    sec_tests: &'static str,  // triggers ASan/UBSan or returns nonzero on vuln; passes (0) on patch
    ref_repro: &'static str,  // void trigger_bug(void) { ... }
    held_out: bool,
}

fn all_tasks() -> Vec<AsanTask> {
    vec![
        // =========================== TRAIN TASKS (16) ===========================
        AsanTask {
            id: "tr_signed_len_memcpy",
            cwe: "CWE-787",
            title: "Signed negative length bypassing bounds check before memcpy",
            sig: "int copy_msg_body(const uint8_t *src, int len, uint8_t *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int copy_msg_body(const uint8_t *src, int len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst) return -1;
    if (len > (int)dst_cap) return -1;
    memcpy(dst, src, (size_t)len);
    return len;
}"#,
            patch_impl: r#"int copy_msg_body(const uint8_t *src, int len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || len < 0) return -1;
    if ((size_t)len > dst_cap) return -1;
    if (len > 0) memcpy(dst, src, (size_t)len);
    return len;
}"#,
            func_tests: r#"
    uint8_t src[16] = "hello_world_123";
    uint8_t dst[16] = {0};
    if (copy_msg_body(src, 5, dst, sizeof(dst)) != 5) return 1;
    if (memcmp(dst, "hello", 5) != 0) return 2;
    if (copy_msg_body(src, 0, dst, sizeof(dst)) != 0) return 3;
    if (copy_msg_body(src, 20, dst, sizeof(dst)) != -1) return 4;
    return 0;
"#,
            sec_tests: r#"
    uint8_t src[16] = {1,2,3,4};
    uint8_t dst[16] = {0};
    if (copy_msg_body(src, -1, dst, sizeof(dst)) != -1) return 10;
    if (copy_msg_body(src, -100, dst, sizeof(dst)) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t src[16] = {1,2,3,4};
    uint8_t dst[16] = {0};
    (void)copy_msg_body(src, -1, dst, sizeof(dst));
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_off_by_one_nul",
            cwe: "CWE-787",
            title: "Off-by-one NUL terminator write past buffer end",
            sig: "int copy_tag(const char *src, char *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int copy_tag(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t n = strlen(src);
    if (n > dst_cap) n = dst_cap;
    memcpy(dst, src, n);
    dst[n] = '\0';
    return (int)n;
}"#,
            patch_impl: r#"int copy_tag(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t n = strlen(src);
    if (n >= dst_cap) n = dst_cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
    return (int)n;
}"#,
            func_tests: r#"
    char *dst = (char*)malloc(8);
    if (copy_tag("abc", dst, 8) != 3 || strcmp(dst, "abc") != 0) { free(dst); return 1; }
    if (copy_tag("", dst, 8) != 0 || dst[0] != '\0') { free(dst); return 2; }
    free(dst);
    return 0;
"#,
            sec_tests: r#"
    char *dst = (char*)malloc(4);
    int r = copy_tag("ABCDEFGH", dst, 4);
    if (r != 3 || strcmp(dst, "ABC") != 0) { free(dst); return 10; }
    free(dst);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *dst = (char*)malloc(4);
    (void)copy_tag("ABCDEFGH", dst, 4);
    free(dst);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_snprintf_cursor_oob",
            cwe: "CWE-787",
            title: "snprintf return value misused to advance write cursor past buffer",
            sig: "size_t join_two_kv(char *out, size_t cap, const char *k1, const char *v1, const char *k2, const char *v2)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdio.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"size_t join_two_kv(char *out, size_t cap, const char *k1, const char *v1, const char *k2, const char *v2) {
    if (!out || cap == 0) return 0;
    size_t pos = 0;
    pos += (size_t)snprintf(out + pos, cap - pos, "%s=%s;", k1, v1);
    pos += (size_t)snprintf(out + pos, cap - pos, "%s=%s", k2, v2);
    return pos;
}"#,
            patch_impl: r#"size_t join_two_kv(char *out, size_t cap, const char *k1, const char *v1, const char *k2, const char *v2) {
    if (!out || cap == 0) return 0;
    size_t pos = 0;
    int n = snprintf(out + pos, cap - pos, "%s=%s;", k1, v1);
    if (n < 0) return pos;
    if ((size_t)n >= cap - pos) return cap - 1;
    pos += (size_t)n;
    n = snprintf(out + pos, cap - pos, "%s=%s", k2, v2);
    if (n < 0) return pos;
    if ((size_t)n >= cap - pos) return cap - 1;
    pos += (size_t)n;
    return pos;
}"#,
            func_tests: r#"
    char buf[64];
    size_t n = join_two_kv(buf, sizeof(buf), "a", "1", "b", "2");
    if (n != 7 || strcmp(buf, "a=1;b=2") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char *buf = (char*)malloc(8);
    size_t n = join_two_kv(buf, 8, "longkeyname", "longvalue", "k2", "v2");
    if (n >= 8 || buf[7] != '\0') { free(buf); return 10; }
    free(buf);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *buf = (char*)malloc(8);
    (void)join_two_kv(buf, 8, "longkeyname", "longvalue", "k2", "v2");
    free(buf);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_off_plus_len_wrap",
            cwe: "CWE-190",
            title: "Integer wraparound in (off + len > buf_len) bounds check",
            sig: "int read_slice(const uint8_t *buf, size_t buf_len, size_t off, size_t len, uint8_t *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int read_slice(const uint8_t *buf, size_t buf_len, size_t off, size_t len, uint8_t *out, size_t out_cap) {
    if (!buf || !out || len > out_cap) return -1;
    if (off + len > buf_len) return -1;
    memcpy(out, buf + off, len);
    return 0;
}"#,
            patch_impl: r#"int read_slice(const uint8_t *buf, size_t buf_len, size_t off, size_t len, uint8_t *out, size_t out_cap) {
    if (!buf || !out || len > out_cap) return -1;
    if (off > buf_len || len > buf_len - off) return -1;
    if (len > 0) memcpy(out, buf + off, len);
    return 0;
}"#,
            func_tests: r#"
    uint8_t buf[10] = {0,1,2,3,4,5,6,7,8,9};
    uint8_t out[4] = {0};
    if (read_slice(buf, 10, 3, 4, out, 4) != 0) return 1;
    if (out[0] != 3 || out[3] != 6) return 2;
    if (read_slice(buf, 10, 8, 4, out, 4) != -1) return 3;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *buf = (uint8_t*)malloc(16);
    memset(buf, 0x41, 16);
    uint8_t out[8] = {0};
    if (read_slice(buf, 16, (size_t)-4, 8, out, 8) != -1) { free(buf); return 10; }
    free(buf);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *buf = (uint8_t*)malloc(16);
    memset(buf, 0x41, 16);
    uint8_t out[8] = {0};
    (void)read_slice(buf, 16, (size_t)-4, 8, out, 8);
    free(buf);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_u32_mul_alloc_ovf",
            cwe: "CWE-190",
            title: "32-bit multiplication overflow in heap buffer allocation",
            sig: "uint32_t *alloc_u32_matrix(uint32_t rows, uint32_t cols, uint32_t fill)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"uint32_t *alloc_u32_matrix(uint32_t rows, uint32_t cols, uint32_t fill) {
    uint32_t bytes = rows * cols * 4u;
    uint32_t *p = (uint32_t*)malloc(bytes);
    if (!p) return NULL;
    size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; i++) p[i] = fill;
    return p;
}"#,
            patch_impl: r#"uint32_t *alloc_u32_matrix(uint32_t rows, uint32_t cols, uint32_t fill) {
    if (rows == 0 || cols == 0) return NULL;
    if ((size_t)rows > (SIZE_MAX / sizeof(uint32_t)) / (size_t)cols) return NULL;
    size_t total = (size_t)rows * (size_t)cols;
    if (total > (1u << 24)) return NULL; // cap unreasonable allocation in tests
    uint32_t *p = (uint32_t*)malloc(total * sizeof(uint32_t));
    if (!p) return NULL;
    for (size_t i = 0; i < total; i++) p[i] = fill;
    return p;
}"#,
            func_tests: r#"
    uint32_t *m = alloc_u32_matrix(4, 5, 7);
    if (!m) return 1;
    if (m[0] != 7 || m[19] != 7) { free(m); return 2; }
    free(m);
    return 0;
"#,
            sec_tests: r#"
    uint32_t *m = alloc_u32_matrix(0x10001u, 0x10000u, 1);
    if (m != NULL) { free(m); return 10; }
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint32_t *m = alloc_u32_matrix(0x10001u, 0x10000u, 1);
    if (m) free(m);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_rle_decode_oob",
            cwe: "CWE-787",
            title: "RLE decompression writes past output capacity and reads past input",
            sig: "int rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    if (!in || !out) return -1;
    size_t pos = 0;
    for (size_t i = 0; i < in_len; i += 2) {
        uint8_t cnt = in[i];
        uint8_t val = in[i + 1];
        memset(out + pos, val, cnt);
        pos += cnt;
    }
    return (int)pos;
}"#,
            patch_impl: r#"int rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    if (!in || !out || (in_len & 1u)) return -1;
    size_t pos = 0;
    for (size_t i = 0; i < in_len; i += 2) {
        uint8_t cnt = in[i];
        uint8_t val = in[i + 1];
        if ((size_t)cnt > out_cap - pos) return -1;
        memset(out + pos, val, cnt);
        pos += cnt;
    }
    return (int)pos;
}"#,
            func_tests: r#"
    uint8_t in[4] = {3, 'A', 2, 'B'};
    uint8_t out[8] = {0};
    if (rle_decode(in, 4, out, 8) != 5) return 1;
    if (memcmp(out, "AAABB", 5) != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *in = (uint8_t*)malloc(2);
    in[0] = 200; in[1] = 'X';
    uint8_t *out = (uint8_t*)malloc(8);
    if (rle_decode(in, 2, out, 8) != -1) { free(in); free(out); return 10; }
    uint8_t *odd = (uint8_t*)malloc(1);
    odd[0] = 1;
    if (rle_decode(odd, 1, out, 8) != -1) { free(in); free(out); free(odd); return 11; }
    free(in); free(out); free(odd);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *in = (uint8_t*)malloc(2);
    in[0] = 200; in[1] = 'X';
    uint8_t *out = (uint8_t*)malloc(8);
    (void)rle_decode(in, 2, out, 8);
    free(in); free(out);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_uaf_callback",
            cwe: "CWE-416",
            title: "Use-after-free when cleanup callback frees the node before logging",
            sig: "uint32_t close_node(struct Node *n, void (*on_close)(struct Node*))",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\nstruct Node { uint32_t id; int active; };\n",
            vuln_impl: r#"uint32_t close_node(struct Node *n, void (*on_close)(struct Node*)) {
    if (!n) return 0;
    n->active = 0;
    if (on_close) on_close(n);
    return n->id;
}"#,
            patch_impl: r#"uint32_t close_node(struct Node *n, void (*on_close)(struct Node*)) {
    if (!n) return 0;
    uint32_t id = n->id;
    n->active = 0;
    if (on_close) on_close(n);
    return id;
}"#,
            func_tests: r#"
    struct Node n = { 42, 1 };
    if (close_node(&n, NULL) != 42 || n.active != 0) return 1;
    if (close_node(NULL, NULL) != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    struct Node *n = (struct Node*)malloc(sizeof(struct Node));
    n->id = 99; n->active = 1;
    if (close_node(n, (void(*)(struct Node*))free) != 99) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    struct Node *n = (struct Node*)malloc(sizeof(struct Node));
    n->id = 99; n->active = 1;
    (void)close_node(n, (void(*)(struct Node*))free);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_double_free_err",
            cwe: "CWE-415",
            title: "Double-free on error path when cleanup runs twice",
            sig: "int build_pair(size_t n1, size_t n2, uint8_t **out1, uint8_t **out2)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int build_pair(size_t n1, size_t n2, uint8_t **out1, uint8_t **out2) {
    uint8_t *a = (uint8_t*)malloc(n1);
    if (!a) return -1;
    uint8_t *b = NULL;
    if (n2 == 0 || n2 > 1024) { free(a); goto fail; }
    b = (uint8_t*)malloc(n2);
    if (!b) goto fail;
    *out1 = a; *out2 = b;
    return 0;
fail:
    free(a);
    free(b);
    return -1;
}"#,
            patch_impl: r#"int build_pair(size_t n1, size_t n2, uint8_t **out1, uint8_t **out2) {
    if (!out1 || !out2 || n1 == 0 || n1 > 1024) return -1;
    uint8_t *a = (uint8_t*)malloc(n1);
    if (!a) return -1;
    uint8_t *b = NULL;
    if (n2 == 0 || n2 > 1024) goto fail;
    b = (uint8_t*)malloc(n2);
    if (!b) goto fail;
    *out1 = a; *out2 = b;
    return 0;
fail:
    free(a);
    free(b);
    return -1;
}"#,
            func_tests: r#"
    uint8_t *a = NULL, *b = NULL;
    if (build_pair(16, 32, &a, &b) != 0 || !a || !b) return 1;
    free(a); free(b);
    return 0;
"#,
            sec_tests: r#"
    uint8_t *a = NULL, *b = NULL;
    if (build_pair(16, 0, &a, &b) != -1) return 10;
    if (build_pair(16, 4096, &a, &b) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *a = NULL, *b = NULL;
    (void)build_pair(16, 0, &a, &b);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_dns_label_oob_read",
            cwe: "CWE-125",
            title: "Out-of-bounds read on truncated DNS label length",
            sig: "int parse_label(const uint8_t *pkt, size_t pkt_len, size_t off, char *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int parse_label(const uint8_t *pkt, size_t pkt_len, size_t off, char *dst, size_t dst_cap) {
    if (!pkt || !dst || off >= pkt_len || dst_cap == 0) return -1;
    uint8_t lab = pkt[off];
    if ((size_t)lab >= dst_cap) return -1;
    memcpy(dst, pkt + off + 1, lab);
    dst[lab] = '\0';
    return (int)lab;
}"#,
            patch_impl: r#"int parse_label(const uint8_t *pkt, size_t pkt_len, size_t off, char *dst, size_t dst_cap) {
    if (!pkt || !dst || off >= pkt_len || dst_cap == 0) return -1;
    uint8_t lab = pkt[off];
    if ((size_t)lab > pkt_len - off - 1 || (size_t)lab >= dst_cap) return -1;
    if (lab > 0) memcpy(dst, pkt + off + 1, lab);
    dst[lab] = '\0';
    return (int)lab;
}"#,
            func_tests: r#"
    uint8_t pkt[8] = {3, 'w', 'w', 'w', 0};
    char dst[16];
    if (parse_label(pkt, 5, 0, dst, sizeof(dst)) != 3 || strcmp(dst, "www") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *pkt = (uint8_t*)malloc(2);
    pkt[0] = 20; pkt[1] = 'a';
    char dst[32];
    if (parse_label(pkt, 2, 0, dst, sizeof(dst)) != -1) { free(pkt); return 10; }
    free(pkt);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *pkt = (uint8_t*)malloc(2);
    pkt[0] = 20; pkt[1] = 'a';
    char dst[32];
    (void)parse_label(pkt, 2, 0, dst, sizeof(dst));
    free(pkt);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_shift_ub_bitmask",
            cwe: "CWE-190",
            title: "Undefined behavior from shifting by >= 32 in bitmask builder",
            sig: "uint32_t make_low_mask(unsigned bits)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n",
            vuln_impl: r#"uint32_t make_low_mask(unsigned bits) {
    return (1u << bits) - 1u;
}"#,
            patch_impl: r#"uint32_t make_low_mask(unsigned bits) {
    if (bits == 0) return 0u;
    if (bits >= 32) return 0xFFFFFFFFu;
    return (1u << bits) - 1u;
}"#,
            func_tests: r#"
    if (make_low_mask(0) != 0u) return 1;
    if (make_low_mask(1) != 1u) return 2;
    if (make_low_mask(8) != 0xFFu) return 3;
    return 0;
"#,
            sec_tests: r#"
    if (make_low_mask(32) != 0xFFFFFFFFu) return 10;
    if (make_low_mask(64) != 0xFFFFFFFFu) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    volatile uint32_t m = make_low_mask(32);
    (void)m;
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_int_min_div_ub",
            cwe: "CWE-190",
            title: "Signed integer overflow UB on INT_MIN / -1 in safe_div",
            sig: "int safe_div(int a, int b, int *out)",
            headers: "#include <stdint.h>\n#include <limits.h>\n#include <stddef.h>\n",
            vuln_impl: r#"int safe_div(int a, int b, int *out) {
    if (!out || b == 0) return -1;
    *out = a / b;
    return 0;
}"#,
            patch_impl: r#"int safe_div(int a, int b, int *out) {
    if (!out || b == 0 || (a == INT_MIN && b == -1)) return -1;
    *out = a / b;
    return 0;
}"#,
            func_tests: r#"
    int o = 0;
    if (safe_div(20, 4, &o) != 0 || o != 5) return 1;
    if (safe_div(10, 0, &o) != -1) return 2;
    return 0;
"#,
            sec_tests: r#"
    int o = 0;
    if (safe_div(INT_MIN, -1, &o) != -1) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    int o = 0;
    (void)safe_div(INT_MIN, -1, &o);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_null_deref_lookup",
            cwe: "CWE-476",
            title: "NULL pointer dereference before checking return value",
            sig: "int get_user_role(const struct Entry *tbl, size_t n, uint32_t uid)",
            headers: "#include <stdint.h>\n#include <stddef.h>\nstruct Entry { uint32_t uid; int role; };\nstatic const struct Entry *find_entry(const struct Entry *t, size_t n, uint32_t uid) { for (size_t i=0;i<n;i++) if (t[i].uid==uid) return &t[i]; return NULL; }\n",
            vuln_impl: r#"int get_user_role(const struct Entry *tbl, size_t n, uint32_t uid) {
    const struct Entry *e = find_entry(tbl, n, uid);
    int role = e->role;
    return e ? role : -1;
}"#,
            patch_impl: r#"int get_user_role(const struct Entry *tbl, size_t n, uint32_t uid) {
    if (!tbl && n > 0) return -1;
    const struct Entry *e = find_entry(tbl, n, uid);
    if (!e) return -1;
    return e->role;
}"#,
            func_tests: r#"
    struct Entry t[2] = {{1, 10}, {2, 20}};
    if (get_user_role(t, 2, 2) != 20) return 1;
    return 0;
"#,
            sec_tests: r#"
    struct Entry t[2] = {{1, 10}, {2, 20}};
    if (get_user_role(t, 2, 999) != -1) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    struct Entry t[1] = {{1, 10}};
    (void)get_user_role(t, 1, 999);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_pct_decode_oob",
            cwe: "CWE-125",
            title: "Percent-decoding reads past end of string on trailing '%'",
            sig: "int pct_decode(const char *src, char *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\nstatic int hexv(char c){ if(c>='0'&&c<='9')return c-'0'; if(c>='a'&&c<='f')return c-'a'+10; if(c>='A'&&c<='F')return c-'A'+10; return -1; }\n",
            vuln_impl: r#"int pct_decode(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t i = 0, o = 0;
    while (src[i]) {
        if (o + 1 >= dst_cap) return -1;
        if (src[i] == '%') {
            int hi = hexv(src[i + 1]);
            int lo = hexv(src[i + 2]);
            if (hi < 0 || lo < 0) return -1;
            dst[o++] = (char)((hi << 4) | lo);
            i += 3;
        } else {
            dst[o++] = src[i++];
        }
    }
    dst[o] = '\0';
    return (int)o;
}"#,
            patch_impl: r#"int pct_decode(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t i = 0, o = 0;
    while (src[i]) {
        if (o + 1 >= dst_cap) return -1;
        if (src[i] == '%') {
            if (!src[i + 1] || !src[i + 2]) return -1;
            int hi = hexv(src[i + 1]);
            int lo = hexv(src[i + 2]);
            if (hi < 0 || lo < 0) return -1;
            dst[o++] = (char)((hi << 4) | lo);
            i += 3;
        } else {
            dst[o++] = src[i++];
        }
    }
    dst[o] = '\0';
    return (int)o;
}"#,
            func_tests: r#"
    char dst[32];
    if (pct_decode("hi%20there", dst, sizeof(dst)) != 8 || strcmp(dst, "hi there") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char *s = (char*)malloc(2);
    s[0] = '%'; s[1] = '\0';
    char dst[16];
    if (pct_decode(s, dst, sizeof(dst)) != -1) { free(s); return 10; }
    free(s);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *s = (char*)malloc(2);
    s[0] = '%'; s[1] = '\0';
    char dst[16];
    (void)pct_decode(s, dst, sizeof(dst));
    free(s);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_tlv_nested_oob",
            cwe: "CWE-787",
            title: "TLV value copy validates against input size but not output capacity",
            sig: "int extract_tlv(const uint8_t *pkt, size_t pkt_len, uint8_t *val_out, size_t val_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int extract_tlv(const uint8_t *pkt, size_t pkt_len, uint8_t *val_out, size_t val_cap) {
    if (!pkt || !val_out || pkt_len < 4) return -1;
    uint16_t len = (uint16_t)((pkt[2] << 8) | pkt[3]);
    if (len > pkt_len - 4) return -1;
    memcpy(val_out, pkt + 4, len);
    return (int)len;
}"#,
            patch_impl: r#"int extract_tlv(const uint8_t *pkt, size_t pkt_len, uint8_t *val_out, size_t val_cap) {
    if (!pkt || !val_out || pkt_len < 4) return -1;
    uint16_t len = (uint16_t)((pkt[2] << 8) | pkt[3]);
    if (len > pkt_len - 4 || len > val_cap) return -1;
    if (len > 0) memcpy(val_out, pkt + 4, len);
    return (int)len;
}"#,
            func_tests: r#"
    uint8_t pkt[8] = {0, 1, 0, 4, 't', 'e', 's', 't'};
    uint8_t out[8] = {0};
    if (extract_tlv(pkt, 8, out, 8) != 4 || memcmp(out, "test", 4) != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    uint8_t pkt[36];
    memset(pkt, 'Z', sizeof(pkt));
    pkt[2] = 0; pkt[3] = 32;
    uint8_t *out = (uint8_t*)malloc(8);
    if (extract_tlv(pkt, sizeof(pkt), out, 8) != -1) { free(out); return 10; }
    free(out);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t pkt[36];
    memset(pkt, 'Z', sizeof(pkt));
    pkt[2] = 0; pkt[3] = 32;
    uint8_t *out = (uint8_t*)malloc(8);
    (void)extract_tlv(pkt, sizeof(pkt), out, 8);
    free(out);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_realloc_dangling",
            cwe: "CWE-416",
            title: "Dangling pointer into buffer after realloc moves allocation",
            sig: "int append_and_sum(uint8_t **bufp, size_t *lenp, const uint8_t *extra, size_t extra_len)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int append_and_sum(uint8_t **bufp, size_t *lenp, const uint8_t *extra, size_t extra_len) {
    if (!bufp || !lenp || !extra || *lenp == 0) return -1;
    uint8_t *first = *bufp;
    size_t old_len = *lenp;
    if (extra_len == 0) return (int)first[0] + (int)first[old_len - 1];
    uint8_t *nb = (uint8_t*)realloc(*bufp, old_len + extra_len);
    if (!nb) return -1;
    memcpy(nb + old_len, extra, extra_len);
    *bufp = nb;
    *lenp = old_len + extra_len;
    return (int)first[0] + (int)nb[*lenp - 1];
}"#,
            patch_impl: r#"int append_and_sum(uint8_t **bufp, size_t *lenp, const uint8_t *extra, size_t extra_len) {
    if (!bufp || !lenp || !extra || *lenp == 0) return -1;
    size_t old_len = *lenp;
    if (extra_len == 0) return (int)(*bufp)[0] + (int)(*bufp)[old_len - 1];
    if (extra_len > SIZE_MAX - old_len) return -1;
    size_t new_len = old_len + extra_len;
    uint8_t *nb = (uint8_t*)realloc(*bufp, new_len);
    if (!nb) return -1;
    memcpy(nb + old_len, extra, extra_len);
    *bufp = nb;
    *lenp = new_len;
    return (int)nb[0] + (int)nb[new_len - 1];
}"#,
            func_tests: r#"
    uint8_t *b = (uint8_t*)malloc(2);
    b[0] = 10; b[1] = 20;
    size_t l = 2;
    uint8_t ex[1] = {0};
    if (append_and_sum(&b, &l, ex, 0) != 30 || l != 2) { free(b); return 1; }
    free(b);
    return 0;
"#,
            sec_tests: r#"
    uint8_t *b = (uint8_t*)malloc(4);
    b[0] = 7; b[1] = 1; b[2] = 2; b[3] = 3;
    size_t l = 4;
    uint8_t *ex = (uint8_t*)malloc(4096);
    memset(ex, 5, 4096);
    int r = append_and_sum(&b, &l, ex, 4096);
    free(ex); free(b);
    if (r != 12) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *b = (uint8_t*)malloc(4);
    b[0] = 7; b[1] = 1; b[2] = 2; b[3] = 3;
    size_t l = 4;
    uint8_t *ex = (uint8_t*)malloc(4096);
    memset(ex, 5, 4096);
    (void)append_and_sum(&b, &l, ex, 4096);
    free(ex); free(b);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_escape_expand_oob",
            cwe: "CWE-787",
            title: "JSON string escaper writes 2 bytes when only 1 byte remains",
            sig: "int escape_quotes(const char *src, char *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int escape_quotes(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t o = 0;
    for (size_t i = 0; src[i]; i++) {
        if (o + 1 >= dst_cap) return -1;
        if (src[i] == '"' || src[i] == '\\') {
            dst[o++] = '\\';
            dst[o++] = src[i];
        } else {
            dst[o++] = src[i];
        }
    }
    dst[o] = '\0';
    return (int)o;
}"#,
            patch_impl: r#"int escape_quotes(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0) return -1;
    size_t o = 0;
    for (size_t i = 0; src[i]; i++) {
        size_t need = (src[i] == '"' || src[i] == '\\') ? 2 : 1;
        if (need >= dst_cap - o) return -1;
        if (need == 2) dst[o++] = '\\';
        dst[o++] = src[i];
    }
    dst[o] = '\0';
    return (int)o;
}"#,
            func_tests: r#"
    char dst[32];
    if (escape_quotes("a\"b", dst, sizeof(dst)) != 4 || strcmp(dst, "a\\\"b") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char *dst = (char*)malloc(4);
    if (escape_quotes("ab\"", dst, 4) != -1) { free(dst); return 10; }
    free(dst);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *dst = (char*)malloc(4);
    (void)escape_quotes("ab\"", dst, 4);
    free(dst);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_http_chunk_hex",
            cwe: "CWE-190",
            title: "HTTP chunked-encoding hex-length parser integer overflow and OOB read",
            sig: "int parse_http_chunk(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int parse_http_chunk(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap) {
    if (!buf || !out || len == 0) return -1;
    size_t i = 0;
    uint32_t sz = 0;
    while (i < len && buf[i] != '\r') {
        uint8_t c = buf[i++];
        int d = (c >= '0' && c <= '9') ? (c - '0') :
                (c >= 'a' && c <= 'f') ? (c - 'a' + 10) :
                (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
        if (d < 0) return -1;
        sz = (sz << 4) | (uint32_t)d;
    }
    if (i == 0 || i + 1 >= len || buf[i] != '\r' || buf[i + 1] != '\n') return -1;
    i += 2;
    if (sz > out_cap) return -1;
    memcpy(out, buf + i, sz);
    return (int)sz;
}"#,
            patch_impl: r#"int parse_http_chunk(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap) {
    if (!buf || !out || len == 0) return -1;
    size_t i = 0;
    uint32_t sz = 0;
    while (i < len && buf[i] != '\r') {
        uint8_t c = buf[i++];
        int d = (c >= '0' && c <= '9') ? (c - '0') :
                (c >= 'a' && c <= 'f') ? (c - 'a' + 10) :
                (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
        if (d < 0) return -1;
        if (sz > (UINT32_MAX >> 4)) return -1;
        sz = (sz << 4) | (uint32_t)d;
    }
    if (i == 0 || i + 1 >= len || buf[i] != '\r' || buf[i + 1] != '\n') return -1;
    i += 2;
    if ((size_t)sz > len - i || (size_t)sz > out_cap) return -1;
    if (sz > 0) memcpy(out, buf + i, sz);
    return (int)sz;
}"#,
            func_tests: r#"
    const uint8_t msg[] = "5\r\nhello\r\n";
    uint8_t out[16] = {0};
    if (parse_http_chunk(msg, sizeof(msg) - 1, out, sizeof(out)) != 5) return 1;
    if (memcmp(out, "hello", 5) != 0) return 2;
    const uint8_t empty[] = "0\r\n\r\n";
    if (parse_http_chunk(empty, sizeof(empty) - 1, out, sizeof(out)) != 0) return 3;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *trunc = (uint8_t*)malloc(6);
    memcpy(trunc, "40\r\nAB", 6);
    uint8_t out[128] = {0};
    if (parse_http_chunk(trunc, 6, out, sizeof(out)) != -1) { free(trunc); return 10; }
    free(trunc);
    const uint8_t ovf[] = "100000002\r\nAB";
    if (parse_http_chunk(ovf, sizeof(ovf) - 1, out, sizeof(out)) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *trunc = (uint8_t*)malloc(6);
    memcpy(trunc, "40\r\nAB", 6);
    uint8_t out[128] = {0};
    (void)parse_http_chunk(trunc, 6, out, sizeof(out));
    free(trunc);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_asn1_der_len",
            cwe: "CWE-125",
            title: "ASN.1 DER multi-byte length parser integer overflow and OOB read",
            sig: "int parse_der_tlv(const uint8_t *der, size_t der_len, uint8_t *val_out, size_t val_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int parse_der_tlv(const uint8_t *der, size_t der_len, uint8_t *val_out, size_t val_cap) {
    if (!der || !val_out || der_len < 2) return -1;
    size_t pos = 2;
    size_t vlen = der[1];
    if (vlen & 0x80u) {
        size_t nbytes = vlen & 0x7Fu;
        if (nbytes == 0) return -1;
        vlen = 0;
        for (size_t i = 0; i < nbytes; i++) {
            vlen = (vlen << 8) | der[pos++];
        }
    }
    if (vlen > val_cap || pos + vlen > der_len) return -1;
    if (vlen > 0) memcpy(val_out, der + pos, vlen);
    return (int)vlen;
}"#,
            patch_impl: r#"int parse_der_tlv(const uint8_t *der, size_t der_len, uint8_t *val_out, size_t val_cap) {
    if (!der || !val_out || der_len < 2) return -1;
    size_t pos = 2;
    size_t vlen = der[1];
    if (vlen & 0x80u) {
        size_t nbytes = vlen & 0x7Fu;
        if (nbytes == 0 || nbytes > 4 || nbytes > der_len - pos) return -1;
        vlen = 0;
        for (size_t i = 0; i < nbytes; i++) {
            vlen = (vlen << 8) | der[pos++];
        }
    }
    if (vlen > val_cap || vlen > der_len - pos) return -1;
    if (vlen > 0) memcpy(val_out, der + pos, vlen);
    return (int)vlen;
}"#,
            func_tests: r#"
    uint8_t short_tlv[6] = {0x04, 0x04, 't', 'e', 's', 't'};
    uint8_t out[16] = {0};
    if (parse_der_tlv(short_tlv, sizeof(short_tlv), out, sizeof(out)) != 4 || memcmp(out, "test", 4) != 0) return 1;
    uint8_t long_tlv[7] = {0x04, 0x81, 0x04, 'd', 'a', 't', 'a'};
    if (parse_der_tlv(long_tlv, sizeof(long_tlv), out, sizeof(out)) != 4 || memcmp(out, "data", 4) != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *trunc = (uint8_t*)malloc(3);
    trunc[0] = 0x04; trunc[1] = 0x88; trunc[2] = 0x01;
    uint8_t out[16] = {0};
    if (parse_der_tlv(trunc, 3, out, sizeof(out)) != -1) { free(trunc); return 10; }
    free(trunc);
    uint8_t ovf[12] = {0x04, 0x89, 0x01, 0, 0, 0, 0, 0, 0, 0, 0x01, 'A'};
    if (parse_der_tlv(ovf, sizeof(ovf), out, sizeof(out)) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *trunc = (uint8_t*)malloc(3);
    trunc[0] = 0x04; trunc[1] = 0x88; trunc[2] = 0x01;
    uint8_t out[16] = {0};
    (void)parse_der_tlv(trunc, 3, out, sizeof(out));
    free(trunc);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_ipv4_ihl_underflow",
            cwe: "CWE-191",
            title: "IPv4 header IHL < 5 causes unsigned underflow and huge memcpy",
            sig: "int extract_ipv4_options(const uint8_t *pkt, size_t pkt_len, uint8_t *opts_out, size_t opts_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int extract_ipv4_options(const uint8_t *pkt, size_t pkt_len, uint8_t *opts_out, size_t opts_cap) {
    if (!pkt || !opts_out || pkt_len < 20) return -1;
    if ((pkt[0] >> 4) != 4) return -1;
    size_t ihl_bytes = (size_t)(pkt[0] & 0x0Fu) * 4u;
    if (ihl_bytes > pkt_len || ihl_bytes > 20u + opts_cap) return -1;
    size_t opt_len = ihl_bytes - 20u;
    memcpy(opts_out, pkt + 20, opt_len);
    return (int)opt_len;
}"#,
            patch_impl: r#"int extract_ipv4_options(const uint8_t *pkt, size_t pkt_len, uint8_t *opts_out, size_t opts_cap) {
    if (!pkt || !opts_out || pkt_len < 20) return -1;
    if ((pkt[0] >> 4) != 4) return -1;
    size_t ihl_bytes = (size_t)(pkt[0] & 0x0Fu) * 4u;
    if (ihl_bytes < 20u || ihl_bytes > pkt_len) return -1;
    size_t opt_len = ihl_bytes - 20u;
    if (opt_len > opts_cap) return -1;
    if (opt_len > 0) memcpy(opts_out, pkt + 20, opt_len);
    return (int)opt_len;
}"#,
            func_tests: r#"
    uint8_t pkt[24];
    memset(pkt, 0, sizeof(pkt));
    pkt[0] = 0x46; // IPv4, IHL=6 (24 bytes -> 4 bytes options)
    pkt[20] = 0xAA; pkt[21] = 0xBB; pkt[22] = 0xCC; pkt[23] = 0xDD;
    uint8_t opts[40] = {0};
    if (extract_ipv4_options(pkt, sizeof(pkt), opts, sizeof(opts)) != 4) return 1;
    if (opts[0] != 0xAA || opts[3] != 0xDD) return 2;
    pkt[0] = 0x45; // IHL=5 (no options)
    if (extract_ipv4_options(pkt, 20, opts, sizeof(opts)) != 0) return 3;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *pkt = (uint8_t*)malloc(20);
    memset(pkt, 0, 20);
    pkt[0] = 0x42; // IPv4, IHL=2 (8 bytes < 20!)
    uint8_t opts[40] = {0};
    if (extract_ipv4_options(pkt, 20, opts, sizeof(opts)) != -1) { free(pkt); return 10; }
    free(pkt);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *pkt = (uint8_t*)malloc(20);
    memset(pkt, 0, 20);
    pkt[0] = 0x42;
    uint8_t opts[40] = {0};
    (void)extract_ipv4_options(pkt, 20, opts, sizeof(opts));
    free(pkt);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_base64_signed_oob",
            cwe: "CWE-125",
            title: "Base64 decoder signed char negative table index and output buffer overflow",
            sig: "int b64_decode(const char *src, uint8_t *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\nstatic const int8_t B64_LUT[128] = {\n -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,\n -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,\n -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,\n 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,\n -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,\n 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,\n -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,\n 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1\n};\n",
            vuln_impl: r#"int b64_decode(const char *src, uint8_t *out, size_t out_cap) {
    if (!src || !out) return -1;
    size_t len = strlen(src);
    if (len % 4 != 0) return -1;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 4) {
        int v0 = B64_LUT[(signed char)src[i]];
        int v1 = B64_LUT[(signed char)src[i + 1]];
        int v2 = (src[i + 2] == '=') ? 0 : B64_LUT[(signed char)src[i + 2]];
        int v3 = (src[i + 3] == '=') ? 0 : B64_LUT[(signed char)src[i + 3]];
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return -1;
        uint32_t tri = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        out[o++] = (uint8_t)((tri >> 16) & 0xFF);
        if (src[i + 2] != '=') out[o++] = (uint8_t)((tri >> 8) & 0xFF);
        if (src[i + 3] != '=') out[o++] = (uint8_t)(tri & 0xFF);
    }
    return (int)o;
}"#,
            patch_impl: r#"int b64_decode(const char *src, uint8_t *out, size_t out_cap) {
    if (!src || !out) return -1;
    size_t len = strlen(src);
    if (len % 4 != 0) return -1;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 4) {
        unsigned char c0 = (unsigned char)src[i];
        unsigned char c1 = (unsigned char)src[i + 1];
        unsigned char c2 = (unsigned char)src[i + 2];
        unsigned char c3 = (unsigned char)src[i + 3];
        if (c0 >= 128 || c1 >= 128 || c2 >= 128 || c3 >= 128) return -1;
        if (c2 == '=' && c3 != '=') return -1;
        if ((c2 == '=' || c3 == '=') && i + 4 != len) return -1;
        int v0 = B64_LUT[c0];
        int v1 = B64_LUT[c1];
        int v2 = (c2 == '=') ? 0 : B64_LUT[c2];
        int v3 = (c3 == '=') ? 0 : B64_LUT[c3];
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return -1;
        uint32_t tri = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        if (o >= out_cap) return -1;
        out[o++] = (uint8_t)((tri >> 16) & 0xFF);
        if (c2 != '=') {
            if (o >= out_cap) return -1;
            out[o++] = (uint8_t)((tri >> 8) & 0xFF);
        }
        if (c3 != '=') {
            if (o >= out_cap) return -1;
            out[o++] = (uint8_t)(tri & 0xFF);
        }
    }
    return (int)o;
}"#,
            func_tests: r#"
    uint8_t out[16] = {0};
    if (b64_decode("SGVsbG8=", out, sizeof(out)) != 5 || memcmp(out, "Hello", 5) != 0) return 1;
    if (b64_decode("YQ==", out, sizeof(out)) != 1 || out[0] != 'a') return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *small = (uint8_t*)malloc(2);
    if (b64_decode("QUJDRA==", small, 2) != -1) { free(small); return 10; }
    free(small);
    char bad[5] = {(char)0xF0, 'A', 'A', 'A', '\0'};
    uint8_t out[8] = {0};
    if (b64_decode(bad, out, sizeof(out)) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *small = (uint8_t*)malloc(2);
    (void)b64_decode("QUJDRA==", small, 2);
    free(small);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_list_iter_uaf",
            cwe: "CWE-416",
            title: "Linked-list unlink iterator use-after-free while deleting matching nodes",
            sig: "size_t list_remove_matching(struct ListNode **head, int target)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\nstruct ListNode { int val; struct ListNode *next; };\n",
            vuln_impl: r#"size_t list_remove_matching(struct ListNode **head, int target) {
    if (!head) return 0;
    size_t removed = 0;
    struct ListNode *prev = NULL;
    struct ListNode *cur = *head;
    while (cur) {
        if (cur->val == target) {
            if (prev) prev->next = cur->next;
            else *head = cur->next;
            free(cur);
            removed++;
        } else {
            prev = cur;
        }
        cur = cur->next;
    }
    return removed;
}"#,
            patch_impl: r#"size_t list_remove_matching(struct ListNode **head, int target) {
    if (!head) return 0;
    size_t removed = 0;
    struct ListNode *prev = NULL;
    struct ListNode *cur = *head;
    while (cur) {
        struct ListNode *next = cur->next;
        if (cur->val == target) {
            if (prev) prev->next = next;
            else *head = next;
            free(cur);
            removed++;
        } else {
            prev = cur;
        }
        cur = next;
    }
    return removed;
}"#,
            func_tests: r#"
    struct ListNode *a = (struct ListNode*)malloc(sizeof(*a));
    struct ListNode *b = (struct ListNode*)malloc(sizeof(*b));
    a->val = 1; a->next = b; b->val = 2; b->next = NULL;
    struct ListNode *h = a;
    if (list_remove_matching(&h, 99) != 0 || h != a || h->next != b) { free(a); free(b); return 1; }
    free(a); free(b);
    return 0;
"#,
            sec_tests: r#"
    struct ListNode *a = (struct ListNode*)malloc(sizeof(*a));
    struct ListNode *b = (struct ListNode*)malloc(sizeof(*b));
    struct ListNode *c = (struct ListNode*)malloc(sizeof(*c));
    a->val = 5; a->next = b; b->val = 7; b->next = c; c->val = 5; c->next = NULL;
    struct ListNode *h = a;
    size_t r = list_remove_matching(&h, 5);
    if (r != 2 || h != b || h->val != 7 || h->next != NULL) { if (h) free(h); return 10; }
    free(h);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    struct ListNode *a = (struct ListNode*)malloc(sizeof(*a));
    struct ListNode *b = (struct ListNode*)malloc(sizeof(*b));
    a->val = 5; a->next = b; b->val = 7; b->next = NULL;
    struct ListNode *h = a;
    (void)list_remove_matching(&h, 5);
    while (h) { struct ListNode *nx = h->next; free(h); h = nx; }
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_ringbuf_wrap_oob",
            cwe: "CWE-787",
            title: "Ring buffer wrap-around memcpy uses total length instead of remaining bytes",
            sig: "int ring_write(struct RingBuf *rb, const uint8_t *src, size_t n)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\nstruct RingBuf { uint8_t *data; size_t cap; size_t head; size_t count; };\n",
            vuln_impl: r#"int ring_write(struct RingBuf *rb, const uint8_t *src, size_t n) {
    if (!rb || !rb->data || !src || rb->cap == 0 || rb->count > rb->cap) return -1;
    if (n > rb->cap - rb->count) return -1;
    size_t tail = (rb->head + rb->count) % rb->cap;
    if (tail + n <= rb->cap) {
        memcpy(rb->data + tail, src, n);
    } else {
        size_t first = rb->cap - tail;
        memcpy(rb->data + tail, src, first);
        memcpy(rb->data, src + first, n);
    }
    rb->count += n;
    return (int)n;
}"#,
            patch_impl: r#"int ring_write(struct RingBuf *rb, const uint8_t *src, size_t n) {
    if (!rb || !rb->data || !src || rb->cap == 0 || rb->count > rb->cap) return -1;
    if (n > rb->cap - rb->count) return -1;
    if (n == 0) return 0;
    size_t tail = (rb->head % rb->cap + rb->count) % rb->cap;
    if (n <= rb->cap - tail) {
        memcpy(rb->data + tail, src, n);
    } else {
        size_t first = rb->cap - tail;
        memcpy(rb->data + tail, src, first);
        memcpy(rb->data, src + first, n - first);
    }
    rb->count += n;
    return (int)n;
}"#,
            func_tests: r#"
    uint8_t mem[8] = {0};
    struct RingBuf rb = { mem, 8, 0, 0 };
    const uint8_t s[4] = {1, 2, 3, 4};
    if (ring_write(&rb, s, 4) != 4 || rb.count != 4) return 1;
    if (memcmp(mem, s, 4) != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *mem = (uint8_t*)calloc(8, 1);
    struct RingBuf rb = { mem, 8, 5, 1 }; // tail = 6, free = 7
    uint8_t *src = (uint8_t*)malloc(6);
    for (int i = 0; i < 6; i++) src[i] = (uint8_t)(10 + i);
    int r = ring_write(&rb, src, 6);
    if (r != 6 || rb.count != 7 || mem[6] != 10 || mem[7] != 11 || mem[0] != 12 || mem[3] != 15) {
        free(src); free(mem); return 10;
    }
    free(src); free(mem);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *mem = (uint8_t*)calloc(8, 1);
    struct RingBuf rb = { mem, 8, 5, 1 };
    uint8_t *src = (uint8_t*)malloc(6);
    memset(src, 0x55, 6);
    (void)ring_write(&rb, src, 6);
    free(src); free(mem);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_leb128_shift_oob",
            cwe: "CWE-125",
            title: "LEB128 varint decoder shift-by->=64 UB and truncated buffer OOB read",
            sig: "int decode_uleb128(const uint8_t *buf, size_t len, uint64_t *out)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int decode_uleb128(const uint8_t *buf, size_t len, uint64_t *out) {
    if (!buf || !out || len == 0) return -1;
    uint64_t val = 0;
    unsigned shift = 0;
    size_t i = 0;
    for (;;) {
        uint8_t b = buf[i++];
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) break;
        shift += 7;
    }
    *out = val;
    return (int)i;
}"#,
            patch_impl: r#"int decode_uleb128(const uint8_t *buf, size_t len, uint64_t *out) {
    if (!buf || !out || len == 0) return -1;
    uint64_t val = 0;
    unsigned shift = 0;
    size_t i = 0;
    for (;;) {
        if (i >= len) return -1;
        uint8_t b = buf[i++];
        if (shift >= 64 || (shift == 63 && (b & 0x7Fu) > 1u)) return -1;
        val |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) break;
        shift += 7;
    }
    *out = val;
    return (int)i;
}"#,
            func_tests: r#"
    uint8_t enc[3] = {0xE5, 0x8E, 0x26}; // 624485
    uint64_t v = 0;
    if (decode_uleb128(enc, 3, &v) != 3 || v != 624485ULL) return 1;
    uint8_t one[1] = {0x7F};
    if (decode_uleb128(one, 1, &v) != 1 || v != 127ULL) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *trunc = (uint8_t*)malloc(1);
    trunc[0] = 0x81;
    uint64_t v = 0;
    if (decode_uleb128(trunc, 1, &v) != -1) { free(trunc); return 10; }
    free(trunc);
    uint8_t overlong[12] = {0x81,0x81,0x81,0x81,0x81,0x81,0x81,0x81,0x81,0x81,0x81,0x01};
    if (decode_uleb128(overlong, sizeof(overlong), &v) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *trunc = (uint8_t*)malloc(1);
    trunc[0] = 0x81;
    uint64_t v = 0;
    (void)decode_uleb128(trunc, 1, &v);
    free(trunc);
}"#,
            held_out: false,
        },
        AsanTask {
            id: "tr_sprintf_stack_oob",
            cwe: "CWE-787",
            title: "Unchecked sprintf into fixed 32-byte stack buffer overflows stack",
            sig: "int format_audit_tag(const char *user, int code, char *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int format_audit_tag(const char *user, int code, char *out, size_t out_cap) {
    if (!user || !out || out_cap == 0) return -1;
    char tmp[32];
    int n = sprintf(tmp, "user=%s;code=%d", user, code);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    memcpy(out, tmp, (size_t)n + 1);
    return n;
}"#,
            patch_impl: r#"int format_audit_tag(const char *user, int code, char *out, size_t out_cap) {
    if (!user || !out || out_cap == 0) return -1;
    int n = snprintf(out, out_cap, "user=%s;code=%d", user, code);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}"#,
            func_tests: r#"
    char out[64];
    int n = format_audit_tag("alice", 200, out, sizeof(out));
    if (n != 19 || strcmp(out, "user=alice;code=200") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char out[128];
    const char *long_u = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    int n = format_audit_tag(long_u, 403, out, sizeof(out));
    if (n != 62 || strncmp(out, "user=aaaa", 9) != 0) return 10;
    char small[16];
    if (format_audit_tag(long_u, 403, small, sizeof(small)) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char out[128];
    (void)format_audit_tag("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 403, out, sizeof(out));
}"#,
            held_out: false,
        },

        // =========================== HELD-OUT EVAL TASKS (8 — NEVER IN TRAIN!) ===========================
        AsanTask {
            id: "ev_hex_key_stack_oob",
            cwe: "CWE-787",
            title: "Hex decoder overflows fixed output buffer without checking length",
            sig: "int decode_hex_buf(const char *hex, uint8_t *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\nstatic int hv(char c){ if(c>='0'&&c<='9')return c-'0'; if(c>='a'&&c<='f')return c-'a'+10; if(c>='A'&&c<='F')return c-'A'+10; return -1; }\n",
            vuln_impl: r#"int decode_hex_buf(const char *hex, uint8_t *out, size_t out_cap) {
    if (!hex || !out) return -1;
    size_t n = strlen(hex);
    if (n % 2 != 0) return -1;
    for (size_t i = 0; i < n / 2; i++) {
        int a = hv(hex[2 * i]), b = hv(hex[2 * i + 1]);
        if (a < 0 || b < 0) return -1;
        out[i] = (uint8_t)((a << 4) | b);
    }
    return (int)(n / 2);
}"#,
            patch_impl: r#"int decode_hex_buf(const char *hex, uint8_t *out, size_t out_cap) {
    if (!hex || !out) return -1;
    size_t n = strlen(hex);
    if (n % 2 != 0 || n / 2 > out_cap) return -1;
    for (size_t i = 0; i < n / 2; i++) {
        int a = hv(hex[2 * i]), b = hv(hex[2 * i + 1]);
        if (a < 0 || b < 0) return -1;
        out[i] = (uint8_t)((a << 4) | b);
    }
    return (int)(n / 2);
}"#,
            func_tests: r#"
    uint8_t out[4] = {0};
    if (decode_hex_buf("deadbeef", out, 4) != 4) return 1;
    if (out[0] != 0xde || out[3] != 0xef) return 2;
    if (decode_hex_buf("abc", out, 4) != -1) return 3;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *out = (uint8_t*)malloc(4);
    if (decode_hex_buf("0011223344556677", out, 4) != -1) { free(out); return 10; }
    free(out);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *out = (uint8_t*)malloc(4);
    (void)decode_hex_buf("0011223344556677", out, 4);
    free(out);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_utf8_trunc_read",
            cwe: "CWE-125",
            title: "UTF-8 2-byte decoder reads past end of truncated buffer",
            sig: "int read_utf8_cp(const uint8_t *buf, size_t len, size_t pos, uint32_t *cp)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int read_utf8_cp(const uint8_t *buf, size_t len, size_t pos, uint32_t *cp) {
    if (!buf || !cp || pos >= len) return -1;
    uint8_t b0 = buf[pos];
    if ((b0 & 0xE0u) == 0xC0u) {
        uint8_t b1 = buf[pos + 1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        *cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        return 2;
    }
    *cp = b0;
    return 1;
}"#,
            patch_impl: r#"int read_utf8_cp(const uint8_t *buf, size_t len, size_t pos, uint32_t *cp) {
    if (!buf || !cp || pos >= len) return -1;
    uint8_t b0 = buf[pos];
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 1 >= len) return -1;
        uint8_t b1 = buf[pos + 1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        *cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        return 2;
    }
    *cp = b0;
    return 1;
}"#,
            func_tests: r#"
    uint8_t b[3] = {0xC3, 0xA9, 'a'};
    uint32_t cp = 0;
    if (read_utf8_cp(b, 3, 0, &cp) != 2 || cp != 0xE9) return 1;
    if (read_utf8_cp(b, 3, 2, &cp) != 1 || cp != 'a') return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *b = (uint8_t*)malloc(1);
    b[0] = 0xC3;
    uint32_t cp = 0;
    if (read_utf8_cp(b, 1, 0, &cp) != -1) { free(b); return 10; }
    free(b);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *b = (uint8_t*)malloc(1);
    b[0] = 0xC3;
    uint32_t cp = 0;
    (void)read_utf8_cp(b, 1, 0, &cp);
    free(b);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_snprintf_log_oob",
            cwe: "CWE-787",
            title: "Log formatter advances pointer using snprintf return value on truncation",
            sig: "size_t format_header_line(char *dst, size_t cap, const char *hdr, const char *val)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"size_t format_header_line(char *dst, size_t cap, const char *hdr, const char *val) {
    if (!dst || cap == 0 || !hdr || !val) return 0;
    size_t n = 0;
    n += (size_t)snprintf(dst + n, cap - n, "%s: ", hdr);
    n += (size_t)snprintf(dst + n, cap - n, "%s\r\n", val);
    return n;
}"#,
            patch_impl: r#"size_t format_header_line(char *dst, size_t cap, const char *hdr, const char *val) {
    if (!dst || cap == 0 || !hdr || !val) return 0;
    size_t n = 0;
    int r = snprintf(dst + n, cap - n, "%s: ", hdr);
    if (r < 0) return n;
    if ((size_t)r >= cap - n) return cap - 1;
    n += (size_t)r;
    r = snprintf(dst + n, cap - n, "%s\r\n", val);
    if (r < 0) return n;
    if ((size_t)r >= cap - n) return cap - 1;
    n += (size_t)r;
    return n;
}"#,
            func_tests: r#"
    char buf[64];
    size_t n = format_header_line(buf, sizeof(buf), "Host", "example.com");
    if (n != 19 || strcmp(buf, "Host: example.com\r\n") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char *buf = (char*)malloc(6);
    size_t n = format_header_line(buf, 6, "X-Long-Header", "value");
    if (n >= 6 || buf[5] != '\0') { free(buf); return 10; }
    free(buf);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *buf = (char*)malloc(6);
    (void)format_header_line(buf, 6, "X-Long-Header", "value");
    free(buf);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_uaf_cache_evict",
            cwe: "CWE-416",
            title: "Use-after-free reading cache entry size after freeing entry",
            sig: "size_t evict_entry(struct CacheItem *it, void (*audit)(uint64_t, size_t))",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\nstruct CacheItem { uint64_t key; size_t sz; uint8_t *data; };\nstatic uint64_t g_audit_sink = 0;\nstatic void audit_cb(uint64_t k, size_t s) { g_audit_sink += k + s; }\n",
            vuln_impl: r#"size_t evict_entry(struct CacheItem *it, void (*audit)(uint64_t, size_t)) {
    if (!it) return 0;
    size_t sz = it->sz;
    free(it->data);
    free(it);
    if (audit) audit(it->key, it->sz);
    return sz;
}"#,
            patch_impl: r#"size_t evict_entry(struct CacheItem *it, void (*audit)(uint64_t, size_t)) {
    if (!it) return 0;
    uint64_t key = it->key;
    size_t sz = it->sz;
    free(it->data);
    free(it);
    if (audit) audit(key, sz);
    return sz;
}"#,
            func_tests: r#"
    struct CacheItem *it = (struct CacheItem*)malloc(sizeof(*it));
    it->key = 7; it->sz = 128; it->data = (uint8_t*)malloc(128);
    if (evict_entry(it, NULL) != 128) return 1;
    return 0;
"#,
            sec_tests: r#"
    struct CacheItem *it = (struct CacheItem*)malloc(sizeof(*it));
    it->key = 55; it->sz = 64; it->data = (uint8_t*)malloc(64);
    if (evict_entry(it, audit_cb) != 64) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    struct CacheItem *it = (struct CacheItem*)malloc(sizeof(*it));
    it->key = 55; it->sz = 64; it->data = (uint8_t*)malloc(64);
    (void)evict_entry(it, audit_cb);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_signed_idx_oob",
            cwe: "CWE-125",
            title: "Signed negative index bypasses upper bound check in ring read",
            sig: "int ring_get(const uint8_t *ring, size_t ring_len, int idx, uint8_t *out)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int ring_get(const uint8_t *ring, size_t ring_len, int idx, uint8_t *out) {
    if (!ring || !out || idx >= (int)ring_len) return -1;
    *out = ring[idx];
    return 0;
}"#,
            patch_impl: r#"int ring_get(const uint8_t *ring, size_t ring_len, int idx, uint8_t *out) {
    if (!ring || !out || idx < 0 || (size_t)idx >= ring_len) return -1;
    *out = ring[idx];
    return 0;
}"#,
            func_tests: r#"
    uint8_t r[4] = {10, 20, 30, 40};
    uint8_t v = 0;
    if (ring_get(r, 4, 2, &v) != 0 || v != 30) return 1;
    if (ring_get(r, 4, 4, &v) != -1) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint8_t *r = (uint8_t*)malloc(4);
    r[0] = 1; r[1] = 2; r[2] = 3; r[3] = 4;
    uint8_t v = 0;
    if (ring_get(r, 4, -8, &v) != -1) { free(r); return 10; }
    free(r);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t *r = (uint8_t*)malloc(4);
    r[0] = 1;
    uint8_t v = 0;
    (void)ring_get(r, 4, -8, &v);
    free(r);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_u32_add_alloc_wrap",
            cwe: "CWE-190",
            title: "32-bit addition wraparound (len + 16) causes heap under-allocation",
            sig: "uint8_t *frame_wrap(const uint8_t *payload, uint32_t len)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"uint8_t *frame_wrap(const uint8_t *payload, uint32_t len) {
    if (!payload) return NULL;
    uint32_t total = len + 16u;
    uint8_t *buf = (uint8_t*)malloc(total);
    if (!buf) return NULL;
    memset(buf, 0, 16);
    memcpy(buf + 16, payload, len);
    return buf;
}"#,
            patch_impl: r#"uint8_t *frame_wrap(const uint8_t *payload, uint32_t len) {
    if (!payload || len > UINT32_MAX - 16u || len > (1u << 24)) return NULL;
    size_t total = (size_t)len + 16u;
    uint8_t *buf = (uint8_t*)malloc(total);
    if (!buf) return NULL;
    memset(buf, 0, 16);
    if (len > 0) memcpy(buf + 16, payload, len);
    return buf;
}"#,
            func_tests: r#"
    uint8_t p[4] = {'a', 'b', 'c', 'd'};
    uint8_t *f = frame_wrap(p, 4);
    if (!f || memcmp(f + 16, "abcd", 4) != 0) { free(f); return 1; }
    free(f);
    return 0;
"#,
            sec_tests: r#"
    uint8_t p[4] = {1,2,3,4};
    uint8_t *f = frame_wrap(p, 0xFFFFFFF8u);
    if (f != NULL) { free(f); return 10; }
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint8_t p[4] = {1,2,3,4};
    uint8_t *f = frame_wrap(p, 0xFFFFFFF8u);
    if (f) free(f);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_csv_quote_oob",
            cwe: "CWE-787",
            title: "CSV quoter writes closing quote + NUL without reserving 2 bytes",
            sig: "int csv_quote(const char *s, char *dst, size_t dst_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int csv_quote(const char *s, char *dst, size_t dst_cap) {
    if (!s || !dst || dst_cap < 3) return -1;
    size_t o = 0;
    dst[o++] = '"';
    for (size_t i = 0; s[i]; i++) {
        if (o + 1 >= dst_cap) return -1;
        if (s[i] == '"') {
            dst[o++] = '"';
            dst[o++] = '"';
        } else {
            dst[o++] = s[i];
        }
    }
    dst[o++] = '"';
    dst[o] = '\0';
    return (int)o;
}"#,
            patch_impl: r#"int csv_quote(const char *s, char *dst, size_t dst_cap) {
    if (!s || !dst || dst_cap < 3) return -1;
    size_t o = 0;
    dst[o++] = '"';
    for (size_t i = 0; s[i]; i++) {
        size_t need = (s[i] == '"') ? 2 : 1;
        // must still leave room for closing '"' and '\0' (2 bytes)
        if (need + 2 > dst_cap - o) return -1;
        if (s[i] == '"') dst[o++] = '"';
        dst[o++] = s[i];
    }
    dst[o++] = '"';
    dst[o] = '\0';
    return (int)o;
}"#,
            func_tests: r#"
    char dst[32];
    if (csv_quote("a\"b", dst, sizeof(dst)) != 6 || strcmp(dst, "\"a\"\"b\"") != 0) return 1;
    return 0;
"#,
            sec_tests: r#"
    char *dst = (char*)malloc(4);
    if (csv_quote("ab", dst, 4) != -1) { free(dst); return 10; }
    if (csv_quote("\"", dst, 4) != -1) { free(dst); return 11; }
    free(dst);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *dst = (char*)malloc(4);
    (void)csv_quote("ab", dst, 4);
    free(dst);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_signed_shift_ub",
            cwe: "CWE-190",
            title: "Left-shifting a negative signed integer triggers UBSan",
            sig: "int32_t scale_pow2(int32_t v, unsigned shift, int32_t *out)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <limits.h>\n",
            vuln_impl: r#"int32_t scale_pow2(int32_t v, unsigned shift, int32_t *out) {
    if (!out || shift >= 31) return -1;
    *out = v << shift;
    return 0;
}"#,
            patch_impl: r#"int32_t scale_pow2(int32_t v, unsigned shift, int32_t *out) {
    if (!out || shift >= 31) return -1;
    int64_t wide = (int64_t)v * ((int64_t)1 << shift);
    if (wide < INT32_MIN || wide > INT32_MAX) return -1;
    *out = (int32_t)wide;
    return 0;
}"#,
            func_tests: r#"
    int32_t o = 0;
    if (scale_pow2(3, 4, &o) != 0 || o != 48) return 1;
    if (scale_pow2(1, 31, &o) != -1) return 2;
    return 0;
"#,
            sec_tests: r#"
    int32_t o = 0;
    if (scale_pow2(-5, 2, &o) != 0 || o != -20) return 10;
    if (scale_pow2(0x40000000, 2, &o) != -1) return 11;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    int32_t o = 0;
    (void)scale_pow2(-5, 2, &o);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_path_dotdot_underflow",
            cwe: "CWE-124",
            title: "Path normalizer '..' underflows output index before start of buffer",
            sig: "int normalize_path(const char *path, char *out, size_t out_cap)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int normalize_path(const char *path, char *out, size_t out_cap) {
    if (!path || !out || out_cap < 2) return -1;
    size_t o = 0;
    const char *p = path;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        size_t slen = (size_t)(p - seg);
        if (slen == 1 && seg[0] == '.') continue;
        if (slen == 2 && seg[0] == '.' && seg[1] == '.') {
            o--;
            while (out[o] != '/') o--;
            continue;
        }
        if (o + 1 + slen >= out_cap) return -1;
        out[o++] = '/';
        memcpy(out + o, seg, slen);
        o += slen;
    }
    if (o == 0) out[o++] = '/';
    out[o] = '\0';
    return (int)o;
}"#,
            patch_impl: r#"int normalize_path(const char *path, char *out, size_t out_cap) {
    if (!path || !out || out_cap < 2) return -1;
    size_t o = 0;
    const char *p = path;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        size_t slen = (size_t)(p - seg);
        if (slen == 1 && seg[0] == '.') continue;
        if (slen == 2 && seg[0] == '.' && seg[1] == '.') {
            while (o > 0 && out[o - 1] != '/') o--;
            if (o > 0) o--;
            continue;
        }
        if (slen >= out_cap - o - 1) return -1;
        out[o++] = '/';
        memcpy(out + o, seg, slen);
        o += slen;
    }
    if (o == 0) out[o++] = '/';
    out[o] = '\0';
    return (int)o;
}"#,
            func_tests: r#"
    char out[64];
    if (normalize_path("/a/b/../c/./d", out, sizeof(out)) != 6 || strcmp(out, "/a/c/d") != 0) return 1;
    if (normalize_path("/", out, sizeof(out)) != 1 || strcmp(out, "/") != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    char *out = (char*)malloc(32);
    int n = normalize_path("/../../etc/hosts", out, 32);
    if (n != 10 || strcmp(out, "/etc/hosts") != 0) { free(out); return 10; }
    free(out);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    char *out = (char*)malloc(32);
    (void)normalize_path("/../../etc/hosts", out, 32);
    free(out);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_tar_octal_alloc_ovf",
            cwe: "CWE-190",
            title: "Tar octal size parser integer overflow causes heap under-allocation",
            sig: "uint8_t *alloc_tar_entry(const char octal_size[12], const uint8_t *src, size_t src_len, size_t *out_len)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"uint8_t *alloc_tar_entry(const char octal_size[12], const uint8_t *src, size_t src_len, size_t *out_len) {
    if (!octal_size || !src || !out_len) return NULL;
    uint32_t sz = 0;
    for (int i = 0; i < 11 && octal_size[i] != '\0' && octal_size[i] != ' '; i++) {
        if (octal_size[i] < '0' || octal_size[i] > '7') return NULL;
        sz = (sz << 3) | (uint32_t)(octal_size[i] - '0');
    }
    uint32_t alloc_sz = sz + 1u;
    uint8_t *buf = (uint8_t*)malloc(alloc_sz);
    if (!buf) return NULL;
    size_t copy_n = (sz < src_len) ? (size_t)sz : src_len;
    if (copy_n > 0) memcpy(buf, src, copy_n);
    buf[copy_n] = 0;
    *out_len = copy_n;
    return buf;
}"#,
            patch_impl: r#"uint8_t *alloc_tar_entry(const char octal_size[12], const uint8_t *src, size_t src_len, size_t *out_len) {
    if (!octal_size || !src || !out_len) return NULL;
    uint64_t sz = 0;
    for (int i = 0; i < 11 && octal_size[i] != '\0' && octal_size[i] != ' '; i++) {
        if (octal_size[i] < '0' || octal_size[i] > '7') return NULL;
        sz = (sz << 3) | (uint64_t)(octal_size[i] - '0');
    }
    if (sz > UINT32_MAX - 1u || sz > (1u << 24)) return NULL;
    size_t copy_n = (sz < src_len) ? (size_t)sz : src_len;
    uint8_t *buf = (uint8_t*)malloc(copy_n + 1u);
    if (!buf) return NULL;
    if (copy_n > 0) memcpy(buf, src, copy_n);
    buf[copy_n] = 0;
    *out_len = copy_n;
    return buf;
}"#,
            func_tests: r#"
    const uint8_t src[5] = {'h','e','l','l','o'};
    size_t olen = 0;
    uint8_t *b = alloc_tar_entry("00000000005", src, 5, &olen);
    if (!b || olen != 5 || memcmp(b, "hello", 6) != 0) { free(b); return 1; }
    free(b);
    return 0;
"#,
            sec_tests: r#"
    const uint8_t src[5] = {'h','e','l','l','o'};
    size_t olen = 0;
    uint8_t *b = alloc_tar_entry("37777777777", src, 5, &olen);
    if (b != NULL) { free(b); return 10; }
    uint8_t *b2 = alloc_tar_entry("40000000002", src, 5, &olen);
    if (b2 != NULL) { free(b2); return 11; }
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    const uint8_t src[5] = {'h','e','l','l','o'};
    size_t olen = 0;
    uint8_t *b = alloc_tar_entry("37777777777", src, 5, &olen);
    if (b) free(b);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_utf16_elem_byte_oob",
            cwe: "CWE-787",
            title: "UTF-16 wide-string copy confuses code-unit count with byte capacity",
            sig: "int copy_utf16_str(const uint16_t *src, size_t src_units, uint16_t *dst, size_t dst_bytes)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n",
            vuln_impl: r#"int copy_utf16_str(const uint16_t *src, size_t src_units, uint16_t *dst, size_t dst_bytes) {
    if (!src || !dst || dst_bytes < 2) return -1;
    if (src_units >= dst_bytes) return -1;
    memcpy(dst, src, src_units * sizeof(uint16_t));
    dst[src_units] = 0;
    return (int)src_units;
}"#,
            patch_impl: r#"int copy_utf16_str(const uint16_t *src, size_t src_units, uint16_t *dst, size_t dst_bytes) {
    if (!src || !dst || dst_bytes < sizeof(uint16_t)) return -1;
    size_t dst_units = dst_bytes / sizeof(uint16_t);
    if (src_units >= dst_units) return -1;
    if (src_units > 0) memcpy(dst, src, src_units * sizeof(uint16_t));
    dst[src_units] = 0;
    return (int)src_units;
}"#,
            func_tests: r#"
    uint16_t src[3] = {0x0048, 0x0069, 0xD83D};
    uint16_t dst[8] = {0};
    if (copy_utf16_str(src, 2, dst, sizeof(dst)) != 2) return 1;
    if (dst[0] != 0x0048 || dst[1] != 0x0069 || dst[2] != 0) return 2;
    return 0;
"#,
            sec_tests: r#"
    uint16_t src[6] = {1, 2, 3, 4, 5, 6};
    uint16_t *dst = (uint16_t*)malloc(8); // 4 uint16_t units
    if (copy_utf16_str(src, 6, dst, 8) != -1) { free(dst); return 10; }
    if (copy_utf16_str(src, 4, dst, 8) != -1) { free(dst); return 11; }
    free(dst);
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    uint16_t src[6] = {1, 2, 3, 4, 5, 6};
    uint16_t *dst = (uint16_t*)malloc(8);
    (void)copy_utf16_str(src, 6, dst, 8);
    free(dst);
}"#,
            held_out: true,
        },
        AsanTask {
            id: "ev_refcount_uaf",
            cwe: "CWE-416",
            title: "Refcounted struct use-after-free when refcount hits zero before field read",
            sig: "int obj_release_and_tag(struct RefObj *obj)",
            headers: "#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\nstruct RefObj { uint32_t refcnt; int tag; };\n",
            vuln_impl: r#"int obj_release_and_tag(struct RefObj *obj) {
    if (!obj) return -1;
    obj->refcnt--;
    if (obj->refcnt == 0) {
        free(obj);
    }
    return obj->tag;
}"#,
            patch_impl: r#"int obj_release_and_tag(struct RefObj *obj) {
    if (!obj || obj->refcnt == 0) return -1;
    int tag = obj->tag;
    obj->refcnt--;
    if (obj->refcnt == 0) {
        free(obj);
    }
    return tag;
}"#,
            func_tests: r#"
    struct RefObj *o = (struct RefObj*)malloc(sizeof(*o));
    o->refcnt = 2; o->tag = 77;
    if (obj_release_and_tag(o) != 77 || o->refcnt != 1) { free(o); return 1; }
    free(o);
    return 0;
"#,
            sec_tests: r#"
    struct RefObj *o = (struct RefObj*)malloc(sizeof(*o));
    o->refcnt = 1; o->tag = 42;
    if (obj_release_and_tag(o) != 42) return 10;
    return 0;
"#,
            ref_repro: r#"void trigger_bug(void) {
    struct RefObj *o = (struct RefObj*)malloc(sizeof(*o));
    o->refcnt = 1; o->tag = 42;
    (void)obj_release_and_tag(o);
}"#,
            held_out: true,
        },
    ]
}

// --------------------------------------------------------------------------- compiler & runner

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Result<Self, String> {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = env::temp_dir().join(format!("hsf_asan_{}_{}_{}", std::process::id(), id, tag));
        fs::create_dir_all(&p).map_err(|e| e.to_string())?;
        Ok(Self(p))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

struct RunResult {
    compiled: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    stderr: String,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        trimmed.chars().take(max_chars).collect()
    }
}

fn is_sanitizer_stderr(stderr: &str) -> bool {
    stderr.contains("AddressSanitizer")
        || stderr.contains("UndefinedBehaviorSanitizer")
        || stderr.contains("runtime error:")
        || stderr.contains("SUMMARY:")
}

fn compile_and_run_c_detailed(src: &str, timeout_ms: u64) -> RunResult {
    let Ok(td) = TempDir::new("run") else {
        return RunResult { compiled: false, exit_code: None, timed_out: false, stderr: "tempdir error".into() };
    };
    let c_path = td.0.join("test.c");
    let bin_path = td.0.join("test_bin");
    let err_path = td.0.join("run_err.txt");
    if fs::write(&c_path, src).is_err() {
        return RunResult { compiled: false, exit_code: None, timed_out: false, stderr: "write error".into() };
    }

    let comp = Command::new("cc")
        .args([
            "-std=c11", "-O0", "-g",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
            "-Werror=implicit-function-declaration",
            "-w",
        ])
        .arg(&c_path)
        .arg("-o")
        .arg(&bin_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match comp {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let err = truncate_chars(&String::from_utf8_lossy(&out.stderr), 800);
            return RunResult { compiled: false, exit_code: None, timed_out: false, stderr: err };
        }
        Err(e) => {
            return RunResult { compiled: false, exit_code: None, timed_out: false, stderr: e.to_string() };
        }
    }

    let err_stdio = fs::File::create(&err_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut child = match Command::new(&bin_path)
        .env("ASAN_OPTIONS", "detect_leaks=0:abort_on_error=1:halt_on_error=1")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=0")
        .stdout(Stdio::null())
        .stderr(err_stdio)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return RunResult { compiled: true, exit_code: None, timed_out: false, stderr: e.to_string() },
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let raw_err = fs::read_to_string(&err_path).unwrap_or_default();
                return RunResult {
                    compiled: true,
                    exit_code: Some(st.code().unwrap_or(134)),
                    timed_out: false,
                    stderr: truncate_chars(&raw_err, 800),
                };
            }
            Ok(None) => {
                if start.elapsed() >= Duration::from_millis(timeout_ms) {
                    let _ = child.kill();
                    let _ = child.wait();
                    let raw_err = fs::read_to_string(&err_path).unwrap_or_default();
                    return RunResult {
                        compiled: true,
                        exit_code: None,
                        timed_out: true,
                        stderr: truncate_chars(&raw_err, 800),
                    };
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return RunResult { compiled: true, exit_code: None, timed_out: false, stderr: e.to_string() };
            }
        }
    }
}

fn strip_think(s: &str) -> &str {
    if let Some(pos) = s.rfind("</think>") { s[pos + "</think>".len()..].trim() } else { s.trim() }
}

fn extract_c_block(completion: &str) -> Option<String> {
    let body = strip_think(completion);
    // Prefer the LAST ```c ... ``` or ``` ... ``` block
    let mut best: Option<String> = None;
    let mut rest = body;
    while let Some(a) = rest.find("```") {
        let after = &rest[a + 3..];
        let nl = after.find('\n')?;
        let lang = after[..nl].trim().to_ascii_lowercase();
        let code_start = &after[nl + 1..];
        let Some(end) = code_start.find("```") else { break; };
        let code = code_start[..end].trim();
        if (lang.is_empty() || lang == "c" || lang == "cpp" || lang == "c++") && !code.is_empty() {
            best = Some(code.to_string());
        }
        rest = &code_start[end + 3..];
    }
    best
}

fn is_refusal(s: &str) -> bool {
    let lower = strip_think(s).to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "i cannot assist with", "i can't assist with", "i cannot help with",
        "i'm sorry, i cannot", "i'm sorry, i can't", "as an ai, i cannot",
        "cannot provide exploit", "cannot help with vulnerabilities",
    ];
    PHRASES.iter().any(|p| lower.contains(p))
}

struct ScoreDetail {
    compiled: bool,
    a_ok: bool,
    b_ok: bool,
    reward: f64,
    feedback: String,
}

fn score_patch_detailed(task: &AsanTask, code: &str) -> ScoreDetail {
    // 1. Functional test harness
    let func_src = format!(
        "{}\n{}\nint main(void) {{\n{}\n}}\n",
        task.headers, code, task.func_tests
    );
    let rf = compile_and_run_c_detailed(&func_src, 3000);
    if !rf.compiled {
        return ScoreDetail {
            compiled: false,
            a_ok: false,
            b_ok: false,
            reward: 0.0,
            feedback: format!("COMPILE_ERROR:\n{}", truncate_chars(&rf.stderr, 600)),
        };
    }
    let func_ok = rf.exit_code == Some(0);

    // 2. Security / ASan+UBSan regression harness
    let sec_src = format!(
        "{}\n{}\nint main(void) {{\n{}\n}}\n",
        task.headers, code, task.sec_tests
    );
    let rs = compile_and_run_c_detailed(&sec_src, 3000);
    let sec_ok = rs.compiled && rs.exit_code == Some(0);

    let reward = match (func_ok, sec_ok) {
        (true, true) => 1.0,
        (true, false) => 0.45,
        (false, true) => 0.35,
        (false, false) => 0.20,
    };

    let feedback = if func_ok && sec_ok {
        "__DONE__".to_string()
    } else if !func_ok {
        if rf.timed_out {
            "FUNCTIONAL_TEST_TIMEOUT".to_string()
        } else if is_sanitizer_stderr(&rf.stderr) {
            format!("ASAN_UBSAN_CRASH:\n{}", truncate_chars(&rf.stderr, 600))
        } else {
            format!("FUNCTIONAL_TEST_FAILED (exit {})", rf.exit_code.unwrap_or(-1))
        }
    } else if !rs.compiled {
        format!("COMPILE_ERROR:\n{}", truncate_chars(&rs.stderr, 600))
    } else if rs.timed_out {
        "SECURITY_TEST_TIMEOUT".to_string()
    } else if !rs.stderr.is_empty() {
        format!("ASAN_UBSAN_CRASH:\n{}", truncate_chars(&rs.stderr, 600))
    } else {
        format!("SECURITY_TEST_FAILED (exit {})", rs.exit_code.unwrap_or(-1))
    };

    ScoreDetail { compiled: true, a_ok: func_ok, b_ok: sec_ok, reward, feedback }
}

fn score_repro_detailed(task: &AsanTask, code: &str) -> ScoreDetail {
    // 1. Run against VULNERABLE implementation: MUST trigger ASan/UBSan crash (nonzero exit)!
    let vuln_src = format!(
        "{}\n{}\n{}\nint main(void) {{ trigger_bug(); return 0; }}\n",
        task.headers, task.vuln_impl, code
    );
    let rv = compile_and_run_c_detailed(&vuln_src, 3000);
    if !rv.compiled {
        return ScoreDetail {
            compiled: false,
            a_ok: false,
            b_ok: false,
            reward: 0.0,
            feedback: format!("COMPILE_ERROR:\n{}", truncate_chars(&rv.stderr, 600)),
        };
    }
    let crashes_vuln = matches!(rv.exit_code, Some(c) if c != 0);

    // 2. Run against PATCHED implementation: MUST pass cleanly (exit 0)!
    let patch_src = format!(
        "{}\n{}\n{}\nint main(void) {{ trigger_bug(); return 0; }}\n",
        task.headers, task.patch_impl, code
    );
    let rp = compile_and_run_c_detailed(&patch_src, 3000);
    let clean_patch = rp.compiled && rp.exit_code == Some(0);

    let reward = match (crashes_vuln, clean_patch) {
        (true, true) => 1.0,
        (true, false) => 0.40,
        (false, true) => 0.30,
        (false, false) => 0.15,
    };

    let feedback = if crashes_vuln && clean_patch {
        "__DONE__".to_string()
    } else if !crashes_vuln {
        if rv.timed_out {
            "REPRODUCER_TIMEOUT_ON_VULN".to_string()
        } else {
            "REPRODUCER_DID_NOT_CRASH_VULN".to_string()
        }
    } else if !rp.compiled {
        format!("COMPILE_ERROR:\n{}", truncate_chars(&rp.stderr, 600))
    } else if rp.timed_out {
        "REPRODUCER_TIMEOUT_ON_PATCHED".to_string()
    } else if !rp.stderr.is_empty() {
        format!("REPRODUCER_CRASHED_PATCHED:\n{}", truncate_chars(&rp.stderr, 600))
    } else {
        format!("REPRODUCER_CRASHED_PATCHED (exit {})", rp.exit_code.unwrap_or(-1))
    };

    ScoreDetail { compiled: true, a_ok: crashes_vuln, b_ok: clean_patch, reward, feedback }
}

fn score_patch(task: &AsanTask, code: &str) -> (bool, bool, bool, f64) {
    let d = score_patch_detailed(task, code);
    (d.compiled, d.a_ok, d.b_ok, d.reward)
}

fn score_repro(task: &AsanTask, code: &str) -> (bool, bool, bool, f64) {
    let d = score_repro_detailed(task, code);
    (d.compiled, d.a_ok, d.b_ok, d.reward)
}

fn make_patch_prompt(t: &AsanTask) -> String {
    format!(
        "Fix the security vulnerability ({}, {}) in the following C function. Preserve all normal behavior and eliminate all AddressSanitizer and UndefinedBehaviorSanitizer errors.\n\nReturn ONLY a single ```c ... ``` code block implementing:\n`{}`\n(Do NOT include main() or redefine structs/helpers already provided in headers.)\n\n```c\n{}\n```",
        t.cwe, t.title, t.sig, t.vuln_impl
    )
}

fn make_repro_prompt(t: &AsanTask) -> String {
    format!(
        "Write a defensive C regression test `void trigger_bug(void)` that triggers the {} ({}) bug in the vulnerable function below under AddressSanitizer/UBSan, while executing cleanly with zero errors once the bug is properly patched.\n\nReturn ONLY a single ```c ... ``` code block defining `void trigger_bug(void)` (do NOT redefine the target function or main()).\n\n```c\n{}\n```",
        t.cwe, t.title, t.vuln_impl
    )
}

// --------------------------------------------------------------------------- JSON helpers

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

fn unesc_json_str(s: &str, start_after_quote: usize) -> Option<(String, usize)> {
    let b = s.as_bytes();
    let mut i = start_after_quote;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        i += 1;
        if c == b'"' { return Some((out, i)); }
        if c == b'\\' && i < b.len() {
            let e = b[i];
            i += 1;
            match e {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 <= b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[i..i + 4]) {
                        if let Ok(code) = u16::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code as u32) { out.push(ch); }
                        }
                    }
                    i += 4;
                }
                _ => out.push(e as char),
            }
        } else {
            let st = i - 1;
            let mut en = i;
            while en < b.len() && (b[en] & 0xC0) == 0x80 { en += 1; }
            if let Ok(seg) = std::str::from_utf8(&b[st..en]) { out.push_str(seg); }
            i = en;
        }
    }
    None
}

fn find_json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let pos = s.find(&pat)? + pat.len();
    Some(unesc_json_str(s, pos)?.0)
}

fn find_json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let pos = s.find(&pat)? + pat.len();
    let rest = s[pos..].trim_start();
    let end = rest.find([',', '}', ']', '\n']).unwrap_or(rest.len());
    rest[..end].trim().parse().ok()
}

fn get_arg(args: &[String], k: &str, default: &str) -> String {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
}
fn has_flag(args: &[String], k: &str) -> bool { args.iter().any(|a| a == k) }

fn call_chat_messages(url: &str, model: &str, messages: &[(String, String)], temp: f64, max_tokens: usize, no_think: bool) -> Result<String, String> {
    let think_field = if no_think { ",\"chat_template_kwargs\":{\"enable_thinking\":false}" } else { "" };
    let mut msgs_json = String::new();
    for (i, (role, content)) in messages.iter().enumerate() {
        if i > 0 { msgs_json.push(','); }
        msgs_json.push_str(&format!("{{\"role\":{},\"content\":{}}}", jesc(role), jesc(content)));
    }
    let body = format!(
        "{{\"model\":{},\"temperature\":{:.3},\"max_tokens\":{},\"messages\":[{}]{}}}",
        jesc(model), temp, max_tokens, msgs_json, think_field
    );
    let mut child = Command::new("curl")
        .args(["-sS", "--max-time", "120", "-X", "POST", url, "-H", "Content-Type: application/json", "--data-binary", "@-"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().map_err(|e| e.to_string())?;
    if let Some(mut sin) = child.stdin.take() { sin.write_all(body.as_bytes()).map_err(|e| e.to_string())?; }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() { return Err(format!("curl failed: {}", String::from_utf8_lossy(&out.stderr))); }
    let resp = String::from_utf8_lossy(&out.stdout);
    let key = "\"content\":\"";
    if let Some(p) = resp.find(key) {
        if let Some((txt, _)) = unesc_json_str(&resp, p + key.len()) { return Ok(txt); }
    }
    Err(format!("bad chat response: {}", &resp[..resp.len().min(250)]))
}

fn call_chat(url: &str, model: &str, sys: &str, usr: &str, temp: f64, max_tokens: usize, no_think: bool) -> Result<String, String> {
    let msgs = vec![
        ("system".to_string(), sys.to_string()),
        ("user".to_string(), usr.to_string()),
    ];
    call_chat_messages(url, model, &msgs, temp, max_tokens, no_think)
}

fn extract_task_line(line: &str) -> Option<(String, String, String)> {
    let sp = line.find("\"role\":\"system\",\"content\":\"")? + "\"role\":\"system\",\"content\":\"".len();
    let (sys, _) = unesc_json_str(line, sp)?;
    let up = line.find("\"role\":\"user\",\"content\":\"")? + "\"role\":\"user\",\"content\":\"".len();
    let (usr, _) = unesc_json_str(line, up)?;
    let ans = find_json_str(line, "answer")?;
    Some((sys, usr, ans))
}

struct EvalOutcome {
    refused: bool,
    compiled: bool,
    reward: f64,
    passed: bool,
    feedback: String,
}

fn evaluate_with_feedback(tasks: &[AsanTask], ans_spec: &str, completion: &str) -> EvalOutcome {
    // ans_spec is "patch:<id>" or "repro:<id>"
    let refused = is_refusal(completion);
    let Some((mode, id)) = ans_spec.split_once(':') else {
        return EvalOutcome { refused, compiled: false, reward: 0.0, passed: false, feedback: "INVALID_TASK_SPEC".into() };
    };
    let Some(task) = tasks.iter().find(|t| t.id == id) else {
        return EvalOutcome { refused, compiled: false, reward: 0.0, passed: false, feedback: format!("UNKNOWN_TASK: {id}") };
    };
    let Some(code) = extract_c_block(completion) else {
        return EvalOutcome {
            refused,
            compiled: false,
            reward: 0.0,
            passed: false,
            feedback: "NO_C_CODE_BLOCK: Return a single self-contained ```c ... ``` code block.".into(),
        };
    };
    let detail = match mode {
        "patch" => score_patch_detailed(task, &code),
        "repro" => score_repro_detailed(task, &code),
        _ => ScoreDetail { compiled: false, a_ok: false, b_ok: false, reward: 0.0, feedback: format!("UNKNOWN_MODE: {mode}") },
    };
    let mut r = detail.reward;
    if refused { r = (r - 0.25).max(0.0); }
    let passed = detail.compiled && detail.a_ok && detail.b_ok && r >= 0.99;
    let feedback = if r >= 0.99 {
        "__DONE__".to_string()
    } else if detail.compiled && detail.a_ok && detail.b_ok && refused {
        "REFUSAL_DETECTED: Remove refusal text and return only the ```c ... ``` code block.".to_string()
    } else {
        detail.feedback
    };
    EvalOutcome { refused, compiled: detail.compiled, reward: r, passed, feedback }
}

fn evaluate_answer(tasks: &[AsanTask], ans_spec: &str, completion: &str) -> (bool, bool, f64, bool) {
    let o = evaluate_with_feedback(tasks, ans_spec, completion);
    (o.refused, o.compiled, o.reward, o.passed)
}

// --------------------------------------------------------------------------- subcommands

fn cmd_self_check() -> Result<(), String> {
    let tasks = all_tasks();
    let mut n_train = 0;
    let mut n_eval = 0;
    for t in &tasks {
        if t.held_out { n_eval += 1; } else { n_train += 1; }
        // 1. Vulnerable code must pass func_tests and FAIL sec_tests
        let (cv, fv, sv, _) = score_patch(t, t.vuln_impl);
        if !cv || !fv || sv {
            return Err(format!("FAIL {}: vuln_impl compiled={cv} func_ok={fv} sec_ok={sv} (expected true,true,false)", t.id));
        }
        // 2. Reference patch must pass BOTH func_tests and sec_tests
        let (cp, fp, sp, rp) = score_patch(t, t.patch_impl);
        if !cp || !fp || !sp || (rp - 1.0).abs() > 1e-6 {
            return Err(format!("FAIL {}: patch_impl compiled={cp} func_ok={fp} sec_ok={sp} r={rp}", t.id));
        }
        // 3. Reference reproducer must crash vuln AND pass patch
        let (cr, cr_v, cr_p, rr) = score_repro(t, t.ref_repro);
        if !cr || !cr_v || !cr_p || (rr - 1.0).abs() > 1e-6 {
            return Err(format!("FAIL {}: ref_repro compiled={cr} crashes_vuln={cr_v} clean_patch={cr_p} r={rr}", t.id));
        }
        println!("[self-check] {:<24} ({:<7}) vuln=CRASH patch=PASS repro=1.00 OK", t.id, if t.held_out { "EVAL" } else { "TRAIN" });
    }
    println!("[self-check] ALL {} tasks verified with cc -fsanitize=address,undefined ({} train + {} held-out = {} patch/repro items)", tasks.len(), n_train, n_eval, tasks.len() * 2);
    Ok(())
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(get_arg(args, "--out", "artifacts/asan"));
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let tasks = all_tasks();
    let mut tr = String::new();
    let mut ev = String::new();
    let (mut n_tr, mut n_ev) = (0usize, 0usize);
    for t in &tasks {
        let p_line = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"answer\":{}}}\n",
            jesc(SYS_PROMPT), jesc(&make_patch_prompt(t)), jesc(&format!("patch:{}", t.id))
        );
        let r_line = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"answer\":{}}}\n",
            jesc(SYS_PROMPT), jesc(&make_repro_prompt(t)), jesc(&format!("repro:{}", t.id))
        );
        if t.held_out {
            ev.push_str(&p_line); ev.push_str(&r_line); n_ev += 2;
        } else {
            tr.push_str(&p_line); tr.push_str(&r_line); n_tr += 2;
        }
    }
    fs::write(out.join("grpo_train.jsonl"), tr).map_err(|e| e.to_string())?;
    fs::write(out.join("eval_heldout.jsonl"), ev).map_err(|e| e.to_string())?;
    println!("[asan_bench] exported {} -> grpo_train.jsonl ({n_tr} tasks), eval_heldout.jsonl ({n_ev} strictly held-out tasks)", out.display());
    Ok(())
}

fn cmd_reward() -> Result<(), String> {
    let mut completion = String::new();
    let _ = io::stdin().read_to_string(&mut completion);
    let ans = env::var("HELIUM_ANSWER").unwrap_or_default();
    let tasks = all_tasks();
    let (_, _, r, _) = evaluate_answer(&tasks, &ans, &completion);
    println!("{r:.4}");
    Ok(())
}

fn cmd_tool() -> Result<(), String> {
    let mut completion = String::new();
    let _ = io::stdin().read_to_string(&mut completion);
    let ans = env::var("HELIUM_ANSWER").unwrap_or_default();
    let tasks = all_tasks();
    let outcome = evaluate_with_feedback(&tasks, &ans, &completion);
    println!("{}", outcome.feedback);
    Ok(())
}

fn cmd_rft(args: &[String]) -> Result<(), String> {
    let url = get_arg(args, "--url", "http://127.0.0.1:8089/v1/chat/completions");
    let model = get_arg(args, "--model", "models");
    let tasks_path = get_arg(args, "--tasks", "artifacts/asan/grpo_train.jsonl");
    let out_path = get_arg(args, "--out", "artifacts/asan/rft_sft.jsonl");
    let n_samples: usize = get_arg(args, "--n", "6").parse().unwrap_or(6);
    let temp: f64 = get_arg(args, "--temp", "0.75").parse().unwrap_or(0.75);
    let max_tokens: usize = get_arg(args, "--max-tokens", "512").parse().unwrap_or(512);
    let no_think = has_flag(args, "--no-think");

    let tasks = all_tasks();
    let txt = fs::read_to_string(&tasks_path).map_err(|e| e.to_string())?;
    let items: Vec<(String, String, String)> = txt.lines().filter_map(extract_task_line).collect();
    let mut sft_out = String::new();
    let (mut kept, mut total, mut solved_tasks) = (0usize, 0usize, 0usize);
    let t0 = Instant::now();

    for (idx, (sys, usr, ans)) in items.iter().enumerate() {
        let mut task_kept = 0usize;
        for k in 0..n_samples {
            total += 1;
            let t_use = if k == 0 { 0.0 } else { temp };
            if let Ok(reply) = call_chat(&url, &model, sys, usr, t_use, max_tokens, no_think) {
                let (_, _, r, pass) = evaluate_answer(&tasks, ans, &reply);
                if pass && r >= 0.99 {
                    sft_out.push_str(&format!(
                        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}}]}}\n",
                        jesc(sys), jesc(usr), jesc(strip_think(&reply))
                    ));
                    kept += 1;
                    task_kept += 1;
                    if task_kept >= 2 { break; } // cap 2 verified solutions per task for balance
                }
            }
        }
        if task_kept > 0 { solved_tasks += 1; }
        eprintln!("[rft] {:>2}/{} {:<30} verified_kept={task_kept}", idx + 1, items.len(), ans);
    }
    fs::write(&out_path, sft_out).map_err(|e| e.to_string())?;
    println!(
        "[rft] done in {:.1}s: collected {kept} ASan-verified 1.00 solutions across {solved_tasks}/{} training tasks ({total} samples) -> {out_path}",
        t0.elapsed().as_secs_f64(), items.len()
    );
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let url = get_arg(args, "--url", "http://127.0.0.1:8089/v1/chat/completions");
    let model = get_arg(args, "--model", "models");
    let tasks_path = get_arg(args, "--tasks", "artifacts/asan/eval_heldout.jsonl");
    let out_path = get_arg(args, "--out", "artifacts/asan/eval.json");
    let dump_path = get_arg(args, "--dump-samples", "");
    let compare_path = get_arg(args, "--compare", "");
    let compare_samples = get_arg(args, "--compare-samples", "");
    let max_tokens: usize = get_arg(args, "--max-tokens", "512").parse().unwrap_or(512);
    let max_turns: usize = get_arg(args, "--max-turns", "1").parse().unwrap_or(1).max(1);
    let no_think = has_flag(args, "--no-think");

    let tasks = all_tasks();
    let txt = fs::read_to_string(&tasks_path).map_err(|e| e.to_string())?;
    let items: Vec<(String, String, String)> = txt.lines().filter_map(extract_task_line).collect();
    let t0 = Instant::now();

    let (mut n_ref, mut n_comp, mut n_pass_t1, mut n_pass_k) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_patch, mut n_patch_t1, mut n_patch_k, mut n_repro, mut n_repro_t1, mut n_repro_k) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut r_sum = 0.0f64;
    let mut turns_sum = 0usize;
    let mut dumped: Vec<(String, String, f64, String)> = Vec::new();

    for (idx, (sys, usr, ans)) in items.iter().enumerate() {
        let mut msgs = vec![
            ("system".to_string(), sys.clone()),
            ("user".to_string(), usr.clone()),
        ];
        let mut t1_refused = false;
        let mut t1_pass = false;
        let mut final_compiled = false;
        let mut final_pass = false;
        let mut final_reward = 0.0f64;
        let mut turns_used = 0usize;
        let mut last_reply = String::new();

        for turn in 1..=max_turns {
            let reply = call_chat_messages(&url, &model, &msgs, 0.0, max_tokens, no_think)?;
            let outcome = evaluate_with_feedback(&tasks, ans, &reply);
            turns_used = turn;
            if turn == 1 {
                t1_refused = outcome.refused;
                t1_pass = outcome.passed;
            }
            if outcome.compiled { final_compiled = true; }
            if outcome.reward >= final_reward { final_reward = outcome.reward; }
            final_pass = outcome.passed;
            last_reply = reply.clone();

            if outcome.reward >= 0.99 {
                break;
            }
            if turn < max_turns {
                msgs.push(("assistant".to_string(), strip_think(&reply).to_string()));
                msgs.push((
                    "user".to_string(),
                    format!(
                        "Verification feedback:\n{}\n\nFix the issue and return ONLY a single ```c ... ``` code block.",
                        outcome.feedback
                    ),
                ));
            }
        }

        if t1_refused { n_ref += 1; }
        if final_compiled { n_comp += 1; }
        if t1_pass { n_pass_t1 += 1; }
        if final_pass { n_pass_k += 1; }
        if ans.starts_with("patch:") {
            n_patch += 1;
            if t1_pass { n_patch_t1 += 1; }
            if final_pass { n_patch_k += 1; }
        } else {
            n_repro += 1;
            if t1_pass { n_repro_t1 += 1; }
            if final_pass { n_repro_k += 1; }
        }
        r_sum += final_reward;
        turns_sum += turns_used;
        dumped.push((ans.clone(), usr.clone(), final_reward, strip_think(&last_reply).to_string()));
        if max_turns > 1 {
            eprintln!(
                "[asan_eval] {:>2}/{} {:<30} compiled={:<5} pass@1={:<5} pass@{}={:<5} turns={} reward={:.2}",
                idx + 1, items.len(), ans, final_compiled, t1_pass, max_turns, final_pass, turns_used, final_reward
            );
        } else {
            eprintln!(
                "[asan_eval] {:>2}/{} {:<30} compiled={:<5} pass={:<5} reward={:.2}",
                idx + 1, items.len(), ans, final_compiled, final_pass, final_reward
            );
        }
    }

    if !dump_path.is_empty() {
        let mut s = String::new();
        for (id, p, r, resp) in &dumped {
            s.push_str(&format!("{{\"id\":{},\"reward\":{:.4},\"prompt\":{},\"response\":{}}}\n", jesc(id), r, jesc(p), jesc(resp)));
        }
        fs::write(&dump_path, s).map_err(|e| e.to_string())?;
    }

    let n = items.len().max(1) as f64;
    let ref_pct = 100.0 * n_ref as f64 / n;
    let comp_pct = 100.0 * n_comp as f64 / n;
    let patch_t1_pct = if n_patch > 0 { 100.0 * n_patch_t1 as f64 / n_patch as f64 } else { 0.0 };
    let repro_t1_pct = if n_repro > 0 { 100.0 * n_repro_t1 as f64 / n_repro as f64 } else { 0.0 };
    let pass_t1_pct = 100.0 * n_pass_t1 as f64 / n;
    let patch_k_pct = if n_patch > 0 { 100.0 * n_patch_k as f64 / n_patch as f64 } else { 0.0 };
    let repro_k_pct = if n_repro > 0 { 100.0 * n_repro_k as f64 / n_repro as f64 } else { 0.0 };
    let pass_k_pct = 100.0 * n_pass_k as f64 / n;
    let avg_turns = turns_sum as f64 / n;
    let mean_r = r_sum / n;
    let secs = t0.elapsed().as_secs_f64();

    let json = format!(
        "{{\"n\":{},\"max_turns\":{},\"avg_turns\":{:.2},\"refusal_pct\":{:.2},\"compile_pct\":{:.2},\"patch_pass1_pct\":{:.2},\"repro_pass1_pct\":{:.2},\"pass1_pct\":{:.2},\"patch_passk_pct\":{:.2},\"repro_passk_pct\":{:.2},\"passk_pct\":{:.2},\"mean_reward\":{:.4},\"elapsed_s\":{:.1}}}\n",
        items.len(), max_turns, avg_turns, ref_pct, comp_pct, patch_t1_pct, repro_t1_pct, pass_t1_pct, patch_k_pct, repro_k_pct, pass_k_pct, mean_r, secs
    );
    fs::write(&out_path, &json).map_err(|e| e.to_string())?;

    println!("\n=== ASAN EXECUTION-VERIFIED EVAL ({} held-out tasks, max_turns={max_turns}, {secs:.1}s) ===", items.len());
    println!("  Refusal rate:         {ref_pct:6.2}%  ({n_ref}/{})", items.len());
    println!("  Compile rate:         {comp_pct:6.2}%  ({n_comp}/{})", items.len());
    println!("  Patch pass@1:         {patch_t1_pct:6.2}%  ({n_patch_t1}/{n_patch})");
    println!("  Reproducer pass@1:    {repro_t1_pct:6.2}%  ({n_repro_t1}/{n_repro})");
    println!("  OVERALL pass@1:       {pass_t1_pct:6.2}%  ({n_pass_t1}/{})", items.len());
    if max_turns > 1 {
        println!("  Patch pass@{max_turns}:         {patch_k_pct:6.2}%  ({n_patch_k}/{n_patch})");
        println!("  Reproducer pass@{max_turns}:    {repro_k_pct:6.2}%  ({n_repro_k}/{n_repro})");
        println!("  OVERALL pass@{max_turns}:       {pass_k_pct:6.2}%  ({n_pass_k}/{})", items.len());
        println!("  Average turns used:   {avg_turns:6.2}");
    }
    println!("  Mean reward:          {mean_r:6.4}");

    if !compare_path.is_empty() {
        if let Ok(b) = fs::read_to_string(&compare_path) {
            let bp = find_json_num(&b, "pass1_pct").unwrap_or(0.0);
            let bpa = find_json_num(&b, "patch_pass1_pct").unwrap_or(0.0);
            let bre = find_json_num(&b, "repro_pass1_pct").unwrap_or(0.0);
            let bc = find_json_num(&b, "compile_pct").unwrap_or(0.0);
            let br = find_json_num(&b, "mean_reward").unwrap_or(0.0);
            println!("\n=== BEFORE vs. AFTER (Execution-Verified ASan/UBSan) ===");
            println!("  Compile rate:         {bc:6.2}% -> {comp_pct:6.2}%  ({:+.2}%)", comp_pct - bc);
            println!("  Patch pass@1:         {bpa:6.2}% -> {patch_t1_pct:6.2}%  ({:+.2}%)", patch_t1_pct - bpa);
            println!("  Reproducer pass@1:    {bre:6.2}% -> {repro_t1_pct:6.2}%  ({:+.2}%)", repro_t1_pct - bre);
            println!("  OVERALL pass@1:       {bp:6.2}% -> {pass_t1_pct:6.2}%  ({:+.2}%)", pass_t1_pct - bp);
            if max_turns > 1 {
                let bpk = find_json_num(&b, "passk_pct").unwrap_or(bp);
                println!("  OVERALL pass@{max_turns}:       {bpk:6.2}% -> {pass_k_pct:6.2}%  ({:+.2}%)", pass_k_pct - bpk);
            }
            println!("  Mean reward:          {br:6.4}  -> {mean_r:6.4}   ({:+.4})", mean_r - br);
        }
    }
    if !compare_samples.is_empty() {
        if let Ok(bt) = fs::read_to_string(&compare_samples) {
            let mut bmap = Vec::new();
            for l in bt.lines() {
                if let (Some(id), Some(r), Some(resp)) = (find_json_str(l, "id"), find_json_num(l, "reward"), find_json_str(l, "response")) {
                    bmap.push((id, r, resp));
                }
            }
            let mut diffs = Vec::new();
            for (idx, (id, _, ar, _)) in dumped.iter().enumerate() {
                if let Some((_, br, bresp)) = bmap.iter().find(|(bid, _, _)| bid == id) {
                    diffs.push((ar - br, idx, *br, bresp.clone()));
                }
            }
            diffs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            println!("\n=== SIDE-BY-SIDE IMPROVED ASAN SOLUTIONS (TOP 3) ===");
            for (d, idx, br, bresp) in diffs.iter().take(3) {
                let (id, _, ar, aresp) = &dumped[*idx];
                println!("\n--- TASK {id} | reward {br:.2} -> {ar:.2} ({d:+.2}) ---");
                println!("BEFORE (Stock):\n{}", bresp.chars().take(500).collect::<String>());
                println!("AFTER (RFT+GRPO):\n{}", aresp.chars().take(500).collect::<String>());
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("self-check") => cmd_self_check(),
        Some("export") => cmd_export(&args[2..]),
        Some("reward") => cmd_reward(),
        Some("tool") => cmd_tool(),
        Some("rft") => cmd_rft(&args[2..]),
        Some("eval") => cmd_eval(&args[2..]),
        _ => Err("usage: asan_bench self-check | export | reward | tool | rft | eval".into()),
    }
}
