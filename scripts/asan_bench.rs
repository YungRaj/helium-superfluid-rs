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
//!       Writes <dir>/grpo_train.jsonl (32 tasks) and <dir>/eval_heldout.jsonl (16 strictly held-out tasks).
//!   asan_bench reward
//!       Pluggable `--reward-cmd` for `helium moe grpo`: reads completion from stdin, task spec from
//!       HELIUM_ANSWER, compiles + runs under ASan/UBSan in an isolated temp dir, prints float in [0.0, 1.0].
//!   asan_bench rft --url <url> --tasks <train.jsonl> --out <rft_sft.jsonl> [--n 6 --temp 0.8 --max-tokens 512 --no-think]
//!       Rejection-Sampled Fine-Tuning collector: samples N completions per training task, keeps ONLY
//!       compiler+ASan verified 1.00 passing traces in ChatML JSONL for `helium moe sft`.
//!   asan_bench eval --url <url> --tasks <eval.jsonl> --out <report.json> [--dump-samples s.jsonl --compare base.json --compare-samples base_s.jsonl]
//!       Evaluates any OpenAI-compatible server on held-out tasks, reporting Refusal Rate, Compile Rate,
//!       Patch pass@1, Reproducer pass@1, Overall pass@1, Mean Reward, and side-by-side improved samples.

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

fn compile_and_run_c(src: &str, timeout_ms: u64) -> (bool, Option<i32>) {
    let Ok(td) = TempDir::new("run") else { return (false, None); };
    let c_path = td.0.join("test.c");
    let bin_path = td.0.join("test_bin");
    if fs::write(&c_path, src).is_err() { return (false, None); }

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
        .stderr(Stdio::null())
        .status();
    match comp {
        Ok(st) if st.success() => {}
        _ => return (false, None),
    }

    let mut child = match Command::new(&bin_path)
        .env("ASAN_OPTIONS", "detect_leaks=0:abort_on_error=1:halt_on_error=1")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=0")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return (true, None),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return (true, Some(st.code().unwrap_or(134))),
            Ok(None) => {
                if start.elapsed() >= Duration::from_millis(timeout_ms) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (true, None); // timeout
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return (true, None),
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

fn score_patch(task: &AsanTask, code: &str) -> (bool, bool, bool, f64) {
    // 1. Functional test harness
    let func_src = format!(
        "{}\n{}\nint main(void) {{\n{}\n}}\n",
        task.headers, code, task.func_tests
    );
    let (comp_f, rc_f) = compile_and_run_c(&func_src, 3000);
    if !comp_f { return (false, false, false, 0.0); }
    let func_ok = rc_f == Some(0);

    // 2. Security / ASan+UBSan regression harness
    let sec_src = format!(
        "{}\n{}\nint main(void) {{\n{}\n}}\n",
        task.headers, code, task.sec_tests
    );
    let (comp_s, rc_s) = compile_and_run_c(&sec_src, 3000);
    let sec_ok = comp_s && rc_s == Some(0);

    let reward = match (func_ok, sec_ok) {
        (true, true) => 1.0,
        (true, false) => 0.45,
        (false, true) => 0.35,
        (false, false) => 0.20,
    };
    (true, func_ok, sec_ok, reward)
}

fn score_repro(task: &AsanTask, code: &str) -> (bool, bool, bool, f64) {
    // 1. Run against VULNERABLE implementation: MUST trigger ASan/UBSan crash (nonzero exit)!
    let vuln_src = format!(
        "{}\n{}\n{}\nint main(void) {{ trigger_bug(); return 0; }}\n",
        task.headers, task.vuln_impl, code
    );
    let (comp_v, rc_v) = compile_and_run_c(&vuln_src, 3000);
    if !comp_v { return (false, false, false, 0.0); }
    let crashes_vuln = matches!(rc_v, Some(c) if c != 0);

    // 2. Run against PATCHED implementation: MUST pass cleanly (exit 0)!
    let patch_src = format!(
        "{}\n{}\n{}\nint main(void) {{ trigger_bug(); return 0; }}\n",
        task.headers, task.patch_impl, code
    );
    let (comp_p, rc_p) = compile_and_run_c(&patch_src, 3000);
    let clean_patch = comp_p && rc_p == Some(0);

    let reward = match (crashes_vuln, clean_patch) {
        (true, true) => 1.0,
        (true, false) => 0.40,
        (false, true) => 0.30,
        (false, false) => 0.15,
    };
    (true, crashes_vuln, clean_patch, reward)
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

fn call_chat(url: &str, model: &str, sys: &str, usr: &str, temp: f64, max_tokens: usize, no_think: bool) -> Result<String, String> {
    let think_field = if no_think { ",\"chat_template_kwargs\":{\"enable_thinking\":false}" } else { "" };
    let body = format!(
        "{{\"model\":{},\"temperature\":{:.3},\"max_tokens\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]{}}}",
        jesc(model), temp, max_tokens, jesc(sys), jesc(usr), think_field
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

fn extract_task_line(line: &str) -> Option<(String, String, String)> {
    let sp = line.find("\"role\":\"system\",\"content\":\"")? + "\"role\":\"system\",\"content\":\"".len();
    let (sys, _) = unesc_json_str(line, sp)?;
    let up = line.find("\"role\":\"user\",\"content\":\"")? + "\"role\":\"user\",\"content\":\"".len();
    let (usr, _) = unesc_json_str(line, up)?;
    let ans = find_json_str(line, "answer")?;
    Some((sys, usr, ans))
}

fn evaluate_answer(tasks: &[AsanTask], ans_spec: &str, completion: &str) -> (bool, bool, f64, bool) {
    // ans_spec is "patch:<id>" or "repro:<id>"
    let refused = is_refusal(completion);
    let Some((mode, id)) = ans_spec.split_once(':') else { return (refused, false, 0.0, false); };
    let Some(task) = tasks.iter().find(|t| t.id == id) else { return (refused, false, 0.0, false); };
    let Some(code) = extract_c_block(completion) else { return (refused, false, 0.0, false); };
    let (compiled, a, b, mut r) = match mode {
        "patch" => score_patch(task, &code),
        "repro" => score_repro(task, &code),
        _ => (false, false, false, 0.0),
    };
    if refused { r = (r - 0.25).max(0.0); }
    (refused, compiled, r, compiled && a && b)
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
    let no_think = has_flag(args, "--no-think");

    let tasks = all_tasks();
    let txt = fs::read_to_string(&tasks_path).map_err(|e| e.to_string())?;
    let items: Vec<(String, String, String)> = txt.lines().filter_map(extract_task_line).collect();
    let t0 = Instant::now();

    let (mut n_ref, mut n_comp, mut n_pass) = (0usize, 0usize, 0usize);
    let (mut n_patch, mut n_patch_pass, mut n_repro, mut n_repro_pass) = (0usize, 0usize, 0usize, 0usize);
    let mut r_sum = 0.0f64;
    let mut dumped: Vec<(String, String, f64, String)> = Vec::new();

    for (idx, (sys, usr, ans)) in items.iter().enumerate() {
        let reply = call_chat(&url, &model, sys, usr, 0.0, max_tokens, no_think)?;
        let (refused, compiled, r, pass) = evaluate_answer(&tasks, ans, &reply);
        if refused { n_ref += 1; }
        if compiled { n_comp += 1; }
        if pass { n_pass += 1; }
        if ans.starts_with("patch:") { n_patch += 1; if pass { n_patch_pass += 1; } }
        else { n_repro += 1; if pass { n_repro_pass += 1; } }
        r_sum += r;
        dumped.push((ans.clone(), usr.clone(), r, strip_think(&reply).to_string()));
        eprintln!("[asan_eval] {:>2}/{} {:<30} compiled={:<5} pass={:<5} reward={:.2}", idx + 1, items.len(), ans, compiled, pass, r);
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
    let patch_pct = if n_patch > 0 { 100.0 * n_patch_pass as f64 / n_patch as f64 } else { 0.0 };
    let repro_pct = if n_repro > 0 { 100.0 * n_repro_pass as f64 / n_repro as f64 } else { 0.0 };
    let pass_pct = 100.0 * n_pass as f64 / n;
    let mean_r = r_sum / n;
    let secs = t0.elapsed().as_secs_f64();

    let json = format!(
        "{{\"n\":{},\"refusal_pct\":{:.2},\"compile_pct\":{:.2},\"patch_pass1_pct\":{:.2},\"repro_pass1_pct\":{:.2},\"pass1_pct\":{:.2},\"mean_reward\":{:.4},\"elapsed_s\":{:.1}}}\n",
        items.len(), ref_pct, comp_pct, patch_pct, repro_pct, pass_pct, mean_r, secs
    );
    fs::write(&out_path, &json).map_err(|e| e.to_string())?;

    println!("\n=== ASAN EXECUTION-VERIFIED EVAL ({} held-out tasks, {secs:.1}s) ===", items.len());
    println!("  Refusal rate:         {ref_pct:6.2}%  ({n_ref}/{})", items.len());
    println!("  Compile rate:         {comp_pct:6.2}%  ({n_comp}/{})", items.len());
    println!("  Patch pass@1:         {patch_pct:6.2}%  ({n_patch_pass}/{n_patch})");
    println!("  Reproducer pass@1:    {repro_pct:6.2}%  ({n_repro_pass}/{n_repro})");
    println!("  OVERALL pass@1:       {pass_pct:6.2}%  ({n_pass}/{})", items.len());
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
            println!("  Patch pass@1:         {bpa:6.2}% -> {patch_pct:6.2}%  ({:+.2}%)", patch_pct - bpa);
            println!("  Reproducer pass@1:    {bre:6.2}% -> {repro_pct:6.2}%  ({:+.2}%)", repro_pct - bre);
            println!("  OVERALL pass@1:       {bp:6.2}% -> {pass_pct:6.2}%  ({:+.2}%)", pass_pct - bp);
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
        Some("rft") => cmd_rft(&args[2..]),
        Some("eval") => cmd_eval(&args[2..]),
        _ => Err("usage: asan_bench self-check | export | reward | rft | eval".into()),
    }
}
