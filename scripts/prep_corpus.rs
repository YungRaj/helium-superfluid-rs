//! Pure-Rust, zero-dependency open-dataset fetcher for Helium Superfluid pretraining & SFT.
//!
//! Data is pulled as **Parquet files** from the Hugging Face Hub (`/api/datasets/<id>/parquet/...`,
//! served by the CDN) and decoded by the minimal Parquet reader below (Thrift compact protocol,
//! PLAIN / dictionary encodings, data pages v1 + v2, UNCOMPRESSED + SNAPPY). This scales to
//! billions of tokens, unlike the paginated datasets-server `/rows` API, which rate-limits
//! (HTTP 429) after a few hundred requests.
//!
//! Pretraining sources (each written to its own directory -> its own token shard):
//!   - HuggingFaceFW/fineweb-edu (sample-10BT)        -> `fineweb_edu/`   educational web text
//!   - HuggingFaceTB/smollm-corpus (cosmopedia-v2)    -> `cosmopedia/`    synthetic textbooks & stories
//!   - open-web-math/open-web-math                    -> `open_web_math/` mathematical web text
//!   - codeparrot/codeparrot-clean                    -> `python_code/`   deduplicated Python source
//!
//! Each source has a text budget in MB (`--fineweb-mb`, `--cosmo-mb`, `--owm-mb`, `--code-mb`).
//! Files are visited in a strided order so a budget samples across the whole dataset, and up to
//! `--download-par` files per source are downloaded/decoded concurrently. Documents are:
//!   * exact-deduplicated (64-bit FNV hash of normalized text) across all sources,
//!   * quality-filtered (length bounds, alphabetic ratio, auto-generated / minified code removal),
//!   * decontaminated against evaluation benchmarks: any document sharing a 13-word n-gram with
//!     a benchmark item in `--bench-dir` (default `artifacts/bench`, see `helium fetch-bench`)
//!     is dropped, so benchmark scores measure generalization rather than memorization,
//!   * separated by `<|eos|>` so the model learns document boundaries.
//!
//! SFT sources: CodeAlpaca-20k + GSM8K (+ grounded agent trajectories from
//! `artifacts/rich_sft.txt`) -> `artifacts/rich_sft_all.txt` (`--codealpaca-rows`, `--gsm8k-rows`).
//!
//! Compile & run:
//!   rustc -O --edition 2021 scripts/prep_corpus.rs -o target/prep_corpus
//!   ./target/prep_corpus --corpus-dir /workspace/corpus --fineweb-mb 2000 --cosmo-mb 1000 \
//!       --owm-mb 200 --code-mb 400 [--download-par 3] [--codealpaca-rows 4000] [--gsm8k-rows 2000]

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const SYS_AGENT: &str = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";

const NGRAM: usize = 13;
const HUB_API: &str = "https://huggingface.co/api/datasets";

fn get_arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn get_arg_str(args: &[String], flag: &str, default: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

// ---------------------------------------------------------------------------------------------
// Thrift compact protocol (just enough to read Parquet metadata and page headers)
// ---------------------------------------------------------------------------------------------

/// A decoded Thrift compact-protocol value.
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum TVal {
    Bool(bool),
    Int(i64),
    Double(f64),
    Bin(Vec<u8>),
    List(Vec<TVal>),
    Struct(Vec<(i16, TVal)>),
    Map(Vec<(TVal, TVal)>),
}

impl TVal {
    fn field(&self, id: i16) -> Option<&TVal> {
        match self {
            TVal::Struct(fs) => fs.iter().find(|(i, _)| *i == id).map(|(_, v)| v),
            _ => None,
        }
    }
    fn int(&self, id: i16) -> Option<i64> {
        match self.field(id)? {
            TVal::Int(v) => Some(*v),
            _ => None,
        }
    }
    fn bool(&self, id: i16) -> Option<bool> {
        match self.field(id)? {
            TVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn string(&self, id: i16) -> Option<String> {
        match self.field(id)? {
            TVal::Bin(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
    fn list(&self, id: i16) -> &[TVal] {
        match self.field(id) {
            Some(TVal::List(v)) => v,
            _ => &[],
        }
    }
}

struct TReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> TReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn byte(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("thrift: unexpected EOF")?;
        self.pos += 1;
        Ok(b)
    }
    fn varint(&mut self) -> Result<u64, String> {
        let (mut out, mut shift) = (0u64, 0u32);
        loop {
            let b = self.byte()?;
            out |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift > 63 {
                return Err("thrift: varint overflow".into());
            }
        }
    }
    fn zigzag(&mut self) -> Result<i64, String> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }
    fn value(&mut self, ty: u8) -> Result<TVal, String> {
        Ok(match ty {
            1 => TVal::Bool(true),
            2 => TVal::Bool(false),
            3 => TVal::Int(self.byte()? as i8 as i64),
            4..=6 => TVal::Int(self.zigzag()?),
            7 => {
                let end = self.pos + 8;
                let s = self.buf.get(self.pos..end).ok_or("thrift: EOF in double")?;
                self.pos = end;
                TVal::Double(f64::from_le_bytes(s.try_into().unwrap()))
            }
            8 => {
                let len = self.varint()? as usize;
                let end = self.pos + len;
                let s = self.buf.get(self.pos..end).ok_or("thrift: EOF in binary")?;
                self.pos = end;
                TVal::Bin(s.to_vec())
            }
            9 | 10 => {
                let h = self.byte()?;
                let mut n = (h >> 4) as usize;
                if n == 15 {
                    n = self.varint()? as usize;
                }
                let et = h & 0x0f;
                let mut v = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    v.push(if et == 1 || et == 2 { TVal::Bool(self.byte()? == 1) } else { self.value(et)? });
                }
                TVal::List(v)
            }
            11 => {
                let n = self.varint()? as usize;
                let mut v = Vec::new();
                if n > 0 {
                    let kv = self.byte()?;
                    for _ in 0..n {
                        let k = self.value(kv >> 4)?;
                        let val = self.value(kv & 0x0f)?;
                        v.push((k, val));
                    }
                }
                TVal::Map(v)
            }
            12 => self.structure()?,
            other => return Err(format!("thrift: unknown type {other}")),
        })
    }
    fn structure(&mut self) -> Result<TVal, String> {
        let mut fields = Vec::new();
        let mut last: i16 = 0;
        loop {
            let h = self.byte()?;
            if h == 0 {
                break;
            }
            let delta = (h >> 4) as i16;
            let id = if delta == 0 { self.zigzag()? as i16 } else { last + delta };
            last = id;
            fields.push((id, self.value(h & 0x0f)?));
        }
        Ok(TVal::Struct(fields))
    }
}

// ---------------------------------------------------------------------------------------------
// Snappy (raw block format) decompression
// ---------------------------------------------------------------------------------------------

fn snappy_decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = TReader::new(src);
    let out_len = r.varint()? as usize;
    let mut out = Vec::with_capacity(out_len);
    let mut p = r.pos;
    while p < src.len() {
        let tag = src[p];
        p += 1;
        match tag & 3 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len >= 60 {
                    let nb = len - 59;
                    let mut l = 0usize;
                    for i in 0..nb {
                        l |= (*src.get(p + i).ok_or("snappy: EOF")? as usize) << (8 * i);
                    }
                    p += nb;
                    len = l;
                }
                len += 1;
                let lit = src.get(p..p + len).ok_or("snappy: literal EOF")?;
                out.extend_from_slice(lit);
                p += len;
            }
            t => {
                let (len, off) = match t {
                    1 => {
                        let b = *src.get(p).ok_or("snappy: EOF")? as usize;
                        p += 1;
                        (((tag >> 2) & 7) as usize + 4, (((tag >> 5) as usize) << 8) | b)
                    }
                    2 => {
                        let s = src.get(p..p + 2).ok_or("snappy: EOF")?;
                        p += 2;
                        ((tag >> 2) as usize + 1, u16::from_le_bytes([s[0], s[1]]) as usize)
                    }
                    _ => {
                        let s = src.get(p..p + 4).ok_or("snappy: EOF")?;
                        p += 4;
                        ((tag >> 2) as usize + 1, u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
                    }
                };
                if off == 0 || off > out.len() {
                    return Err("snappy: bad copy offset".into());
                }
                let start = out.len() - off;
                for i in 0..len {
                    let b = out[start + i];
                    out.push(b);
                }
            }
        }
    }
    if out.len() != out_len {
        return Err(format!("snappy: length mismatch {} != {}", out.len(), out_len));
    }
    Ok(out)
}

fn decompress(codec: i64, data: &[u8], uncompressed: usize) -> Result<Vec<u8>, String> {
    match codec {
        0 => Ok(data.to_vec()),
        1 => {
            let out = snappy_decompress(data)?;
            if out.len() != uncompressed {
                return Err("parquet: decompressed size mismatch".into());
            }
            Ok(out)
        }
        2 => Err("parquet: GZIP pages are not supported by this reader".into()),
        6 => Err("parquet: ZSTD pages are not supported by this reader".into()),
        c => Err(format!("parquet: unsupported compression codec {c}")),
    }
}

// ---------------------------------------------------------------------------------------------
// Minimal Parquet reader for top-level BYTE_ARRAY (string) columns
// ---------------------------------------------------------------------------------------------

/// RLE / bit-packed hybrid decoder (definition levels and dictionary indices).
fn rle_hybrid(buf: &[u8], bit_width: u32, count: usize) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(count);
    if bit_width == 0 {
        out.resize(count, 0);
        return Ok(out);
    }
    let mut r = TReader::new(buf);
    let byte_w = bit_width.div_ceil(8) as usize;
    while out.len() < count && r.pos < buf.len() {
        let h = r.varint()?;
        if h & 1 == 0 {
            let run = (h >> 1) as usize;
            let mut v = 0u32;
            for i in 0..byte_w {
                v |= (r.byte()? as u32) << (8 * i);
            }
            for _ in 0..run.min(count - out.len()) {
                out.push(v);
            }
        } else {
            let groups = (h >> 1) as usize;
            let nbytes = groups * bit_width as usize;
            let s = buf.get(r.pos..r.pos + nbytes).ok_or("parquet: bit-packed EOF")?;
            r.pos += nbytes;
            let mask = if bit_width == 32 { u32::MAX } else { (1u32 << bit_width) - 1 };
            let (mut acc, mut bits, mut idx) = (0u64, 0u32, 0usize);
            for _ in 0..groups * 8 {
                while bits < bit_width {
                    acc |= (s[idx] as u64) << bits;
                    idx += 1;
                    bits += 8;
                }
                if out.len() < count {
                    out.push((acc as u32) & mask);
                }
                acc >>= bit_width;
                bits -= bit_width;
            }
        }
    }
    if out.len() < count {
        out.resize(count, 0);
    }
    Ok(out)
}

fn plain_byte_arrays(buf: &[u8], n: usize) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(n);
    let mut p = 0usize;
    for _ in 0..n {
        let l = buf.get(p..p + 4).ok_or("parquet: PLAIN EOF")?;
        let len = u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize;
        p += 4;
        out.push(buf.get(p..p + len).ok_or("parquet: PLAIN value EOF")?.to_vec());
        p += len;
    }
    Ok(out)
}

struct ParquetFile {
    file: File,
    meta: TVal,
    columns: Vec<(String, i64)>, // (top-level leaf name, max definition level)
}

impl ParquetFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        if len < 12 {
            return Err("parquet: file too small".into());
        }
        let mut tail = [0u8; 8];
        file.seek(SeekFrom::Start(len - 8)).map_err(|e| e.to_string())?;
        file.read_exact(&mut tail).map_err(|e| e.to_string())?;
        if &tail[4..] != b"PAR1" {
            return Err("parquet: missing PAR1 footer magic".into());
        }
        let flen = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
        let mut footer = vec![0u8; flen as usize];
        file.seek(SeekFrom::Start(len - 8 - flen)).map_err(|e| e.to_string())?;
        file.read_exact(&mut footer).map_err(|e| e.to_string())?;
        let meta = TReader::new(&footer).structure()?;

        // Walk the schema tree; record (top-level name, max def level) for each leaf in order.
        let schema = meta.list(2);
        let mut columns = Vec::new();
        let mut stack: Vec<(usize, i64, String)> = Vec::new(); // (remaining children, def level, top name)
        for (i, el) in schema.iter().enumerate() {
            let name = el.string(4).unwrap_or_default();
            let n_children = el.int(5).unwrap_or(0) as usize;
            if i == 0 {
                stack.push((n_children, 0, String::new()));
                continue;
            }
            let (parent_def, parent_top) = stack.last().map(|(_, d, t)| (*d, t.clone())).unwrap_or((0, String::new()));
            let def = parent_def + i64::from(el.int(3).unwrap_or(0) != 0);
            let top = if stack.len() == 1 { name.clone() } else { parent_top };
            if let Some(last) = stack.last_mut() {
                last.0 = last.0.saturating_sub(1);
            }
            if n_children > 0 {
                stack.push((n_children, def, top));
            } else {
                // Nested leaves get a qualified name so they never match a top-level column.
                let leaf_name = if stack.len() == 1 { top } else { format!("{top}.{name}") };
                columns.push((leaf_name, def));
            }
            while stack.len() > 1 && stack.last().map(|s| s.0) == Some(0) {
                stack.pop();
            }
        }
        Ok(Self { file, meta, columns })
    }

    fn num_row_groups(&self) -> usize {
        self.meta.list(4).len()
    }

    /// Read a top-level string column of row group `rg` (one entry per row; `None` for nulls).
    fn read_column(&mut self, rg: usize, name: &str) -> Result<Vec<Option<String>>, String> {
        let col_idx = self
            .columns
            .iter()
            .position(|(n, _)| n == name)
            .ok_or_else(|| format!("parquet: column '{name}' not found"))?;
        let max_def = self.columns[col_idx].1;
        let group = &self.meta.list(4)[rg];
        let num_rows = group.int(3).unwrap_or(0) as usize;
        let chunk = group.list(1).get(col_idx).ok_or("parquet: missing column chunk")?;
        let md = chunk.field(3).ok_or("parquet: missing column metadata")?;
        let codec = md.int(4).unwrap_or(0);
        let total = md.int(7).unwrap_or(0) as usize;
        let data_off = md.int(9).unwrap_or(0) as u64;
        let start = match md.int(11) {
            Some(d) if d > 0 && (d as u64) < data_off => d as u64,
            _ => data_off,
        };
        let mut raw = vec![0u8; total];
        self.file.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
        self.file.read_exact(&mut raw).map_err(|e| e.to_string())?;

        let mut dict: Vec<Vec<u8>> = Vec::new();
        let mut out: Vec<Option<String>> = Vec::with_capacity(num_rows);
        let mut p = 0usize;
        while p < raw.len() && out.len() < num_rows {
            let mut tr = TReader::new(&raw[p..]);
            let header = tr.structure()?;
            p += tr.pos;
            let ptype = header.int(1).unwrap_or(-1);
            let usize_ = header.int(2).unwrap_or(0) as usize;
            let csize = header.int(3).unwrap_or(0) as usize;
            let body = raw.get(p..p + csize).ok_or("parquet: page body EOF")?;
            p += csize;
            match ptype {
                2 => {
                    let dh = header.field(7).ok_or("parquet: missing dictionary header")?;
                    let n = dh.int(1).unwrap_or(0) as usize;
                    let data = decompress(codec, body, usize_)?;
                    dict = plain_byte_arrays(&data, n)?;
                }
                0 | 3 => {
                    let (n, encoding, defs, values): (usize, i64, Vec<u32>, Vec<u8>) = if ptype == 0 {
                        let dh = header.field(5).ok_or("parquet: missing data page header")?;
                        let n = dh.int(1).unwrap_or(0) as usize;
                        let data = decompress(codec, body, usize_)?;
                        let mut q = 0usize;
                        let defs = if max_def > 0 {
                            let l = data.get(0..4).ok_or("parquet: def len EOF")?;
                            let dl = u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize;
                            q = 4 + dl;
                            rle_hybrid(data.get(4..q).ok_or("parquet: def EOF")?, 64 - (max_def as u64).leading_zeros(), n)?
                        } else {
                            vec![0; n]
                        };
                        (n, dh.int(2).unwrap_or(0), defs, data[q..].to_vec())
                    } else {
                        let dh = header.field(8).ok_or("parquet: missing data page v2 header")?;
                        let n = dh.int(1).unwrap_or(0) as usize;
                        let dl = dh.int(5).unwrap_or(0) as usize;
                        let rl = dh.int(6).unwrap_or(0) as usize;
                        let compressed = dh.bool(7).unwrap_or(true);
                        let lv = body.get(rl..rl + dl).ok_or("parquet: v2 levels EOF")?;
                        let defs = if max_def > 0 {
                            rle_hybrid(lv, 64 - (max_def as u64).leading_zeros(), n)?
                        } else {
                            vec![0; n]
                        };
                        let rest = &body[rl + dl..];
                        let values = if compressed {
                            decompress(codec, rest, usize_ - rl - dl)?
                        } else {
                            rest.to_vec()
                        };
                        (n, dh.int(4).unwrap_or(0), defs, values)
                    };
                    let present = defs.iter().filter(|&&d| d as i64 == max_def).count();
                    let vals: Vec<Vec<u8>> = match encoding {
                        0 => plain_byte_arrays(&values, present)?,
                        2 | 8 => {
                            let bw = *values.first().ok_or("parquet: missing index bit width")? as u32;
                            let idx = rle_hybrid(&values[1..], bw, present)?;
                            idx.iter()
                                .map(|&i| dict.get(i as usize).cloned().ok_or("parquet: dictionary index out of range"))
                                .collect::<Result<_, _>>()?
                        }
                        e => return Err(format!("parquet: unsupported value encoding {e}")),
                    };
                    let mut it = vals.into_iter();
                    for d in defs.iter().take(n) {
                        if *d as i64 == max_def {
                            out.push(it.next().map(|v| String::from_utf8_lossy(&v).into_owned()));
                        } else {
                            out.push(None);
                        }
                    }
                }
                _ => {} // index pages etc.
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Hub access
// ---------------------------------------------------------------------------------------------

/// List parquet file URLs for `<dataset>/parquet/<config>/<split>` via the Hub API.
fn list_parquet(path: &str) -> Vec<String> {
    let url = format!("{HUB_API}/{path}");
    for attempt in 0..5u32 {
        if let Ok(out) = Command::new("curl").args(["-sSL", "--fail", "--max-time", "60", &url]).output() {
            if out.status.success() {
                let body = String::from_utf8_lossy(&out.stdout);
                return body
                    .split('"')
                    .filter(|s| s.starts_with("https://") && s.ends_with(".parquet"))
                    .map(str::to_string)
                    .collect();
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1000u64 << attempt));
    }
    Vec::new()
}

fn download(url: &str, dest: &Path) -> bool {
    Command::new("curl")
        .args(["-sSL", "--fail", "--retry", "5", "--retry-delay", "3", "--max-time", "3600", "-o"])
        .arg(dest)
        .arg(url)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Visit `n` items in a strided order that spreads early picks across the whole range.
fn strided_order(n: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let mut step = (n as f64 * 0.618_034) as usize | 1;
    while gcd(step, n) != 1 {
        step += 1;
    }
    (0..n).map(|k| (k * step) % n).collect()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

// ---------------------------------------------------------------------------------------------
// Filtering: dedup, quality, decontamination
// ---------------------------------------------------------------------------------------------

fn fnv64(bytes: impl Iterator<Item = u8>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn normalized_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

fn ngram_hashes(words: &[String]) -> Vec<u64> {
    if words.len() < NGRAM {
        return Vec::new();
    }
    (0..=words.len() - NGRAM)
        .map(|i| fnv64(words[i..i + NGRAM].join(" ").into_bytes().into_iter()))
        .collect()
}

/// Build the benchmark 13-gram set from `helium fetch-bench` JSONL files.
fn load_bench_ngrams(dir: &Path) -> HashSet<u64> {
    let mut set = HashSet::new();
    let Ok(entries) = fs::read_dir(dir) else { return set };
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("jsonl") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&p) else { continue };
        for line in raw.lines() {
            let unescaped = line.replace("\\n", " ").replace("\\\"", "\"");
            for h in ngram_hashes(&normalized_words(&unescaped)) {
                set.insert(h);
            }
        }
    }
    set
}

#[derive(Clone, Copy)]
enum Kind {
    Prose,
    Code,
}

struct Source {
    name: &'static str,
    parquet_path: &'static str,
    column: &'static str,
    kind: Kind,
    budget_mb: usize,
}

struct Shared {
    seen: Mutex<HashSet<u64>>,
    bench: HashSet<u64>,
    dropped_dup: AtomicUsize,
    dropped_quality: AtomicUsize,
    dropped_contam: AtomicUsize,
}

fn passes_quality(text: &str, kind: Kind) -> bool {
    let len = text.len();
    match kind {
        Kind::Prose => {
            if !(200..=200_000).contains(&len) {
                return false;
            }
            let alpha = text.chars().filter(|c| c.is_alphabetic()).count();
            alpha as f64 / text.chars().count().max(1) as f64 >= 0.55
        }
        Kind::Code => {
            if !(120..=100_000).contains(&len) {
                return false;
            }
            let head: String = text.chars().take(600).collect::<String>().to_lowercase();
            if head.contains("auto-generated") || head.contains("autogenerated") || head.contains("do not edit") {
                return false;
            }
            let lines: Vec<&str> = text.lines().collect();
            let max_line = lines.iter().map(|l| l.len()).max().unwrap_or(0);
            let mean_line = len as f64 / lines.len().max(1) as f64;
            let alnum = text.chars().filter(|c| c.is_alphanumeric()).count();
            max_line <= 1000 && mean_line <= 100.0 && alnum as f64 / len as f64 >= 0.25
        }
    }
}

/// Returns `true` if the document should be kept (and records its hash).
fn admit(text: &str, kind: Kind, shared: &Shared) -> bool {
    if !passes_quality(text, kind) {
        shared.dropped_quality.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let words = normalized_words(text);
    let h = fnv64(words.join(" ").into_bytes().into_iter());
    if !shared.seen.lock().unwrap().insert(h) {
        shared.dropped_dup.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if !shared.bench.is_empty() && ngram_hashes(&words).iter().any(|g| shared.bench.contains(g)) {
        shared.dropped_contam.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

fn fetch_source(src: &Source, out_root: &Path, par: usize, shared: &Arc<Shared>) -> (usize, usize) {
    if src.budget_mb == 0 {
        return (0, 0);
    }
    let dir = out_root.join(src.name);
    fs::create_dir_all(&dir).unwrap();
    let files = list_parquet(src.parquet_path);
    if files.is_empty() {
        eprintln!("[prep_corpus] WARNING: no parquet files listed for {}", src.parquet_path);
        return (0, 0);
    }
    let order = strided_order(files.len());
    let budget = src.budget_mb * 1_000_000;
    println!(
        "[prep_corpus] {:<14} {} parquet files | budget {} MB | {} concurrent downloads",
        src.name,
        files.len(),
        src.budget_mb,
        par
    );
    let next = AtomicUsize::new(0);
    let docs = AtomicUsize::new(0);
    let bytes = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for t in 0..par.max(1) {
            let (next, docs, bytes, files, order, dir) = (&next, &docs, &bytes, &files, &order, &dir);
            let shared = Arc::clone(shared);
            s.spawn(move || {
                let out_path = dir.join(format!("{}_{t:02}.txt", src.name));
                let mut w = BufWriter::new(File::create(&out_path).unwrap());
                loop {
                    if bytes.load(Ordering::Relaxed) >= budget {
                        break;
                    }
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= order.len() {
                        break;
                    }
                    let url = &files[order[k]];
                    let tmp = dir.join(format!(".dl_{t:02}.parquet"));
                    if !download(url, &tmp) {
                        eprintln!("[prep_corpus] WARNING: download failed: {url}");
                        continue;
                    }
                    match ParquetFile::open(&tmp) {
                        Ok(mut pf) => {
                            'groups: for rg in 0..pf.num_row_groups() {
                                let col = match pf.read_column(rg, src.column) {
                                    Ok(c) => c,
                                    Err(e) => {
                                        eprintln!("[prep_corpus] WARNING: {url} row group {rg}: {e}");
                                        break;
                                    }
                                };
                                for text in col.into_iter().flatten() {
                                    if bytes.load(Ordering::Relaxed) >= budget {
                                        break 'groups;
                                    }
                                    let text = text.trim();
                                    if admit(text, src.kind, &shared) {
                                        let _ = write!(w, "{text}\n<|eos|>\n");
                                        docs.fetch_add(1, Ordering::Relaxed);
                                        bytes.fetch_add(text.len(), Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        Err(e) => eprintln!("[prep_corpus] WARNING: {url}: {e}"),
                    }
                    let _ = fs::remove_file(&tmp);
                    println!(
                        "[prep_corpus] {:<14} file {}/{} done | {} docs | {:.1}/{} MB",
                        src.name,
                        k + 1,
                        order.len(),
                        docs.load(Ordering::Relaxed),
                        bytes.load(Ordering::Relaxed) as f64 / 1e6,
                        src.budget_mb
                    );
                }
                w.flush().unwrap();
            });
        }
    });
    (docs.load(Ordering::Relaxed), bytes.load(Ordering::Relaxed))
}

/// Read up to `max_rows` rows of several string columns from a dataset's parquet export.
fn read_rows(parquet_path: &str, cols: &[&str], max_rows: usize, tmp_dir: &Path) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for (i, url) in list_parquet(parquet_path).iter().enumerate() {
        if rows.len() >= max_rows {
            break;
        }
        let tmp = tmp_dir.join(format!(".sft_{i}.parquet"));
        if !download(url, &tmp) {
            continue;
        }
        if let Ok(mut pf) = ParquetFile::open(&tmp) {
            for rg in 0..pf.num_row_groups() {
                let columns: Result<Vec<Vec<Option<String>>>, String> = cols.iter().map(|c| pf.read_column(rg, c)).collect();
                let Ok(columns) = columns else { break };
                let n = columns.iter().map(Vec::len).min().unwrap_or(0);
                for r in 0..n {
                    if rows.len() >= max_rows {
                        break;
                    }
                    rows.push(columns.iter().map(|c| c[r].clone().unwrap_or_default()).collect());
                }
            }
        }
        let _ = fs::remove_file(&tmp);
    }
    rows
}

fn build_sft(codealpaca_rows: usize, gsm8k_rows: usize) {
    let tmp = Path::new("artifacts");
    let ca = read_rows("sahil2801/CodeAlpaca-20k/parquet/default/train", &["instruction", "input", "output"], codealpaca_rows, tmp);
    let gsm = read_rows("openai/gsm8k/parquet/main/train", &["question", "answer"], gsm8k_rows, tmp);
    if ca.is_empty() && gsm.is_empty() {
        eprintln!("[prep_corpus] WARNING: SFT sources unavailable; leaving artifacts/rich_sft_all.txt untouched");
        return;
    }
    let mut sw = BufWriter::new(File::create("artifacts/rich_sft_all.txt").unwrap());
    let mut sft_count = 0usize;
    if let Ok(agent_sft) = fs::read_to_string("artifacts/rich_sft.txt") {
        let trimmed = agent_sft.trim();
        if !trimmed.is_empty() {
            sft_count += trimmed.split("\n---\n").count();
            writeln!(sw, "{trimmed}\n---").unwrap();
        }
    }
    let mut seen = HashSet::new();
    let mut ca_count = 0usize;
    for r in &ca {
        let (instr, inp, out) = (&r[0], &r[1], &r[2]);
        if instr.is_empty() || out.is_empty() {
            continue;
        }
        let user = if inp.trim().is_empty() { instr.clone() } else { format!("{instr}\n\nInput:\n{inp}") };
        if user.len() + out.len() > 850 || !seen.insert(user.clone()) {
            continue;
        }
        writeln!(
            sw,
            "{SYS_AGENT}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<|thought|>I can answer this directly without tools.<|/thought|>\n{out}<|im_end|>\n---"
        )
        .unwrap();
        ca_count += 1;
    }
    let mut gsm_count = 0usize;
    for r in &gsm {
        let (q, a) = (&r[0], &r[1]);
        if q.is_empty() || a.is_empty() || q.len() + a.len() > 850 || !seen.insert(q.clone()) {
            continue;
        }
        let (reasoning, final_ans) = match a.split_once("\n#### ") {
            Some((x, f)) => (x.trim(), f.trim()),
            None => (a.trim(), ""),
        };
        let asst = if final_ans.is_empty() {
            format!("<|thought|>{reasoning}<|/thought|>\n{reasoning}")
        } else {
            format!("<|thought|>{reasoning}<|/thought|>\nAnswer: {final_ans}")
        };
        writeln!(sw, "{SYS_AGENT}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>\n---").unwrap();
        gsm_count += 1;
    }
    sw.flush().unwrap();
    sft_count += ca_count + gsm_count;
    println!(
        "[prep_corpus] SFT total={sft_count} (CodeAlpaca={ca_count}, GSM8K={gsm_count}, plus grounded agent trajectories) -> artifacts/rich_sft_all.txt"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let par = get_arg_usize(&args, "--download-par", 3).max(1);
    let out_corpus = PathBuf::from(get_arg_str(&args, "--corpus-dir", "/workspace/corpus"));
    let bench_dir = PathBuf::from(get_arg_str(&args, "--bench-dir", "artifacts/bench"));
    fs::create_dir_all(&out_corpus).unwrap();
    fs::create_dir_all("artifacts").unwrap();

    let bench = load_bench_ngrams(&bench_dir);
    println!(
        "[prep_corpus] decontamination: {} benchmark {NGRAM}-grams loaded from {}",
        bench.len(),
        bench_dir.display()
    );
    let shared = Arc::new(Shared {
        seen: Mutex::new(HashSet::new()),
        bench,
        dropped_dup: AtomicUsize::new(0),
        dropped_quality: AtomicUsize::new(0),
        dropped_contam: AtomicUsize::new(0),
    });

    let sources = [
        Source { name: "fineweb_edu", parquet_path: "HuggingFaceFW/fineweb-edu/parquet/sample-10BT/train", column: "text", kind: Kind::Prose, budget_mb: get_arg_usize(&args, "--fineweb-mb", 200) },
        Source { name: "cosmopedia", parquet_path: "HuggingFaceTB/smollm-corpus/parquet/cosmopedia-v2/train", column: "text", kind: Kind::Prose, budget_mb: get_arg_usize(&args, "--cosmo-mb", 0) },
        Source { name: "open_web_math", parquet_path: "open-web-math/open-web-math/parquet/default/train", column: "text", kind: Kind::Prose, budget_mb: get_arg_usize(&args, "--owm-mb", 0) },
        Source { name: "python_code", parquet_path: "codeparrot/codeparrot-clean/parquet/default/train", column: "content", kind: Kind::Code, budget_mb: get_arg_usize(&args, "--code-mb", 0) },
    ];
    for src in &sources {
        let t0 = std::time::Instant::now();
        let (docs, bytes) = fetch_source(src, &out_corpus, par, &shared);
        if src.budget_mb > 0 {
            println!(
                "[prep_corpus] {:<14} DONE: {docs} docs, {:.1} MB in {:.0}s -> {}/{}/",
                src.name,
                bytes as f64 / 1e6,
                t0.elapsed().as_secs_f32(),
                out_corpus.display(),
                src.name
            );
        }
    }
    println!(
        "[prep_corpus] dropped: {} duplicates, {} low-quality, {} benchmark-contaminated",
        shared.dropped_dup.load(Ordering::Relaxed),
        shared.dropped_quality.load(Ordering::Relaxed),
        shared.dropped_contam.load(Ordering::Relaxed)
    );

    let (ca_rows, gsm_rows) = (get_arg_usize(&args, "--codealpaca-rows", 4000), get_arg_usize(&args, "--gsm8k-rows", 2000));
    if ca_rows + gsm_rows > 0 {
        build_sft(ca_rows, gsm_rows);
    } else {
        println!("[prep_corpus] SFT sources disabled (0 rows); leaving artifacts/rich_sft_all.txt untouched");
    }
}
