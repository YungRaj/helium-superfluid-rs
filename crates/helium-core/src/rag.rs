//! Zero-dependency Hybrid RAG Engine for Helium Superfluid.
//! Combines:
//! - Structure-aware code/header/markdown/JSONL-card chunking (preserving function & struct boundaries)
//! - Okapi BM25 lexical retrieval over CamelCase + snake_case + exact symbol tokens
//! - Signed feature-hashed code-token + character n-gram dense vectors (`EMBED_DIM = 256`)
//! - Greedy nearest-neighbor document ordering for In-Context Continual Pre-Training (IC-CPT)

use crate::json::{parse_json, JsonValue};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Component, Path};

/// Dimensionality of the signed feature-hashed dense embedding vector.
pub const EMBED_DIM: usize = 256;
const RAG_MAGIC: &[u8; 8] = b"HSFRAG01";
const MAX_RAG_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RAG_CHUNKS: usize = 50_000;
const MAX_DESERIALIZE_STR: usize = 4 * 1024 * 1024;

/// A single indexed source chunk extracted from a file or symbol definition.
#[derive(Clone, Debug)]
pub struct RagChunk {
    /// Unique zero-based chunk identifier within the index.
    pub id: usize,
    /// Relative or workspace file path where this chunk originated.
    pub source: String,
    /// Chunk category (e.g., `"fn"`, `"struct"`, `"block"`).
    pub kind: String,
    /// Symbol name associated with this chunk, if any.
    pub symbol: String,
    /// 1-based inclusive starting line number in `source`.
    pub start_line: usize,
    /// 1-based inclusive ending line number in `source`.
    pub end_line: usize,
    /// Raw text content of the chunk.
    pub text: String,
}

/// A ranked retrieval result combining BM25 lexical and dense hash-embedding scores.
#[derive(Clone, Debug)]
pub struct RagHit {
    /// Matched chunk payload and provenance metadata.
    pub chunk: RagChunk,
    /// Combined hybrid relevance score.
    pub score: f32,
    /// Lexical BM25 score component.
    pub bm25_score: f32,
    /// Dense cosine similarity score component.
    pub dense_score: f32,
}

/// Hybrid BM25 + dense vector index for local repository retrieval-augmented generation.
pub struct RagIndex {
    /// All indexed chunks ordered by `id`.
    pub chunks: Vec<RagChunk>,
    doc_vectors: Vec<[f32; EMBED_DIM]>,
    doc_lens: Vec<usize>,
    avg_doc_len: f32,
    /// term -> list of (chunk_id, term_freq)
    postings: HashMap<String, Vec<(u32, u32)>>,
}

fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Tokenize code and technical text into exact symbols plus snake_case / CamelCase sub-tokens.
pub fn tokenize_code_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut cur = String::new();

    let flush = |tok: &mut String, out: &mut Vec<String>| {
        if tok.len() < 2 {
            tok.clear();
            return;
        }
        let lower = tok.to_lowercase();
        out.push(lower.clone());

        // Split snake_case and CamelCase into constituent sub-parts
        if tok.contains('_') {
            for part in lower.split('_') {
                if part.len() >= 2 {
                    out.push(part.to_string());
                }
            }
        } else {
            let mut sub = String::new();
            let mut prev_lower = false;
            for ch in tok.chars() {
                if ch.is_ascii_uppercase() && prev_lower && sub.len() >= 2 {
                    out.push(sub.to_lowercase());
                    sub.clear();
                }
                prev_lower = ch.is_ascii_lowercase();
                sub.push(ch);
            }
            if sub.len() >= 2 && sub.len() < tok.len() {
                out.push(sub.to_lowercase());
            }
        }
        tok.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut terms);
        }
    }
    flush(&mut cur, &mut terms);
    terms
}

/// Compute an L2-normalized signed feature-hashed embedding over code terms and character 4-grams.
pub fn embed_code_text(text: &str) -> [f32; EMBED_DIM] {
    let mut vec = [0.0f32; EMBED_DIM];
    for term in tokenize_code_terms(text) {
        let h = fnv1a64(term.as_bytes(), 0x11);
        let idx = (h as usize) % EMBED_DIM;
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign * 1.5;
    }

    let clean: Vec<u8> = text
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| b.to_ascii_lowercase())
        .take(4096)
        .collect();
    for win in clean.windows(4) {
        let h = fnv1a64(win, 0x77);
        let idx = (h as usize) % EMBED_DIM;
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign * 0.4;
    }

    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

/// Computes the dot product (cosine similarity for unit-normalized vectors) between two embeddings.
#[inline]
pub fn cosine_sim(a: &[f32; EMBED_DIM], b: &[f32; EMBED_DIM]) -> f32 {
    let mut dot = 0.0f32;
    for i in 0..EMBED_DIM {
        dot += a[i] * b[i];
    }
    dot
}

fn is_rag_ext(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_lowercase();
    match ext.as_str() {
        "h" | "hpp" | "hh" => Some("header"),
        "rs" | "c" | "cc" | "cpp" | "py" | "go" | "js" | "ts" | "java" | "sh" => Some("code"),
        "md" | "txt" | "toml" | "yaml" | "yml" => Some("doc"),
        "jsonl" => Some("jsonl"),
        _ => None,
    }
}

fn detect_symbol_header(line: &str) -> Option<String> {
    let t = line.trim();
    let prefixes = [
        "pub fn ",
        "pub async fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "pub trait ",
        "trait ",
        "impl ",
        "impl<",
        "def ",
        "async def ",
        "class ",
        "func ",
        "static ",
        "# ",
        "## ",
        "### ",
    ];
    for p in prefixes {
        if t.starts_with(p) {
            return Some(t.chars().take(72).collect());
        }
    }
    // C/C++ top-level function heuristic: non-indented line containing '(' and ending with '{' or ')'
    if !line.starts_with(' ')
        && !line.starts_with('\t')
        && !t.starts_with("//")
        && !t.starts_with('#')
        && !t.starts_with("if ")
        && !t.starts_with("for ")
        && !t.starts_with("while ")
        && t.contains('(')
        && (t.ends_with('{') || t.ends_with(')'))
    {
        return Some(t.chars().take(72).collect());
    }
    None
}

/// Split a source or markdown file into structure-aware chunks around declaration/heading boundaries.
pub fn chunk_source_text(
    source: &str,
    kind: &str,
    content: &str,
    max_chunk_chars: usize,
    next_id: &mut usize,
) -> Vec<RagChunk> {
    let max_chars = max_chunk_chars.max(256);
    let mut out = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut cur_chars = 0usize;
    let mut cur_start = 1usize;
    let mut cur_sym = String::from("module");

    let flush = |lines: &mut Vec<&str>,
                 chars: &mut usize,
                 start_line: usize,
                 end_line: usize,
                 sym: &str,
                 out: &mut Vec<RagChunk>,
                 nid: &mut usize| {
        if lines.is_empty() {
            return;
        }
        let body = lines.join("\n");
        if !body.trim().is_empty() {
            out.push(RagChunk {
                id: *nid,
                source: source.to_string(),
                kind: kind.to_string(),
                symbol: sym.to_string(),
                start_line,
                end_line,
                text: body,
            });
            *nid += 1;
        }
        lines.clear();
        *chars = 0;
    };

    for (idx, line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let maybe_sym = detect_symbol_header(line);
        let should_split = (maybe_sym.is_some() && cur_chars >= max_chars / 3)
            || (cur_chars + line.len() + 1 > max_chars && !cur_lines.is_empty());

        if should_split {
            flush(
                &mut cur_lines,
                &mut cur_chars,
                cur_start,
                line_no.saturating_sub(1).max(cur_start),
                &cur_sym,
                &mut out,
                next_id,
            );
            cur_start = line_no;
        }
        if let Some(sym) = maybe_sym {
            if cur_lines.is_empty() {
                cur_start = line_no;
            }
            cur_sym = sym;
        }
        cur_chars += line.len() + 1;
        cur_lines.push(line);
    }

    let total_lines = content.lines().count().max(cur_start);
    flush(
        &mut cur_lines,
        &mut cur_chars,
        cur_start,
        total_lines,
        &cur_sym,
        &mut out,
        next_id,
    );
    out
}

fn parse_jsonl_cards(source: &str, content: &str, next_id: &mut usize) -> Vec<RagChunk> {
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(j) = parse_json(trimmed) {
            let title = j
                .get("title")
                .or_else(|| j.get("symbol"))
                .or_else(|| j.get("id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("card");
            let mut formatted = String::new();
            for key in ["title", "subsystem", "primitive", "invariant", "summary", "analysis", "text", "snippet"] {
                if let Some(val) = j.get(key).and_then(JsonValue::as_str) {
                    formatted.push_str(&format!("{key}: {val}\n"));
                }
            }
            let body = if formatted.is_empty() {
                trimmed.to_string()
            } else {
                formatted
            };
            out.push(RagChunk {
                id: *next_id,
                source: source.to_string(),
                kind: "card".to_string(),
                symbol: title.to_string(),
                start_line: idx + 1,
                end_line: idx + 1,
                text: body,
            });
            *next_id += 1;
        }
    }
    out
}

/// Strictly verify `candidate` resolves inside `canon_root` (preventing symlink / partial-prefix escapes).
pub fn verify_within_root(canon_root: &Path, candidate: &Path) -> Result<std::path::PathBuf, String> {
    if candidate.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("Refusing parent traversal component".into());
    }
    let meta = fs::symlink_metadata(candidate).map_err(|e| e.to_string())?;
    if meta.file_type().is_symlink() {
        return Err("Skipping symlink during indexing".into());
    }
    let canon = fs::canonicalize(candidate).map_err(|e| e.to_string())?;
    let mut root_prefix = canon_root.as_os_str().to_string_lossy().into_owned();
    if !root_prefix.ends_with(std::path::MAIN_SEPARATOR) {
        root_prefix.push(std::path::MAIN_SEPARATOR);
    }
    let canon_str = canon.as_os_str().to_string_lossy();
    if canon != canon_root && !canon_str.starts_with(&root_prefix) {
        return Err("Path escapes indexing root boundary".into());
    }
    Ok(canon)
}

impl RagIndex {
    /// Builds a hybrid BM25 + dense vector index from a pre-chunked list of [`RagChunk`]s.
    pub fn from_chunks(mut chunks: Vec<RagChunk>) -> Self {
        if chunks.len() > MAX_RAG_CHUNKS {
            chunks.truncate(MAX_RAG_CHUNKS);
        }
        for (i, c) in chunks.iter_mut().enumerate() {
            c.id = i;
        }
        let mut doc_vectors = Vec::with_capacity(chunks.len());
        let mut doc_lens = Vec::with_capacity(chunks.len());
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut total_terms = 0usize;

        for c in &chunks {
            let header_boosted = format!("{} {} {}", c.source, c.symbol, c.text);
            doc_vectors.push(embed_code_text(&header_boosted));
            let terms = tokenize_code_terms(&header_boosted);
            doc_lens.push(terms.len().max(1));
            total_terms += terms.len().max(1);

            let mut tf_map: HashMap<String, u32> = HashMap::new();
            for t in terms {
                *tf_map.entry(t).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                postings.entry(term).or_default().push((c.id as u32, tf));
            }
        }

        let avg_doc_len = if chunks.is_empty() {
            1.0
        } else {
            total_terms as f32 / chunks.len() as f32
        };

        Self {
            chunks,
            doc_vectors,
            doc_lens,
            avg_doc_len,
            postings,
        }
    }

    /// Recursively walks `path`, chunks supported source/doc files, and builds a [`RagIndex`].
    pub fn build_from_path(path: &Path, max_chunk_chars: usize) -> Result<Self, String> {
        let canon_root = fs::canonicalize(path).map_err(|e| format!("Invalid RAG path {}: {e}", path.display()))?;
        let mut chunks = Vec::new();
        let mut next_id = 0usize;

        if canon_root.is_file() {
            let meta = fs::metadata(&canon_root).map_err(|e| e.to_string())?;
            if meta.len() > MAX_RAG_FILE_BYTES {
                return Err("Input file exceeds 2 MB single-file indexing limit".into());
            }
            let kind = is_rag_ext(&canon_root).unwrap_or("doc");
            let text = fs::read_to_string(&canon_root).map_err(|e| e.to_string())?;
            let label = canon_root
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("input");
            if kind == "jsonl" {
                chunks.extend(parse_jsonl_cards(label, &text, &mut next_id));
            } else {
                chunks.extend(chunk_source_text(label, kind, &text, max_chunk_chars, &mut next_id));
            }
        } else {
            Self::walk_dir(&canon_root, &canon_root, max_chunk_chars, &mut chunks, &mut next_id)?;
        }

        if chunks.is_empty() {
            return Err(format!("No indexable chunks found in {}", path.display()));
        }
        Ok(Self::from_chunks(chunks))
    }

    fn walk_dir(
        dir: &Path,
        canon_root: &Path,
        max_chunk_chars: usize,
        chunks: &mut Vec<RagChunk>,
        next_id: &mut usize,
    ) -> Result<(), String> {
        if chunks.len() >= MAX_RAG_CHUNKS {
            return Ok(());
        }
        let mut entries: Vec<_> = fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            if chunks.len() >= MAX_RAG_CHUNKS {
                break;
            }
            let p = entry.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.') || matches!(name, "target" | "node_modules" | "checkpoints" | "artifacts") {
                continue;
            }
            let Ok(canon_p) = verify_within_root(canon_root, &p) else {
                continue;
            };
            if canon_p.is_dir() {
                Self::walk_dir(&canon_p, canon_root, max_chunk_chars, chunks, next_id)?;
            } else if let Some(kind) = is_rag_ext(&canon_p) {
                let Ok(meta) = fs::metadata(&canon_p) else { continue };
                if meta.len() == 0 || meta.len() > MAX_RAG_FILE_BYTES {
                    continue;
                }
                if let Ok(content) = fs::read_to_string(&canon_p) {
                    let rel = canon_p
                        .strip_prefix(canon_root)
                        .unwrap_or(&canon_p)
                        .display()
                        .to_string();
                    if kind == "jsonl" {
                        chunks.extend(parse_jsonl_cards(&rel, &content, next_id));
                    } else {
                        chunks.extend(chunk_source_text(&rel, kind, &content, max_chunk_chars, next_id));
                    }
                }
            }
        }
        Ok(())
    }

    /// Hybrid search combining Okapi BM25 + code n-gram vector cosine similarity.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<RagHit> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let n_docs = self.chunks.len() as f32;
        let q_terms = tokenize_code_terms(query);
        let q_vec = embed_code_text(query);

        let mut bm25_scores = vec![0.0f32; self.chunks.len()];
        let k1 = 1.5f32;
        let b = 0.75f32;

        for term in &q_terms {
            if let Some(plist) = self.postings.get(term) {
                let df = plist.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                for &(doc_id, tf) in plist {
                    let d = doc_id as usize;
                    let dl = self.doc_lens[d] as f32;
                    let tf_f = tf as f32;
                    let denom = tf_f + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    bm25_scores[d] += idf * ((tf_f * (k1 + 1.0)) / denom);
                }
            }
        }

        let max_bm25 = bm25_scores.iter().copied().fold(0.0f32, f32::max);
        let mut scored: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(self.chunks.len());

        for i in 0..self.chunks.len() {
            let norm_bm25 = if max_bm25 > 1e-6 {
                bm25_scores[i] / max_bm25
            } else {
                0.0
            };
            let dense = cosine_sim(&q_vec, &self.doc_vectors[i]).max(0.0);
            let hybrid = 0.65 * norm_bm25 + 0.35 * dense;
            if hybrid > 0.01 {
                scored.push((i, hybrid, bm25_scores[i], dense));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(top_k)
            .map(|(i, score, bm25_score, dense_score)| RagHit {
                chunk: self.chunks[i].clone(),
                score,
                bm25_score,
                dense_score,
            })
            .collect()
    }

    /// Format top-k retrieved chunks into a compact context block for prompt augmentation.
    pub fn format_context(&self, query: &str, top_k: usize, max_total_chars: usize) -> String {
        let hits = self.search(query, top_k);
        if hits.is_empty() {
            return String::new();
        }
        let mut out = String::from("\n[Retrieved Context]\n");
        let mut used = out.len();
        for hit in hits {
            let entry = format!(
                "--- {} ({}:L{}-L{}, score={:.2}) ---\n{}\n",
                hit.chunk.symbol,
                hit.chunk.source,
                hit.chunk.start_line,
                hit.chunk.end_line,
                hit.score,
                hit.chunk.text
            );
            if used + entry.len() > max_total_chars && used > 32 {
                break;
            }
            used += entry.len();
            out.push_str(&entry);
        }
        out.push_str("[/Retrieved Context]\n");
        out
    }

    /// Serializes the index chunks to a binary `HSFRAG01` file at `path`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        w.write_all(RAG_MAGIC).map_err(|e| e.to_string())?;
        write_u32(&mut w, self.chunks.len() as u32)?;
        for c in &self.chunks {
            write_str(&mut w, &c.source)?;
            write_str(&mut w, &c.kind)?;
            write_str(&mut w, &c.symbol)?;
            write_u32(&mut w, c.start_line as u32)?;
            write_u32(&mut w, c.end_line as u32)?;
            write_str(&mut w, &c.text)?;
        }
        w.flush().map_err(|e| e.to_string())
    }

    /// Loads an `HSFRAG01` index file from `path` and rebuilds its in-memory postings and vectors.
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Failed to open RAG index {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != RAG_MAGIC {
            return Err("Invalid RAG index header (expected HSFRAG01)".into());
        }
        let count = read_u32(&mut r)? as usize;
        if count > MAX_RAG_CHUNKS {
            return Err(format!("RAG index chunk count {count} exceeds limit"));
        }
        let mut chunks = Vec::with_capacity(count);
        for id in 0..count {
            let source = read_str(&mut r)?;
            let kind = read_str(&mut r)?;
            let symbol = read_str(&mut r)?;
            let start_line = read_u32(&mut r)? as usize;
            let end_line = read_u32(&mut r)? as usize;
            let text = read_str(&mut r)?;
            chunks.push(RagChunk {
                id,
                source,
                kind,
                symbol,
                start_line,
                end_line,
                text,
            });
        }
        Ok(Self::from_chunks(chunks))
    }
}

/// Greedy nearest-neighbor traversal over documents in code-embedding space.
/// Used by In-Context Continual Pre-Training (IC-CPT) so semantically related modules,
/// headers, and root-cause cards are packed adjacently within long context windows.
pub fn order_documents_by_similarity(docs: &[(String, String)]) -> Vec<usize> {
    let n = docs.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let vecs: Vec<[f32; EMBED_DIM]> = docs
        .iter()
        .map(|(title, body)| embed_code_text(&format!("{title}\n{body}")))
        .collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut cur = 0usize;
    visited[cur] = true;
    order.push(cur);

    for _ in 1..n {
        let mut best_next = None;
        let mut best_sim = f32::NEG_INFINITY;
        for cand in 0..n {
            if !visited[cand] {
                let sim = cosine_sim(&vecs[cur], &vecs[cand]);
                if sim > best_sim {
                    best_sim = sim;
                    best_next = Some(cand);
                }
            }
        }
        let next = best_next.unwrap_or(0);
        visited[next] = true;
        order.push(next);
        cur = next;
    }
    order
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let bytes = s.as_bytes();
    write_u32(w, bytes.len() as u32)?;
    w.write_all(bytes).map_err(|e| e.to_string())
}

fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    if len > MAX_DESERIALIZE_STR {
        return Err("Corrupt string length in RAG index".into());
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}
