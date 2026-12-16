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
const RAG_MAGIC_V2: &[u8; 8] = b"HSFRAG02";
const MAX_RAG_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_RAG_CHUNKS: usize = 50_000;
const MAX_DESERIALIZE_STR: usize = 4 * 1024 * 1024;
const MAX_NEURAL_EMBED_DIM: usize = 65_536;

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
    /// Arbitrary-dimension L2-normalized neural embeddings (`0` when using hashed vectors only).
    embed_dim: usize,
    neural_vectors: Vec<Vec<f32>>,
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

/// High-frequency English function words excluded from query BM25/dense weighting
/// (unless a query contains only stopwords). Technical words like `read`, `write`, `use`, `list`,
/// `check`, `type`, `data`, `file` are intentionally preserved.
fn is_query_stopword(term: &str) -> bool {
    matches!(
        term,
        "an" | "as"
            | "at"
            | "be"
            | "by"
            | "do"
            | "if"
            | "in"
            | "is"
            | "it"
            | "no"
            | "of"
            | "on"
            | "or"
            | "so"
            | "to"
            | "up"
            | "we"
            | "all"
            | "and"
            | "any"
            | "are"
            | "but"
            | "can"
            | "did"
            | "for"
            | "had"
            | "has"
            | "how"
            | "its"
            | "may"
            | "not"
            | "off"
            | "our"
            | "out"
            | "the"
            | "too"
            | "was"
            | "who"
            | "why"
            | "you"
            | "also"
            | "been"
            | "both"
            | "does"
            | "each"
            | "from"
            | "have"
            | "here"
            | "into"
            | "just"
            | "like"
            | "more"
            | "most"
            | "must"
            | "only"
            | "onto"
            | "some"
            | "such"
            | "than"
            | "that"
            | "them"
            | "then"
            | "they"
            | "this"
            | "upon"
            | "very"
            | "were"
            | "what"
            | "when"
            | "will"
            | "with"
            | "your"
            | "about"
            | "above"
            | "after"
            | "being"
            | "below"
            | "could"
            | "other"
            | "shall"
            | "their"
            | "there"
            | "these"
            | "those"
            | "where"
            | "which"
            | "would"
            | "before"
            | "during"
            | "please"
            | "should"
            | "between"
            | "explain"
            | "through"
            | "describe"
    )
}

/// Deduplicated content terms for a query, filtering stopwords unless doing so empties the query.
fn query_content_terms(query: &str) -> Vec<String> {
    let raw = tokenize_code_terms(query);
    let mut seen = std::collections::HashSet::new();
    let mut dedup_all = Vec::with_capacity(raw.len());
    let mut filtered = Vec::with_capacity(raw.len());
    for t in raw {
        if seen.insert(t.clone()) {
            if !is_query_stopword(&t) {
                filtered.push(t.clone());
            }
            dedup_all.push(t);
        }
    }
    if filtered.is_empty() {
        dedup_all
    } else {
        filtered
    }
}

/// Compute an L2-normalized signed feature-hashed embedding over code terms and character 4-grams.
pub fn embed_code_text(text: &str) -> [f32; EMBED_DIM] {
    let mut vec = [0.0f32; EMBED_DIM];
    let terms = tokenize_code_terms(text);
    let has_content = terms.iter().any(|t| !is_query_stopword(t));
    for term in &terms {
        if has_content && is_query_stopword(term) {
            continue;
        }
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

/// L2-normalize an arbitrary-dimension vector in place (no-op if norm is near zero).
#[inline]
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Computes the dot product (cosine similarity for unit-normalized vectors) between two slices.
#[inline]
pub fn cosine_sim_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f32;
    for i in 0..n {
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
            embed_dim: 0,
            neural_vectors: Vec::new(),
            doc_lens,
            avg_doc_len,
            postings,
        }
    }

    /// Return the dimensionality of stored neural embeddings, or `0` if using hashed vectors only.
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Returns `true` if this index contains L2-normalized neural embeddings for all chunks.
    pub fn has_neural_embeddings(&self) -> bool {
        self.embed_dim > 0 && self.neural_vectors.len() == self.chunks.len()
    }

    /// Builds a hybrid BM25 + neural dense vector index by invoking `embed_fn` on each chunk.
    /// Returned vectors are L2-normalized and verified to share a consistent non-zero `embed_dim`.
    pub fn build_with_embedder<F>(chunks: Vec<RagChunk>, mut embed_fn: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Result<Vec<f32>, String>,
    {
        let mut idx = Self::from_chunks(chunks);
        if idx.chunks.is_empty() {
            return Ok(idx);
        }
        let mut neural_vectors = Vec::with_capacity(idx.chunks.len());
        let mut embed_dim = 0usize;
        for c in &idx.chunks {
            let header_boosted = format!("{} {} {}", c.source, c.symbol, c.text);
            let mut vec = embed_fn(&header_boosted)?;
            if vec.is_empty() {
                return Err("Embedder returned empty vector".into());
            }
            if vec.len() > MAX_NEURAL_EMBED_DIM {
                return Err(format!(
                    "Embedding dim {} exceeds limit {MAX_NEURAL_EMBED_DIM}",
                    vec.len()
                ));
            }
            if embed_dim == 0 {
                embed_dim = vec.len();
            } else if vec.len() != embed_dim {
                return Err(format!(
                    "Inconsistent embedding dim: expected {embed_dim}, got {}",
                    vec.len()
                ));
            }
            l2_normalize(&mut vec);
            neural_vectors.push(vec);
        }
        idx.embed_dim = embed_dim;
        idx.neural_vectors = neural_vectors;
        Ok(idx)
    }

    fn collect_chunks_from_path(path: &Path, max_chunk_chars: usize) -> Result<Vec<RagChunk>, String> {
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
        Ok(chunks)
    }

    /// Recursively walks `path`, chunks supported source/doc files, and builds a [`RagIndex`].
    pub fn build_from_path(path: &Path, max_chunk_chars: usize) -> Result<Self, String> {
        let chunks = Self::collect_chunks_from_path(path, max_chunk_chars)?;
        Ok(Self::from_chunks(chunks))
    }

    /// Recursively walks `path`, chunks supported files, and builds a neural hybrid [`RagIndex`]
    /// using `embed_fn` to compute dense embeddings for each chunk.
    pub fn build_from_path_with_embedder<F>(
        path: &Path,
        max_chunk_chars: usize,
        embed_fn: F,
    ) -> Result<Self, String>
    where
        F: FnMut(&str) -> Result<Vec<f32>, String>,
    {
        let chunks = Self::collect_chunks_from_path(path, max_chunk_chars)?;
        Self::build_with_embedder(chunks, embed_fn)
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

    /// Compute raw Okapi BM25 scores per chunk alongside the query's absolute IDF ceiling.
    ///
    /// Including out-of-vocabulary query terms in `query_idf_sum` prevents off-topic queries that
    /// accidentally match one generic word from inflating to a high normalized score.
    fn compute_bm25_scores(&self, query: &str) -> (Vec<f32>, f32) {
        let n_docs = self.chunks.len() as f32;
        let q_terms = query_content_terms(query);
        let mut bm25_scores = vec![0.0f32; self.chunks.len()];
        let mut query_idf_sum = 0.0f32;
        let k1 = 1.5f32;
        let b = 0.75f32;
        let oov_idf = ((n_docs + 0.5) / 0.5 + 1.0).ln();

        for term in &q_terms {
            if let Some(plist) = self.postings.get(term) {
                let df = plist.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                query_idf_sum += idf;
                for &(doc_id, tf) in plist {
                    let d = doc_id as usize;
                    let dl = self.doc_lens[d] as f32;
                    let tf_f = tf as f32;
                    let denom = tf_f + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    bm25_scores[d] += idf * ((tf_f * (k1 + 1.0)) / denom);
                }
            } else {
                query_idf_sum += oov_idf;
            }
        }
        (bm25_scores, query_idf_sum)
    }

    /// Map a raw BM25 score and query IDF ceiling into a strictly monotonic, absolutely-calibrated
    /// `[0, 1)` relevance score (independent of `max_bm25` across hits).
    #[inline]
    fn normalize_bm25_absolute(bm25: f32, query_idf_sum: f32) -> f32 {
        if bm25 <= 1e-6 || query_idf_sum <= 1e-6 {
            return 0.0;
        }
        let ratio = bm25 / query_idf_sum;
        1.0 - (-1.6 * ratio).exp()
    }

    /// Hybrid search combining Okapi BM25 + code n-gram vector cosine similarity.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<RagHit> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_vec = embed_code_text(query);
        let (bm25_scores, query_idf_sum) = self.compute_bm25_scores(query);
        let mut scored: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(self.chunks.len());

        for i in 0..self.chunks.len() {
            let norm_bm25 = Self::normalize_bm25_absolute(bm25_scores[i], query_idf_sum);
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

    /// Neural hybrid search combining Okapi BM25 + cosine similarity over stored neural embeddings.
    /// Falls back to [`RagIndex::search`] if the index has no neural embeddings.
    pub fn search_with_embedder<F>(
        &self,
        query: &str,
        mut embed_fn: F,
        top_k: usize,
    ) -> Result<Vec<RagHit>, String>
    where
        F: FnMut(&str) -> Result<Vec<f32>, String>,
    {
        if self.chunks.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        if !self.has_neural_embeddings() {
            return Ok(self.search(query, top_k));
        }

        let mut q_vec = embed_fn(query)?;
        if q_vec.len() != self.embed_dim {
            return Err(format!(
                "Query embedding dim {} does not match index embed_dim {}",
                q_vec.len(),
                self.embed_dim
            ));
        }
        l2_normalize(&mut q_vec);

        let (bm25_scores, query_idf_sum) = self.compute_bm25_scores(query);
        let mut scored: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(self.chunks.len());

        for i in 0..self.chunks.len() {
            let norm_bm25 = Self::normalize_bm25_absolute(bm25_scores[i], query_idf_sum);
            let dense = cosine_sim_slice(&q_vec, &self.neural_vectors[i]).max(0.0);
            let hybrid = 0.45 * norm_bm25 + 0.55 * dense;
            if hybrid > 0.01 {
                scored.push((i, hybrid, bm25_scores[i], dense));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored
            .into_iter()
            .take(top_k)
            .map(|(i, score, bm25_score, dense_score)| RagHit {
                chunk: self.chunks[i].clone(),
                score,
                bm25_score,
                dense_score,
            })
            .collect())
    }

    /// Split a multi-part question ("Explain A and B, and why C ...") into sub-queries so each part gets
    /// its own retrieval. Returns the full query first, then the parts (only parts with >= 3 words).
    fn sub_queries(query: &str) -> Vec<String> {
        let mut parts: Vec<String> = vec![query.to_string()];
        let lowered = query.replace('\n', " ");
        let mut pieces: Vec<String> = vec![lowered];
        for sep in [", and why ", " and why ", "; ", "? ", ", and how ", " and how ", ", and "] {
            pieces = pieces
                .iter()
                .flat_map(|p| p.split(sep).map(|s| s.to_string()).collect::<Vec<_>>())
                .collect();
        }
        for p in pieces {
            let p = p.trim().trim_end_matches(['?', '.']).to_string();
            if p.split_whitespace().count() >= 3 && !parts.contains(&p) {
                parts.push(p);
            }
        }
        parts
    }

    /// Format top-k retrieved chunks into a compact context block for prompt augmentation.
    pub fn format_context(&self, query: &str, top_k: usize, max_total_chars: usize) -> String {
        self.format_context_min(query, top_k, max_total_chars, 0.0).0
    }

    /// Like [`format_context`](Self::format_context), but returns an empty context when the best hit
    /// scores below `min_score` (so off-topic questions get no injected context). Also returns the best
    /// hit score for logging / threshold calibration.
    pub fn format_context_min(
        &self,
        query: &str,
        top_k: usize,
        max_total_chars: usize,
        min_score: f32,
    ) -> (String, f32) {
        // Retrieve separately for each part of a multi-part question, then interleave the ranked lists
        // round-robin so every part is represented. Keep at most 2 chunks per source file so one long
        // document cannot fill every slot.
        let subs = Self::sub_queries(query);
        let lists: Vec<Vec<RagHit>> = subs.iter().map(|q| self.search(q, (top_k * 4).max(16))).collect();
        let best = lists.iter().filter_map(|l| l.first()).map(|h| h.score).fold(0.0f32, f32::max);
        if lists.iter().all(|l| l.is_empty()) || best < min_score {
            return (String::new(), best);
        }
        let mut per_source: HashMap<String, usize> = HashMap::new();
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut hits = Vec::with_capacity(top_k);
        let max_len = lists.iter().map(Vec::len).max().unwrap_or(0);
        'outer: for rank in 0..max_len {
            for l in &lists {
                let Some(hit) = l.get(rank) else { continue };
                if min_score > 0.0 && hit.score < min_score {
                    continue;
                }
                if seen.contains(&hit.chunk.id) {
                    continue;
                }
                let cnt = per_source.entry(hit.chunk.source.clone()).or_insert(0);
                if *cnt >= 2 {
                    continue;
                }
                *cnt += 1;
                seen.insert(hit.chunk.id);
                hits.push(hit.clone());
                if hits.len() >= top_k {
                    break 'outer;
                }
            }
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
        (out, best)
    }

    /// Serializes the index to a binary `HSFRAG01` (hashed-only) or `HSFRAG02` (neural embeddings) file.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        let has_neural = self.has_neural_embeddings();
        if has_neural {
            w.write_all(RAG_MAGIC_V2).map_err(|e| e.to_string())?;
            write_u32(&mut w, self.chunks.len() as u32)?;
            write_u32(&mut w, self.embed_dim as u32)?;
        } else {
            w.write_all(RAG_MAGIC).map_err(|e| e.to_string())?;
            write_u32(&mut w, self.chunks.len() as u32)?;
        }
        for c in &self.chunks {
            write_str(&mut w, &c.source)?;
            write_str(&mut w, &c.kind)?;
            write_str(&mut w, &c.symbol)?;
            write_u32(&mut w, c.start_line as u32)?;
            write_u32(&mut w, c.end_line as u32)?;
            write_str(&mut w, &c.text)?;
        }
        if has_neural {
            for vec in &self.neural_vectors {
                for &v in vec {
                    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
        w.flush().map_err(|e| e.to_string())
    }

    /// Loads an `HSFRAG01` or `HSFRAG02` index file from `path` and rebuilds its in-memory postings and vectors.
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Failed to open RAG index {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        let is_v2 = if &magic == RAG_MAGIC {
            false
        } else if &magic == RAG_MAGIC_V2 {
            true
        } else {
            return Err("Invalid RAG index header (expected HSFRAG01 or HSFRAG02)".into());
        };
        let count = read_u32(&mut r)? as usize;
        if count > MAX_RAG_CHUNKS {
            return Err(format!("RAG index chunk count {count} exceeds limit"));
        }
        let embed_dim = if is_v2 {
            let d = read_u32(&mut r)? as usize;
            if d > MAX_NEURAL_EMBED_DIM {
                return Err(format!("RAG index embed_dim {d} exceeds limit"));
            }
            d
        } else {
            0
        };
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
        let mut idx = Self::from_chunks(chunks);
        if is_v2 && embed_dim > 0 {
            let mut neural_vectors = Vec::with_capacity(count);
            let mut buf = [0u8; 4];
            for _ in 0..count {
                let mut vec = Vec::with_capacity(embed_dim);
                for _ in 0..embed_dim {
                    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
                    vec.push(f32::from_le_bytes(buf));
                }
                neural_vectors.push(vec);
            }
            idx.embed_dim = embed_dim;
            idx.neural_vectors = neural_vectors;
        }
        Ok(idx)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_context_caps_two_chunks_per_source() {
        let dir = std::env::temp_dir().join(format!("hsf_rag_div_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // One long doc about kalloc_type (many chunks) and one short doc about kfd PUAF.
        let mut long = String::new();
        for i in 0..12 {
            long.push_str(&format!("Section {i}: kalloc_type zone heap isolation kalloc_type zone.\n\n"));
            long.push_str(&"padding text for chunking. ".repeat(20));
            long.push_str("\n\n");
        }
        std::fs::write(dir.join("sear_kalloc_type.md"), long).unwrap();
        std::fs::write(dir.join("kfd_readme.md"), "kfd uses PUAF physical use-after-free to bypass kalloc_type zone isolation.").unwrap();
        let idx = RagIndex::build_from_path(&dir, 400).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let ctx = idx.format_context("kalloc_type zone isolation and kfd PUAF", 6, 20_000);
        assert!(ctx.contains("kfd_readme.md"), "second source must be retrieved:\n{ctx}");
        assert!(ctx.matches("sear_kalloc_type.md").count() <= 2, "at most 2 chunks per file:\n{ctx}");
    }

    #[test]
    fn test_format_context_multi_part_question_covers_each_part() {
        let dir = std::env::temp_dir().join(format!("hsf_rag_multi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Many strong matches for the first half of the question...
        for i in 0..6 {
            std::fs::write(
                dir.join(format!("heap_{i}.md")),
                format!("kalloc_type ipc_kmsg data submap splitting heap UAF type confusion primitives note {i}."),
            )
            .unwrap();
        }
        // ...and one document for the second half.
        std::fs::write(dir.join("kfd_puaf.md"), "A PUAF is a physical use-after-free: a dangling PTE to a freed physical page, as used by kfd.").unwrap();
        let idx = RagIndex::build_from_path(&dir, 400).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let q = "Explain how kalloc_type and ipc_kmsg data-submap splitting neutralize classic XNU heap UAF/type-confusion primitives, and why a PUAF (like in kfd) bypasses kalloc_type";
        let ctx = idx.format_context(q, 4, 20_000);
        assert!(ctx.contains("kfd_puaf.md"), "the PUAF part of the question must get its own retrieval:\n{ctx}");
        // Relevance threshold: an off-topic question gets no context; an on-topic one does.
        let (on, best_on) = idx.format_context_min(q, 4, 20_000, 0.2);
        assert!(!on.is_empty() && best_on >= 0.2, "on-topic best={best_on}");
        let (off, best_off) = idx.format_context_min("Read Cargo.toml and list workspace crates", 4, 20_000, best_on);
        assert!(off.is_empty(), "off-topic must be filtered (best={best_off}, threshold={best_on})");
    }

    #[test]
    fn test_absolute_bm25_calibration_prevents_off_topic_inflation() {
        let chunks = vec![
            RagChunk {
                id: 0,
                source: "xnu_heap.md".into(),
                kind: "doc".into(),
                symbol: "kalloc_type".into(),
                start_line: 1,
                end_line: 10,
                text: "kalloc_type isolates XNU kernel heap allocations into typed zones to mitigate use-after-free and type confusion. Also check the file header.".into(),
            },
            RagChunk {
                id: 1,
                source: "ipc_kmsg.md".into(),
                kind: "doc".into(),
                symbol: "ipc_kmsg".into(),
                start_line: 1,
                end_line: 10,
                text: "ipc_kmsg data-submap splitting separates kernel pointers from user-controlled message buffers in Mach IPC.".into(),
            },
            RagChunk {
                id: 2,
                source: "pac.md".into(),
                kind: "doc".into(),
                symbol: "pac".into(),
                start_line: 1,
                end_line: 10,
                text: "Pointer Authentication Codes (PAC) sign kernel pointers on Apple Silicon with cryptographic keys.".into(),
            },
        ];
        let idx = RagIndex::from_chunks(chunks);

        let on_hits = idx.search("kalloc_type XNU heap type confusion", 3);
        assert!(!on_hits.is_empty());
        assert_eq!(on_hits[0].chunk.source, "xnu_heap.md");
        assert!(
            on_hits[0].score > 0.50,
            "on-topic query should score high (got {:.3})",
            on_hits[0].score
        );

        // Shares only one generic word ("file") + stopwords with chunk 0; all key query terms are OOV.
        let off_hits = idx.search("Write a Python script to parse a CSV file and plot a bar chart", 3);
        let best_off = off_hits.first().map(|h| h.score).unwrap_or(0.0);
        assert!(
            best_off < 0.30,
            "off-topic query must not inflate via max_bm25 (got {best_off:.3}, on_topic={:.3})",
            on_hits[0].score
        );
        assert!(
            on_hits[0].score - best_off > 0.30,
            "expected wide calibrated margin between on-topic ({:.3}) and off-topic ({best_off:.3})",
            on_hits[0].score
        );

        // Secondary low-scoring hits must also be dropped when min_score filters them out.
        let (ctx, _) = idx.format_context_min(
            "kalloc_type XNU heap type confusion",
            3,
            20_000,
            0.40,
        );
        assert!(ctx.contains("xnu_heap.md"));
        assert!(!ctx.contains("pac.md"), "unrelated secondary chunk should be filtered below min_score:\n{ctx}");
    }

    #[test]
    fn test_neural_rag_roundtrip_and_semantic_beats_lexical_mismatch() {
        // Chunk 0: shares lexical keyword "lock" with the query, but is about an unrelated topic (door latch).
        // Chunk 1: zero lexical overlap with query "mutex lock", but semantically matches concurrency synchronization.
        let chunks = vec![
            RagChunk {
                id: 0,
                source: "hardware.md".into(),
                kind: "doc".into(),
                symbol: "door_latch".into(),
                start_line: 1,
                end_line: 3,
                text: "Mechanical lock cylinder with brass pins and deadbolt keyway.".into(),
            },
            RagChunk {
                id: 1,
                source: "sync.rs".into(),
                kind: "code".into(),
                symbol: "critical_section".into(),
                start_line: 10,
                end_line: 15,
                text: "Atomic spin guard preventing concurrent thread data races.".into(),
            },
        ];

        // Deterministic mock neural embedder mapping concurrency concepts to axis 0 and hardware to axis 1.
        let embed_fn = |text: &str| -> Result<Vec<f32>, String> {
            let low = text.to_lowercase();
            if low.contains("atomic") || low.contains("thread") || low.contains("mutex") || low.contains("synchroniz") {
                Ok(vec![0.99, 0.05, 0.0, 0.0])
            } else {
                Ok(vec![0.0, 0.99, 0.05, 0.0])
            }
        };

        let idx = RagIndex::build_with_embedder(chunks, embed_fn).expect("build_with_embedder");
        assert!(idx.has_neural_embeddings());
        assert_eq!(idx.embed_dim(), 4);

        // Save -> Load round-trip (HSFRAG02)
        let tmp = std::env::temp_dir().join(format!(
            "helium_neural_rag_test_{}.hsfrag",
            std::process::id()
        ));
        idx.save(&tmp).expect("save neural rag");
        let loaded = RagIndex::load(&tmp).expect("load neural rag");
        let _ = fs::remove_file(&tmp);

        assert!(loaded.has_neural_embeddings());
        assert_eq!(loaded.embed_dim(), 4);
        assert_eq!(loaded.chunks.len(), 2);

        // Query has lexical overlap with chunk 0 ("lock") but semantic match with chunk 1 ("mutex").
        let hits = loaded
            .search_with_embedder("mutex lock", embed_fn, 2)
            .expect("search_with_embedder");
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].chunk.source, "sync.rs",
            "expected semantic match (sync.rs) to beat lexical-only mismatch (hardware.md), got: {:?}",
            hits.iter().map(|h| (&h.chunk.source, h.score, h.bm25_score, h.dense_score)).collect::<Vec<_>>()
        );
        assert!(hits[0].dense_score > 0.95);

        // Backwards compatibility: hashed-only index saves as HSFRAG01 and still loads cleanly.
        let v1_idx = RagIndex::from_chunks(loaded.chunks.clone());
        assert!(!v1_idx.has_neural_embeddings());
        assert_eq!(v1_idx.embed_dim(), 0);
        let tmp_v1 = std::env::temp_dir().join(format!(
            "helium_v1_rag_test_{}.hsfrag",
            std::process::id()
        ));
        v1_idx.save(&tmp_v1).expect("save v1 rag");
        let loaded_v1 = RagIndex::load(&tmp_v1).expect("load v1 rag");
        let _ = fs::remove_file(&tmp_v1);
        assert!(!loaded_v1.has_neural_embeddings());
        assert_eq!(loaded_v1.chunks.len(), 2);
    }
}
