//! Parallel, disk-frugal streaming conversion of a HuggingFace Qwen3-MoE checkpoint to `.hsfq`.
//!
//! The output is byte-identical to [`crate::weights::convert_hf_to_hsfq_serial`]: tensors are produced in the
//! canonical order (embed, layer 0..L-1, norm, lm_head) and written sequentially, but each *group* of
//! consecutive canonical tensors (bounded by count and f32 bytes) is read + NF4-quantized on `jobs` threads.
//!
//! Remote checkpoints ([`convert_from_fetcher`]) are downloaded shard by shard through a [`Fetcher`] (the
//! curl-based [`crate::hub::HfHub`] in production, an in-process fake in tests):
//!
//! 1. `config.json` + `model.safetensors.index.json` are fetched first. From the index `weight_map` and the
//!    canonical order the planner ([`plan_stream`]) maps every canonical tensor to its source tensor (per-expert
//!    name, or the transformers-v5 fused `mlp.experts.gate_up_proj` / `down_proj`) and shard, rejects
//!    checkpoints with unexpected tensors BEFORE downloading anything, orders shards by first use and computes
//!    each shard's last use (shards need not be ordered by layer; e.g. Qwen3 puts layer-0 experts in shard 1 and
//!    `model.norm` / `lm_head` in the last shard, and a shard needed again later is simply kept).
//! 2. Download workers (`dl_jobs`) fetch shards in first-use order, at most `prefetch` shards beyond the ones
//!    the current group needs, so download overlaps quantization.
//! 3. After the last canonical tensor of a shard is written, its file is deleted (`delete_shards`).
//!
//! Peak disk ≈ `.hsfq` + (shards live across the current position) + `prefetch` shards.

use crate::config::Qwen3MoeConfig;
use crate::st::{bytes_to_bf16, bytes_to_f32, Dtype, StFile, StWriter};
use crate::weights::{canonical_tensors, check_finite, hsfq_plan, Linear, LinearFormat, TensorKind, WeightQuantFormat, WeightStore};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Downloads one repo file to a local path (complete file or error). Must be callable from several threads.
pub trait Fetcher: Sync {
    fn fetch(&self, file: &str, dest: &Path) -> Result<(), String>;
}

/// Streaming-conversion options.
#[derive(Clone, Debug)]
pub struct StreamOpts {
    pub fmt: LinearFormat,
    /// Quantization threads (0 = all cores).
    pub jobs: usize,
    /// Shards downloaded ahead of the ones currently needed.
    pub prefetch: usize,
    /// Parallel shard downloads.
    pub dl_jobs: usize,
    /// Max f32 bytes held by one parallel group (bounds RAM: about 2x this).
    pub group_bytes: usize,
    /// Delete a downloaded shard as soon as its last tensor is written.
    pub delete_shards: bool,
    /// Progress lines on stderr.
    pub verbose: bool,
}

impl Default for StreamOpts {
    fn default() -> Self {
        Self { fmt: LinearFormat::Nf4, jobs: 0, prefetch: 2, dl_jobs: 2, group_bytes: 4 << 30, delete_shards: true, verbose: false }
    }
}

impl StreamOpts {
    /// Set the 4-bit weight quantization format (`Nf4` or `MxFp4`).
    pub fn with_quant(mut self, quant: WeightQuantFormat) -> Self {
        self.fmt = quant.to_linear_format();
        self
    }
}

/// What happened during a conversion.
#[derive(Clone, Debug, Default)]
pub struct StreamReport {
    pub bytes_written: u64,
    pub shards: usize,
    /// Max number of shard files present at once (downloaded or downloading, not yet deleted).
    pub peak_resident_shards: usize,
    /// Max total bytes of downloaded shard files present at once.
    pub peak_resident_bytes: u64,
    pub secs: f64,
    /// Seconds the converter waited for downloads.
    pub wait_secs: f64,
}

/// Where a canonical tensor comes from.
#[derive(Clone, Debug)]
pub struct SourceRef {
    /// Tensor name on disk (canonical, or fused expert tensor).
    pub tensor: String,
    /// For fused experts: (expert index, part 0=gate 1=up 2=down).
    pub fused: Option<(usize, usize)>,
    pub shard: String,
}

/// Shard schedule for a checkpoint (from the index only, nothing downloaded).
#[derive(Clone, Debug)]
pub struct StreamPlan {
    pub sources: Vec<SourceRef>,
    /// Shards in first-use order.
    pub order: Vec<String>,
    /// Shard -> (first, last) canonical index using it.
    pub span: HashMap<String, (usize, usize)>,
    /// Max number of shards whose [first, last] span contains a canonical position (live set, no prefetch).
    pub max_live: usize,
}

impl StreamPlan {
    pub fn ordinal(&self, shard: &str) -> usize {
        self.order.iter().position(|s| s == shard).unwrap_or(usize::MAX)
    }
}

/// Build the shard schedule from a `weight_map` (tensor -> shard file).
pub fn plan_stream(cfg: &Qwen3MoeConfig, weight_map: &BTreeMap<String, String>) -> Result<StreamPlan, String> {
    let canon = canonical_tensors(cfg);
    let mut sources = Vec::with_capacity(canon.len());
    let mut used: BTreeSet<&str> = BTreeSet::new();
    for (name, _) in &canon {
        let src = if let Some(sh) = weight_map.get(name) {
            SourceRef { tensor: name.clone(), fused: None, shard: sh.clone() }
        } else if let Some((prefix, rest)) = name.split_once(".mlp.experts.") {
            let mut it = rest.splitn(2, '.');
            let e: usize = it.next().and_then(|s| s.parse().ok()).ok_or_else(|| format!("bad expert name {name}"))?;
            let (fused, part) = match it.next().unwrap_or("") {
                "gate_proj.weight" => (format!("{prefix}.mlp.experts.gate_up_proj"), 0),
                "up_proj.weight" => (format!("{prefix}.mlp.experts.gate_up_proj"), 1),
                "down_proj.weight" => (format!("{prefix}.mlp.experts.down_proj"), 2),
                _ => return Err(format!("tensor {name} not in the checkpoint index")),
            };
            let sh = weight_map.get(&fused).ok_or_else(|| format!("tensor '{name}' not in the checkpoint index (neither per-expert nor fused '{fused}')"))?;
            SourceRef { tensor: fused, fused: Some((e, part)), shard: sh.clone() }
        } else {
            return Err(format!("tensor '{name}' not in the checkpoint index"));
        };
        sources.push(src);
    }
    for s in &sources {
        used.insert(s.tensor.as_str());
    }
    let unused: Vec<&String> = weight_map
        .keys()
        .filter(|k| {
            !used.contains(k.as_str())
                && !k.ends_with("rotary_emb.inv_freq")
                && !(cfg.tie_word_embeddings && k.as_str() == "lm_head.weight")
        })
        .collect();
    if !unused.is_empty() {
        return Err(format!(
            "checkpoint contains {} unexpected tensors (unsupported architecture feature?), e.g. {:?}",
            unused.len(),
            &unused[..unused.len().min(5)]
        ));
    }
    let mut span: HashMap<String, (usize, usize)> = HashMap::new();
    let mut order = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        match span.get_mut(&s.shard) {
            Some(sp) => sp.1 = i,
            None => {
                span.insert(s.shard.clone(), (i, i));
                order.push(s.shard.clone());
            }
        }
    }
    // live-set size along the canonical order (sweep over span endpoints)
    let mut ev: Vec<(usize, i32)> = Vec::new();
    for &(a, b) in span.values() {
        ev.push((a, 1));
        ev.push((b + 1, -1));
    }
    ev.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    let (mut cur, mut max_live) = (0i32, 0i32);
    for (_, d) in ev {
        cur += d;
        max_live = max_live.max(cur);
    }
    Ok(StreamPlan { sources, order, span, max_live: max_live as usize })
}

/// Parse `model.safetensors.index.json` into its weight map (refusing path-like shard names).
pub fn parse_index(text: &str) -> Result<BTreeMap<String, String>, String> {
    let v = helium_core::json::parse_json(text)?;
    let wm = v.get("weight_map").and_then(|w| w.as_obj()).ok_or("model.safetensors.index.json: missing weight_map")?;
    let mut m = BTreeMap::new();
    for (k, f) in wm {
        let f = f.as_str().ok_or("weight_map value must be a string")?;
        if f.contains('/') || f.contains('\\') || f.contains("..") || f.is_empty() {
            return Err(format!("weight_map: refusing suspicious shard path '{f}'"));
        }
        m.insert(k.clone(), f.to_string());
    }
    Ok(m)
}

/// `metadata.total_size` of an index (bytes), if present.
pub fn index_total_size(text: &str) -> Option<u64> {
    let v = helium_core::json::parse_json(text).ok()?;
    v.get("metadata")?.get("total_size")?.as_f64().map(|x| x as u64)
}

// ------------------------------------------------------------------------------------------------ download state

struct DlState {
    next: usize,
    done: Vec<bool>,
    deleted: Vec<bool>,
    need_upto: usize,
    resident: usize,
    resident_bytes: u64,
    peak: usize,
    peak_bytes: u64,
    failed: Option<String>,
    stop: bool,
}

struct Shared {
    st: Mutex<DlState>,
    cv: Condvar,
}

/// Where shard files live and how they arrive.
enum Store<'a> {
    Local(PathBuf),
    Remote { dir: PathBuf, fetcher: &'a dyn Fetcher },
}

impl Store<'_> {
    fn path(&self, shard: &str) -> PathBuf {
        match self {
            Store::Local(d) | Store::Remote { dir: d, .. } => d.join(shard),
        }
    }
}

enum Produced {
    Nf4(Vec<u8>, Vec<f32>),
    MxFp4(Vec<u8>, Vec<u8>),
    F32(Vec<f32>),
    U16(Vec<u16>),
}

fn read_source_f32(files: &HashMap<String, Arc<StFile>>, s: &SourceRef, name: &str, expect: &[usize]) -> Result<Vec<f32>, String> {
    let f = files.get(&s.shard).ok_or_else(|| format!("shard {} not open", s.shard))?;
    let info = f.info(&s.tensor).ok_or_else(|| format!("tensor {} missing from shard {} (index out of date?)", s.tensor, s.shard))?.clone();
    let numel: usize = expect.iter().product();
    let d = match s.fused {
        None => {
            if info.shape != expect {
                return Err(format!("tensor {name}: shape {:?}, expected {expect:?}", info.shape));
            }
            f.read_f32(&s.tensor)?
        }
        Some((e, part)) => {
            let (o, i) = (expect[0], expect[1]);
            let rows = if part == 2 { o } else { 2 * o };
            if info.shape.len() != 3 || info.shape[1] != rows || info.shape[2] != i || e >= info.shape[0] {
                return Err(format!("fused tensor {}: shape {:?} incompatible with {name}", s.tensor, info.shape));
            }
            let per_expert = rows * i;
            let off = e * per_expert + if part == 1 { o * i } else { 0 };
            f.read_f32_range(&s.tensor, off, numel)?
        }
    };
    check_finite(name, &d)?;
    Ok(d)
}

fn produce(files: &HashMap<String, Arc<StFile>>, s: &SourceRef, name: &str, kind: &TensorKind, fmt: LinearFormat) -> Result<Produced, String> {
    Ok(match kind {
        TensorKind::Linear { out, inp } => {
            let d = read_source_f32(files, s, name, &[*out, *inp])?;
            let l: Linear = Linear::from_f32(&d, *out, *inp, fmt)?;
            match l.w {
                WeightStore::Nf4(q) => Produced::Nf4(q.codes, q.absmax),
                WeightStore::MxFp4(q) => Produced::MxFp4(q.codes, q.scales),
                WeightStore::Bf16(b) => Produced::U16(b),
                WeightStore::F32(f) => Produced::F32(f),
            }
        }
        TensorKind::Bias { dim } | TensorKind::Norm { dim } => Produced::F32(read_source_f32(files, s, name, &[*dim])?),
        TensorKind::Bf16 { rows, cols } => {
            let f = files.get(&s.shard).ok_or_else(|| format!("shard {} not open", s.shard))?;
            let info = f.info(&s.tensor).ok_or_else(|| format!("tensor {name} missing from shard {}", s.shard))?.clone();
            if info.shape != [*rows, *cols] {
                return Err(format!("tensor {name}: shape {:?}, expected [{rows}, {cols}]", info.shape));
            }
            let raw = f.read_bytes(&s.tensor)?;
            if info.dtype != Dtype::BF16 {
                check_finite(name, &bytes_to_f32(&raw, info.dtype)?)?;
            }
            Produced::U16(bytes_to_bf16(&raw, info.dtype)?)
        }
    })
}

fn kind_numel(k: &TensorKind) -> usize {
    match *k {
        TensorKind::Linear { out, inp } => out * inp,
        TensorKind::Bias { dim } | TensorKind::Norm { dim } => dim,
        TensorKind::Bf16 { rows, cols } => rows * cols,
    }
}

/// Core: convert with a known config + weight map from `store` into `out`.
fn convert_core(cfg: &Qwen3MoeConfig, wm: &BTreeMap<String, String>, store: &Store, out: &Path, o: &StreamOpts) -> Result<StreamReport, String> {
    let t0 = Instant::now();
    let plan = plan_stream(cfg, wm)?;
    let canon = canonical_tensors(cfg);
    let n_sh = plan.order.len();
    let jobs = if o.jobs == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) } else { o.jobs }.max(1);
    // groups of consecutive canonical tensors
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0;
    let mut bytes = 0usize;
    for (i, (_, k)) in canon.iter().enumerate() {
        let b = kind_numel(k) * 4;
        if i > start && (i - start >= jobs * 4 || bytes + b > o.group_bytes) {
            groups.push(start..i);
            start = i;
            bytes = 0;
        }
        bytes += b;
    }
    groups.push(start..canon.len());
    if o.verbose {
        eprintln!("[convert] {} tensors in {} groups, {} shards (max {} live at once), {jobs} threads", canon.len(), groups.len(), n_sh, plan.max_live);
    }
    let remote = matches!(store, Store::Remote { .. });
    let shared = Shared {
        st: Mutex::new(DlState {
            next: 0,
            done: vec![!remote; n_sh],
            deleted: vec![false; n_sh],
            need_upto: 0,
            resident: 0,
            resident_bytes: 0,
            peak: 0,
            peak_bytes: 0,
            failed: None,
            stop: false,
        }),
        cv: Condvar::new(),
    };
    let (plan_ref, shared_ref) = (&plan, &shared);
    let mut rep = StreamReport { shards: n_sh, ..Default::default() };
    let result = std::thread::scope(|sc| -> Result<(), String> {
        if let Store::Remote { fetcher, .. } = store {
            for _ in 0..o.dl_jobs.max(1) {
                sc.spawn(move || loop {
                    let j = {
                        let mut g = shared_ref.st.lock().unwrap();
                        loop {
                            if g.stop || g.failed.is_some() || g.next >= n_sh {
                                return;
                            }
                            if g.next <= g.need_upto + o.prefetch {
                                break;
                            }
                            g = shared_ref.cv.wait(g).unwrap();
                        }
                        let j = g.next;
                        g.next += 1;
                        g.resident += 1;
                        g.peak = g.peak.max(g.resident);
                        j
                    };
                    let sh = &plan_ref.order[j];
                    let dest = store.path(sh);
                    let tf = Instant::now();
                    let r = if dest.is_file() && StFile::open(&dest).is_ok() { Ok(()) } else { fetcher.fetch(sh, &dest) };
                    let sz = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
                    let mut g = shared_ref.st.lock().unwrap();
                    match r {
                        Ok(()) => {
                            g.done[j] = true;
                            g.resident_bytes += sz;
                            g.peak_bytes = g.peak_bytes.max(g.resident_bytes);
                            if o.verbose {
                                eprintln!("[convert] fetched {sh} ({:.2} GB, {:.1}s, {:.0} MB/s)", sz as f64 / 1e9, tf.elapsed().as_secs_f64(), sz as f64 / 1e6 / tf.elapsed().as_secs_f64().max(1e-3));
                            }
                        }
                        Err(e) => g.failed = Some(format!("download {sh}: {e}")),
                    }
                    shared_ref.cv.notify_all();
                });
            }
        }
        // make sure workers exit on every path
        struct StopGuard<'s>(&'s Shared);
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                if let Ok(mut g) = self.0.st.lock() {
                    g.stop = true;
                }
                self.0.cv.notify_all();
            }
        }
        let _guard = StopGuard(shared_ref);

        let (hplan, meta) = hsfq_plan(cfg, o.fmt);
        let mut w = StWriter::create(out, hplan, &meta)?;
        let mut files: HashMap<String, Arc<StFile>> = HashMap::new();
        let mut written = 0usize;
        for g in &groups {
            // shards this group needs
            let need: BTreeSet<usize> = g.clone().map(|i| plan.ordinal(&plan.sources[i].shard)).collect();
            let maxo = *need.iter().max().unwrap();
            let tw = Instant::now();
            {
                let mut st = shared.st.lock().unwrap();
                st.need_upto = st.need_upto.max(maxo);
                shared.cv.notify_all();
                while !need.iter().all(|&j| st.done[j]) {
                    if let Some(e) = &st.failed {
                        return Err(e.clone());
                    }
                    st = shared.cv.wait(st).unwrap();
                }
            }
            rep.wait_secs += tw.elapsed().as_secs_f64();
            for &j in &need {
                let sh = &plan.order[j];
                if !files.contains_key(sh) {
                    files.insert(sh.clone(), Arc::new(StFile::open(&store.path(sh))?));
                }
            }
            // parallel read + quantize
            let idx: Vec<usize> = g.clone().collect();
            let slots: Vec<Mutex<Option<Result<Produced, String>>>> = idx.iter().map(|_| Mutex::new(None)).collect();
            let next = AtomicUsize::new(0);
            let files_ref = &files;
            std::thread::scope(|s2| {
                for _ in 0..jobs.min(idx.len()) {
                    s2.spawn(|| loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= idx.len() {
                            break;
                        }
                        let i = idx[k];
                        let (name, kind) = &canon[i];
                        let r = produce(files_ref, &plan.sources[i], name, kind, o.fmt);
                        *slots[k].lock().unwrap() = Some(r);
                    });
                }
            });
            for (k, &i) in idx.iter().enumerate() {
                let r = slots[k].lock().unwrap().take().ok_or("internal: missing result")??;
                let name = &canon[i].0;
                match r {
                    Produced::Nf4(codes, absmax) => {
                        w.write(&format!("{name}.nf4"), &codes)?;
                        w.write_f32(&format!("{name}.absmax"), &absmax)?;
                    }
                    Produced::MxFp4(codes, scales) => {
                        w.write(&format!("{name}.mxfp4"), &codes)?;
                        w.write(&format!("{name}.e8m0"), &scales)?;
                    }
                    Produced::F32(v) => w.write_f32(name, &v)?,
                    Produced::U16(v) => w.write_u16(name, &v)?,
                }
                written += 1;
                // release shards whose last use was this tensor
                let sh = &plan.sources[i].shard;
                if plan.span[sh].1 == i {
                    files.remove(sh);
                    if remote && o.delete_shards {
                        let p = store.path(sh);
                        let sz = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                        std::fs::remove_file(&p).map_err(|e| format!("delete {}: {e}", p.display()))?;
                        let mut st = shared.st.lock().unwrap();
                        let j = plan.ordinal(sh);
                        st.deleted[j] = true;
                        st.resident -= 1;
                        st.resident_bytes = st.resident_bytes.saturating_sub(sz);
                        shared.cv.notify_all();
                    }
                }
            }
            if o.verbose {
                let st = shared.st.lock().unwrap();
                eprintln!(
                    "[convert] {written}/{} tensors ({:.0}s, waited {:.0}s for downloads, {} shards on disk)",
                    canon.len(),
                    t0.elapsed().as_secs_f64(),
                    rep.wait_secs,
                    st.resident
                );
            }
        }
        w.finish()?;
        Ok(())
    });
    result?;
    let st = shared.st.lock().unwrap();
    rep.peak_resident_shards = st.peak;
    rep.peak_resident_bytes = st.peak_bytes;
    rep.bytes_written = std::fs::metadata(out).map_err(|e| e.to_string())?.len();
    rep.secs = t0.elapsed().as_secs_f64();
    Ok(rep)
}

/// Parallel conversion of a local checkpoint directory (index or single `model.safetensors`); nothing deleted.
pub fn convert_local_dir(dir: &Path, out: &Path, o: &StreamOpts) -> Result<StreamReport, String> {
    let cfg = Qwen3MoeConfig::from_file(&dir.join("config.json"))?;
    let idx = dir.join("model.safetensors.index.json");
    let wm = if idx.is_file() {
        parse_index(&std::fs::read_to_string(&idx).map_err(|e| e.to_string())?)?
    } else {
        single_file_map(&dir.join("model.safetensors"))?
    };
    convert_core(&cfg, &wm, &Store::Local(dir.to_path_buf()), out, o)
}

fn single_file_map(p: &Path) -> Result<BTreeMap<String, String>, String> {
    let f = StFile::open(p)?;
    Ok(f.tensors.keys().map(|k| (k.clone(), "model.safetensors".to_string())).collect())
}

/// Download (through `fetcher`) and convert a remote checkpoint. `download_dir` receives `config.json`, the
/// index and the shards (deleted as they are consumed when `o.delete_shards`). Returns the report and the
/// config. A checkpoint without an index (single `model.safetensors`) is downloaded whole first.
pub fn convert_from_fetcher(fetcher: &dyn Fetcher, download_dir: &Path, out: &Path, o: &StreamOpts) -> Result<(StreamReport, Qwen3MoeConfig), String> {
    std::fs::create_dir_all(download_dir).map_err(|e| format!("{}: {e}", download_dir.display()))?;
    let cfg_p = download_dir.join("config.json");
    fetcher.fetch("config.json", &cfg_p)?;
    let cfg = Qwen3MoeConfig::from_file(&cfg_p)?;
    if let Err(e) = crate::gpu::check_supported(&cfg) {
        eprintln!("[convert] warning: the GPU runtime will not load this model: {e}");
    }
    let idx_p = download_dir.join("model.safetensors.index.json");
    let wm = match fetcher.fetch("model.safetensors.index.json", &idx_p) {
        Ok(()) => parse_index(&std::fs::read_to_string(&idx_p).map_err(|e| e.to_string())?)?,
        Err(_) => {
            let p = download_dir.join("model.safetensors");
            if !(p.is_file() && StFile::open(&p).is_ok()) {
                fetcher.fetch("model.safetensors", &p)?;
            }
            single_file_map(&p)?
        }
    };
    // fail before downloading hundreds of GB if the checkpoint does not match the architecture
    let plan = plan_stream(&cfg, &wm)?;
    if o.verbose {
        eprintln!("[convert] plan: {} shards, at most {} live at once (+{} prefetched)", plan.order.len(), plan.max_live, o.prefetch);
    }
    let rep = convert_core(&cfg, &wm, &Store::Remote { dir: download_dir.to_path_buf(), fetcher }, out, o)?;
    Ok((rep, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{tiny_config_json, write_tiny_checkpoint, TinyCheckpointOpts};
    use crate::weights::convert_hf_to_hsfq_serial;
    use std::sync::atomic::AtomicUsize;

    fn tmp(n: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("helium_convert_{n}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Fake downloader over a local "repo" directory: copies files, sleeps a bit, records concurrency and the
    /// number of shard files simultaneously present in the download dir.
    struct FakeHub {
        repo: PathBuf,
        dl_dir: PathBuf,
        active: AtomicUsize,
        max_active: AtomicUsize,
        fetched: Mutex<Vec<String>>,
        max_on_disk: AtomicUsize,
        fail_on: Option<String>,
    }

    impl Fetcher for FakeHub {
        fn fetch(&self, file: &str, dest: &Path) -> Result<(), String> {
            if self.fail_on.as_deref() == Some(file) {
                return Err("simulated network failure".into());
            }
            let src = self.repo.join(file);
            if !src.is_file() {
                return Err(format!("404 {file}"));
            }
            let a = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(a, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(15));
            let part = dest.with_extension("part");
            std::fs::copy(&src, &part).map_err(|e| e.to_string())?;
            std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
            let on_disk = std::fs::read_dir(&self.dl_dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors")).count();
            self.max_on_disk.fetch_max(on_disk, Ordering::SeqCst);
            self.active.fetch_sub(1, Ordering::SeqCst);
            self.fetched.lock().unwrap().push(file.to_string());
            Ok(())
        }
    }

    /// Write a sharded fixture and rename its shards with a permutation (shard numbers no longer follow layers).
    fn shuffled_repo(dir: &Path, variant: u32, shards: usize, fused: bool) {
        write_tiny_checkpoint(dir, &tiny_config_json(variant), &TinyCheckpointOpts { shards, fused_experts: fused, ..Default::default() }).unwrap();
        let idx = std::fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap();
        let perm: Vec<usize> = (0..shards).map(|i| (i * 5 + 3) % shards).collect();
        let name = |i: usize| format!("model-{:05}-of-{:05}.safetensors", i + 1, shards);
        let mut new_idx = idx.clone();
        for i in 0..shards {
            std::fs::rename(dir.join(name(i)), dir.join(format!("tmp{i}"))).unwrap();
            new_idx = new_idx.replace(&format!("\"{}\"", name(i)), &format!("\"__S{}__\"", perm[i]));
        }
        for i in 0..shards {
            std::fs::rename(dir.join(format!("tmp{i}")), dir.join(name(perm[i]))).unwrap();
            new_idx = new_idx.replace(&format!("\"__S{}__\"", perm[i]), &format!("\"{}\"", name(perm[i])));
        }
        std::fs::write(dir.join("model.safetensors.index.json"), new_idx).unwrap();
    }

    #[test]
    fn streaming_matches_serial_and_deletes_shards() {
        for (variant, fused) in [(0u32, false), (1, true)] {
            let repo = tmp(&format!("repo{variant}"));
            shuffled_repo(&repo, variant, 7, fused);
            let serial = repo.join("serial.hsfq");
            convert_hf_to_hsfq_serial(&repo, &serial, LinearFormat::Nf4).unwrap();
            // local parallel path (also what convert_hf_to_hsfq uses)
            let par = repo.join("par.hsfq");
            let r = convert_local_dir(&repo, &par, &StreamOpts { jobs: 3, group_bytes: 64 << 10, ..Default::default() }).unwrap();
            assert_eq!(std::fs::read(&serial).unwrap(), std::fs::read(&par).unwrap(), "parallel != serial (variant {variant})");
            let n_sh: BTreeSet<String> = parse_index(&std::fs::read_to_string(repo.join("model.safetensors.index.json")).unwrap()).unwrap().into_values().collect();
            assert!(n_sh.len() >= 5);
            assert_eq!(r.shards, n_sh.len());
            // remote streaming path with deletion
            let dl = tmp(&format!("dl{variant}"));
            let hub = FakeHub { repo: repo.clone(), dl_dir: dl.clone(), active: AtomicUsize::new(0), max_active: AtomicUsize::new(0), fetched: Mutex::new(vec![]), max_on_disk: AtomicUsize::new(0), fail_on: None };
            let out = repo.join("stream.hsfq");
            let o = StreamOpts { jobs: 2, prefetch: 1, dl_jobs: 2, group_bytes: 32 << 10, delete_shards: true, verbose: false, ..Default::default() };
            let (rep, _) = convert_from_fetcher(&hub, &dl, &out, &o).unwrap();
            assert_eq!(std::fs::read(&serial).unwrap(), std::fs::read(&out).unwrap(), "streamed != serial (variant {variant})");
            // every shard fetched exactly once, all deleted afterwards
            let fetched = hub.fetched.lock().unwrap().clone();
            let shard_fetches: Vec<&String> = fetched.iter().filter(|f| f.ends_with(".safetensors")).collect();
            assert_eq!(shard_fetches.len(), n_sh.len());
            let left: Vec<String> = std::fs::read_dir(&dl).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".safetensors")).collect();
            assert!(left.is_empty(), "shards not deleted: {left:?}");
            // bounded residency: live set + prefetch window (+1 for the shard being needed next)
            let wm = parse_index(&std::fs::read_to_string(repo.join("model.safetensors.index.json")).unwrap()).unwrap();
            let cfg = Qwen3MoeConfig::from_json_str(&tiny_config_json(variant)).unwrap();
            let plan = plan_stream(&cfg, &wm).unwrap();
            let bound = plan.max_live + o.prefetch + 1;
            assert!(rep.peak_resident_shards <= bound, "peak {} > bound {bound}", rep.peak_resident_shards);
            assert!(hub.max_on_disk.load(Ordering::SeqCst) <= bound);
            assert!(hub.max_active.load(Ordering::SeqCst) <= 2);
            // the first-use order is respected and the lm_head/norm shard (sorted names: first file) is kept
            // until the end
            assert!(plan.max_live >= 2, "fixture should need a retained shard (max_live {})", plan.max_live);
        }
    }

    #[test]
    fn rejects_bad_checkpoints_before_downloading_shards() {
        let repo = tmp("bad");
        shuffled_repo(&repo, 0, 3, false);
        // an extra tensor in the index -> refused from the index alone
        let idx = std::fs::read_to_string(repo.join("model.safetensors.index.json")).unwrap();
        let bad = idx.replacen("\"weight_map\": {", "\"weight_map\": {\n    \"model.layers.0.mlp.shared_expert.gate_proj.weight\": \"model-00001-of-00003.safetensors\",", 1);
        std::fs::write(repo.join("model.safetensors.index.json"), bad).unwrap();
        let dl = tmp("bad_dl");
        let hub = FakeHub { repo: repo.clone(), dl_dir: dl.clone(), active: AtomicUsize::new(0), max_active: AtomicUsize::new(0), fetched: Mutex::new(vec![]), max_on_disk: AtomicUsize::new(0), fail_on: None };
        let e = convert_from_fetcher(&hub, &dl, &repo.join("x.hsfq"), &StreamOpts::default()).unwrap_err();
        assert!(e.contains("unexpected tensors"), "{e}");
        assert!(hub.fetched.lock().unwrap().iter().all(|f| !f.ends_with(".safetensors")), "no shard may be downloaded");
        // a failing download aborts cleanly with the error
        let repo2 = tmp("fail");
        shuffled_repo(&repo2, 0, 4, false);
        let dl2 = tmp("fail_dl");
        let hub2 = FakeHub { repo: repo2.clone(), dl_dir: dl2.clone(), active: AtomicUsize::new(0), max_active: AtomicUsize::new(0), fetched: Mutex::new(vec![]), max_on_disk: AtomicUsize::new(0), fail_on: Some("model-00003-of-00004.safetensors".into()) };
        let e = convert_from_fetcher(&hub2, &dl2, &repo2.join("x.hsfq"), &StreamOpts { prefetch: 3, ..Default::default() }).unwrap_err();
        assert!(e.contains("simulated network failure"), "{e}");
    }

    #[test]
    fn single_file_checkpoint_streams() {
        let repo = tmp("single");
        write_tiny_checkpoint(&repo, &tiny_config_json(0), &TinyCheckpointOpts { shards: 1, ..Default::default() }).unwrap();
        let serial = repo.join("s.hsfq");
        convert_hf_to_hsfq_serial(&repo, &serial, LinearFormat::Nf4).unwrap();
        let dl = tmp("single_dl");
        let hub = FakeHub { repo: repo.clone(), dl_dir: dl.clone(), active: AtomicUsize::new(0), max_active: AtomicUsize::new(0), fetched: Mutex::new(vec![]), max_on_disk: AtomicUsize::new(0), fail_on: None };
        let out = repo.join("o.hsfq");
        convert_from_fetcher(&hub, &dl, &out, &StreamOpts::default()).unwrap();
        assert_eq!(std::fs::read(&serial).unwrap(), std::fs::read(&out).unwrap());
    }

    #[test]
    fn plan_live_set_on_qwen3_layout() {
        // Qwen3-style layout: embed + layer-0 experts in shard 1, norm + lm_head in the last shard
        let cfg = Qwen3MoeConfig::from_json_str(&tiny_config_json(0)).unwrap();
        let mut wm = BTreeMap::new();
        for (i, (n, _)) in canonical_tensors(&cfg).iter().enumerate() {
            let sh = if n == "lm_head.weight" || n == "model.norm.weight" { 9 } else { 1 + i * 8 / canonical_tensors(&cfg).len() };
            wm.insert(n.clone(), format!("s{sh}"));
        }
        let p = plan_stream(&cfg, &wm).unwrap();
        assert_eq!(p.order.first().map(|s| s.as_str()), Some("s1"));
        assert_eq!(p.order.last().map(|s| s.as_str()), Some("s9"));
        assert!(p.max_live <= 2);
    }
}
