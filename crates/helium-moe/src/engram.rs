//! DeepSeek-V4 Engram Conditional Memory Module (`mmap`-backed, zero-VRAM, $O(1)$ N-gram lookup).
//!
//! Architecture:
//! - Multi-head deterministic N-gram hashing (`SplitMix64` + odd polynomial mixing) mapping
//!   token N-grams `(t_{i-n+1}, ..., t_i)` for each order `n` and head `h` into a host-RAM /
//!   `mmap`-backed embedding table (`[num_tables, table_size, engram_dim]`) with zero GPU VRAM.
//! - Binary `.engram` file format (`"HSFENGR1"` 64-byte header + raw `F32`/`F16`/`BF16` weights)
//!   mapped read-only via zero-copy POSIX `mmap` + `madvise(MADV_RANDOM)` and `munmap` on `Drop`.
//! - Per-layer context-aware gating (`EngramLayer`):
//!   1. `k_t = W_k e_t`, `v_t = W_v e_t`
//!   2. `alpha_t = sigmoid(dot(RMSNorm(h_t), RMSNorm(k_t)) / sqrt(hidden_size))`
//!   3. `v_gated = alpha_t * v_t`
//!   4. Optional short causal depthwise `Conv1d` + `SiLU` residual (`delta = v_gated + SiLU(Conv1d(v_gated))`)
//! - Supports both full-sequence prefill and incremental KV-cached decode via [`EngramDecodeState`].
//!
//! Pure Rust, zero external crates.

use crate::model::rmsnorm_rows;
use crate::st::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, Dtype};
use helium_core::json::JsonValue;
use helium_core::Rng;
use helium_kernels::sgemm;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

// ----------------------------------------------------------------------------------------------- Config

/// Configuration for DeepSeek-V4's Engram Conditional Memory module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramConfig {
    /// Whether Engram conditional memory is enabled (default `false` for backwards compatibility).
    pub enabled: bool,
    /// Early transformer layer indices where Engram is fused (e.g. `[1, 2]` or `[0, 1]`).
    pub layers: Vec<usize>,
    /// N-gram orders to look up (e.g. `[2, 3]` for bigrams + trigrams).
    pub ngram_orders: Vec<usize>,
    /// Number of independent hash heads per N-gram order to minimize collisions (e.g. `4` or `8`).
    pub num_heads: usize,
    /// Number of hash buckets per head (prime or power-of-two).
    pub table_size: usize,
    /// Embedding dimension per head (`total_dim = ngram_orders.len() * num_heads * engram_dim`).
    pub engram_dim: usize,
    /// Depthwise causal 1D convolution kernel size (`0` disables the conv branch; e.g. `4`).
    pub conv_kernel: usize,
}

impl Default for EngramConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            layers: vec![1, 2],
            ngram_orders: vec![2, 3],
            num_heads: 4,
            table_size: 4096,
            engram_dim: 16,
            conv_kernel: 4,
        }
    }
}

impl EngramConfig {
    /// Tiny valid Engram configuration for fast unit tests.
    pub fn tiny_fixture() -> Self {
        Self {
            enabled: true,
            layers: vec![0, 1],
            ngram_orders: vec![2, 3],
            num_heads: 2,
            table_size: 256,
            engram_dim: 8,
            conv_kernel: 4,
        }
    }

    /// Total number of independent hash tables (`ngram_orders.len() * num_heads`).
    pub fn num_tables(&self) -> usize {
        self.ngram_orders.len() * self.num_heads
    }

    /// Total concatenated embedding dimension per token (`num_tables() * engram_dim`).
    pub fn total_dim(&self) -> usize {
        self.num_tables() * self.engram_dim
    }

    /// Maximum N-gram order configured (at least 1).
    pub fn max_order(&self) -> usize {
        self.ngram_orders.iter().copied().max().unwrap_or(1)
    }

    /// Whether layer `li` has an Engram fusion module.
    pub fn has_layer(&self, li: usize) -> bool {
        self.enabled && self.layers.contains(&li)
    }

    /// Validate Engram hyper-parameters against the host model's `num_hidden_layers`.
    pub fn validate(&self, num_hidden_layers: usize) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.ngram_orders.is_empty() {
            return Err("engram config: ngram_orders must be non-empty when enabled".into());
        }
        for &n in &self.ngram_orders {
            if n == 0 {
                return Err("engram config: ngram_orders entries must be >= 1".into());
            }
        }
        if self.num_heads == 0 {
            return Err("engram config: num_heads must be > 0".into());
        }
        if self.table_size == 0 {
            return Err("engram config: table_size must be > 0".into());
        }
        if self.engram_dim == 0 {
            return Err("engram config: engram_dim must be > 0".into());
        }
        for (i, &li) in self.layers.iter().enumerate() {
            if li >= num_hidden_layers {
                return Err(format!(
                    "engram config: layer index {li} out of range (num_hidden_layers={num_hidden_layers})"
                ));
            }
            if self.layers[..i].contains(&li) {
                return Err(format!("engram config: duplicate layer index {li}"));
            }
        }
        Ok(())
    }

    /// Parse `EngramConfig` from a JSON object (typically the `"engram"` field in `config.json`).
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        if v.as_obj().is_none() {
            return Err("engram config: expected JSON object".into());
        }
        let d = Self::default();
        let enabled = v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false);
        let layers = match v.get("layers") {
            Some(arr) => arr
                .as_arr()
                .ok_or("engram config: 'layers' must be an array")?
                .iter()
                .map(|x| x.as_usize().ok_or_else(|| "engram config: 'layers' entries must be non-negative integers".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => d.layers,
        };
        let ngram_orders = match v.get("ngram_orders") {
            Some(arr) => arr
                .as_arr()
                .ok_or("engram config: 'ngram_orders' must be an array")?
                .iter()
                .map(|x| x.as_usize().ok_or_else(|| "engram config: 'ngram_orders' entries must be non-negative integers".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => d.ngram_orders,
        };
        let num_heads = v.get("num_heads").and_then(|x| x.as_usize()).unwrap_or(d.num_heads);
        let table_size = v.get("table_size").and_then(|x| x.as_usize()).unwrap_or(d.table_size);
        let engram_dim = v.get("engram_dim").and_then(|x| x.as_usize()).unwrap_or(d.engram_dim);
        let conv_kernel = v.get("conv_kernel").and_then(|x| x.as_usize()).unwrap_or(d.conv_kernel);
        Ok(Self {
            enabled,
            layers,
            ngram_orders,
            num_heads,
            table_size,
            engram_dim,
            conv_kernel,
        })
    }

    /// Serialize `EngramConfig` to a compact JSON object string.
    pub fn to_json_string(&self) -> String {
        let layers_s: Vec<String> = self.layers.iter().map(|x| x.to_string()).collect();
        let orders_s: Vec<String> = self.ngram_orders.iter().map(|x| x.to_string()).collect();
        format!(
            r#"{{"enabled": {}, "layers": [{}], "ngram_orders": [{}], "num_heads": {}, "table_size": {}, "engram_dim": {}, "conv_kernel": {}}}"#,
            self.enabled,
            layers_s.join(", "),
            orders_s.join(", "),
            self.num_heads,
            self.table_size,
            self.engram_dim,
            self.conv_kernel,
        )
    }
}

// ----------------------------------------------------------------------------------------------- Binary Format & Dtype

/// Magic header bytes for `.engram` memory-mapped conditional memory tables.
pub const ENGRAM_MAGIC: &[u8; 8] = b"HSFENGR1";
/// Current `.engram` format version.
pub const ENGRAM_VERSION: u32 = 1;
/// Fixed 64-byte header size so table data starts on a 64-byte aligned boundary.
pub const ENGRAM_HEADER_BYTES: usize = 64;

/// On-disk element storage dtype for [`EngramTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramDtype {
    F32,
    F16,
    BF16,
}

impl EngramDtype {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::BF16 => 2,
        }
    }

    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::BF16),
            other => Err(format!("engram: unsupported dtype code {other}")),
        }
    }

    pub fn from_st_dtype(dt: Dtype) -> Self {
        match dt {
            Dtype::BF16 => Self::BF16,
            Dtype::F16 => Self::F16,
            _ => Self::F32,
        }
    }
}

// ----------------------------------------------------------------------------------------------- Deterministic Hashing

/// Start-of-sequence padding sentinel for N-grams at positions `t < order - 1` (distinct from any `u32` token ID).
const NGRAM_BOS_SENTINEL: u64 = u64::MAX;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic $O(1)$ multi-head N-gram hash mapping `(ngram, order, head)` to `[0, table_size)`.
///
/// Each `(order, head)` pair receives an independent SplitMix64 seed and odd polynomial multiplier
/// so heads produce uncorrelated bucket assignments and token order is strictly preserved.
#[inline]
pub fn hash_ngram(ngram: &[u64], order: usize, head: usize, table_size: usize) -> usize {
    debug_assert!(table_size > 0);
    let head_seed = splitmix64(((order as u64) << 32) ^ (head as u64) ^ 0x517C_C1B7_2722_0A95);
    let mult = splitmix64(head_seed ^ 0xD1B5_4A32_D192_ED03) | 1;
    let mut acc = head_seed;
    for &tok in ngram {
        let mixed = splitmix64(tok ^ head_seed);
        acc = acc.wrapping_mul(mult).wrapping_add(mixed);
        acc = splitmix64(acc);
    }
    (acc % table_size as u64) as usize
}

// ----------------------------------------------------------------------------------------------- Zero-Copy POSIX mmap

#[cfg(unix)]
struct MmapRegion {
    ptr: *mut std::ffi::c_void,
    byte_len: usize,
}

#[cfg(unix)]
unsafe impl Send for MmapRegion {}
#[cfg(unix)]
unsafe impl Sync for MmapRegion {}

#[cfg(unix)]
impl MmapRegion {
    fn open_readonly(file: &File, byte_len: usize) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        if byte_len == 0 {
            return Err("engram mmap: cannot map empty file".into());
        }
        unsafe extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MADV_RANDOM: i32 = 1;
        const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                byte_len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(format!("engram mmap failed: {}", std::io::Error::last_os_error()));
        }
        // Advise OS kernel for random hash-table access (disables wasteful sequential readahead).
        unsafe {
            let _ = madvise(ptr, byte_len, MADV_RANDOM);
        }
        Ok(Self { ptr, byte_len })
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.byte_len) }
    }
}

#[cfg(unix)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.byte_len > 0 {
            unsafe {
                munmap(self.ptr, self.byte_len);
            }
        }
    }
}

#[derive(Clone)]
enum EngramBacking {
    InMemory(Vec<f32>),
    #[cfg(unix)]
    Mmap(Arc<MmapRegion>),
    #[cfg(not(unix))]
    Bytes(Arc<Vec<u8>>),
}

// ----------------------------------------------------------------------------------------------- EngramTable

/// Host-RAM / `mmap`-backed N-gram hash embedding table (zero GPU VRAM).
///
/// Layout: `[num_tables, table_size, engram_dim]` row-major.
#[derive(Clone)]
pub struct EngramTable {
    pub num_tables: usize,
    pub table_size: usize,
    pub engram_dim: usize,
    pub dtype: EngramDtype,
    backing: EngramBacking,
}

impl std::fmt::Debug for EngramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramTable")
            .field("num_tables", &self.num_tables)
            .field("table_size", &self.table_size)
            .field("engram_dim", &self.engram_dim)
            .field("dtype", &self.dtype)
            .field("is_mmap", &self.is_mmap())
            .finish()
    }
}

impl EngramTable {
    /// Construct a randomly initialized in-memory `EngramTable` (for fixtures/tests).
    pub fn init_random(cfg: &EngramConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let num_tables = cfg.num_tables();
        let total = num_tables * cfg.table_size * cfg.engram_dim;
        let data: Vec<f32> = (0..total).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05).collect();
        Self {
            num_tables,
            table_size: cfg.table_size,
            engram_dim: cfg.engram_dim,
            dtype: EngramDtype::F32,
            backing: EngramBacking::InMemory(data),
        }
    }

    /// Construct an in-memory `EngramTable` from an existing `Vec<f32>`.
    pub fn from_vec(
        num_tables: usize,
        table_size: usize,
        engram_dim: usize,
        data: Vec<f32>,
    ) -> Result<Self, String> {
        let expected = num_tables
            .checked_mul(table_size)
            .and_then(|x| x.checked_mul(engram_dim))
            .ok_or("engram: table dimensions overflow")?;
        if data.len() != expected {
            return Err(format!(
                "engram: data len {} != expected {} ({num_tables} x {table_size} x {engram_dim})",
                data.len(),
                expected
            ));
        }
        Ok(Self {
            num_tables,
            table_size,
            engram_dim,
            dtype: EngramDtype::F32,
            backing: EngramBacking::InMemory(data),
        })
    }

    /// Write an `.engram` binary file (`"HSFENGR1"` header + raw weights in `dtype`).
    pub fn create_file(
        path: &Path,
        num_tables: usize,
        table_size: usize,
        engram_dim: usize,
        dtype: EngramDtype,
        data: &[f32],
    ) -> Result<(), String> {
        let expected = num_tables
            .checked_mul(table_size)
            .and_then(|x| x.checked_mul(engram_dim))
            .ok_or("engram: table dimensions overflow")?;
        if data.len() != expected {
            return Err(format!(
                "engram create_file: data len {} != expected {}",
                data.len(),
                expected
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(file);

        let mut header = [0u8; ENGRAM_HEADER_BYTES];
        header[0..8].copy_from_slice(ENGRAM_MAGIC);
        header[8..12].copy_from_slice(&ENGRAM_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&dtype.to_u32().to_le_bytes());
        header[16..24].copy_from_slice(&(num_tables as u64).to_le_bytes());
        header[24..32].copy_from_slice(&(table_size as u64).to_le_bytes());
        header[32..40].copy_from_slice(&(engram_dim as u64).to_le_bytes());
        w.write_all(&header).map_err(|e| format!("write header {}: {e}", path.display()))?;

        match dtype {
            EngramDtype::F32 => {
                for &x in data {
                    w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            EngramDtype::F16 => {
                for &x in data {
                    w.write_all(&f32_to_f16(x).to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            EngramDtype::BF16 => {
                for &x in data {
                    w.write_all(&f32_to_bf16(x).to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Save this table (whether in-memory or `mmap`-backed) to an `.engram` file in `dtype`.
    pub fn save_file(&self, path: &Path, dtype: EngramDtype) -> Result<(), String> {
        if let EngramBacking::InMemory(ref data) = self.backing {
            return Self::create_file(path, self.num_tables, self.table_size, self.engram_dim, dtype, data);
        }
        // Stream row-by-row from mmap backing so we never materialize the whole table in RAM.
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(file);

        let mut header = [0u8; ENGRAM_HEADER_BYTES];
        header[0..8].copy_from_slice(ENGRAM_MAGIC);
        header[8..12].copy_from_slice(&ENGRAM_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&dtype.to_u32().to_le_bytes());
        header[16..24].copy_from_slice(&(self.num_tables as u64).to_le_bytes());
        header[24..32].copy_from_slice(&(self.table_size as u64).to_le_bytes());
        header[32..40].copy_from_slice(&(self.engram_dim as u64).to_le_bytes());
        w.write_all(&header).map_err(|e| format!("write header {}: {e}", path.display()))?;

        let mut row = vec![0.0f32; self.engram_dim];
        for ti in 0..self.num_tables {
            for b in 0..self.table_size {
                self.read_row(ti, b, &mut row);
                match dtype {
                    EngramDtype::F32 => {
                        for &x in &row {
                            w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
                        }
                    }
                    EngramDtype::F16 => {
                        for &x in &row {
                            w.write_all(&f32_to_f16(x).to_le_bytes()).map_err(|e| e.to_string())?;
                        }
                    }
                    EngramDtype::BF16 => {
                        for &x in &row {
                            w.write_all(&f32_to_bf16(x).to_le_bytes()).map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Open an `.engram` file using zero-copy POSIX `mmap` with `MADV_RANDOM` (zero GPU VRAM).
    pub fn mmap_open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if file_len < ENGRAM_HEADER_BYTES {
            return Err(format!("engram {}: file too small ({file_len} bytes)", path.display()));
        }

        #[cfg(unix)]
        let backing = {
            let region = MmapRegion::open_readonly(&file, file_len)?;
            EngramBacking::Mmap(Arc::new(region))
        };
        #[cfg(not(unix))]
        let backing = {
            drop(file);
            let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            EngramBacking::Bytes(Arc::new(bytes))
        };

        let bytes = match &backing {
            #[cfg(unix)]
            EngramBacking::Mmap(r) => r.as_bytes(),
            #[cfg(not(unix))]
            EngramBacking::Bytes(b) => b.as_slice(),
            EngramBacking::InMemory(_) => unreachable!(),
        };

        if &bytes[0..8] != ENGRAM_MAGIC {
            return Err(format!("engram {}: invalid magic header", path.display()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != ENGRAM_VERSION {
            return Err(format!(
                "engram {}: unsupported version {version} (expected {ENGRAM_VERSION})",
                path.display()
            ));
        }
        let dtype = EngramDtype::from_u32(u32::from_le_bytes(bytes[12..16].try_into().unwrap()))?;
        let num_tables = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let table_size = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let engram_dim = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;

        let payload_bytes = num_tables
            .checked_mul(table_size)
            .and_then(|x| x.checked_mul(engram_dim))
            .and_then(|x| x.checked_mul(dtype.elem_bytes()))
            .ok_or("engram: header dimensions overflow")?;
        if ENGRAM_HEADER_BYTES + payload_bytes != file_len {
            return Err(format!(
                "engram {}: file size mismatch (expected {}, got {file_len})",
                path.display(),
                ENGRAM_HEADER_BYTES + payload_bytes
            ));
        }

        Ok(Self {
            num_tables,
            table_size,
            engram_dim,
            dtype,
            backing,
        })
    }

    /// Whether this table is backed by a zero-copy `mmap` region.
    pub fn is_mmap(&self) -> bool {
        #[cfg(unix)]
        {
            matches!(self.backing, EngramBacking::Mmap(_))
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Validate that this table's dimensions match `cfg`.
    pub fn validate_against(&self, cfg: &EngramConfig) -> Result<(), String> {
        if self.num_tables != cfg.num_tables()
            || self.table_size != cfg.table_size
            || self.engram_dim != cfg.engram_dim
        {
            return Err(format!(
                "engram table shape [{}, {}, {}] does not match config [{}, {}, {}]",
                self.num_tables,
                self.table_size,
                self.engram_dim,
                cfg.num_tables(),
                cfg.table_size,
                cfg.engram_dim
            ));
        }
        Ok(())
    }

    /// $O(1)$ gather of one embedding row `[engram_dim]` for `(table_idx, bucket)` into `dst`.
    #[inline]
    pub fn read_row(&self, table_idx: usize, bucket: usize, dst: &mut [f32]) {
        debug_assert!(table_idx < self.num_tables);
        debug_assert!(bucket < self.table_size);
        debug_assert_eq!(dst.len(), self.engram_dim);
        let elem_offset = (table_idx * self.table_size + bucket) * self.engram_dim;
        match &self.backing {
            EngramBacking::InMemory(data) => {
                dst.copy_from_slice(&data[elem_offset..elem_offset + self.engram_dim]);
            }
            #[cfg(unix)]
            EngramBacking::Mmap(region) => {
                Self::decode_row_from_bytes(region.as_bytes(), elem_offset, self.dtype, dst);
            }
            #[cfg(not(unix))]
            EngramBacking::Bytes(bytes) => {
                Self::decode_row_from_bytes(bytes.as_slice(), elem_offset, self.dtype, dst);
            }
        }
    }

    #[inline]
    fn decode_row_from_bytes(bytes: &[u8], elem_offset: usize, dtype: EngramDtype, dst: &mut [f32]) {
        let byte_start = ENGRAM_HEADER_BYTES + elem_offset * dtype.elem_bytes();
        match dtype {
            EngramDtype::F32 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    let off = byte_start + i * 4;
                    *out = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                }
            }
            EngramDtype::F16 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    let off = byte_start + i * 2;
                    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    *out = f16_to_f32(bits);
                }
            }
            EngramDtype::BF16 => {
                for (i, out) in dst.iter_mut().enumerate() {
                    let off = byte_start + i * 2;
                    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    *out = bf16_to_f32(bits);
                }
            }
        }
    }

    /// Perform $O(1)$ multi-head N-gram lookup for `tokens` given preceding context `prev_tokens`.
    ///
    /// Returns a flattened `[tokens.len(), cfg.total_dim()]` matrix of gathered N-gram embeddings.
    pub fn lookup_sequence(&self, cfg: &EngramConfig, tokens: &[u32], prev_tokens: &[u32]) -> Vec<f32> {
        let n_tok = tokens.len();
        let total_dim = cfg.total_dim();
        let ed = cfg.engram_dim;
        let max_order = cfg.max_order();
        let mut out = vec![0.0f32; n_tok * total_dim];
        let mut ngram_buf = vec![0u64; max_order];

        for t in 0..n_tok {
            let row_base = t * total_dim;
            let mut col = 0;
            for (oi, &order) in cfg.ngram_orders.iter().enumerate() {
                // Assemble causal N-gram ending at position `t`: [t - order + 1 ..= t]
                for k in 0..order {
                    let rel = t as isize - (order as isize - 1 - k as isize);
                    ngram_buf[k] = if rel >= 0 {
                        tokens[rel as usize] as u64
                    } else {
                        let prev_idx = prev_tokens.len() as isize + rel;
                        if prev_idx >= 0 {
                            prev_tokens[prev_idx as usize] as u64
                        } else {
                            NGRAM_BOS_SENTINEL
                        }
                    };
                }
                let ngram_slice = &ngram_buf[..order];
                for head in 0..cfg.num_heads {
                    let table_idx = oi * cfg.num_heads + head;
                    let bucket = hash_ngram(ngram_slice, order, head, self.table_size);
                    self.read_row(table_idx, bucket, &mut out[row_base + col..row_base + col + ed]);
                    col += ed;
                }
            }
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------- Incremental Decode State

/// Per-sequence incremental decode state for Engram (stored inside `CsaKvCache`).
///
/// Tracks the last `max_order - 1` token IDs (for N-gram boundary continuity across chunks/tokens)
/// and per-layer causal conv1d ring buffers (`[conv_kernel - 1, hidden_size]`).
#[derive(Clone, Debug)]
pub struct EngramDecodeState {
    pub max_order: usize,
    pub conv_kernel: usize,
    pub hidden_size: usize,
    /// Rolling buffer of up to `max_order - 1` most recent token IDs.
    pub prev_tokens: Vec<u32>,
    /// Per-layer causal conv history `[conv_kernel - 1, hidden_size]` (zero-initialized).
    pub conv_states: Vec<Option<Vec<f32>>>,
}

impl EngramDecodeState {
    pub fn new(cfg: &EngramConfig, num_hidden_layers: usize, hidden_size: usize) -> Self {
        let hist_len = cfg.conv_kernel.saturating_sub(1);
        let conv_states = (0..num_hidden_layers)
            .map(|li| {
                if cfg.has_layer(li) && hist_len > 0 {
                    Some(vec![0.0f32; hist_len * hidden_size])
                } else {
                    None
                }
            })
            .collect();
        Self {
            max_order: cfg.max_order(),
            conv_kernel: cfg.conv_kernel,
            hidden_size,
            prev_tokens: Vec::new(),
            conv_states,
        }
    }

    /// Append newly processed `tokens` and retain only the last `max_order - 1` tokens.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        let keep = self.max_order.saturating_sub(1);
        if keep == 0 {
            self.prev_tokens.clear();
            return;
        }
        self.prev_tokens.extend_from_slice(tokens);
        if self.prev_tokens.len() > keep {
            let drop_n = self.prev_tokens.len() - keep;
            self.prev_tokens.drain(0..drop_n);
        }
    }
}

// ----------------------------------------------------------------------------------------------- EngramLayer

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Per-layer context-aware Engram fusion module.
///
/// Projects gathered N-gram vector `e_t` via `w_k` and `w_v`, computes a dynamic context-aware
/// gate `alpha_t = sigmoid(dot(rmsnorm(h_t), rmsnorm(k_t)) / sqrt(hidden_size))`, scales
/// `v_gated = alpha_t * v_t`, and applies an optional causal depthwise conv1d + SiLU branch.
#[derive(Clone, Debug)]
pub struct EngramLayer {
    pub hidden_size: usize,
    pub engram_total_dim: usize,
    pub conv_kernel: usize,
    pub rms_norm_eps: f32,
    /// Key projection `[hidden_size, engram_total_dim]`
    pub w_k: Vec<f32>,
    /// Value projection `[hidden_size, engram_total_dim]`
    pub w_v: Vec<f32>,
    /// RMSNorm weight for backbone hidden state `h_t` `[hidden_size]`
    pub norm_h: Vec<f32>,
    /// RMSNorm weight for projected N-gram key `k_t` `[hidden_size]`
    pub norm_k: Vec<f32>,
    /// Optional causal depthwise conv1d weight `[hidden_size, conv_kernel]` (empty when `conv_kernel == 0`)
    pub conv_weight: Vec<f32>,
}

impl EngramLayer {
    pub fn random(cfg: &EngramConfig, hidden_size: usize, rms_norm_eps: f32, rng: &mut Rng) -> Self {
        let total_dim = cfg.total_dim();
        let scale = 0.06;
        let mut rand_w = |n: usize| -> Vec<f32> {
            (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
        };
        let conv_weight = if cfg.conv_kernel > 0 {
            rand_w(hidden_size * cfg.conv_kernel)
        } else {
            Vec::new()
        };
        Self {
            hidden_size,
            engram_total_dim: total_dim,
            conv_kernel: cfg.conv_kernel,
            rms_norm_eps,
            w_k: rand_w(hidden_size * total_dim),
            w_v: rand_w(hidden_size * total_dim),
            norm_h: vec![1.0; hidden_size],
            norm_k: vec![1.0; hidden_size],
            conv_weight,
        }
    }

    /// Compute the context-aware Engram residual delta `[n_tok, hidden_size]` for hidden state
    /// `h [n_tok, hidden_size]` and gathered N-gram embeddings `e [n_tok, engram_total_dim]`.
    ///
    /// When `conv_state` is `Some`, reads preceding `conv_kernel - 1` gated values from it and
    /// updates it in place with the trailing `conv_kernel - 1` gated values for incremental decode.
    pub fn forward(
        &self,
        h: &[f32],
        e: &[f32],
        n_tok: usize,
        mut conv_state: Option<&mut Vec<f32>>,
    ) -> Vec<f32> {
        let dim = self.hidden_size;
        let ed = self.engram_total_dim;
        debug_assert_eq!(h.len(), n_tok * dim);
        debug_assert_eq!(e.len(), n_tok * ed);

        // 1. Project gathered N-gram embeddings: k = e @ w_k^T, v = e @ w_v^T
        let mut k = vec![0.0f32; n_tok * dim];
        let mut v = vec![0.0f32; n_tok * dim];
        sgemm(false, true, n_tok, dim, ed, 1.0, e, &self.w_k, 0.0, &mut k);
        sgemm(false, true, n_tok, dim, ed, 1.0, e, &self.w_v, 0.0, &mut v);

        // 2. Context-aware gate: alpha_t = sigmoid(dot(rmsnorm(h_t), rmsnorm(k_t)) / sqrt(dim))
        let mut h_norm = vec![0.0f32; n_tok * dim];
        let mut k_norm = vec![0.0f32; n_tok * dim];
        let mut inv_h = vec![0.0f32; n_tok];
        let mut inv_k = vec![0.0f32; n_tok];
        rmsnorm_rows(h, &self.norm_h, n_tok, dim, self.rms_norm_eps, &mut h_norm, &mut inv_h);
        rmsnorm_rows(&k, &self.norm_k, n_tok, dim, self.rms_norm_eps, &mut k_norm, &mut inv_k);

        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut v_gated = vec![0.0f32; n_tok * dim];
        for t in 0..n_tok {
            let hr = &h_norm[t * dim..(t + 1) * dim];
            let kr = &k_norm[t * dim..(t + 1) * dim];
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += hr[d] * kr[d];
            }
            let alpha = sigmoid(dot * inv_sqrt_d);
            let vr = &v[t * dim..(t + 1) * dim];
            let dst = &mut v_gated[t * dim..(t + 1) * dim];
            for d in 0..dim {
                dst[d] = alpha * vr[d];
            }
        }

        // 3. Optional short causal depthwise conv1d + SiLU residual
        let kw = self.conv_kernel;
        if kw == 0 {
            return v_gated;
        }
        let hist_len = kw - 1;
        let mut out = vec![0.0f32; n_tok * dim];

        // Read-only view of prior history (zeros if None)
        let prior: &[f32] = match conv_state.as_deref() {
            Some(st) => {
                debug_assert_eq!(st.len(), hist_len * dim);
                st.as_slice()
            }
            None => &[],
        };

        for t in 0..n_tok {
            let out_t = &mut out[t * dim..(t + 1) * dim];
            let vg_t = &v_gated[t * dim..(t + 1) * dim];
            for d in 0..dim {
                let w_row = &self.conv_weight[d * kw..(d + 1) * kw];
                let mut acc = 0.0f32;
                for j in 0..kw {
                    // j = kw - 1 is current timestep t; j = 0 is t - (kw - 1)
                    let rel = t as isize - (kw as isize - 1 - j as isize);
                    let sample = if rel >= 0 {
                        v_gated[rel as usize * dim + d]
                    } else if !prior.is_empty() {
                        let pidx = (hist_len as isize + rel) as usize;
                        prior[pidx * dim + d]
                    } else {
                        0.0
                    };
                    acc += w_row[j] * sample;
                }
                out_t[d] = vg_t[d] + silu(acc);
            }
        }

        // 4. Update causal conv state with the last `hist_len` vectors of [prior, v_gated]
        if let Some(st) = conv_state.as_deref_mut() {
            if hist_len > 0 {
                if n_tok >= hist_len {
                    let src_start = (n_tok - hist_len) * dim;
                    st.copy_from_slice(&v_gated[src_start..]);
                } else {
                    let keep_old = hist_len - n_tok;
                    st.copy_within(n_tok * dim..hist_len * dim, 0);
                    st[keep_old * dim..].copy_from_slice(&v_gated);
                }
            }
        }

        out
    }
}

// ----------------------------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;
    use helium_core::json::parse_json;

    #[test]
    fn config_json_roundtrip_and_validation() {
        let cfg = EngramConfig::tiny_fixture();
        cfg.validate(3).unwrap();
        let json_s = cfg.to_json_string();
        let parsed = EngramConfig::from_json(&parse_json(&json_s).unwrap()).unwrap();
        assert_eq!(cfg, parsed);

        // Invalid layer index rejected
        let mut bad = cfg.clone();
        bad.layers = vec![0, 5];
        assert!(bad.validate(3).is_err());

        // Duplicate layer index rejected
        let mut dup = cfg.clone();
        dup.layers = vec![1, 1];
        assert!(dup.validate(3).is_err());

        // Disabled config skips validation
        let mut dis = bad;
        dis.enabled = false;
        assert!(dis.validate(3).is_ok());
    }

    #[test]
    fn ngram_hash_deterministic_order_sensitive_and_uniform() {
        let ts = 1024usize;
        // Determinism
        let h1 = hash_ngram(&[10, 20], 2, 0, ts);
        let h2 = hash_ngram(&[10, 20], 2, 0, ts);
        assert_eq!(h1, h2);
        assert!(h1 < ts);

        // Order sensitivity: [10, 20] != [20, 10] across at least one head
        let any_order_diff = (0..4).any(|head| {
            hash_ngram(&[10, 20], 2, head, ts) != hash_ngram(&[20, 10], 2, head, ts)
        });
        assert!(any_order_diff, "hash must distinguish token order");

        // Head independence
        let heads: Vec<usize> = (0..8).map(|head| hash_ngram(&[42, 99, 7], 3, head, ts)).collect();
        let unique_heads: std::collections::HashSet<usize> = heads.iter().copied().collect();
        assert!(unique_heads.len() >= 6, "multi-head hashes should spread across buckets: {heads:?}");

        // Uniformity sanity across 4096 distinct bigrams into 256 buckets
        let buckets = 256usize;
        let mut counts = vec![0usize; buckets];
        for a in 0..64u64 {
            for b in 0..64u64 {
                counts[hash_ngram(&[a, b], 2, 0, buckets)] += 1;
            }
        }
        // Expected mean = 16; every bucket should be hit and none wildly overloaded
        let min_c = *counts.iter().min().unwrap();
        let max_c = *counts.iter().max().unwrap();
        assert!(min_c >= 2, "hash distribution too sparse (min={min_c})");
        assert!(max_c <= 40, "hash distribution too skewed (max={max_c})");
    }

    #[test]
    fn mmap_f32_bf16_f16_bit_exact_parity() {
        let cfg = EngramConfig::tiny_fixture();
        let mem = EngramTable::init_random(&cfg, 777);
        let tokens = [5u32, 12, 3, 12, 99, 5, 12];
        let prev = [1u32, 2];

        let dir = std::env::temp_dir().join(format!("helium_engram_mmap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // 1. F32 bit-exact parity
        let p_f32 = dir.join("table_f32.engram");
        mem.save_file(&p_f32, EngramDtype::F32).unwrap();
        let mm_f32 = EngramTable::mmap_open(&p_f32).unwrap();
        #[cfg(unix)]
        assert!(mm_f32.is_mmap());
        mm_f32.validate_against(&cfg).unwrap();

        let out_mem = mem.lookup_sequence(&cfg, &tokens, &prev);
        let out_mm = mm_f32.lookup_sequence(&cfg, &tokens, &prev);
        assert_eq!(out_mem, out_mm, "F32 mmap lookup must be bit-exact vs in-memory");

        // 2. BF16 bit-exact parity against BF16-rounded in-memory reference
        let p_bf16 = dir.join("table_bf16.engram");
        mem.save_file(&p_bf16, EngramDtype::BF16).unwrap();
        let mm_bf16 = EngramTable::mmap_open(&p_bf16).unwrap();
        assert_eq!(mm_bf16.dtype, EngramDtype::BF16);
        let meta_f32 = std::fs::metadata(&p_f32).unwrap().len();
        let meta_bf16 = std::fs::metadata(&p_bf16).unwrap().len();
        assert!(meta_bf16 < meta_f32, "BF16 file should be ~2x smaller than F32");

        let out_bf16 = mm_bf16.lookup_sequence(&cfg, &tokens, &prev);
        let expected_bf16: Vec<f32> = out_mem.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        assert_eq!(out_bf16, expected_bf16, "BF16 mmap lookup must be bit-exact vs BF16-rounded reference");

        // 3. F16 bit-exact parity against F16-rounded in-memory reference
        let p_f16 = dir.join("table_f16.engram");
        mem.save_file(&p_f16, EngramDtype::F16).unwrap();
        let mm_f16 = EngramTable::mmap_open(&p_f16).unwrap();
        assert_eq!(mm_f16.dtype, EngramDtype::F16);
        let out_f16 = mm_f16.lookup_sequence(&cfg, &tokens, &prev);
        let expected_f16: Vec<f32> = out_mem.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect();
        assert_eq!(out_f16, expected_f16, "F16 mmap lookup must be bit-exact vs F16-rounded reference");

        // 4. Streaming save from mmap -> new file roundtrip
        let p_rt = dir.join("table_rt.engram");
        mm_bf16.save_file(&p_rt, EngramDtype::BF16).unwrap();
        let mm_rt = EngramTable::mmap_open(&p_rt).unwrap();
        assert_eq!(mm_rt.lookup_sequence(&cfg, &tokens, &prev), out_bf16);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_layer_prefill_vs_incremental_decode_parity() {
        for &conv_kernel in &[4usize, 0usize] {
            let mut cfg = EngramConfig::tiny_fixture();
            cfg.conv_kernel = conv_kernel;
            let hidden = 32usize;
            let table = EngramTable::init_random(&cfg, 101);
            let mut rng = Rng::new(202);
            let layer = EngramLayer::random(&cfg, hidden, 1e-6, &mut rng);

            let tokens = [3u32, 17, 5, 17, 42, 8, 3, 17];
            let n_tok = tokens.len();
            let h_full: Vec<f32> = (0..n_tok * hidden).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

            // Full-sequence prefill
            let e_full = table.lookup_sequence(&cfg, &tokens, &[]);
            let y_full = layer.forward(&h_full, &e_full, n_tok, None);

            // Single-token incremental decode
            let mut state = EngramDecodeState::new(&cfg, 2, hidden);
            let mut y_inc = Vec::with_capacity(y_full.len());
            for t in 0..n_tok {
                let e_t = table.lookup_sequence(&cfg, &tokens[t..t + 1], &state.prev_tokens);
                let y_t = layer.forward(
                    &h_full[t * hidden..(t + 1) * hidden],
                    &e_t,
                    1,
                    state.conv_states[0].as_mut(),
                );
                y_inc.extend_from_slice(&y_t);
                state.push_tokens(&tokens[t..t + 1]);
            }
            let max_diff = y_full
                .iter()
                .zip(y_inc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "conv_kernel={conv_kernel}: single-token decode max_diff={max_diff} >= 1e-5"
            );

            // Mixed chunked decode: [0..3], [3..4], [4..8]
            let mut state2 = EngramDecodeState::new(&cfg, 2, hidden);
            let mut y_chunk = Vec::with_capacity(y_full.len());
            for range in [0..3, 3..4, 4..8] {
                let len = range.end - range.start;
                let e_c = table.lookup_sequence(&cfg, &tokens[range.clone()], &state2.prev_tokens);
                let y_c = layer.forward(
                    &h_full[range.start * hidden..range.end * hidden],
                    &e_c,
                    len,
                    state2.conv_states[0].as_mut(),
                );
                y_chunk.extend_from_slice(&y_c);
                state2.push_tokens(&tokens[range]);
            }
            let max_diff_c = y_full
                .iter()
                .zip(y_chunk.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_c < 1e-5,
                "conv_kernel={conv_kernel}: chunked decode max_diff={max_diff_c} >= 1e-5"
            );
        }
    }

    #[test]
    fn context_aware_gate_responds_to_hidden_alignment() {
        let hidden = 16usize;
        let ed = 16usize;
        // Identity w_k and w_v, conv_kernel = 0 so out = alpha * e
        let mut eye = vec![0.0f32; hidden * ed];
        for i in 0..hidden {
            eye[i * ed + i] = 1.0;
        }
        let layer = EngramLayer {
            hidden_size: hidden,
            engram_total_dim: ed,
            conv_kernel: 0,
            rms_norm_eps: 1e-6,
            w_k: eye.clone(),
            w_v: eye,
            norm_h: vec![1.0; hidden],
            norm_k: vec![1.0; hidden],
            conv_weight: Vec::new(),
        };
        let e = vec![1.0f32; hidden];
        let h_aligned = vec![1.0f32; hidden];
        let h_anti = vec![-1.0f32; hidden];

        let y_pos = layer.forward(&h_aligned, &e, 1, None);
        let y_neg = layer.forward(&h_anti, &e, 1, None);
        // Aligned: dot(rmsnorm(h), rmsnorm(k)) / sqrt(d) = sqrt(d) = 4.0 -> sigmoid(4) ~= 0.982
        // Anti-aligned: -4.0 -> sigmoid(-4) ~= 0.018
        assert!(y_pos[0] > 0.95, "aligned gate should be near 1, got {}", y_pos[0]);
        assert!(y_neg[0] < 0.05, "anti-aligned gate should be near 0, got {}", y_neg[0]);
    }
}
