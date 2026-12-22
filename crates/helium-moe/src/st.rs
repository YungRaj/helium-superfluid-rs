//! Minimal streaming safetensors reader / writer (no full-file materialization).
//!
//! * [`StFile`] parses one file's header and reads individual tensors (or byte sub-ranges of them) with
//!   positioned reads, so peak memory is one tensor.
//! * [`StCollection`] resolves a HuggingFace checkpoint directory: either `model.safetensors.index.json`
//!   (sharded) or every `*.safetensors` in the directory.
//! * [`StWriter`] writes a safetensors file whose tensor list is planned up front and whose payloads are
//!   streamed in one at a time (used for the `.hsfq` converted format and for fixtures / adapters).

use helium_core::json::{parse_json, JsonValue};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Element dtypes we understand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E8M0,
    U8,
    I8,
    I32,
    I64,
}

impl Dtype {
    pub fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E8M0" => Dtype::F8E8M0,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "I32" => Dtype::I32,
            "I64" => Dtype::I64,
            o => return Err(format!("unsupported safetensors dtype '{o}'")),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E8M0 => "F8_E8M0",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::I32 => "I32",
            Dtype::I64 => "I64",
        }
    }
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::F8E4M3 | Dtype::F8E8M0 | Dtype::U8 | Dtype::I8 => 1,
            Dtype::I64 => 8,
        }
    }
}

/// Header entry of one tensor.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the payload in the file.
    pub offset: u64,
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One opened safetensors file.
pub struct StFile {
    pub path: PathBuf,
    file: File,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: HashMap<String, String>,
}

fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

impl StFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb).map_err(|e| format!("{}: {e}", path.display()))?;
        let hlen = u64::from_le_bytes(lb);
        if hlen > 512 << 20 || 8 + hlen > file_len {
            return Err(format!("{}: corrupt safetensors header length {hlen}", path.display()));
        }
        let mut hb = vec![0u8; hlen as usize];
        file.read_exact(&mut hb).map_err(|e| e.to_string())?;
        let hs = std::str::from_utf8(&hb).map_err(|e| format!("{}: header utf8: {e}", path.display()))?;
        let v = parse_json(hs.trim_end())?;
        let obj = v.as_obj().ok_or("safetensors header is not an object")?;
        let base = 8 + hlen;
        let mut tensors = BTreeMap::new();
        let mut metadata = HashMap::new();
        for (name, e) in obj {
            if name == "__metadata__" {
                if let Some(m) = e.as_obj() {
                    for (k, val) in m {
                        if let Some(s) = val.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = Dtype::parse(e.get("dtype").and_then(|d| d.as_str()).unwrap_or("?"))
                .map_err(|err| format!("{}: tensor {name}: {err}", path.display()))?;
            let shape: Vec<usize> = e
                .get("shape")
                .and_then(|s| s.as_arr())
                .ok_or_else(|| format!("tensor {name}: missing shape"))?
                .iter()
                .map(|x| x.as_usize().unwrap_or(0))
                .collect();
            let offs = e
                .get("data_offsets")
                .and_then(|s| s.as_arr())
                .ok_or_else(|| format!("tensor {name}: missing data_offsets"))?;
            let (s, t) = (
                offs.first().and_then(|x| x.as_f64()).unwrap_or(-1.0),
                offs.get(1).and_then(|x| x.as_f64()).unwrap_or(-1.0),
            );
            if s < 0.0 || t < s {
                return Err(format!("tensor {name}: bad data_offsets"));
            }
            let (s, t) = (s as u64, t as u64);
            let numel: usize = shape.iter().product();
            if (t - s) as usize != numel * dtype.size() || base + t > file_len {
                return Err(format!("{}: tensor {name}: size/offset mismatch", path.display()));
            }
            tensors.insert(name.clone(), TensorInfo { dtype, shape, offset: base + s, nbytes: (t - s) as usize });
        }
        Ok(Self { path: path.to_path_buf(), file, tensors, metadata })
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Read `len` bytes starting `byte_off` bytes into tensor `name`.
    pub fn read_bytes_range(&self, name: &str, byte_off: usize, len: usize) -> Result<Vec<u8>, String> {
        let ti = self.info(name).ok_or_else(|| format!("tensor {name} not found in {}", self.path.display()))?;
        if byte_off + len > ti.nbytes {
            return Err(format!("tensor {name}: read range out of bounds"));
        }
        let mut buf = vec![0u8; len];
        read_at(&self.file, ti.offset + byte_off as u64, &mut buf).map_err(|e| format!("read {name}: {e}"))?;
        Ok(buf)
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let n = self.info(name).ok_or_else(|| format!("tensor {name} not found"))?.nbytes;
        self.read_bytes_range(name, 0, n)
    }

    /// Read elements `[elem_off, elem_off+count)` of a float tensor (F32/F16/BF16) converted to f32.
    pub fn read_f32_range(&self, name: &str, elem_off: usize, count: usize) -> Result<Vec<f32>, String> {
        let ti = self.info(name).ok_or_else(|| format!("tensor {name} not found"))?;
        let es = ti.dtype.size();
        let raw = self.read_bytes_range(name, elem_off * es, count * es)?;
        bytes_to_f32(&raw, ti.dtype)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let n = self.info(name).ok_or_else(|| format!("tensor {name} not found"))?.numel();
        self.read_f32_range(name, 0, n)
    }

    /// Read an integer tensor (I32/I64) as i64.
    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>, String> {
        let ti = self.info(name).ok_or_else(|| format!("tensor {name} not found"))?.clone();
        let raw = self.read_bytes(name)?;
        Ok(match ti.dtype {
            Dtype::I32 => raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
            Dtype::I64 => raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            d => return Err(format!("tensor {name}: expected integer dtype, got {d:?}")),
        })
    }
}

/// BF16 bits → f32 (exact).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 → BF16 bits, round-to-nearest-even (NaN preserved as quiet NaN).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// IEEE half bits → f32 (exact, handles subnormals/inf/nan).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal: value = mant * 2^-24
            let v = mant as f32 * (1.0 / 16_777_216.0);
            return if sign == 1 { -v } else { v };
        }
    } else if exp == 31 {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// f32 → IEEE half bits (round to nearest even; used for tests/fixtures only).
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

/// OCP FP8 E4M3FN bits → f32 (exact; bias 7, no inf, 0x7F/0xFF = NaN, max finite = ±448.0).
#[inline]
pub fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) & 1) as u32;
    let exp = ((b >> 3) & 0x0F) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 15 && mant == 7 {
        return f32::from_bits((sign << 31) | 0x7FC0_0000);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign == 1 { -v } else { v };
    }
    f32::from_bits((sign << 31) | ((exp + 120) << 23) | (mant << 20))
}

/// OCP FP8 E8M0 (unsigned biased exponent, bias 127) → f32.
#[inline]
pub fn f8_e8m0_to_f32(e: u8) -> f32 {
    helium_kernels::e8m0_to_f32(e)
}

/// Dequantize a row-major `[rows, cols]` OCP FP8 E4M3FN weight tensor using per-`[block, block]` scales.
pub fn dequant_fp8_e4m3_block(
    raw: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block: usize,
) -> Result<Vec<f32>, String> {
    if raw.len() != rows * cols {
        return Err(format!("fp8 dequant: raw len {} != {rows}x{cols}", raw.len()));
    }
    let s_rows = rows.div_ceil(block);
    let s_cols = cols.div_ceil(block);
    if scales.len() != s_rows * s_cols {
        return Err(format!(
            "fp8 dequant: scale len {} != {s_rows}x{s_cols} (block={block})",
            scales.len()
        ));
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sr = r / block;
        let row_in = &raw[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let sc = scales[sr * s_cols + c / block];
            row_out[c] = f8_e4m3_to_f32(row_in[c]) * sc;
        }
    }
    Ok(out)
}

/// Convert raw little-endian bytes of a float dtype to f32.
pub fn bytes_to_f32(raw: &[u8], dtype: Dtype) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        Dtype::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        Dtype::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        Dtype::F8E4M3 => raw.iter().map(|&b| f8_e4m3_to_f32(b)).collect(),
        Dtype::F8E8M0 => raw.iter().map(|&b| f8_e8m0_to_f32(b)).collect(),
        d => return Err(format!("expected float dtype, got {d:?}")),
    })
}

/// Convert raw bytes of a float dtype to bf16 bits (exact for BF16 sources).
pub fn bytes_to_bf16(raw: &[u8], dtype: Dtype) -> Result<Vec<u16>, String> {
    Ok(match dtype {
        Dtype::BF16 => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
        _ => bytes_to_f32(raw, dtype)?.into_iter().map(f32_to_bf16).collect(),
    })
}

/// A (possibly sharded) HuggingFace safetensors checkpoint directory.
pub struct StCollection {
    pub dir: PathBuf,
    pub files: Vec<StFile>,
    /// tensor name → index into `files`.
    pub index: BTreeMap<String, usize>,
}

impl StCollection {
    /// Open `dir/model.safetensors.index.json` if present, otherwise every `*.safetensors` in `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let idx_path = dir.join("model.safetensors.index.json");
        let mut shard_names: Vec<String> = Vec::new();
        let mut declared: Option<BTreeMap<String, String>> = None;
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
            let v = parse_json(&txt)?;
            let wm = v
                .get("weight_map")
                .and_then(|w| w.as_obj())
                .ok_or("model.safetensors.index.json: missing weight_map")?;
            let mut m = BTreeMap::new();
            for (k, f) in wm {
                let f = f.as_str().ok_or("weight_map value must be a string")?.to_string();
                if f.contains('/') || f.contains('\\') || f.contains("..") {
                    return Err(format!("weight_map: refusing suspicious shard path '{f}'"));
                }
                if !shard_names.contains(&f) {
                    shard_names.push(f.clone());
                }
                m.insert(k.clone(), f);
            }
            shard_names.sort();
            declared = Some(m);
        } else {
            let rd = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.ends_with(".safetensors") && n != "adapter_model.safetensors" {
                    shard_names.push(n);
                }
            }
            shard_names.sort();
        }
        if shard_names.is_empty() {
            return Err(format!("no safetensors files found in {}", dir.display()));
        }
        let mut files = Vec::new();
        let mut index = BTreeMap::new();
        for (fi, n) in shard_names.iter().enumerate() {
            let f = StFile::open(&dir.join(n))?;
            for k in f.tensors.keys() {
                if index.insert(k.clone(), fi).is_some() {
                    return Err(format!("tensor {k} appears in multiple shards"));
                }
            }
            files.push(f);
        }
        if let Some(m) = declared {
            for (k, f) in &m {
                match index.get(k) {
                    Some(&fi) if &shard_names[fi] == f => {}
                    _ => return Err(format!("index.json says {k} is in {f}, but it was not found there")),
                }
            }
        }
        Ok(Self { dir: dir.to_path_buf(), files, index })
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn file_of(&self, name: &str) -> Result<&StFile, String> {
        self.index
            .get(name)
            .map(|&i| &self.files[i])
            .ok_or_else(|| format!("tensor '{name}' not found in checkpoint {}", self.dir.display()))
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        Ok(self.file_of(name)?.info(name).unwrap())
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    /// Resolve a linear weight tensor name, falling back to `<stem>.weight_packed` for
    /// `compressed-tensors` packed INT4 / MXFP4 checkpoints (e.g. Kimi-K2.5 / Kimi-K3).
    pub fn resolve_linear_name(&self, name: &str) -> Result<String, String> {
        if self.has(name) {
            return Ok(name.to_string());
        }
        if let Some(stem) = name.strip_suffix(".weight") {
            let packed = format!("{stem}.weight_packed");
            if self.has(&packed) {
                return Ok(packed);
            }
        }
        Err(format!("tensor '{name}' not found in {}", self.dir.display()))
    }

    /// Return `true` if `name` (or its `compressed-tensors` `<stem>.weight_packed` sibling) exists.
    pub fn has_linear(&self, name: &str) -> bool {
        if self.has(name) {
            return true;
        }
        if let Some(stem) = name.strip_suffix(".weight") {
            return self.has(&format!("{stem}.weight_packed"));
        }
        false
    }

    fn find_scale_name(&self, weight_name: &str) -> Option<String> {
        let stem = weight_name
            .strip_suffix(".weight_packed")
            .or_else(|| weight_name.strip_suffix(".weight"))
            .unwrap_or(weight_name);
        for cand in [
            format!("{stem}.scale"),
            format!("{stem}.weight_scale_inv"),
            format!("{stem}.weight_scale"),
        ] {
            if self.has(&cand) {
                return Some(cand);
            }
        }
        None
    }

    /// If `name` (or `<stem>.weight_packed`) is stored as packed OCP MXFP4 (`I8`/`U8` `[rows, cols/2]`)
    /// with a sibling `F8_E8M0`/`U8` scale tensor (`[rows, cols/32]`), return `Ok(Some((codes, scales)))`
    /// without dequantizing.
    pub fn read_mxfp4_raw(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        let actual = self.resolve_linear_name(name)?;
        let ti = self.info(&actual)?.clone();
        if !matches!(ti.dtype, Dtype::I8 | Dtype::U8) {
            return Ok(None);
        }
        if cols % 32 != 0 || ti.shape != [rows, cols / 2] {
            return Err(format!(
                "tensor {actual}: packed FP4 shape {:?} incompatible with [{rows}, {cols}]",
                ti.shape
            ));
        }
        let sname = self
            .find_scale_name(&actual)
            .ok_or_else(|| format!("tensor {actual}: missing sibling .scale/.weight_scale for packed FP4"))?;
        let sti = self.info(&sname)?.clone();
        if !matches!(sti.dtype, Dtype::F8E8M0 | Dtype::U8) || sti.shape != [rows, cols / 32] {
            return Err(format!(
                "tensor {sname}: expected F8_E8M0/U8 [{rows}, {}], got {:?} {:?}",
                cols / 32,
                sti.dtype,
                sti.shape
            ));
        }
        let codes = self.file_of(&actual)?.read_bytes(&actual)?;
        let scales = self.file_of(&sname)?.read_bytes(&sname)?;
        Ok(Some((codes, scales)))
    }

    /// Read a 2D linear weight `[rows, cols]` as FP32, transparently dequantizing:
    /// - FP8 E4M3FN (`[128, 128]` block-scaled with `.scale` or `.weight_scale_inv`),
    /// - packed MXFP4 (`I8`/`U8` + `F8_E8M0`/`U8` `.scale`/`.weight_scale`),
    /// - `compressed-tensors` `pack-quantized` INT4 (`I32` `.weight_packed` + `.weight_scale` + optional `.weight_zero_point`).
    pub fn read_f32_linear(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let actual = self.resolve_linear_name(name)?;
        let ti = self.info(&actual)?.clone();
        match ti.dtype {
            Dtype::F32 | Dtype::F16 | Dtype::BF16 => {
                if ti.shape != [rows, cols] {
                    return Err(format!("tensor {actual}: expected [{rows}, {cols}], got {:?}", ti.shape));
                }
                self.file_of(&actual)?.read_f32(&actual)
            }
            Dtype::F8E4M3 => {
                if ti.shape != [rows, cols] {
                    return Err(format!("tensor {actual}: expected [{rows}, {cols}], got {:?}", ti.shape));
                }
                let raw = self.file_of(&actual)?.read_bytes(&actual)?;
                let sname = self
                    .find_scale_name(&actual)
                    .ok_or_else(|| format!("tensor {actual}: missing sibling .scale/.weight_scale_inv for FP8"))?;
                let scales = self.file_of(&sname)?.read_f32(&sname)?;
                dequant_fp8_e4m3_block(&raw, &scales, rows, cols, 128)
            }
            Dtype::I8 | Dtype::U8 => {
                let (codes, scales) = self
                    .read_mxfp4_raw(&actual, rows, cols)?
                    .ok_or_else(|| format!("tensor {actual}: expected packed MXFP4"))?;
                Ok(crate::mxfp4::MxFp4Tensor { out_dim: rows, in_dim: cols, codes, scales }.dequantize())
            }
            Dtype::I32 => {
                // `compressed-tensors` `pack-quantized` INT4: 8x 4-bit offset-8 values per i32 along dim 1.
                if cols % 8 != 0 || ti.shape != [rows, cols / 8] {
                    return Err(format!(
                        "tensor {actual}: packed INT4 shape {:?} incompatible with [{rows}, {cols}]",
                        ti.shape
                    ));
                }
                let sname = self
                    .find_scale_name(&actual)
                    .ok_or_else(|| format!("tensor {actual}: missing sibling .weight_scale for packed INT4"))?;
                let sti = self.info(&sname)?.clone();
                if sti.shape.len() != 2 || sti.shape[0] != rows || sti.shape[1] == 0 || cols % sti.shape[1] != 0 {
                    return Err(format!(
                        "tensor {sname}: incompatible INT4 scale shape {:?} for [{rows}, {cols}]",
                        sti.shape
                    ));
                }
                let n_groups = sti.shape[1];
                let group_size = cols / n_groups;
                let scales = self.file_of(&sname)?.read_f32(&sname)?;
                let packed_bytes = self.file_of(&actual)?.read_bytes(&actual)?;
                let stem = actual
                    .strip_suffix(".weight_packed")
                    .or_else(|| actual.strip_suffix(".weight"))
                    .unwrap_or(&actual);
                let zp_name = format!("{stem}.weight_zero_point");
                let zp_opt: Option<Vec<i32>> = if self.has(&zp_name) {
                    let zti = self.info(&zp_name)?.clone();
                    if zti.dtype == Dtype::I32 && zti.shape == [rows, (n_groups + 7) / 8] {
                        let zb = self.file_of(&zp_name)?.read_bytes(&zp_name)?;
                        let mut zps = vec![8i32; rows * n_groups];
                        let zwords = (n_groups + 7) / 8;
                        for r in 0..rows {
                            for w in 0..zwords {
                                let off = (r * zwords + w) * 4;
                                let word = u32::from_le_bytes([zb[off], zb[off + 1], zb[off + 2], zb[off + 3]]);
                                for j in 0..8 {
                                    let g = w * 8 + j;
                                    if g < n_groups {
                                        zps[r * n_groups + g] = ((word >> (4 * j)) & 0xF) as i32;
                                    }
                                }
                            }
                        }
                        Some(zps)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let words_per_row = cols / 8;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let row_out = &mut out[r * cols..(r + 1) * cols];
                    let row_sc = &scales[r * n_groups..(r + 1) * n_groups];
                    for w in 0..words_per_row {
                        let off = (r * words_per_row + w) * 4;
                        let word = u32::from_le_bytes([
                            packed_bytes[off],
                            packed_bytes[off + 1],
                            packed_bytes[off + 2],
                            packed_bytes[off + 3],
                        ]);
                        for j in 0..8 {
                            let c = w * 8 + j;
                            let g = c / group_size;
                            let nib = ((word >> (4 * j)) & 0xF) as i32;
                            let zp = zp_opt.as_ref().map(|z| z[r * n_groups + g]).unwrap_or(8);
                            row_out[c] = (nib - zp) as f32 * row_sc[g];
                        }
                    }
                }
                Ok(out)
            }
            d => Err(format!("tensor {actual}: unsupported linear dtype {d:?}")),
        }
    }
}

/// Serialize a string for JSON output.
pub fn json_str(s: &str) -> String {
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

/// Re-serialize a parsed JSON value (object keys sorted).
pub fn json_dump(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n:e}")
            }
        }
        JsonValue::Str(s) => json_str(s),
        JsonValue::Array(a) => format!("[{}]", a.iter().map(json_dump).collect::<Vec<_>>().join(",")),
        JsonValue::Object(m) => {
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            format!(
                "{{{}}}",
                keys.iter().map(|k| format!("{}:{}", json_str(k), json_dump(&m[*k]))).collect::<Vec<_>>().join(",")
            )
        }
    }
}

/// Streaming safetensors writer: declare all tensors first, then write payloads in declaration order.
pub struct StWriter {
    out: BufWriter<File>,
    plan: Vec<(String, Dtype, Vec<usize>, usize)>,
    next: usize,
    path: PathBuf,
}

impl StWriter {
    /// `plan`: (name, dtype, shape) in the order payloads will be written.
    pub fn create(
        path: &Path,
        plan: Vec<(String, Dtype, Vec<usize>)>,
        metadata: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let mut hdr = String::from("{");
        if !metadata.is_empty() {
            hdr.push_str("\"__metadata__\":{");
            hdr.push_str(
                &metadata.iter().map(|(k, v)| format!("{}:{}", json_str(k), json_str(v))).collect::<Vec<_>>().join(","),
            );
            hdr.push('}');
        }
        let mut off = 0usize;
        let mut full = Vec::new();
        for (name, dt, shape) in plan {
            let nb = shape.iter().product::<usize>() * dt.size();
            if hdr.len() > 1 {
                hdr.push(',');
            }
            hdr.push_str(&format!(
                "{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                json_str(&name),
                dt.name(),
                shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","),
                off,
                off + nb
            ));
            off += nb;
            full.push((name, dt, shape, nb));
        }
        hdr.push('}');
        // pad so the data section starts 64-byte aligned (8-byte length prefix included)
        while (8 + hdr.len()) % 64 != 0 {
            hdr.push(' ');
        }
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
        }
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut out = BufWriter::with_capacity(1 << 20, f);
        out.write_all(&(hdr.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
        Ok(Self { out, plan: full, next: 0, path: path.to_path_buf() })
    }

    /// Name of the next tensor expected.
    pub fn next_name(&self) -> Option<&str> {
        self.plan.get(self.next).map(|p| p.0.as_str())
    }

    /// Write raw little-endian bytes of the next tensor (may be called in several chunks via `write_chunk`).
    pub fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let (pn, _, _, nb) = self.plan.get(self.next).ok_or("StWriter: more tensors written than planned")?;
        if pn != name || *nb != bytes.len() {
            return Err(format!("StWriter: expected {pn} ({nb} bytes), got {name} ({} bytes)", bytes.len()));
        }
        self.out.write_all(bytes).map_err(|e| e.to_string())?;
        self.next += 1;
        Ok(())
    }

    pub fn write_f32(&mut self, name: &str, v: &[f32]) -> Result<(), String> {
        self.write(name, &f32_bytes(v))
    }

    pub fn write_u16(&mut self, name: &str, v: &[u16]) -> Result<(), String> {
        let mut b = Vec::with_capacity(v.len() * 2);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        self.write(name, &b)
    }

    pub fn write_i64(&mut self, name: &str, v: &[i64]) -> Result<(), String> {
        let mut b = Vec::with_capacity(v.len() * 8);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        self.write(name, &b)
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.next != self.plan.len() {
            return Err(format!(
                "StWriter {}: only {}/{} tensors written",
                self.path.display(),
                self.next,
                self.plan.len()
            ));
        }
        self.out.flush().map_err(|e| e.to_string())?;
        let _ = self.out.get_mut().sync_all();
        Ok(())
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Convenience: write a whole set of f32 tensors at once.
pub fn write_f32_tensors(
    path: &Path,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    metadata: &BTreeMap<String, String>,
) -> Result<(), String> {
    let plan = tensors.iter().map(|(n, s, _)| (n.clone(), Dtype::F32, s.clone())).collect();
    let mut w = StWriter::create(path, plan, metadata)?;
    for (n, _, d) in tensors {
        w.write_f32(n, d)?;
    }
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversions() {
        for &x in &[0.0f32, -0.0, 1.0, -2.5, 65504.0, 6.1035156e-5, 5.9604645e-8, 0.333251953125] {
            assert_eq!(f16_to_f32(f32_to_f16(x)), x, "{x}");
        }
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        assert_eq!(f32_to_bf16(1.00390625), 0x3F80); // tie -> even
        assert_eq!(f32_to_bf16(1.01171875), 0x3F82); // tie -> even (up)
    }

    #[test]
    fn write_read_roundtrip_and_ranges() {
        let dir = std::env::temp_dir().join(format!("hmoe_st_{}", std::process::id()));
        let p = dir.join("t.safetensors");
        let a: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let mut meta = BTreeMap::new();
        meta.insert("k".to_string(), "v \"q\"".to_string());
        let plan = vec![
            ("a".to_string(), Dtype::F32, vec![3, 4]),
            ("b".to_string(), Dtype::F16, vec![2]),
            ("c".to_string(), Dtype::BF16, vec![2]),
        ];
        let mut w = StWriter::create(&p, plan, &meta).unwrap();
        w.write_f32("a", &a).unwrap();
        w.write_u16("b", &[f32_to_f16(1.5), f32_to_f16(-3.0)]).unwrap();
        assert!(w.write_u16("x", &[0, 0]).is_err());
        w.write_u16("c", &[f32_to_bf16(2.0), f32_to_bf16(-0.25)]).unwrap();
        w.finish().unwrap();
        let f = StFile::open(&p).unwrap();
        assert_eq!(f.metadata["k"], "v \"q\"");
        assert_eq!(f.read_f32("a").unwrap(), a);
        assert_eq!(f.read_f32_range("a", 5, 3).unwrap(), vec![2.5, 3.0, 3.5]);
        assert_eq!(f.read_f32("b").unwrap(), vec![1.5, -3.0]);
        assert_eq!(f.read_f32("c").unwrap(), vec![2.0, -0.25]);
        assert_eq!(f.info("a").unwrap().offset % 64, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fp8_e4m3_and_e8m0_conversions() {
        assert_eq!(Dtype::parse("I8").unwrap(), Dtype::I8);
        assert_eq!(Dtype::parse("F8_E4M3").unwrap(), Dtype::F8E4M3);
        assert_eq!(Dtype::parse("F8_E8M0").unwrap(), Dtype::F8E8M0);
        assert_eq!(f8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(f8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(f8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8_e4m3_to_f32(0xBC), -1.5);
        assert_eq!(f8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f8_e4m3_to_f32(0xFE), -448.0);
        assert!(f8_e4m3_to_f32(0x7F).is_nan());
        assert!(f8_e4m3_to_f32(0xFF).is_nan());
        assert_eq!(f8_e8m0_to_f32(127), 1.0);
        assert_eq!(f8_e8m0_to_f32(128), 2.0);
        assert_eq!(f8_e8m0_to_f32(126), 0.5);
        assert!(f8_e8m0_to_f32(255).is_nan());
        // Block-128 dequant on a small 2x2 matrix (1 scale)
        let dq = dequant_fp8_e4m3_block(&[0x38, 0xBC, 0x40, 0x00], &[4.0], 2, 2, 128).unwrap();
        assert_eq!(dq, vec![4.0, -6.0, 8.0, 0.0]);
    }

    #[test]
    fn compressed_tensors_int4_and_mxfp4_roundtrip() {
        let dir = std::env::temp_dir().join(format!("hmoe_ct_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("model.safetensors");
        // 2x32 symmetric INT4 packed into [2, 4] I32 (group_size = 32 -> [2, 1] scales)
        let mut packed_i32 = Vec::new();
        let mut expected_int4 = Vec::new();
        let scales_int4 = [0.25f32, 0.5f32];
        for r in 0..2 {
            for w_idx in 0..4 {
                let mut word = 0u32;
                for j in 0..8 {
                    let q_signed = (((r * 3 + w_idx * 5 + j) % 15) as i32) - 7; // -7..=7
                    let nib = (q_signed + 8) as u32;
                    word |= (nib & 0xF) << (4 * j);
                    expected_int4.push(q_signed as f32 * scales_int4[r]);
                }
                packed_i32.extend_from_slice(&word.to_le_bytes());
            }
        }
        // 2x32 MXFP4 packed into [2, 16] U8 + [2, 1] U8 E8M0
        let mx_codes = vec![0x22u8; 32]; // nibble 2 -> +1.0 in FP4 E2M1
        let mx_scales = vec![127u8, 128u8]; // 1.0, 2.0

        let plan = vec![
            ("e0.weight_packed".into(), Dtype::I32, vec![2, 4]),
            ("e0.weight_scale".into(), Dtype::F32, vec![2, 1]),
            ("e1.weight_packed".into(), Dtype::U8, vec![2, 16]),
            ("e1.weight_scale".into(), Dtype::U8, vec![2, 1]),
        ];
        let mut w = StWriter::create(&p, plan, &BTreeMap::new()).unwrap();
        w.write("e0.weight_packed", &packed_i32).unwrap();
        w.write_f32("e0.weight_scale", &scales_int4).unwrap();
        w.write("e1.weight_packed", &mx_codes).unwrap();
        w.write("e1.weight_scale", &mx_scales).unwrap();
        w.finish().unwrap();

        let st = StCollection::open_dir(&dir).unwrap();
        assert!(st.has_linear("e0.weight"));
        assert!(st.has_linear("e1.weight"));
        let dq_i4 = st.read_f32_linear("e0.weight", 2, 32).unwrap();
        assert_eq!(dq_i4, expected_int4);

        let (raw_c, raw_s) = st.read_mxfp4_raw("e1.weight", 2, 32).unwrap().unwrap();
        assert_eq!(raw_c, mx_codes);
        assert_eq!(raw_s, mx_scales);
        let dq_mx = st.read_f32_linear("e1.weight", 2, 32).unwrap();
        assert_eq!(&dq_mx[..32], &vec![1.0f32; 32][..]);
        assert_eq!(&dq_mx[32..], &vec![2.0f32; 32][..]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
