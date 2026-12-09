//! Binary `.hsf` checkpoint serialization for Helium Superfluid models.

use crate::config::ModelConfig;
use crate::model::Transformer;
use crate::optim::AdamW;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"HSF1";

fn write_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * std::mem::size_of::<f32>())
    };
    w.write_all(bytes)
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<f32>> {
    let mut vec = vec![0.0f32; len];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(vec.as_mut_ptr() as *mut u8, len * std::mem::size_of::<f32>())
    };
    r.read_exact(bytes)?;
    Ok(vec)
}

/// Save a `Transformer` (and optional `AdamW` optimizer state) to a binary `.hsf` checkpoint.
pub fn save_checkpoint(
    path: &Path,
    model: &Transformer,
    opt: Option<&AdamW>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create dir: {e}"))?;
        }
    }
    let file = File::create(path).map_err(|e| format!("Failed to create checkpoint: {e}"))?;
    let mut w = BufWriter::new(file);

    w.write_all(MAGIC).map_err(|e| e.to_string())?;
    let cfg_json = model.config.to_json();
    let cfg_bytes = cfg_json.as_bytes();
    write_u32(&mut w, cfg_bytes.len() as u32).map_err(|e| e.to_string())?;
    w.write_all(cfg_bytes).map_err(|e| e.to_string())?;

    let step = opt.map(|o| o.step as u64).unwrap_or(0);
    write_u64(&mut w, step).map_err(|e| e.to_string())?;
    write_u32(&mut w, if opt.is_some() { 1 } else { 0 }).map_err(|e| e.to_string())?;

    for p in model.params() {
        write_u64(&mut w, p.data.len() as u64).map_err(|e| e.to_string())?;
        write_f32_slice(&mut w, &p.data).map_err(|e| e.to_string())?;
    }

    if let Some(o) = opt {
        for (m, v) in o.m.iter().zip(o.v.iter()) {
            write_f32_slice(&mut w, m).map_err(|e| e.to_string())?;
            write_f32_slice(&mut w, v).map_err(|e| e.to_string())?;
        }
    }

    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Load a `.hsf` checkpoint into a `Transformer` and optionally restore `AdamW` moments.
pub fn load_checkpoint(
    path: &Path,
    mut opt: Option<&mut AdamW>,
) -> Result<(Transformer, usize), String> {
    let file = File::open(path).map_err(|e| format!("Failed to open checkpoint: {e}"))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err("Invalid checkpoint magic (expected HSF1)".into());
    }

    let cfg_len = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
    let mut cfg_bytes = vec![0u8; cfg_len];
    r.read_exact(&mut cfg_bytes).map_err(|e| e.to_string())?;
    let cfg_str = String::from_utf8(cfg_bytes).map_err(|e| e.to_string())?;
    let config = ModelConfig::from_json(&cfg_str)?;

    let step = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
    let has_opt = read_u32(&mut r).map_err(|e| e.to_string())? != 0;

    let mut model = Transformer::new(config, 42)?;
    for p in model.params_mut() {
        let len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
        if len != p.data.len() {
            return Err(format!("Parameter size mismatch: expected {}, got {len}", p.data.len()));
        }
        p.data = read_f32_vec(&mut r, len).map_err(|e| e.to_string())?;
    }

    if has_opt {
        if let Some(ref mut o) = opt {
            o.step = step;
            for (m, v) in o.m.iter_mut().zip(o.v.iter_mut()) {
                *m = read_f32_vec(&mut r, m.len()).map_err(|e| e.to_string())?;
                *v = read_f32_vec(&mut r, v.len()).map_err(|e| e.to_string())?;
            }
        }
    }

    Ok((model, step))
}
