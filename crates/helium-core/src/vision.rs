//! Pure-Rust Vision / Multimodal (VLM) foundation:
//! - Base64 decoder/encoder and `data:image/...;base64,...` URI parser
//! - Pure-Rust image decoder supporting PPM (P6/P3), 24/32-bit BMP, PNG
//!   (with RFC 1951 DEFLATE inflate + PNG row unfiltering: None/Sub/Up/Average/Paeth),
//!   and Baseline DCT JPEG (SOF0, DQT, DHT, DRI, SOS, 4:4:4/4:2:2/4:2:0, separable 8×8 IDCT)
//! - Bilinear resize and SigLIP / ImageNet normalization into `[3, H, W]` FP32 tensors
//! - ViT / SigLIP patch encoder, spatial patch merger (e.g. 2×2 Qwen2.5-VL style),
//!   2-layer MLP multimodal projector producing `[num_visual_tokens, lm_hidden_size]` embeddings,
//!   and HuggingFace `.safetensors` weight saver/loader (F32/F16/BF16).

use crate::json::{parse_json, JsonValue};
use crate::tensor::{Rng, Tensor};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

// ============================================================================
// Base64 & Data URI
// ============================================================================

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

#[inline]
fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Pure-Rust Base64 decoder supporting standard (`+/`) and URL-safe (`-_`) alphabets,
/// optional `=` padding, and embedded ASCII whitespace.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    let mut saw_pad = false;
    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            saw_pad = true;
            continue;
        }
        if saw_pad {
            return Err("base64: non-padding character after '='".to_string());
        }
        let v = b64_val(b).ok_or_else(|| format!("base64: invalid byte 0x{b:02x}"))?;
        vals.push(v);
    }
    if vals.len() % 4 == 1 {
        return Err("base64: invalid length (mod 4 == 1)".to_string());
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let c = vals[i + 2] as u32;
        let d = vals[i + 3] as u32;
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    }
    Ok(out)
}

/// Pure-Rust standard Base64 encoder (with `=` padding).
pub fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(BASE64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((n >> 6) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(BASE64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(BASE64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

/// Parsed `data:<mime>;base64,<payload>` URI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataUri {
    /// MIME media type (e.g. `"image/png"`, `"image/bmp"`).
    pub mime: String,
    /// Decoded raw payload bytes.
    pub data: Vec<u8>,
}

/// Parse a `data:<mime>[;...];base64,<payload>` URI and decode its Base64 payload.
pub fn parse_data_uri(uri: &str) -> Result<DataUri, String> {
    let trimmed = uri.trim();
    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| "data URI must start with 'data:'".to_string())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "data URI missing ',' separator".to_string())?;
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let is_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err("data URI must specify ';base64,'".to_string());
    }
    if mime.is_empty() {
        return Err("data URI missing MIME type".to_string());
    }
    let data = decode_base64(payload)?;
    Ok(DataUri { mime, data })
}

// ============================================================================
// Pure-Rust Image Representation & Decoders (PPM, BMP, PNG + DEFLATE)
// ============================================================================

/// Packed 8-bit RGB image (`data.len() == width * height * 3`, row-major RGBRGB...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Packed RGB24 pixel bytes (`[r, g, b, ...]`).
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Construct a validated `RgbImage` from packed RGB24 bytes.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("image dimensions must be non-zero".to_string());
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "image buffer length {} does not match {}x{}x3 ({expected})",
                data.len(),
                width,
                height
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Return `[r, g, b]` at pixel coordinates `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }

    /// Auto-detect format (JPEG, PNG, BMP, or PPM P6/P3) from magic bytes and decode to RGB24.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8 {
            Self::decode_jpeg(bytes)
        } else if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            Self::decode_png(bytes)
        } else if bytes.len() >= 2 && &bytes[..2] == b"BM" {
            Self::decode_bmp(bytes)
        } else if bytes.len() >= 2 && (&bytes[..2] == b"P6" || &bytes[..2] == b"P3") {
            Self::decode_ppm(bytes)
        } else {
            Err("unsupported image format (expected JPEG, PNG, BMP, or PPM P6/P3)".to_string())
        }
    }

    /// Decode a Baseline DCT JPEG (`SOF0`, `0xFF 0xD8`) image into packed RGB24.
    pub fn decode_jpeg(bytes: &[u8]) -> Result<Self, String> {
        decode_jpeg(bytes)
    }

    /// Encode this image as a valid Baseline DCT JPEG (4:4:4 YCbCr, high quality).
    pub fn to_jpeg(&self) -> Vec<u8> {
        encode_jpeg_minimal(self)
    }

    /// Decode a `data:image/<fmt>;base64,...` URI into an `RgbImage`.
    pub fn decode_data_uri(uri: &str) -> Result<Self, String> {
        let parsed = parse_data_uri(uri)?;
        if !parsed.mime.starts_with("image/") {
            return Err(format!(
                "expected image/* MIME type in data URI, got '{}'",
                parsed.mime
            ));
        }
        Self::decode(&parsed.data)
    }

    /// Decode a PPM (`P6` binary or `P3` ASCII) image.
    pub fn decode_ppm(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let magic = next_ppm_token(bytes, &mut pos)?;
        let is_binary = match magic.as_str() {
            "P6" => true,
            "P3" => false,
            other => return Err(format!("ppm: unsupported magic '{other}'")),
        };
        let width: usize = next_ppm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "ppm: invalid width".to_string())?;
        let height: usize = next_ppm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "ppm: invalid height".to_string())?;
        let maxval: usize = next_ppm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "ppm: invalid maxval".to_string())?;
        if width == 0 || height == 0 || maxval == 0 || maxval > 255 {
            return Err(format!(
                "ppm: unsupported dimensions {width}x{height} or maxval {maxval}"
            ));
        }
        let n_bytes = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "ppm: dimensions overflow".to_string())?;

        if is_binary {
            // Exactly one whitespace byte separates the header from raw RGB samples in P6.
            if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
                return Err("ppm P6: expected whitespace before pixel data".to_string());
            }
            pos += 1;
            if bytes.len() - pos < n_bytes {
                return Err("ppm P6: truncated pixel data".to_string());
            }
            let mut data = bytes[pos..pos + n_bytes].to_vec();
            if maxval != 255 {
                for v in &mut data {
                    *v = ((*v as usize * 255) / maxval) as u8;
                }
            }
            Self::new(width, height, data)
        } else {
            let mut data = Vec::with_capacity(n_bytes);
            for _ in 0..n_bytes {
                let tok = next_ppm_token(bytes, &mut pos)?;
                let v: usize = tok
                    .parse()
                    .map_err(|_| format!("ppm P3: invalid sample '{tok}'"))?;
                if v > maxval {
                    return Err(format!("ppm P3: sample {v} exceeds maxval {maxval}"));
                }
                let scaled = if maxval == 255 {
                    v as u8
                } else {
                    ((v * 255) / maxval) as u8
                };
                data.push(scaled);
            }
            Self::new(width, height, data)
        }
    }

    /// Decode an uncompressed 24-bit (BGR) or 32-bit (BGRA) Windows BMP image.
    pub fn decode_bmp(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 54 {
            return Err("bmp: file too short (< 54 bytes)".to_string());
        }
        if &bytes[0..2] != b"BM" {
            return Err("bmp: invalid magic header".to_string());
        }
        let data_offset = read_u32_le(bytes, 10)? as usize;
        let dib_size = read_u32_le(bytes, 14)?;
        if dib_size < 40 {
            return Err(format!("bmp: unsupported DIB header size {dib_size}"));
        }
        let width_i32 = read_i32_le(bytes, 18)?;
        let height_i32 = read_i32_le(bytes, 22)?;
        let planes = read_u16_le(bytes, 26)?;
        let bpp = read_u16_le(bytes, 28)?;
        let compression = read_u32_le(bytes, 30)?;

        if width_i32 <= 0 || height_i32 == 0 || planes != 1 {
            return Err("bmp: invalid dimensions or plane count".to_string());
        }
        if compression != 0 && !(compression == 3 && bpp == 32) {
            return Err(format!(
                "bmp: unsupported compression {compression} (only uncompressed 24/32-bit supported)"
            ));
        }
        if bpp != 24 && bpp != 32 {
            return Err(format!("bmp: unsupported bits-per-pixel {bpp} (expected 24 or 32)"));
        }

        let width = width_i32 as usize;
        let top_down = height_i32 < 0;
        let height = height_i32.unsigned_abs() as usize;
        let bytes_per_pixel = (bpp / 8) as usize;
        let row_stride = (width * bytes_per_pixel).div_ceil(4) * 4;
        let needed = data_offset
            .checked_add(
                row_stride
                    .checked_mul(height)
                    .ok_or_else(|| "bmp: row size overflow".to_string())?,
            )
            .ok_or_else(|| "bmp: offset overflow".to_string())?;
        if bytes.len() < needed {
            return Err("bmp: truncated pixel data".to_string());
        }

        let mut data = vec![0u8; width * height * 3];
        for row in 0..height {
            let dst_y = if top_down { row } else { height - 1 - row };
            let src_row = data_offset + row * row_stride;
            let dst_row = dst_y * width * 3;
            for x in 0..width {
                let s = src_row + x * bytes_per_pixel;
                let d = dst_row + x * 3;
                // BMP stores channels as B, G, R (, A)
                data[d] = bytes[s + 2];
                data[d + 1] = bytes[s + 1];
                data[d + 2] = bytes[s];
            }
        }
        Self::new(width, height, data)
    }

    /// Decode a non-interlaced 8-bit PNG image (`IHDR`, optional `PLTE`, `IDAT`, `IEND`)
    /// using the pure-Rust zlib + RFC 1951 DEFLATE inflater and PNG row unfilter.
    pub fn decode_png(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
            return Err("png: invalid signature".to_string());
        }
        let mut pos = 8usize;
        let mut width = 0usize;
        let mut height = 0usize;
        let mut color_type = 0u8;
        let mut saw_ihdr = false;
        let mut palette: Vec<[u8; 3]> = Vec::new();
        let mut idat = Vec::new();

        while pos + 12 <= bytes.len() {
            let chunk_len = read_u32_be(bytes, pos)? as usize;
            let chunk_type = &bytes[pos + 4..pos + 8];
            let data_start = pos + 8;
            let data_end = data_start
                .checked_add(chunk_len)
                .ok_or_else(|| "png: chunk length overflow".to_string())?;
            let crc_end = data_end
                .checked_add(4)
                .ok_or_else(|| "png: chunk crc overflow".to_string())?;
            if crc_end > bytes.len() {
                return Err("png: truncated chunk".to_string());
            }
            let chunk_data = &bytes[data_start..data_end];
            pos = crc_end;

            match chunk_type {
                b"IHDR" => {
                    if chunk_len != 13 {
                        return Err(format!("png: invalid IHDR length {chunk_len}"));
                    }
                    width = read_u32_be(chunk_data, 0)? as usize;
                    height = read_u32_be(chunk_data, 4)? as usize;
                    let bit_depth = chunk_data[8];
                    color_type = chunk_data[9];
                    let compression = chunk_data[10];
                    let filter = chunk_data[11];
                    let interlace = chunk_data[12];
                    if width == 0 || height == 0 {
                        return Err("png: zero width or height".to_string());
                    }
                    if bit_depth != 8 {
                        return Err(format!(
                            "png: unsupported bit depth {bit_depth} (only 8-bit supported)"
                        ));
                    }
                    if compression != 0 || filter != 0 {
                        return Err("png: unsupported compression or filter method".to_string());
                    }
                    if interlace != 0 {
                        return Err("png: interlaced PNGs are not supported".to_string());
                    }
                    saw_ihdr = true;
                }
                b"PLTE" => {
                    if chunk_len % 3 != 0 {
                        return Err("png: PLTE length not divisible by 3".to_string());
                    }
                    palette.clear();
                    for rgb in chunk_data.chunks_exact(3) {
                        palette.push([rgb[0], rgb[1], rgb[2]]);
                    }
                }
                b"IDAT" => {
                    idat.extend_from_slice(chunk_data);
                }
                b"IEND" => break,
                _ => {}
            }
        }

        if !saw_ihdr {
            return Err("png: missing IHDR chunk".to_string());
        }
        if idat.is_empty() {
            return Err("png: missing IDAT data".to_string());
        }

        let channels: usize = match color_type {
            0 => 1, // Grayscale
            2 => 3, // RGB
            3 => 1, // Indexed (PLTE)
            4 => 2, // Grayscale + Alpha
            6 => 4, // RGBA
            other => return Err(format!("png: unsupported color type {other}")),
        };
        if color_type == 3 && palette.is_empty() {
            return Err("png: indexed color type requires PLTE chunk".to_string());
        }

        let raw = zlib_decompress(&idat)?;
        let bpp = channels; // 8-bit per channel
        let row_bytes = width
            .checked_mul(bpp)
            .ok_or_else(|| "png: row size overflow".to_string())?;
        let stride = row_bytes + 1;
        let expected_raw = stride
            .checked_mul(height)
            .ok_or_else(|| "png: image size overflow".to_string())?;
        if raw.len() < expected_raw {
            return Err(format!(
                "png: decompressed stream too short ({} < {expected_raw})",
                raw.len()
            ));
        }

        let mut prev_row = vec![0u8; row_bytes];
        let mut cur_row = vec![0u8; row_bytes];
        let mut rgb = vec![0u8; width * height * 3];

        for y in 0..height {
            let filter_type = raw[y * stride];
            let src = &raw[y * stride + 1..y * stride + 1 + row_bytes];
            unfilter_png_row(filter_type, src, &prev_row, &mut cur_row, bpp)?;

            let dst_off = y * width * 3;
            match color_type {
                0 => {
                    for x in 0..width {
                        let g = cur_row[x];
                        let d = dst_off + x * 3;
                        rgb[d] = g;
                        rgb[d + 1] = g;
                        rgb[d + 2] = g;
                    }
                }
                2 => {
                    rgb[dst_off..dst_off + width * 3].copy_from_slice(&cur_row);
                }
                3 => {
                    for x in 0..width {
                        let idx = cur_row[x] as usize;
                        let [r, g, b] = *palette
                            .get(idx)
                            .ok_or_else(|| format!("png: palette index {idx} out of bounds"))?;
                        let d = dst_off + x * 3;
                        rgb[d] = r;
                        rgb[d + 1] = g;
                        rgb[d + 2] = b;
                    }
                }
                4 => {
                    for x in 0..width {
                        let g = cur_row[x * 2];
                        let d = dst_off + x * 3;
                        rgb[d] = g;
                        rgb[d + 1] = g;
                        rgb[d + 2] = g;
                    }
                }
                6 => {
                    for x in 0..width {
                        let s = x * 4;
                        let d = dst_off + x * 3;
                        rgb[d] = cur_row[s];
                        rgb[d + 1] = cur_row[s + 1];
                        rgb[d + 2] = cur_row[s + 2];
                    }
                }
                _ => unreachable!(),
            }
            std::mem::swap(&mut prev_row, &mut cur_row);
        }

        Self::new(width, height, rgb)
    }

    /// Encode this image as an uncompressed 24-bit Windows BMP (useful for tests & round-trips).
    pub fn to_bmp(&self) -> Vec<u8> {
        let row_stride = (self.width * 3).div_ceil(4) * 4;
        let pixel_bytes = row_stride * self.height;
        let file_size = 54 + pixel_bytes;
        let mut out = vec![0u8; file_size];
        out[0] = b'B';
        out[1] = b'M';
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(self.width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(self.height as i32).to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
        for y in 0..self.height {
            let dst_row = 54 + (self.height - 1 - y) * row_stride;
            for x in 0..self.width {
                let [r, g, b] = self.pixel(x, y);
                let d = dst_row + x * 3;
                out[d] = b;
                out[d + 1] = g;
                out[d + 2] = r;
            }
        }
        out
    }

    /// Encode this image as a binary PPM (`P6`).
    pub fn to_ppm(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.data.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Resize the image to `(dst_w, dst_h)` using pixel-center-aligned bilinear interpolation.
    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> Result<Self, String> {
        if dst_w == 0 || dst_h == 0 {
            return Err("resize_bilinear: target dimensions must be non-zero".to_string());
        }
        if dst_w == self.width && dst_h == self.height {
            return Ok(self.clone());
        }
        let mut out = vec![0u8; dst_w * dst_h * 3];
        let scale_x = self.width as f32 / dst_w as f32;
        let scale_y = self.height as f32 / dst_h as f32;
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;

        for y in 0..dst_h {
            let sy = (((y as f32) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = sy - y0 as f32;
            let wy0 = 1.0 - fy;
            let wy1 = fy;

            for x in 0..dst_w {
                let sx = (((x as f32) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = sx - x0 as f32;
                let wx0 = 1.0 - fx;
                let wx1 = fx;

                let p00 = self.pixel(x0, y0);
                let p10 = self.pixel(x1, y0);
                let p01 = self.pixel(x0, y1);
                let p11 = self.pixel(x1, y1);

                let dst = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let v = wy0 * (wx0 * p00[c] as f32 + wx1 * p10[c] as f32)
                        + wy1 * (wx0 * p01[c] as f32 + wx1 * p11[c] as f32);
                    out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self::new(dst_w, dst_h, out)
    }

    /// Normalize RGB pixels into a CHW `[3, height, width]` FP32 tensor:
    /// `out[c, y, x] = (pixel[y, x, c] / 255.0 - mean[c]) / std[c]`.
    pub fn to_normalized_tensor(&self, mean: [f32; 3], std: [f32; 3]) -> Tensor {
        let hw = self.width * self.height;
        let mut data = vec![0.0f32; 3 * hw];
        let inv_255 = 1.0f32 / 255.0;
        let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
        for idx in 0..hw {
            let s = idx * 3;
            data[idx] = (self.data[s] as f32 * inv_255 - mean[0]) * inv_std[0];
            data[hw + idx] = (self.data[s + 1] as f32 * inv_255 - mean[1]) * inv_std[1];
            data[2 * hw + idx] = (self.data[s + 2] as f32 * inv_255 - mean[2]) * inv_std[2];
        }
        Tensor {
            data,
            shape: vec![3, self.height, self.width],
        }
    }

    /// Normalize with SigLIP mean/std (`mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]`),
    /// mapping `[0, 255]` to `[-1.0, 1.0]`.
    pub fn to_siglip_tensor(&self) -> Tensor {
        self.to_normalized_tensor([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    }

    /// Normalize with standard ImageNet mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`).
    pub fn to_imagenet_tensor(&self) -> Tensor {
        self.to_normalized_tensor([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    }
}

fn next_ppm_token(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if *pos == start {
        return Err("ppm: unexpected end of header".to_string());
    }
    String::from_utf8(bytes[start..*pos].to_vec())
        .map_err(|_| "ppm: non-UTF8 header token".to_string())
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or_else(|| "unexpected EOF".to_string())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or_else(|| "unexpected EOF".to_string())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> Result<i32, String> {
    let s = b.get(off..off + 4).ok_or_else(|| "unexpected EOF".to_string())?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u32_be(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or_else(|| "unexpected EOF".to_string())?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

// ============================================================================
// Pure-Rust PNG Row Unfiltering & RFC 1951 DEFLATE / Zlib Inflater
// ============================================================================

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_png_row(
    filter: u8,
    src: &[u8],
    prev: &[u8],
    dst: &mut [u8],
    bpp: usize,
) -> Result<(), String> {
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..src.len() {
                let a = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(a);
            }
        }
        2 => {
            for i in 0..src.len() {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..src.len() {
                let a = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                let b = prev[i] as u16;
                dst[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..src.len() {
                let a = if i >= bpp { dst[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
            }
        }
        other => return Err(format!("png: unsupported row filter {other}")),
    }
    Ok(())
}

/// Pure-Rust zlib stream decompressor (RFC 1950 header + RFC 1951 DEFLATE inflate).
pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib: stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 {
        return Err(format!("zlib: unsupported compression method {}", cmf & 0x0f));
    }
    if ((cmf as u16) * 256 + (flg as u16)) % 31 != 0 {
        return Err("zlib: header checksum failed".to_string());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib: preset dictionary (FDICT) is not supported".to_string());
    }
    // Strip 2-byte header and 4-byte trailing Adler-32 checksum
    inflate_deflate(&data[2..data.len() - 4])
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure_bits(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err("deflate: unexpected end of bitstream".to_string());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        self.ensure_bits(1)?;
        let bit = (self.bit_buf & 1) as u32;
        self.bit_buf >>= 1;
        self.bit_cnt -= 1;
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let discard = self.bit_cnt % 8;
        self.bit_buf >>= discard;
        self.bit_cnt -= discard;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        // Drain any whole bytes already sitting in bit_buf
        let mut remaining = len;
        while remaining > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self
                .byte_pos
                .checked_add(remaining)
                .ok_or_else(|| "deflate: stored block length overflow".to_string())?;
            if end > self.data.len() {
                return Err("deflate: truncated stored block".to_string());
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
        }
        Ok(())
    }
}

struct HuffmanTable {
    count: [u32; 16],
    first_code: [u32; 16],
    first_sym: [usize; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u32; 16];
        for &len in lengths {
            if len > 15 {
                return Err(format!("deflate: invalid Huffman code length {len}"));
            }
            if len > 0 {
                count[len as usize] += 1;
            }
        }
        let mut first_code = [0u32; 16];
        let mut first_sym = [0usize; 16];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for bits in 1..=15 {
            code = (code + count[bits - 1]) << 1;
            first_code[bits] = code;
            first_sym[bits] = sym_idx;
            sym_idx += count[bits] as usize;
        }
        let mut offsets = first_sym;
        let mut symbols = vec![0u16; sym_idx];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self {
            count,
            first_code,
            first_sym,
            symbols,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0u32;
        for len in 1..=15usize {
            code = (code << 1) | br.read_bit()?;
            let cnt = self.count[len];
            if cnt > 0 {
                let first = self.first_code[len];
                if code >= first && (code - first) < cnt {
                    return Ok(self.symbols[self.first_sym[len] + (code - first) as usize]);
                }
            }
        }
        Err("deflate: invalid Huffman code".to_string())
    }
}

fn fixed_huffman_tables() -> Result<(HuffmanTable, HuffmanTable), String> {
    let mut lit_lengths = [0u8; 288];
    for l in &mut lit_lengths[0..=143] {
        *l = 8;
    }
    for l in &mut lit_lengths[144..=255] {
        *l = 9;
    }
    for l in &mut lit_lengths[256..=279] {
        *l = 7;
    }
    for l in &mut lit_lengths[280..=287] {
        *l = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTable::from_lengths(&lit_lengths)?,
        HuffmanTable::from_lengths(&dist_lengths)?,
    ))
}

fn dynamic_huffman_tables(br: &mut BitReader<'_>) -> Result<(HuffmanTable, HuffmanTable), String> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("deflate: invalid dynamic Huffman table counts".to_string());
    }
    let mut cl_lengths = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or_else(|| "deflate: repeat code 16 with no previous length".to_string())?;
                let repeat = br.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("deflate: code length overflow".to_string());
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = br.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("deflate: code length overflow".to_string());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = br.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err("deflate: code length overflow".to_string());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err(format!("deflate: invalid code-length symbol {sym}")),
        }
    }
    let lit_table = HuffmanTable::from_lengths(&lengths[..hlit])?;
    let dist_table = HuffmanTable::from_lengths(&lengths[hlit..])?;
    Ok((lit_table, dist_table))
}

/// Pure-Rust RFC 1951 DEFLATE inflater supporting Stored, Fixed Huffman, and Dynamic Huffman blocks.
pub fn inflate_deflate(data: &[u8]) -> Result<Vec<u8>, String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_aligned_u16()?;
                let nlen = br.read_aligned_u16()?;
                if len != !nlen {
                    return Err("deflate: stored block LEN/NLEN mismatch".to_string());
                }
                br.read_aligned_bytes(len as usize, &mut out)?;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_huffman_tables()?
                } else {
                    dynamic_huffman_tables(&mut br)?
                };
                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let lidx = (sym - 257) as usize;
                        let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dist_table.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err(format!("deflate: invalid distance symbol {dsym}"));
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(format!(
                                "deflate: back-reference distance {dist} exceeds output len {}",
                                out.len()
                            ));
                        }
                        out.reserve(length);
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(format!("deflate: invalid literal/length symbol {sym}"));
                    }
                }
            }
            _ => return Err(format!("deflate: reserved block type {btype}")),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust Baseline DCT JPEG Decoder (SOF0) & Minimal Encoder
// ============================================================================

/// Standard JPEG 8×8 zigzag scan order: `ZIGZAG[k]` is the row-major index `y * 8 + x`.
const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[inline]
fn read_u16_be(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or_else(|| "jpeg: unexpected EOF".to_string())?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

struct JpegHuffTable {
    count: [u32; 17],
    first_code: [u32; 17],
    first_sym: [usize; 17],
    symbols: Vec<u8>,
}

impl JpegHuffTable {
    fn from_dht(bits: &[u8; 16], symbols: Vec<u8>) -> Self {
        let mut count = [0u32; 17];
        let mut first_code = [0u32; 17];
        let mut first_sym = [0usize; 17];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for len in 1..=16 {
            count[len] = bits[len - 1] as u32;
            first_code[len] = code;
            first_sym[len] = sym_idx;
            code = (code + count[len]) << 1;
            sym_idx += count[len] as usize;
        }
        Self {
            count,
            first_code,
            first_sym,
            symbols,
        }
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, String> {
        let mut code = 0u32;
        for len in 1..=16usize {
            code = (code << 1) | br.read_bit()?;
            let cnt = self.count[len];
            if cnt > 0 {
                let first = self.first_code[len];
                if code >= first && (code - first) < cnt {
                    return Ok(self.symbols[self.first_sym[len] + (code - first) as usize]);
                }
            }
        }
        Err("jpeg: invalid Huffman code in entropy stream".to_string())
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u8,
    bit_cnt: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn next_entropy_byte(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err("jpeg: unexpected EOF in entropy stream".to_string());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xff {
            if self.pos >= self.data.len() {
                return Err("jpeg: truncated 0xFF escape in entropy stream".to_string());
            }
            let next = self.data[self.pos];
            if next == 0x00 {
                self.pos += 1;
                Ok(0xff)
            } else {
                // Step back so marker remains visible to the caller (e.g. RSTm or EOI).
                self.pos -= 1;
                Err(format!("jpeg: unexpected marker 0xFF{next:02X} inside entropy data"))
            }
        } else {
            Ok(b)
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bit_cnt == 0 {
            self.bit_buf = self.next_entropy_byte()?;
            self.bit_cnt = 8;
        }
        let bit = ((self.bit_buf >> 7) & 1) as u32;
        self.bit_buf <<= 1;
        self.bit_cnt -= 1;
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    fn consume_restart_marker(&mut self) -> Result<(), String> {
        // Discard remaining padding bits in current byte
        self.bit_buf = 0;
        self.bit_cnt = 0;
        // Skip any 0xFF fill bytes before RSTm (0xD0..=0xD7)
        while self.pos < self.data.len() && self.data[self.pos] == 0xff {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("jpeg: unexpected EOF expecting restart marker".to_string());
        }
        let marker = self.data[self.pos];
        if !(0xd0..=0xd7).contains(&marker) {
            return Err(format!(
                "jpeg: expected restart marker RST0..RST7 (0xD0..0xD7), got 0x{marker:02X}"
            ));
        }
        self.pos += 1;
        Ok(())
    }
}

#[inline]
fn jpeg_extend(v: u32, t: u8) -> i32 {
    if t == 0 {
        return 0;
    }
    let threshold = 1u32 << (t - 1);
    if v < threshold {
        (v as i32) - ((1i32 << t) - 1)
    } else {
        v as i32
    }
}

/// Precompute the 8×8 1D DCT/IDCT basis matrix `C[u][x] = 0.5 * alpha(u) * cos((2x+1) * u * pi / 16)`.
fn dct_basis_8x8() -> [[f32; 8]; 8] {
    let mut c = [[0.0f32; 8]; 8];
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let pi_over_16 = std::f32::consts::PI / 16.0;
    for u in 0..8 {
        let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
        for x in 0..8 {
            c[u][x] = 0.5 * alpha * (((2 * x + 1) * u) as f32 * pi_over_16).cos();
        }
    }
    c
}

/// Separable 8×8 2D Inverse DCT (`freq[v*8 + u]` -> `spatial[y*8 + x]` shifted by +128 and clamped to `[0, 255]`).
fn idct_8x8(freq: &[f32; 64], basis: &[[f32; 8]; 8]) -> [u8; 64] {
    // 1D IDCT along rows (u -> x)
    let mut tmp = [0.0f32; 64];
    for v in 0..8 {
        let row_off = v * 8;
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                sum += freq[row_off + u] * basis[u][x];
            }
            tmp[row_off + x] = sum;
        }
    }
    // 1D IDCT along columns (v -> y) + level shift (+128)
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * basis[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Separable 8×8 2D Forward DCT (`spatial[y*8 + x]` already level-shifted by -128 -> `freq[v*8 + u]`).
fn fdct_8x8(spatial: &[f32; 64], basis: &[[f32; 8]; 8]) -> [f32; 64] {
    // 1D DCT along rows (x -> u)
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        let row_off = y * 8;
        for u in 0..8 {
            let mut sum = 0.0f32;
            for x in 0..8 {
                sum += spatial[row_off + x] * basis[u][x];
            }
            tmp[row_off + u] = sum;
        }
    }
    // 1D DCT along columns (y -> v)
    let mut freq = [0.0f32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0f32;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * basis[v][y];
            }
            freq[v * 8 + u] = sum;
        }
    }
    freq
}

#[derive(Clone, Copy, Debug)]
struct JpegComponent {
    id: u8,
    h: usize,
    v: usize,
    qt_id: usize,
    dc_id: usize,
    ac_id: usize,
}

#[inline]
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> [u8; 3] {
    let cb = cb - 128.0;
    let cr = cr - 128.0;
    let r = (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
    let g = (y - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
    let b = (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
    [r, g, b]
}

/// Pure-Rust Baseline DCT JPEG (`SOF0`, `0xFF 0xD8`) decoder supporting:
/// - `DQT` (8-bit quantization tables)
/// - `DHT` (DC and AC Huffman tables)
/// - `SOF0` (1-component grayscale or 3-component YCbCr with 4:4:4, 4:2:2, or 4:2:0 subsampling)
/// - `DRI` (restart intervals & `RST0..RST7` markers)
/// - `SOS` (MCU Huffman decode + zigzag dequantization + separable 8×8 2D IDCT + YCbCr→RGB)
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return Err("jpeg: invalid SOI signature (expected 0xFF 0xD8)".to_string());
    }

    let mut qtables: [Option<[u16; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut width = 0usize;
    let mut height = 0usize;
    let mut components: Vec<JpegComponent> = Vec::new();
    let mut restart_interval = 0usize;
    let mut saw_sof0 = false;

    let mut pos = 2usize;
    while pos < bytes.len() {
        // Find next 0xFF marker prefix
        if bytes[pos] != 0xff {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            0xd8 | 0x01 | 0xd0..=0xd7 => continue, // SOI / TEM / standalone RST
            0xd9 => break,                         // EOI
            0xdb => {
                // DQT: Define Quantization Table(s)
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len < 2 || pos + seg_len > bytes.len() {
                    return Err("jpeg: invalid DQT segment length".to_string());
                }
                let seg_end = pos + seg_len;
                let mut p = pos + 2;
                while p < seg_end {
                    let info = bytes[p];
                    p += 1;
                    let precision = info >> 4;
                    let tq = (info & 0x0f) as usize;
                    if tq >= 4 {
                        return Err(format!("jpeg: invalid DQT table id {tq}"));
                    }
                    let mut qt = [0u16; 64];
                    if precision == 0 {
                        if p + 64 > seg_end {
                            return Err("jpeg: truncated 8-bit DQT table".to_string());
                        }
                        for i in 0..64 {
                            qt[i] = bytes[p + i] as u16;
                        }
                        p += 64;
                    } else if precision == 1 {
                        if p + 128 > seg_end {
                            return Err("jpeg: truncated 16-bit DQT table".to_string());
                        }
                        for i in 0..64 {
                            qt[i] = read_u16_be(bytes, p + i * 2)?;
                        }
                        p += 128;
                    } else {
                        return Err(format!("jpeg: unsupported DQT precision {precision}"));
                    }
                    qtables[tq] = Some(qt);
                }
                pos = seg_end;
            }
            0xc4 => {
                // DHT: Define Huffman Table(s)
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len < 2 || pos + seg_len > bytes.len() {
                    return Err("jpeg: invalid DHT segment length".to_string());
                }
                let seg_end = pos + seg_len;
                let mut p = pos + 2;
                while p < seg_end {
                    if p + 17 > seg_end {
                        return Err("jpeg: truncated DHT header".to_string());
                    }
                    let info = bytes[p];
                    p += 1;
                    let tc = info >> 4; // 0 = DC, 1 = AC
                    let th = (info & 0x0f) as usize;
                    if th >= 4 || tc > 1 {
                        return Err(format!("jpeg: invalid DHT class={tc} id={th}"));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&bytes[p..p + 16]);
                    p += 16;
                    let total_syms: usize = bits.iter().map(|&b| b as usize).sum();
                    if p + total_syms > seg_end {
                        return Err("jpeg: truncated DHT symbols".to_string());
                    }
                    let syms = bytes[p..p + total_syms].to_vec();
                    p += total_syms;
                    let table = JpegHuffTable::from_dht(&bits, syms);
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                }
                pos = seg_end;
            }
            0xdd => {
                // DRI: Define Restart Interval
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len != 4 || pos + seg_len > bytes.len() {
                    return Err("jpeg: invalid DRI segment".to_string());
                }
                restart_interval = read_u16_be(bytes, pos + 2)? as usize;
                pos += seg_len;
            }
            0xc0 => {
                // SOF0: Baseline DCT
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len < 8 || pos + seg_len > bytes.len() {
                    return Err("jpeg: invalid SOF0 segment".to_string());
                }
                let precision = bytes[pos + 2];
                if precision != 8 {
                    return Err(format!(
                        "jpeg: unsupported sample precision {precision} (only 8-bit Baseline supported)"
                    ));
                }
                height = read_u16_be(bytes, pos + 3)? as usize;
                width = read_u16_be(bytes, pos + 5)? as usize;
                let n_comp = bytes[pos + 7] as usize;
                if width == 0 || height == 0 {
                    return Err("jpeg: zero width or height in SOF0".to_string());
                }
                if n_comp != 1 && n_comp != 3 {
                    return Err(format!(
                        "jpeg: unsupported component count {n_comp} (only 1-component grayscale or 3-component YCbCr supported)"
                    ));
                }
                if seg_len < 8 + n_comp * 3 {
                    return Err("jpeg: truncated SOF0 component table".to_string());
                }
                components.clear();
                for i in 0..n_comp {
                    let off = pos + 8 + i * 3;
                    let id = bytes[off];
                    let sf = bytes[off + 1];
                    let h = (sf >> 4) as usize;
                    let v = (sf & 0x0f) as usize;
                    let qt_id = bytes[off + 2] as usize;
                    if h == 0 || v == 0 || h > 4 || v > 4 || qt_id >= 4 {
                        return Err(format!(
                            "jpeg: invalid sampling factor ({h}x{v}) or qt_id {qt_id}"
                        ));
                    }
                    components.push(JpegComponent {
                        id,
                        h,
                        v,
                        qt_id,
                        dc_id: 0,
                        ac_id: 0,
                    });
                }
                saw_sof0 = true;
                pos += seg_len;
            }
            0xc1 | 0xc2 | 0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                return Err(format!(
                    "jpeg: unsupported SOF marker 0xFF{marker:02X} (only Baseline DCT SOF0 is supported)"
                ));
            }
            0xda => {
                // SOS: Start of Scan
                if !saw_sof0 {
                    return Err("jpeg: SOS encountered before SOF0".to_string());
                }
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len < 6 || pos + seg_len > bytes.len() {
                    return Err("jpeg: invalid SOS segment".to_string());
                }
                let ns = bytes[pos + 2] as usize;
                if ns != components.len() || seg_len < 6 + ns * 2 {
                    return Err("jpeg: SOS component count mismatch".to_string());
                }
                let mut scan_order = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = bytes[pos + 3 + i * 2];
                    let td_ta = bytes[pos + 4 + i * 2];
                    let dc_id = (td_ta >> 4) as usize;
                    let ac_id = (td_ta & 0x0f) as usize;
                    if dc_id >= 4 || ac_id >= 4 {
                        return Err(format!("jpeg: invalid SOS Huffman selector dc={dc_id} ac={ac_id}"));
                    }
                    let comp_idx = components
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| format!("jpeg: unknown component selector {cs} in SOS"))?;
                    components[comp_idx].dc_id = dc_id;
                    components[comp_idx].ac_id = ac_id;
                    scan_order.push(comp_idx);
                }

                // Validate all referenced quantization and Huffman tables exist
                for &ci in &scan_order {
                    let c = components[ci];
                    if qtables[c.qt_id].is_none() {
                        return Err(format!("jpeg: missing quantization table {}", c.qt_id));
                    }
                    if dc_tables[c.dc_id].is_none() {
                        return Err(format!("jpeg: missing DC Huffman table {}", c.dc_id));
                    }
                    if ac_tables[c.ac_id].is_none() {
                        return Err(format!("jpeg: missing AC Huffman table {}", c.ac_id));
                    }
                }

                let entropy_start = pos + seg_len;
                let mut br = JpegBitReader::new(bytes, entropy_start);
                let basis = dct_basis_8x8();

                let max_h = components.iter().map(|c| c.h).max().unwrap_or(1);
                let max_v = components.iter().map(|c| c.v).max().unwrap_or(1);
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcu_cols = width.div_ceil(mcu_w);
                let mcu_rows = height.div_ceil(mcu_h);
                let total_mcus = mcu_cols * mcu_rows;

                let mut dc_pred = vec![0i32; components.len()];
                let mut rgb = vec![0u8; width * height * 3];
                let mut comp_blocks: Vec<Vec<[u8; 64]>> = components
                    .iter()
                    .map(|c| vec![[0u8; 64]; c.h * c.v])
                    .collect();

                let mut mcus_decoded = 0usize;
                for mcu_y in 0..mcu_rows {
                    for mcu_x in 0..mcu_cols {
                        // Decode all 8×8 blocks for each component in scan order
                        for &ci in &scan_order {
                            let comp = components[ci];
                            let qt = qtables[comp.qt_id].as_ref().unwrap();
                            let dc_tbl = dc_tables[comp.dc_id].as_ref().unwrap();
                            let ac_tbl = ac_tables[comp.ac_id].as_ref().unwrap();
                            let n_blocks = comp.h * comp.v;

                            for blk_idx in 0..n_blocks {
                                let mut freq = [0.0f32; 64];

                                // 1. DC coefficient
                                let dc_cat = dc_tbl.decode(&mut br)?;
                                if dc_cat > 15 {
                                    return Err(format!("jpeg: invalid DC category {dc_cat}"));
                                }
                                let dc_bits = br.read_bits(dc_cat)?;
                                let dc_diff = jpeg_extend(dc_bits, dc_cat);
                                dc_pred[ci] += dc_diff;
                                freq[JPEG_ZIGZAG[0]] = (dc_pred[ci] as f32) * (qt[0] as f32);

                                // 2. AC coefficients (k = 1..64)
                                let mut k = 1usize;
                                while k < 64 {
                                    let rs = ac_tbl.decode(&mut br)?;
                                    let r = (rs >> 4) as usize;
                                    let s = rs & 0x0f;
                                    if s == 0 {
                                        if r == 0 {
                                            break; // EOB
                                        } else if r == 15 {
                                            k += 16; // ZRL (16 zeros)
                                            continue;
                                        } else {
                                            break;
                                        }
                                    }
                                    k += r;
                                    if k >= 64 {
                                        return Err("jpeg: AC run-length exceeded 64 coefficients".to_string());
                                    }
                                    let ac_bits = br.read_bits(s)?;
                                    let ac_val = jpeg_extend(ac_bits, s);
                                    freq[JPEG_ZIGZAG[k]] = (ac_val as f32) * (qt[k] as f32);
                                    k += 1;
                                }

                                comp_blocks[ci][blk_idx] = idct_8x8(&freq, &basis);
                            }
                        }

                        // Upsample components and convert YCbCr (or grayscale) -> RGB for this MCU
                        let x0 = mcu_x * mcu_w;
                        let y0 = mcu_y * mcu_h;
                        let py_max = mcu_h.min(height - y0);
                        let px_max = mcu_w.min(width - x0);
                        if components.len() == 1 {
                            let h0 = components[0].h;
                            let v0 = components[0].v;
                            for py in 0..py_max {
                                let cy = (py * v0) / max_v;
                                let by = cy / 8;
                                let iy = cy % 8;
                                let dst_row = (y0 + py) * width * 3;
                                for px in 0..px_max {
                                    let cx = (px * h0) / max_h;
                                    let bx = cx / 8;
                                    let ix = cx % 8;
                                    let g = comp_blocks[0][by * h0 + bx][iy * 8 + ix];
                                    let d = dst_row + (x0 + px) * 3;
                                    rgb[d] = g;
                                    rgb[d + 1] = g;
                                    rgb[d + 2] = g;
                                }
                            }
                        } else {
                            let (h0, v0) = (components[0].h, components[0].v);
                            let (h1, v1) = (components[1].h, components[1].v);
                            let (h2, v2) = (components[2].h, components[2].v);
                            for py in 0..py_max {
                                let cy0 = (py * v0) / max_v;
                                let cy1 = (py * v1) / max_v;
                                let cy2 = (py * v2) / max_v;
                                let dst_row = (y0 + py) * width * 3;
                                for px in 0..px_max {
                                    let cx0 = (px * h0) / max_h;
                                    let cx1 = (px * h1) / max_h;
                                    let cx2 = (px * h2) / max_h;
                                    let y_val = comp_blocks[0][(cy0 / 8) * h0 + (cx0 / 8)]
                                        [(cy0 % 8) * 8 + (cx0 % 8)] as f32;
                                    let cb_val = comp_blocks[1][(cy1 / 8) * h1 + (cx1 / 8)]
                                        [(cy1 % 8) * 8 + (cx1 % 8)] as f32;
                                    let cr_val = comp_blocks[2][(cy2 / 8) * h2 + (cx2 / 8)]
                                        [(cy2 % 8) * 8 + (cx2 % 8)] as f32;
                                    let [r, g, b] = ycbcr_to_rgb(y_val, cb_val, cr_val);
                                    let d = dst_row + (x0 + px) * 3;
                                    rgb[d] = r;
                                    rgb[d + 1] = g;
                                    rgb[d + 2] = b;
                                }
                            }
                        }

                        mcus_decoded += 1;
                        if restart_interval > 0
                            && mcus_decoded < total_mcus
                            && mcus_decoded % restart_interval == 0
                        {
                            for p in &mut dc_pred {
                                *p = 0;
                            }
                            br.consume_restart_marker()?;
                        }
                    }
                }

                return RgbImage::new(width, height, rgb);
            }
            _ => {
                // Skip APPn, COM, and other length-prefixed segments
                let seg_len = read_u16_be(bytes, pos)? as usize;
                if seg_len < 2 || pos + seg_len > bytes.len() {
                    return Err(format!("jpeg: invalid segment length for marker 0xFF{marker:02X}"));
                }
                pos += seg_len;
            }
        }
    }

    Err("jpeg: missing SOS entropy scan data".to_string())
}

struct JpegBitWriter {
    out: Vec<u8>,
    bit_buf: u8,
    bit_cnt: u8,
}

impl JpegBitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.bit_buf = (self.bit_buf << 1) | bit;
            self.bit_cnt += 1;
            if self.bit_cnt == 8 {
                let byte = self.bit_buf;
                self.out.push(byte);
                if byte == 0xff {
                    self.out.push(0x00); // JPEG byte stuffing
                }
                self.bit_buf = 0;
                self.bit_cnt = 0;
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bit_cnt > 0 {
            let pad = 8 - self.bit_cnt;
            self.write_bits((1u32 << pad) - 1, pad);
        }
    }
}

#[inline]
fn jpeg_category_and_bits(val: i32) -> (u8, u32) {
    if val == 0 {
        return (0, 0);
    }
    let abs = val.unsigned_abs();
    let cat = (32 - abs.leading_zeros()) as u8;
    let bits = if val > 0 {
        val as u32
    } else {
        ((1i32 << cat) - 1 + val) as u32
    };
    (cat, bits)
}

fn build_canonical_encode_map(bits: &[u8; 16], syms: &[u8]) -> [(u32, u8); 256] {
    let mut map = [(0u32, 0u8); 256];
    let mut code = 0u32;
    let mut idx = 0usize;
    for len in 1..=16u8 {
        let cnt = bits[(len - 1) as usize] as usize;
        for _ in 0..cnt {
            map[syms[idx] as usize] = (code, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    map
}

/// Internal Baseline JPEG encoder supporting 4:4:4 YCbCr, 4:2:0 YCbCr, grayscale, and optional DRI.
fn encode_jpeg_with_options(
    img: &RgbImage,
    q_step: u8,
    subsample_420: bool,
    grayscale: bool,
    restart_interval: u16,
) -> Vec<u8> {
    let q_step = q_step.max(1);
    let qtable = [q_step; 64];
    let basis = dct_basis_8x8();

    // Canonical DC Huffman table covering categories 0..=11
    let dc_bits: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    let dc_syms: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let dc_map = build_canonical_encode_map(&dc_bits, &dc_syms);

    // Canonical AC Huffman table covering EOB (0x00), ZRL (0xF0), and all (run 0..16, size 1..=11)
    let ac_bits: [u8; 16] = [0, 2, 0, 0, 0, 0, 0, 0, 176, 0, 0, 0, 0, 0, 0, 0];
    let mut ac_syms = Vec::with_capacity(178);
    ac_syms.push(0x00); // EOB
    ac_syms.push(0xf0); // ZRL
    for r in 0..16u8 {
        for s in 1..=11u8 {
            ac_syms.push((r << 4) | s);
        }
    }
    let ac_map = build_canonical_encode_map(&ac_bits, &ac_syms);

    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xff, 0xd8]);

    // DQT (table 0, 8-bit)
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
    out.extend_from_slice(&qtable);

    // SOF0
    let n_comp: u8 = if grayscale { 1 } else { 3 };
    let sof_len = (8 + n_comp as usize * 3) as u16;
    out.extend_from_slice(&[0xff, 0xc0]);
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(8); // 8-bit precision
    out.extend_from_slice(&(img.height as u16).to_be_bytes());
    out.extend_from_slice(&(img.width as u16).to_be_bytes());
    out.push(n_comp);
    if grayscale {
        out.extend_from_slice(&[1, 0x11, 0]);
    } else if subsample_420 {
        out.extend_from_slice(&[1, 0x22, 0]); // Y: 2x2
        out.extend_from_slice(&[2, 0x11, 0]); // Cb: 1x1
        out.extend_from_slice(&[3, 0x11, 0]); // Cr: 1x1
    } else {
        out.extend_from_slice(&[1, 0x11, 0]); // Y: 1x1
        out.extend_from_slice(&[2, 0x11, 0]); // Cb: 1x1
        out.extend_from_slice(&[3, 0x11, 0]); // Cr: 1x1
    }

    // DHT: DC table 0
    let dc_len = (2 + 1 + 16 + dc_syms.len()) as u16;
    out.extend_from_slice(&[0xff, 0xc4]);
    out.extend_from_slice(&dc_len.to_be_bytes());
    out.push(0x00); // tc=0 (DC), th=0
    out.extend_from_slice(&dc_bits);
    out.extend_from_slice(&dc_syms);

    // DHT: AC table 0
    let ac_len = (2 + 1 + 16 + ac_syms.len()) as u16;
    out.extend_from_slice(&[0xff, 0xc4]);
    out.extend_from_slice(&ac_len.to_be_bytes());
    out.push(0x10); // tc=1 (AC), th=0
    out.extend_from_slice(&ac_bits);
    out.extend_from_slice(&ac_syms);

    // Optional DRI
    if restart_interval > 0 {
        out.extend_from_slice(&[0xff, 0xdd, 0x00, 0x04]);
        out.extend_from_slice(&restart_interval.to_be_bytes());
    }

    // SOS
    let sos_len = (6 + n_comp as usize * 2) as u16;
    out.extend_from_slice(&[0xff, 0xda]);
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(n_comp);
    for cid in 1..=n_comp {
        out.push(cid);
        out.push(0x00); // DC table 0, AC table 0
    }
    out.extend_from_slice(&[0x00, 0x3f, 0x00]); // Ss=0, Se=63, Ah/Al=0

    // Helper to encode one 8×8 shifted spatial block
    let encode_block = |spatial: &[f32; 64], dc_pred: &mut i32, bw: &mut JpegBitWriter| {
        let freq = fdct_8x8(spatial, &basis);
        let mut qz = [0i32; 64];
        let inv_q = 1.0 / q_step as f32;
        for k in 0..64 {
            qz[k] = (freq[JPEG_ZIGZAG[k]] * inv_q).round() as i32;
        }
        let dc_diff = qz[0] - *dc_pred;
        *dc_pred = qz[0];
        let (dc_cat, dc_bits_val) = jpeg_category_and_bits(dc_diff);
        let (code, len) = dc_map[dc_cat as usize];
        bw.write_bits(code, len);
        if dc_cat > 0 {
            bw.write_bits(dc_bits_val, dc_cat);
        }

        let mut last_nz = 0usize;
        for k in (1..64).rev() {
            if qz[k] != 0 {
                last_nz = k;
                break;
            }
        }
        let mut zero_run = 0u8;
        for &val in &qz[1..=last_nz] {
            if val == 0 {
                zero_run += 1;
                if zero_run == 16 {
                    let (zcode, zlen) = ac_map[0xf0];
                    bw.write_bits(zcode, zlen);
                    zero_run = 0;
                }
            } else {
                let (cat, bits_val) = jpeg_category_and_bits(val);
                let sym = ((zero_run << 4) | cat) as usize;
                let (ac_code, ac_len) = ac_map[sym];
                bw.write_bits(ac_code, ac_len);
                bw.write_bits(bits_val, cat);
                zero_run = 0;
            }
        }
        if last_nz < 63 {
            let (eob_code, eob_len) = ac_map[0x00];
            bw.write_bits(eob_code, eob_len);
        }
    };

    let sample_ycbcr = |x: usize, y: usize| -> (f32, f32, f32) {
        let cx = x.min(img.width - 1);
        let cy = y.min(img.height - 1);
        let [r, g, b] = img.pixel(cx, cy);
        let (rf, gf, bf) = (r as f32, g as f32, b as f32);
        let yv = 0.299 * rf + 0.587 * gf + 0.114 * bf;
        let cb = -0.168736 * rf - 0.331264 * gf + 0.5 * bf + 128.0;
        let cr = 0.5 * rf - 0.418688 * gf - 0.081312 * bf + 128.0;
        (yv - 128.0, cb - 128.0, cr - 128.0)
    };

    let mut bw = JpegBitWriter::new();
    let mut dc_pred = [0i32; 3];
    let mcu_step = if !grayscale && subsample_420 { 16 } else { 8 };
    let mcu_cols = img.width.div_ceil(mcu_step);
    let mcu_rows = img.height.div_ceil(mcu_step);
    let total_mcus = mcu_cols * mcu_rows;
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            let x0 = mx * mcu_step;
            let y0 = my * mcu_step;
            if grayscale {
                let mut yb = [0.0f32; 64];
                for dy in 0..8 {
                    for dx in 0..8 {
                        yb[dy * 8 + dx] = sample_ycbcr(x0 + dx, y0 + dy).0;
                    }
                }
                encode_block(&yb, &mut dc_pred[0], &mut bw);
            } else if subsample_420 {
                // 4 Y blocks (2x2), then 1 Cb block, 1 Cr block
                for by in 0..2 {
                    for bx in 0..2 {
                        let mut yb = [0.0f32; 64];
                        for dy in 0..8 {
                            for dx in 0..8 {
                                yb[dy * 8 + dx] = sample_ycbcr(x0 + bx * 8 + dx, y0 + by * 8 + dy).0;
                            }
                        }
                        encode_block(&yb, &mut dc_pred[0], &mut bw);
                    }
                }
                let mut cbb = [0.0f32; 64];
                let mut crb = [0.0f32; 64];
                for dy in 0..8 {
                    for dx in 0..8 {
                        let mut cb_sum = 0.0f32;
                        let mut cr_sum = 0.0f32;
                        for sy in 0..2 {
                            for sx in 0..2 {
                                let (_, cb, cr) = sample_ycbcr(x0 + dx * 2 + sx, y0 + dy * 2 + sy);
                                cb_sum += cb;
                                cr_sum += cr;
                            }
                        }
                        cbb[dy * 8 + dx] = cb_sum * 0.25;
                        crb[dy * 8 + dx] = cr_sum * 0.25;
                    }
                }
                encode_block(&cbb, &mut dc_pred[1], &mut bw);
                encode_block(&crb, &mut dc_pred[2], &mut bw);
            } else {
                // 4:4:4: 1 Y, 1 Cb, 1 Cr block per MCU
                let mut yb = [0.0f32; 64];
                let mut cbb = [0.0f32; 64];
                let mut crb = [0.0f32; 64];
                for dy in 0..8 {
                    for dx in 0..8 {
                        let (yv, cb, cr) = sample_ycbcr(x0 + dx, y0 + dy);
                        let i = dy * 8 + dx;
                        yb[i] = yv;
                        cbb[i] = cb;
                        crb[i] = cr;
                    }
                }
                encode_block(&yb, &mut dc_pred[0], &mut bw);
                encode_block(&cbb, &mut dc_pred[1], &mut bw);
                encode_block(&crb, &mut dc_pred[2], &mut bw);
            }

            mcu_idx += 1;
            if restart_interval > 0
                && mcu_idx < total_mcus
                && mcu_idx % (restart_interval as usize) == 0
            {
                bw.flush_ones();
                bw.out.push(0xff);
                bw.out.push(0xd0 + (rst_num & 7));
                rst_num = rst_num.wrapping_add(1);
                dc_pred = [0; 3];
            }
        }
    }

    bw.flush_ones();
    out.extend_from_slice(&bw.out);
    // EOI
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

/// Encode an `RgbImage` into valid high-quality Baseline DCT JPEG bytes (4:4:4 YCbCr, `SOF0`).
pub fn encode_jpeg_minimal(img: &RgbImage) -> Vec<u8> {
    encode_jpeg_with_options(img, 1, false, false, 0)
}

// ============================================================================
// ViT / SigLIP Vision Encoder + Spatial Patch Merger + Multimodal Projector
// ============================================================================

/// Configuration for the ViT / SigLIP vision encoder and multimodal projector.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    /// Input square image resolution in pixels (e.g. 384 for SigLIP-SO400M-384).
    pub image_size: usize,
    /// Square patch side length in pixels (e.g. 14).
    pub patch_size: usize,
    /// Vision Transformer hidden width.
    pub hidden_size: usize,
    /// Vision Transformer MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of Transformer encoder layers.
    pub num_layers: usize,
    /// Number of multi-head self-attention heads.
    pub num_heads: usize,
    /// Target LLM embedding dimension produced by `VisionProjector`.
    pub lm_hidden_size: usize,
    /// Spatial patch merge factor (`1` = no merge, `2` = 2×2 Qwen2.5-VL patch merger).
    pub spatial_merge_size: usize,
    /// LayerNorm epsilon.
    pub layer_norm_eps: f32,
}

impl VisionConfig {
    /// SigLIP-SO400M-384 preset (`384×384`, `14×14` patches -> `27×27 = 729` visual tokens).
    pub fn siglip_so400m_384() -> Self {
        Self {
            image_size: 384,
            patch_size: 14,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            lm_hidden_size: 2048,
            spatial_merge_size: 1,
            layer_norm_eps: 1e-6,
        }
    }

    /// Gemma 3 SigLIP vision tower preset (`896×896`, `14×14` patches -> `64×64` grid -> 4×4 merge -> 256 visual tokens).
    pub fn gemma3_siglip_896(lm_hidden_size: usize) -> Self {
        Self {
            image_size: 896,
            patch_size: 14,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            lm_hidden_size,
            spatial_merge_size: 4,
            layer_norm_eps: 1e-6,
        }
    }

    /// Gemma 4 SigLIP vision tower preset (`448×448`, `14×14` patches -> `32×32` grid -> 2×2 merge -> 256 visual tokens).
    pub fn gemma4_siglip(lm_hidden_size: usize) -> Self {
        Self {
            image_size: 448,
            patch_size: 14,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            lm_hidden_size,
            spatial_merge_size: 2,
            layer_norm_eps: 1e-6,
        }
    }

    /// Compact Qwen2.5-VL-style preset (`112×112`, `14×14` patches, 2×2 spatial patch merge -> 16 visual tokens).
    pub fn qwen2_5_vl_tiny() -> Self {
        Self {
            image_size: 112,
            patch_size: 14,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 4,
            num_heads: 4,
            lm_hidden_size: 256,
            spatial_merge_size: 2,
            layer_norm_eps: 1e-6,
        }
    }

    /// Fast tiny fixture for unit tests (`32×32`, `8×8` patches -> `4×4 = 16` patches -> 2×2 merge -> 4 visual tokens).
    pub fn tiny_fixture() -> Self {
        Self {
            image_size: 32,
            patch_size: 8,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_heads: 4,
            lm_hidden_size: 64,
            spatial_merge_size: 2,
            layer_norm_eps: 1e-6,
        }
    }

    /// Parse `vision_config` from a HuggingFace `config.json` (Gemma 3/4, SigLIP, Qwen2.5-VL).
    pub fn from_hf_config_json(path: &Path, lm_hidden_size: usize) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("vision config: failed to read {}: {e}", path.display()))?;
        let root = parse_json(&txt)?;
        let vc = root.get("vision_config").unwrap_or(&root);
        let hidden_size = vc.get("hidden_size").and_then(JsonValue::as_usize).ok_or_else(|| {
            format!("vision config {}: missing hidden_size", path.display())
        })?;
        let patch_size = vc.get("patch_size").and_then(JsonValue::as_usize).unwrap_or(14);
        let num_layers = vc.get("num_hidden_layers").and_then(JsonValue::as_usize).unwrap_or(27);
        let num_heads = vc.get("num_attention_heads").and_then(JsonValue::as_usize).unwrap_or(16);
        let intermediate_size = vc.get("intermediate_size").and_then(JsonValue::as_usize).unwrap_or(hidden_size * 4);
        let spatial_merge_size = vc
            .get("pooling_kernel_size")
            .or_else(|| vc.get("spatial_merge_size"))
            .and_then(JsonValue::as_usize)
            .unwrap_or(2)
            .max(1);
        let image_size = vc.get("image_size").and_then(JsonValue::as_usize).unwrap_or_else(|| {
            // Gemma 4 vision configs omit image_size and specify patch_size + pooling_kernel_size
            let unit = patch_size * spatial_merge_size;
            (384 / unit).max(1) * unit
        });
        let layer_norm_eps = vc
            .get("layer_norm_eps")
            .or_else(|| vc.get("rms_norm_eps"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-6) as f32;
        let cfg = Self {
            image_size,
            patch_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            lm_hidden_size: lm_hidden_size.max(1),
            spatial_merge_size,
            layer_norm_eps,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Patch grid side length (`image_size / patch_size`).
    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Total number of raw patches before spatial merging (`grid_size * grid_size`).
    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    /// Number of visual tokens emitted after `spatial_merge_size × spatial_merge_size` merging.
    pub fn num_visual_tokens(&self) -> usize {
        let m = self.spatial_merge_size.max(1);
        let mg = self.grid_size() / m;
        mg * mg
    }

    /// Validate architectural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size == 0 || self.image_size < self.patch_size {
            return Err("vision config: image_size must be >= patch_size > 0".to_string());
        }
        if self.hidden_size == 0 || self.num_heads == 0 || self.hidden_size % self.num_heads != 0 {
            return Err(
                "vision config: hidden_size must be non-zero and divisible by num_heads"
                    .to_string(),
            );
        }
        if self.intermediate_size == 0 || self.lm_hidden_size == 0 {
            return Err(
                "vision config: intermediate_size and lm_hidden_size must be non-zero".to_string(),
            );
        }
        let m = self.spatial_merge_size;
        if m == 0 || self.grid_size() % m != 0 {
            return Err(format!(
                "vision config: grid_size ({}) must be divisible by spatial_merge_size ({m})",
                self.grid_size()
            ));
        }
        Ok(())
    }
}

/// One Pre-LN ViT / SigLIP Transformer encoder block (non-causal MHSA + GELU MLP).
#[derive(Clone, Debug)]
pub struct VisionBlock {
    pub ln1_w: Tensor,
    pub ln1_b: Tensor,
    pub wq: Tensor,
    pub bq: Tensor,
    pub wk: Tensor,
    pub bk: Tensor,
    pub wv: Tensor,
    pub bv: Tensor,
    pub wo: Tensor,
    pub bo: Tensor,
    pub ln2_w: Tensor,
    pub ln2_b: Tensor,
    pub fc1_w: Tensor,
    pub fc1_b: Tensor,
    pub fc2_w: Tensor,
    pub fc2_b: Tensor,
}

impl VisionBlock {
    fn new(cfg: &VisionConfig, rng: &mut Rng) -> Self {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let std = (1.0 / h as f32).sqrt();
        let std_inter = (1.0 / inter as f32).sqrt();
        Self {
            ln1_w: Tensor::ones(&[h]),
            ln1_b: Tensor::zeros(&[h]),
            wq: Tensor::randn(&[h, h], std, rng),
            bq: Tensor::zeros(&[h]),
            wk: Tensor::randn(&[h, h], std, rng),
            bk: Tensor::zeros(&[h]),
            wv: Tensor::randn(&[h, h], std, rng),
            bv: Tensor::zeros(&[h]),
            wo: Tensor::randn(&[h, h], std, rng),
            bo: Tensor::zeros(&[h]),
            ln2_w: Tensor::ones(&[h]),
            ln2_b: Tensor::zeros(&[h]),
            fc1_w: Tensor::randn(&[inter, h], std, rng),
            fc1_b: Tensor::zeros(&[inter]),
            fc2_w: Tensor::randn(&[h, inter], std_inter, rng),
            fc2_b: Tensor::zeros(&[h]),
        }
    }

    fn forward(&self, x: &Tensor, cfg: &VisionConfig) -> Tensor {
        let n = x.shape[0];
        let h = cfg.hidden_size;
        let heads = cfg.num_heads;
        let hd = h / heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Pre-LN + Non-Causal Multi-Head Self-Attention
        let norm1 = layer_norm(&x.data, n, h, &self.ln1_w.data, &self.ln1_b.data, cfg.layer_norm_eps);
        let q = linear_bias(&norm1, n, h, &self.wq.data, &self.bq.data, h);
        let k = linear_bias(&norm1, n, h, &self.wk.data, &self.bk.data, h);
        let v = linear_bias(&norm1, n, h, &self.wv.data, &self.bv.data, h);

        let mut attn_out = vec![0.0f32; n * h];
        let mut scores = vec![0.0f32; n];
        for head in 0..heads {
            let h_off = head * hd;
            for i in 0..n {
                let q_row = &q[i * h + h_off..i * h + h_off + hd];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n {
                    let k_row = &k[j * h + h_off..j * h + h_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_row[d] * k_row[d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);
                let out_row = &mut attn_out[i * h + h_off..i * h + h_off + hd];
                for j in 0..n {
                    let w = scores[j] * inv_sum;
                    let v_row = &v[j * h + h_off..j * h + h_off + hd];
                    for d in 0..hd {
                        out_row[d] += w * v_row[d];
                    }
                }
            }
        }

        let proj = linear_bias(&attn_out, n, h, &self.wo.data, &self.bo.data, h);
        let mut res1 = vec![0.0f32; n * h];
        for i in 0..res1.len() {
            res1[i] = x.data[i] + proj[i];
        }

        // 2. Pre-LN + GELU MLP
        let norm2 = layer_norm(&res1, n, h, &self.ln2_w.data, &self.ln2_b.data, cfg.layer_norm_eps);
        let mut fc1 = linear_bias(
            &norm2,
            n,
            h,
            &self.fc1_w.data,
            &self.fc1_b.data,
            cfg.intermediate_size,
        );
        for v in &mut fc1 {
            *v = gelu_tanh(*v);
        }
        let fc2 = linear_bias(
            &fc1,
            n,
            cfg.intermediate_size,
            &self.fc2_w.data,
            &self.fc2_b.data,
            h,
        );

        let mut out = vec![0.0f32; n * h];
        for i in 0..out.len() {
            out[i] = res1[i] + fc2[i];
        }
        Tensor {
            data: out,
            shape: vec![n, h],
        }
    }
}

/// 2-layer GELU MLP multimodal projector mapping merged vision embeddings
/// (`[num_visual_tokens, merged_dim]`) into the LLM embedding space (`[num_visual_tokens, lm_hidden_size]`).
#[derive(Clone, Debug)]
pub struct VisionProjector {
    pub in_dim: usize,
    pub out_dim: usize,
    pub eps: f32,
    pub norm_w: Tensor,
    pub norm_b: Tensor,
    pub fc1_w: Tensor,
    pub fc1_b: Tensor,
    pub fc2_w: Tensor,
    pub fc2_b: Tensor,
}

impl VisionProjector {
    /// Initialize a 2-layer multimodal projector with deterministic weights.
    pub fn new(in_dim: usize, out_dim: usize, eps: f32, rng: &mut Rng) -> Self {
        let std_in = (1.0 / in_dim.max(1) as f32).sqrt();
        let std_out = (1.0 / out_dim.max(1) as f32).sqrt();
        Self {
            in_dim,
            out_dim,
            eps,
            norm_w: Tensor::ones(&[in_dim]),
            norm_b: Tensor::zeros(&[in_dim]),
            fc1_w: Tensor::randn(&[out_dim, in_dim], std_in, rng),
            fc1_b: Tensor::zeros(&[out_dim]),
            fc2_w: Tensor::randn(&[out_dim, out_dim], std_out, rng),
            fc2_b: Tensor::zeros(&[out_dim]),
        }
    }

    /// Project `[num_tokens, in_dim]` -> `[num_tokens, out_dim]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        if x.shape.len() != 2 || x.shape[1] != self.in_dim {
            return Err(format!(
                "VisionProjector: expected shape [N, {}], got {:?}",
                self.in_dim, x.shape
            ));
        }
        let n = x.shape[0];
        let normed = layer_norm(&x.data, n, self.in_dim, &self.norm_w.data, &self.norm_b.data, self.eps);
        let mut h = linear_bias(
            &normed,
            n,
            self.in_dim,
            &self.fc1_w.data,
            &self.fc1_b.data,
            self.out_dim,
        );
        for v in &mut h {
            *v = gelu_tanh(*v);
        }
        let out = linear_bias(
            &h,
            n,
            self.out_dim,
            &self.fc2_w.data,
            &self.fc2_b.data,
            self.out_dim,
        );
        Ok(Tensor {
            data: out,
            shape: vec![n, self.out_dim],
        })
    }
}

/// Complete ViT / SigLIP vision encoder with patch embedding, positional embeddings,
/// Transformer encoder stack, spatial patch merger, and LLM multimodal projector.
#[derive(Clone, Debug)]
pub struct VisionEncoder {
    /// Vision architecture configuration.
    pub config: VisionConfig,
    /// Patch projection weight `[hidden_size, 3 * patch_size * patch_size]`.
    pub patch_embed_w: Tensor,
    /// Patch projection bias `[hidden_size]`.
    pub patch_embed_b: Tensor,
    /// Learned positional embeddings `[num_patches, hidden_size]`.
    pub pos_embed: Tensor,
    /// Transformer encoder layers.
    pub layers: Vec<VisionBlock>,
    /// Final encoder LayerNorm scale `[hidden_size]`.
    pub post_ln_w: Tensor,
    /// Final encoder LayerNorm bias `[hidden_size]`.
    pub post_ln_b: Tensor,
    /// Multimodal projector into `lm_hidden_size`.
    pub projector: VisionProjector,
}

impl VisionEncoder {
    /// Construct a new `VisionEncoder` with deterministic pseudo-random initialization.
    pub fn new(config: VisionConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(seed);
        let patch_dim = 3 * config.patch_size * config.patch_size;
        let h = config.hidden_size;
        let num_patches = config.num_patches();
        let m = config.spatial_merge_size;

        let patch_embed_w = Tensor::randn(&[h, patch_dim], (1.0 / patch_dim as f32).sqrt(), &mut rng);
        let patch_embed_b = Tensor::zeros(&[h]);
        let pos_embed = Tensor::randn(&[num_patches, h], 0.02, &mut rng);

        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(VisionBlock::new(&config, &mut rng));
        }

        let post_ln_w = Tensor::ones(&[h]);
        let post_ln_b = Tensor::zeros(&[h]);
        let merged_dim = h * m * m;
        let projector = VisionProjector::new(
            merged_dim,
            config.lm_hidden_size,
            config.layer_norm_eps,
            &mut rng,
        );

        Ok(Self {
            config,
            patch_embed_w,
            patch_embed_b,
            pos_embed,
            layers,
            post_ln_w,
            post_ln_b,
            projector,
        })
    }

    /// Extract non-overlapping `patch_size × patch_size` RGB patches from a `[3, H, W]` tensor
    /// into `[num_patches, 3 * patch_size * patch_size]`.
    pub fn patchify(&self, img_tensor: &Tensor) -> Result<Tensor, String> {
        if img_tensor.shape.len() != 3 || img_tensor.shape[0] != 3 {
            return Err(format!(
                "patchify: expected [3, H, W] tensor, got {:?}",
                img_tensor.shape
            ));
        }
        let h_img = img_tensor.shape[1];
        let w_img = img_tensor.shape[2];
        let p = self.config.patch_size;
        let grid = self.config.grid_size();
        let req = grid * p;
        if h_img < req || w_img < req {
            return Err(format!(
                "patchify: tensor spatial size {h_img}x{w_img} smaller than required {req}x{req}"
            ));
        }
        let patch_dim = 3 * p * p;
        let num_patches = grid * grid;
        let mut out = vec![0.0f32; num_patches * patch_dim];
        let hw = h_img * w_img;

        for py in 0..grid {
            for px in 0..grid {
                let patch_idx = py * grid + px;
                let dst = &mut out[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                let mut k = 0;
                for c in 0..3 {
                    let c_off = c * hw;
                    for dy in 0..p {
                        let y = py * p + dy;
                        let row_off = c_off + y * w_img + px * p;
                        for dx in 0..p {
                            dst[k] = img_tensor.data[row_off + dx];
                            k += 1;
                        }
                    }
                }
            }
        }
        Ok(Tensor {
            data: out,
            shape: vec![num_patches, patch_dim],
        })
    }

    /// Merge `spatial_merge_size × spatial_merge_size` adjacent patch embeddings
    /// from `[grid * grid, hidden_size]` into `[num_visual_tokens, hidden_size * m * m]`.
    pub fn spatial_merge(&self, x: &Tensor) -> Result<Tensor, String> {
        let grid = self.config.grid_size();
        let num_patches = grid * grid;
        let h = self.config.hidden_size;
        let m = self.config.spatial_merge_size;
        if x.shape != [num_patches, h] {
            return Err(format!(
                "spatial_merge: expected [{num_patches}, {h}], got {:?}",
                x.shape
            ));
        }
        if m == 1 {
            return Ok(x.clone());
        }
        let mg = grid / m;
        let out_tokens = mg * mg;
        let out_dim = h * m * m;
        let mut out = vec![0.0f32; out_tokens * out_dim];

        for gy in 0..mg {
            for gx in 0..mg {
                let dst_tok = gy * mg + gx;
                let dst_base = dst_tok * out_dim;
                let mut sub = 0;
                for dy in 0..m {
                    for dx in 0..m {
                        let src_tok = (gy * m + dy) * grid + (gx * m + dx);
                        let src_slice = &x.data[src_tok * h..(src_tok + 1) * h];
                        let dst_off = dst_base + sub * h;
                        out[dst_off..dst_off + h].copy_from_slice(src_slice);
                        sub += 1;
                    }
                }
            }
        }
        Ok(Tensor {
            data: out,
            shape: vec![out_tokens, out_dim],
        })
    }

    /// Encode a pre-resized & normalized `[3, H, W]` FP32 image tensor into LLM-space
    /// visual token embeddings `[num_visual_tokens, lm_hidden_size]`.
    pub fn encode_tensor(&self, img_tensor: &Tensor) -> Result<Tensor, String> {
        let patches = self.patchify(img_tensor)?;
        let n = patches.shape[0];
        let patch_dim = patches.shape[1];
        let h = self.config.hidden_size;

        // Linear patch embedding + learned positional embeddings
        let mut hidden_data = linear_bias(
            &patches.data,
            n,
            patch_dim,
            &self.patch_embed_w.data,
            &self.patch_embed_b.data,
            h,
        );
        for i in 0..hidden_data.len() {
            hidden_data[i] += self.pos_embed.data[i];
        }
        let mut hidden = Tensor {
            data: hidden_data,
            shape: vec![n, h],
        };

        // ViT / SigLIP Transformer encoder stack
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &self.config);
        }

        // Post-encoder LayerNorm
        let post = layer_norm(
            &hidden.data,
            n,
            h,
            &self.post_ln_w.data,
            &self.post_ln_b.data,
            self.config.layer_norm_eps,
        );
        let post_tensor = Tensor {
            data: post,
            shape: vec![n, h],
        };

        // Spatial patch merger + 2-layer multimodal projector
        let merged = self.spatial_merge(&post_tensor)?;
        self.projector.forward(&merged)
    }

    /// Resize `img` to `config.image_size`, apply SigLIP normalization, and encode into
    /// `[num_visual_tokens, lm_hidden_size]`.
    pub fn encode_image(&self, img: &RgbImage) -> Result<Tensor, String> {
        let resized = img.resize_bilinear(self.config.image_size, self.config.image_size)?;
        let tensor = resized.to_siglip_tensor();
        self.encode_tensor(&tensor)
    }

    /// Decode raw PNG/BMP/PPM bytes and encode into `[num_visual_tokens, lm_hidden_size]`.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<Tensor, String> {
        let img = RgbImage::decode(bytes)?;
        self.encode_image(&img)
    }

    /// Decode a `data:image/...;base64,...` URI and encode into `[num_visual_tokens, lm_hidden_size]`.
    pub fn encode_data_uri(&self, uri: &str) -> Result<Tensor, String> {
        let img = RgbImage::decode_data_uri(uri)?;
        self.encode_image(&img)
    }

    /// Save all `VisionEncoder` and `VisionProjector` weights to a `.safetensors` file in FP32
    /// using canonical `visual.*` / `visual.merger.*` HuggingFace naming.
    pub fn save_safetensors(&self, path: &Path) -> Result<(), String> {
        self.save_safetensors_dtype(path, false)
    }

    /// Save all `VisionEncoder` and `VisionProjector` weights to a `.safetensors` file in FP32
    /// (`use_bf16 = false`) or BF16 (`use_bf16 = true`).
    pub fn save_safetensors_dtype(&self, path: &Path, use_bf16: bool) -> Result<(), String> {
        let mut entries: Vec<(String, &Tensor)> = Vec::new();
        entries.push(("visual.patch_embed.proj.weight".into(), &self.patch_embed_w));
        entries.push(("visual.patch_embed.proj.bias".into(), &self.patch_embed_b));
        entries.push(("visual.pos_embed".into(), &self.pos_embed));
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("visual.blocks.{i}");
            entries.push((format!("{p}.norm1.weight"), &l.ln1_w));
            entries.push((format!("{p}.norm1.bias"), &l.ln1_b));
            entries.push((format!("{p}.attn.q_proj.weight"), &l.wq));
            entries.push((format!("{p}.attn.q_proj.bias"), &l.bq));
            entries.push((format!("{p}.attn.k_proj.weight"), &l.wk));
            entries.push((format!("{p}.attn.k_proj.bias"), &l.bk));
            entries.push((format!("{p}.attn.v_proj.weight"), &l.wv));
            entries.push((format!("{p}.attn.v_proj.bias"), &l.bv));
            entries.push((format!("{p}.attn.proj.weight"), &l.wo));
            entries.push((format!("{p}.attn.proj.bias"), &l.bo));
            entries.push((format!("{p}.norm2.weight"), &l.ln2_w));
            entries.push((format!("{p}.norm2.bias"), &l.ln2_b));
            entries.push((format!("{p}.mlp.fc1.weight"), &l.fc1_w));
            entries.push((format!("{p}.mlp.fc1.bias"), &l.fc1_b));
            entries.push((format!("{p}.mlp.fc2.weight"), &l.fc2_w));
            entries.push((format!("{p}.mlp.fc2.bias"), &l.fc2_b));
        }
        entries.push(("visual.post_layernorm.weight".into(), &self.post_ln_w));
        entries.push(("visual.post_layernorm.bias".into(), &self.post_ln_b));
        entries.push(("visual.merger.ln_q.weight".into(), &self.projector.norm_w));
        entries.push(("visual.merger.ln_q.bias".into(), &self.projector.norm_b));
        entries.push(("visual.merger.mlp.0.weight".into(), &self.projector.fc1_w));
        entries.push(("visual.merger.mlp.0.bias".into(), &self.projector.fc1_b));
        entries.push(("visual.merger.mlp.2.weight".into(), &self.projector.fc2_w));
        entries.push(("visual.merger.mlp.2.bias".into(), &self.projector.fc2_b));

        let elem_bytes = if use_bf16 { 2usize } else { 4usize };
        let dtype_str = if use_bf16 { "BF16" } else { "F32" };
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        let mut offset = 0usize;
        for (name, t) in &entries {
            let len_bytes = t.data.len() * elem_bytes;
            let shape_str = t
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                ",\"{name}\":{{\"dtype\":\"{dtype_str}\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{}]}}",
                offset + len_bytes
            ));
            offset += len_bytes;
        }
        header.push('}');
        while header.len() % 8 != 0 {
            header.push(' ');
        }

        let file = File::create(path).map_err(|e| format!("vision save_safetensors: {e}"))?;
        let mut w = BufWriter::new(file);
        w.write_all(&(header.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        for (_, t) in &entries {
            if use_bf16 {
                let mut buf = Vec::with_capacity(t.data.len() * 2);
                for &v in &t.data {
                    let bits = v.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let bf16 = (bits.wrapping_add(0x7fffu32.wrapping_add(lsb)) >> 16) as u16;
                    buf.extend_from_slice(&bf16.to_le_bytes());
                }
                w.write_all(&buf).map_err(|e| e.to_string())?;
            } else {
                let mut buf = Vec::with_capacity(t.data.len() * 4);
                for &v in &t.data {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&buf).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load `VisionEncoder` weights from a `.safetensors` file (`F32`, `F16`, or `BF16`).
    ///
    /// Accepts Helium canonical names (`visual.*`, `visual.merger.*`) as well as HuggingFace
    /// Qwen2.5-VL / SigLIP / LLaVA naming conventions (`vision_tower.*`, `vision_model.*`,
    /// `merger.*`, `mm_projector.*`, fused `attn.qkv`, and 4D Conv2d `patch_embedding`).
    pub fn load_safetensors(path: &Path, cfg: VisionConfig) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("vision load_safetensors: failed to open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            return Err(format!("vision safetensors: invalid header length {header_len}"));
        }
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
        let hdr_str = String::from_utf8(hdr_bytes).map_err(|e| e.to_string())?;
        let root = parse_json(&hdr_str)?;
        let obj = root
            .as_obj()
            .ok_or_else(|| "vision safetensors: header is not a JSON object".to_string())?;

        #[derive(Clone)]
        struct StMeta {
            dtype: String,
            numel: usize,
            start: usize,
            end: usize,
        }
        let mut metas: HashMap<String, StMeta> = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("vision safetensors: missing dtype for {name}"))?
                .to_string();
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(JsonValue::as_arr)
                .ok_or_else(|| format!("vision safetensors: missing shape for {name}"))?
                .iter()
                .filter_map(JsonValue::as_usize)
                .collect();
            let offsets = val
                .get("data_offsets")
                .and_then(JsonValue::as_arr)
                .ok_or_else(|| format!("vision safetensors: missing data_offsets for {name}"))?;
            let start = offsets.first().and_then(JsonValue::as_usize).unwrap_or(0);
            let end = offsets.get(1).and_then(JsonValue::as_usize).unwrap_or(0);
            if end < start {
                return Err(format!("vision safetensors: corrupt offsets for {name}"));
            }
            metas.insert(
                name.clone(),
                StMeta {
                    dtype,
                    numel: shape.iter().product(),
                    start,
                    end,
                },
            );
        }
        let data_base = 8 + header_len as u64;

        let read_key = |key: &str| -> Result<Option<Vec<f32>>, String> {
            let Some(meta) = metas.get(key) else {
                return Ok(None);
            };
            let byte_len = meta.end - meta.start;
            file.seek(SeekFrom::Start(data_base + meta.start as u64))
                .map_err(|e| e.to_string())?;
            let mut raw = vec![0u8; byte_len];
            file.read_exact(&mut raw).map_err(|e| e.to_string())?;
            match meta.dtype.as_str() {
                "F32" => {
                    if byte_len != meta.numel * 4 {
                        return Err(format!("vision safetensors: F32 size mismatch for {key}"));
                    }
                    let out: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    Ok(Some(out))
                }
                "BF16" => {
                    if byte_len != meta.numel * 2 {
                        return Err(format!("vision safetensors: BF16 size mismatch for {key}"));
                    }
                    let u16_buf: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let mut out = vec![0.0f32; meta.numel];
                    helium_kernels::bf16_to_f32(&u16_buf, &mut out);
                    Ok(Some(out))
                }
                "F16" => {
                    if byte_len != meta.numel * 2 {
                        return Err(format!("vision safetensors: F16 size mismatch for {key}"));
                    }
                    let u16_buf: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let mut out = vec![0.0f32; meta.numel];
                    helium_kernels::f16_to_f32(&u16_buf, &mut out);
                    Ok(Some(out))
                }
                other => Err(format!("vision safetensors: unsupported dtype '{other}' for {key}")),
            }
        };

        Self::load_from_reader(cfg, read_key)
    }

    /// Load vision weights from a HuggingFace checkpoint directory (supports single `model.safetensors`,
    /// sharded `model.safetensors.index.json`, and automatic `vision_config` parsing from `config.json`).
    pub fn load_hf_dir(dir: &Path, lm_hidden_size: usize) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg = if cfg_path.is_file() {
            VisionConfig::from_hf_config_json(&cfg_path, lm_hidden_size)?
        } else {
            VisionConfig::gemma4_siglip(lm_hidden_size)
        };
        let single = dir.join("model.safetensors");
        if single.is_file() {
            return Self::load_safetensors(&single, cfg);
        }
        let idx_path = dir.join("model.safetensors.index.json");
        if !idx_path.is_file() {
            return Err(format!("vision load_hf_dir: neither model.safetensors nor model.safetensors.index.json found in {}", dir.display()));
        }
        let idx_txt = std::fs::read_to_string(&idx_path)
            .map_err(|e| format!("vision load_hf_dir: read {}: {e}", idx_path.display()))?;
        let idx_root = parse_json(&idx_txt)?;
        let wm = idx_root
            .get("weight_map")
            .and_then(JsonValue::as_obj)
            .ok_or_else(|| "vision load_hf_dir: missing weight_map in model.safetensors.index.json".to_string())?;
        let mut shard_for_key: HashMap<String, String> = HashMap::new();
        for (k, v) in wm {
            if let Some(s) = v.as_str() {
                shard_for_key.insert(k.clone(), s.to_string());
            }
        }
        #[derive(Clone)]
        struct ShardEntry {
            dtype: String,
            numel: usize,
            start: usize,
            end: usize,
        }
        struct OpenShard {
            file: File,
            data_base: u64,
            metas: HashMap<String, ShardEntry>,
        }
        let mut open_shards: HashMap<String, OpenShard> = HashMap::new();
        let read_key = |key: &str| -> Result<Option<Vec<f32>>, String> {
            let Some(shard_name) = shard_for_key.get(key) else {
                return Ok(None);
            };
            if !open_shards.contains_key(shard_name) {
                let spath = dir.join(shard_name);
                let mut file = File::open(&spath)
                    .map_err(|e| format!("vision load_hf_dir: open {}: {e}", spath.display()))?;
                let mut len_buf = [0u8; 8];
                file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
                let header_len = u64::from_le_bytes(len_buf) as usize;
                let mut hdr_bytes = vec![0u8; header_len];
                file.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
                let hdr_str = String::from_utf8(hdr_bytes).map_err(|e| e.to_string())?;
                let root = parse_json(&hdr_str)?;
                let obj = root.as_obj().ok_or("vision safetensors shard header not an object")?;
                let mut metas = HashMap::new();
                for (name, val) in obj {
                    if name == "__metadata__" { continue; }
                    let dtype = val.get("dtype").and_then(JsonValue::as_str).unwrap_or("F32").to_string();
                    let shape: Vec<usize> = val.get("shape").and_then(JsonValue::as_arr)
                        .map(|a| a.iter().filter_map(JsonValue::as_usize).collect())
                        .unwrap_or_default();
                    let offsets = val.get("data_offsets").and_then(JsonValue::as_arr);
                    let start = offsets.and_then(|o| o.first()).and_then(JsonValue::as_usize).unwrap_or(0);
                    let end = offsets.and_then(|o| o.get(1)).and_then(JsonValue::as_usize).unwrap_or(0);
                    metas.insert(name.clone(), ShardEntry { dtype, numel: shape.iter().product(), start, end });
                }
                open_shards.insert(shard_name.clone(), OpenShard { file, data_base: 8 + header_len as u64, metas });
            }
            let sh = open_shards.get_mut(shard_name).unwrap();
            let Some(meta) = sh.metas.get(key) else { return Ok(None); };
            let byte_len = meta.end - meta.start;
            sh.file.seek(SeekFrom::Start(sh.data_base + meta.start as u64)).map_err(|e| e.to_string())?;
            let mut raw = vec![0u8; byte_len];
            sh.file.read_exact(&mut raw).map_err(|e| e.to_string())?;
            match meta.dtype.as_str() {
                "F32" => Ok(Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())),
                "BF16" => {
                    let u16_buf: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let mut out = vec![0.0f32; meta.numel];
                    helium_kernels::bf16_to_f32(&u16_buf, &mut out);
                    Ok(Some(out))
                }
                "F16" => {
                    let u16_buf: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let mut out = vec![0.0f32; meta.numel];
                    helium_kernels::f16_to_f32(&u16_buf, &mut out);
                    Ok(Some(out))
                }
                other => Err(format!("vision load_hf_dir: unsupported dtype '{other}' for {key}")),
            }
        };
        Self::load_from_reader(cfg, read_key)
    }

    fn load_from_reader<F>(cfg: VisionConfig, mut read_key: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Result<Option<Vec<f32>>, String>,
    {

        let vision_prefixes = [
            "visual.",
            "vision_tower.vision_model.",
            "vision_tower.",
            "vision_model.",
            "model.visual.",
            "",
        ];
        let mut fetch_prefixed = |prefixes: &[&str], suffixes: &[&str]| -> Result<Option<Vec<f32>>, String> {
            for &pre in prefixes {
                for &suf in suffixes {
                    let key = format!("{pre}{suf}");
                    if let Some(data) = read_key(&key)? {
                        return Ok(Some(data));
                    }
                }
            }
            Ok(None)
        };

        let copy_checked = |dst: &mut Tensor, src: Vec<f32>, label: &str| -> Result<(), String> {
            if src.len() != dst.data.len() {
                return Err(format!(
                    "vision safetensors: tensor '{label}' length {} != expected {} (shape {:?})",
                    src.len(),
                    dst.data.len(),
                    dst.shape
                ));
            }
            dst.data = src;
            Ok(())
        };

        let mut enc = Self::new(cfg.clone(), 0)?;

        if let Some(d) = fetch_prefixed(
            &vision_prefixes,
            &["patch_embed.proj.weight", "embeddings.patch_embedding.weight"],
        )? {
            copy_checked(&mut enc.patch_embed_w, d, "patch_embed_w")?;
        }
        if let Some(d) = fetch_prefixed(
            &vision_prefixes,
            &["patch_embed.proj.bias", "embeddings.patch_embedding.bias"],
        )? {
            copy_checked(&mut enc.patch_embed_b, d, "patch_embed_b")?;
        }
        if let Some(d) = fetch_prefixed(
            &vision_prefixes,
            &["pos_embed", "pos_embed.weight", "embeddings.position_embedding.weight"],
        )? {
            copy_checked(&mut enc.pos_embed, d, "pos_embed")?;
        }

        let h = cfg.hidden_size;
        for (i, layer) in enc.layers.iter_mut().enumerate() {
            let block_prefixes_owned: Vec<String> = vision_prefixes
                .iter()
                .flat_map(|pre| {
                    [
                        format!("{pre}blocks.{i}."),
                        format!("{pre}encoder.layers.{i}."),
                        format!("{pre}layers.{i}."),
                    ]
                })
                .collect();
            let bp: Vec<&str> = block_prefixes_owned.iter().map(String::as_str).collect();

            if let Some(d) = fetch_prefixed(&bp, &["norm1.weight", "layer_norm1.weight"])? {
                copy_checked(&mut layer.ln1_w, d, "ln1_w")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["norm1.bias", "layer_norm1.bias"])? {
                copy_checked(&mut layer.ln1_b, d, "ln1_b")?;
            }

            // Support fused Qwen2.5-VL attn.qkv.{weight,bias} OR split q/k/v projections
            if let Some(qkv_w) = fetch_prefixed(&bp, &["attn.qkv.weight", "self_attn.qkv.weight"])? {
                if qkv_w.len() != 3 * h * h {
                    return Err(format!(
                        "vision safetensors: fused qkv.weight len {} != {}",
                        qkv_w.len(),
                        3 * h * h
                    ));
                }
                layer.wq.data.copy_from_slice(&qkv_w[0..h * h]);
                layer.wk.data.copy_from_slice(&qkv_w[h * h..2 * h * h]);
                layer.wv.data.copy_from_slice(&qkv_w[2 * h * h..3 * h * h]);
            } else {
                if let Some(d) = fetch_prefixed(&bp, &["attn.q_proj.weight", "self_attn.q_proj.weight"])? {
                    copy_checked(&mut layer.wq, d, "wq")?;
                }
                if let Some(d) = fetch_prefixed(&bp, &["attn.k_proj.weight", "self_attn.k_proj.weight"])? {
                    copy_checked(&mut layer.wk, d, "wk")?;
                }
                if let Some(d) = fetch_prefixed(&bp, &["attn.v_proj.weight", "self_attn.v_proj.weight"])? {
                    copy_checked(&mut layer.wv, d, "wv")?;
                }
            }
            if let Some(qkv_b) = fetch_prefixed(&bp, &["attn.qkv.bias", "self_attn.qkv.bias"])? {
                if qkv_b.len() != 3 * h {
                    return Err(format!(
                        "vision safetensors: fused qkv.bias len {} != {}",
                        qkv_b.len(),
                        3 * h
                    ));
                }
                layer.bq.data.copy_from_slice(&qkv_b[0..h]);
                layer.bk.data.copy_from_slice(&qkv_b[h..2 * h]);
                layer.bv.data.copy_from_slice(&qkv_b[2 * h..3 * h]);
            } else {
                if let Some(d) = fetch_prefixed(&bp, &["attn.q_proj.bias", "self_attn.q_proj.bias"])? {
                    copy_checked(&mut layer.bq, d, "bq")?;
                }
                if let Some(d) = fetch_prefixed(&bp, &["attn.k_proj.bias", "self_attn.k_proj.bias"])? {
                    copy_checked(&mut layer.bk, d, "bk")?;
                }
                if let Some(d) = fetch_prefixed(&bp, &["attn.v_proj.bias", "self_attn.v_proj.bias"])? {
                    copy_checked(&mut layer.bv, d, "bv")?;
                }
            }

            if let Some(d) = fetch_prefixed(
                &bp,
                &["attn.proj.weight", "self_attn.out_proj.weight", "attn.o_proj.weight"],
            )? {
                copy_checked(&mut layer.wo, d, "wo")?;
            }
            if let Some(d) = fetch_prefixed(
                &bp,
                &["attn.proj.bias", "self_attn.out_proj.bias", "attn.o_proj.bias"],
            )? {
                copy_checked(&mut layer.bo, d, "bo")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["norm2.weight", "layer_norm2.weight"])? {
                copy_checked(&mut layer.ln2_w, d, "ln2_w")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["norm2.bias", "layer_norm2.bias"])? {
                copy_checked(&mut layer.ln2_b, d, "ln2_b")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["mlp.fc1.weight", "mlp.linear_fc1.weight"])? {
                copy_checked(&mut layer.fc1_w, d, "fc1_w")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["mlp.fc1.bias", "mlp.linear_fc1.bias"])? {
                copy_checked(&mut layer.fc1_b, d, "fc1_b")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["mlp.fc2.weight", "mlp.linear_fc2.weight"])? {
                copy_checked(&mut layer.fc2_w, d, "fc2_w")?;
            }
            if let Some(d) = fetch_prefixed(&bp, &["mlp.fc2.bias", "mlp.linear_fc2.bias"])? {
                copy_checked(&mut layer.fc2_b, d, "fc2_b")?;
            }
        }

        if let Some(d) = fetch_prefixed(
            &vision_prefixes,
            &["post_layernorm.weight", "post_ln.weight", "ln_post.weight"],
        )? {
            copy_checked(&mut enc.post_ln_w, d, "post_ln_w")?;
        }
        if let Some(d) = fetch_prefixed(
            &vision_prefixes,
            &["post_layernorm.bias", "post_ln.bias", "ln_post.bias"],
        )? {
            copy_checked(&mut enc.post_ln_b, d, "post_ln_b")?;
        }

        let proj_prefixes = [
            "visual.merger.",
            "merger.",
            "mm_projector.",
            "multi_modal_projector.",
            "visual.projector.",
            "model.mm_projector.",
        ];
        if let Some(d) = fetch_prefixed(&proj_prefixes, &["ln_q.weight", "norm.weight"])? {
            copy_checked(&mut enc.projector.norm_w, d, "projector.norm_w")?;
        }
        if let Some(d) = fetch_prefixed(&proj_prefixes, &["ln_q.bias", "norm.bias"])? {
            copy_checked(&mut enc.projector.norm_b, d, "projector.norm_b")?;
        }
        if let Some(d) = fetch_prefixed(
            &proj_prefixes,
            &["mlp.0.weight", "fc1.weight", "linear_1.weight", "0.weight"],
        )? {
            copy_checked(&mut enc.projector.fc1_w, d, "projector.fc1_w")?;
        }
        if let Some(d) = fetch_prefixed(
            &proj_prefixes,
            &["mlp.0.bias", "fc1.bias", "linear_1.bias", "0.bias"],
        )? {
            copy_checked(&mut enc.projector.fc1_b, d, "projector.fc1_b")?;
        }
        if let Some(d) = fetch_prefixed(
            &proj_prefixes,
            &["mlp.2.weight", "fc2.weight", "linear_2.weight", "2.weight"],
        )? {
            copy_checked(&mut enc.projector.fc2_w, d, "projector.fc2_w")?;
        }
        if let Some(d) = fetch_prefixed(
            &proj_prefixes,
            &["mlp.2.bias", "fc2.bias", "linear_2.bias", "2.bias"],
        )? {
            copy_checked(&mut enc.projector.fc2_b, d, "projector.fc2_b")?;
        }

        Ok(enc)
    }
}

// ============================================================================
// Internal Math Helpers
// ============================================================================

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

fn layer_norm(x: &[f32], rows: usize, dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    let inv_d = 1.0 / dim as f32;
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in row {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_d + eps).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] = (row[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
    out
}

fn linear_bias(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    bias: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    helium_kernels::sgemm(false, true, rows, out_dim, in_dim, 1.0, x, w, 0.0, &mut out);
    for r in 0..rows {
        let dst = &mut out[r * out_dim..(r + 1) * out_dim];
        for j in 0..out_dim {
            dst[j] += bias[j];
        }
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Compute CRC-32 (ISO 3309 / PNG) for building valid PNG test fixtures.
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xedb8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    /// Compute Adler-32 checksum for building valid zlib streams in tests.
    fn adler32(bytes: &[u8]) -> u32 {
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in bytes {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(payload);
        let mut crc_in = Vec::with_capacity(4 + payload.len());
        crc_in.extend_from_slice(chunk_type);
        crc_in.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
        out
    }

    /// Build a valid PNG with custom per-row filter types and a zlib-stored DEFLATE stream.
    fn build_png_with_filters(img: &RgbImage, row_filters: &[u8], use_fixed_huffman: bool) -> Vec<u8> {
        assert_eq!(row_filters.len(), img.height);
        let bpp = 3usize;
        let row_bytes = img.width * bpp;
        let mut raw = Vec::with_capacity(img.height * (row_bytes + 1));
        let zero_row = vec![0u8; row_bytes];

        for y in 0..img.height {
            let f = row_filters[y];
            raw.push(f);
            let cur = &img.data[y * row_bytes..(y + 1) * row_bytes];
            let prev = if y == 0 {
                &zero_row[..]
            } else {
                &img.data[(y - 1) * row_bytes..y * row_bytes]
            };
            for i in 0..row_bytes {
                let a = if i >= bpp { cur[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                let filt = match f {
                    0 => cur[i],
                    1 => cur[i].wrapping_sub(a),
                    2 => cur[i].wrapping_sub(b),
                    3 => cur[i].wrapping_sub((((a as u16) + (b as u16)) >> 1) as u8),
                    4 => cur[i].wrapping_sub(paeth_predictor(a, b, c)),
                    _ => unreachable!(),
                };
                raw.push(filt);
            }
        }

        let mut zlib = Vec::new();
        zlib.push(0x78); // CMF: deflate, 32K window
        zlib.push(0x01); // FLG: check bits valid (0x7801 % 31 == 0)
        if !use_fixed_huffman {
            // Single final stored block (BTYPE=00)
            zlib.push(0x01); // BFINAL=1, BTYPE=00
            let len = raw.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw);
        } else {
            // Encode using Fixed Huffman literals (BTYPE=01) + EOB (256)
            let mut bits = Vec::<u8>::new();
            let push_lsb = |bits: &mut Vec<u8>, val: u32, n: u32| {
                for k in 0..n {
                    bits.push(((val >> k) & 1) as u8);
                }
            };
            let push_msb = |bits: &mut Vec<u8>, val: u32, n: u32| {
                for k in (0..n).rev() {
                    bits.push(((val >> k) & 1) as u8);
                }
            };
            push_lsb(&mut bits, 1, 1); // BFINAL=1
            push_lsb(&mut bits, 1, 2); // BTYPE=01 (Fixed Huffman)
            for &byte in &raw {
                if byte <= 143 {
                    // 0..=143 -> 8-bit code 00110000 + byte
                    push_msb(&mut bits, 0x30 + byte as u32, 8);
                } else {
                    // 144..=255 -> 9-bit code 110010000 + (byte - 144)
                    push_msb(&mut bits, 0x190 + (byte as u32 - 144), 9);
                }
            }
            // EOB symbol 256 -> 7-bit code 0000000
            push_msb(&mut bits, 0, 7);
            for chunk in bits.chunks(8) {
                let mut byte = 0u8;
                for (i, &bit) in chunk.iter().enumerate() {
                    byte |= bit << i;
                }
                zlib.push(byte);
            }
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // color type RGB
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(0); // interlace

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn test_base64_roundtrip_and_data_uri() {
        for msg in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
            b"\x00\x01\x02\xfe\xffhelium-vision!",
        ] {
            let enc = encode_base64(msg);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, msg);
        }
        // Whitespace and unpadded URL-safe variants
        assert_eq!(decode_base64("  Zm9v\nYmFy  ").unwrap(), b"foobar");
        assert_eq!(decode_base64("Zm9vYmE").unwrap(), b"fooba");

        let uri = format!("data:image/png;base64,{}", encode_base64(b"hello-img"));
        let parsed = parse_data_uri(&uri).unwrap();
        assert_eq!(parsed.mime, "image/png");
        assert_eq!(parsed.data, b"hello-img");
        assert!(parse_data_uri("https://example.com/a.png").is_err());
    }

    #[test]
    fn test_ppm_bmp_and_png_decoders_exact_pixels() {
        // 5x5 colorful test image exercising every PNG row filter (0..=4)
        let width = 5;
        let height = 5;
        let mut pixels = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 50 + y * 13) & 0xff) as u8);
                pixels.push(((x * 17 + y * 45 + 30) & 0xff) as u8);
                pixels.push(((x * 33 + y * 29 + 120) & 0xff) as u8);
            }
        }
        let img = RgbImage::new(width, height, pixels).unwrap();

        // 1. PPM P6 round-trip
        let ppm_p6 = img.to_ppm();
        assert_eq!(RgbImage::decode(&ppm_p6).unwrap(), img);

        // 2. PPM P3 ASCII with comments
        let mut p3 = format!("P3\n# comment line\n{} {}\n255\n", img.width, img.height);
        for &v in &img.data {
            p3.push_str(&format!("{v} "));
        }
        assert_eq!(RgbImage::decode(p3.as_bytes()).unwrap(), img);

        // 3. 24-bit BMP round-trip (width=5 exercises 4-byte row padding: 15 -> 16 bytes/row)
        let bmp = img.to_bmp();
        assert_eq!(RgbImage::decode(&bmp).unwrap(), img);

        // 4. PNG with zlib stored block + all 5 row filters (None, Sub, Up, Average, Paeth)
        let filters = [0u8, 1, 2, 3, 4];
        let png_stored = build_png_with_filters(&img, &filters, false);
        assert_eq!(RgbImage::decode(&png_stored).unwrap(), img);

        // 5. PNG with RFC 1951 Fixed Huffman DEFLATE + all 5 row filters
        let png_fixed = build_png_with_filters(&img, &filters, true);
        assert_eq!(RgbImage::decode(&png_fixed).unwrap(), img);

        // 6. Real zlib/DEFLATE stream with LZ77 back-reference (Fixed Huffman: "ABCABCABC")
        // Verify inflate_deflate directly on a hand-encoded Fixed-Huffman LZ77 stream:
        // Literals 'A' (65), 'B' (66), 'C' (67), then length=6 (sym 260, 0 extra), dist=3 (sym 2, 0 extra), EOB (256)
        let mut bits = Vec::<u8>::new();
        let push_lsb = |bits: &mut Vec<u8>, val: u32, n: u32| {
            for k in 0..n {
                bits.push(((val >> k) & 1) as u8);
            }
        };
        let push_msb = |bits: &mut Vec<u8>, val: u32, n: u32| {
            for k in (0..n).rev() {
                bits.push(((val >> k) & 1) as u8);
            }
        };
        push_lsb(&mut bits, 1, 1); // BFINAL=1
        push_lsb(&mut bits, 1, 2); // BTYPE=01
        for &ch in b"ABC" {
            push_msb(&mut bits, 0x30 + ch as u32, 8);
        }
        // Length 6 = sym 260 -> 7-bit code (260 - 256 = 4)
        push_msb(&mut bits, 4, 7);
        // Distance 3 = sym 2 -> 5-bit code 2
        push_msb(&mut bits, 2, 5);
        // EOB = sym 256 -> 7-bit code 0
        push_msb(&mut bits, 0, 7);
        let mut deflate_bytes = Vec::new();
        for chunk in bits.chunks(8) {
            let mut byte = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                byte |= bit << i;
            }
            deflate_bytes.push(byte);
        }
        assert_eq!(inflate_deflate(&deflate_bytes).unwrap(), b"ABCABCABC");

        // 7. Data URI decode round-trip
        let data_uri = format!("data:image/png;base64,{}", encode_base64(&png_fixed));
        assert_eq!(RgbImage::decode_data_uri(&data_uri).unwrap(), img);
    }

    #[test]
    fn test_resize_normalize_and_vision_encoder_spatial_merge() {
        // 4x4 gradient image resized to 32x32
        let mut data = Vec::with_capacity(4 * 4 * 3);
        for y in 0..4 {
            for x in 0..4 {
                data.push((x * 85) as u8);
                data.push((y * 85) as u8);
                data.push(((x + y) * 40) as u8);
            }
        }
        let img = RgbImage::new(4, 4, data).unwrap();
        let resized = img.resize_bilinear(32, 32).unwrap();
        assert_eq!((resized.width, resized.height), (32, 32));

        let norm = resized.to_siglip_tensor();
        assert_eq!(norm.shape, vec![3, 32, 32]);
        assert!(norm.data.iter().all(|&v| v.is_finite() && (-1.001..=1.001).contains(&v)));

        // Preset checks
        let siglip = VisionConfig::siglip_so400m_384();
        assert_eq!(siglip.grid_size(), 27);
        assert_eq!(siglip.num_patches(), 729);
        assert_eq!(siglip.num_visual_tokens(), 729);
        assert!(siglip.validate().is_ok());

        let qwen_vl = VisionConfig::qwen2_5_vl_tiny();
        assert_eq!(qwen_vl.grid_size(), 8);
        assert_eq!(qwen_vl.num_patches(), 64);
        assert_eq!(qwen_vl.num_visual_tokens(), 16); // 2x2 spatial merge: 64 / 4 = 16
        assert!(qwen_vl.validate().is_ok());

        // Tiny fixture forward pass (32x32, patch=8 -> 4x4=16 patches -> 2x2 merge -> 4 visual tokens)
        let cfg = VisionConfig::tiny_fixture();
        assert_eq!(cfg.num_patches(), 16);
        assert_eq!(cfg.num_visual_tokens(), 4);
        let encoder = VisionEncoder::new(cfg.clone(), 42).unwrap();
        let emb = encoder.encode_image(&img).unwrap();
        assert_eq!(emb.shape, vec![cfg.num_visual_tokens(), cfg.lm_hidden_size]);
        assert!(emb.data.iter().all(|v| v.is_finite()));
        assert!(
            emb.data.iter().any(|&v| v.abs() > 1e-6),
            "expected non-zero visual token embeddings"
        );

        // Also test spatial_merge_size = 1 (no merge -> 16 visual tokens)
        let mut cfg_nomerge = cfg;
        cfg_nomerge.spatial_merge_size = 1;
        let enc_nomerge = VisionEncoder::new(cfg_nomerge.clone(), 7).unwrap();
        let emb_nomerge = enc_nomerge.encode_image(&img).unwrap();
        assert_eq!(emb_nomerge.shape, vec![16, cfg_nomerge.lm_hidden_size]);
        assert!(emb_nomerge.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_jpeg_encode_decode_roundtrip() {
        // 1. Solid 8x8 block (RGB = [180, 75, 210])
        let solid = RgbImage::new(8, 8, [180u8, 75, 210].repeat(64)).unwrap();
        let jpg_solid = encode_jpeg_minimal(&solid);
        assert_eq!(&jpg_solid[..2], &[0xff, 0xd8]);
        assert_eq!(&jpg_solid[jpg_solid.len() - 2..], &[0xff, 0xd9]);
        let dec_solid = RgbImage::decode(&jpg_solid).unwrap();
        assert_eq!((dec_solid.width, dec_solid.height), (8, 8));
        let max_err_solid = solid
            .data
            .iter()
            .zip(dec_solid.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_err_solid < 4,
            "solid JPEG roundtrip pixel error {max_err_solid} >= 4"
        );

        // 2. Multi-MCU 16x16 smooth RGB gradient
        let mut grad_data = Vec::with_capacity(16 * 16 * 3);
        for y in 0..16 {
            for x in 0..16 {
                grad_data.push((x * 16) as u8);
                grad_data.push((y * 16) as u8);
                grad_data.push(((x + y) * 8) as u8);
            }
        }
        let grad = RgbImage::new(16, 16, grad_data).unwrap();
        let jpg_grad = grad.to_jpeg();
        let dec_grad = RgbImage::decode(&jpg_grad).unwrap();
        assert_eq!((dec_grad.width, dec_grad.height), (16, 16));
        let max_err_grad = grad
            .data
            .iter()
            .zip(dec_grad.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_err_grad < 4,
            "gradient 16x16 JPEG roundtrip pixel error {max_err_grad} >= 4"
        );

        // 3. Non-multiple-of-8 multi-MCU image (13x11) with DRI restart interval = 2
        let mut odd_data = Vec::with_capacity(13 * 11 * 3);
        for y in 0..11 {
            for x in 0..13 {
                odd_data.push((20 + x * 18) as u8);
                odd_data.push((30 + y * 20) as u8);
                odd_data.push((200 - x * 10) as u8);
            }
        }
        let odd = RgbImage::new(13, 11, odd_data).unwrap();
        let jpg_dri = encode_jpeg_with_options(&odd, 1, false, false, 2);
        let dec_dri = decode_jpeg(&jpg_dri).unwrap();
        assert_eq!((dec_dri.width, dec_dri.height), (13, 11));
        let max_err_dri = odd
            .data
            .iter()
            .zip(dec_dri.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_err_dri < 4,
            "DRI 13x11 JPEG roundtrip pixel error {max_err_dri} >= 4"
        );

        // 4. 4:2:0 chroma-subsampled 16x16 solid + grayscale 16x8
        let solid16 = RgbImage::new(16, 16, [90u8, 160, 45].repeat(256)).unwrap();
        let jpg_420 = encode_jpeg_with_options(&solid16, 1, true, false, 0);
        let dec_420 = decode_jpeg(&jpg_420).unwrap();
        let max_err_420 = solid16
            .data
            .iter()
            .zip(dec_420.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_err_420 < 4,
            "4:2:0 JPEG roundtrip pixel error {max_err_420} >= 4"
        );

        let mut gray_data = Vec::with_capacity(16 * 8 * 3);
        for y in 0..8 {
            for x in 0..16 {
                let g = (x * 15 + y * 2) as u8;
                gray_data.extend_from_slice(&[g, g, g]);
            }
        }
        let gray = RgbImage::new(16, 8, gray_data).unwrap();
        let jpg_gray = encode_jpeg_with_options(&gray, 1, false, true, 1);
        let dec_gray = decode_jpeg(&jpg_gray).unwrap();
        let max_err_gray = gray
            .data
            .iter()
            .zip(dec_gray.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_err_gray < 4,
            "grayscale JPEG roundtrip pixel error {max_err_gray} >= 4"
        );

        // 5. Data URI auto-detection with image/jpeg
        let uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpg_grad));
        let dec_uri = RgbImage::decode_data_uri(&uri).unwrap();
        assert_eq!(dec_uri, dec_grad);
    }

    #[test]
    fn test_vision_encoder_safetensors_roundtrip_f32_and_bf16() {
        let cfg = VisionConfig::tiny_fixture();
        let enc = VisionEncoder::new(cfg.clone(), 1337).unwrap();
        let img = RgbImage::new(8, 8, [64u8, 128, 220].repeat(64)).unwrap();
        let ref_emb = enc.encode_image(&img).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "helium_vision_st_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. F32 bit-exact parity (max_diff == 0.0)
        let f32_path = dir.join("vision_f32.safetensors");
        enc.save_safetensors(&f32_path).unwrap();
        let loaded_f32 = VisionEncoder::load_safetensors(&f32_path, cfg.clone()).unwrap();
        let emb_f32 = loaded_f32.encode_image(&img).unwrap();
        let max_diff_f32 = ref_emb
            .data
            .iter()
            .zip(emb_f32.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff_f32, 0.0, "F32 safetensors roundtrip not bit-exact");
        assert_eq!(enc.patch_embed_w.data, loaded_f32.patch_embed_w.data);
        assert_eq!(enc.projector.fc2_w.data, loaded_f32.projector.fc2_w.data);

        // 2. BF16 round-trip (per-weight max_diff < 1e-2, forward output < 5e-2)
        let bf16_path = dir.join("vision_bf16.safetensors");
        enc.save_safetensors_dtype(&bf16_path, true).unwrap();
        let loaded_bf16 = VisionEncoder::load_safetensors(&bf16_path, cfg.clone()).unwrap();
        let max_weight_diff_bf16 = enc
            .patch_embed_w
            .data
            .iter()
            .zip(loaded_bf16.patch_embed_w.data.iter())
            .chain(enc.pos_embed.data.iter().zip(loaded_bf16.pos_embed.data.iter()))
            .chain(enc.projector.fc1_w.data.iter().zip(loaded_bf16.projector.fc1_w.data.iter()))
            .chain(enc.projector.fc2_w.data.iter().zip(loaded_bf16.projector.fc2_w.data.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_weight_diff_bf16 < 1e-2,
            "BF16 safetensors weight roundtrip diverged: max_diff={max_weight_diff_bf16}"
        );
        let emb_bf16 = loaded_bf16.encode_image(&img).unwrap();
        let max_diff_bf16 = ref_emb
            .data
            .iter()
            .zip(emb_bf16.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_bf16 < 5e-2,
            "BF16 safetensors forward roundtrip diverged: max_diff={max_diff_bf16}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
