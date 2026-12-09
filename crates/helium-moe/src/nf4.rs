//! NF4 (4-bit NormalFloat, QLoRA) block quantization on the CPU.
//!
//! **Layout contract (shared with the CUDA kernels — see docs/moe_qlora_design.md):**
//! * A weight is row-major `[out, in]` exactly as stored by HuggingFace; `in % 64 == 0`.
//! * Blocks are 64 consecutive elements along `in` (so block `b` of row `r` is
//!   `w[r, 64*b .. 64*b+64]`, and the flat block index is `(r * in + c) / 64`).
//! * `codes: [out * in / 2] u8`; element `j` (flat row-major index) lives in byte `j / 2`,
//!   in the **low nibble when `j` is even**, high nibble when odd.
//! * `absmax: [out * in / 64] f32` — plain per-block absolute maximum (no double quantization).
//! * Dequantized value = `NF4_CODEBOOK[code] * absmax[block]`.
//! * Quantization (normative, bit-exact with the CUDA side and `crates/helium-kernels/cuda_check/nf4_vectors.txt`):
//!   `absmax = max |w|` over the block (f32); `q = w / absmax` (f32 **division**);
//!   `code = argmin_i |q - NF4_CODEBOOK[i]|` evaluated in f32 with **ties -> lower i**;
//!   an all-zero block has `absmax = 0` and all codes 7.

/// Standard 16-value NF4 codebook from QLoRA / bitsandbytes.
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// NF4 block size along the input dimension.
pub const NF4_BLOCK: usize = 64;

/// Encode a normalized value `q = w / absmax` to its 4-bit NF4 code: f32 argmin of `|q - CB[i]|`,
/// ties -> lower index (strict `<` while scanning upward).
#[inline]
pub fn nf4_encode(q: f32) -> u8 {
    let mut best = 0u8;
    let mut bd = (q - NF4_CODEBOOK[0]).abs();
    for (i, &c) in NF4_CODEBOOK.iter().enumerate().skip(1) {
        let d = (q - c).abs();
        if d < bd {
            bd = d;
            best = i as u8;
        }
    }
    best
}

/// An NF4-quantized `[out, in]` matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Nf4Tensor {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Packed codes, `out*in/2` bytes, low nibble = even element.
    pub codes: Vec<u8>,
    /// Per-64-block absmax, `out*in/64` floats.
    pub absmax: Vec<f32>,
}

impl Nf4Tensor {
    /// Quantize a row-major `[out, in]` f32 matrix. Requires `in % 64 == 0`.
    pub fn quantize(w: &[f32], out_dim: usize, in_dim: usize) -> Result<Self, String> {
        if in_dim % NF4_BLOCK != 0 {
            return Err(format!("NF4 requires in_dim % 64 == 0 (got {in_dim})"));
        }
        if w.len() != out_dim * in_dim {
            return Err(format!("NF4 quantize: len {} != {out_dim}x{in_dim}", w.len()));
        }
        let n = w.len();
        let mut codes = vec![0u8; n / 2];
        let mut absmax = vec![0.0f32; n / NF4_BLOCK];
        quantize_into(w, &mut codes, &mut absmax);
        Ok(Self { out_dim, in_dim, codes, absmax })
    }

    /// Dequantize rows `[r0, r1)` into `out` (row-major, `(r1-r0)*in` floats).
    pub fn dequant_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        let k = self.in_dim;
        assert!(r1 <= self.out_dim && out.len() >= (r1 - r0) * k);
        let start = r0 * k;
        dequant_range(&self.codes, &self.absmax, start, (r1 - r0) * k, out);
    }

    /// Full dequantization to f32 (tests / debugging only).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        self.dequant_rows(0, self.out_dim, &mut out);
        out
    }

    /// Storage bytes (codes + scales).
    pub fn nbytes(&self) -> usize {
        self.codes.len() + self.absmax.len() * 4
    }
}

/// Quantize a flat slice (length multiple of 64) into pre-allocated `codes` / `absmax`.
/// Large tensors are split across threads (results are identical to the serial path).
pub fn quantize_into(w: &[f32], codes: &mut [u8], absmax: &mut [f32]) {
    assert_eq!(w.len() % NF4_BLOCK, 0);
    assert_eq!(codes.len(), w.len() / 2);
    assert_eq!(absmax.len(), w.len() / NF4_BLOCK);
    let nblk = absmax.len();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    if nblk >= 16384 && threads > 1 {
        let per = nblk.div_ceil(threads);
        std::thread::scope(|s| {
            for ((wc, cc), ac) in w.chunks(per * NF4_BLOCK).zip(codes.chunks_mut(per * NF4_BLOCK / 2)).zip(absmax.chunks_mut(per)) {
                s.spawn(move || quantize_serial(wc, cc, ac));
            }
        });
    } else {
        quantize_serial(w, codes, absmax);
    }
}

fn quantize_serial(w: &[f32], codes: &mut [u8], absmax: &mut [f32]) {
    for (b, blk) in w.chunks_exact(NF4_BLOCK).enumerate() {
        let am = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        absmax[b] = am;
        let out = &mut codes[b * NF4_BLOCK / 2..(b + 1) * NF4_BLOCK / 2];
        if am == 0.0 || !am.is_finite() {
            // zero block (non-finite blocks are rejected by the loader before reaching here)
            out.fill(0x77);
            continue;
        }
        for i in 0..NF4_BLOCK / 2 {
            let lo = nf4_encode(blk[2 * i] / am);
            let hi = nf4_encode(blk[2 * i + 1] / am);
            out[i] = lo | (hi << 4);
        }
    }
}

/// Dequantize `len` elements starting at flat element index `start` (both multiples of 2; blocks may be
/// partial at the ends).
pub fn dequant_range(codes: &[u8], absmax: &[f32], start: usize, len: usize, out: &mut [f32]) {
    debug_assert!(start % 2 == 0 && len % 2 == 0);
    for i in (0..len).step_by(2) {
        let j = start + i;
        let byte = codes[j / 2];
        let s = absmax[j / NF4_BLOCK];
        out[i] = NF4_CODEBOOK[(byte & 0x0F) as usize] * s;
        out[i + 1] = NF4_CODEBOOK[(byte >> 4) as usize] * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codebook_encode_rule() {
        assert_eq!(NF4_CODEBOOK[7], 0.0);
        // exact codebook values map to themselves
        for (i, &c) in NF4_CODEBOOK.iter().enumerate() {
            assert_eq!(nf4_encode(c) as usize, i);
        }
        // nearest code away from midpoints, monotone
        for i in 0..15 {
            let m = (NF4_CODEBOOK[i] as f64 + NF4_CODEBOOK[i + 1] as f64) / 2.0;
            assert_eq!(nf4_encode((m - 1e-6) as f32) as usize, i);
            assert_eq!(nf4_encode((m + 1e-6) as f32) as usize, i + 1);
        }
        // an exact f32 tie (q = CB[8]/2: |q-0| == |q-CB[8]| exactly) goes to the lower code
        let q = NF4_CODEBOOK[8] / 2.0;
        assert_eq!((q - NF4_CODEBOOK[7]).abs(), (q - NF4_CODEBOOK[8]).abs());
        assert_eq!(nf4_encode(q), 7);
        assert_eq!(nf4_encode(-1.0), 0);
        assert_eq!(nf4_encode(1.0), 15);
    }

    /// Bit-exact agreement with the shared CUDA test vectors (`helium-kernels/cuda_check/nf4_vectors.txt`).
    #[test]
    fn shared_cuda_vectors_bit_exact() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../helium-kernels/cuda_check/nf4_vectors.txt");
        let txt = std::fs::read_to_string(&p).expect("shared NF4 vector file missing (contract with the CUDA kernels)");
        let mut sections: std::collections::HashMap<String, (usize, usize, Vec<String>)> = Default::default();
        let mut lines = txt.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with('#'));
        while let Some(h) = lines.next() {
            let f: Vec<&str> = h.split_whitespace().collect();
            let (rows, cols): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
            let mut toks = Vec::new();
            for _ in 0..rows {
                toks.extend(lines.next().unwrap().split_whitespace().map(|s| s.to_string()));
            }
            sections.insert(f[0].to_string(), (rows, cols, toks));
        }
        let fl = |n: &str| -> (usize, usize, Vec<f32>) {
            let (r, c, t) = &sections[n];
            (*r, *c, t.iter().map(|s| s.parse::<f32>().unwrap()).collect())
        };
        let (_, _, cb) = fl("codebook");
        assert_eq!(cb, NF4_CODEBOOK.to_vec());
        let (rows, cols, w) = fl("w");
        let q = Nf4Tensor::quantize(&w, rows, cols).unwrap();
        let (_, _, scales) = fl("scales");
        assert_eq!(q.absmax, scales, "scales differ");
        let codes: Vec<u8> = sections["codes_hex"]
            .2
            .iter()
            .flat_map(|line| (0..line.len()).step_by(2).map(|i| u8::from_str_radix(&line[i..i + 2], 16).unwrap()).collect::<Vec<_>>())
            .collect();
        assert_eq!(q.codes, codes, "packed codes differ");
        let (_, _, deq) = fl("dequant");
        let mine = q.dequantize();
        assert_eq!(mine.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), deq.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        // y = x W^T and dx = dy W through the Linear path (f32 accumulate vs f64-accumulated reference)
        let lin = crate::weights::Linear { out_dim: rows, in_dim: cols, w: crate::weights::WeightStore::Nf4(q), bias: None };
        let (m, _, x) = fl("x");
        let (_, _, y) = fl("y");
        let mut ym = vec![0.0f32; m * rows];
        lin.forward(&x, m, &mut ym);
        for (a, b) in ym.iter().zip(&y) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "y {a} vs {b}");
        }
        let (_, _, dy) = fl("dy");
        let (_, _, dx) = fl("dx");
        let mut dxm = vec![0.0f32; m * cols];
        lin.backward_dx(&dy, m, &mut dxm);
        for (a, b) in dxm.iter().zip(&dx) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "dx {a} vs {b}");
        }
    }

    /// Hand-computed bit-exact layout vectors.
    #[test]
    fn known_answer_layout() {
        let mut w = vec![0.0f32; 128];
        // block 0: absmax = 2.0
        w[0] = 2.0; // v=1.0 -> 15
        w[1] = -2.0; // v=-1.0 -> 0
        w[2] = 0.0; // -> 7
        w[3] = 1.0; // v=0.5: mid(12,13)=0.50166 -> 12
        w[4] = 0.16; // v=0.08 > mid(7,8)=0.0398, < mid(8,9)=0.1203 -> 8
        w[5] = -0.4; // v=-0.2: between mid(4,5)=-0.2346 and mid(5,6)=-0.1379 -> 5
        // block 1: all zero -> absmax 0, codes 0x77
        let q = Nf4Tensor::quantize(&w, 2, 64).unwrap();
        assert_eq!(q.absmax, vec![2.0, 0.0]);
        assert_eq!(q.codes[0], 0x0F); // e0=15 (low), e1=0 (high)
        assert_eq!(q.codes[1], 0xC7); // e2=7 (low), e3=12 (high)
        assert_eq!(q.codes[2], 0x58); // e4=8 (low), e5=5 (high)
        assert_eq!(q.codes[3], 0x77); // zeros
        assert!(q.codes[32..].iter().all(|&b| b == 0x77));
        let d = q.dequantize();
        assert_eq!(d[0], 2.0);
        assert_eq!(d[1], -2.0);
        assert_eq!(d[3], NF4_CODEBOOK[12] * 2.0);
        assert_eq!(d[5], NF4_CODEBOOK[5] * 2.0);
    }

    #[test]
    fn roundtrip_error_bound() {
        let mut rng = helium_core::Rng::new(7);
        let (o, k) = (32, 256);
        let w: Vec<f32> = (0..o * k).map(|_| rng.next_normal() * 0.05).collect();
        let q = Nf4Tensor::quantize(&w, o, k).unwrap();
        assert_eq!(q.codes.len(), o * k / 2);
        assert_eq!(q.absmax.len(), o * k / 64);
        let d = q.dequantize();
        let max_gap = (0..15).map(|i| NF4_CODEBOOK[i + 1] - NF4_CODEBOOK[i]).fold(0.0f32, f32::max);
        let mut se = 0.0f64;
        let mut sw = 0.0f64;
        for (i, (&a, &b)) in w.iter().zip(&d).enumerate() {
            let am = q.absmax[i / 64];
            // error never exceeds half the widest codebook gap times the block scale
            assert!((a - b).abs() <= 0.5 * max_gap * am + 1e-7, "i={i} {a} {b}");
            se += ((a - b) as f64).powi(2);
            sw += (a as f64).powi(2);
        }
        let rel = (se / sw).sqrt();
        assert!(rel < 0.12, "relative RMS error {rel}"); // NF4 on Gaussian data is ~0.09-0.10
        // block absmax elements are exact
        for b in 0..q.absmax.len() {
            let blk = &w[b * 64..(b + 1) * 64];
            let (i, _) = blk.iter().enumerate().fold((0, 0.0f32), |(bi, bm), (i, &x)| if x.abs() > bm { (i, x.abs()) } else { (bi, bm) });
            assert_eq!(d[b * 64 + i], blk[i]);
        }
        let mut part = vec![0.0f32; 3 * k];
        q.dequant_rows(5, 8, &mut part);
        assert_eq!(&part[..], &d[5 * k..8 * k]);
    }

    #[test]
    fn parallel_quantize_matches_serial() {
        let mut rng = helium_core::Rng::new(3);
        let (o, k) = (1024, 1088); // 17408 blocks -> threaded path, uneven split
        let w: Vec<f32> = (0..o * k).map(|_| rng.next_normal()).collect();
        let q = Nf4Tensor::quantize(&w, o, k).unwrap();
        let mut c2 = vec![0u8; o * k / 2];
        let mut a2 = vec![0.0f32; o * k / 64];
        quantize_serial(&w, &mut c2, &mut a2);
        assert_eq!(q.codes, c2);
        assert_eq!(q.absmax, a2);
    }

    #[test]
    fn rejects_bad_in_dim() {
        assert!(Nf4Tensor::quantize(&vec![0.0; 96], 1, 96).is_err());
    }
}
