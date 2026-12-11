//! OCP MXFP4 (`E2M1` + `E8M0`, block-32, 4.25 bits/weight) quantization on the CPU.
//!
//! **Layout contract (bit-exact with `crates/helium-kernels/cpp/helium_fp4.cuh` and `helium_kernels::qlora`):**
//! * A weight is row-major `[out, in]`; `in % 32 == 0`.
//! * Blocks are 32 consecutive elements along `in` (block `b` of row `r` is `w[r, 32*b .. 32*b+32]`).
//! * `codes: [out * in / 2] u8`; element `j` (flat row-major index) lives in byte `j / 2`,
//!   low nibble when `j` is even, high nibble when odd.
//! * `scales: [out * in / 32] u8` — per-32-block E8M0 biased exponent (`scale = 2^(e - 127)`).
//! * Dequantized value = `MXFP4_CODEBOOK[code] * e8m0_to_f32(scales[block])`.
//! * Quantization: `e = e8m0_from_amax(max |w|)` (`ceil_pow2(amax / 6.0)`, clamped to `[1, 254]`),
//!   `code = f32_to_fp4_e2m1(w / e8m0_to_f32(e))` with exact IEEE-754 nearest-even tie breaking.

pub use helium_kernels::{
    e8m0_from_amax, e8m0_to_f32, f32_to_fp4_e2m1 as mxfp4_encode, fp4_e2m1_to_f32 as mxfp4_decode,
    MXFP4_BLOCK_SIZE as MXFP4_BLOCK, MXFP4_E2M1_CODEBOOK as MXFP4_CODEBOOK,
};

/// An MXFP4-quantized `[out, in]` matrix (4.25 bits/weight: 4-bit E2M1 codes + 8-bit E8M0 scale per 32 elements).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxFp4Tensor {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Packed E2M1 codes, `out * in / 2` bytes, low nibble = even element.
    pub codes: Vec<u8>,
    /// Per-32-block E8M0 biased exponents, `out * in / 32` bytes.
    pub scales: Vec<u8>,
}

impl MxFp4Tensor {
    /// Quantize a row-major `[out, in]` f32 matrix. Requires `in_dim > 0 && in_dim % 32 == 0`.
    pub fn quantize(w: &[f32], out_dim: usize, in_dim: usize) -> Result<Self, String> {
        if in_dim == 0 || in_dim % MXFP4_BLOCK != 0 {
            return Err(format!("MXFP4 requires in_dim > 0 and in_dim % 32 == 0 (got {in_dim})"));
        }
        if w.len() != out_dim * in_dim {
            return Err(format!("MXFP4 quantize: len {} != {out_dim}x{in_dim}", w.len()));
        }
        let n = w.len();
        let mut codes = vec![0u8; n / 2];
        let mut scales = vec![0u8; n / MXFP4_BLOCK];
        quantize_into(w, &mut codes, &mut scales);
        Ok(Self { out_dim, in_dim, codes, scales })
    }

    /// Dequantize rows `[r0, r1)` into `out` (row-major, `(r1 - r0) * in_dim` floats).
    pub fn dequant_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        let k = self.in_dim;
        assert!(r1 <= self.out_dim && out.len() >= (r1 - r0) * k);
        let start = r0 * k;
        dequant_range(&self.codes, &self.scales, start, (r1 - r0) * k, out);
    }

    /// Full dequantization to f32.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        self.dequant_rows(0, self.out_dim, &mut out);
        out
    }

    /// Storage bytes (codes + E8M0 scales).
    pub fn nbytes(&self) -> usize {
        self.codes.len() + self.scales.len()
    }

    /// Direct CPU GEMV: `y[out] (+)= x[in] @ W^T` without materializing the full f32 weight matrix.
    pub fn matvec(&self, x: &[f32], y: &mut [f32], acc: bool) {
        let (o, k) = (self.out_dim, self.in_dim);
        assert!(x.len() >= k && y.len() >= o);
        let nblk = k / MXFP4_BLOCK;
        for r in 0..o {
            let mut sum = 0.0f32;
            let row_blk = r * nblk;
            for b in 0..nblk {
                let scale = e8m0_to_f32(self.scales[row_blk + b]);
                let c_off = (row_blk + b) * 16;
                let x_off = b * MXFP4_BLOCK;
                let mut bsum = 0.0f32;
                for i in 0..16 {
                    let byte = self.codes[c_off + i];
                    let w0 = mxfp4_decode(byte & 0x0F);
                    let w1 = mxfp4_decode(byte >> 4);
                    bsum += x[x_off + 2 * i] * w0 + x[x_off + 2 * i + 1] * w1;
                }
                sum += bsum * scale;
            }
            if acc {
                y[r] += sum;
            } else {
                y[r] = sum;
            }
        }
    }

    /// CPU forward matmul: `y[m, out] (+)= x[m, in] @ W^T`.
    pub fn matmul(&self, x: &[f32], m: usize, y: &mut [f32], acc: bool) {
        let (o, k) = (self.out_dim, self.in_dim);
        assert!(x.len() >= m * k && y.len() >= m * o);
        if m == 0 {
            return;
        }
        if m == 1 {
            self.matvec(&x[..k], &mut y[..o], acc);
            return;
        }
        let wf = self.dequantize();
        let beta = if acc { 1.0 } else { 0.0 };
        helium_kernels::sgemm(false, true, m, o, k, 1.0, &x[..m * k], &wf, beta, &mut y[..m * o]);
    }

    /// CPU backward matmul: `dx[m, in] (+)= dy[m, out] @ W`.
    pub fn matmul_bwd_dx(&self, dy: &[f32], m: usize, dx: &mut [f32], acc: bool) {
        let (o, k) = (self.out_dim, self.in_dim);
        assert!(dy.len() >= m * o && dx.len() >= m * k);
        if m == 0 {
            return;
        }
        let wf = self.dequantize();
        let beta = if acc { 1.0 } else { 0.0 };
        helium_kernels::sgemm(false, false, m, k, o, 1.0, &dy[..m * o], &wf, beta, &mut dx[..m * k]);
    }
}

/// Quantize a flat slice (length multiple of 32) into pre-allocated `codes` / `scales`.
/// Large tensors are split across threads (results are bit-identical to the serial path).
pub fn quantize_into(w: &[f32], codes: &mut [u8], scales: &mut [u8]) {
    assert_eq!(w.len() % MXFP4_BLOCK, 0);
    assert_eq!(codes.len(), w.len() / 2);
    assert_eq!(scales.len(), w.len() / MXFP4_BLOCK);
    let nblk = scales.len();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    if nblk >= 16384 && threads > 1 {
        let per = nblk.div_ceil(threads);
        std::thread::scope(|s| {
            for ((wc, cc), sc) in w
                .chunks(per * MXFP4_BLOCK)
                .zip(codes.chunks_mut(per * MXFP4_BLOCK / 2))
                .zip(scales.chunks_mut(per))
            {
                s.spawn(move || quantize_serial(wc, cc, sc));
            }
        });
    } else {
        quantize_serial(w, codes, scales);
    }
}

fn quantize_serial(w: &[f32], codes: &mut [u8], scales: &mut [u8]) {
    for (b, blk) in w.chunks_exact(MXFP4_BLOCK).enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let e = e8m0_from_amax(amax);
        let scale = e8m0_to_f32(e);
        scales[b] = e;
        let out = &mut codes[b * 16..(b + 1) * 16];
        for i in 0..16 {
            let c0 = mxfp4_encode(blk[2 * i] / scale);
            let c1 = mxfp4_encode(blk[2 * i + 1] / scale);
            out[i] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
        }
    }
}

/// Dequantize `len` elements starting at flat element index `start` (both multiples of 2).
pub fn dequant_range(codes: &[u8], scales: &[u8], start: usize, len: usize, out: &mut [f32]) {
    debug_assert!(start % 2 == 0 && len % 2 == 0);
    for i in (0..len).step_by(2) {
        let j = start + i;
        let byte = codes[j / 2];
        let s = e8m0_to_f32(scales[j / MXFP4_BLOCK]);
        out[i] = mxfp4_decode(byte & 0x0F) * s;
        out[i + 1] = mxfp4_decode(byte >> 4) * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_exact_with_kernels_host_reference() {
        let mut rng = helium_core::Rng::new(42);
        let (rows, cols) = (70, 160);
        let mut w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal() * 3.5).collect();
        // Zero block edge case
        for v in &mut w[..32] {
            *v = 0.0;
        }
        // Negative zero & subnormal edge case
        w[32] = -0.0;
        w[33] = 1e-40;
        w[34] = -1e-40;
        // Large scale edge case
        for i in 64..96 {
            w[i] = if i % 2 == 0 { 1e20 } else { -5e19 };
        }
        let q = MxFp4Tensor::quantize(&w, rows, cols).unwrap();
        let (ref_codes, ref_scales) = helium_kernels::mxfp4_quantize_host(&w, rows, cols).unwrap();
        assert_eq!(q.codes, ref_codes);
        assert_eq!(q.scales, ref_scales);

        let deq = q.dequantize();
        let ref_deq = helium_kernels::mxfp4_dequantize_host(&ref_codes, &ref_scales, rows, cols).unwrap();
        assert_eq!(
            deq.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref_deq.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn e2m1_and_e8m0_edge_cases() {
        // Zeros (positive and negative)
        let zeros = vec![0.0f32; 32];
        let qz = MxFp4Tensor::quantize(&zeros, 1, 32).unwrap();
        assert_eq!(qz.scales, vec![1]);
        assert!(qz.codes.iter().all(|&b| b == 0));
        assert!(qz.dequantize().iter().all(|&v| v == 0.0));

        // Subnormals -> scale clamps to e8m0 = 1 (2^-126)
        let mut sub = vec![0.0f32; 32];
        sub[0] = f32::from_bits(1); // smallest positive subnormal
        sub[1] = -f32::from_bits(1);
        let qs = MxFp4Tensor::quantize(&sub, 1, 32).unwrap();
        assert_eq!(qs.scales, vec![1]);
        assert!(qs.dequantize().iter().all(|v| v.is_finite()));

        // Large scales -> finite large values roundtrip cleanly; +inf clamps e8m0 to 254
        let mut big = vec![0.0f32; 32];
        big[0] = 1e30;
        big[1] = -1e30;
        let qb = MxFp4Tensor::quantize(&big, 1, 32).unwrap();
        assert_eq!(qb.scales, vec![e8m0_from_amax(1e30)]);
        assert_eq!(e8m0_from_amax(f32::INFINITY), 254);
        let db = qb.dequantize();
        assert!(db.iter().all(|v| v.is_finite()));
        assert!(db[0] > 0.5e30 && db[1] < -0.5e30);

        // Negatives & exact representable values with scale = 1.0 (amax = 6.0 -> e8m0 = 127)
        let mut exact = vec![0.0f32; 32];
        for (i, &val) in MXFP4_CODEBOOK.iter().enumerate() {
            exact[i] = val;
        }
        let qe = MxFp4Tensor::quantize(&exact, 1, 32).unwrap();
        assert_eq!(qe.scales, vec![127]);
        let de = qe.dequantize();
        for (i, &val) in MXFP4_CODEBOOK.iter().enumerate() {
            assert_eq!(de[i].to_bits(), val.to_bits(), "mismatch at code {i}");
        }
    }

    #[test]
    fn roundtrip_accuracy_and_matmul_parity() {
        let mut rng = helium_core::Rng::new(11);
        let (o, k, m) = (48, 128, 7);
        let w: Vec<f32> = (0..o * k).map(|_| rng.next_normal() * 0.1).collect();
        let q = MxFp4Tensor::quantize(&w, o, k).unwrap();
        assert_eq!(q.nbytes(), o * k / 2 + o * k / 32);

        let d = q.dequantize();
        let (mut se, mut sw) = (0.0f64, 0.0f64);
        for (&a, &b) in w.iter().zip(&d) {
            se += ((a - b) as f64).powi(2);
            sw += (a as f64).powi(2);
        }
        let rel_rms = (se / sw).sqrt();
        assert!(rel_rms < 0.25, "MXFP4 relative RMS error too high: {rel_rms}");

        // matvec (m=1) vs f64 reference
        let x1: Vec<f32> = (0..k).map(|_| rng.next_normal()).collect();
        let mut y1 = vec![0.0f32; o];
        q.matvec(&x1, &mut y1, false);
        for r in 0..o {
            let ref_v: f64 = (0..k).map(|c| x1[c] as f64 * d[r * k + c] as f64).sum();
            assert!((y1[r] as f64 - ref_v).abs() <= 1e-5 * ref_v.abs().max(1.0));
        }

        // matmul (m=7) + accumulate vs f64 reference
        let x: Vec<f32> = (0..m * k).map(|_| rng.next_normal()).collect();
        let mut y = vec![0.25f32; m * o];
        q.matmul(&x, m, &mut y, true);
        for row in 0..m {
            for col in 0..o {
                let ref_v: f64 = 0.25 + (0..k).map(|c| x[row * k + c] as f64 * d[col * k + c] as f64).sum::<f64>();
                assert!((y[row * o + col] as f64 - ref_v).abs() <= 1e-4 * ref_v.abs().max(1.0));
            }
        }

        // matmul_bwd_dx vs f64 reference
        let dy: Vec<f32> = (0..m * o).map(|_| rng.next_normal()).collect();
        let mut dx = vec![0.0f32; m * k];
        q.matmul_bwd_dx(&dy, m, &mut dx, false);
        for row in 0..m {
            for col in 0..k {
                let ref_v: f64 = (0..o).map(|r| dy[row * o + r] as f64 * d[r * k + col] as f64).sum();
                assert!((dx[row * k + col] as f64 - ref_v).abs() <= 1e-4 * ref_v.abs().max(1.0));
            }
        }
    }

    #[test]
    fn parallel_quantize_matches_serial() {
        let mut rng = helium_core::Rng::new(9);
        let (o, k) = (512, 1088); // 17408 blocks -> threaded path
        let w: Vec<f32> = (0..o * k).map(|_| rng.next_normal()).collect();
        let q = MxFp4Tensor::quantize(&w, o, k).unwrap();
        let mut c2 = vec![0u8; o * k / 2];
        let mut s2 = vec![0u8; o * k / 32];
        quantize_serial(&w, &mut c2, &mut s2);
        assert_eq!(q.codes, c2);
        assert_eq!(q.scales, s2);
    }

    #[test]
    fn rejects_bad_in_dim() {
        assert!(MxFp4Tensor::quantize(&vec![0.0; 48], 1, 48).is_err());
        assert!(MxFp4Tensor::quantize(&[], 1, 0).is_err());
    }
}
