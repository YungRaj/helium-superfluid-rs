//! CUDA implementation of [`Backend`] over the C ABI of `helium_qlora.cu` and `helium_moe_ops.cu`.
//! Requires the `cuda` feature (otherwise the C++ stubs report "unsupported" and [`CudaBackend::new`]
//! fails because no device is visible).

use super::backend::{AdamArgs, AttnBatchDev, BResult, Backend, DPtr, DStream, KvDev, MoeDev, MoeLoraDev, SampleArgs};
use crate::weights::WeightQuantFormat;
use helium_kernels as hk;
use helium_kernels::decode_gpu as dg;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

/// Saved per-workspace routing state for the GPU-resident MXFP4 MoE path.
struct Mxfp4MoeCache {
    tokens: usize,
    probs: Vec<f32>,
    sel: Vec<usize>,
    wts: Vec<f32>,
    perm_slot: Vec<usize>, // for each permuted row r in 0..P, its original (t * k + j) slot
    offsets: Vec<usize>,   // [E + 1]
}

/// Real GPU backend. Not `Send`: CUDA's current device is per host thread, so keep a backend (and the
/// trainer owning it) on one thread.
pub struct CudaBackend {
    n: usize,
    /// `HSF_PROF=1`: synchronize after every op and accumulate wall time per op (printed on drop).
    prof: Option<RefCell<HashMap<&'static str, (f64, u64)>>>,
    allocs: RefCell<HashMap<u64, usize>>,
    mxfp4_moe: RefCell<HashMap<DPtr, Mxfp4MoeCache>>,
    _not_send: std::marker::PhantomData<*const ()>,
}

fn rc(code: i32, what: &str) -> BResult {
    match code {
        1 => Ok(()),
        0 => Err(format!("{what}: unsupported (no CUDA build, no device, or compute capability < 8.0 / unsupported shape)")),
        _ => Err(format!("{what}: invalid arguments or CUDA error")),
    }
}

fn i(x: usize, what: &str) -> BResult<i32> {
    i32::try_from(x).map_err(|_| format!("{what}: {x} exceeds i32"))
}

fn p<T>(x: DPtr) -> *mut T {
    x as usize as *mut T
}

impl CudaBackend {
    /// Fails if no CUDA device is visible (or the crate was built without the `cuda` feature).
    pub fn new() -> BResult<Self> {
        let n = unsafe { hk::hsf_mo_device_count() };
        if n <= 0 {
            return Err("no CUDA device (build with --features cuda on a GPU machine)".into());
        }
        Ok(Self {
            n: n as usize,
            prof: std::env::var("HSF_PROF").ok().filter(|v| v != "0").map(|_| RefCell::new(HashMap::new())),
            allocs: RefCell::new(HashMap::new()),
            mxfp4_moe: RefCell::new(HashMap::new()),
            _not_send: std::marker::PhantomData,
        })
    }

    fn moe_w(w: &MoeDev) -> BResult<hk::HsfMoeWeights> {
        if w.quant != WeightQuantFormat::Nf4 {
            return Err("CUDA fused MoE kernel currently supports NF4 experts only (use dense MXFP4 on CUDA or CPU/host backend for MXFP4 MoE)".into());
        }
        Ok(hk::HsfMoeWeights {
            hidden: i(w.hidden, "moe hidden")?,
            inter: i(w.inter, "moe inter")?,
            n_experts: i(w.n_experts, "moe experts")?,
            top_k: i(w.top_k, "moe top_k")?,
            norm_topk: w.norm_topk as i32,
            router_w: p::<u16>(w.router),
            gate_codes: p::<u8>(w.gate_codes),
            gate_scales: p::<f32>(w.gate_scales),
            up_codes: p::<u8>(w.up_codes),
            up_scales: p::<f32>(w.up_scales),
            down_codes: p::<u8>(w.down_codes),
            down_scales: p::<f32>(w.down_scales),
        })
    }

    fn carve(w: &hk::HsfMoeWeights, ws: DPtr, tokens: i32) -> BResult<hk::HsfMoeWorkspace> {
        let mut out = std::mem::MaybeUninit::<hk::HsfMoeWorkspace>::zeroed();
        rc(unsafe { hk::hsf_moe_workspace_carve(w, tokens, p::<c_void>(ws), out.as_mut_ptr()) }, "hsf_moe_workspace_carve")?;
        // SAFETY: filled by the carve call (all-pointer POD, zero-initialized before).
        Ok(unsafe { out.assume_init() })
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if let Some(p) = self.prof.take() {
            let mut v: Vec<(&'static str, (f64, u64))> = p.into_inner().into_iter().collect();
            v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));
            let tot: f64 = v.iter().map(|x| x.1 .0).sum();
            eprintln!("[HSF_PROF] {:<22} {:>10} {:>9} {:>9} {:>6}", "op", "total ms", "calls", "us/call", "%");
            for (k, (t, c)) in v {
                eprintln!("[HSF_PROF] {k:<22} {:>10.1} {c:>9} {:>9.1} {:>6.1}", t * 1e3, t * 1e6 / c.max(1) as f64, 100.0 * t / tot.max(1e-12));
            }
        }
        let all: Vec<u64> = self.allocs.borrow().keys().copied().collect();
        for a in all {
            self.free(a);
        }
    }
}

impl CudaBackend {
    /// Profiling wrapper (no-op unless `HSF_PROF` is set): op wall time including its GPU execution.
    #[inline]
    fn t(&self, name: &'static str, f: impl FnOnce() -> BResult) -> BResult {
        let Some(p) = &self.prof else { return f() };
        unsafe { hk::hsf_ql_sync() };
        let t0 = std::time::Instant::now();
        let r = f();
        unsafe { hk::hsf_ql_sync() };
        let e = p.borrow_mut().entry(name).or_insert((0.0, 0)).clone();
        p.borrow_mut().insert(name, (e.0 + t0.elapsed().as_secs_f64(), e.1 + 1));
        r
    }

    fn carve_mxfp4_ws(w: &MoeDev, ws: DPtr, tokens: usize) -> Mxfp4Ws {
        let (h, im, ne, p) = (w.hidden, w.inter, w.n_experts, tokens * w.top_k);
        let a = |b: usize| ((b + 255) & !255) as u64;
        let mut cur = ws;
        let mut take = |b: usize| -> DPtr {
            let ptr = cur;
            cur += a(b);
            ptr
        };
        let logits = take(tokens * ne * 4);
        let probs_scr = take(tokens * ne * 4);
        let dlogits = take(tokens * ne * 4);
        let _topk_idx = take(p * 4);
        let _topk_w = take(p * 4);
        let perm_tok = take(p * 4);
        let perm_w = take(p * 4);
        let _inv = take(p * 4);
        let dw = take(p * 4);
        let _counts = take(ne * 4);
        let _offsets = take((ne + 1) * 4);
        let _tile_off = take((ne + 1) * 4);
        let gu = take(p * 2 * im * 4);
        let g = gu;
        let u = gu + (p * im * 4) as u64;
        let act = take(p * im * 4);
        let yp = take(p * h * 4);
        let dxp = take(p * h * 4);
        Mxfp4Ws { logits, probs_scr, dlogits, perm_tok, perm_w, dw, g, u, act, yp, dxp }
    }

    fn moe_mxfp4_fwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, y: DPtr, tokens: usize, acc: bool) -> BResult {
        if tokens == 0 {
            return Ok(());
        }
        let (h, im, ne, k, p_tot) = (w.hidden, w.inter, w.n_experts, w.top_k, tokens * w.top_k);
        let c = Self::carve_mxfp4_ws(w, ws, tokens);
        // 1. Router logits on GPU (c.dxp has p_tot * h * 4 >= tokens * h * 2 bytes for bf16 scratch)
        self.lm_logits(x, w.router, c.logits, c.dxp, tokens, h, ne)?;
        let mut logits_h = vec![0.0f32; tokens * ne];
        self.d2h(super::backend::as_bytes_mut(&mut logits_h), c.logits)?;
        // 2. Softmax + top-k routing (matches HostBackend::route)
        let mut probs = vec![0.0f32; tokens * ne];
        let mut sel = vec![0usize; p_tot];
        let mut wts = vec![0.0f32; p_tot];
        let mut counts = vec![0usize; ne];
        for t in 0..tokens {
            let row = &logits_h[t * ne..(t + 1) * ne];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for e in 0..ne {
                let v = (row[e] - mx).exp();
                probs[t * ne + e] = v;
                sum += v;
            }
            let inv_s = 1.0 / sum.max(1e-30);
            for e in 0..ne {
                probs[t * ne + e] *= inv_s;
            }
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| probs[t * ne + b].total_cmp(&probs[t * ne + a]).then(a.cmp(&b)));
            let mut wsum = 0.0f32;
            for j in 0..k {
                let e = idx[j];
                sel[t * k + j] = e;
                let wv = probs[t * ne + e];
                wts[t * k + j] = wv;
                wsum += wv;
                counts[e] += 1;
            }
            if w.norm_topk && wsum > 0.0 {
                let inv_w = 1.0 / wsum;
                for j in 0..k {
                    wts[t * k + j] *= inv_w;
                }
            }
        }
        // 3. Group active (token, slot) pairs by expert
        let mut offsets = vec![0usize; ne + 1];
        for e in 0..ne {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        let mut cursor = offsets[..ne].to_vec();
        let mut perm_tok = vec![0i32; p_tot];
        let mut perm_w = vec![0.0f32; p_tot];
        let mut perm_slot = vec![0usize; p_tot];
        for t in 0..tokens {
            for j in 0..k {
                let e = sel[t * k + j];
                let pos = cursor[e];
                cursor[e] += 1;
                perm_tok[pos] = t as i32;
                perm_w[pos] = wts[t * k + j];
                perm_slot[pos] = t * k + j;
            }
        }
        self.h2d(c.perm_tok, super::backend::as_bytes(&perm_tok))?;
        self.h2d(c.perm_w, super::backend::as_bytes(&perm_w))?;
        // 4. Gather permuted input rows on GPU into c.dxp
        rc(
            unsafe { hk::hsf_ds_gather_rows(p(x), p(c.perm_tok), std::ptr::null(), p(c.dxp), i(p_tot, "p")?, i(h, "h")?) },
            "hsf_ds_gather_rows",
        )?;
        // 5. Run MXFP4 expert GEMMs + SwiGLU + optional expert-LoRA on GPU
        let (cb_gu, sb_gu) = super::plan::mxfp4_bytes(im, h);
        let (cb_d, sb_d) = super::plan::mxfp4_bytes(h, im);
        let a_lora = |b: usize| ((b + 255) & !255) as u64;
        for e in 0..ne {
            let off = offsets[e];
            let nt = offsets[e + 1] - off;
            if nt == 0 {
                continue;
            }
            let xs_e = c.dxp + (off * h * 4) as u64;
            let g_e = c.g + (off * im * 4) as u64;
            let u_e = c.u + (off * im * 4) as u64;
            let act_e = c.act + (off * im * 4) as u64;
            let ye_e = c.yp + (off * h * 4) as u64;
            self.mxfp4_fwd(xs_e, w.gate_codes + (e * cb_gu) as u64, w.gate_scales + (e * sb_gu) as u64, g_e, nt, h, im, false)?;
            self.mxfp4_fwd(xs_e, w.up_codes + (e * cb_gu) as u64, w.up_scales + (e * sb_gu) as u64, u_e, nt, h, im, false)?;
            if let Some(l) = lora {
                let r = l.r;
                let stride_r = a_lora(p_tot * r * 4);
                let tmp_g = l.ws + (off * r * 4) as u64;
                let tmp_u = l.ws + stride_r + (off * r * 4) as u64;
                self.lora_fwd(xs_e, l.a[0] + (e * l.astride[0] * 4) as u64, l.b[0] + (e * l.bstride[0] * 4) as u64, tmp_g, g_e, nt, h, im, r, l.scale)?;
                self.lora_fwd(xs_e, l.a[1] + (e * l.astride[1] * 4) as u64, l.b[1] + (e * l.bstride[1] * 4) as u64, tmp_u, u_e, nt, h, im, r, l.scale)?;
            }
            self.swiglu_fwd(g_e, u_e, act_e, nt * im)?;
            self.mxfp4_fwd(act_e, w.down_codes + (e * cb_d) as u64, w.down_scales + (e * sb_d) as u64, ye_e, nt, im, h, false)?;
            if let Some(l) = lora {
                let r = l.r;
                let stride_r = a_lora(p_tot * r * 4);
                let tmp_d = l.ws + 2 * stride_r + (off * r * 4) as u64;
                self.lora_fwd(act_e, l.a[2] + (e * l.astride[2] * 4) as u64, l.b[2] + (e * l.bstride[2] * 4) as u64, tmp_d, ye_e, nt, im, h, r, l.scale)?;
            }
        }
        // 6. Weighted scatter-add into y
        if !acc {
            self.memset0(y, tokens * h * 4)?;
        }
        rc(
            unsafe { hk::hsf_ds_scatter_add_rows(p(c.yp), p(c.perm_tok), p(c.perm_w), p(y), i(p_tot, "p")?, i(h, "h")?) },
            "hsf_ds_scatter_add_rows",
        )?;
        self.mxfp4_moe.borrow_mut().insert(ws, Mxfp4MoeCache { tokens, probs, sel, wts, perm_slot, offsets });
        Ok(())
    }

    fn moe_mxfp4_bwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, _x: DPtr, dy: DPtr, dx: DPtr, tokens: usize, acc: bool) -> BResult {
        if tokens == 0 {
            return Ok(());
        }
        let cache = self.mxfp4_moe.borrow_mut().remove(&ws).ok_or("moe_bwd: MXFP4 workspace holds no forward state")?;
        if cache.tokens != tokens {
            return Err("moe_bwd: token count differs from the forward".into());
        }
        let (h, im, ne, k, p_tot) = (w.hidden, w.inter, w.n_experts, w.top_k, tokens * w.top_k);
        let c = Self::carve_mxfp4_ws(w, ws, tokens);
        // 1. Router weight grads: dw_perm[r] = dot(dy[perm_tok[r]], yp[r])
        rc(
            unsafe { hk::hsf_ds_row_dot_gather(p(dy), p(c.perm_tok), p(c.yp), p(c.dw), i(p_tot, "p")?, i(h, "h")?) },
            "hsf_ds_row_dot_gather",
        )?;
        let mut dw_perm = vec![0.0f32; p_tot];
        self.d2h(super::backend::as_bytes_mut(&mut dw_perm), c.dw)?;
        // 2. Gather weighted dye[r] = perm_w[r] * dy[perm_tok[r]] into c.yp (c.dxp still holds xs from fwd!)
        rc(
            unsafe { hk::hsf_ds_gather_rows(p(dy), p(c.perm_tok), p(c.perm_w), p(c.yp), i(p_tot, "p")?, i(h, "h")?) },
            "hsf_ds_gather_rows",
        )?;
        // 3. Per-expert MXFP4 backward + SwiGLU backward + optional expert-LoRA backward
        let (cb_gu, sb_gu) = super::plan::mxfp4_bytes(im, h);
        let (cb_d, sb_d) = super::plan::mxfp4_bytes(h, im);
        let a_lora = |b: usize| ((b + 255) & !255) as u64;
        for e in 0..ne {
            let off = cache.offsets[e];
            let nt = cache.offsets[e + 1] - off;
            if nt == 0 {
                continue;
            }
            let xs_e = c.dxp + (off * h * 4) as u64;
            let g_e = c.g + (off * im * 4) as u64;
            let u_e = c.u + (off * im * 4) as u64;
            let act_e = c.act + (off * im * 4) as u64;
            let dye_e = c.yp + (off * h * 4) as u64;
            let dact_e = if let Some(l) = lora {
                let stride_r = a_lora(p_tot * l.r * 4);
                l.ws + 4 * stride_r + (off * im * 4) as u64
            } else {
                act_e
            };
            self.mxfp4_bwd(dye_e, w.down_codes + (e * cb_d) as u64, w.down_scales + (e * sb_d) as u64, dact_e, nt, im, h, false)?;
            if let Some(l) = lora {
                let r = l.r;
                let stride_r = a_lora(p_tot * r * 4);
                let tmp_d = l.ws + 2 * stride_r + (off * r * 4) as u64;
                let dtmp = l.ws + 3 * stride_r + (off * r * 4) as u64;
                self.lora_bwd(
                    act_e,
                    l.a[2] + (e * l.astride[2] * 4) as u64,
                    l.b[2] + (e * l.bstride[2] * 4) as u64,
                    tmp_d,
                    dye_e,
                    dtmp,
                    dact_e,
                    l.ga[2] + (e * l.astride[2] * 4) as u64,
                    l.gb[2] + (e * l.bstride[2] * 4) as u64,
                    nt,
                    im,
                    h,
                    r,
                    l.scale,
                )?;
            }
            // In-place SwiGLU backward: overwrites g_e -> dg_e, u_e -> du_e
            self.swiglu_bwd(dact_e, g_e, u_e, g_e, u_e, nt * im)?;
            // Now dye_e is free: reuse it as dxp_e!
            let dxp_e = dye_e;
            self.mxfp4_bwd(g_e, w.gate_codes + (e * cb_gu) as u64, w.gate_scales + (e * sb_gu) as u64, dxp_e, nt, h, im, false)?;
            self.mxfp4_bwd(u_e, w.up_codes + (e * cb_gu) as u64, w.up_scales + (e * sb_gu) as u64, dxp_e, nt, h, im, true)?;
            if let Some(l) = lora {
                let r = l.r;
                let stride_r = a_lora(p_tot * r * 4);
                let tmp_g = l.ws + (off * r * 4) as u64;
                let tmp_u = l.ws + stride_r + (off * r * 4) as u64;
                let dtmp = l.ws + 3 * stride_r + (off * r * 4) as u64;
                self.lora_bwd(
                    xs_e,
                    l.a[0] + (e * l.astride[0] * 4) as u64,
                    l.b[0] + (e * l.bstride[0] * 4) as u64,
                    tmp_g,
                    g_e,
                    dtmp,
                    dxp_e,
                    l.ga[0] + (e * l.astride[0] * 4) as u64,
                    l.gb[0] + (e * l.bstride[0] * 4) as u64,
                    nt,
                    h,
                    im,
                    r,
                    l.scale,
                )?;
                self.lora_bwd(
                    xs_e,
                    l.a[1] + (e * l.astride[1] * 4) as u64,
                    l.b[1] + (e * l.bstride[1] * 4) as u64,
                    tmp_u,
                    u_e,
                    dtmp,
                    dxp_e,
                    l.ga[1] + (e * l.astride[1] * 4) as u64,
                    l.gb[1] + (e * l.bstride[1] * 4) as u64,
                    nt,
                    h,
                    im,
                    r,
                    l.scale,
                )?;
            }
        }
        // 4. Scatter-add dxp (stored in c.yp) into dx
        if !acc {
            self.memset0(dx, tokens * h * 4)?;
        }
        rc(
            unsafe { hk::hsf_ds_scatter_add_rows(p(c.yp), p(c.perm_tok), std::ptr::null(), p(dx), i(p_tot, "p")?, i(h, "h")?) },
            "hsf_ds_scatter_add_rows",
        )?;
        // 5. Router backward Jacobian -> dlogits @ router_w accumulated into dx
        let mut dw = vec![0.0f32; p_tot];
        for (r, &slot) in cache.perm_slot.iter().enumerate() {
            dw[slot] = dw_perm[r];
        }
        let mut dlogits = vec![0.0f32; tokens * ne];
        for t in 0..tokens {
            let pr = &cache.probs[t * ne..(t + 1) * ne];
            let mut dp = vec![0.0f32; ne];
            if w.norm_topk {
                let ssum: f32 = (0..k).map(|j| pr[cache.sel[t * k + j]]).sum();
                let dot: f32 = (0..k).map(|j| dw[t * k + j] * cache.wts[t * k + j]).sum();
                for j in 0..k {
                    dp[cache.sel[t * k + j]] += (dw[t * k + j] - dot) / ssum;
                }
            } else {
                for j in 0..k {
                    dp[cache.sel[t * k + j]] += dw[t * k + j];
                }
            }
            let dot: f32 = (0..ne).map(|e| dp[e] * pr[e]).sum();
            for e in 0..ne {
                dlogits[t * ne + e] = pr[e] * (dp[e] - dot);
            }
        }
        self.h2d(c.dlogits, super::backend::as_bytes(&dlogits))?;
        self.lm_dx(c.dlogits, w.router, dx, c.probs_scr, tokens, h, ne, true)
    }
}

struct Mxfp4Ws {
    logits: DPtr,
    probs_scr: DPtr,
    dlogits: DPtr,
    perm_tok: DPtr,
    perm_w: DPtr,
    dw: DPtr,
    g: DPtr,
    u: DPtr,
    act: DPtr,
    yp: DPtr,
    dxp: DPtr,
}

#[allow(clippy::too_many_arguments)]
impl Backend for CudaBackend {
    fn name(&self) -> String {
        format!("CUDA ({} devices)", self.n)
    }
    fn is_exact(&self) -> bool {
        false
    }
    fn device_count(&self) -> usize {
        self.n
    }
    fn set_device(&self, dev: usize) -> BResult {
        rc(unsafe { hk::hsf_mo_set_device(i(dev, "device")?) }, "cudaSetDevice")?;
        // make the device's stream current for every subsequent launch / copy (null = legacy when HSF_STREAMS=0)
        unsafe { hk::hsf_set_stream(hk::hsf_device_stream(dev as i32)) };
        Ok(())
    }
    fn mem_info(&self, dev: usize) -> BResult<(u64, u64)> {
        let (mut a, mut b, mut f, mut t) = (0i32, 0i32, 0u64, 0u64);
        rc(unsafe { hk::hsf_mo_device_info(i(dev, "device")?, &mut a, &mut b, &mut f, &mut t) }, "cudaMemGetInfo")?;
        Ok((f, t))
    }
    fn alloc(&self, bytes: usize) -> BResult<DPtr> {
        let dev = unsafe { hk::hsf_mo_get_device() };
        let ptr = unsafe { hk::hsf_ql_dev_alloc(bytes.max(4) as u64) };
        if ptr.is_null() {
            return Err(format!("cudaMalloc of {bytes} bytes failed on device {dev} (out of memory?)"));
        }
        self.allocs.borrow_mut().insert(ptr as u64, dev.max(0) as usize);
        Ok(ptr as u64)
    }
    fn free(&self, ptr: DPtr) {
        let Some(dev) = self.allocs.borrow_mut().remove(&ptr) else { return };
        unsafe {
            let prev = hk::hsf_mo_get_device();
            hk::hsf_mo_set_device(dev as i32);
            hk::hsf_ql_dev_free(p::<c_void>(ptr));
            if prev >= 0 {
                hk::hsf_mo_set_device(prev);
            }
        }
    }
    fn h2d(&self, dst: DPtr, src: &[u8]) -> BResult {
        if src.is_empty() {
            return Ok(());
        }
        self.t("cudaMemcpy H2D", || rc(unsafe { hk::hsf_ql_h2d(p::<c_void>(dst), src.as_ptr() as *const c_void, src.len() as u64) }, "cudaMemcpy H2D"))
    }
    fn d2h(&self, dst: &mut [u8], src: DPtr) -> BResult {
        if dst.is_empty() {
            return Ok(());
        }
        self.t("cudaMemcpy D2H", || rc(unsafe { hk::hsf_mo_d2h(dst.as_mut_ptr() as *mut c_void, p::<c_void>(src), dst.len() as u64) }, "cudaMemcpy D2H"))
    }
    fn memset0(&self, ptr: DPtr, bytes: usize) -> BResult {
        if bytes == 0 {
            return Ok(());
        }
        self.t("cudaMemset", || rc(unsafe { hk::hsf_ql_memset(p::<c_void>(ptr), 0, bytes as u64) }, "cudaMemset"))
    }
    fn copy_d2d(&self, dst: DPtr, src: DPtr, bytes: usize) -> BResult {
        self.t("cudaMemcpy D2D", || rc(unsafe { hk::hsf_mo_copy_d2d(p::<c_void>(dst), p::<c_void>(src), bytes as u64) }, "cudaMemcpy D2D"))
    }
    fn copy_peer(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult {
        let r = unsafe { hk::hsf_mo_copy_peer(p::<c_void>(dst), dst_dev as i32, p::<c_void>(src), src_dev as i32, bytes as u64) };
        if r == 1 {
            return Ok(());
        }
        // Fallback: stage through host memory.
        let prev = unsafe { hk::hsf_mo_get_device() };
        let mut tmp = vec![0u8; bytes];
        self.set_device(src_dev)?;
        self.d2h(&mut tmp, src)?;
        self.set_device(dst_dev)?;
        self.h2d(dst, &tmp)?;
        if prev >= 0 {
            self.set_device(prev as usize)?;
        }
        Ok(())
    }
    fn sync(&self) -> BResult {
        rc(unsafe { hk::hsf_ql_sync() }, "cudaDeviceSynchronize")
    }
    fn device_stream(&self, dev: usize) -> BResult<DStream> {
        Ok(unsafe { hk::hsf_device_stream(i(dev, "device")?) } as u64)
    }
    fn stream_sync(&self, s: DStream) -> BResult {
        self.t("stream sync", || rc(unsafe { hk::hsf_stream_sync(p::<c_void>(s)) }, "cudaStreamSynchronize"))
    }
    fn stream_wait(&self, waiter: DStream, signaler: DStream) -> BResult {
        rc(unsafe { hk::hsf_stream_wait(p::<c_void>(waiter), p::<c_void>(signaler)) }, "cudaStreamWaitEvent")
    }
    fn copy_peer_async(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult {
        self.t("cudaMemcpyPeerAsync", || {
            rc(unsafe { hk::hsf_mo_copy_peer_async(p::<c_void>(dst), dst_dev as i32, p::<c_void>(src), src_dev as i32, bytes as u64) }, "cudaMemcpyPeerAsync")
        })
    }

    fn nf4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t(if m <= 64 { "nf4_fwd_gemv" } else { "nf4_fwd_gemm" }, || rc(
            unsafe { hk::hsf_nf4_linear_fwd(p(x), p(codes), p(scales), p(y), i(m, "m")?, i(inp, "in")?, i(out, "out")?, acc as i32) },
            "hsf_nf4_linear_fwd",
        ))
    }
    fn nf4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t("hsf_nf4_linear_bwd", || rc(
            unsafe { hk::hsf_nf4_linear_bwd(p(dy), p(codes), p(scales), p(dx), i(m, "m")?, i(inp, "in")?, i(out, "out")?, acc as i32) },
            "hsf_nf4_linear_bwd",
        ))
    }
    fn mxfp4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t(if m <= 8 { "mxfp4_fwd_gemv" } else { "mxfp4_fwd_gemm" }, || rc(
            unsafe { hk::hsf_mxfp4_gemm_fwd(p(x), p(codes), p(scales), p(y), i(m, "m")?, i(out, "out")?, i(inp, "in")?, acc as i32) },
            "hsf_mxfp4_gemm_fwd",
        ))
    }
    fn mxfp4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t("hsf_mxfp4_gemm_bwd", || rc(
            unsafe { hk::hsf_mxfp4_gemm_bwd(p(dy), p(codes), p(scales), p(dx), i(m, "m")?, i(inp, "in")?, i(out, "out")?, acc as i32) },
            "hsf_mxfp4_gemm_bwd",
        ))
    }
    fn lora_fwd(&self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, y: DPtr, m: usize, inp: usize, out: usize, r: usize, scale: f32) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t("hsf_lora_fwd", || rc(
            unsafe { hk::hsf_lora_fwd(p(x), p(a), p(b), p(tmp), p(y), i(m, "m")?, i(inp, "in")?, i(out, "out")?, i(r, "r")?, scale) },
            "hsf_lora_fwd",
        ))
    }
    fn lora_bwd(
        &self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, dy: DPtr, dtmp: DPtr, dx: DPtr, da: DPtr, db: DPtr, m: usize, inp: usize, out: usize, r: usize,
        scale: f32,
    ) -> BResult {
        if m == 0 {
            return Ok(());
        }
        self.t("hsf_lora_bwd", || rc(
            unsafe {
                hk::hsf_lora_bwd(p(x), p(a), p(b), p(tmp), p(dy), p(dtmp), p(dx), p(da), p(db), i(m, "m")?, i(inp, "in")?, i(out, "out")?, i(r, "r")?, scale)
            },
            "hsf_lora_bwd",
        ))
    }
    fn moe_ws_bytes(&self, w: &MoeDev, tokens: usize) -> usize {
        match (Self::moe_w(w), i32::try_from(tokens)) {
            (Ok(hw), Ok(t)) => {
                let b = unsafe { hk::hsf_moe_workspace_bytes(&hw, t) } as usize;
                if b == 0 { super::plan::moe_ws_bytes(w.hidden, w.inter, w.n_experts, w.top_k, tokens) } else { b }
            }
            _ => super::plan::moe_ws_bytes(w.hidden, w.inter, w.n_experts, w.top_k, tokens),
        }
    }
    fn moe_lora_ws_bytes(&self, w: &MoeDev, r: usize, tokens: usize) -> usize {
        match Self::moe_w(w) {
            Ok(hw) => {
                let b = unsafe { hk::hsf_mo_moe_lora_ws_bytes(&hw, r as i32, tokens as i32) } as usize;
                if b == 0 { super::plan::moe_lora_ws_bytes(tokens * w.top_k, w.inter, r) } else { b }
            }
            Err(_) => super::plan::moe_lora_ws_bytes(tokens * w.top_k, w.inter, r),
        }
    }
    fn moe_fwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, y: DPtr, tokens: usize, acc: bool) -> BResult {
        if w.quant == WeightQuantFormat::MxFp4 {
            return self.moe_mxfp4_fwd(w, ws, lora, x, y, tokens, acc);
        }
        let hw = Self::moe_w(w)?;
        let t = i(tokens, "tokens")?;
        let wsp = Self::carve(&hw, ws, t)?;
        if let Some(l) = lora {
            let hl = hlora(l)?;
            return self.t("hsf_mo_moe_lora_forward", || rc(unsafe { hk::hsf_mo_moe_lora_forward(&hw, &wsp, &hl, p::<c_void>(l.ws), p(x), p(y), t, acc as i32) }, "hsf_mo_moe_lora_forward"));
        }
        self.t(if tokens * w.top_k <= 256 { "moe_fwd_small" } else { "moe_fwd" }, || rc(unsafe { hk::hsf_moe_forward(&hw, &wsp, p(x), p(y), t, acc as i32) }, "hsf_moe_forward"))
    }
    fn moe_topk(&self, w: &MoeDev, ws: DPtr, tokens: usize) -> BResult<Vec<i32>> {
        if w.quant == WeightQuantFormat::MxFp4 {
            let m = self.mxfp4_moe.borrow();
            let c = m.get(&ws).ok_or("moe_topk: MXFP4 workspace holds no forward state")?;
            if c.sel.len() != tokens * w.top_k {
                return Err("moe_topk: token count differs from the forward".into());
            }
            return Ok(c.sel.iter().map(|&e| e as i32).collect());
        }
        let hw = Self::moe_w(w)?;
        let wsp = Self::carve(&hw, ws, i(tokens, "tokens")?)?;
        let mut v = vec![0i32; tokens * w.top_k];
        self.d2h(super::backend::as_bytes_mut(&mut v), wsp.topk_idx as u64)?;
        Ok(v)
    }
    fn moe_bwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, dy: DPtr, dx: DPtr, tokens: usize, acc: bool) -> BResult {
        if w.quant == WeightQuantFormat::MxFp4 {
            return self.moe_mxfp4_bwd(w, ws, lora, x, dy, dx, tokens, acc);
        }
        let hw = Self::moe_w(w)?;
        let t = i(tokens, "tokens")?;
        let wsp = Self::carve(&hw, ws, t)?;
        if let Some(l) = lora {
            let hl = hlora(l)?;
            return self.t("hsf_mo_moe_lora_backward", || rc(
                unsafe { hk::hsf_mo_moe_lora_backward(&hw, &wsp, &hl, p::<c_void>(l.ws), p(x), p(dy), p(dx), t, acc as i32) },
                "hsf_mo_moe_lora_backward",
            ));
        }
        self.t("hsf_moe_backward", || rc(unsafe { hk::hsf_moe_backward(&hw, &wsp, p(dy), p(dx), t, acc as i32) }, "hsf_moe_backward"))
    }

    fn attn_fwd(&self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, b: usize, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, doc_ids: DPtr) -> BResult {
        self.t("hsf_mo_attn_fwd", || rc(
            unsafe {
                hk::hsf_mo_attn_fwd(
                    p(q), p(k), p(v), p(out), p(lse), i(b, "b")?, i(t, "t")?, i(nh, "nh")?, i(nkv, "nkv")?, i(hd, "hd")?, scale, p(doc_ids),
                )
            },
            "hsf_mo_attn_fwd",
        ))
    }
    fn attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, dq: DPtr, dk: DPtr, dv: DPtr, dbuf: DPtr, b: usize, t: usize, nh: usize,
        nkv: usize, hd: usize, scale: f32, doc_ids: DPtr,
    ) -> BResult {
        self.t("hsf_mo_attn_bwd", || rc(
            unsafe {
                hk::hsf_mo_attn_bwd(
                    p(q), p(k), p(v), p(out), p(lse), p(dout), p(dq), p(dk), p(dv), p(dbuf), i(b, "b")?, i(t, "t")?, i(nh, "nh")?, i(nkv, "nkv")?,
                    i(hd, "hd")?, scale, p(doc_ids),
                )
            },
            "hsf_mo_attn_bwd",
        ))
    }
    fn embed(&self, table: DPtr, tokens: DPtr, x: DPtr, n: usize, hidden: usize, vocab: usize) -> BResult {
        self.t("hsf_mo_embed", || rc(unsafe { hk::hsf_mo_embed(p(table), p(tokens), p(x), i(n, "n")?, i(hidden, "hidden")?, i(vocab, "vocab")?) }, "hsf_mo_embed"))
    }
    fn rmsnorm_fwd(&self, x: DPtr, w: DPtr, y: DPtr, rows: usize, dim: usize, eps: f32) -> BResult {
        self.t("hsf_mo_rmsnorm_fwd", || rc(unsafe { hk::hsf_mo_rmsnorm_fwd(p(x), p(w), p(y), i(rows, "rows")?, i(dim, "dim")?, eps) }, "hsf_mo_rmsnorm_fwd"))
    }
    fn rmsnorm_bwd(&self, x: DPtr, w: DPtr, dy: DPtr, dx: DPtr, rows: usize, dim: usize, eps: f32, acc: bool) -> BResult {
        self.t("hsf_mo_rmsnorm_bwd", || rc(unsafe { hk::hsf_mo_rmsnorm_bwd(p(x), p(w), p(dy), p(dx), i(rows, "rows")?, i(dim, "dim")?, eps, acc as i32) }, "hsf_mo_rmsnorm_bwd"))
    }
    fn headnorm_rope_fwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, out: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult {
        self.t("hsf_mo_headnorm_rope_fwd", || rc(
            unsafe {
                hk::hsf_mo_headnorm_rope_fwd(p(raw), p(w), p(cos), p(sin), p(out), i(tokens, "tokens")?, i(heads, "heads")?, i(hd, "hd")?, i(seq, "seq")?, eps)
            },
            "hsf_mo_headnorm_rope_fwd",
        ))
    }
    fn headnorm_rope_bwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, dout: DPtr, draw: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult {
        self.t("hsf_mo_headnorm_rope_bwd", || rc(
            unsafe {
                hk::hsf_mo_headnorm_rope_bwd(
                    p(raw), p(w), p(cos), p(sin), p(dout), p(draw), i(tokens, "tokens")?, i(heads, "heads")?, i(hd, "hd")?, i(seq, "seq")?, eps,
                )
            },
            "hsf_mo_headnorm_rope_bwd",
        ))
    }
    fn add_bias(&self, y: DPtr, b: DPtr, rows: usize, dim: usize) -> BResult {
        self.t("hsf_mo_add_bias", || rc(unsafe { hk::hsf_mo_add_bias(p(y), p(b), i(rows, "rows")?, i(dim, "dim")?) }, "hsf_mo_add_bias"))
    }
    fn swiglu_fwd(&self, g: DPtr, u: DPtr, act: DPtr, n: usize) -> BResult {
        self.t("hsf_mo_swiglu_fwd", || rc(unsafe { hk::hsf_mo_swiglu_fwd(p(g), p(u), p(act), n as i64) }, "hsf_mo_swiglu_fwd"))
    }
    fn swiglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult {
        self.t("hsf_mo_swiglu_bwd", || rc(unsafe { hk::hsf_mo_swiglu_bwd(p(dact), p(g), p(u), p(dg), p(du), n as i64) }, "hsf_mo_swiglu_bwd"))
    }
    fn lm_logits(&self, hn: DPtr, w: DPtr, logits: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize) -> BResult {
        self.t("hsf_mo_lm_logits", || rc(
            unsafe { hk::hsf_mo_lm_logits(p(hn), p(w), p(logits), p(scratch), i(rows, "rows")?, i(hidden, "hidden")?, i(vocab, "vocab")?) },
            "hsf_mo_lm_logits",
        ))
    }
    fn lm_dx(&self, dlogits: DPtr, w: DPtr, dhn: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize, acc: bool) -> BResult {
        self.t("hsf_mo_lm_dx", || rc(
            unsafe { hk::hsf_mo_lm_dx(p(dlogits), p(w), p(dhn), p(scratch), i(rows, "rows")?, i(hidden, "hidden")?, i(vocab, "vocab")?, acc as i32) },
            "hsf_mo_lm_dx",
        ))
    }
    fn ce_rows(&self, logits: DPtr, targets: DPtr, weights: DPtr, lse: DPtr, logp: DPtr, rows: usize, vocab: usize, write_grad: bool) -> BResult {
        self.t("hsf_mo_ce_rows", || rc(
            unsafe { hk::hsf_mo_ce_rows(p(logits), p(targets), p(weights), p(lse), p(logp), i(rows, "rows")?, i(vocab, "vocab")?, write_grad as i32) },
            "hsf_mo_ce_rows",
        ))
    }
    fn sumsq(&self, x: DPtr, n: usize, scratch: DPtr) -> BResult<f64> {
        let mut out = 0.0f64;
        self.t("hsf_mo_sumsq", || rc(unsafe { hk::hsf_mo_sumsq(p(x), n as i64, p(scratch), &mut out) }, "hsf_mo_sumsq"))?;
        Ok(out)
    }
    fn adamw(&self, pp: DPtr, g: DPtr, m: DPtr, v: DPtr, n: usize, a: &AdamArgs) -> BResult {
        self.t("hsf_mo_adamw", || rc(
            unsafe { hk::hsf_mo_adamw(p(pp), p(g), p(m), p(v), n as i64, a.lr, a.beta1, a.beta2, a.eps, a.weight_decay, a.bc1, a.bc2, a.gscale) },
            "hsf_mo_adamw",
        ))
    }

    fn rope_norm_q(&self, x: DPtr, stride: usize, b: &AttnBatchDev, nh: usize, hd: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult {
        let hb = hbatch(b)?;
        self.t("hsf_rope_norm_inplace", || rc(unsafe { dg::hsf_rope_norm_inplace(p(x), stride as i64, &hb, i(nh, "nh")?, i(hd, "hd")?, p(w), eps, p(inv_freq)) }, "hsf_rope_norm_inplace"))
    }
    fn kv_append(&self, c: &KvDev, b: &AttnBatchDev, k: DPtr, ks: usize, v: DPtr, vs: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult {
        let (hc, hb) = (hkv(c)?, hbatch(b)?);
        self.t("hsf_kv_append", || rc(unsafe { dg::hsf_kv_append(&hc, &hb, p(k), ks as i64, p(v), vs as i64, p(w), eps, p(inv_freq)) }, "hsf_kv_append"))
    }
    fn kv_copy_pages(&self, c: &KvDev, src: DPtr, dst: DPtr, n: usize) -> BResult {
        let hc = hkv(c)?;
        self.t("hsf_kv_copy_pages", || rc(unsafe { dg::hsf_kv_copy_pages(&hc, p(src), p(dst), i(n, "n")?) }, "hsf_kv_copy_pages"))
    }
    fn attn_splits(&self, n_q: usize, nh: usize, nkv: usize, max_kv: usize) -> usize {
        let s = unsafe { dg::hsf_attn_pick_splits(n_q as i32, nh as i32, nkv as i32, max_kv.min(i32::MAX as usize) as i32) };
        s.max(1) as usize
    }
    fn attn_ws_bytes(&self, n_q: usize, nh: usize, hd: usize, splits: usize) -> usize {
        unsafe { dg::hsf_attn_workspace_bytes(n_q as i32, nh as i32, hd as i32, splits as i32) as usize }
    }
    fn attn_decode(
        &self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32, splits: usize, ws: DPtr, ws_bytes: usize,
    ) -> BResult {
        let (hc, hb) = (hkv(c)?, hbatch(b)?);
        self.t("hsf_attn_decode", || rc(
            unsafe {
                dg::hsf_attn_decode(&hc, &hb, p(q), qs as i64, p(out), os as i64, std::ptr::null_mut(), i(nh, "nh")?, scale, i(splits, "splits")?, p(ws), ws_bytes as u64)
            },
            "hsf_attn_decode",
        ))
    }
    fn attn_prefill(&self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32) -> BResult {
        let (hc, hb) = (hkv(c)?, hbatch(b)?);
        self.t("hsf_attn_prefill", || rc(
            unsafe { dg::hsf_attn_prefill(&hc, &hb, p(q), qs as i64, p(out), os as i64, std::ptr::null_mut(), i(nh, "nh")?, scale) },
            "hsf_attn_prefill",
        ))
    }
    fn sample(
        &self, logits: DPtr, stride: usize, rows: usize, vocab: usize, sp: &SampleArgs, hist: DPtr, hstride: usize, hist_len: DPtr, stream: DPtr,
        step: DPtr, tok: DPtr, lp: DPtr,
    ) -> BResult {
        let hp = dg::HsfSampleParams::new(sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.repetition_penalty, sp.seed);
        self.t("hsf_sample", || rc(
            unsafe {
                dg::hsf_sample(
                    p(logits), stride as i64, i(rows, "rows")?, i(vocab, "vocab")?, &hp, p(hist), i(hstride, "hstride")?, p(hist_len), p(stream), p(step),
                    p(tok), p(lp), std::ptr::null_mut(), std::ptr::null_mut(), 1024,
                )
            },
            "hsf_sample",
        ))
    }

    // ---- generation: fused decode op + CUDA Graphs (generation agent) ----
    fn rope_append(
        &self, q: DPtr, qs: usize, b: &AttnBatchDev, nh: usize, hd: usize, qw: DPtr, c: &KvDev, k: DPtr, ks: usize, v: DPtr, vs: usize, kw: DPtr,
        eps: f32, inv_freq: DPtr,
    ) -> BResult {
        let _ = hd; // carried by the cache descriptor
        let (hc, hb) = (hkv(c)?, hbatch(b)?);
        self.t("hsf_rope_append", || rc(
            unsafe { dg::hsf_rope_append(p(q), qs as i64, i(nh, "nh")?, p(qw), &hc, &hb, p(k), ks as i64, p(v), vs as i64, p(kw), eps, p(inv_freq)) },
            "hsf_rope_append",
        ))
    }
    fn graphs_supported(&self) -> bool {
        // HSF_PROF synchronizes inside every op (not capturable); HSF_STREAMS=0 keeps the legacy stream.
        self.prof.is_none() && std::env::var("HSF_STREAMS").map(|v| v != "0").unwrap_or(true)
    }
    fn graph_begin(&self) -> BResult<bool> {
        match unsafe { dg::hsf_graph_begin() } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err("cudaStreamBeginCapture failed".into()),
        }
    }
    fn graph_end(&self) -> BResult<u64> {
        Ok(unsafe { dg::hsf_graph_end() })
    }
    fn graph_launch(&self, g: u64) -> BResult {
        rc(unsafe { dg::hsf_graph_launch(g) }, "cudaGraphLaunch")
    }
    fn graph_free(&self, g: u64) {
        unsafe { dg::hsf_graph_free(g) }
    }
    // ---- end generation block ----

    fn ds_sinkhorn_mhc_fwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, scale: [f32; 3], sublayer_out: DPtr, sub_in_out: DPtr, streams_out: DPtr, h_pre_out: DPtr,
        h_post_inout: DPtr, h_res_inout: DPtr, seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult {
        self.t("hsf_ds_sinkhorn_mhc_fwd", || rc(
            unsafe {
                hk::hsf_ds_sinkhorn_mhc_fwd(
                    p(streams), p(proj), p(base), scale[0], scale[1], scale[2], p(sublayer_out), p(sub_in_out), p(streams_out), p(h_pre_out),
                    p(h_post_inout), p(h_res_inout), i(seq, "seq")?, i(hc_mult, "hc_mult")?, i(hidden, "hidden")?, i(sinkhorn_iters, "sinkhorn_iters")?,
                    eps,
                )
            },
            "hsf_ds_sinkhorn_mhc_fwd",
        ))
    }

    fn ds_route_sqrtsoftplus(
        &self, logits: DPtr, bias: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, n_experts: usize, top_k: usize,
        norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        self.t("hsf_ds_route_sqrtsoftplus", || rc(
            unsafe {
                hk::hsf_ds_route_sqrtsoftplus(
                    p(logits), p(bias), p(scores_out), p(topk_idx), p(topk_weights), i(tokens, "tokens")?, i(n_experts, "n_experts")?,
                    i(top_k, "top_k")?, norm_topk_prob as i32, routed_scaling_factor,
                )
            },
            "hsf_ds_route_sqrtsoftplus",
        ))
    }

    fn ds_route_hash(
        &self, logits: DPtr, token_ids: DPtr, tid2eid: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, vocab_size: usize,
        n_experts: usize, top_k: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        self.t("hsf_ds_route_hash", || rc(
            unsafe {
                hk::hsf_ds_route_hash(
                    p(logits), p(token_ids), p(tid2eid), p(scores_out), p(topk_idx), p(topk_weights), i(tokens, "tokens")?, i(vocab_size, "vocab_size")?,
                    i(n_experts, "n_experts")?, i(top_k, "top_k")?, norm_topk_prob as i32, routed_scaling_factor,
                )
            },
            "hsf_ds_route_hash",
        ))
    }

    fn ds_csa_attn_fwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, sparse_idx: DPtr, sparse_len: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
        index_topk: usize, scale: f32,
    ) -> BResult {
        self.t("hsf_ds_csa_attn_fwd", || rc(
            unsafe {
                hk::hsf_ds_csa_attn_fwd(
                    p(q_nope), p(q_rope), p(k_nope), p(k_pe), p(v), p(sparse_idx), p(sparse_len), p(out), p(lse_out), i(n_q, "n_q")?,
                    i(total_kv, "total_kv")?, i(start_pos, "start_pos")?, i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?, i(nope_dim, "nope_dim")?,
                    i(rope_dim, "rope_dim")?, i(v_dim, "v_dim")?, i(index_topk, "index_topk")?, scale,
                )
            },
            "hsf_ds_csa_attn_fwd",
        ))
    }

    fn ds_sinkhorn_mhc_bwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, norm_x: DPtr, scale: [f32; 3], sublayer_out: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre_in: DPtr, h_post_in: DPtr, h_res_in: DPtr, dx_streams: DPtr, dsub_out: DPtr, dproj_out: DPtr, dbase: DPtr, dfn: DPtr, dscale: DPtr,
        seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult {
        self.t("hsf_ds_sinkhorn_mhc_bwd", || rc(
            unsafe {
                hk::hsf_ds_sinkhorn_mhc_bwd(
                    p(streams), p(proj), p(base), p(norm_x), scale[0], scale[1], scale[2], p(sublayer_out), p(dstreams_out), p(dsub_in),
                    p(h_pre_in), p(h_post_in), p(h_res_in), p(dx_streams), p(dsub_out), p(dproj_out), p(dbase), p(dfn), p(dscale),
                    i(seq, "seq")?, i(hc_mult, "hc_mult")?, i(hidden, "hidden")?, i(sinkhorn_iters, "sinkhorn_iters")?, eps,
                )
            },
            "hsf_ds_sinkhorn_mhc_bwd",
        ))
    }

    fn ds_csa_attn_bwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, sparse_idx: DPtr, sparse_len: DPtr,
        dq_nope: DPtr, dq_rope: DPtr, dk_nope: DPtr, dk_pe: DPtr, dv: DPtr, n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize,
        n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, index_topk: usize, scale: f32,
    ) -> BResult {
        self.t("hsf_ds_csa_attn_bwd", || rc(
            unsafe {
                hk::hsf_ds_csa_attn_bwd(
                    p(q_nope), p(q_rope), p(k_nope), p(k_pe), p(v), p(out), p(lse), p(dout), p(sparse_idx), p(sparse_len),
                    p(dq_nope), p(dq_rope), p(dk_nope), p(dk_pe), p(dv),
                    i(n_q, "n_q")?, i(total_kv, "total_kv")?, i(start_pos, "start_pos")?, i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?,
                    i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?, i(v_dim, "v_dim")?, i(index_topk, "index_topk")?, scale,
                )
            },
            "hsf_ds_csa_attn_bwd",
        ))
    }
    fn ds_swiglu_clamped_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize, limit: f32) -> BResult {
        if n == 0 {
            return Ok(());
        }
        self.t("hsf_ds_swiglu_clamped_fwd", || rc(
            unsafe { hk::hsf_ds_swiglu_clamped_fwd(p(g), p(u), p(out), n as i64, limit) },
            "hsf_ds_swiglu_clamped_fwd",
        ))
    }
    fn ds_swiglu_clamped_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize, limit: f32) -> BResult {
        if n == 0 {
            return Ok(());
        }
        self.t("hsf_ds_swiglu_clamped_bwd", || rc(
            unsafe { hk::hsf_ds_swiglu_clamped_bwd(p(dact), p(g), p(u), p(dg), p(du), n as i64, limit) },
            "hsf_ds_swiglu_clamped_bwd",
        ))
    }
    fn ds_axpy(&self, x: DPtr, y: DPtr, n: usize, alpha: f32) -> BResult {
        if n == 0 || alpha == 0.0 {
            return Ok(());
        }
        self.t("hsf_ds_axpy", || rc(
            unsafe { hk::hsf_ds_axpy(p(x), p(y), n as i64, alpha) },
            "hsf_ds_axpy",
        ))
    }
    fn ds_rope_interleaved_split(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult {
        if n_tok == 0 || n_heads == 0 {
            return Ok(());
        }
        self.t("hsf_ds_rope_interleaved_split", || rc(
            unsafe {
                hk::hsf_ds_rope_interleaved_split(
                    p(src), p(inv_freq), p(nope_out), p(rope_out),
                    i(n_tok, "n_tok")?, i(n_heads, "n_heads")?, i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?, i(start_pos, "start_pos")?,
                )
            },
            "hsf_ds_rope_interleaved_split",
        ))
    }
    fn ds_attn_sink_rope_bwd(
        &self, ctx: DPtr, lse: DPtr, attn_sink: DPtr, inv_freq: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult {
        if n_tok == 0 || n_heads == 0 {
            return Ok(());
        }
        self.t("hsf_ds_attn_sink_rope_bwd", || rc(
            unsafe {
                hk::hsf_ds_attn_sink_rope_bwd(
                    p(ctx), p(lse), p(attn_sink), p(inv_freq),
                    i(n_tok, "n_tok")?, i(n_heads, "n_heads")?, i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?, i(start_pos, "start_pos")?,
                )
            },
            "hsf_ds_attn_sink_rope_bwd",
        ))
    }
    fn ds_copy_2d(&self, src: DPtr, dst: DPtr, rows: usize, cols: usize, src_stride: usize, dst_stride: usize) -> BResult {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        self.t("hsf_ds_copy_2d", || rc(
            unsafe {
                hk::hsf_ds_copy_2d(
                    p(src), p(dst), i(rows, "rows")?, i(cols, "cols")?, i(src_stride, "src_stride")?, i(dst_stride, "dst_stride")?,
                )
            },
            "hsf_ds_copy_2d",
        ))
    }
    fn ds_gather_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_out: usize, dim: usize) -> BResult {
        if n_out == 0 || dim == 0 {
            return Ok(());
        }
        self.t("hsf_ds_gather_rows", || rc(
            unsafe { hk::hsf_ds_gather_rows(p(src), p(indices), p(weights), p(dst), i(n_out, "n_out")?, i(dim, "dim")?) },
            "hsf_ds_gather_rows",
        ))
    }
    fn ds_scatter_add_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_in: usize, dim: usize) -> BResult {
        if n_in == 0 || dim == 0 {
            return Ok(());
        }
        self.t("hsf_ds_scatter_add_rows", || rc(
            unsafe { hk::hsf_ds_scatter_add_rows(p(src), p(indices), p(weights), p(dst), i(n_in, "n_in")?, i(dim, "dim")?) },
            "hsf_ds_scatter_add_rows",
        ))
    }
    fn ds_row_dot_gather(&self, a: DPtr, indices: DPtr, b: DPtr, out: DPtr, n_in: usize, dim: usize) -> BResult {
        if n_in == 0 {
            return Ok(());
        }
        self.t("hsf_ds_row_dot_gather", || rc(
            unsafe { hk::hsf_ds_row_dot_gather(p(a), p(indices), p(b), p(out), i(n_in, "n_in")?, i(dim, "dim")?) },
            "hsf_ds_row_dot_gather",
        ))
    }
    fn ds_mhc_mix(
        &self, streams: DPtr, h_pre: DPtr, h_post: DPtr, h_res: DPtr, y: DPtr,
        sub_in: DPtr, streams_out: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult {
        if n_tok == 0 || hidden == 0 {
            return Ok(());
        }
        self.t("hsf_ds_mhc_mix", || rc(
            unsafe {
                hk::hsf_ds_mhc_mix(
                    p(streams), p(h_pre), p(h_post), p(h_res), p(y), p(sub_in), p(streams_out),
                    i(n_tok, "n_tok")?, i(m, "m")?, i(hidden, "hidden")?,
                )
            },
            "hsf_ds_mhc_mix",
        ))
    }
    fn ds_indexer_q_prep(
        &self, qi: DPtr, inv_freq: DPtr, n_tok: usize, ih: usize, id: usize, rope_dim: usize, start_pos: usize, qsim: bool,
    ) -> BResult {
        if n_tok == 0 || ih == 0 {
            return Ok(());
        }
        self.t("hsf_ds_indexer_q_prep", || rc(
            unsafe {
                hk::hsf_ds_indexer_q_prep(
                    p(qi), p(inv_freq), i(n_tok, "n_tok")?, i(ih, "ih")?, i(id, "id")?, i(rope_dim, "rope_dim")?, i(start_pos, "start_pos")?, qsim as i32,
                )
            },
            "hsf_ds_indexer_q_prep",
        ))
    }
    fn ds_indexer_scores(
        &self, qi: DPtr, wi: DPtr, k_idx: DPtr, scores_out: DPtr,
        t_start: usize, n_tok: usize, cr: usize, ih: usize, id: usize, max_comp: usize, wscale: f32,
    ) -> BResult {
        if n_tok <= t_start || max_comp == 0 {
            return Ok(());
        }
        self.t("hsf_ds_indexer_scores", || rc(
            unsafe {
                hk::hsf_ds_indexer_scores(
                    p(qi), p(wi), p(k_idx), p(scores_out),
                    i(t_start, "t_start")?, i(n_tok, "n_tok")?, i(cr, "cr")?, i(ih, "ih")?, i(id, "id")?, i(max_comp, "max_comp")?, wscale,
                )
            },
            "hsf_ds_indexer_scores",
        ))
    }
    fn ds_mhc_bwd_mix(
        &self, streams: DPtr, y: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre: DPtr, h_res: DPtr, dstreams_in: DPtr,
        dh_pre: DPtr, dh_post: DPtr, dh_res: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult {
        if n_tok == 0 {
            return Ok(());
        }
        self.t("hsf_ds_mhc_bwd_mix", || rc(
            unsafe {
                hk::hsf_ds_mhc_bwd_mix(
                    p(streams), p(y), p(dstreams_out), p(dsub_in), p(h_pre), p(h_res), p(dstreams_in),
                    p(dh_pre), p(dh_post), p(dh_res), i(n_tok, "n_tok")?, i(m, "m")?, i(hidden, "hidden")?,
                )
            },
            "hsf_ds_mhc_bwd_mix",
        ))
    }
    fn ds_rope_interleaved_merge(
        &self, nope: DPtr, rope: DPtr, inv_freq: DPtr, dst: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize, inverse: bool, acc: bool,
    ) -> BResult {
        if n_tok == 0 || n_heads == 0 {
            return Ok(());
        }
        self.t("hsf_ds_rope_interleaved_merge", || rc(
            unsafe {
                hk::hsf_ds_rope_interleaved_merge(
                    p(nope), p(rope), p(inv_freq), p(dst),
                    i(n_tok, "n_tok")?, i(n_heads, "n_heads")?, i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?,
                    i(start_pos, "start_pos")?, i32::from(inverse), i32::from(acc),
                )
            },
            "hsf_ds_rope_interleaved_merge",
        ))
    }
    fn ds_v3_route(
        &self, logits: DPtr, bias: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize, n_group: usize, topk_group: usize,
        scoring: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        if tokens == 0 {
            return Ok(());
        }
        self.t("hsf_ds_v3_route", || rc(
            unsafe {
                hk::hsf_ds_v3_route(
                    p(logits), p(bias), p(topk_idx), p(topk_weights),
                    i(tokens, "tokens")?, i(n_experts, "n_experts")?, i(top_k, "top_k")?,
                    i(n_group, "n_group")?, i(topk_group, "topk_group")?,
                    i(scoring, "scoring")?, i32::from(norm_topk_prob), routed_scaling_factor,
                )
            },
            "hsf_ds_v3_route",
        ))
    }
    fn ds_argmax(&self, logits: DPtr, out_idx: DPtr, vocab: usize) -> BResult {
        self.t("hsf_ds_argmax", || rc(
            unsafe { hk::hsf_ds_argmax(p(logits), p(out_idx), i(vocab, "vocab")?) },
            "hsf_ds_argmax",
        ))
    }
    fn mxfp4_moe_gate_up_swiglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize, limit: f32,
    ) -> BResult {
        self.t("hsf_mxfp4_moe_gu_dec", || rc(
            unsafe {
                hk::hsf_mxfp4_moe_gate_up_swiglu_decode(
                    p(x), p(gate_codes), p(gate_scales), p(up_codes), p(up_scales),
                    p(topk_idx), p(act_out),
                    i(hidden, "hidden")?, i(inter, "inter")?, i(top_k, "top_k")?, limit,
                )
            },
            "hsf_mxfp4_moe_gate_up_swiglu_decode",
        ))
    }
    fn mxfp4_moe_down_reduce_decode(
        &self, act: DPtr, down_codes: DPtr, down_scales: DPtr,
        topk_idx: DPtr, topk_w: DPtr, y: DPtr, hidden: usize, inter: usize, top_k: usize, acc: bool,
    ) -> BResult {
        self.t("hsf_mxfp4_moe_dn_dec", || rc(
            unsafe {
                hk::hsf_mxfp4_moe_down_reduce_decode(
                    p(act), p(down_codes), p(down_scales), p(topk_idx), p(topk_w), p(y),
                    i(hidden, "hidden")?, i(inter, "inter")?, i(top_k, "top_k")?, i32::from(acc),
                )
            },
            "hsf_mxfp4_moe_down_reduce_decode",
        ))
    }
    fn gemma_geglu_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize) -> BResult {
        if n == 0 { return Ok(()); }
        self.t("hsf_gemma_geglu_fwd", || rc(
            unsafe { hk::hsf_gemma_geglu_fwd(p(g), p(u), p(out), n as i64) },
            "hsf_gemma_geglu_fwd",
        ))
    }
    fn gemma_geglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult {
        if n == 0 { return Ok(()); }
        self.t("hsf_gemma_geglu_bwd", || rc(
            unsafe { hk::hsf_gemma_geglu_bwd(p(dact), p(g), p(u), p(dg), p(du), n as i64) },
            "hsf_gemma_geglu_bwd",
        ))
    }
    fn gemma_softcap_fwd(&self, x: DPtr, n: usize, cap: f32) -> BResult {
        if n == 0 { return Ok(()); }
        self.t("hsf_gemma_softcap_fwd", || rc(
            unsafe { hk::hsf_gemma_softcap_fwd(p(x), n as i64, cap) },
            "hsf_gemma_softcap_fwd",
        ))
    }
    fn gemma_softcap_bwd(&self, pre_cap: DPtr, dy: DPtr, dx: DPtr, n: usize, cap: f32) -> BResult {
        if n == 0 { return Ok(()); }
        self.t("hsf_gemma_softcap_bwd", || rc(
            unsafe { hk::hsf_gemma_softcap_bwd(p(pre_cap), p(dy), p(dx), n as i64, cap) },
            "hsf_gemma_softcap_bwd",
        ))
    }
    fn gemma_attn_fwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if n_q == 0 { return Ok(()); }
        self.t("hsf_gemma_attn_fwd", || rc(
            unsafe {
                hk::hsf_gemma_attn_fwd(
                    p(q), p(k), p(v), p(out), p(lse_out),
                    i(n_q, "n_q")?, i(total_kv, "total_kv")?, i(start_pos, "start_pos")?,
                    i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?, i(head_dim, "head_dim")?,
                    scale, i(sliding_window, "sliding_window")?, softcap,
                )
            },
            "hsf_gemma_attn_fwd",
        ))
    }
    fn gemma_attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr,
        dq: DPtr, dk: DPtr, dv: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if n_q == 0 { return Ok(()); }
        self.t("hsf_gemma_attn_bwd", || rc(
            unsafe {
                hk::hsf_gemma_attn_bwd(
                    p(q), p(k), p(v), p(out), p(lse), p(dout), p(dq), p(dk), p(dv),
                    i(n_q, "n_q")?, i(total_kv, "total_kv")?, i(start_pos, "start_pos")?,
                    i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?, i(head_dim, "head_dim")?,
                    scale, i(sliding_window, "sliding_window")?, softcap,
                )
            },
            "hsf_gemma_attn_bwd",
        ))
    }
    fn gemma_rmsnorm_add_fwd(
        &self, x: DPtr, w: DPtr, residual: DPtr, rows: usize, dim: usize, eps: f32, post_scale: f32,
    ) -> BResult {
        if rows == 0 { return Ok(()); }
        self.t("hsf_gemma_rmsnorm_add", || rc(
            unsafe {
                hk::hsf_gemma_rmsnorm_add_fwd(p(x), p(w), p(residual), i(rows, "rows")?, i(dim, "dim")?, eps, post_scale)
            },
            "hsf_gemma_rmsnorm_add_fwd",
        ))
    }
    fn mxfp4_gate_up_geglu_fwd(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        out: DPtr, m: usize, n: usize, k: usize,
    ) -> BResult {
        if m == 0 || n == 0 { return Ok(()); }
        self.t("mxfp4_gate_up_geglu", || rc(
            unsafe {
                hk::hsf_mxfp4_gate_up_geglu_fwd(
                    p(x), p(gate_codes), p(gate_scales), p(up_codes), p(up_scales), p(out), i(m, "m")?, i(n, "n")?, i(k, "k")?,
                )
            },
            "hsf_mxfp4_gate_up_geglu_fwd",
        ))
    }
    fn gemma_route_fwd(
        &self, logits: DPtr, per_expert_scale: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize,
    ) -> BResult {
        if tokens == 0 { return Ok(()); }
        self.t("hsf_gemma_route_fwd", || rc(
            unsafe {
                hk::hsf_gemma_route_fwd(
                    p(logits), p(per_expert_scale), p(topk_idx), p(topk_weights),
                    i(tokens, "tokens")?, i(n_experts, "n_experts")?, i(top_k, "top_k")?,
                )
            },
            "hsf_gemma_route_fwd",
        ))
    }
    fn mxfp4_moe_gate_up_geglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize,
    ) -> BResult {
        if inter == 0 || top_k == 0 { return Ok(()); }
        self.t("mxfp4_moe_geglu_dec", || rc(
            unsafe {
                hk::hsf_mxfp4_moe_gate_up_geglu_decode(
                    p(x), p(gate_codes), p(gate_scales), p(up_codes), p(up_scales), p(topk_idx),
                    p(act_out), i(hidden, "hidden")?, i(inter, "inter")?, i(top_k, "top_k")?,
                )
            },
            "hsf_mxfp4_moe_gate_up_geglu_decode",
        ))
    }
    fn gemma_kv_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_cache: DPtr, v_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult {
        self.t("hsf_gemma_kv_scatter", || rc(
            unsafe {
                hk::hsf_gemma_kv_scatter_pos(p(k_src), p(v_src), p(k_cache), p(v_cache), p(d_pos), i(row_elems, "row_elems")?)
            },
            "hsf_gemma_kv_scatter_pos",
        ))
    }
    fn gemma_attn_decode_pos(
        &self, q: DPtr, k_cache: DPtr, v_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        self.t("hsf_gemma_attn_pos", || rc(
            unsafe {
                hk::hsf_gemma_attn_decode_pos(
                    p(q), p(k_cache), p(v_cache), p(out), p(d_pos),
                    i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?, i(head_dim, "head_dim")?,
                    scale, i(sliding_window, "sliding_window")?, softcap,
                )
            },
            "hsf_gemma_attn_decode_pos",
        ))
    }
    fn ds_rope_interleaved_split_pos(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_heads: usize, nope_dim: usize, rope_dim: usize, d_pos: DPtr, cs_scale: f32,
    ) -> BResult {
        self.t("hsf_ds_rope_pos", || rc(
            unsafe {
                hk::hsf_ds_rope_interleaved_split_pos(
                    p(src), p(inv_freq), p(nope_out), p(rope_out),
                    i(n_heads, "n_heads")?, i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?,
                    p(d_pos), cs_scale,
                )
            },
            "hsf_ds_rope_interleaved_split_pos",
        ))
    }
    fn ds_mla_kv_scatter_pos(
        &self, kvb_src: DPtr, k_pe_src: DPtr, kn_cache: DPtr, kp_cache: DPtr, v_cache: DPtr,
        d_pos: DPtr, n_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
    ) -> BResult {
        self.t("hsf_ds_kv_scatter", || rc(
            unsafe {
                hk::hsf_ds_mla_kv_scatter_pos(
                    p(kvb_src), p(k_pe_src), p(kn_cache), p(kp_cache), p(v_cache), p(d_pos),
                    i(n_heads, "n_heads")?, i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?, i(v_dim, "v_dim")?,
                )
            },
            "hsf_ds_mla_kv_scatter_pos",
        ))
    }
    fn ds_mla_attn_decode_pos(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, scale: f32,
    ) -> BResult {
        self.t("hsf_ds_mla_attn_pos", || rc(
            unsafe {
                hk::hsf_ds_mla_attn_decode_pos(
                    p(q_nope), p(q_rope), p(k_nope), p(k_pe), p(v), p(out), p(d_pos),
                    i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?,
                    i(nope_dim, "nope_dim")?, i(rope_dim, "rope_dim")?, i(v_dim, "v_dim")?, scale,
                )
            },
            "hsf_ds_mla_attn_decode_pos",
        ))
    }
    fn kv_f32_to_fp8_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult {
        self.t("hsf_kv_fp8_scatter", || rc(
            unsafe {
                hk::hsf_kv_f32_to_fp8_scatter_pos(
                    p(k_src), p(v_src), p(k_fp8_cache), p(v_fp8_cache), p(d_pos), i(row_elems, "row_elems")?,
                )
            },
            "hsf_kv_f32_to_fp8_scatter_pos",
        ))
    }
    fn gemma_attn_decode_pos_fp8(
        &self, q: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        self.t("hsf_gemma_attn_fp8", || rc(
            unsafe {
                hk::hsf_gemma_attn_decode_pos_fp8(
                    p(q), p(k_fp8_cache), p(v_fp8_cache), p(out), p(d_pos),
                    i(n_heads, "n_heads")?, i(n_kv_heads, "n_kv_heads")?, i(head_dim, "head_dim")?,
                    scale, i(sliding_window, "sliding_window")?, softcap,
                )
            },
            "hsf_gemma_attn_decode_pos_fp8",
        ))
    }
}

fn hlora(l: &MoeLoraDev) -> BResult<hk::HsfMoeLora> {
    Ok(hk::HsfMoeLora {
        rank: i(l.r, "rank")?,
        scale: l.scale,
        a: l.a.map(|x| p::<f32>(x) as *const f32),
        b: l.b.map(|x| p::<f32>(x) as *const f32),
        ga: l.ga.map(p::<f32>),
        gb: l.gb.map(p::<f32>),
        a_stride: l.astride.map(|x| x as i64),
        b_stride: l.bstride.map(|x| x as i64),
    })
}

fn hkv(c: &KvDev) -> BResult<dg::HsfKvCache> {
    Ok(dg::HsfKvCache {
        k: p(c.k),
        v: p(c.v),
        block_table: p(c.block_table),
        bt_stride: i(c.bt_stride, "bt_stride")?,
        page_size: i(c.page_size, "page_size")?,
        n_kv_heads: i(c.n_kv_heads, "n_kv_heads")?,
        head_dim: i(c.head_dim, "head_dim")?,
        dtype: c.dtype.code(),
        reserved: 0,
    })
}

fn hbatch(b: &AttnBatchDev) -> BResult<dg::HsfAttnBatch> {
    Ok(dg::HsfAttnBatch {
        n_seqs: i(b.n_seqs, "n_seqs")?,
        n_q: i(b.n_q, "n_q")?,
        max_q: i(b.max_q, "max_q")?,
        reserved: 0,
        kv_len: p(b.kv_len),
        cu_q: p(b.cu_q),
    })
}
