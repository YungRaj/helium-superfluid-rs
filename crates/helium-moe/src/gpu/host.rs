//! CPU emulation of the device kernels with virtual devices (see [`super::backend`]).
//!
//! Semantics follow the CUDA kernels' contracts in full f32 (no bf16 rounding), reusing the CPU reference
//! helpers of [`crate::model`] where possible, so a trainer running on this backend must reproduce the
//! CPU reference model to f32 rounding. Strictness: every pointer argument must be inside a live
//! allocation of the current device (or of the stated device for peer copies); optional per-device
//! capacities emulate out-of-memory.

use super::backend::{AdamArgs, AttnBatchDev, BResult, Backend, DPtr, DStream, KvDev, MoeDev, MoeLoraDev, Pod, SampleArgs};
use crate::model::{rmsnorm_rows, rmsnorm_rows_bwd, rope_apply, rope_apply_bwd, route};
use crate::mxfp4::{dequant_range as mxfp4_dequant_range, MXFP4_BLOCK};
use crate::nf4::dequant_range;
use crate::st::bf16_to_f32;
use crate::weights::WeightQuantFormat;
use helium_kernels::sgemm;
use std::alloc::Layout;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

struct Alloc {
    len: usize,
    dev: usize,
    layout: Layout,
}

/// Saved MoE forward state (stands in for the device workspace contents).
struct MoeCache {
    probs: Vec<f32>,
    sel: Vec<usize>,
    wts: Vec<f32>,
    /// per expert: (tokens, slots, g, u, act, y)
    experts: Vec<Option<(Vec<usize>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>>,
    x: Vec<f32>,
}

/// Host emulation backend with `n` virtual devices.
pub struct HostBackend {
    cur: Cell<usize>,
    caps: Vec<u64>,
    used: RefCell<Vec<u64>>,
    peak: RefCell<Vec<u64>>,
    allocs: RefCell<BTreeMap<u64, Alloc>>,
    moe: RefCell<HashMap<u64, MoeCache>>,
    /// Number of cross-device copies performed (for tests).
    pub peer_copies: Cell<usize>,
    /// Stream emulation (see [`HostBackend::with_stream_emulation`]).
    sched: RefCell<Option<Sched>>,
    cur_stream: Cell<usize>,
    in_exec: Cell<bool>,
}

type HostOp = Box<dyn FnOnce(&HostBackend) -> BResult>;

enum Item {
    Op(HostOp),
    /// Wait until stream `.0` has executed `.1` items.
    Wait(usize, usize),
}

/// Deferred per-stream queues (stream s = device s - 1; 0 = legacy = immediate). Execution interleaves the
/// runnable streams pseudo-randomly, so a missing cross-stream dependency produces wrong results in tests.
struct Sched {
    queues: Vec<std::collections::VecDeque<Item>>,
    posted: Vec<usize>,
    done: Vec<usize>,
    rng: u64,
    err: Option<String>,
    ops: usize,
}

impl HostBackend {
    /// `n_devices` virtual devices with unlimited memory.
    pub fn new(n_devices: usize) -> Self {
        Self::with_capacities(vec![u64::MAX / 4; n_devices.max(1)])
    }

    /// Virtual devices with the given capacities (bytes); allocations beyond them fail like cudaMalloc.
    pub fn with_capacities(caps: Vec<u64>) -> Self {
        let n = caps.len();
        Self {
            cur: Cell::new(0),
            caps,
            used: RefCell::new(vec![0; n]),
            peak: RefCell::new(vec![0; n]),
            allocs: RefCell::new(BTreeMap::new()),
            moe: RefCell::new(HashMap::new()),
            peer_copies: Cell::new(0),
            sched: RefCell::new(None),
            cur_stream: Cell::new(0),
            in_exec: Cell::new(false),
        }
    }

    /// Emulate one asynchronous stream per virtual device: every op is queued on the current device's stream
    /// and executed lazily in a pseudo-random interleaving (seeded) that only respects stream order and
    /// [`Backend::stream_wait`] dependencies; host-blocking calls (d2h, sumsq, stream_sync, sync, copy_peer,
    /// free) drain the needed queues. Results that depend on unsynchronized cross-stream ordering then differ
    /// from a sequential run, which is what the pipeline-schedule tests check.
    pub fn with_stream_emulation(mut self, seed: u64) -> Self {
        let n = self.caps.len() + 1;
        self.sched = RefCell::new(Some(Sched {
            queues: (0..n).map(|_| std::collections::VecDeque::new()).collect(),
            posted: vec![0; n],
            done: vec![0; n],
            rng: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
            err: None,
            ops: 0,
        }));
        self
    }

    /// Number of ops executed through the stream emulation.
    pub fn emulated_ops(&self) -> usize {
        self.sched.borrow().as_ref().map_or(0, |s| s.ops)
    }

    fn deferring(&self) -> bool {
        self.cur_stream.get() > 0 && !self.in_exec.get() && self.sched.borrow().is_some()
    }

    fn enqueue(&self, f: HostOp) -> BResult {
        let s = self.cur_stream.get();
        let mut g = self.sched.borrow_mut();
        let sc = g.as_mut().unwrap();
        sc.queues[s].push_back(Item::Op(f));
        sc.posted[s] += 1;
        Ok(())
    }

    /// Execute queued items until stream `target` is empty (None: all streams).
    fn flush(&self, target: Option<usize>) -> BResult {
        if self.in_exec.get() || self.sched.borrow().is_none() {
            return Ok(());
        }
        loop {
            let item = {
                let mut g = self.sched.borrow_mut();
                let sc = g.as_mut().unwrap();
                if let Some(t) = target {
                    if sc.queues[t].is_empty() {
                        break;
                    }
                }
                let runnable: Vec<usize> = (0..sc.queues.len())
                    .filter(|&s| match sc.queues[s].front() {
                        None => false,
                        Some(Item::Op(_)) => true,
                        Some(Item::Wait(o, n)) => sc.done[*o] >= *n,
                    })
                    .collect();
                if runnable.is_empty() {
                    if sc.queues.iter().any(|q| !q.is_empty()) {
                        return Err("stream emulation: deadlock (circular stream waits)".into());
                    }
                    break;
                }
                sc.rng ^= sc.rng << 13;
                sc.rng ^= sc.rng >> 7;
                sc.rng ^= sc.rng << 17;
                let s = runnable[(sc.rng % runnable.len() as u64) as usize];
                sc.done[s] += 1;
                (s, sc.queues[s].pop_front().unwrap())
            };
            let (s, item) = item;
            if let Item::Op(f) = item {
                // run in the issuing device's context (stream s belongs to device s - 1)
                let prev = self.cur.get();
                self.cur.set(s - 1);
                self.in_exec.set(true);
                let r = f(self);
                self.in_exec.set(false);
                self.cur.set(prev);
                let mut g = self.sched.borrow_mut();
                let sc = g.as_mut().unwrap();
                sc.ops += 1;
                if let (Err(e), None) = (r, &sc.err) {
                    sc.err = Some(e);
                }
            }
        }
        match self.sched.borrow_mut().as_mut().unwrap().err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn flush_current(&self) -> BResult {
        let s = self.cur_stream.get();
        self.flush(if s == 0 { None } else { Some(s) })
    }

    fn flush_all(&self) -> BResult {
        self.flush(None)
    }

    /// Bytes currently allocated on `dev`.
    pub fn used_bytes(&self, dev: usize) -> u64 {
        self.used.borrow()[dev]
    }

    /// Peak bytes allocated on `dev`.
    pub fn peak_bytes(&self, dev: usize) -> u64 {
        self.peak.borrow()[dev]
    }

    /// Number of live allocations.
    pub fn live_allocations(&self) -> usize {
        self.allocs.borrow().len()
    }

    fn locate(&self, p: DPtr, bytes: usize) -> BResult<usize> {
        if p == 0 {
            return Err("null device pointer".into());
        }
        let a = self.allocs.borrow();
        let (base, al) = a.range(..=p).next_back().ok_or_else(|| format!("pointer {p:#x} is not a device allocation"))?;
        if p + bytes as u64 > base + al.len as u64 {
            return Err(format!("access [{p:#x}, +{bytes}) overruns allocation [{base:#x}, +{})", al.len));
        }
        Ok(al.dev)
    }

    fn check(&self, p: DPtr, bytes: usize) -> BResult {
        let d = self.locate(p, bytes)?;
        if d != self.cur.get() {
            return Err(format!("pointer {p:#x} lives on device {d} but the current device is {}", self.cur.get()));
        }
        Ok(())
    }

    fn rd<T: Pod>(&self, p: DPtr, n: usize) -> BResult<Vec<T>> {
        let bytes = n * std::mem::size_of::<T>();
        let mut v = vec![T::default(); n];
        if n == 0 {
            return Ok(v);
        }
        self.check(p, bytes)?;
        // SAFETY: range checked against a live allocation; v has exactly `bytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(p as *const u8, v.as_mut_ptr() as *mut u8, bytes) };
        Ok(v)
    }

    fn wr<T: Pod>(&self, p: DPtr, v: &[T]) -> BResult {
        if v.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(v);
        self.check(p, bytes)?;
        // SAFETY: as in rd.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, p as *mut u8, bytes) };
        Ok(())
    }

    /// dst (+)= v.
    fn put(&self, p: DPtr, v: &[f32], acc: bool) -> BResult {
        if acc {
            let mut o = self.rd::<f32>(p, v.len())?;
            for (a, b) in o.iter_mut().zip(v) {
                *a += b;
            }
            self.wr(p, &o)
        } else {
            self.wr(p, v)
        }
    }

    fn deq(&self, codes: DPtr, scales: DPtr, out: usize, inp: usize) -> BResult<Vec<f32>> {
        if inp % 64 != 0 || out % 64 != 0 {
            return Err(format!("nf4: dims [{out}, {inp}] must be multiples of 64"));
        }
        let c = self.rd::<u8>(codes, out * inp / 2)?;
        let s = self.rd::<f32>(scales, out * inp / 64)?;
        let mut w = vec![0.0f32; out * inp];
        dequant_range(&c, &s, 0, out * inp, &mut w);
        Ok(w)
    }

    fn deq_mxfp4(&self, codes: DPtr, scales: DPtr, out: usize, inp: usize) -> BResult<Vec<f32>> {
        if inp == 0 || inp % MXFP4_BLOCK != 0 || out == 0 {
            return Err(format!("mxfp4: invalid dims [{out}, {inp}] (in must be non-zero multiple of 32)"));
        }
        let c = self.rd::<u8>(codes, out * inp / 2)?;
        let s = self.rd::<u8>(scales, out * inp / MXFP4_BLOCK)?;
        let mut w = vec![0.0f32; out * inp];
        mxfp4_dequant_range(&c, &s, 0, out * inp, &mut w);
        Ok(w)
    }

    fn bf16_mat(&self, p: DPtr, n: usize) -> BResult<Vec<f32>> {
        Ok(self.rd::<u16>(p, n)?.into_iter().map(bf16_to_f32).collect())
    }

    fn expert_w(&self, w: &MoeDev, e: usize) -> BResult<[Vec<f32>; 3]> {
        let (h, i) = (w.hidden as u64, w.inter as u64);
        let e = e as u64;
        match w.quant {
            WeightQuantFormat::Nf4 => {
                let (cb, sb) = (i * h / 2, i * h / 64 * 4);
                Ok([
                    self.deq(w.gate_codes + e * cb, w.gate_scales + e * sb, w.inter, w.hidden)?,
                    self.deq(w.up_codes + e * cb, w.up_scales + e * sb, w.inter, w.hidden)?,
                    self.deq(w.down_codes + e * cb, w.down_scales + e * sb, w.hidden, w.inter)?,
                ])
            }
            WeightQuantFormat::MxFp4 => {
                let (cb, sb) = (i * h / 2, i * h / MXFP4_BLOCK as u64);
                Ok([
                    self.deq_mxfp4(w.gate_codes + e * cb, w.gate_scales + e * sb, w.inter, w.hidden)?,
                    self.deq_mxfp4(w.up_codes + e * cb, w.up_scales + e * sb, w.inter, w.hidden)?,
                    self.deq_mxfp4(w.down_codes + e * cb, w.down_scales + e * sb, w.hidden, w.inter)?,
                ])
            }
        }
    }

    fn rope_tables(&self, cos: DPtr, sin: DPtr, seq: usize, half: usize) -> BResult<Option<(Vec<f32>, Vec<f32>)>> {
        if cos == 0 {
            return Ok(None);
        }
        Ok(Some((self.rd::<f32>(cos, seq * half)?, self.rd::<f32>(sin, seq * half)?)))
    }
}

impl Drop for HostBackend {
    fn drop(&mut self) {
        for (base, a) in std::mem::take(&mut *self.allocs.borrow_mut()) {
            // SAFETY: allocated in `alloc` with this layout.
            unsafe { std::alloc::dealloc(base as *mut u8, a.layout) };
        }
    }
}

fn mm(trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for v in c.iter_mut() {
            *v *= beta;
        }
        return;
    }
    sgemm(trans_a, trans_b, m, n, k, alpha, a, b, beta, c);
}

#[allow(clippy::too_many_arguments)]
impl Backend for HostBackend {
    fn name(&self) -> String {
        format!("host emulation ({} virtual devices)", self.caps.len())
    }
    fn is_exact(&self) -> bool {
        true
    }
    fn device_count(&self) -> usize {
        self.caps.len()
    }
    fn set_device(&self, dev: usize) -> BResult {
        if dev >= self.caps.len() {
            return Err(format!("set_device({dev}): only {} devices", self.caps.len()));
        }
        self.cur.set(dev);
        if self.sched.borrow().is_some() {
            self.cur_stream.set(dev + 1);
        }
        Ok(())
    }
    fn mem_info(&self, dev: usize) -> BResult<(u64, u64)> {
        let cap = *self.caps.get(dev).ok_or("mem_info: bad device")?;
        Ok((cap - self.used.borrow()[dev], cap))
    }
    fn alloc(&self, bytes: usize) -> BResult<DPtr> {
        let dev = self.cur.get();
        let len = bytes.max(4);
        if self.used.borrow()[dev] + len as u64 > self.caps[dev] {
            return Err(format!("out of memory on virtual device {dev}: {} + {len} > {}", self.used.borrow()[dev], self.caps[dev]));
        }
        let layout = Layout::from_size_align(len, 256).map_err(|e| e.to_string())?;
        // SAFETY: non-zero size layout.
        let p = unsafe { std::alloc::alloc(layout) };
        if p.is_null() {
            return Err("host allocation failed".into());
        }
        // garbage fill (like cudaMalloc) so tests catch reads of uninitialized buffers
        unsafe { std::ptr::write_bytes(p, 0xCD, len) };
        self.allocs.borrow_mut().insert(p as u64, Alloc { len, dev, layout });
        let mut u = self.used.borrow_mut();
        u[dev] += len as u64;
        let mut pk = self.peak.borrow_mut();
        pk[dev] = pk[dev].max(u[dev]);
        Ok(p as u64)
    }
    fn free(&self, p: DPtr) {
        let _ = self.flush_all();
        if let Some(a) = self.allocs.borrow_mut().remove(&p) {
            self.used.borrow_mut()[a.dev] -= a.len as u64;
            self.moe.borrow_mut().remove(&p);
            // SAFETY: allocated in `alloc` with this layout.
            unsafe { std::alloc::dealloc(p as *mut u8, a.layout) };
        }
    }
    fn h2d(&self, dst: DPtr, src: &[u8]) -> BResult {
        if self.deferring() { let v = src.to_vec(); return self.enqueue(Box::new(move |hb| hb.h2d(dst, &v))); }
        self.wr(dst, src)
    }
    fn d2h(&self, dst: &mut [u8], src: DPtr) -> BResult {
        self.flush_current()?;
        let v = self.rd::<u8>(src, dst.len())?;
        dst.copy_from_slice(&v);
        Ok(())
    }
    fn memset0(&self, p: DPtr, bytes: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.memset0(p, bytes))); }
        self.wr(p, &vec![0u8; bytes])
    }
    fn copy_d2d(&self, dst: DPtr, src: DPtr, bytes: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.copy_d2d(dst, src, bytes))); }
        let v = self.rd::<u8>(src, bytes)?;
        self.wr(dst, &v)
    }
    fn copy_peer(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult {
        self.flush_all()?;
        if self.locate(src, bytes)? != src_dev {
            return Err(format!("copy_peer: source {src:#x} is not on device {src_dev}"));
        }
        if self.locate(dst, bytes)? != dst_dev {
            return Err(format!("copy_peer: destination {dst:#x} is not on device {dst_dev}"));
        }
        if dst_dev != src_dev {
            self.peer_copies.set(self.peer_copies.get() + 1);
        }
        // SAFETY: both ranges checked against live allocations; distinct allocations or identical ranges.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes) };
        Ok(())
    }
    fn sync(&self) -> BResult {
        self.flush_all()?;
        Ok(())
    }

    fn nf4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.nf4_fwd(x, codes, scales, y, m, inp, out, acc))); }
        if m == 1 && out * inp >= 65_536 && inp % 64 == 0 && helium_kernels::metal_available() {
            let xv = self.rd::<f32>(x, inp)?;
            let cv = self.rd::<u8>(codes, out * (inp / 2))?;
            let sv = self.rd::<f32>(scales, out * (inp / 64))?;
            let mut yv = vec![0.0f32; out];
            if helium_kernels::metal_nf4_matvec(&xv, &cv, &sv, &mut yv, out, inp) {
                return self.put(y, &yv, acc);
            }
        }
        let w = self.deq(codes, scales, out, inp)?;
        let xv = self.rd::<f32>(x, m * inp)?;
        let mut yv = vec![0.0f32; m * out];
        mm(false, true, m, out, inp, 1.0, &xv, &w, 0.0, &mut yv);
        self.put(y, &yv, acc)
    }
    fn nf4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.nf4_bwd(dy, codes, scales, dx, m, inp, out, acc))); }
        let w = self.deq(codes, scales, out, inp)?;
        let dyv = self.rd::<f32>(dy, m * out)?;
        let mut dxv = vec![0.0f32; m * inp];
        mm(false, false, m, inp, out, 1.0, &dyv, &w, 0.0, &mut dxv);
        self.put(dx, &dxv, acc)
    }
    fn mxfp4_fwd(&self, x: DPtr, codes: DPtr, scales: DPtr, y: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.mxfp4_fwd(x, codes, scales, y, m, inp, out, acc))); }
        if m == 1 && out * inp >= 65_536 && inp % 32 == 0 && helium_kernels::metal_available() {
            let xv = self.rd::<f32>(x, inp)?;
            let cv = self.rd::<u8>(codes, out * (inp / 2))?;
            let sv = self.rd::<u8>(scales, out * (inp / 32))?;
            let mut yv = vec![0.0f32; out];
            if helium_kernels::metal_mxfp4_matvec(&xv, &cv, &sv, &mut yv, out, inp) {
                return self.put(y, &yv, acc);
            }
        }
        let w = self.deq_mxfp4(codes, scales, out, inp)?;
        let xv = self.rd::<f32>(x, m * inp)?;
        let mut yv = vec![0.0f32; m * out];
        mm(false, true, m, out, inp, 1.0, &xv, &w, 0.0, &mut yv);
        self.put(y, &yv, acc)
    }
    fn mxfp4_bwd(&self, dy: DPtr, codes: DPtr, scales: DPtr, dx: DPtr, m: usize, inp: usize, out: usize, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.mxfp4_bwd(dy, codes, scales, dx, m, inp, out, acc))); }
        let w = self.deq_mxfp4(codes, scales, out, inp)?;
        let dyv = self.rd::<f32>(dy, m * out)?;
        let mut dxv = vec![0.0f32; m * inp];
        mm(false, false, m, inp, out, 1.0, &dyv, &w, 0.0, &mut dxv);
        self.put(dx, &dxv, acc)
    }
    fn lora_fwd(&self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, y: DPtr, m: usize, inp: usize, out: usize, r: usize, scale: f32) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.lora_fwd(x, a, b, tmp, y, m, inp, out, r, scale))); }
        let (xv, av, bv) = (self.rd::<f32>(x, m * inp)?, self.rd::<f32>(a, r * inp)?, self.rd::<f32>(b, out * r)?);
        let mut t = vec![0.0f32; m * r];
        mm(false, true, m, r, inp, 1.0, &xv, &av, 0.0, &mut t);
        let mut yv = self.rd::<f32>(y, m * out)?;
        mm(false, true, m, out, r, scale, &t, &bv, 1.0, &mut yv);
        self.wr(tmp, &t)?;
        self.wr(y, &yv)
    }
    fn lora_bwd(
        &self, x: DPtr, a: DPtr, b: DPtr, tmp: DPtr, dy: DPtr, dtmp: DPtr, dx: DPtr, da: DPtr, db: DPtr, m: usize, inp: usize, out: usize, r: usize,
        scale: f32,
    ) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.lora_bwd(x, a, b, tmp, dy, dtmp, dx, da, db, m, inp, out, r, scale))); }
        let (xv, av, bv) = (self.rd::<f32>(x, m * inp)?, self.rd::<f32>(a, r * inp)?, self.rd::<f32>(b, out * r)?);
        let (tv, dyv) = (self.rd::<f32>(tmp, m * r)?, self.rd::<f32>(dy, m * out)?);
        let mut dt = vec![0.0f32; m * r];
        mm(false, false, m, r, out, scale, &dyv, &bv, 0.0, &mut dt);
        let mut dbv = self.rd::<f32>(db, out * r)?;
        mm(true, false, out, r, m, scale, &dyv, &tv, 1.0, &mut dbv);
        let mut dav = self.rd::<f32>(da, r * inp)?;
        mm(true, false, r, inp, m, 1.0, &dt, &xv, 1.0, &mut dav);
        if dx != 0 {
            let mut dxv = self.rd::<f32>(dx, m * inp)?;
            mm(false, false, m, inp, r, 1.0, &dt, &av, 1.0, &mut dxv);
            self.wr(dx, &dxv)?;
        }
        self.wr(dtmp, &dt)?;
        self.wr(db, &dbv)?;
        self.wr(da, &dav)
    }
    fn moe_ws_bytes(&self, w: &MoeDev, tokens: usize) -> usize {
        super::plan::moe_ws_bytes(w.hidden, w.inter, w.n_experts, w.top_k, tokens)
    }
    fn moe_fwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, y: DPtr, tokens: usize, acc: bool) -> BResult {
        if self.deferring() { let (w, l) = (*w, lora.copied()); return self.enqueue(Box::new(move |hb| hb.moe_fwd(&w, ws, l.as_ref(), x, y, tokens, acc))); }
        if let Some(l) = lora {
            self.check(l.ws, self.moe_lora_ws_bytes(w, l.r, tokens))?;
        }
        let (h, ne, k, n) = (w.hidden, w.n_experts, w.top_k, tokens);
        self.check(ws, self.moe_ws_bytes(w, tokens))?;
        let xv = self.rd::<f32>(x, n * h)?;
        let wr = self.bf16_mat(w.router, ne * h)?;
        let mut logits = vec![0.0f32; n * ne];
        mm(false, true, n, ne, h, 1.0, &xv, &wr, 0.0, &mut logits);
        let (probs, sel, wts) = route(&logits, n, ne, k, w.norm_topk);
        let mut out = vec![0.0f32; n * h];
        let mut experts = Vec::with_capacity(ne);
        for e in 0..ne {
            let (mut toks, mut slots) = (Vec::new(), Vec::new());
            for t in 0..n {
                for j in 0..k {
                    if sel[t * k + j] == e {
                        toks.push(t);
                        slots.push(j);
                    }
                }
            }
            if toks.is_empty() {
                experts.push(None);
                continue;
            }
            let nt = toks.len();
            let [wg, wu, wd] = self.expert_w(w, e)?;
            let mut xs = vec![0.0f32; nt * h];
            for (r, &t) in toks.iter().enumerate() {
                xs[r * h..(r + 1) * h].copy_from_slice(&xv[t * h..(t + 1) * h]);
            }
            let im = w.inter;
            let (mut g, mut u) = (vec![0.0f32; nt * im], vec![0.0f32; nt * im]);
            mm(false, true, nt, im, h, 1.0, &xs, &wg, 0.0, &mut g);
            mm(false, true, nt, im, h, 1.0, &xs, &wu, 0.0, &mut u);
            if let Some(l) = lora {
                self.lora_fwd_add(l, e, 0, &xs, nt, h, im, &mut g)?;
                self.lora_fwd_add(l, e, 1, &xs, nt, h, im, &mut u)?;
            }
            let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| a / (1.0 + (-a).exp()) * b).collect();
            let mut ye = vec![0.0f32; nt * h];
            mm(false, true, nt, h, im, 1.0, &act, &wd, 0.0, &mut ye);
            if let Some(l) = lora {
                self.lora_fwd_add(l, e, 2, &act, nt, im, h, &mut ye)?;
            }
            for (r, (&t, &j)) in toks.iter().zip(&slots).enumerate() {
                let wv = wts[t * k + j];
                for (o, &v) in out[t * h..(t + 1) * h].iter_mut().zip(&ye[r * h..(r + 1) * h]) {
                    *o += wv * v;
                }
            }
            experts.push(Some((toks, slots, g, u, act, ye)));
        }
        self.moe.borrow_mut().insert(ws, MoeCache { probs, sel, wts, experts, x: xv });
        self.put(y, &out, acc)
    }
    fn moe_topk(&self, w: &MoeDev, ws: DPtr, tokens: usize) -> BResult<Vec<i32>> {
        self.flush_current()?;
        let _ = w;
        let m = self.moe.borrow();
        let c = m.get(&ws).ok_or("moe_topk: workspace holds no forward state")?;
        if c.sel.len() != tokens * w.top_k {
            return Err("moe_topk: token count differs from the forward".into());
        }
        Ok(c.sel.iter().map(|&e| e as i32).collect())
    }
    fn moe_bwd(&self, w: &MoeDev, ws: DPtr, lora: Option<&MoeLoraDev>, x: DPtr, dy: DPtr, dx: DPtr, tokens: usize, acc: bool) -> BResult {
        if self.deferring() { let (w, l) = (*w, lora.copied()); return self.enqueue(Box::new(move |hb| hb.moe_bwd(&w, ws, l.as_ref(), x, dy, dx, tokens, acc))); }
        if let Some(l) = lora {
            self.check(l.ws, self.moe_lora_ws_bytes(w, l.r, tokens))?;
        }
        self.check(x, tokens * w.hidden * 4)?;
        let (h, ne, k, n, im) = (w.hidden, w.n_experts, w.top_k, tokens, w.inter);
        self.check(ws, self.moe_ws_bytes(w, tokens))?;
        let cache = self.moe.borrow_mut().remove(&ws).ok_or("moe_bwd: workspace holds no forward state")?;
        if cache.x.len() != n * h {
            return Err("moe_bwd: token count differs from the forward".into());
        }
        let dout = self.rd::<f32>(dy, n * h)?;
        let mut dxv = vec![0.0f32; n * h];
        let mut dw = vec![0.0f32; n * k];
        for (e, ec) in cache.experts.iter().enumerate() {
            let Some((toks, slots, g, u, act, ye)) = ec else { continue };
            let nt = toks.len();
            let [wg, wu, wd] = self.expert_w(w, e)?;
            let mut dye = vec![0.0f32; nt * h];
            for (r, (&t, &j)) in toks.iter().zip(slots).enumerate() {
                let wv = cache.wts[t * k + j];
                let dor = &dout[t * h..(t + 1) * h];
                dw[t * k + j] = dor.iter().zip(&ye[r * h..(r + 1) * h]).map(|(a, b)| a * b).sum();
                for (d, &v) in dye[r * h..(r + 1) * h].iter_mut().zip(dor) {
                    *d = wv * v;
                }
            }
            let mut dact = vec![0.0f32; nt * im];
            mm(false, false, nt, im, h, 1.0, &dye, &wd, 0.0, &mut dact);
            if let Some(l) = lora {
                self.lora_bwd_add(l, e, 2, act, &dye, nt, im, h, &mut dact)?;
            }
            let (mut dg, mut du) = (vec![0.0f32; nt * im], vec![0.0f32; nt * im]);
            for i in 0..nt * im {
                let sg = 1.0 / (1.0 + (-g[i]).exp());
                du[i] = dact[i] * g[i] * sg;
                dg[i] = dact[i] * u[i] * sg * (1.0 + g[i] * (1.0 - sg));
            }
            let mut dxs = vec![0.0f32; nt * h];
            mm(false, false, nt, h, im, 1.0, &dg, &wg, 0.0, &mut dxs);
            mm(false, false, nt, h, im, 1.0, &du, &wu, 1.0, &mut dxs);
            if let Some(l) = lora {
                let mut xs = vec![0.0f32; nt * h];
                for (r, &t) in toks.iter().enumerate() {
                    xs[r * h..(r + 1) * h].copy_from_slice(&cache.x[t * h..(t + 1) * h]);
                }
                self.lora_bwd_add(l, e, 0, &xs, &dg, nt, h, im, &mut dxs)?;
                self.lora_bwd_add(l, e, 1, &xs, &du, nt, h, im, &mut dxs)?;
            }
            for (r, &t) in toks.iter().enumerate() {
                for (d, &v) in dxv[t * h..(t + 1) * h].iter_mut().zip(&dxs[r * h..(r + 1) * h]) {
                    *d += v;
                }
            }
        }
        let mut dlogits = vec![0.0f32; n * ne];
        for t in 0..n {
            let p = &cache.probs[t * ne..(t + 1) * ne];
            let mut dp = vec![0.0f32; ne];
            if w.norm_topk {
                let ssum: f32 = (0..k).map(|j| p[cache.sel[t * k + j]]).sum();
                let dot: f32 = (0..k).map(|j| dw[t * k + j] * cache.wts[t * k + j]).sum();
                for j in 0..k {
                    dp[cache.sel[t * k + j]] += (dw[t * k + j] - dot) / ssum;
                }
            } else {
                for j in 0..k {
                    dp[cache.sel[t * k + j]] += dw[t * k + j];
                }
            }
            let dot: f32 = (0..ne).map(|i| dp[i] * p[i]).sum();
            for i in 0..ne {
                dlogits[t * ne + i] = p[i] * (dp[i] - dot);
            }
        }
        let wr = self.bf16_mat(w.router, ne * h)?;
        mm(false, false, n, h, ne, 1.0, &dlogits, &wr, 1.0, &mut dxv);
        self.put(dx, &dxv, acc)
    }

    fn attn_fwd(&self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, b: usize, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, doc_ids: DPtr) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.attn_fwd(q, k, v, out, lse, b, t, nh, nkv, hd, scale, doc_ids))); }
        let (qd, kd) = (nh * hd, nkv * hd);
        let (qv, kv, vv) = (self.rd::<f32>(q, b * t * qd)?, self.rd::<f32>(k, b * t * kd)?, self.rd::<f32>(v, b * t * kd)?);
        let dids = if doc_ids != 0 { Some(self.rd::<i32>(doc_ids, b * t)?) } else { None };
        self.check(lse, b * nh * t * 4)?;
        let rep = nh / nkv;
        let mut o = vec![0.0f32; b * t * qd];
        let mut l = vec![0.0f32; b * nh * t];
        let mut sc = vec![0.0f32; t];
        for bi in 0..b {
            for h in 0..nh {
                let g = h / rep;
                for i in 0..t {
                    let qi = &qv[(bi * t + i) * qd + h * hd..][..hd];
                    let di = dids.as_ref().map(|d| d[bi * t + i]);
                    let mut m = f32::NEG_INFINITY;
                    for j in 0..=i {
                        if let Some(d_i) = di {
                            if dids.as_ref().unwrap()[bi * t + j] != d_i {
                                sc[j] = f32::NEG_INFINITY;
                                continue;
                            }
                        }
                        let kj = &kv[(bi * t + j) * kd + g * hd..][..hd];
                        sc[j] = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                        m = m.max(sc[j]);
                    }
                    let s: f32 = (0..=i).map(|j| if sc[j].is_finite() { (sc[j] - m).exp() } else { 0.0 }).sum();
                    let oi = &mut o[(bi * t + i) * qd + h * hd..][..hd];
                    for j in 0..=i {
                        if !sc[j].is_finite() {
                            continue;
                        }
                        let p = (sc[j] - m).exp() / s;
                        let vj = &vv[(bi * t + j) * kd + g * hd..][..hd];
                        for (a, &bv) in oi.iter_mut().zip(vj) {
                            *a += p * bv;
                        }
                    }
                    l[(bi * nh + h) * t + i] = m + s.ln();
                }
            }
        }
        self.wr(out, &o)?;
        self.wr(lse, &l)
    }
    fn attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, dq: DPtr, dk: DPtr, dv: DPtr, dbuf: DPtr, b: usize, t: usize, nh: usize,
        nkv: usize, hd: usize, scale: f32, doc_ids: DPtr,
    ) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.attn_bwd(q, k, v, out, lse, dout, dq, dk, dv, dbuf, b, t, nh, nkv, hd, scale, doc_ids))); }
        let (qd, kd) = (nh * hd, nkv * hd);
        let (qv, kv, vv) = (self.rd::<f32>(q, b * t * qd)?, self.rd::<f32>(k, b * t * kd)?, self.rd::<f32>(v, b * t * kd)?);
        let (ov, lv, dov) = (self.rd::<f32>(out, b * t * qd)?, self.rd::<f32>(lse, b * nh * t)?, self.rd::<f32>(dout, b * t * qd)?);
        let dids = if doc_ids != 0 { Some(self.rd::<i32>(doc_ids, b * t)?) } else { None };
        self.check(dbuf, b * nh * t * 4)?;
        let (mut dqv, mut dkv, mut dvv) = (self.rd::<f32>(dq, b * t * qd)?, self.rd::<f32>(dk, b * t * kd)?, self.rd::<f32>(dv, b * t * kd)?);
        let rep = nh / nkv;
        for bi in 0..b {
            for h in 0..nh {
                let g = h / rep;
                for i in 0..t {
                    let r = (bi * t + i) * qd + h * hd;
                    let (qi, doi) = (&qv[r..r + hd], &dov[r..r + hd]);
                    let dsum: f32 = doi.iter().zip(&ov[r..r + hd]).map(|(a, b)| a * b).sum();
                    let li = lv[(bi * nh + h) * t + i];
                    let di = dids.as_ref().map(|d| d[bi * t + i]);
                    for j in 0..=i {
                        if let Some(d_i) = di {
                            if dids.as_ref().unwrap()[bi * t + j] != d_i {
                                continue;
                            }
                        }
                        let c = (bi * t + j) * kd + g * hd;
                        let (kj, vj) = (&kv[c..c + hd], &vv[c..c + hd]);
                        let p = (qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale - li).exp();
                        let dp: f32 = doi.iter().zip(vj).map(|(a, b)| a * b).sum();
                        let ds = p * (dp - dsum) * scale;
                        for x in 0..hd {
                            dvv[c + x] += p * doi[x];
                            dqv[r + x] += ds * kj[x];
                            dkv[c + x] += ds * qi[x];
                        }
                    }
                }
            }
        }
        self.wr(dq, &dqv)?;
        self.wr(dk, &dkv)?;
        self.wr(dv, &dvv)
    }
    fn embed(&self, table: DPtr, tokens: DPtr, x: DPtr, n: usize, hidden: usize, vocab: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.embed(table, tokens, x, n, hidden, vocab))); }
        let tk = self.rd::<i32>(tokens, n)?;
        self.check(table, vocab * hidden * 2)?;
        let mut xv = vec![0.0f32; n * hidden];
        for (r, &t) in tk.iter().enumerate() {
            if t >= 0 && (t as usize) < vocab {
                let row = self.bf16_mat(table + (t as u64) * (hidden as u64) * 2, hidden)?;
                xv[r * hidden..(r + 1) * hidden].copy_from_slice(&row);
            }
        }
        self.wr(x, &xv)
    }
    fn rmsnorm_fwd(&self, x: DPtr, w: DPtr, y: DPtr, rows: usize, dim: usize, eps: f32) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.rmsnorm_fwd(x, w, y, rows, dim, eps))); }
        let (xv, wv) = (self.rd::<f32>(x, rows * dim)?, self.rd::<f32>(w, dim)?);
        let (mut yv, mut inv) = (vec![0.0f32; rows * dim], vec![0.0f32; rows]);
        rmsnorm_rows(&xv, &wv, rows, dim, eps, &mut yv, &mut inv);
        self.wr(y, &yv)
    }
    fn rmsnorm_bwd(&self, x: DPtr, w: DPtr, dy: DPtr, dx: DPtr, rows: usize, dim: usize, eps: f32, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.rmsnorm_bwd(x, w, dy, dx, rows, dim, eps, acc))); }
        let (xv, wv, dyv) = (self.rd::<f32>(x, rows * dim)?, self.rd::<f32>(w, dim)?, self.rd::<f32>(dy, rows * dim)?);
        let (mut yv, mut inv) = (vec![0.0f32; rows * dim], vec![0.0f32; rows]);
        rmsnorm_rows(&xv, &wv, rows, dim, eps, &mut yv, &mut inv);
        let mut dxv = if acc { self.rd::<f32>(dx, rows * dim)? } else { vec![0.0f32; rows * dim] };
        rmsnorm_rows_bwd(&xv, &wv, &inv, &dyv, rows, dim, &mut dxv);
        self.wr(dx, &dxv)
    }
    fn headnorm_rope_fwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, out: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.headnorm_rope_fwd(raw, w, cos, sin, out, tokens, heads, hd, seq, eps))); }
        let rows = tokens * heads;
        let xv = self.rd::<f32>(raw, rows * hd)?;
        let mut o = xv.clone();
        if w != 0 {
            let wv = self.rd::<f32>(w, hd)?;
            let mut inv = vec![0.0f32; rows];
            rmsnorm_rows(&xv, &wv, rows, hd, eps, &mut o, &mut inv);
        }
        if let Some((c, s)) = self.rope_tables(cos, sin, seq, hd / 2)? {
            for r in 0..rows {
                let pos = (r / heads) % seq;
                rope_apply(&mut o[r * hd..(r + 1) * hd], &c[pos * hd / 2..(pos + 1) * hd / 2], &s[pos * hd / 2..(pos + 1) * hd / 2]);
            }
        }
        self.wr(out, &o)
    }
    fn headnorm_rope_bwd(
        &self, raw: DPtr, w: DPtr, cos: DPtr, sin: DPtr, dout: DPtr, draw: DPtr, tokens: usize, heads: usize, hd: usize, seq: usize, eps: f32,
    ) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.headnorm_rope_bwd(raw, w, cos, sin, dout, draw, tokens, heads, hd, seq, eps))); }
        let rows = tokens * heads;
        let xv = self.rd::<f32>(raw, rows * hd)?;
        let mut d = self.rd::<f32>(dout, rows * hd)?;
        if let Some((c, s)) = self.rope_tables(cos, sin, seq, hd / 2)? {
            for r in 0..rows {
                let pos = (r / heads) % seq;
                rope_apply_bwd(&mut d[r * hd..(r + 1) * hd], &c[pos * hd / 2..(pos + 1) * hd / 2], &s[pos * hd / 2..(pos + 1) * hd / 2]);
            }
        }
        if w != 0 {
            let wv = self.rd::<f32>(w, hd)?;
            let (mut tmp, mut inv) = (vec![0.0f32; rows * hd], vec![0.0f32; rows]);
            rmsnorm_rows(&xv, &wv, rows, hd, eps, &mut tmp, &mut inv);
            let mut dx = vec![0.0f32; rows * hd];
            rmsnorm_rows_bwd(&xv, &wv, &inv, &d, rows, hd, &mut dx);
            d = dx;
        }
        self.wr(draw, &d)
    }
    fn add_bias(&self, y: DPtr, b: DPtr, rows: usize, dim: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.add_bias(y, b, rows, dim))); }
        let (mut yv, bv) = (self.rd::<f32>(y, rows * dim)?, self.rd::<f32>(b, dim)?);
        for r in 0..rows {
            for (a, &c) in yv[r * dim..(r + 1) * dim].iter_mut().zip(&bv) {
                *a += c;
            }
        }
        self.wr(y, &yv)
    }
    fn swiglu_fwd(&self, g: DPtr, u: DPtr, act: DPtr, n: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.swiglu_fwd(g, u, act, n))); }
        let (gv, uv) = (self.rd::<f32>(g, n)?, self.rd::<f32>(u, n)?);
        let a: Vec<f32> = gv.iter().zip(&uv).map(|(&x, &y)| x / (1.0 + (-x).exp()) * y).collect();
        self.wr(act, &a)
    }
    fn swiglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.swiglu_bwd(dact, g, u, dg, du, n))); }
        let (dv, gv, uv) = (self.rd::<f32>(dact, n)?, self.rd::<f32>(g, n)?, self.rd::<f32>(u, n)?);
        let (mut dgv, mut duv) = (vec![0.0f32; n], vec![0.0f32; n]);
        for i in 0..n {
            let sg = 1.0 / (1.0 + (-gv[i]).exp());
            duv[i] = dv[i] * gv[i] * sg;
            dgv[i] = dv[i] * uv[i] * sg * (1.0 + gv[i] * (1.0 - sg));
        }
        self.wr(dg, &dgv)?;
        self.wr(du, &duv)
    }
    fn lm_logits(&self, hn: DPtr, w: DPtr, logits: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.lm_logits(hn, w, logits, scratch, rows, hidden, vocab))); }
        if scratch != 0 {
            self.check(scratch, rows * hidden.max(vocab) * 2)?;
        }
        let (hv, wv) = (self.rd::<f32>(hn, rows * hidden)?, self.bf16_mat(w, vocab * hidden)?);
        let mut l = vec![0.0f32; rows * vocab];
        mm(false, true, rows, vocab, hidden, 1.0, &hv, &wv, 0.0, &mut l);
        self.wr(logits, &l)
    }
    fn lm_dx(&self, dlogits: DPtr, w: DPtr, dhn: DPtr, scratch: DPtr, rows: usize, hidden: usize, vocab: usize, acc: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.lm_dx(dlogits, w, dhn, scratch, rows, hidden, vocab, acc))); }
        if scratch != 0 {
            self.check(scratch, rows * hidden.max(vocab) * 2)?;
        }
        let (dl, wv) = (self.rd::<f32>(dlogits, rows * vocab)?, self.bf16_mat(w, vocab * hidden)?);
        let mut d = vec![0.0f32; rows * hidden];
        mm(false, false, rows, hidden, vocab, 1.0, &dl, &wv, 0.0, &mut d);
        self.put(dhn, &d, acc)
    }
    fn ce_rows(&self, logits: DPtr, targets: DPtr, weights: DPtr, lse: DPtr, logp: DPtr, rows: usize, vocab: usize, write_grad: bool) -> BResult {
        if self.deferring() { return self.enqueue(Box::new(move |hb| hb.ce_rows(logits, targets, weights, lse, logp, rows, vocab, write_grad))); }
        let mut l = self.rd::<f32>(logits, rows * vocab)?;
        let tg = self.rd::<i32>(targets, rows)?;
        let wts = if weights != 0 { Some(self.rd::<f32>(weights, rows)?) } else { None };
        let (mut lo, mut lp) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        for r in 0..rows {
            let row = &mut l[r * vocab..(r + 1) * vocab];
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = row.iter().map(|&v| ((v - m) as f64).exp()).sum();
            let ls = m as f64 + s.ln();
            let t = tg[r];
            let valid = t >= 0 && (t as usize) < vocab;
            lo[r] = ls as f32;
            lp[r] = if valid { (row[t as usize] as f64 - ls) as f32 } else { 0.0 };
            if write_grad {
                let g = match (&wts, valid) {
                    (Some(w), true) => w[r],
                    _ => 0.0,
                };
                for (j, v) in row.iter_mut().enumerate() {
                    let p = ((*v as f64 - ls).exp()) as f32;
                    *v = g * ((if j as i32 == t { 1.0 } else { 0.0 }) - p);
                }
            }
        }
        if lse != 0 {
            self.wr(lse, &lo)?;
        }
        if logp != 0 {
            self.wr(logp, &lp)?;
        }
        if write_grad {
            self.wr(logits, &l)?;
        }
        Ok(())
    }
    fn sumsq(&self, x: DPtr, n: usize, scratch: DPtr) -> BResult<f64> {
        self.flush_current()?;
        self.check(scratch, super::backend::SUMSQ_SCRATCH_BYTES)?;
        Ok(self.rd::<f32>(x, n)?.iter().map(|&v| (v as f64) * (v as f64)).sum())
    }
    fn adamw(&self, p: DPtr, g: DPtr, m: DPtr, v: DPtr, n: usize, a: &AdamArgs) -> BResult {
        if self.deferring() { let a = *a; return self.enqueue(Box::new(move |hb| hb.adamw(p, g, m, v, n, &a))); }
        let (mut pv, gv, mut mv, mut vv) = (self.rd::<f32>(p, n)?, self.rd::<f32>(g, n)?, self.rd::<f32>(m, n)?, self.rd::<f32>(v, n)?);
        for j in 0..n {
            let gg = gv[j] * a.gscale;
            mv[j] = a.beta1 * mv[j] + (1.0 - a.beta1) * gg;
            vv[j] = a.beta2 * vv[j] + (1.0 - a.beta2) * gg * gg;
            let upd = (mv[j] / a.bc1) / ((vv[j] / a.bc2).sqrt() + a.eps);
            pv[j] -= a.lr * (upd + a.weight_decay * pv[j]);
        }
        self.wr(p, &pv)?;
        self.wr(m, &mv)?;
        self.wr(v, &vv)
    }

    fn rope_norm_q(&self, x: DPtr, stride: usize, b: &AttnBatchDev, nh: usize, hd: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult {
        if self.deferring() { let b = *b; return self.enqueue(Box::new(move |hb| hb.rope_norm_q(x, stride, &b, nh, hd, w, eps, inv_freq))); }
        let rows = self.batch_rows(b)?;
        let inv = self.rd::<f32>(inv_freq, hd / 2)?;
        let wv = if w != 0 { Some(self.rd::<f32>(w, hd)?) } else { None };
        for (r, &(_, pos)) in rows.iter().enumerate() {
            let p = x + (r * stride * 4) as u64;
            let mut v = self.rd::<f32>(p, nh * hd)?;
            for h in 0..nh {
                head_norm_rope(&mut v[h * hd..(h + 1) * hd], wv.as_deref(), eps, &inv, pos);
            }
            self.wr(p, &v)?;
        }
        Ok(())
    }
    fn kv_append(&self, c: &KvDev, b: &AttnBatchDev, k: DPtr, ks: usize, v: DPtr, vs: usize, w: DPtr, eps: f32, inv_freq: DPtr) -> BResult {
        if self.deferring() { let (c, b) = (*c, *b); return self.enqueue(Box::new(move |hb| hb.kv_append(&c, &b, k, ks, v, vs, w, eps, inv_freq))); }
        let rows = self.batch_rows(b)?;
        let (hd, nkv) = (c.head_dim, c.n_kv_heads);
        let inv = self.rd::<f32>(inv_freq, hd / 2)?;
        let wv = if w != 0 { Some(self.rd::<f32>(w, hd)?) } else { None };
        for (r, &(q, pos)) in rows.iter().enumerate() {
            let mut kr = self.rd::<f32>(k + (r * ks * 4) as u64, nkv * hd)?;
            let vr = self.rd::<f32>(v + (r * vs * 4) as u64, nkv * hd)?;
            for h in 0..nkv {
                head_norm_rope(&mut kr[h * hd..(h + 1) * hd], wv.as_deref(), eps, &inv, pos);
                self.kv_write(c, q, pos, h, c.k, &kr[h * hd..(h + 1) * hd])?;
                self.kv_write(c, q, pos, h, c.v, &vr[h * hd..(h + 1) * hd])?;
            }
        }
        Ok(())
    }
    fn kv_copy_pages(&self, c: &KvDev, src: DPtr, dst: DPtr, n: usize) -> BResult {
        if self.deferring() { let c = *c; return self.enqueue(Box::new(move |hb| hb.kv_copy_pages(&c, src, dst, n))); }
        let (s, d) = (self.rd::<i32>(src, n)?, self.rd::<i32>(dst, n)?);
        let page = c.n_kv_heads * c.page_size * c.head_dim * c.dtype.bytes();
        for i in 0..n {
            for pool in [c.k, c.v] {
                let data = self.rd::<u8>(pool + (s[i] as usize * page) as u64, page)?;
                self.wr(pool + (d[i] as usize * page) as u64, &data)?;
            }
        }
        Ok(())
    }
    fn attn_splits(&self, _n_q: usize, _nh: usize, _nkv: usize, max_kv: usize) -> usize {
        (max_kv / 256).clamp(1, 4)
    }
    fn attn_ws_bytes(&self, n_q: usize, nh: usize, hd: usize, splits: usize) -> usize {
        if splits <= 1 { 0 } else { n_q * nh * splits * (hd + 2) * 4 }
    }
    fn attn_decode(
        &self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32, splits: usize, ws: DPtr, ws_bytes: usize,
    ) -> BResult {
        if self.deferring() { let (c, b) = (*c, *b); return self.enqueue(Box::new(move |hb| hb.attn_decode(&c, &b, q, qs, out, os, nh, scale, splits, ws, ws_bytes))); }
        if b.cu_q != 0 {
            return Err("attn_decode: expects a decode batch (cu_q = null)".into());
        }
        let need = self.attn_ws_bytes(b.n_q, nh, c.head_dim, splits);
        if need > ws_bytes {
            return Err(format!("attn_decode: workspace {ws_bytes} < {need}"));
        }
        if need > 0 {
            self.check(ws, need)?;
        }
        self.attn_rows(c, b, q, qs, out, os, nh, scale)
    }
    fn attn_prefill(&self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32) -> BResult {
        if self.deferring() { let (c, b) = (*c, *b); return self.enqueue(Box::new(move |hb| hb.attn_prefill(&c, &b, q, qs, out, os, nh, scale))); }
        self.attn_rows(c, b, q, qs, out, os, nh, scale)
    }
    fn sample(
        &self, logits: DPtr, stride: usize, rows: usize, vocab: usize, p: &SampleArgs, hist: DPtr, hstride: usize, hist_len: DPtr, stream: DPtr,
        step: DPtr, tok: DPtr, lp: DPtr,
    ) -> BResult {
        if self.deferring() { let p = *p; return self.enqueue(Box::new(move |hb| hb.sample(logits, stride, rows, vocab, &p, hist, hstride, hist_len, stream, step, tok, lp))); }
        let streams = if stream != 0 { self.rd::<i32>(stream, rows)? } else { (0..rows as i32).collect() };
        let steps = if step != 0 { self.rd::<i32>(step, rows)? } else { vec![0; rows] };
        let hl = if hist != 0 && hist_len != 0 { Some(self.rd::<i32>(hist_len, rows)?) } else { None };
        let (mut toks, mut lps) = (vec![0i32; rows], vec![0.0f32; rows]);
        for r in 0..rows {
            let raw = self.rd::<f32>(logits + (r * stride * 4) as u64, vocab)?;
            let h = match &hl {
                Some(l) => self.rd::<i32>(hist + (r * hstride * 4) as u64, l[r].max(0) as usize)?,
                None => Vec::new(),
            };
            let t = host_sample(&raw, &h, p, streams[r], steps[r]);
            let tt = if p.temperature > 0.0 { p.temperature } else { 1.0 };
            let m = raw.iter().map(|&x| x / tt).fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = raw.iter().map(|&x| ((x / tt - m) as f64).exp()).sum();
            toks[r] = t as i32;
            lps[r] = ((raw[t] / tt - m) as f64 - s.ln()) as f32;
        }
        self.wr(tok, &toks)?;
        if lp != 0 {
            self.wr(lp, &lps)?;
        }
        Ok(())
    }

    // ---- streams (emulated when built with `with_stream_emulation`, else eager no-ops)
    fn device_stream(&self, dev: usize) -> BResult<DStream> {
        Ok(if self.sched.borrow().is_some() { dev as u64 + 1 } else { 0 })
    }
    fn stream_sync(&self, s: DStream) -> BResult {
        self.flush(if s == 0 { None } else { Some(s as usize) })
    }
    fn stream_wait(&self, waiter: DStream, signaler: DStream) -> BResult {
        let mut g = self.sched.borrow_mut();
        let Some(sc) = g.as_mut() else { return Ok(()) };
        let (w, s) = (waiter as usize, signaler as usize);
        if w == s || w == 0 || w >= sc.queues.len() || s >= sc.queues.len() {
            return Ok(());
        }
        let n = sc.posted[s];
        sc.queues[w].push_back(Item::Wait(s, n));
        sc.posted[w] += 1;
        Ok(())
    }
    fn copy_peer_async(&self, dst: DPtr, dst_dev: usize, src: DPtr, src_dev: usize, bytes: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.copy_peer_async(dst, dst_dev, src, src_dev, bytes)));
        }
        self.copy_peer(dst, dst_dev, src, src_dev, bytes)
    }

    fn ds_sinkhorn_mhc_fwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, scale: [f32; 3], sublayer_out: DPtr, sub_in_out: DPtr, streams_out: DPtr, h_pre_out: DPtr,
        h_post_inout: DPtr, h_res_inout: DPtr, seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_sinkhorn_mhc_fwd(
                    streams, proj, base, scale, sublayer_out, sub_in_out, streams_out, h_pre_out, h_post_inout, h_res_inout, seq, hc_mult, hidden,
                    sinkhorn_iters, eps,
                )
            }));
        }
        let pdim = 2 * hc_mult + hc_mult * hc_mult;
        let streams_v = self.rd::<f32>(streams, seq * hc_mult * hidden)?;
        let proj_v = if proj != 0 { Some(self.rd::<f32>(proj, seq * pdim)?) } else { None };
        let base_v = if base != 0 { Some(self.rd::<f32>(base, pdim)?) } else { None };
        let sub_y_v = if sublayer_out != 0 { Some(self.rd::<f32>(sublayer_out, seq * hidden)?) } else { None };
        let mut sub_in_v = if sub_in_out != 0 { Some(vec![0.0f32; seq * hidden]) } else { None };
        let mut streams_out_v = if streams_out != 0 { Some(vec![0.0f32; seq * hc_mult * hidden]) } else { None };
        let mut h_pre_v = if h_pre_out != 0 { Some(vec![0.0f32; seq * hc_mult]) } else { None };
        let mut h_post_v = if h_post_inout != 0 {
            if proj == 0 {
                Some(self.rd::<f32>(h_post_inout, seq * hc_mult)?)
            } else {
                Some(vec![0.0f32; seq * hc_mult])
            }
        } else {
            None
        };
        let mut h_res_v = if h_res_inout != 0 {
            if proj == 0 {
                Some(self.rd::<f32>(h_res_inout, seq * hc_mult * hc_mult)?)
            } else {
                Some(vec![0.0f32; seq * hc_mult * hc_mult])
            }
        } else {
            None
        };
        helium_kernels::ds_sinkhorn_mhc_fwd_cpu(
            &streams_v,
            proj_v.as_deref(),
            base_v.as_deref(),
            scale,
            sub_y_v.as_deref(),
            sub_in_v.as_deref_mut(),
            streams_out_v.as_deref_mut(),
            h_pre_v.as_deref_mut(),
            h_post_v.as_deref_mut(),
            h_res_v.as_deref_mut(),
            seq,
            hc_mult,
            hidden,
            sinkhorn_iters,
            eps,
        )?;
        if let Some(ref v) = sub_in_v {
            self.wr(sub_in_out, v)?;
        }
        if let Some(ref v) = streams_out_v {
            self.wr(streams_out, v)?;
        }
        if let Some(ref v) = h_pre_v {
            self.wr(h_pre_out, v)?;
        }
        if proj != 0 {
            if let Some(ref v) = h_post_v {
                self.wr(h_post_inout, v)?;
            }
            if let Some(ref v) = h_res_v {
                self.wr(h_res_inout, v)?;
            }
        }
        Ok(())
    }

    fn ds_route_sqrtsoftplus(
        &self, logits: DPtr, bias: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, n_experts: usize, top_k: usize,
        norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_route_sqrtsoftplus(logits, bias, scores_out, topk_idx, topk_weights, tokens, n_experts, top_k, norm_topk_prob, routed_scaling_factor)
            }));
        }
        let logits_v = self.rd::<f32>(logits, tokens * n_experts)?;
        let bias_v = if bias != 0 { Some(self.rd::<f32>(bias, n_experts)?) } else { None };
        let mut scores_v = if scores_out != 0 { Some(vec![0.0f32; tokens * n_experts]) } else { None };
        let mut idx_v = vec![0i32; tokens * top_k];
        let mut wts_v = vec![0.0f32; tokens * top_k];
        helium_kernels::ds_route_sqrtsoftplus_cpu(
            &logits_v,
            bias_v.as_deref(),
            scores_v.as_deref_mut(),
            &mut idx_v,
            &mut wts_v,
            tokens,
            n_experts,
            top_k,
            norm_topk_prob,
            routed_scaling_factor,
        )?;
        if let Some(ref v) = scores_v {
            self.wr(scores_out, v)?;
        }
        self.wr(topk_idx, &idx_v)?;
        self.wr(topk_weights, &wts_v)
    }

    fn ds_route_hash(
        &self, logits: DPtr, token_ids: DPtr, tid2eid: DPtr, scores_out: DPtr, topk_idx: DPtr, topk_weights: DPtr, tokens: usize, vocab_size: usize,
        n_experts: usize, top_k: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_route_hash(
                    logits, token_ids, tid2eid, scores_out, topk_idx, topk_weights, tokens, vocab_size, n_experts, top_k, norm_topk_prob,
                    routed_scaling_factor,
                )
            }));
        }
        let logits_v = self.rd::<f32>(logits, tokens * n_experts)?;
        let tids_v = self.rd::<i32>(token_ids, tokens)?;
        let tbl_v = self.rd::<i64>(tid2eid, vocab_size * top_k)?;
        let mut scores_v = if scores_out != 0 { Some(vec![0.0f32; tokens * n_experts]) } else { None };
        let mut idx_v = vec![0i32; tokens * top_k];
        let mut wts_v = vec![0.0f32; tokens * top_k];
        helium_kernels::ds_route_hash_cpu(
            &logits_v,
            &tids_v,
            &tbl_v,
            scores_v.as_deref_mut(),
            &mut idx_v,
            &mut wts_v,
            tokens,
            vocab_size,
            n_experts,
            top_k,
            norm_topk_prob,
            routed_scaling_factor,
        )?;
        if let Some(ref v) = scores_v {
            self.wr(scores_out, v)?;
        }
        self.wr(topk_idx, &idx_v)?;
        self.wr(topk_weights, &wts_v)
    }

    fn ds_csa_attn_fwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, sparse_idx: DPtr, sparse_len: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
        index_topk: usize, scale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_csa_attn_fwd(
                    q_nope, q_rope, k_nope, k_pe, v, sparse_idx, sparse_len, out, lse_out, n_q, total_kv, start_pos, n_heads, n_kv_heads, nope_dim,
                    rope_dim, v_dim, index_topk, scale,
                )
            }));
        }
        let qn_v = self.rd::<f32>(q_nope, n_q * n_heads * nope_dim)?;
        let qr_v = if rope_dim > 0 && q_rope != 0 { Some(self.rd::<f32>(q_rope, n_q * n_heads * rope_dim)?) } else { None };
        let kn_v = self.rd::<f32>(k_nope, total_kv * n_kv_heads * nope_dim)?;
        let kp_v = if rope_dim > 0 && k_pe != 0 { Some(self.rd::<f32>(k_pe, total_kv * rope_dim)?) } else { None };
        let vv = self.rd::<f32>(v, total_kv * n_kv_heads * v_dim)?;
        let si_v = if sparse_idx != 0 { Some(self.rd::<i32>(sparse_idx, n_q * index_topk)?) } else { None };
        let sl_v = if sparse_len != 0 { Some(self.rd::<i32>(sparse_len, n_q)?) } else { None };
        let mut out_v = vec![0.0f32; n_q * n_heads * v_dim];
        let mut lse_v = if lse_out != 0 { Some(vec![0.0f32; n_q * n_heads]) } else { None };
        helium_kernels::ds_csa_attn_fwd_cpu(
            &qn_v,
            qr_v.as_deref(),
            &kn_v,
            kp_v.as_deref(),
            &vv,
            si_v.as_deref(),
            sl_v.as_deref(),
            &mut out_v,
            lse_v.as_deref_mut(),
            n_q,
            total_kv,
            start_pos,
            n_heads,
            n_kv_heads,
            nope_dim,
            rope_dim,
            v_dim,
            index_topk,
            scale,
        )?;
        self.wr(out, &out_v)?;
        if let Some(ref lv) = lse_v {
            self.wr(lse_out, lv)?;
        }
        Ok(())
    }

    fn ds_sinkhorn_mhc_bwd(
        &self, streams: DPtr, proj: DPtr, base: DPtr, norm_x: DPtr, scale: [f32; 3], sublayer_out: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre_in: DPtr, h_post_in: DPtr, h_res_in: DPtr, dx_streams: DPtr, dsub_out: DPtr, dproj_out: DPtr, dbase: DPtr, dfn: DPtr, dscale: DPtr,
        seq: usize, hc_mult: usize, hidden: usize, sinkhorn_iters: usize, eps: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_sinkhorn_mhc_bwd(
                    streams, proj, base, norm_x, scale, sublayer_out, dstreams_out, dsub_in, h_pre_in, h_post_in, h_res_in, dx_streams, dsub_out,
                    dproj_out, dbase, dfn, dscale, seq, hc_mult, hidden, sinkhorn_iters, eps,
                )
            }));
        }
        let pdim = 2 * hc_mult + hc_mult * hc_mult;
        let streams_v = if streams != 0 { Some(self.rd::<f32>(streams, seq * hc_mult * hidden)?) } else { None };
        let proj_v = if proj != 0 { Some(self.rd::<f32>(proj, seq * pdim)?) } else { None };
        let base_v = if base != 0 { Some(self.rd::<f32>(base, pdim)?) } else { None };
        let norm_x_v = if norm_x != 0 { Some(self.rd::<f32>(norm_x, seq * hidden)?) } else { None };
        let sub_v = if sublayer_out != 0 { Some(self.rd::<f32>(sublayer_out, seq * hidden)?) } else { None };
        let dstreams_v = if dstreams_out != 0 { Some(self.rd::<f32>(dstreams_out, seq * hc_mult * hidden)?) } else { None };
        let dsub_in_v = if dsub_in != 0 { Some(self.rd::<f32>(dsub_in, seq * hidden)?) } else { None };
        let hp_v = if h_pre_in != 0 { Some(self.rd::<f32>(h_pre_in, seq * hc_mult)?) } else { None };
        let hpo_v = if h_post_in != 0 { Some(self.rd::<f32>(h_post_in, seq * hc_mult)?) } else { None };
        let hr_v = if h_res_in != 0 { Some(self.rd::<f32>(h_res_in, seq * hc_mult * hc_mult)?) } else { None };

        let mut dx_v = if dx_streams != 0 { Some(vec![0.0f32; seq * hc_mult * hidden]) } else { None };
        let mut dy_v = if dsub_out != 0 { Some(vec![0.0f32; seq * hidden]) } else { None };
        let mut dp_v = if dproj_out != 0 { Some(vec![0.0f32; seq * pdim]) } else { None };
        let mut db_v = if dbase != 0 { Some(self.rd::<f32>(dbase, pdim)?) } else { None };
        let mut df_v = if dfn != 0 { Some(self.rd::<f32>(dfn, pdim * hidden)?) } else { None };
        let mut ds_v = if dscale != 0 { Some(self.rd::<f32>(dscale, 3)?) } else { None };

        helium_kernels::ds_sinkhorn_mhc_bwd_cpu(
            streams_v.as_deref(),
            proj_v.as_deref(),
            base_v.as_deref(),
            norm_x_v.as_deref(),
            scale,
            sub_v.as_deref(),
            dstreams_v.as_deref(),
            dsub_in_v.as_deref(),
            hp_v.as_deref(),
            hpo_v.as_deref(),
            hr_v.as_deref(),
            dx_v.as_deref_mut(),
            dy_v.as_deref_mut(),
            dp_v.as_deref_mut(),
            db_v.as_deref_mut(),
            df_v.as_deref_mut(),
            ds_v.as_deref_mut(),
            seq,
            hc_mult,
            hidden,
            sinkhorn_iters,
            eps,
        )?;

        if let Some(ref v) = dx_v {
            self.wr(dx_streams, v)?;
        }
        if let Some(ref v) = dy_v {
            self.wr(dsub_out, v)?;
        }
        if let Some(ref v) = dp_v {
            self.wr(dproj_out, v)?;
        }
        if let Some(ref v) = db_v {
            self.wr(dbase, v)?;
        }
        if let Some(ref v) = df_v {
            self.wr(dfn, v)?;
        }
        if let Some(ref v) = ds_v {
            self.wr(dscale, v)?;
        }
        Ok(())
    }

    fn ds_csa_attn_bwd(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, lse: DPtr, dout: DPtr, sparse_idx: DPtr, sparse_len: DPtr,
        dq_nope: DPtr, dq_rope: DPtr, dk_nope: DPtr, dk_pe: DPtr, dv: DPtr, n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize,
        n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, index_topk: usize, scale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_csa_attn_bwd(
                    q_nope, q_rope, k_nope, k_pe, v, out, lse, dout, sparse_idx, sparse_len, dq_nope, dq_rope, dk_nope, dk_pe, dv, n_q, total_kv,
                    start_pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, index_topk, scale,
                )
            }));
        }
        let qn_v = self.rd::<f32>(q_nope, n_q * n_heads * nope_dim)?;
        let qr_v = if rope_dim > 0 && q_rope != 0 { Some(self.rd::<f32>(q_rope, n_q * n_heads * rope_dim)?) } else { None };
        let kn_v = self.rd::<f32>(k_nope, total_kv * n_kv_heads * nope_dim)?;
        let kp_v = if rope_dim > 0 && k_pe != 0 { Some(self.rd::<f32>(k_pe, total_kv * rope_dim)?) } else { None };
        let vv = self.rd::<f32>(v, total_kv * n_kv_heads * v_dim)?;
        let ov = self.rd::<f32>(out, n_q * n_heads * v_dim)?;
        let lv = if lse != 0 { Some(self.rd::<f32>(lse, n_q * n_heads)?) } else { None };
        let dov = self.rd::<f32>(dout, n_q * n_heads * v_dim)?;
        let si_v = if sparse_idx != 0 { Some(self.rd::<i32>(sparse_idx, n_q * index_topk)?) } else { None };
        let sl_v = if sparse_len != 0 { Some(self.rd::<i32>(sparse_len, n_q)?) } else { None };

        let mut dqn_v = vec![0.0f32; n_q * n_heads * nope_dim];
        let mut dqr_v = if rope_dim > 0 && dq_rope != 0 { Some(vec![0.0f32; n_q * n_heads * rope_dim]) } else { None };
        let mut dkn_v = self.rd::<f32>(dk_nope, total_kv * n_kv_heads * nope_dim)?;
        let mut dkp_v = if rope_dim > 0 && dk_pe != 0 { Some(self.rd::<f32>(dk_pe, total_kv * rope_dim)?) } else { None };
        let aliased = dk_nope == dv;
        let mut dv_v = if aliased {
            vec![0.0f32; total_kv * n_kv_heads * v_dim]
        } else {
            self.rd::<f32>(dv, total_kv * n_kv_heads * v_dim)?
        };

        helium_kernels::ds_csa_attn_bwd_cpu(
            &qn_v,
            qr_v.as_deref(),
            &kn_v,
            kp_v.as_deref(),
            &vv,
            &ov,
            lv.as_deref(),
            &dov,
            si_v.as_deref(),
            sl_v.as_deref(),
            &mut dqn_v,
            dqr_v.as_deref_mut(),
            &mut dkn_v,
            dkp_v.as_deref_mut(),
            &mut dv_v,
            n_q,
            total_kv,
            start_pos,
            n_heads,
            n_kv_heads,
            nope_dim,
            rope_dim,
            v_dim,
            index_topk,
            scale,
        )?;

        self.wr(dq_nope, &dqn_v)?;
        if let Some(ref v) = dqr_v {
            self.wr(dq_rope, v)?;
        }
        if aliased {
            for (a, b) in dkn_v.iter_mut().zip(dv_v.iter()) {
                *a += b;
            }
            self.wr(dk_nope, &dkn_v)?;
        } else {
            self.wr(dk_nope, &dkn_v)?;
            self.wr(dv, &dv_v)?;
        }
        if let Some(ref v) = dkp_v {
            self.wr(dk_pe, v)?;
        }
        Ok(())
    }

    fn ds_swiglu_clamped_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize, limit: f32) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_swiglu_clamped_fwd(g, u, out, n, limit)));
        }
        let gv = self.rd::<f32>(g, n)?;
        let uv = self.rd::<f32>(u, n)?;
        let mut ov = vec![0.0f32; n];
        for i in 0..n {
            let (gx, ux) = if limit > 0.0 { (gv[i].min(limit), uv[i].clamp(-limit, limit)) } else { (gv[i], uv[i]) };
            let s = 1.0 / (1.0 + (-gx).exp());
            ov[i] = (gx * s) * ux;
        }
        self.wr(out, &ov)
    }

    fn ds_swiglu_clamped_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize, limit: f32) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_swiglu_clamped_bwd(dact, g, u, dg, du, n, limit)));
        }
        let da = self.rd::<f32>(dact, n)?;
        let gv = self.rd::<f32>(g, n)?;
        let uv = self.rd::<f32>(u, n)?;
        let mut dgv = vec![0.0f32; n];
        let mut duv = vec![0.0f32; n];
        let has_lim = limit > 0.0;
        for i in 0..n {
            let g_ok = !has_lim || gv[i] <= limit;
            let u_ok = !has_lim || (uv[i] >= -limit && uv[i] <= limit);
            let gx = if has_lim { gv[i].min(limit) } else { gv[i] };
            let ux = if has_lim { uv[i].clamp(-limit, limit) } else { uv[i] };
            let s = 1.0 / (1.0 + (-gx).exp());
            let si = gx * s;
            let dsi = s * (1.0 + gx * (1.0 - s));
            duv[i] = if u_ok { da[i] * si } else { 0.0 };
            dgv[i] = if g_ok { da[i] * ux * dsi } else { 0.0 };
        }
        self.wr(dg, &dgv)?;
        self.wr(du, &duv)
    }

    fn ds_axpy(&self, x: DPtr, y: DPtr, n: usize, alpha: f32) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_axpy(x, y, n, alpha)));
        }
        if n == 0 || alpha == 0.0 {
            return Ok(());
        }
        let xv = self.rd::<f32>(x, n)?;
        let mut yv = self.rd::<f32>(y, n)?;
        for i in 0..n {
            yv[i] += alpha * xv[i];
        }
        self.wr(y, &yv)
    }

    fn ds_rope_interleaved_split(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_rope_interleaved_split(src, inv_freq, nope_out, rope_out, n_tok, n_heads, nope_dim, rope_dim, start_pos)
            }));
        }
        let rows = n_tok * n_heads;
        if rows == 0 {
            return Ok(());
        }
        let hd = nope_dim + rope_dim;
        let sv = self.rd::<f32>(src, rows * hd)?;
        let inv = if inv_freq != 0 && rope_dim > 0 {
            Some(self.rd::<f32>(inv_freq, rope_dim / 2)?)
        } else {
            None
        };
        let mut no = vec![0.0f32; rows * nope_dim];
        let mut ro = vec![0.0f32; rows * rope_dim];
        for r in 0..rows {
            let sr = &sv[r * hd..(r + 1) * hd];
            if nope_dim > 0 {
                no[r * nope_dim..(r + 1) * nope_dim].copy_from_slice(&sr[..nope_dim]);
            }
            if rope_dim > 0 {
                let dst = &mut ro[r * rope_dim..(r + 1) * rope_dim];
                if let Some(ref iv) = inv {
                    let pos = (start_pos + r / n_heads) as f64;
                    for k in 0..rope_dim / 2 {
                        let a = pos * (iv[k] as f64);
                        let (c, s) = (a.cos() as f32, a.sin() as f32);
                        let (re, im) = (sr[nope_dim + 2 * k], sr[nope_dim + 2 * k + 1]);
                        dst[2 * k] = re * c - im * s;
                        dst[2 * k + 1] = re * s + im * c;
                    }
                } else {
                    dst.copy_from_slice(&sr[nope_dim..hd]);
                }
            }
        }
        if nope_dim > 0 {
            self.wr(nope_out, &no)?;
        }
        if rope_dim > 0 {
            self.wr(rope_out, &ro)?;
        }
        Ok(())
    }

    fn ds_attn_sink_rope_bwd(
        &self, ctx: DPtr, lse: DPtr, attn_sink: DPtr, inv_freq: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_attn_sink_rope_bwd(ctx, lse, attn_sink, inv_freq, n_tok, n_heads, nope_dim, rope_dim, start_pos)
            }));
        }
        let rows = n_tok * n_heads;
        if rows == 0 {
            return Ok(());
        }
        let hd = nope_dim + rope_dim;
        let mut cv = self.rd::<f32>(ctx, rows * hd)?;
        let lv = self.rd::<f32>(lse, rows)?;
        let sv = self.rd::<f32>(attn_sink, n_heads)?;
        let inv = if inv_freq != 0 && rope_dim > 0 {
            Some(self.rd::<f32>(inv_freq, rope_dim / 2)?)
        } else {
            None
        };
        for r in 0..rows {
            let l = lv[r];
            let s = sv[r % n_heads];
            let alpha = if l.is_finite() {
                let d = l - s;
                if d >= 0.0 { 1.0 / (1.0 + (-d).exp()) } else { let e = d.exp(); e / (1.0 + e) }
            } else {
                0.0
            };
            let row = &mut cv[r * hd..(r + 1) * hd];
            for v in &mut row[..nope_dim] {
                *v *= alpha;
            }
            if rope_dim > 0 {
                if let Some(ref iv) = inv {
                    let pos = (start_pos + r / n_heads) as f64;
                    for k in 0..rope_dim / 2 {
                        let a = pos * (iv[k] as f64);
                        let (c, sn) = (a.cos() as f32, a.sin() as f32);
                        let (re, im) = (row[nope_dim + 2 * k] * alpha, row[nope_dim + 2 * k + 1] * alpha);
                        row[nope_dim + 2 * k] = re * c + im * sn;
                        row[nope_dim + 2 * k + 1] = -re * sn + im * c;
                    }
                } else {
                    for v in &mut row[nope_dim..hd] {
                        *v *= alpha;
                    }
                }
            }
        }
        self.wr(ctx, &cv)
    }

    fn ds_copy_2d(&self, src: DPtr, dst: DPtr, rows: usize, cols: usize, src_stride: usize, dst_stride: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_copy_2d(src, dst, rows, cols, src_stride, dst_stride)));
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let s_need = (rows - 1) * src_stride + cols;
        let d_need = (rows - 1) * dst_stride + cols;
        let sv = self.rd::<f32>(src, s_need)?;
        let mut dv = self.rd::<f32>(dst, d_need)?;
        for r in 0..rows {
            dv[r * dst_stride..r * dst_stride + cols].copy_from_slice(&sv[r * src_stride..r * src_stride + cols]);
        }
        self.wr(dst, &dv)
    }

    fn ds_gather_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_out: usize, dim: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_gather_rows(src, indices, weights, dst, n_out, dim)));
        }
        if n_out == 0 || dim == 0 {
            return Ok(());
        }
        let idx = self.rd::<i32>(indices, n_out)?;
        let max_i = idx.iter().copied().max().unwrap_or(0) as usize;
        let sv = self.rd::<f32>(src, (max_i + 1) * dim)?;
        let wv = if weights != 0 { Some(self.rd::<f32>(weights, n_out)?) } else { None };
        let mut dv = vec![0.0f32; n_out * dim];
        for i in 0..n_out {
            let si = idx[i] as usize;
            let w = wv.as_ref().map_or(1.0, |v| v[i]);
            let sr = &sv[si * dim..(si + 1) * dim];
            let dr = &mut dv[i * dim..(i + 1) * dim];
            for d in 0..dim {
                dr[d] = w * sr[d];
            }
        }
        self.wr(dst, &dv)
    }

    fn ds_scatter_add_rows(&self, src: DPtr, indices: DPtr, weights: DPtr, dst: DPtr, n_in: usize, dim: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_scatter_add_rows(src, indices, weights, dst, n_in, dim)));
        }
        if n_in == 0 || dim == 0 {
            return Ok(());
        }
        let idx = self.rd::<i32>(indices, n_in)?;
        let max_i = idx.iter().copied().max().unwrap_or(0) as usize;
        let sv = self.rd::<f32>(src, n_in * dim)?;
        let wv = if weights != 0 { Some(self.rd::<f32>(weights, n_in)?) } else { None };
        let mut dv = self.rd::<f32>(dst, (max_i + 1) * dim)?;
        for i in 0..n_in {
            let di = idx[i] as usize;
            let w = wv.as_ref().map_or(1.0, |v| v[i]);
            let sr = &sv[i * dim..(i + 1) * dim];
            let dr = &mut dv[di * dim..(di + 1) * dim];
            for d in 0..dim {
                dr[d] += w * sr[d];
            }
        }
        self.wr(dst, &dv)
    }

    fn ds_row_dot_gather(&self, a: DPtr, indices: DPtr, b: DPtr, out: DPtr, n_in: usize, dim: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_row_dot_gather(a, indices, b, out, n_in, dim)));
        }
        if n_in == 0 {
            return Ok(());
        }
        let idx = self.rd::<i32>(indices, n_in)?;
        let max_i = idx.iter().copied().max().unwrap_or(0) as usize;
        let av = if dim > 0 { self.rd::<f32>(a, (max_i + 1) * dim)? } else { Vec::new() };
        let bv = if dim > 0 { self.rd::<f32>(b, n_in * dim)? } else { Vec::new() };
        let mut ov = vec![0.0f32; n_in];
        for i in 0..n_in {
            let ai = idx[i] as usize;
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += av[ai * dim + d] * bv[i * dim + d];
            }
            ov[i] = acc;
        }
        self.wr(out, &ov)
    }

    fn ds_mhc_mix(
        &self, streams: DPtr, h_pre: DPtr, h_post: DPtr, h_res: DPtr, y: DPtr,
        sub_in: DPtr, streams_out: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_mhc_mix(streams, h_pre, h_post, h_res, y, sub_in, streams_out, n_tok, m, hidden)
            }));
        }
        if n_tok == 0 || hidden == 0 {
            return Ok(());
        }
        let st = self.rd::<f32>(streams, n_tok * m * hidden)?;
        if sub_in != 0 {
            let hp = self.rd::<f32>(h_pre, n_tok * m)?;
            let mut si = vec![0.0f32; n_tok * hidden];
            for t in 0..n_tok {
                for s in 0..m {
                    let w = hp[t * m + s];
                    let sr = &st[(t * m + s) * hidden..(t * m + s + 1) * hidden];
                    let dr = &mut si[t * hidden..(t + 1) * hidden];
                    for d in 0..hidden {
                        dr[d] += w * sr[d];
                    }
                }
            }
            self.wr(sub_in, &si)?;
        }
        if streams_out != 0 {
            let hpo = self.rd::<f32>(h_post, n_tok * m)?;
            let hr = self.rd::<f32>(h_res, n_tok * m * m)?;
            let yv = self.rd::<f32>(y, n_tok * hidden)?;
            let mut so = vec![0.0f32; n_tok * m * hidden];
            for t in 0..n_tok {
                let yt = &yv[t * hidden..(t + 1) * hidden];
                for i in 0..m {
                    let dr = &mut so[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                    let wp = hpo[t * m + i];
                    for d in 0..hidden {
                        dr[d] = wp * yt[d];
                    }
                    for j in 0..m {
                        let wr = hr[t * m * m + j * m + i];
                        let sr = &st[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                        for d in 0..hidden {
                            dr[d] += wr * sr[d];
                        }
                    }
                }
            }
            self.wr(streams_out, &so)?;
        }
        Ok(())
    }

    fn ds_indexer_q_prep(
        &self, qi: DPtr, inv_freq: DPtr, n_tok: usize, ih: usize, id: usize, rope_dim: usize, start_pos: usize, qsim: bool,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_indexer_q_prep(qi, inv_freq, n_tok, ih, id, rope_dim, start_pos, qsim)
            }));
        }
        if n_tok == 0 || ih == 0 {
            return Ok(());
        }
        let mut qv = self.rd::<f32>(qi, n_tok * ih * id)?;
        let inv = if rope_dim > 0 && inv_freq != 0 {
            Some(self.rd::<f32>(inv_freq, rope_dim / 2)?)
        } else {
            None
        };
        let scale = (id as f32).sqrt().recip();
        for t in 0..n_tok {
            let pos = (start_pos + t) as f64;
            for h in 0..ih {
                let row = &mut qv[(t * ih + h) * id..(t * ih + h + 1) * id];
                if let Some(ref iv) = inv {
                    let off = id - rope_dim;
                    for k in 0..rope_dim / 2 {
                        let a = pos * (iv[k] as f64);
                        let (c, s) = (a.cos() as f32, a.sin() as f32);
                        let (re, im) = (row[off + 2 * k], row[off + 2 * k + 1]);
                        row[off + 2 * k] = re * c - im * s;
                        row[off + 2 * k + 1] = re * s + im * c;
                    }
                }
                let mut step = 1usize;
                while step < id {
                    let blk = step * 2;
                    let mut i0 = 0usize;
                    while i0 < id {
                        for j in i0..i0 + step {
                            let (u, v) = (row[j], row[j + step]);
                            row[j] = u + v;
                            row[j + step] = u - v;
                        }
                        i0 += blk;
                    }
                    step = blk;
                }
                for v in row.iter_mut() {
                    *v *= scale;
                }
                if qsim && id % 32 == 0 {
                    crate::deepseek_v4::fake_quant_fp4_e2m1_ue8m0(row);
                }
            }
        }
        self.wr(qi, &qv)
    }

    fn ds_indexer_scores(
        &self, qi: DPtr, wi: DPtr, k_idx: DPtr, scores_out: DPtr,
        t_start: usize, n_tok: usize, cr: usize, ih: usize, id: usize, max_comp: usize, wscale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_indexer_scores(qi, wi, k_idx, scores_out, t_start, n_tok, cr, ih, id, max_comp, wscale)
            }));
        }
        if n_tok <= t_start || max_comp == 0 {
            return Ok(());
        }
        let n_active = n_tok - t_start;
        let qv = self.rd::<f32>(qi, n_active * ih * id)?;
        let wv = self.rd::<f32>(wi, n_active * ih)?;
        let kv = self.rd::<f32>(k_idx, max_comp * id)?;
        let mut out = vec![f32::NEG_INFINITY; n_active * max_comp];
        for lt in 0..n_active {
            let t = t_start + lt;
            let avail = ((t + 1) / cr).min(max_comp);
            for c in 0..avail {
                let kc = &kv[c * id..(c + 1) * id];
                let mut acc = 0.0f32;
                for h in 0..ih {
                    let qh = &qv[(lt * ih + h) * id..(lt * ih + h + 1) * id];
                    let mut dot = 0.0f32;
                    for d in 0..id {
                        dot += qh[d] * kc[d];
                    }
                    if dot > 0.0 {
                        acc += wv[lt * ih + h] * dot;
                    }
                }
                out[lt * max_comp + c] = acc * wscale;
            }
        }
        self.wr(scores_out, &out)
    }
    fn ds_mhc_bwd_mix(
        &self, streams: DPtr, y: DPtr, dstreams_out: DPtr, dsub_in: DPtr,
        h_pre: DPtr, h_res: DPtr, dstreams_in: DPtr,
        dh_pre: DPtr, dh_post: DPtr, dh_res: DPtr, n_tok: usize, m: usize, hidden: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_mhc_bwd_mix(streams, y, dstreams_out, dsub_in, h_pre, h_res, dstreams_in, dh_pre, dh_post, dh_res, n_tok, m, hidden)
            }));
        }
        if n_tok == 0 {
            return Ok(());
        }
        let st = self.rd::<f32>(streams, n_tok * m * hidden)?;
        let yv = self.rd::<f32>(y, n_tok * hidden)?;
        let dso = self.rd::<f32>(dstreams_out, n_tok * m * hidden)?;
        let dsub = self.rd::<f32>(dsub_in, n_tok * hidden)?;
        let hp = self.rd::<f32>(h_pre, n_tok * m)?;
        let hr = self.rd::<f32>(h_res, n_tok * m * m)?;
        let mut dsi = vec![0.0f32; n_tok * m * hidden];
        let mut dhp = vec![0.0f32; n_tok * m];
        let mut dhpo = vec![0.0f32; n_tok * m];
        let mut dhr = vec![0.0f32; n_tok * m * m];
        for t in 0..n_tok {
            let dsub_t = &dsub[t * hidden..(t + 1) * hidden];
            let yt = &yv[t * hidden..(t + 1) * hidden];
            for j in 0..m {
                let wp = hp[t * m + j];
                let dst = &mut dsi[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                for d in 0..hidden {
                    let mut v = wp * dsub_t[d];
                    for i in 0..m {
                        v += hr[t * m * m + j * m + i] * dso[(t * m + i) * hidden + d];
                    }
                    dst[d] = v;
                }
                let src = &st[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                dhp[t * m + j] = (0..hidden).map(|d| dsub_t[d] * src[d]).sum();
            }
            for i in 0..m {
                let dsoi = &dso[(t * m + i) * hidden..(t * m + i + 1) * hidden];
                dhpo[t * m + i] = (0..hidden).map(|d| dsoi[d] * yt[d]).sum();
                for j in 0..m {
                    let srcj = &st[(t * m + j) * hidden..(t * m + j + 1) * hidden];
                    dhr[t * m * m + j * m + i] = (0..hidden).map(|d| dsoi[d] * srcj[d]).sum();
                }
            }
        }
        self.wr(dstreams_in, &dsi)?;
        self.wr(dh_pre, &dhp)?;
        self.wr(dh_post, &dhpo)?;
        self.wr(dh_res, &dhr)
    }
    fn ds_rope_interleaved_merge(
        &self, nope: DPtr, rope: DPtr, inv_freq: DPtr, dst: DPtr,
        n_tok: usize, n_heads: usize, nope_dim: usize, rope_dim: usize, start_pos: usize, inverse: bool, acc: bool,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_rope_interleaved_merge(nope, rope, inv_freq, dst, n_tok, n_heads, nope_dim, rope_dim, start_pos, inverse, acc)
            }));
        }
        let rows = n_tok * n_heads;
        if rows == 0 {
            return Ok(());
        }
        let hd = nope_dim + rope_dim;
        let mut out = if acc || nope == 0 || (rope_dim > 0 && rope == 0) {
            self.rd::<f32>(dst, rows * hd)?
        } else {
            vec![0.0f32; rows * hd]
        };
        let np = if nope != 0 { Some(self.rd::<f32>(nope, rows * nope_dim)?) } else { None };
        let rp = if rope_dim > 0 && rope != 0 { Some(self.rd::<f32>(rope, rows * rope_dim)?) } else { None };
        let ifr = if rope_dim > 0 && inv_freq != 0 { Some(self.rd::<f32>(inv_freq, rope_dim / 2)?) } else { None };
        for row in 0..rows {
            if let Some(ref npv) = np {
                for d in 0..nope_dim {
                    if acc { out[row * hd + d] += npv[row * nope_dim + d]; } else { out[row * hd + d] = npv[row * nope_dim + d]; }
                }
            }
            if rope_dim > 0 {
                let half = rope_dim / 2;
                let pos = (start_pos + row / n_heads) as f64;
                if let Some(ref ifv) = ifr {
                    for i in 0..half {
                        let a = pos * ifv[i] as f64;
                        let (c, sn) = (a.cos() as f32, a.sin() as f32);
                        let (re, im) = if let Some(ref rpv) = rp {
                            (rpv[row * rope_dim + 2 * i], rpv[row * rope_dim + 2 * i + 1])
                        } else {
                            (out[row * hd + nope_dim + 2 * i], out[row * hd + nope_dim + 2 * i + 1])
                        };
                        let (ore, oim) = if inverse { (re * c + im * sn, -re * sn + im * c) } else { (re * c - im * sn, re * sn + im * c) };
                        if acc {
                            out[row * hd + nope_dim + 2 * i] += ore;
                            out[row * hd + nope_dim + 2 * i + 1] += oim;
                        } else {
                            out[row * hd + nope_dim + 2 * i] = ore;
                            out[row * hd + nope_dim + 2 * i + 1] = oim;
                        }
                    }
                } else if let Some(ref rpv) = rp {
                    for d in 0..rope_dim {
                        if acc { out[row * hd + nope_dim + d] += rpv[row * rope_dim + d]; } else { out[row * hd + nope_dim + d] = rpv[row * rope_dim + d]; }
                    }
                }
            }
        }
        self.wr(dst, &out)
    }
    fn ds_v3_route(
        &self, logits: DPtr, bias: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize, n_group: usize, topk_group: usize,
        scoring: usize, norm_topk_prob: bool, routed_scaling_factor: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_v3_route(
                    logits, bias, topk_idx, topk_weights, tokens, n_experts, top_k, n_group, topk_group,
                    scoring, norm_topk_prob, routed_scaling_factor,
                )
            }));
        }
        if tokens == 0 {
            return Ok(());
        }
        let lv = self.rd::<f32>(logits, tokens * n_experts)?;
        let bv = if bias != 0 { Some(self.rd::<f32>(bias, n_experts)?) } else { None };
        let sf = if scoring == 0 {
            crate::deepseek::ScoringFunc::Sigmoid
        } else {
            crate::deepseek::ScoringFunc::Softmax
        };
        let rr = crate::deepseek::route_group_limited(
            &lv, tokens, n_experts, top_k, n_group, topk_group, sf,
            bv.as_deref(), norm_topk_prob, routed_scaling_factor,
        );
        let idx_i32: Vec<i32> = rr.indices.iter().map(|&x| x as i32).collect();
        self.wr(topk_idx, &idx_i32)?;
        self.wr(topk_weights, &rr.weights)
    }
    fn ds_argmax(&self, logits: DPtr, out_idx: DPtr, vocab: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.ds_argmax(logits, out_idx, vocab)));
        }
        let lv = self.rd::<f32>(logits, vocab)?;
        let mut best_i = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lv.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as i32;
            }
        }
        self.wr(out_idx, &[best_i])
    }
    fn mxfp4_moe_gate_up_swiglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize, limit: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.mxfp4_moe_gate_up_swiglu_decode(
                    x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, top_k, limit,
                )
            }));
        }
        let xv = self.rd::<f32>(x, hidden)?;
        let idxs = if topk_idx != 0 { self.rd::<i32>(topk_idx, top_k)? } else { vec![0i32; top_k] };
        let row_code_bytes = hidden / 2;
        let row_scale_bytes = hidden / 32;
        let exp_code_bytes = (inter * row_code_bytes) as u64;
        let exp_scale_bytes = (inter * row_scale_bytes) as u64;
        let mut out = vec![0.0f32; top_k * inter];
        for slot in 0..top_k {
            let eid = idxs[slot] as u64;
            let gc = self.rd::<u8>(gate_codes + eid * exp_code_bytes, inter * row_code_bytes)?;
            let gs = self.rd::<u8>(gate_scales + eid * exp_scale_bytes, inter * row_scale_bytes)?;
            let uc = self.rd::<u8>(up_codes + eid * exp_code_bytes, inter * row_code_bytes)?;
            let us = self.rd::<u8>(up_scales + eid * exp_scale_bytes, inter * row_scale_bytes)?;
            let gw = helium_kernels::mxfp4_dequantize_host(&gc, &gs, inter, hidden)?;
            let uw = helium_kernels::mxfp4_dequantize_host(&uc, &us, inter, hidden)?;
            for n in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let off = n * hidden;
                for k in 0..hidden {
                    g += xv[k] * gw[off + k];
                    u += xv[k] * uw[off + k];
                }
                if limit > 0.0 {
                    g = g.min(limit);
                    u = u.clamp(-limit, limit);
                }
                let sig = 1.0 / (1.0 + (-g).exp());
                out[slot * inter + n] = g * sig * u;
            }
        }
        self.wr(act_out, &out)
    }
    fn mxfp4_moe_down_reduce_decode(
        &self, act: DPtr, down_codes: DPtr, down_scales: DPtr,
        topk_idx: DPtr, topk_w: DPtr, y: DPtr, hidden: usize, inter: usize, top_k: usize, acc: bool,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.mxfp4_moe_down_reduce_decode(act, down_codes, down_scales, topk_idx, topk_w, y, hidden, inter, top_k, acc)
            }));
        }
        let av = self.rd::<f32>(act, top_k * inter)?;
        let idxs = if topk_idx != 0 { self.rd::<i32>(topk_idx, top_k)? } else { vec![0i32; top_k] };
        let wts = if topk_w != 0 { self.rd::<f32>(topk_w, top_k)? } else { vec![1.0f32; top_k] };
        let row_code_bytes = inter / 2;
        let row_scale_bytes = inter / 32;
        let exp_code_bytes = (hidden * row_code_bytes) as u64;
        let exp_scale_bytes = (hidden * row_scale_bytes) as u64;
        let mut yv = if acc { self.rd::<f32>(y, hidden)? } else { vec![0.0f32; hidden] };
        for slot in 0..top_k {
            let eid = idxs[slot] as u64;
            let wt = wts[slot];
            let dc = self.rd::<u8>(down_codes + eid * exp_code_bytes, hidden * row_code_bytes)?;
            let ds = self.rd::<u8>(down_scales + eid * exp_scale_bytes, hidden * row_scale_bytes)?;
            let dw = helium_kernels::mxfp4_dequantize_host(&dc, &ds, hidden, inter)?;
            let a_row = &av[slot * inter..(slot + 1) * inter];
            for n in 0..hidden {
                let mut dot = 0.0f32;
                let off = n * inter;
                for k in 0..inter {
                    dot += a_row[k] * dw[off + k];
                }
                yv[n] += wt * dot;
            }
        }
        self.wr(y, &yv)
    }

    fn gemma_geglu_fwd(&self, g: DPtr, u: DPtr, out: DPtr, n: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_geglu_fwd(g, u, out, n)));
        }
        if n == 0 { return Ok(()); }
        let gv = self.rd::<f32>(g, n)?;
        let uv = self.rd::<f32>(u, n)?;
        let ov: Vec<f32> = gv.iter().zip(uv.iter()).map(|(&a, &b)| crate::gemma::gelu_tanh(a) * b).collect();
        self.wr(out, &ov)
    }

    fn gemma_geglu_bwd(&self, dact: DPtr, g: DPtr, u: DPtr, dg: DPtr, du: DPtr, n: usize) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_geglu_bwd(dact, g, u, dg, du, n)));
        }
        if n == 0 { return Ok(()); }
        let dv = self.rd::<f32>(dact, n)?;
        let gv = self.rd::<f32>(g, n)?;
        let uv = self.rd::<f32>(u, n)?;
        let mut dgv = vec![0.0f32; n];
        let mut duv = vec![0.0f32; n];
        for i in 0..n {
            dgv[i] = dv[i] * uv[i] * crate::gemma::gelu_tanh_grad(gv[i]);
            duv[i] = dv[i] * crate::gemma::gelu_tanh(gv[i]);
        }
        self.wr(dg, &dgv)?;
        self.wr(du, &duv)
    }

    fn gemma_softcap_fwd(&self, x: DPtr, n: usize, cap: f32) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_softcap_fwd(x, n, cap)));
        }
        if n == 0 { return Ok(()); }
        let mut xv = self.rd::<f32>(x, n)?;
        crate::gemma::apply_softcap_inplace(&mut xv, cap);
        self.wr(x, &xv)
    }

    fn gemma_softcap_bwd(&self, pre_cap: DPtr, dy: DPtr, dx: DPtr, n: usize, cap: f32) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_softcap_bwd(pre_cap, dy, dx, n, cap)));
        }
        if n == 0 { return Ok(()); }
        let pv = self.rd::<f32>(pre_cap, n)?;
        let dyv = self.rd::<f32>(dy, n)?;
        let mut dxv = vec![0.0f32; n];
        crate::gemma::softcap_bwd(&pv, &dyv, cap, &mut dxv);
        self.wr(dx, &dxv)
    }

    fn gemma_attn_fwd(
        &self, q: DPtr, k: DPtr, v: DPtr, out: DPtr, lse_out: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.gemma_attn_fwd(q, k, v, out, lse_out, n_q, total_kv, start_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
            }));
        }
        if n_q == 0 { return Ok(()); }
        let qv = self.rd::<f32>(q, n_q * n_heads * head_dim)?;
        let kv = self.rd::<f32>(k, total_kv * n_kv_heads * head_dim)?;
        let vv = self.rd::<f32>(v, total_kv * n_kv_heads * head_dim)?;
        let cap = if softcap > 0.0 { Some(softcap) } else { None };
        let groups = n_heads / n_kv_heads;
        let mut ov = vec![0.0f32; n_q * n_heads * head_dim];
        let mut lse = vec![f32::NEG_INFINITY; n_q * n_heads];
        let mut scores = vec![0.0f32; total_kv];
        for t in 0..n_q {
            let qpos = start_pos + t;
            let kv_end = (qpos + 1).min(total_kv);
            let kv_start = if sliding_window > 0 && kv_end > sliding_window { kv_end - sliding_window } else { 0 };
            for head in 0..n_heads {
                let kvh = head / groups;
                let qr = &qv[(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                let mut mx = f32::NEG_INFINITY;
                for j in kv_start..kv_end {
                    let kr = &kv[(j * n_kv_heads + kvh) * head_dim..(j * n_kv_heads + kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim { dot += qr[d] * kr[d]; }
                    let mut s = dot * scale;
                    if let Some(c) = cap { s = c * (s / c).tanh(); }
                    scores[j] = s;
                    if s > mx { mx = s; }
                }
                let mut sum = 0.0f32;
                for j in kv_start..kv_end {
                    let p = (scores[j] - mx).exp();
                    scores[j] = p;
                    sum += p;
                }
                lse[t * n_heads + head] = if sum > 0.0 { mx + sum.ln() } else { f32::NEG_INFINITY };
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let dst = &mut ov[(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                for j in kv_start..kv_end {
                    let p = scores[j] * inv;
                    let vr = &vv[(j * n_kv_heads + kvh) * head_dim..(j * n_kv_heads + kvh + 1) * head_dim];
                    for d in 0..head_dim { dst[d] += p * vr[d]; }
                }
            }
        }
        self.wr(out, &ov)?;
        if lse_out != 0 {
            self.wr(lse_out, &lse)?;
        }
        Ok(())
    }

    fn gemma_attn_bwd(
        &self, q: DPtr, k: DPtr, v: DPtr, _out: DPtr, _lse: DPtr, dout: DPtr,
        dq: DPtr, dk: DPtr, dv: DPtr,
        n_q: usize, total_kv: usize, start_pos: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
        scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.gemma_attn_bwd(q, k, v, _out, _lse, dout, dq, dk, dv, n_q, total_kv, start_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
            }));
        }
        if n_q == 0 { return Ok(()); }
        let qv = self.rd::<f32>(q, n_q * n_heads * head_dim)?;
        let kv = self.rd::<f32>(k, total_kv * n_kv_heads * head_dim)?;
        let vv = self.rd::<f32>(v, total_kv * n_kv_heads * head_dim)?;
        let dov = self.rd::<f32>(dout, n_q * n_heads * head_dim)?;
        let mut dkv_acc = self.rd::<f32>(dk, total_kv * n_kv_heads * head_dim)?;
        let mut dvv_acc = self.rd::<f32>(dv, total_kv * n_kv_heads * head_dim)?;
        let cap = if softcap > 0.0 { Some(softcap) } else { None };
        let (dqv, dkv, dvv) = if start_pos == 0 && n_q == total_kv {
            crate::gemma::gemma_attn_bwd_cpu(&qv, &kv, &vv, &dov, n_q, n_heads, n_kv_heads, head_dim, scale, sliding_window, cap)
        } else {
            return Err("gemma_attn_bwd host: requires start_pos == 0 && n_q == total_kv".into());
        };
        for (a, &b) in dkv_acc.iter_mut().zip(dkv.iter()) { *a += b; }
        for (a, &b) in dvv_acc.iter_mut().zip(dvv.iter()) { *a += b; }
        self.wr(dq, &dqv)?;
        self.wr(dk, &dkv_acc)?;
        self.wr(dv, &dvv_acc)
    }

    fn gemma_rmsnorm_add_fwd(
        &self, x: DPtr, w: DPtr, residual: DPtr, rows: usize, dim: usize, eps: f32, post_scale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_rmsnorm_add_fwd(x, w, residual, rows, dim, eps, post_scale)));
        }
        if rows == 0 { return Ok(()); }
        let xv = self.rd::<f32>(x, rows * dim)?;
        let wv = if w != 0 { self.rd::<f32>(w, dim)? } else { vec![1.0f32; dim] };
        let mut rv = self.rd::<f32>(residual, rows * dim)?;
        let mut norm = vec![0.0f32; rows * dim];
        let mut inv = vec![0.0f32; rows];
        rmsnorm_rows(&xv, &wv, rows, dim, eps, &mut norm, &mut inv);
        for (r, &n) in rv.iter_mut().zip(norm.iter()) {
            *r = (*r + n) * post_scale;
        }
        self.wr(residual, &rv)
    }

    fn mxfp4_gate_up_geglu_fwd(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        out: DPtr, m: usize, n: usize, k: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.mxfp4_gate_up_geglu_fwd(x, gate_codes, gate_scales, up_codes, up_scales, out, m, n, k)
            }));
        }
        if m == 0 || n == 0 { return Ok(()); }
        let xv = self.rd::<f32>(x, m * k)?;
        let gc = self.rd::<u8>(gate_codes, n * (k / 2))?;
        let gs = self.rd::<u8>(gate_scales, n * (k / crate::mxfp4::MXFP4_BLOCK))?;
        let uc = self.rd::<u8>(up_codes, n * (k / 2))?;
        let us = self.rd::<u8>(up_scales, n * (k / crate::mxfp4::MXFP4_BLOCK))?;
        let gw = crate::mxfp4::MxFp4Tensor { out_dim: n, in_dim: k, codes: gc, scales: gs }.dequantize();
        let uw = crate::mxfp4::MxFp4Tensor { out_dim: n, in_dim: k, codes: uc, scales: us }.dequantize();
        let mut ov = vec![0.0f32; m * n];
        for r in 0..m {
            let xr = &xv[r * k..(r + 1) * k];
            for row in 0..n {
                let mut dg = 0.0f32;
                let mut du = 0.0f32;
                let base = row * k;
                for j in 0..k {
                    let xj = xr[j];
                    dg += xj * gw[base + j];
                    du += xj * uw[base + j];
                }
                ov[r * n + row] = crate::gemma::gelu_tanh(dg) * du;
            }
        }
        self.wr(out, &ov)
    }

    fn gemma_route_fwd(
        &self, logits: DPtr, per_expert_scale: DPtr, topk_idx: DPtr, topk_weights: DPtr,
        tokens: usize, n_experts: usize, top_k: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.gemma_route_fwd(logits, per_expert_scale, topk_idx, topk_weights, tokens, n_experts, top_k)
            }));
        }
        if tokens == 0 { return Ok(()); }
        let lv = self.rd::<f32>(logits, tokens * n_experts)?;
        let pes = if per_expert_scale != 0 {
            self.rd::<f32>(per_expert_scale, n_experts)?
        } else {
            vec![1.0f32; n_experts]
        };
        let mut idx_out = vec![0i32; tokens * top_k];
        let mut w_out = vec![0.0f32; tokens * top_k];
        for t in 0..tokens {
            let row = &lv[t * n_experts..(t + 1) * n_experts];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = row.iter().map(|&x| (x - mx).exp()).collect();
            let sum: f32 = probs.iter().sum();
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for p in &mut probs { *p *= inv; }
            let mut pairs: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_sum: f32 = pairs[..top_k].iter().map(|p| p.1).sum::<f32>().max(1e-20);
            for k in 0..top_k {
                let (e, p) = pairs[k];
                idx_out[t * top_k + k] = e as i32;
                w_out[t * top_k + k] = (p / top_sum) * pes[e];
            }
        }
        self.wr(topk_idx, &idx_out)?;
        self.wr(topk_weights, &w_out)
    }

    fn mxfp4_moe_gate_up_geglu_decode(
        &self, x: DPtr, gate_codes: DPtr, gate_scales: DPtr, up_codes: DPtr, up_scales: DPtr,
        topk_idx: DPtr, act_out: DPtr, hidden: usize, inter: usize, top_k: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.mxfp4_moe_gate_up_geglu_decode(x, gate_codes, gate_scales, up_codes, up_scales, topk_idx, act_out, hidden, inter, top_k)
            }));
        }
        if inter == 0 || top_k == 0 { return Ok(()); }
        let xv = self.rd::<f32>(x, hidden)?;
        let eids = if topk_idx != 0 { self.rd::<i32>(topk_idx, top_k)? } else { vec![0i32; top_k] };
        let c_stride = inter * (hidden / 2);
        let s_stride = inter * (hidden / crate::mxfp4::MXFP4_BLOCK);
        let mut out = vec![0.0f32; top_k * inter];
        for (slot, &eid) in eids.iter().enumerate() {
            let e = eid as usize;
            let gc = self.rd::<u8>(gate_codes + (e * c_stride) as u64, c_stride)?;
            let gs = self.rd::<u8>(gate_scales + (e * s_stride) as u64, s_stride)?;
            let uc = self.rd::<u8>(up_codes + (e * c_stride) as u64, c_stride)?;
            let us = self.rd::<u8>(up_scales + (e * s_stride) as u64, s_stride)?;
            let gw = crate::mxfp4::MxFp4Tensor { out_dim: inter, in_dim: hidden, codes: gc, scales: gs }.dequantize();
            let uw = crate::mxfp4::MxFp4Tensor { out_dim: inter, in_dim: hidden, codes: uc, scales: us }.dequantize();
            for row in 0..inter {
                let base = row * hidden;
                let mut dg = 0.0f32;
                let mut du = 0.0f32;
                for j in 0..hidden {
                    dg += xv[j] * gw[base + j];
                    du += xv[j] * uw[base + j];
                }
                out[slot * inter + row] = crate::gemma::gelu_tanh(dg) * du;
            }
        }
        self.wr(act_out, &out)
    }

    fn gemma_kv_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_cache: DPtr, v_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| hb.gemma_kv_scatter_pos(k_src, v_src, k_cache, v_cache, d_pos, row_elems)));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        let kv = self.rd::<f32>(k_src, row_elems)?;
        let vv = self.rd::<f32>(v_src, row_elems)?;
        let off = (pos * row_elems * 4) as u64;
        self.wr(k_cache + off, &kv)?;
        self.wr(v_cache + off, &vv)
    }

    fn gemma_attn_decode_pos(
        &self, q: DPtr, k_cache: DPtr, v_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.gemma_attn_decode_pos(q, k_cache, v_cache, out, d_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        self.gemma_attn_fwd(q, k_cache, v_cache, out, 0, 1, pos + 1, pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
    }

    fn ds_rope_interleaved_split_pos(
        &self, src: DPtr, inv_freq: DPtr, nope_out: DPtr, rope_out: DPtr,
        n_heads: usize, nope_dim: usize, rope_dim: usize, d_pos: DPtr, cs_scale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_rope_interleaved_split_pos(src, inv_freq, nope_out, rope_out, n_heads, nope_dim, rope_dim, d_pos, cs_scale)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        self.ds_rope_interleaved_split(src, inv_freq, nope_out, rope_out, 1, n_heads, nope_dim, rope_dim, pos)?;
        if rope_out != 0 && rope_dim > 0 && cs_scale != 1.0 {
            self.ds_axpy(rope_out, rope_out, n_heads * rope_dim, cs_scale - 1.0)?;
        }
        Ok(())
    }

    fn ds_mla_kv_scatter_pos(
        &self, kvb_src: DPtr, k_pe_src: DPtr, kn_cache: DPtr, kp_cache: DPtr, v_cache: DPtr,
        d_pos: DPtr, n_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_mla_kv_scatter_pos(kvb_src, k_pe_src, kn_cache, kp_cache, v_cache, d_pos, n_heads, nope_dim, rope_dim, v_dim)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        let kn_dst = kn_cache + (pos * n_heads * nope_dim * 4) as u64;
        let v_dst = v_cache + (pos * n_heads * v_dim * 4) as u64;
        self.ds_rope_interleaved_split(kvb_src, 0, kn_dst, v_dst, 1, n_heads, nope_dim, v_dim, 0)?;
        if k_pe_src != 0 && kp_cache != 0 && rope_dim > 0 {
            let kp_dst = kp_cache + (pos * rope_dim * 4) as u64;
            self.copy_d2d(kp_dst, k_pe_src, rope_dim * 4)?;
        }
        Ok(())
    }

    fn ds_mla_attn_decode_pos(
        &self, q_nope: DPtr, q_rope: DPtr, k_nope: DPtr, k_pe: DPtr, v: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, nope_dim: usize, rope_dim: usize, v_dim: usize, scale: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.ds_mla_attn_decode_pos(q_nope, q_rope, k_nope, k_pe, v, out, d_pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, scale)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        self.ds_csa_attn_fwd(q_nope, q_rope, k_nope, k_pe, v, 0, 0, out, 0, 1, pos + 1, pos, n_heads, n_kv_heads, nope_dim, rope_dim, v_dim, 0, scale)
    }

    fn kv_f32_to_fp8_scatter_pos(
        &self, k_src: DPtr, v_src: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, d_pos: DPtr, row_elems: usize,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.kv_f32_to_fp8_scatter_pos(k_src, v_src, k_fp8_cache, v_fp8_cache, d_pos, row_elems)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        let kv = self.rd::<f32>(k_src, row_elems)?;
        let vv = self.rd::<f32>(v_src, row_elems)?;
        let k_u8: Vec<u8> = kv.iter().map(|&x| helium_kernels::decode_gpu::f32_to_fp8_e4m3fn(x)).collect();
        let v_u8: Vec<u8> = vv.iter().map(|&x| helium_kernels::decode_gpu::f32_to_fp8_e4m3fn(x)).collect();
        let off = (pos * row_elems) as u64;
        self.wr(k_fp8_cache + off, &k_u8)?;
        self.wr(v_fp8_cache + off, &v_u8)
    }

    fn gemma_attn_decode_pos_fp8(
        &self, q: DPtr, k_fp8_cache: DPtr, v_fp8_cache: DPtr, out: DPtr, d_pos: DPtr,
        n_heads: usize, n_kv_heads: usize, head_dim: usize, scale: f32, sliding_window: usize, softcap: f32,
    ) -> BResult {
        if self.deferring() {
            return self.enqueue(Box::new(move |hb| {
                hb.gemma_attn_decode_pos_fp8(q, k_fp8_cache, v_fp8_cache, out, d_pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
            }));
        }
        let pos = self.rd::<i32>(d_pos, 1)?[0] as usize;
        let total_kv = pos + 1;
        let row_elems = n_kv_heads * head_dim;
        let k_u8 = self.rd::<u8>(k_fp8_cache, total_kv * row_elems)?;
        let v_u8 = self.rd::<u8>(v_fp8_cache, total_kv * row_elems)?;
        let k_f32: Vec<f32> = k_u8.iter().map(|&b| helium_kernels::decode_gpu::fp8_e4m3fn_to_f32(b)).collect();
        let v_f32: Vec<f32> = v_u8.iter().map(|&b| helium_kernels::decode_gpu::fp8_e4m3fn_to_f32(b)).collect();
        let dk = self.alloc(k_f32.len() * 4)?;
        let dv = self.alloc(v_f32.len() * 4)?;
        let res = (|| {
            self.wr(dk, &k_f32)?;
            self.wr(dv, &v_f32)?;
            self.gemma_attn_fwd(q, dk, dv, out, 0, 1, total_kv, pos, n_heads, n_kv_heads, head_dim, scale, sliding_window, softcap)
        })();
        self.free(dk);
        self.free(dv);
        res
    }
}

/// Per-head RMSNorm (optional) + rotate-half RoPE exactly like the CPU reference (f32 angle, f64 cos/sin).
fn head_norm_rope(x: &mut [f32], w: Option<&[f32]>, eps: f32, inv: &[f32], pos: usize) {
    let hd = x.len();
    if let Some(w) = w {
        let src = x.to_vec();
        let mut inv_rms = [0.0f32];
        rmsnorm_rows(&src, w, 1, hd, eps, x, &mut inv_rms);
    }
    let (cs, sn): (Vec<f32>, Vec<f32>) = inv
        .iter()
        .map(|&f| {
            let a = (pos as f32) * f;
            ((a as f64).cos() as f32, (a as f64).sin() as f32)
        })
        .unzip();
    rope_apply(x, &cs, &sn);
}

/// Host stand-in for `hsf_sample`: greedy = argmax of the raw logits (ties -> lowest id); otherwise the GPU
/// filter order (penalty once per distinct history token, temperature, top-k, min-p, top-p over the top-k
/// mass) and a Gumbel-max draw from a hash of (seed, stream, step, token). Distributionally equivalent to the
/// GPU sampler, not bit-identical (Philox is not reproduced).
fn host_sample(raw: &[f32], hist: &[i32], p: &SampleArgs, stream: i32, step: i32) -> usize {
    let v = raw.len();
    if p.temperature <= 0.0 {
        let mut best = 0;
        for i in 1..v {
            if raw[i] > raw[best] {
                best = i;
            }
        }
        return best;
    }
    let mut l = raw.to_vec();
    if (p.repetition_penalty - 1.0).abs() > 1e-6 {
        let mut seen = std::collections::HashSet::new();
        for &t in hist {
            if t >= 0 && (t as usize) < v && seen.insert(t) {
                let x = &mut l[t as usize];
                *x = if *x > 0.0 { *x / p.repetition_penalty } else { *x * p.repetition_penalty };
            }
        }
    }
    let z: Vec<f32> = l.iter().map(|&x| if x.is_nan() { f32::NEG_INFINITY } else { x / p.temperature }).collect();
    let mut order: Vec<usize> = (0..v).collect();
    order.sort_by(|&a, &b| z[b].partial_cmp(&z[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    if p.top_k > 0 && p.top_k < v {
        order.truncate(p.top_k);
    }
    let zmax = z[order[0]];
    let mass: Vec<f64> = order.iter().map(|&i| ((z[i] - zmax) as f64).exp()).collect();
    let total: f64 = mass.iter().sum();
    let mut kept: Vec<usize> = Vec::new();
    let mut acc = 0.0;
    for (j, &i) in order.iter().enumerate() {
        if p.min_p > 0.0 && ((z[i] - zmax) as f64) < (p.min_p as f64).ln() {
            continue;
        }
        kept.push(i);
        acc += mass[j];
        if p.top_p < 1.0 && acc >= p.top_p as f64 * total {
            break;
        }
    }
    let mut best = (f64::NEG_INFINITY, kept[0]);
    for &i in &kept {
        let mut hsh = p.seed ^ (stream as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (step as u64).wrapping_mul(0xC2B2AE3D27D4EB4F) ^ (i as u64).wrapping_mul(0x165667B19E3779F9);
        hsh ^= hsh >> 33;
        hsh = hsh.wrapping_mul(0xff51afd7ed558ccd);
        hsh ^= hsh >> 33;
        hsh = hsh.wrapping_mul(0xc4ceb9fe1a85ec53);
        hsh ^= hsh >> 33;
        let u = ((hsh >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let g = (z[i] - zmax) as f64 - (-u.ln()).ln();
        if g > best.0 {
            best = (g, i);
        }
    }
    best.1
}

impl HostBackend {
    fn lora_ab(&self, l: &MoeLoraDev, e: usize, j: usize, inp: usize, out: usize) -> BResult<(Vec<f32>, Vec<f32>)> {
        let a = self.rd::<f32>(l.a[j] + (e * l.astride[j] * 4) as u64, l.r * inp)?;
        let b = self.rd::<f32>(l.b[j] + (e * l.bstride[j] * 4) as u64, out * l.r)?;
        Ok((a, b))
    }

    /// y += s (x A^T) B^T for expert e, projection j.
    #[allow(clippy::too_many_arguments)]
    fn lora_fwd_add(&self, l: &MoeLoraDev, e: usize, j: usize, x: &[f32], nt: usize, inp: usize, out: usize, y: &mut [f32]) -> BResult {
        let (a, b) = self.lora_ab(l, e, j, inp, out)?;
        let mut t = vec![0.0f32; nt * l.r];
        mm(false, true, nt, l.r, inp, 1.0, x, &a, 0.0, &mut t);
        mm(false, true, nt, out, l.r, l.scale, &t, &b, 1.0, y);
        Ok(())
    }

    /// dx += s (dy B) A and the LoRA grads (+=) of expert e, projection j (same math as the CPU reference).
    #[allow(clippy::too_many_arguments)]
    fn lora_bwd_add(&self, l: &MoeLoraDev, e: usize, j: usize, x: &[f32], dy: &[f32], nt: usize, inp: usize, out: usize, dx: &mut [f32]) -> BResult {
        let (a, b) = self.lora_ab(l, e, j, inp, out)?;
        let r = l.r;
        let mut du = vec![0.0f32; nt * r];
        mm(false, false, nt, r, out, l.scale, dy, &b, 0.0, &mut du);
        mm(false, false, nt, inp, r, 1.0, &du, &a, 1.0, dx);
        if l.ga[j] != 0 && l.gb[j] != 0 {
            let mut u = vec![0.0f32; nt * r];
            mm(false, true, nt, r, inp, 1.0, x, &a, 0.0, &mut u);
            let (pa, pb) = (l.ga[j] + (e * l.astride[j] * 4) as u64, l.gb[j] + (e * l.bstride[j] * 4) as u64);
            let mut gb = self.rd::<f32>(pb, out * r)?;
            mm(true, false, out, r, nt, l.scale, dy, &u, 1.0, &mut gb);
            let mut ga = self.rd::<f32>(pa, r * inp)?;
            mm(true, false, r, inp, nt, 1.0, &du, x, 1.0, &mut ga);
            self.wr(pb, &gb)?;
            self.wr(pa, &ga)?;
        }
        Ok(())
    }

    /// (sequence, position) of every query row of a batch descriptor.
    fn batch_rows(&self, b: &AttnBatchDev) -> BResult<Vec<(usize, usize)>> {
        let kv = self.rd::<i32>(b.kv_len, b.n_seqs)?;
        let mut rows = Vec::with_capacity(b.n_q);
        if b.cu_q == 0 {
            if b.n_q != b.n_seqs {
                return Err("decode batch: n_q != n_seqs".into());
            }
            for (q, &l) in kv.iter().enumerate() {
                if l < 1 {
                    return Err("decode batch: kv_len < 1".into());
                }
                rows.push((q, l as usize - 1));
            }
        } else {
            let cu = self.rd::<i32>(b.cu_q, b.n_seqs + 1)?;
            for q in 0..b.n_seqs {
                let n = (cu[q + 1] - cu[q]) as i64;
                if n > b.max_q as i64 || kv[q] as i64 - n < 0 {
                    return Err("chunk batch: bad cu_q / kv_len / max_q".into());
                }
                for r in 0..n {
                    rows.push((q, (kv[q] as i64 - n + r) as usize));
                }
            }
            if rows.len() != b.n_q {
                return Err("chunk batch: n_q != cu_q[n_seqs]".into());
            }
        }
        Ok(rows)
    }

    fn kv_addr(&self, c: &KvDev, pool: DPtr, q: usize, pos: usize, h: usize) -> BResult<DPtr> {
        let page = self.rd::<i32>(c.block_table + ((q * c.bt_stride + pos / c.page_size) * 4) as u64, 1)?[0];
        if page < 0 {
            return Err("negative page id".into());
        }
        let e = ((page as usize * c.n_kv_heads + h) * c.page_size + pos % c.page_size) * c.head_dim;
        Ok(pool + (e * c.dtype.bytes()) as u64)
    }

    fn kv_write(&self, c: &KvDev, q: usize, pos: usize, h: usize, pool: DPtr, x: &[f32]) -> BResult {
        let a = self.kv_addr(c, pool, q, pos, h)?;
        match c.dtype {
            helium_kernels::decode_gpu::KvDtype::F32 => self.wr(a, x),
            helium_kernels::decode_gpu::KvDtype::Bf16 => self.wr(a, &x.iter().map(|&v| crate::st::f32_to_bf16(v)).collect::<Vec<u16>>()),
            helium_kernels::decode_gpu::KvDtype::Fp8 => {
                self.wr(a, &x.iter().map(|&v| helium_kernels::decode_gpu::f32_to_fp8_e4m3fn(v)).collect::<Vec<u8>>())
            }
        }
    }

    fn kv_read(&self, c: &KvDev, q: usize, pos: usize, h: usize, pool: DPtr) -> BResult<Vec<f32>> {
        let a = self.kv_addr(c, pool, q, pos, h)?;
        match c.dtype {
            helium_kernels::decode_gpu::KvDtype::F32 => self.rd::<f32>(a, c.head_dim),
            helium_kernels::decode_gpu::KvDtype::Bf16 => self.bf16_mat(a, c.head_dim),
            helium_kernels::decode_gpu::KvDtype::Fp8 => {
                Ok(self.rd::<u8>(a, c.head_dim)?.into_iter().map(helium_kernels::decode_gpu::fp8_e4m3fn_to_f32).collect())
            }
        }
    }

    /// Causal attention of every batch row over its sequence's cached keys (same arithmetic as the CPU
    /// reference `attn_fwd`).
    #[allow(clippy::too_many_arguments)]
    fn attn_rows(&self, c: &KvDev, b: &AttnBatchDev, q: DPtr, qs: usize, out: DPtr, os: usize, nh: usize, scale: f32) -> BResult {
        let rows = self.batch_rows(b)?;
        let (hd, nkv) = (c.head_dim, c.n_kv_heads);
        let rep = nh / nkv;
        for (r, &(sq, pos)) in rows.iter().enumerate() {
            let qv = self.rd::<f32>(q + (r * qs * 4) as u64, nh * hd)?;
            let mut keys = Vec::with_capacity(nkv);
            let mut vals = Vec::with_capacity(nkv);
            for g in 0..nkv {
                let (mut kk, mut vv) = (Vec::with_capacity(pos + 1), Vec::with_capacity(pos + 1));
                for j in 0..=pos {
                    kk.push(self.kv_read(c, sq, j, g, c.k)?);
                    vv.push(self.kv_read(c, sq, j, g, c.v)?);
                }
                keys.push(kk);
                vals.push(vv);
            }
            let mut o = vec![0.0f32; nh * hd];
            let mut sc = vec![0.0f32; pos + 1];
            for h in 0..nh {
                let g = h / rep;
                let qi = &qv[h * hd..(h + 1) * hd];
                let mut m = f32::NEG_INFINITY;
                for j in 0..=pos {
                    let d: f32 = qi.iter().zip(&keys[g][j]).map(|(x, y)| x * y).sum();
                    sc[j] = d * scale;
                    m = m.max(sc[j]);
                }
                let mut ssum = 0.0f32;
                for s in sc.iter_mut() {
                    *s = (*s - m).exp();
                    ssum += *s;
                }
                let oh = &mut o[h * hd..(h + 1) * hd];
                for j in 0..=pos {
                    let pr = sc[j] / ssum;
                    for (a, &vv) in oh.iter_mut().zip(&vals[g][j]) {
                        *a += pr * vv;
                    }
                }
            }
            self.wr(out + (r * os * 4) as u64, &o)?;
        }
        Ok(())
    }
}
