//! Safe and unsafe Rust FFI bindings to Helium Superfluid's C++20 compute kernels.

pub mod decode_gpu;
pub mod deepseek_ops;
mod dense;
mod moe_ops;
mod qlora;

pub use deepseek_ops::*;
pub use dense::*;
pub use moe_ops::*;
pub use qlora::*;

unsafe extern "C" {
    /// Sets the CPU worker thread count for parallel kernel execution.
    pub fn hsf_set_num_threads(n: i32);
    /// Returns the active CPU worker thread count.
    pub fn hsf_get_num_threads() -> i32;
    /// Selects the active compute backend (`0`=CPU, `1`=Metal, `2`=CUDA, `3`=TPU).
    pub fn hsf_set_backend(backend: i32);
    /// Returns the active compute backend identifier.
    pub fn hsf_get_backend() -> i32;
    /// Returns a static null-terminated C string naming the active compute backend.
    pub fn hsf_backend_name() -> *const std::os::raw::c_char;
    /// Invalidates any device-cached weight buffers after host-side weight mutations.
    pub fn hsf_invalidate_weights();
    /// Returns non-zero if Apple Metal acceleration is available at runtime.
    pub fn hsf_metal_available() -> i32;
    /// Apple Metal single-token NF4 matrix-vector multiply (`y[n] = W_nf4[n, k] @ x[k]`).
    pub fn hsf_metal_nf4_matvec(
        x: *const f32, codes: *const u8, absmax: *const f32, y: *mut f32, n: i32, k: i32,
    ) -> i32;
    /// Apple Metal single-token OCP MXFP4 matrix-vector multiply (`y[n] = W_mxfp4[n, k] @ x[k]`).
    pub fn hsf_metal_mxfp4_matvec(
        x: *const f32, codes: *const u8, scales: *const u8, y: *mut f32, n: i32, k: i32,
    ) -> i32;
    /// Returns non-zero if NVIDIA CUDA acceleration is available at runtime.
    pub fn hsf_cuda_available() -> i32;
    /// Returns non-zero if TPU/XLA acceleration is available at runtime.
    pub fn hsf_tpu_available() -> i32;
}

/// Hardware execution backend for Helium Superfluid kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DeviceBackend {
    /// Multi-threaded CPU / SIMD / BLAS backend.
    Cpu = 0,
    /// Apple Metal GPU backend.
    Metal = 1,
    /// NVIDIA CUDA / cuBLAS backend.
    Cuda = 2,
    /// Google TPU / XLA backend.
    Tpu = 3,
}

/// Selects the active compute backend.
pub fn set_backend(backend: DeviceBackend) {
    unsafe { hsf_set_backend(backend as i32) };
}

/// Invalidates cached device weights so subsequent calls re-upload modified host buffers.
pub fn invalidate_weights() {
    unsafe { hsf_invalidate_weights() };
}

/// Returns the currently active [`DeviceBackend`].
pub fn get_backend() -> DeviceBackend {
    match unsafe { hsf_get_backend() } {
        1 => DeviceBackend::Metal,
        2 => DeviceBackend::Cuda,
        3 => DeviceBackend::Tpu,
        _ => DeviceBackend::Cpu,
    }
}

/// Returns the human-readable name of the active compute backend.
pub fn backend_name() -> String {
    unsafe {
        let ptr = hsf_backend_name();
        std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// Returns `true` if Apple Metal GPU acceleration is available at runtime.
pub fn metal_available() -> bool {
    unsafe { hsf_metal_available() > 0 }
}

/// Run a single-token NF4 matvec on Apple Metal if available; returns `true` if executed on Metal.
pub fn metal_nf4_matvec(x: &[f32], codes: &[u8], absmax: &[f32], y: &mut [f32], n: usize, k: usize) -> bool {
    if n == 0 || k == 0 || k % 64 != 0 || x.len() < k || y.len() < n
        || codes.len() < n * (k / 2) || absmax.len() < n * (k / 64)
    {
        return false;
    }
    unsafe { hsf_metal_nf4_matvec(x.as_ptr(), codes.as_ptr(), absmax.as_ptr(), y.as_mut_ptr(), n as i32, k as i32) > 0 }
}

/// Run a single-token OCP MXFP4 matvec on Apple Metal if available; returns `true` if executed on Metal.
pub fn metal_mxfp4_matvec(x: &[f32], codes: &[u8], scales: &[u8], y: &mut [f32], n: usize, k: usize) -> bool {
    if n == 0 || k == 0 || k % 32 != 0 || x.len() < k || y.len() < n
        || codes.len() < n * (k / 2) || scales.len() < n * (k / 32)
    {
        return false;
    }
    unsafe { hsf_metal_mxfp4_matvec(x.as_ptr(), codes.as_ptr(), scales.as_ptr(), y.as_mut_ptr(), n as i32, k as i32) > 0 }
}

/// Returns `true` if a CUDA-capable device and runtime are available.
pub fn cuda_available() -> bool {
    unsafe { hsf_cuda_available() > 0 }
}

/// Returns the number of visible CUDA devices (`0` if CUDA is unavailable).
pub fn cuda_device_count() -> usize {
    unsafe { hsf_cuda_available().max(0) as usize }
}

/// Automatically selects the fastest available backend (`Cuda` -> `Tpu` -> `Metal` -> `Cpu`).
pub fn auto_select_backend() -> DeviceBackend {
    if unsafe { hsf_cuda_available() } > 0 {
        set_backend(DeviceBackend::Cuda);
        DeviceBackend::Cuda
    } else if unsafe { hsf_tpu_available() } > 0 {
        set_backend(DeviceBackend::Tpu);
        DeviceBackend::Tpu
    } else if unsafe { hsf_metal_available() } > 0 {
        set_backend(DeviceBackend::Metal);
        DeviceBackend::Metal
    } else {
        set_backend(DeviceBackend::Cpu);
        DeviceBackend::Cpu
    }
}

/// Sets the CPU kernel thread count.
pub fn set_num_threads(n: usize) {
    unsafe { hsf_set_num_threads(n as i32) };
}

/// Returns the active CPU kernel thread count.
pub fn get_num_threads() -> usize {
    unsafe { hsf_get_num_threads() as usize }
}
