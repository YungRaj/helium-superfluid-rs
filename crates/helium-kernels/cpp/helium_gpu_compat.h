// Unified NVIDIA CUDA / AMD ROCm HIP compatibility layer for Helium Superfluid GPU kernels.
//
// Under NVIDIA CUDA (`nvcc` or `clang -x cuda`): zero-overhead passthrough to native CUDA headers
// and warp-32 intrinsics.
// Under AMD ROCm (`hipcc -D__HIP_PLATFORM_AMD__`): maps CUDA runtime, streams, events, HIP Graphs,
// hipBLAS, hipBLASLt, hip_bfloat16, and wavefront-portable warp primitives (wave64 on CDNA MI250/MI300X
// `gfx9*`, wave32 on RDNA3/4 `gfx11*`/`gfx12*`).
#pragma once

#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(HELIUM_USE_ROCM)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

// ---- Wavefront size (wave64 on CDNA MI100/MI250/MI300X, wave32 on RDNA3/4) ----
#if defined(__GFX9__) || defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define HSF_WARP_SIZE 64
#define HSF_WARP_SHIFT 6
#define HSF_WARP_MASK 63
typedef uint64_t hsf_lane_mask_t;
#define HSF_FULL_MASK 0xffffffffffffffffULL
#else
// On host code compiled for gfx942 (MI300X), __GFX9__ isn't defined on the host pass, so
// kernels that index warps dynamically should use `HSF_DEV_WARP_SIZE` on device and max 64 in smem.
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define HSF_WARP_SIZE 64
#define HSF_WARP_SHIFT 6
#define HSF_WARP_MASK 63
typedef uint64_t hsf_lane_mask_t;
#define HSF_FULL_MASK 0xffffffffffffffffULL
#else
#define HSF_WARP_SIZE 32
#define HSF_WARP_SHIFT 5
#define HSF_WARP_MASK 31
typedef uint32_t hsf_lane_mask_t;
#define HSF_FULL_MASK 0xffffffffu
#endif
#endif

// ---- CUDA Runtime -> HIP Runtime ----
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaStream_t hipStream_t
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaEvent_t hipEvent_t
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceAttr hipDeviceAttribute_t
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaFreeHost hipHostFree
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
static inline hipError_t hsf_hip_graph_instantiate(hipGraphExec_t* exec, hipGraph_t g, unsigned long long /*flags*/) {
    return hipGraphInstantiate(exec, g, nullptr, nullptr, 0);
}
static inline hipError_t hsf_hip_graph_instantiate(hipGraphExec_t* exec, hipGraph_t g, hipGraphNode_t* err_node, char* log_buf, size_t buf_sz) {
    return hipGraphInstantiate(exec, g, err_node, log_buf, buf_sz);
}
#define cudaGraphInstantiate hsf_hip_graph_instantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphDestroy hipGraphDestroy
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString
#define cudaMemGetInfo hipMemGetInfo
template <typename F>
static inline hipError_t hsf_hip_func_set_attr(F fn, hipFuncAttribute attr, int val) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(fn), attr, val);
}
#define cudaFuncSetAttribute hsf_hip_func_set_attr

// ---- cuBLAS -> hipBLAS ----
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define cublasOperation_t hipblasOperation_t
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSetWorkspace(h, ptr, sz) (HIPBLAS_STATUS_SUCCESS)
#define cublasSetMathMode(h, m) (HIPBLAS_STATUS_SUCCESS)
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_TF32_TENSOR_OP_MATH 0
#define cublasSgemm hipblasSgemm
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_16BF HIPBLAS_COMPUTE_32F
#define cudaDataType hipDataType
#define cudaDataType_t hipDataType
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#else
#define cublasComputeType_t hipblasDatatype_t
#define CUBLAS_COMPUTE_32F HIPBLAS_R_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_R_32F
#define CUBLAS_COMPUTE_32F_FAST_16BF HIPBLAS_R_32F
#define cudaDataType hipblasDatatype_t
#define cudaDataType_t hipblasDatatype_t
#define CUDA_R_32F HIPBLAS_R_32F
#define CUDA_R_16BF HIPBLAS_R_16B
#define CUDA_R_16F HIPBLAS_R_16F
#endif
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#if defined(HIP_R_8F_E4M3)
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3
#elif defined(HIP_R_8F_E4M3_FNUZ)
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3_FNUZ
#endif

// ---- cuBLASLt -> hipBLASLt (opt-in when HSF_USE_HIPBLASLT is enabled) ----
#if defined(HSF_USE_HIPBLASLT)
#include <hipblaslt/hipblaslt.h>
#define cublasLtHandle_t hipblasLtHandle_t
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatmulDesc_t hipblasLtMatmulDesc_t
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayout_t hipblasLtMatrixLayout_t
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatmulPreference_t hipblasLtMatmulPreference_t
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulHeuristicResult_t hipblasLtMatmulHeuristicResult_t
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_DESC_A_SCALE_POINTER HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER
#define CUBLASLT_MATMUL_DESC_B_SCALE_POINTER HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER
#define CUBLASLT_MATMUL_DESC_FAST_ACCUM HIPBLASLT_MATMUL_DESC_FAST_ACCUM
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define CUBLASLT_MATRIX_LAYOUT_ORDER HIPBLASLT_MATRIX_LAYOUT_ORDER
#define CUBLASLT_ORDER_ROW HIPBLASLT_ORDER_ROW
#define CUBLASLT_ORDER_COL HIPBLASLT_ORDER_COL
#endif

// ---- BF16 & intrinsic compatibility ----
typedef __hip_bfloat16 __nv_bfloat16;
#ifndef __syncwarp
#define __syncwarp(...) do {} while (0)
#endif
#define __ldg(ptr) (*(ptr))
#define __ldcg(ptr) (*(ptr))
__device__ __forceinline__ int32_t __dp4a(int32_t a, int32_t b, int32_t c) {
    const int8_t a0 = static_cast<int8_t>(a & 0xff);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xff);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xff);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xff);
    const int8_t b0 = static_cast<int8_t>(b & 0xff);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xff);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xff);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xff);
    return c + static_cast<int32_t>(a0) * b0 + static_cast<int32_t>(a1) * b1
             + static_cast<int32_t>(a2) * b2 + static_cast<int32_t>(a3) * b3;
}

// ---- Wavefront-portable warp primitives (work identically on wave32 and wave64!) ----
template <typename T>
__device__ __forceinline__ T hsf_shfl_xor(T v, int lane_mask) {
    return __shfl_xor(v, lane_mask);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl_down(T v, int delta) {
    return __shfl_down(v, delta);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl(T v, int src_lane) {
    return __shfl(v, src_lane);
}
__device__ __forceinline__ hsf_lane_mask_t hsf_ballot(int pred) {
    return static_cast<hsf_lane_mask_t>(__ballot(pred));
}
__device__ __forceinline__ int hsf_popc_mask(hsf_lane_mask_t m) {
#if HSF_WARP_SIZE == 64
    return __popcll(m);
#else
    return __popc(m);
#endif
}
__device__ __forceinline__ float hsf_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}
__device__ __forceinline__ float hsf_warp_max(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off));
    }
    return v;
}

// Provide compatibility shims for `__shfl_*_sync` calls that use 32-lane sub-warp reductions
// (on wave64, `__shfl_xor(v, mask, 32)` performs an exact 32-lane sub-warp shuffle so existing
// 32-lane algorithms produce bit-identical results on MI300X wave64 hardware!).
template <typename T>
__device__ __forceinline__ T hsf_shfl_xor_sync32(unsigned /*mask*/, T v, int lane_mask) {
    return __shfl_xor(v, lane_mask, 32);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl_down_sync32(unsigned /*mask*/, T v, int delta) {
    return __shfl_down(v, delta, 32);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl_sync32(unsigned /*mask*/, T v, int src_lane) {
    return __shfl(v, src_lane, 32);
}
#define __shfl_xor_sync(mask, v, lane_mask) hsf_shfl_xor_sync32((mask), (v), (lane_mask))
#define __shfl_down_sync(mask, v, delta) hsf_shfl_down_sync32((mask), (v), (delta))
#define __shfl_sync(mask, v, src_lane) hsf_shfl_sync32((mask), (v), (src_lane))

// Sub-warp 32-lane ballot for wave64: shifts the 64-bit ballot right by 32 for upper half-wave!
__device__ __forceinline__ uint32_t hsf_ballot_sync32(unsigned /*mask*/, int pred) {
#if defined(__GFX9__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64))
    uint64_t b = __ballot(pred);
    return static_cast<uint32_t>((threadIdx.x & 32) ? (b >> 32) : (b & 0xffffffffULL));
#else
    return static_cast<uint32_t>(__ballot(pred));
#endif
}
#define __ballot_sync(mask, pred) hsf_ballot_sync32((mask), (pred))

#else
// ---- Native NVIDIA CUDA passthrough ----
#include <cuda_runtime.h>

#define HSF_WARP_SIZE 32
#define HSF_WARP_SHIFT 5
#define HSF_WARP_MASK 31
typedef uint32_t hsf_lane_mask_t;
#define HSF_FULL_MASK 0xffffffffu

#if defined(__CUDACC__)
template <typename T>
__device__ __forceinline__ T hsf_shfl_xor(T v, int lane_mask) {
    return __shfl_xor_sync(0xffffffffu, v, lane_mask);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl_down(T v, int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta);
}
template <typename T>
__device__ __forceinline__ T hsf_shfl(T v, int src_lane) {
    return __shfl_sync(0xffffffffu, v, src_lane);
}
__device__ __forceinline__ uint32_t hsf_ballot(int pred) {
    return __ballot_sync(0xffffffffu, pred);
}
__device__ __forceinline__ int hsf_popc_mask(uint32_t m) {
    return __popc(m);
}
__device__ __forceinline__ float hsf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}
__device__ __forceinline__ float hsf_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}
#endif

#endif
