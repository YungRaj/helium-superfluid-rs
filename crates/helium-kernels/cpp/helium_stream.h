/* Helium CUDA stream infrastructure (implementation: helium_moe_ops.cu; stubs in helium_kernels.cpp).
 *
 * Every Helium CUDA translation unit launches on the calling host thread's CURRENT stream
 * (hsf_get_stream(); NULL = the legacy default stream): QL_LAUNCH (helium_qlora.cuh, QL_STREAM), the attention
 * launchers (helium_attn_mma.cuh, HSF_ATTN_STREAM), the training-runtime kernels, the decode kernels (DA_STREAM)
 * and cuBLAS (handles are re-bound with cublasSetStream before each call). Memcpy / memset helpers are
 * cudaMemcpyAsync / cudaMemsetAsync on that stream; only explicit sync points block the host.
 *
 * Streams: one non-blocking stream per device (hsf_device_stream), created lazily and never destroyed; all work
 * of one device is ordered on it (pipeline partitions on the same device share it, which also keeps the
 * per-device scratch buffers race-free). Cross-device ordering: hsf_stream_wait (event record + wait, no host
 * block). Return codes: 1 ok, 0 unsupported (no CUDA), -1 error. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Current stream of this host thread (cudaStream_t; NULL = legacy default stream). */
void* hsf_get_stream(void);
void hsf_set_stream(void* stream);
/* The per-device non-blocking stream (created on first use; NULL if CUDA is unavailable). */
void* hsf_device_stream(int32_t dev);
int32_t hsf_stream_sync(void* stream);
/* `waiter` waits (on the device) for all work queued so far on `signaler`. */
int32_t hsf_stream_wait(void* waiter, void* signaler);

#ifdef __cplusplus
}
#endif
