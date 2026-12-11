// Apple Metal GPU compute backend for Helium Superfluid (SGEMM and elementwise kernels).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <mutex>

namespace {

static const char* kMetalSource = R"(
#include <metal_stdlib>
using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint transA;
    uint transB;
    float alpha;
    float beta;
};

kernel void sgemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 16;
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    uint row = gid.y;
    uint col = gid.x;
    float acc = 0.0f;

    uint numTiles = (p.K + TILE - 1) / TILE;
    for (uint t = 0; t < numTiles; ++t) {
        uint kA = t * TILE + tid.x;
        uint kB = t * TILE + tid.y;

        if (row < p.M && kA < p.K) {
            As[tid.y][tid.x] = p.transA ? A[kA * p.M + row] : A[row * p.K + kA];
        } else {
            As[tid.y][tid.x] = 0.0f;
        }

        if (kB < p.K && col < p.N) {
            Bs[tid.y][tid.x] = p.transB ? B[col * p.K + kB] : B[kB * p.N + col];
        } else {
            Bs[tid.y][tid.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; ++k) {
            acc = fma(As[tid.y][k], Bs[k][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.M && col < p.N) {
        uint idx = row * p.N + col;
        C[idx] = p.alpha * acc + (p.beta == 0.0f ? 0.0f : p.beta * C[idx]);
    }
}

struct Q4GemmParams {
    uint M;
    uint N;
    uint K;
    uint blocksPerRow;
};

// Symmetric block-32 Q4_0 GEMV/SGEMM: C[m, n] = sum_k A[m, k] * dequant(B_packed[n, k], B_scales[n, k/32]).
// One 32-thread simdgroup computes each output element C[m, n] with coalesced 16-byte packed reads.
kernel void sgemm_q4_0(
    device const float* A [[buffer(0)]],
    device const uchar* B_packed [[buffer(1)]],
    device const float* B_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Q4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    uint m = tgid.y;
    uint lane = tid.x; // 0..31
    if (m >= p.M || n >= p.N) return;

    uint half = lane >> 4;
    uint byte_idx = lane & 15u;
    uint a_base = m * p.K;
    uint b_blk_base = n * p.blocksPerRow;

    float acc = 0.0f;
    for (uint blk = 0; blk < p.blocksPerRow; ++blk) {
        uint k = blk * 32u + lane;
        if (k < p.K) {
            uint blk_idx = b_blk_base + blk;
            uchar raw = B_packed[blk_idx * 16u + byte_idx];
            int q = int(half ? (raw >> 4) : (raw & 0x0Fu)) - 8;
            float sc = B_scales[blk_idx];
            acc = fma(A[a_base + k], float(q) * sc, acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        C[m * p.N + n] = acc;
    }
}

// Native GGUF Q4_K (ggml_type 12, 256-element super-blocks, 144 bytes/block) GEMV/GEMM.
// One 32-thread simdgroup computes each output element y[m, n] with coalesced 32-byte qs reads.
kernel void q4k_matvec(
    device const uchar* blocks [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + tid.y;
    uint m = tgid.y;
    uint lane = tid.x; // 0..31
    if (m >= p.M || n >= p.N) return;

    uint x_row = m * p.K;
    uint b_row_sb = n * p.blocksPerRow;
    float acc = 0.0f;

    for (uint sb = 0; sb < p.blocksPerRow; ++sb) {
        device const uchar* blk = blocks + (b_row_sb + sb) * 144u;
        float d = float(as_type<half>(ushort(blk[0]) | (ushort(blk[1]) << 8)));
        float dmin = float(as_type<half>(ushort(blk[2]) | (ushort(blk[3]) << 8)));
        device const uchar* sc = blk + 4u;
        device const uchar* qs = blk + 16u;
        uint x_sb = x_row + sb * 256u;

        for (uint g = 0; g < 4u; ++g) {
            uint j0 = 2u * g;
            uint j1 = j0 + 1u;
            uchar sc0, m0, sc1, m1;
            if (j0 < 4u) {
                sc0 = sc[j0] & 63u;
                m0  = sc[j0 + 4u] & 63u;
                sc1 = sc[j1] & 63u;
                m1  = sc[j1 + 4u] & 63u;
            } else {
                sc0 = (sc[j0 + 4u] & 0x0Fu) | ((sc[j0 - 4u] >> 6) << 4);
                m0  = (sc[j0 + 4u] >> 4)    | ((sc[j0] >> 6) << 4);
                sc1 = (sc[j1 + 4u] & 0x0Fu) | ((sc[j1 - 4u] >> 6) << 4);
                m1  = (sc[j1 + 4u] >> 4)    | ((sc[j1] >> 6) << 4);
            }

            float d1 = d * float(sc0);
            float min1 = dmin * float(m0);
            float d2 = d * float(sc1);
            float min2 = dmin * float(m1);

            uchar qbyte = qs[g * 32u + lane];
            uint x_off = x_sb + g * 64u + lane;
            acc = fma(x[x_off],       fma(d1, float(qbyte & 0x0Fu), -min1), acc);
            acc = fma(x[x_off + 32u], fma(d2, float(qbyte >> 4),    -min2), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[m * p.N + n] = acc;
    }
}
)";

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> gemm_pso = nil;
    id<MTLComputePipelineState> q4_pso = nil;
    id<MTLComputePipelineState> q4k_pso = nil;
    std::mutex mu;
    bool ok = false;

    MetalContext() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) return;
            queue = [device newCommandQueue];
            if (!queue) return;

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kMetalSource];
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
            if (!lib) return;

            id<MTLFunction> fn = [lib newFunctionWithName:@"sgemm_tiled"];
            if (!fn) return;
            gemm_pso = [device newComputePipelineStateWithFunction:fn error:&err];

            id<MTLFunction> q4_fn = [lib newFunctionWithName:@"sgemm_q4_0"];
            if (q4_fn) {
                q4_pso = [device newComputePipelineStateWithFunction:q4_fn error:&err];
            }
            id<MTLFunction> q4k_fn = [lib newFunctionWithName:@"q4k_matvec"];
            if (q4k_fn) {
                q4k_pso = [device newComputePipelineStateWithFunction:q4k_fn error:&err];
            }
            if (gemm_pso) ok = true;
        }
    }
};

MetalContext& metal_ctx() {
    static MetalContext ctx;
    return ctx;
}

} // namespace

extern "C" {

int32_t hsf_metal_available(void) {
    return metal_ctx().ok ? 1 : 0;
}

int32_t hsf_metal_sgemm(
    int32_t trans_a,
    int32_t trans_b,
    int32_t M,
    int32_t N,
    int32_t K,
    float alpha,
    const float* A,
    const float* B,
    float beta,
    float* C
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || M <= 0 || N <= 0 || K <= 0) return 0;

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t sizeA = static_cast<size_t>(M) * K * sizeof(float);
        size_t sizeB = static_cast<size_t>(K) * N * sizeof(float);
        size_t sizeC = static_cast<size_t>(M) * N * sizeof(float);

        id<MTLBuffer> bufA = [ctx.device newBufferWithBytes:A length:sizeA options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [ctx.device newBufferWithBytes:B length:sizeB options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = (beta == 0.0f)
            ? [ctx.device newBufferWithLength:sizeC options:MTLResourceStorageModeShared]
            : [ctx.device newBufferWithBytes:C length:sizeC options:MTLResourceStorageModeShared];

        struct {
            uint32_t M, N, K, transA, transB;
            float alpha, beta;
        } params = {
            static_cast<uint32_t>(M),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(K),
            static_cast<uint32_t>(trans_a ? 1 : 0),
            static_cast<uint32_t>(trans_b ? 1 : 0),
            alpha,
            beta
        };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.gemm_pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBuffer:bufC offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake(((N + 15) / 16) * 16, ((M + 15) / 16) * 16, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(C, [bufC contents], sizeC);

        // This file is compiled without ARC (manual retain/release): `new*` factory methods return
        // +1 retained objects that must be released explicitly, otherwise every GEMM leaks three
        // buffers (tens of GB over a long eval/training run).
        [bufA release];
        [bufB release];
        [bufC release];
    }
    return 1;
}

int32_t hsf_metal_sgemm_q4_0(
    const float* A,
    const uint8_t* B_packed,
    const float* B_scales,
    float* C,
    int32_t M,
    int32_t N,
    int32_t K
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.q4_pso || M <= 0 || N <= 0 || K <= 0) return 0;

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        uint32_t blocks_per_row = static_cast<uint32_t>((K + 31) / 32);
        size_t sizeA = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        size_t sizeB = static_cast<size_t>(N) * blocks_per_row * 16;
        size_t sizeS = static_cast<size_t>(N) * blocks_per_row * sizeof(float);
        size_t sizeC = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);

        id<MTLBuffer> bufA = [ctx.device newBufferWithBytes:A length:sizeA options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [ctx.device newBufferWithBytes:B_packed length:sizeB options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufS = [ctx.device newBufferWithBytes:B_scales length:sizeS options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [ctx.device newBufferWithLength:sizeC options:MTLResourceStorageModeShared];

        struct {
            uint32_t M, N, K, blocksPerRow;
        } params = {
            static_cast<uint32_t>(M),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(K),
            blocks_per_row
        };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.q4_pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBuffer:bufS offset:0 atIndex:2];
        [enc setBuffer:bufC offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        MTLSize tg = MTLSizeMake(32, 4, 1);
        MTLSize groups = MTLSizeMake((static_cast<NSUInteger>(N) + 3) / 4, static_cast<NSUInteger>(M), 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(C, [bufC contents], sizeC);

        [bufA release];
        [bufB release];
        [bufS release];
        [bufC release];
    }
    return 1;
}

int32_t helium_metal_q4k_matmul(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t M,
    int32_t out_dim,
    int32_t in_dim
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.q4k_pso || M <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 256) != 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        uint32_t blocks_per_row = static_cast<uint32_t>(in_dim / 256);
        size_t sizeB = static_cast<size_t>(out_dim) * blocks_per_row * 144;
        size_t sizeX = static_cast<size_t>(M) * static_cast<size_t>(in_dim) * sizeof(float);
        size_t sizeY = static_cast<size_t>(M) * static_cast<size_t>(out_dim) * sizeof(float);

        id<MTLBuffer> bufB = [ctx.device newBufferWithBytes:blocks length:sizeB options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufX = [ctx.device newBufferWithBytes:x length:sizeX options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [ctx.device newBufferWithLength:sizeY options:MTLResourceStorageModeShared];

        struct {
            uint32_t M, N, K, blocksPerRow;
        } params = {
            static_cast<uint32_t>(M),
            static_cast<uint32_t>(out_dim),
            static_cast<uint32_t>(in_dim),
            blocks_per_row
        };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.q4k_pso];
        [enc setBuffer:bufB offset:0 atIndex:0];
        [enc setBuffer:bufX offset:0 atIndex:1];
        [enc setBuffer:bufY offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        MTLSize tg = MTLSizeMake(32, 4, 1);
        MTLSize groups = MTLSizeMake((static_cast<NSUInteger>(out_dim) + 3) / 4, static_cast<NSUInteger>(M), 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(y, [bufY contents], sizeY);

        [bufB release];
        [bufX release];
        [bufY release];
    }
    return 1;
}

int32_t helium_metal_q4k_matvec(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
) {
    return helium_metal_q4k_matmul(blocks, x, y, 1, out_dim, in_dim);
}

} // extern "C"
