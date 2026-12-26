// Apple Metal GPU compute backend for Helium Superfluid (SGEMM and elementwise kernels).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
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

    uint hi_nibble = lane >> 4;
    uint byte_idx = lane & 15u;
    uint a_base = m * p.K;
    uint b_blk_base = n * p.blocksPerRow;

    float acc = 0.0f;
    for (uint blk = 0; blk < p.blocksPerRow; ++blk) {
        uint k = blk * 32u + lane;
        if (k < p.K) {
            uint blk_idx = b_blk_base + blk;
            uchar raw = B_packed[blk_idx * 16u + byte_idx];
            int q = int(hi_nibble ? (raw >> 4) : (raw & 0x0Fu)) - 8;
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
        float d = float(as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8))));
        float dmin = float(as_type<half>(ushort(ushort(blk[2]) | (ushort(blk[3]) << 8))));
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

// Native GGUF Q6_K (ggml_type 14, 256-element super-blocks, 210 bytes/block) GEMV/GEMM.
// Layout per 210-byte super-block: ql[128] + qh[64] + scales[16] (int8) + d (f16).
// One 32-thread simdgroup computes each output element y[m, n].
kernel void q6k_matvec(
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
    uint is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31
    float acc = 0.0f;

    for (uint sb = 0; sb < p.blocksPerRow; ++sb) {
        device const uchar* blk = blocks + (b_row_sb + sb) * 210u;
        float d = float(as_type<half>(ushort(ushort(blk[208u]) | (ushort(blk[209u]) << 8))));
        uint x_sb = x_row + sb * 256u;
        float sb_acc = 0.0f;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = blk + half_idx * 64u;
            device const uchar* qh = blk + 128u + half_idx * 32u;
            uint sc_off = 192u + half_idx * 8u;
            uint x_h = x_sb + half_idx * 128u;

            uchar ql0 = ql[lane];
            uchar ql1 = ql[lane + 32u];
            uchar qhv = qh[lane];

            int q1 = int((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
            int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

            float s1 = float(char(blk[sc_off + is]));
            float s2 = float(char(blk[sc_off + is + 2u]));
            float s3 = float(char(blk[sc_off + is + 4u]));
            float s4 = float(char(blk[sc_off + is + 6u]));

            sb_acc = fma(x[x_h + lane],       s1 * float(q1), sb_acc);
            sb_acc = fma(x[x_h + lane + 32u], s2 * float(q2), sb_acc);
            sb_acc = fma(x[x_h + lane + 64u], s3 * float(q3), sb_acc);
            sb_acc = fma(x[x_h + lane + 96u], s4 * float(q4), sb_acc);
        }

        acc = fma(d, sb_acc, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[m * p.N + n] = acc;
    }
}

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
};

// Fused RMSNorm + weight scale with simdgroup reduction (one 256-thread group per row).
kernel void metal_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device const float* xr = x + tgid * p.dim;
    device float* orow = out + tgid * p.dim;

    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float v = xr[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);

    threadgroup float sg_sums[8];
    if (simd_lane == 0u) {
        sg_sums[simd_id] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float shared_inv;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += sg_sums[i];
        }
        shared_inv = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = shared_inv;
    for (uint d = tid; d < p.dim; d += 256u) {
        orow[d] = (xr[d] * inv) * weight[d];
    }
}

struct RopeSingleParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint has_k;
    float pos;
    float theta;
};

// Fused single-token in-place RoPE for Q [n_heads, head_dim] and optional K [n_kv_heads, head_dim].
kernel void metal_rope_single(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant RopeSingleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_dim = p.head_dim >> 1;
    uint total_heads = p.n_heads + (p.has_k ? p.n_kv_heads : 0u);
    uint total_pairs = total_heads * half_dim;
    if (gid >= total_pairs) return;

    uint h = gid / half_dim;
    uint i = gid % half_dim;
    float freq = 1.0f / pow(p.theta, float(2u * i) / float(p.head_dim));
    float angle = p.pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    if (h < p.n_heads) {
        uint base = h * p.head_dim;
        float x0 = q[base + i];
        float x1 = q[base + i + half_dim];
        q[base + i] = x0 * c - x1 * s;
        q[base + i + half_dim] = x0 * s + x1 * c;
    } else {
        uint kh = h - p.n_heads;
        uint base = kh * p.head_dim;
        float x0 = k[base + i];
        float x1 = k[base + i + half_dim];
        k[base + i] = x0 * c - x1 * s;
        k[base + i + half_dim] = x0 * s + x1 * c;
    }
}

struct SwigluParams {
    uint n;
};

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i].
kernel void metal_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float g = gate[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    out[gid] = (g * sig) * up[gid];
}

struct GqaDecodeParams {
    uint seq_kv;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

// Fused GQA single-token decode attention over cached K/V [seq_kv, n_kv_heads, head_dim]
// with online softmax. One 32-lane simdgroup per query head (supports head_dim <= 512).
kernel void metal_gqa_attn_decode(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GqaDecodeParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]
) {
    uint h = tgid;
    if (h >= p.n_heads) return;

    uint group_size = p.n_heads / p.n_kv_heads;
    uint kvh = h / group_size;
    device const float* q_ptr = q + h * p.head_dim;
    device float* o_ptr = out + h * p.head_dim;

    threadgroup float acc[512];
    for (uint d = lane; d < p.head_dim; d += 32u) {
        acc[d] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = 0u; t < p.seq_kv; ++t) {
        uint kv_off = (t * p.n_kv_heads + kvh) * p.head_dim;
        device const float* k_ptr = k_cache + kv_off;
        device const float* v_ptr = v_cache + kv_off;

        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dot = fma(q_ptr[d], k_ptr[d], dot);
        }
        float score = simd_sum(dot) * p.scale;

        float new_m = max(m, score);
        float exp_old = exp(m - new_m);
        float exp_cur = exp(score - new_m);
        l = l * exp_old + exp_cur;
        m = new_m;

        for (uint d = lane; d < p.head_dim; d += 32u) {
            acc[d] = fma(exp_cur, v_ptr[d], acc[d] * exp_old);
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        o_ptr[d] = acc[d] * inv_l;
    }
}

struct QuantMatvecParams {
    uint N;
    uint K;
};

constant float kNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f
};

kernel void nf4_matvec(
    device const float* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const float* absmax [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant QuantMatvecParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (gid >= p.N) return;
    const uint row_bytes = p.K >> 1;
    const uint row_blocks = p.K >> 6;
    device const uchar* rc = codes + gid * row_bytes;
    device const float* ra = absmax + gid * row_blocks;
    float sum = 0.0f;
    for (uint b = lane; b < row_blocks; b += 32u) {
        const float sc = ra[b];
        const uint k0 = b << 6;
        const uint byte0 = b << 5;
        float blk = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            const uchar packed = rc[byte0 + i];
            blk = fma(kNf4Lut[packed & 0x0Fu], x[k0 + 2u * i], blk);
            blk = fma(kNf4Lut[packed >> 4], x[k0 + 2u * i + 1u], blk);
        }
        sum = fma(blk, sc, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[gid] = sum;
}

constant float kFp4E2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

kernel void mxfp4_matvec(
    device const float* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant QuantMatvecParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (gid >= p.N) return;
    const uint row_bytes = p.K >> 1;
    const uint row_blocks = p.K >> 5;
    device const uchar* rc = codes + gid * row_bytes;
    device const uchar* rs = scales + gid * row_blocks;
    float sum = 0.0f;
    for (uint b = lane; b < row_blocks; b += 32u) {
        const uchar e = rs[b];
        const float sc = (e == 0u) ? 0.0f : as_type<float>(uint(e) << 23);
        const uint k0 = b << 5;
        const uint byte0 = b << 4;
        float blk = 0.0f;
        for (uint i = 0; i < 16u; ++i) {
            const uchar packed = rc[byte0 + i];
            blk = fma(kFp4E2M1Lut[packed & 0x0Fu], x[k0 + 2u * i], blk);
            blk = fma(kFp4E2M1Lut[packed >> 4], x[k0 + 2u * i + 1u], blk);
        }
        sum = fma(blk, sc, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[gid] = sum;
}
)";

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> gemm_pso = nil;
    id<MTLComputePipelineState> q4_pso = nil;
    id<MTLComputePipelineState> q4k_pso = nil;
    id<MTLComputePipelineState> q6k_pso = nil;
    id<MTLComputePipelineState> nf4_pso = nil;
    id<MTLComputePipelineState> mxfp4_pso = nil;
    id<MTLComputePipelineState> rmsnorm_pso = nil;
    id<MTLComputePipelineState> rope_pso = nil;
    id<MTLComputePipelineState> swiglu_pso = nil;
    id<MTLComputePipelineState> gqa_decode_pso = nil;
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
            if (!lib) {
                if (err) {
                    fprintf(stderr, "[Helium Metal] shader compile failed: %s\n",
                            err.localizedDescription.UTF8String);
                }
                return;
            }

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
            id<MTLFunction> q6k_fn = [lib newFunctionWithName:@"q6k_matvec"];
            if (q6k_fn) {
                q6k_pso = [device newComputePipelineStateWithFunction:q6k_fn error:&err];
            }
            id<MTLFunction> nf4_fn = [lib newFunctionWithName:@"nf4_matvec"];
            if (nf4_fn) {
                nf4_pso = [device newComputePipelineStateWithFunction:nf4_fn error:&err];
            }
            id<MTLFunction> mxfp4_fn = [lib newFunctionWithName:@"mxfp4_matvec"];
            if (mxfp4_fn) {
                mxfp4_pso = [device newComputePipelineStateWithFunction:mxfp4_fn error:&err];
            }
            id<MTLFunction> rms_fn = [lib newFunctionWithName:@"metal_rmsnorm"];
            if (rms_fn) {
                rmsnorm_pso = [device newComputePipelineStateWithFunction:rms_fn error:&err];
            }
            id<MTLFunction> rope_fn = [lib newFunctionWithName:@"metal_rope_single"];
            if (rope_fn) {
                rope_pso = [device newComputePipelineStateWithFunction:rope_fn error:&err];
            }
            id<MTLFunction> swiglu_fn = [lib newFunctionWithName:@"metal_swiglu"];
            if (swiglu_fn) {
                swiglu_pso = [device newComputePipelineStateWithFunction:swiglu_fn error:&err];
            }
            id<MTLFunction> gqa_fn = [lib newFunctionWithName:@"metal_gqa_attn_decode"];
            if (gqa_fn) {
                gqa_decode_pso = [device newComputePipelineStateWithFunction:gqa_fn error:&err];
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

int32_t helium_metal_q6k_matmul(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t M,
    int32_t out_dim,
    int32_t in_dim
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.q6k_pso || M <= 0 || out_dim <= 0 || in_dim <= 0 || (in_dim % 256) != 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        uint32_t blocks_per_row = static_cast<uint32_t>(in_dim / 256);
        size_t sizeB = static_cast<size_t>(out_dim) * blocks_per_row * 210;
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
        [enc setComputePipelineState:ctx.q6k_pso];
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

int32_t helium_metal_q6k_matvec(
    const uint8_t* blocks,
    const float* x,
    float* y,
    int32_t out_dim,
    int32_t in_dim
) {
    return helium_metal_q6k_matmul(blocks, x, y, 1, out_dim, in_dim);
}

int32_t helium_metal_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.rmsnorm_pso || rows <= 0 || dim <= 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t sizeX = static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float);
        size_t sizeW = static_cast<size_t>(dim) * sizeof(float);

        id<MTLBuffer> bufX = [ctx.device newBufferWithBytes:x length:sizeX options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW = [ctx.device newBufferWithBytes:weight length:sizeW options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufO = [ctx.device newBufferWithLength:sizeX options:MTLResourceStorageModeShared];

        struct {
            uint32_t rows, dim;
            float eps;
        } params = {
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(dim),
            eps
        };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.rmsnorm_pso];
        [enc setBuffer:bufX offset:0 atIndex:0];
        [enc setBuffer:bufW offset:0 atIndex:1];
        [enc setBuffer:bufO offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize groups = MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(out, [bufO contents], sizeX);

        [bufX release];
        [bufW release];
        [bufO release];
    }
    return 1;
}

int32_t helium_metal_rope_single(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    float theta
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.rope_pso || n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        bool has_k = (k != nullptr && n_kv_heads > 0);
        size_t sizeQ = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) * sizeof(float);
        size_t sizeK = has_k ? (static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * sizeof(float)) : 0;

        id<MTLBuffer> bufQ = [ctx.device newBufferWithBytes:q length:sizeQ options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK = has_k
            ? [ctx.device newBufferWithBytes:k length:sizeK options:MTLResourceStorageModeShared]
            : nil;

        struct {
            uint32_t n_heads, n_kv_heads, head_dim, has_k;
            float pos, theta;
        } params = {
            static_cast<uint32_t>(n_heads),
            static_cast<uint32_t>(has_k ? n_kv_heads : 0),
            static_cast<uint32_t>(head_dim),
            static_cast<uint32_t>(has_k ? 1 : 0),
            static_cast<float>(pos),
            theta
        };

        NSUInteger total_pairs = static_cast<NSUInteger>(n_heads + (has_k ? n_kv_heads : 0))
            * static_cast<NSUInteger>(head_dim / 2);

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.rope_pso];
        [enc setBuffer:bufQ offset:0 atIndex:0];
        [enc setBuffer:(has_k ? bufK : bufQ) offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];

        NSUInteger tg_w = 64;
        if (tg_w > total_pairs) tg_w = total_pairs;
        if (tg_w == 0) tg_w = 1;
        MTLSize tg = MTLSizeMake(tg_w, 1, 1);
        MTLSize grid = MTLSizeMake(((total_pairs + tg_w - 1) / tg_w) * tg_w, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(q, [bufQ contents], sizeQ);
        if (has_k) {
            std::memcpy(k, [bufK contents], sizeK);
            [bufK release];
        }
        [bufQ release];
    }
    return 1;
}

int32_t helium_metal_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int32_t n
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.swiglu_pso || n <= 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t bytes = static_cast<size_t>(n) * sizeof(float);
        id<MTLBuffer> bufG = [ctx.device newBufferWithBytes:gate length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufU = [ctx.device newBufferWithBytes:up length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufO = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        struct {
            uint32_t n;
        } params = { static_cast<uint32_t>(n) };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.swiglu_pso];
        [enc setBuffer:bufG offset:0 atIndex:0];
        [enc setBuffer:bufU offset:0 atIndex:1];
        [enc setBuffer:bufO offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        NSUInteger tg_w = 256;
        MTLSize tg = MTLSizeMake(tg_w, 1, 1);
        MTLSize grid = MTLSizeMake(((static_cast<NSUInteger>(n) + tg_w - 1) / tg_w) * tg_w, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(out, [bufO contents], bytes);

        [bufG release];
        [bufU release];
        [bufO release];
    }
    return 1;
}

int32_t helium_metal_gqa_attn_decode(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    int32_t seq_kv,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.gqa_decode_pso || seq_kv <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > 512 || (n_heads % n_kv_heads) != 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t sizeQ = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) * sizeof(float);
        size_t sizeKV = static_cast<size_t>(seq_kv) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * sizeof(float);

        id<MTLBuffer> bufQ = [ctx.device newBufferWithBytes:q length:sizeQ options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK = [ctx.device newBufferWithBytes:k_cache length:sizeKV options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufV = [ctx.device newBufferWithBytes:v_cache length:sizeKV options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufO = [ctx.device newBufferWithLength:sizeQ options:MTLResourceStorageModeShared];

        struct {
            uint32_t seq_kv, n_heads, n_kv_heads, head_dim;
            float scale;
        } params = {
            static_cast<uint32_t>(seq_kv),
            static_cast<uint32_t>(n_heads),
            static_cast<uint32_t>(n_kv_heads),
            static_cast<uint32_t>(head_dim),
            scale
        };

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.gqa_decode_pso];
        [enc setBuffer:bufQ offset:0 atIndex:0];
        [enc setBuffer:bufK offset:0 atIndex:1];
        [enc setBuffer:bufV offset:0 atIndex:2];
        [enc setBuffer:bufO offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        MTLSize tg = MTLSizeMake(32, 1, 1);
        MTLSize groups = MTLSizeMake(static_cast<NSUInteger>(n_heads), 1, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(out, [bufO contents], sizeQ);

        [bufQ release];
        [bufK release];
        [bufV release];
        [bufO release];
    }
    return 1;
}

int32_t hsf_metal_nf4_matvec(
    const float* x,
    const uint8_t* codes,
    const float* absmax,
    float* y,
    int32_t n,
    int32_t k
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.nf4_pso || !x || !codes || !absmax || !y || n <= 0 || k <= 0 || (k & 63) != 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t szX = static_cast<size_t>(k) * sizeof(float);
        size_t szC = static_cast<size_t>(n) * static_cast<size_t>(k / 2);
        size_t szA = static_cast<size_t>(n) * static_cast<size_t>(k / 64) * sizeof(float);
        size_t szY = static_cast<size_t>(n) * sizeof(float);

        id<MTLBuffer> bufX = [ctx.device newBufferWithBytes:x length:szX options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [ctx.device newBufferWithBytes:codes length:szC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufA = [ctx.device newBufferWithBytes:absmax length:szA options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [ctx.device newBufferWithLength:szY options:MTLResourceStorageModeShared];

        struct { uint32_t N, K; } params = { static_cast<uint32_t>(n), static_cast<uint32_t>(k) };
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.nf4_pso];
        [enc setBuffer:bufX offset:0 atIndex:0];
        [enc setBuffer:bufC offset:0 atIndex:1];
        [enc setBuffer:bufA offset:0 atIndex:2];
        [enc setBuffer:bufY offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        std::memcpy(y, [bufY contents], szY);

        [bufX release];
        [bufC release];
        [bufA release];
        [bufY release];
    }
    return 1;
}

int32_t hsf_metal_mxfp4_matvec(
    const float* x,
    const uint8_t* codes,
    const uint8_t* scales,
    float* y,
    int32_t n,
    int32_t k
) {
    auto& ctx = metal_ctx();
    if (!ctx.ok || !ctx.mxfp4_pso || !x || !codes || !scales || !y || n <= 0 || k <= 0 || (k & 31) != 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        size_t szX = static_cast<size_t>(k) * sizeof(float);
        size_t szC = static_cast<size_t>(n) * static_cast<size_t>(k / 2);
        size_t szS = static_cast<size_t>(n) * static_cast<size_t>(k / 32);
        size_t szY = static_cast<size_t>(n) * sizeof(float);

        id<MTLBuffer> bufX = [ctx.device newBufferWithBytes:x length:szX options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [ctx.device newBufferWithBytes:codes length:szC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufS = [ctx.device newBufferWithBytes:scales length:szS options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [ctx.device newBufferWithLength:szY options:MTLResourceStorageModeShared];

        struct { uint32_t N, K; } params = { static_cast<uint32_t>(n), static_cast<uint32_t>(k) };
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.mxfp4_pso];
        [enc setBuffer:bufX offset:0 atIndex:0];
        [enc setBuffer:bufC offset:0 atIndex:1];
        [enc setBuffer:bufS offset:0 atIndex:2];
        [enc setBuffer:bufY offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        std::memcpy(y, [bufY contents], szY);

        [bufX release];
        [bufC release];
        [bufS release];
        [bufY release];
    }
    return 1;
}

} // extern "C"
