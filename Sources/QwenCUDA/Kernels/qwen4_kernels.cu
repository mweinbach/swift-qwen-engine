// ============================================================================
// Blackwell (sm_120a) Native CUDA Kernels for Qwen4-35B-A3B-NVFP4 + DFlash2
// Compiled in-process by NVRTC (nvrtc64_120_0.dll) with ZERO STL dependencies!
// ============================================================================

typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

// ---- Hardware Blackwell (sm_120a) Inline PTX Intrinsics ----

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

/// Native Blackwell sm_120a FP4 E2M1x2 hardware decode: low nibble -> f0, high nibble -> f1.
__device__ __forceinline__ void fp4x2_to_f32x2(uint8_t packed, float& f0, float& f1) {
    uint16_t tmp = (uint16_t)packed;
    asm("{ .reg .b8 b0, bz; .reg .b32 h2; .reg .b16 h0, h1; "
        "mov.b16 {b0, bz}, %2; "
        "cvt.rn.f16x2.e2m1x2 h2, b0; "
        "mov.b32 {h0, h1}, h2; "
        "cvt.f32.f16 %0, h0; "
        "cvt.f32.f16 %1, h1; }"
        : "=f"(f0), "=f"(f1) : "h"(tmp));
}

/// Native hardware FP8 E4M3x2 decode: low byte -> f0, high byte -> f1.
__device__ __forceinline__ void fp8x2_to_f32x2(uint16_t packed, float& f0, float& f1) {
    asm("{ .reg .b32 h2; .reg .b16 h0, h1; "
        "cvt.rn.f16x2.e4m3x2 h2, %2; "
        "mov.b32 {h0, h1}, h2; "
        "cvt.f32.f16 %0, h0; "
        "cvt.f32.f16 %1, h1; }"
        : "=f"(f0), "=f"(f1) : "h"(packed));
}

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    float f0, f1;
    fp8x2_to_f32x2((uint16_t)b, f0, f1);
    return f0;
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + __expf(-x));
    } else {
        float e = __expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x * sigmoidf_fast(x);
}

__device__ __forceinline__ float softplusf_fast(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return __expf(x);
    return __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Reduce several independent dot products in the original XOR order.
// At each shuffle, partner lanes keep opposite halves of the remaining
// rows and send the other half. After log2(T) exchanges, each group of
// WIDTH / T lanes finishes one row. All lanes must enter together.
template <int T, int WIDTH = 32>
__device__ __forceinline__ float warp_sum_rows(float (&a)[T], uint32_t lane) {
    static_assert(T > 0 && T <= WIDTH && (T & (T - 1)) == 0, "row count must be a power of two");
    constexpr int group = WIDTH / T;
    #pragma unroll
    for (int stride = WIDTH / 2; stride >= group; stride >>= 1) {
        #pragma unroll
        for (int j = 0; j < stride / group; ++j) {
            float left = a[j], right = a[j + stride / group];
            float send = (lane & stride) ? left : right;
            float keep = (lane & stride) ? right : left;
            a[j] = keep + __shfl_xor_sync(0xffffffffu, send, stride);
        }
    }
    float value = a[0];
    #pragma unroll
    for (int step = group / 2; step > 0; step >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, step);
    }
    return value;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float dot_bf16x2(uint32_t wp, uint32_t xp) {
    float w0 = __uint_as_float(wp << 16);
    float w1 = __uint_as_float(wp & 0xFFFF0000u);
    float x0 = __uint_as_float(xp << 16);
    float x1 = __uint_as_float(xp & 0xFFFF0000u);
    return fmaf(w0, x0, w1 * x1);
}

__device__ __forceinline__ float fma_bf16x8(uint4 w, uint4 x, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16),         __uint_as_float(x.x << 16),         acc);
    acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u), __uint_as_float(x.x & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(w.y << 16),         __uint_as_float(x.y << 16),         acc);
    acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u), __uint_as_float(x.y & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(w.z << 16),         __uint_as_float(x.z << 16),         acc);
    acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u), __uint_as_float(x.z & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(w.w << 16),         __uint_as_float(x.w << 16),         acc);
    acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u), __uint_as_float(x.w & 0xFFFF0000u), acc);
    return acc;
}

/// Dots 16 NVFP4 weights (packed in w_lo, w_hi = 8 bytes) with 16 ALREADY-LOADED BF16 activations (xa, xb).
__device__ __forceinline__ float dot_fp4_block16_reg(uint32_t w_lo, uint32_t w_hi, uint4 xa, uint4 xb) {
    float acc = 0.0f;
    float f0, f1;

    fp4x2_to_f32x2((uint8_t)(w_lo & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xa.x << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xa.x & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_lo >> 8) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xa.y << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xa.y & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_lo >> 16) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xa.z << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xa.z & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_lo >> 24) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xa.w << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xa.w & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)(w_hi & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xb.x << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xb.x & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_hi >> 8) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xb.y << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xb.y & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_hi >> 16) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xb.z << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xb.z & 0xFFFF0000u), acc);

    fp4x2_to_f32x2((uint8_t)((w_hi >> 24) & 0xFFu), f0, f1);
    acc = fmaf(f0, __uint_as_float(xb.w << 16),         acc);
    acc = fmaf(f1, __uint_as_float(xb.w & 0xFFFF0000u), acc);

    return acc;
}

/// Dots 16 NVFP4 weights (packed in w_lo, w_hi = 8 bytes) with 16 BF16 activations (x_ptr = 8 uint32).
__device__ __forceinline__ float dot_fp4_block16(uint32_t w_lo, uint32_t w_hi, const uint32_t* __restrict__ x_ptr) {
    uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_ptr + 4));
    return dot_fp4_block16_reg(w_lo, w_hi, xa, xb);
}

// ============================================================================
// 1. High-Bandwidth BF16 GEMV (Decode M=1 & Small-M)
// ============================================================================

/// Vectorized BF16 GEMV: y[t, m] = scale * sum_k W[m, k] * x[t, k]
/// Launch: grid=((M + 7) / 8, T, 1), block=(256, 1, 1) (8 warps, 1 warp/row).
extern "C" __global__ void bf16_gemv(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t m, uint32_t k, float scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = blockIdx.x * 8 + warp;
    if (row >= m) return;
    uint32_t t = blockIdx.y;

    uint32_t k_u32 = k >> 1;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w) + (uint64_t)row * k_u32;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * k_u32;

    float acc = 0.0f;
    uint32_t idx = lane * 4;
    for (; idx + 3 < k_u32; idx += 128) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + idx));
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + idx));
        acc += dot_bf16x2(wv.x, xv.x);
        acc += dot_bf16x2(wv.y, xv.y);
        acc += dot_bf16x2(wv.z, xv.z);
        acc += dot_bf16x2(wv.w, xv.w);
    }
    for (uint32_t r = (k_u32 & ~127u) + lane; r < k_u32; r += 32) {
        acc += dot_bf16x2(__ldg(w_row + r), __ldg(x_row + r));
    }

    float sum = warp_reduce_sum(acc) * scale;
    if (lane == 0) {
        y[(uint64_t)t * m + row] = f32_to_bf16(sum);
    }
}

extern "C" __global__ void bf16_gemv_f32(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    uint32_t m, uint32_t k, float scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = blockIdx.x * 8 + warp;
    if (row >= m) return;
    uint32_t t = blockIdx.y;

    uint32_t k_u32 = k >> 1;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w) + (uint64_t)row * k_u32;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * k_u32;

    float acc = 0.0f;
    uint32_t idx = lane * 4;
    for (; idx + 3 < k_u32; idx += 128) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + idx));
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + idx));
        acc += dot_bf16x2(wv.x, xv.x);
        acc += dot_bf16x2(wv.y, xv.y);
        acc += dot_bf16x2(wv.z, xv.z);
        acc += dot_bf16x2(wv.w, xv.w);
    }
    for (uint32_t r = (k_u32 & ~127u) + lane; r < k_u32; r += 32) {
        acc += dot_bf16x2(__ldg(w_row + r), __ldg(x_row + r));
    }

    float sum = warp_reduce_sum(acc) * scale;
    if (lane == 0) {
        y[(uint64_t)t * m + row] = sum;
    }
}

__device__ __forceinline__ float accumulate_bf16x8_pairs(uint4 wv, uint4 xv, float acc) {
    acc += dot_bf16x2(wv.x, xv.x);
    acc += dot_bf16x2(wv.y, xv.y);
    acc += dot_bf16x2(wv.z, xv.z);
    acc += dot_bf16x2(wv.w, xv.w);
    return acc;
}

/// Small-M BF16 GEMV (256 threads per output row -> high occupancy when M <= 64).
/// Launch: grid=(M, T, 1), block=(256, 1, 1).
extern "C" __global__ void bf16_gemv_small_m_f32(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    uint32_t m, uint32_t k, float scale
) {
    uint32_t row = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    uint32_t k_u32 = k >> 1;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w) + (uint64_t)row * k_u32;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * k_u32;

    float acc = 0.0f;
    for (uint32_t idx = tid * 4; idx + 3 < k_u32; idx += 1024) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + idx));
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + idx));
        acc = accumulate_bf16x8_pairs(wv, xv, acc);
    }

    __shared__ float sm[8];
    float ws = warp_reduce_sum(acc);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v) * scale;
        if (lane == 0) y[(uint64_t)t * m + row] = tot;
    }
}

// ============================================================================
// 2. Fused Native-Blackwell NVFP4 MoE Kernels (256 experts, top-8)
// ============================================================================

// A row of 128 positive FP8 scales often shares the same two leading
// bits (01). Store the other six bits exactly. The loader uses the result
// only if both scale tables of the entire layer passed the range check.
// Each warp packs 128 bytes as 32 low words followed by 32 high bytes.
extern "C" __global__ void pack_expert_scales(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ packed,
    uint32_t* __restrict__ invalid, uint32_t rows
) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t a = src[row * 64u + lane];
    uint32_t b = src[row * 64u + 32u + lane];
    if (__any_sync(0xffffffffu, (((a ^ 0x4040u) | (b ^ 0x4040u)) & 0xc0c0u) != 0u)) {
        if (lane == 0u) atomicExch(invalid, 1u);
        return;
    }
    uint8_t* dst = packed + row * 96u;
    // Keep the first two values in place. Use the spare two bits of each
    // byte for the next two values, then store their two low nibbles.
    reinterpret_cast<uint16_t*>(dst)[lane] = (a & 0x3f3fu) | ((b & 0x3030u) << 2);
    dst[64u + lane] = (b & 15u) | ((b >> 4) & 0xf0u);
}

__device__ __forceinline__ uint16_t expert_scale_pair(
    const uint8_t* scales, uint32_t pair, uint32_t stride
) {
    const uint16_t* words = reinterpret_cast<const uint16_t*>(scales);
    if (stride == 128u) return __ldg(words + pair);
    uint32_t lane = pair & 31u;
    uint32_t lo = __ldg(words + lane);
    if (pair < 32u) return (lo & 0x3f3fu) | 0x4040u;
    uint32_t hi = __ldg(scales + 64u + lane);
    return ((lo >> 2) & 0x3030u) | (hi & 15u) | ((hi & 0xf0u) << 4) | 0x4040u;
}

// The down projection uses four 32-scale output rows per scale group.
__device__ __forceinline__ uint16_t down_scale_pair(
    const uint8_t* scales, uint32_t row, uint32_t hlane, uint32_t stride
) {
    return expert_scale_pair(scales + (row >> 2) * stride, (row & 3u) * 16u + hlane, stride);
}

/// Fused NVFP4 gate_proj + up_proj + SiLU(gate) * up for all top_k active experts!
/// v3: Caches x[t, 0..2047] ONCE in 4 KB shared memory + 128-bit uint4 (32-weight) loads!
/// Launch: grid=(inter_dim / 4, top_k, T), block=(128, 1, 1) (4 warps/block, 1 warp/channel).
extern "C" __global__ void nvfp4_moe_gate_up_silu(
    const uint16_t* __restrict__ x,              // [T, hidden_dim] BF16
    const int32_t* __restrict__ expert_ids,      // [T, top_k]
    const uint8_t* __restrict__ gate_up_fp4,     // [256, 2*inter, hidden/2]
    const uint8_t* __restrict__ gate_up_scales,  // [256, 2*inter, hidden/16] UE4M3
    const float* __restrict__ gate_up_gscale,    // [256, 2] weight_scale_2 (gate, up)
    uint16_t* __restrict__ out_inter,            // [T, top_k, inter] BF16
    uint32_t hidden_dim, uint32_t inter_dim, uint32_t top_k,
    uint32_t scale_stride
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t ch = blockIdx.x * 4 + warp;
    uint32_t slot = blockIdx.y;
    uint32_t t = blockIdx.z;

    if (hidden_dim == 2048u) {
        __shared__ uint4 sm_x[256]; // 4 KB: entire x[t, 0..2047] BF16!
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + (uint64_t)t * 256;
        sm_x[tid]       = __ldg(x_u4 + tid);
        sm_x[tid + 128] = __ldg(x_u4 + tid + 128);
        __syncthreads();

        if (ch >= inter_dim) return;
        uint32_t expert = (uint32_t)expert_ids[t * top_k + slot];
        float g_gscale = gate_up_gscale[expert * 2];
        float u_gscale = gate_up_gscale[expert * 2 + 1];

        uint64_t exp_q_stride = (uint64_t)(2 * inter_dim) * 1024;
        const uint4* g_q = reinterpret_cast<const uint4*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)ch * 1024);
        const uint4* u_q = reinterpret_cast<const uint4*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)(inter_dim + ch) * 1024);
        const uint8_t* g_s = gate_up_scales + (expert * (2u * inter_dim) + ch) * scale_stride;
        const uint8_t* u_s = g_s + inter_dim * scale_stride;

        float g_acc = 0.0f;
        float u_acc = 0.0f;

        #pragma unroll
        for (uint32_t bp = 0; bp < 2; ++bp) {
            uint32_t idx = lane + bp * 32; // 0..63 (each = 2 blocks of 16 = 32 weights)
            uint4 gw = __ldg(g_q + idx);
            uint4 uw = __ldg(u_q + idx);
            float gs0, gs1, us0, us1;
            fp8x2_to_f32x2(expert_scale_pair(g_s, idx, scale_stride), gs0, gs1);
            fp8x2_to_f32x2(expert_scale_pair(u_s, idx, scale_stride), us0, us1);

            uint4 xa0 = sm_x[idx * 4 + 0];
            uint4 xb0 = sm_x[idx * 4 + 1];
            g_acc = fmaf(dot_fp4_block16_reg(gw.x, gw.y, xa0, xb0), gs0, g_acc);
            u_acc = fmaf(dot_fp4_block16_reg(uw.x, uw.y, xa0, xb0), us0, u_acc);

            uint4 xa1 = sm_x[idx * 4 + 2];
            uint4 xb1 = sm_x[idx * 4 + 3];
            g_acc = fmaf(dot_fp4_block16_reg(gw.z, gw.w, xa1, xb1), gs1, g_acc);
            u_acc = fmaf(dot_fp4_block16_reg(uw.z, uw.w, xa1, xb1), us1, u_acc);
        }

        float g_sum = warp_reduce_sum(g_acc) * g_gscale;
        float u_sum = warp_reduce_sum(u_acc) * u_gscale;
        if (lane == 0) {
            out_inter[(uint64_t)(t * top_k + slot) * inter_dim + ch] = f32_to_bf16(siluf_fast(g_sum) * u_sum);
        }
        return;
    }

    if (ch >= inter_dim) return;
    uint32_t expert = (uint32_t)expert_ids[t * top_k + slot];
    float g_gscale = gate_up_gscale[expert * 2];
    float u_gscale = gate_up_gscale[expert * 2 + 1];

    uint64_t row_bytes = hidden_dim >> 1;
    uint64_t row_scales = hidden_dim >> 4;
    uint64_t exp_q_stride = (uint64_t)(2 * inter_dim) * row_bytes;
    uint64_t exp_s_stride = (uint64_t)(2 * inter_dim) * row_scales;

    const uint32_t* g_q = reinterpret_cast<const uint32_t*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)ch * row_bytes);
    const uint32_t* u_q = reinterpret_cast<const uint32_t*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)(inter_dim + ch) * row_bytes);
    const uint8_t* g_s = gate_up_scales + (uint64_t)expert * exp_s_stride + (uint64_t)ch * row_scales;
    const uint8_t* u_s = gate_up_scales + (uint64_t)expert * exp_s_stride + (uint64_t)(inter_dim + ch) * row_scales;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * (hidden_dim >> 1);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (uint32_t blk = lane; blk < (uint32_t)row_scales; blk += 32) {
        const uint32_t* x_ptr = x_row + blk * 8;
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_ptr));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_ptr + 4));
        uint2 gw = __ldg(reinterpret_cast<const uint2*>(g_q + blk * 2));
        uint2 uw = __ldg(reinterpret_cast<const uint2*>(u_q + blk * 2));
        uint16_t sp = (uint16_t)__ldg(g_s + blk) | ((uint16_t)__ldg(u_s + blk) << 8);
        float gs_f, us_f;
        fp8x2_to_f32x2(sp, gs_f, us_f);

        g_acc = fmaf(dot_fp4_block16_reg(gw.x, gw.y, xa, xb), gs_f, g_acc);
        u_acc = fmaf(dot_fp4_block16_reg(uw.x, uw.y, xa, xb), us_f, u_acc);
    }

    float g_sum = warp_reduce_sum(g_acc) * g_gscale;
    float u_sum = warp_reduce_sum(u_acc) * u_gscale;
    if (lane == 0) {
        out_inter[(uint64_t)(t * top_k + slot) * inter_dim + ch] = f32_to_bf16(siluf_fast(g_sum) * u_sum);
    }
}

/// Fused NVFP4 down_proj + weighted top_k reduction + gated shared expert addition!
/// Launch: grid=(hidden_dim / 8, T, 1), block=(256, 1, 1) (8 warps, 1 warp/output row).
extern "C" __global__ void nvfp4_moe_down_reduce(
    const uint16_t* __restrict__ inter,          // [T, top_k, inter_dim] BF16
    const int32_t* __restrict__ expert_ids,      // [T, top_k]
    const float* __restrict__ expert_weights,    // [T, top_k]
    const uint8_t* __restrict__ down_fp4,        // [256, hidden_dim, inter/2]
    const uint8_t* __restrict__ down_scales,     // [256, hidden_dim, inter/16]
    const float* __restrict__ down_gscale,       // [256] weight_scale_2
    const uint16_t* __restrict__ shared_out,     // [T, hidden_dim] BF16 (nullable)
    const float* __restrict__ shared_gate,       // [T] F32 pre-sigmoid (nullable)
    uint16_t* __restrict__ out,                  // [T, hidden_dim] BF16
    uint32_t hidden_dim, uint32_t inter_dim, uint32_t top_k
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = blockIdx.x * 8 + warp;
    if (row >= hidden_dim) return;
    uint32_t t = blockIdx.y;

    uint64_t row_bytes = inter_dim >> 1;
    uint64_t row_scales = inter_dim >> 4;
    uint64_t exp_q_stride = (uint64_t)hidden_dim * row_bytes;
    uint64_t exp_s_stride = (uint64_t)hidden_dim * row_scales;

    float total_acc = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        uint32_t expert = (uint32_t)expert_ids[t * top_k + slot];
        float gscale = down_gscale[expert] * expert_weights[t * top_k + slot];
        const uint32_t* q_row = reinterpret_cast<const uint32_t*>(down_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)row * row_bytes);
        const uint8_t* s_row = down_scales + (uint64_t)expert * exp_s_stride + (uint64_t)row * row_scales;
        const uint32_t* x_row = reinterpret_cast<const uint32_t*>(inter) + (uint64_t)(t * top_k + slot) * (inter_dim >> 1);

        float e_acc = 0.0f;
        for (uint32_t blk = lane; blk < (uint32_t)row_scales; blk += 32) {
            uint2 wv = __ldg(reinterpret_cast<const uint2*>(q_row + blk * 2));
            float sf = fp8_to_f32(__ldg(s_row + blk));
            e_acc = fmaf(dot_fp4_block16(wv.x, wv.y, x_row + blk * 8), sf, e_acc);
        }
        total_acc = fmaf(e_acc, gscale, total_acc);
    }

    float sum = warp_reduce_sum(total_acc);
    if (lane == 0) {
        if (shared_out != nullptr) {
            float sg = sigmoidf_fast(shared_gate[t]);
            float sh = bf16_to_f32(shared_out[(uint64_t)t * hidden_dim + row]);
            sum = fmaf(sg, sh, sum);
        }
        out[(uint64_t)t * hidden_dim + row] = f32_to_bf16(sum);
    }
}

/// Debug/test kernel: dequantize NVFP4 block-16 to F32
extern "C" __global__ void nvfp4_dequant_f32(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    float* __restrict__ out_f32,
    uint32_t num_blocks16
) {
    uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks16) return;
    float s = fp8_to_f32(w_scales[blk]) * gscale;
    const uint8_t* src = w_fp4 + (uint64_t)blk * 8;
    float* dst = out_f32 + (uint64_t)blk * 16;
    for (int j = 0; j < 8; ++j) {
        float f0, f1;
        fp4x2_to_f32x2(src[j], f0, f1);
        dst[j * 2] = f0 * s;
        dst[j * 2 + 1] = f1 * s;
    }
}

// ============================================================================
// 3. Qwen4 Norms, Hyper-Connections, PLE, Conv1D, Router, Elementwise
// ============================================================================

__device__ __forceinline__ uint32_t pack_bf16x2_u16(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

/// Qwen4MoeTextRMSNorm: 0-centered (1.0 + weight), supports group_size!
/// v3: Fast uint4 (8xBF16) single-shot path when group_size == 2048!
/// Launch: grid=(num_groups, T, 1), block=(256, 1, 1).
extern "C" __global__ void qwen4_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t num_groups, uint32_t group_size,
    uint32_t weight_shared, float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    if (group_size == 2048u) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + (uint64_t)(t * num_groups + g) * 256;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w) + (weight_shared ? 0ULL : (uint64_t)g * 256);
        uint4* o_u4 = reinterpret_cast<uint4*>(out) + (uint64_t)(t * num_groups + g) * 256;

        uint4 xv = __ldg(x_u4 + tid);
        float v0 = __uint_as_float(xv.x << 16),         v1 = __uint_as_float(xv.x & 0xFFFF0000u);
        float v2 = __uint_as_float(xv.y << 16),         v3 = __uint_as_float(xv.y & 0xFFFF0000u);
        float v4 = __uint_as_float(xv.z << 16),         v5 = __uint_as_float(xv.z & 0xFFFF0000u);
        float v6 = __uint_as_float(xv.w << 16),         v7 = __uint_as_float(xv.w & 0xFFFF0000u);

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
        __shared__ float sm[8];
        float ws = warp_reduce_sum(sq);
        if (lane == 0) sm[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm[lane] : 0.0f;
            float tot = warp_reduce_sum(v);
            if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv = sm[0];

        uint4 wv = __ldg(w_u4 + tid);
        uint4 ov;
        ov.x = pack_bf16x2_u16(f32_to_bf16(v0 * inv * (1.0f + __uint_as_float(wv.x << 16))),
                               f32_to_bf16(v1 * inv * (1.0f + __uint_as_float(wv.x & 0xFFFF0000u))));
        ov.y = pack_bf16x2_u16(f32_to_bf16(v2 * inv * (1.0f + __uint_as_float(wv.y << 16))),
                               f32_to_bf16(v3 * inv * (1.0f + __uint_as_float(wv.y & 0xFFFF0000u))));
        ov.z = pack_bf16x2_u16(f32_to_bf16(v4 * inv * (1.0f + __uint_as_float(wv.z << 16))),
                               f32_to_bf16(v5 * inv * (1.0f + __uint_as_float(wv.z & 0xFFFF0000u))));
        ov.w = pack_bf16x2_u16(f32_to_bf16(v6 * inv * (1.0f + __uint_as_float(wv.w << 16))),
                               f32_to_bf16(v7 * inv * (1.0f + __uint_as_float(wv.w & 0xFFFF0000u))));
        o_u4[tid] = ov;
        return;
    }

    uint64_t row_off = (uint64_t)(t * num_groups + g) * group_size;
    uint64_t w_off = weight_shared ? 0ULL : (uint64_t)g * group_size;

    float sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(x[row_off + i]);
        sq = fmaf(v, v, sq);
    }

    __shared__ float sm[8];
    float ws = warp_reduce_sum(sq);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    float inv = sm[0];

    for (uint32_t j = tid; j < group_size; j += blockDim.x) {
        float v = bf16_to_f32(x[row_off + j]);
        float ww = 1.0f + bf16_to_f32(w[w_off + j]);
        out[row_off + j] = f32_to_bf16(v * inv * ww);
    }
}

/// Standard 1-centered RMSNorm (w, NOT 1+w) for DFlash2 (use_gemma_norm = false).
/// Launch: grid=(num_groups, T, 1), block=(256, 1, 1).
extern "C" __global__ void std_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t num_groups, uint32_t group_size, float eps
) {
    uint32_t g = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    uint64_t row_off = (uint64_t)(t * num_groups + g) * group_size;
    float sq = 0.0f;
    for (uint32_t i = tid; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(x[row_off + i]);
        sq = fmaf(v, v, sq);
    }

    __shared__ float sm[8];
    float ws = warp_reduce_sum(sq);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    float inv = sm[0];

    for (uint32_t j = tid; j < group_size; j += blockDim.x) {
        float v = bf16_to_f32(x[row_off + j]);
        float ww = bf16_to_f32(w[j]);
        out[row_off + j] = f32_to_bf16(v * inv * ww);
    }
}

extern "C" __global__ void silu_div_bf16(uint16_t* __restrict__ x, uint32_t n, float inv_div) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = bf16_to_f32(x[idx]) * inv_div;
    x[idx] = f32_to_bf16(siluf_fast(v));
}

extern "C" __global__ void hc_mix_reduce_bf16(
    const uint16_t* __restrict__ mix_up,
    const uint16_t* __restrict__ h_norm,
    uint16_t* __restrict__ out,
    uint32_t hidden_dim, uint32_t hc_count
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_dim) return;
    uint32_t t = blockIdx.y;
    uint64_t base = (uint64_t)t * hc_count * hidden_dim;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        uint64_t off = base + (uint64_t)s * hidden_dim + d;
        acc = fmaf(sigmoidf_fast(bf16_to_f32(mix_up[off])), bf16_to_f32(h_norm[off]), acc);
    }
    out[(uint64_t)t * hidden_dim + d] = f32_to_bf16(acc / (float)hc_count);
}

extern "C" __global__ void hc_inject_add_bf16(
    uint16_t* __restrict__ hyper_states,
    const uint16_t* __restrict__ block_out,
    const float* __restrict__ inject_logits,
    uint32_t hidden_dim, uint32_t hc_count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = hc_count * hidden_dim;
    if (idx >= total) return;
    uint32_t t = blockIdx.y;
    uint32_t s = idx / hidden_dim;
    uint32_t d = idx % hidden_dim;
    float w = 2.0f * sigmoidf_fast(inject_logits[t * hc_count + s] / (float)hc_count);
    float b = bf16_to_f32(block_out[(uint64_t)t * hidden_dim + d]);
    uint64_t off = (uint64_t)t * total + idx;
    hyper_states[off] = f32_to_bf16(fmaf(b, w, bf16_to_f32(hyper_states[off])));
}

extern "C" __global__ void broadcast_hc_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t hidden_dim, uint32_t hc_count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = hc_count * hidden_dim;
    if (idx >= total) return;
    uint32_t t = blockIdx.y;
    dst[(uint64_t)t * total + idx] = src[(uint64_t)t * hidden_dim + (idx % hidden_dim)];
}

extern "C" __global__ void hc_stream_mean_bf16(
    const uint16_t* __restrict__ hyper_states,
    uint16_t* __restrict__ out,
    uint32_t hidden_dim, uint32_t hc_count
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_dim) return;
    uint32_t t = blockIdx.y;
    uint64_t base = (uint64_t)t * hc_count * hidden_dim;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        acc += bf16_to_f32(hyper_states[base + (uint64_t)s * hidden_dim + d]);
    }
    out[(uint64_t)t * hidden_dim + d] = f32_to_bf16(acc / (float)hc_count);
}

extern "C" __global__ void copy_aux_tap_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst_concat,
    uint32_t h_dim, uint32_t num_taps, uint32_t tap_idx
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= h_dim) return;
    uint32_t t = blockIdx.y;
    dst_concat[(uint64_t)(t * num_taps + tap_idx) * h_dim + d] = src[(uint64_t)t * h_dim + d];
}

extern "C" __global__ void ple_gate_bf16(
    const uint16_t* __restrict__ key_normed,
    const uint16_t* __restrict__ query_normed,
    const uint16_t* __restrict__ value,
    uint16_t* __restrict__ gated_out,
    uint32_t hidden_dim, uint32_t hc_count
) {
    uint32_t s = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    uint64_t kq_base = (uint64_t)(t * hc_count + s) * hidden_dim;
    float dot = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        dot = fmaf(bf16_to_f32(key_normed[kq_base + i]), bf16_to_f32(query_normed[kq_base + i]), dot);
    }

    __shared__ float sm[8];
    float ws = warp_reduce_sum(dot);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) {
            float g0 = tot * rsqrtf((float)hidden_dim);
            float ag = fmaxf(fabsf(g0), 1e-6f);
            float sgn = (g0 > 0.0f) ? 1.0f : ((g0 < 0.0f) ? -1.0f : 0.0f);
            sm[0] = sigmoidf_fast(sqrtf(ag) * sgn);
        }
    }
    __syncthreads();
    float sig = sm[0];
    uint64_t v_base = (uint64_t)t * hidden_dim;
    for (uint32_t j = tid; j < hidden_dim; j += blockDim.x) {
        gated_out[kq_base + j] = f32_to_bf16(sig * bf16_to_f32(value[v_base + j]));
    }
}

/// Depthwise causal Conv1D with arbitrary dilation (1 for DeltaNet, 3 for PLE) + SiLU!
/// If `conv_snaps != nullptr`, does NOT overwrite `conv_state`; writes post-step snapshots to `conv_snaps[t]`.
/// Launch: grid=((C + 255) / 256, 1, 1), block=(256, 1, 1).
extern "C" __global__ void causal_conv1d_silu_bf16(
    const uint16_t* __restrict__ x,          // [T, C]
    uint16_t* __restrict__ conv_state,       // [state_len, C]
    uint16_t* __restrict__ conv_snaps,       // [T, state_len, C] or nullptr
    const uint16_t* __restrict__ weight,     // [C, kernel_size]
    uint16_t* __restrict__ out,              // [T, C]
    uint32_t c_dim, uint32_t t_len,
    uint32_t kernel_size, uint32_t dilation
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c_dim) return;
    if (kernel_size == 4u && dilation == 1u) {
        float w0 = bf16_to_f32(weight[(uint64_t)ch * 4u + 0u]);
        float w1 = bf16_to_f32(weight[(uint64_t)ch * 4u + 1u]);
        float w2 = bf16_to_f32(weight[(uint64_t)ch * 4u + 2u]);
        float w3 = bf16_to_f32(weight[(uint64_t)ch * 4u + 3u]);
        float h0 = bf16_to_f32(conv_state[0ULL * c_dim + ch]);
        float h1 = bf16_to_f32(conv_state[1ULL * c_dim + ch]);
        float h2 = bf16_to_f32(conv_state[2ULL * c_dim + ch]);
        for (uint32_t t = 0; t < t_len; ++t) {
            float cur = bf16_to_f32(x[(uint64_t)t * c_dim + ch]);
            float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
            out[(uint64_t)t * c_dim + ch] = f32_to_bf16(siluf_fast(acc));
            h0 = h1; h1 = h2; h2 = cur;
            if (conv_snaps != nullptr) {
                uint64_t sbase = (uint64_t)t * 3ULL * c_dim;
                conv_snaps[sbase + 0ULL * c_dim + ch] = f32_to_bf16(h0);
                conv_snaps[sbase + 1ULL * c_dim + ch] = f32_to_bf16(h1);
                conv_snaps[sbase + 2ULL * c_dim + ch] = f32_to_bf16(h2);
            }
        }
        if (conv_snaps == nullptr) {
            conv_state[0ULL * c_dim + ch] = f32_to_bf16(h0);
            conv_state[1ULL * c_dim + ch] = f32_to_bf16(h1);
            conv_state[2ULL * c_dim + ch] = f32_to_bf16(h2);
        }
        return;
    }
    uint32_t state_len = (kernel_size - 1) * dilation;

    float w[4];
    for (uint32_t k = 0; k < kernel_size; ++k) {
        w[k] = bf16_to_f32(weight[(uint64_t)ch * kernel_size + k]);
    }
    float hist[12];
    for (uint32_t s = 0; s < state_len; ++s) {
        hist[s] = bf16_to_f32(conv_state[(uint64_t)s * c_dim + ch]);
    }

    for (uint32_t t = 0; t < t_len; ++t) {
        float cur = bf16_to_f32(x[(uint64_t)t * c_dim + ch]);
        float acc = w[kernel_size - 1] * cur;
        for (uint32_t tap = 1; tap < kernel_size; ++tap) {
            acc = fmaf(w[kernel_size - 1 - tap], hist[state_len - tap * dilation], acc);
        }
        out[(uint64_t)t * c_dim + ch] = f32_to_bf16(siluf_fast(acc));

        if (state_len > 0) {
            for (uint32_t sh = 0; sh + 1 < state_len; ++sh) hist[sh] = hist[sh + 1];
            hist[state_len - 1] = cur;
            if (conv_snaps != nullptr) {
                uint64_t sbase = (uint64_t)t * state_len * c_dim;
                for (uint32_t s2 = 0; s2 < state_len; ++s2) {
                    conv_snaps[sbase + (uint64_t)s2 * c_dim + ch] = f32_to_bf16(hist[s2]);
                }
            }
        }
    }

    if (conv_snaps == nullptr) {
        for (uint32_t s2 = 0; s2 < state_len; ++s2) {
            conv_state[(uint64_t)s2 * c_dim + ch] = f32_to_bf16(hist[s2]);
        }
    }
}

extern "C" __global__ void add_inplace_bf16(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(src[idx]));
}

extern "C" __global__ void add_bf16(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = f32_to_bf16(bf16_to_f32(a[idx]) + bf16_to_f32(b[idx]));
}

extern "C" __global__ void silu_mul_bf16(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, uint16_t* __restrict__ out, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = f32_to_bf16(siluf_fast(bf16_to_f32(gate[idx])) * bf16_to_f32(up[idx]));
}

/// Router Top-K=8 softmax + renormalization over 256 experts.
/// Launch: grid=(T, 1, 1), block=(256, 1, 1).
extern "C" __global__ void router_topk8_softmax(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights
) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    float val = logits[(uint64_t)t * 256 + tid];
    __shared__ float sm_w[8];
    __shared__ float sm_gmax;
    __shared__ float sm_gsum;
    __shared__ float sm_p[256];

    float wmax = warp_reduce_max(val);
    if (lane == 0) sm_w[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : -1e30f;
        float gmax = warp_reduce_max(v);
        if (lane == 0) sm_gmax = gmax;
    }
    __syncthreads();
    float ex = __expf(val - sm_gmax);

    float wsum = warp_reduce_sum(ex);
    if (lane == 0) sm_w[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float gsum = warp_reduce_sum(v);
        if (lane == 0) sm_gsum = gsum;
    }
    __syncthreads();
    sm_p[tid] = ex / sm_gsum;
    __syncthreads();

    if (tid == 0) {
        float bv[8] = {-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f,-1.0f};
        int32_t bi[8] = {0,0,0,0,0,0,0,0};
        for (int e = 0; e < 256; ++e) {
            float p = sm_p[e];
            if (p > bv[7]) {
                int pos = 7;
                while (pos > 0 && p > bv[pos - 1]) {
                    bv[pos] = bv[pos - 1];
                    bi[pos] = bi[pos - 1];
                    --pos;
                }
                bv[pos] = p;
                bi[pos] = e;
            }
        }
        float sum8 = 0.0f;
        for (int k = 0; k < 8; ++k) sum8 += bv[k];
        float inv8 = (sum8 > 0.0f) ? (1.0f / sum8) : 1.0f;
        for (int k = 0; k < 8; ++k) {
            out_ids[t * 8 + k] = bi[k];
            out_weights[t * 8 + k] = bv[k] * inv8;
        }
    }
}

// ============================================================================
// 4. Fused Gated DeltaNet Recurrent + Gated RMSNorm (Sigmoid!) + Verify Snaps
// ============================================================================

/// If `state_snaps != nullptr`, leaves `state` untouched and writes post-step S into `state_snaps[t]`.
/// Launch: grid=(32, 1, 1) (1 block per v_head), block=(128, 1, 1) (1 thread per j_v).
extern "C" __global__ void gated_deltanet_fused(
    const uint16_t* __restrict__ qkv,      // [T, 8192]
    const uint16_t* __restrict__ z,        // [T, 4096]
    const float* __restrict__ a,           // [T, 32]
    const float* __restrict__ b,           // [T, 32]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    const uint16_t* __restrict__ norm_w,   // [128] 1-centered!
    float* __restrict__ state,             // [32, 128, 128]
    float* __restrict__ state_snaps,       // [T, 32, 128, 128] or nullptr
    uint16_t* __restrict__ out,            // [T, 4096]
    uint32_t t_len, float eps
) {
    uint32_t h_v = blockIdx.x;
    uint32_t h_k = h_v >> 1;
    uint32_t j = threadIdx.x;
    uint32_t lane = j & 31;
    uint32_t warp = j >> 5;

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);
    float nw = bf16_to_f32(norm_w[j]);
    const float q_scale = 0.08838834764831845f; // 1/sqrt(128)

    float* s_base = state + (uint64_t)h_v * 128 * 128;
    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_col[i] = s_base[i * 128 + j];
    }

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sw[4];

    for (uint32_t t = 0; t < t_len; ++t) {
        uint64_t qkv_base = (uint64_t)t * 8192;
        float q_raw = bf16_to_f32(qkv[qkv_base + h_k * 128 + j]);
        float k_raw = bf16_to_f32(qkv[qkv_base + 2048 + h_k * 128 + j]);
        float v_t   = bf16_to_f32(qkv[qkv_base + 4096 + h_v * 128 + j]);

        float q_sq = warp_reduce_sum(q_raw * q_raw);
        if (lane == 0) sw[warp] = q_sq;
        __syncthreads();
        float q_inv = rsqrtf(sw[0] + sw[1] + sw[2] + sw[3] + 1e-6f);
        sq[j] = q_raw * q_inv * q_scale;
        __syncthreads();

        float k_sq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) sw[warp] = k_sq;
        __syncthreads();
        float k_inv = rsqrtf(sw[0] + sw[1] + sw[2] + sw[3] + 1e-6f);
        sk[j] = k_raw * k_inv;
        __syncthreads();

        float a_t = a[(uint64_t)t * 32 + h_v];
        float b_t = b[(uint64_t)t * 32 + h_v];
        float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
        float beta_t = sigmoidf_fast(b_t);

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float sr = s_col[r] * decay_t;
            s_col[r] = sr;
            kv_mem = fmaf(sr, sk[r], kv_mem);
        }

        float delta = (v_t - kv_mem) * beta_t;
        float o_val = 0.0f;
        if (state_snaps != nullptr) {
            float* snap_base = state_snaps + (uint64_t)(t * 32 + h_v) * 128 * 128;
            #pragma unroll 8
            for (int r = 0; r < 128; ++r) {
                float sr = fmaf(sk[r], delta, s_col[r]);
                s_col[r] = sr;
                snap_base[r * 128 + j] = sr;
                o_val = fmaf(sr, sq[r], o_val);
            }
        } else {
            #pragma unroll 8
            for (int r = 0; r < 128; ++r) {
                float sr = fmaf(sk[r], delta, s_col[r]);
                s_col[r] = sr;
                o_val = fmaf(sr, sq[r], o_val);
            }
        }

        // Qwen4MoeTextRMSNormGated (1-centered norm_w, sigmoid(z) gate!)
        float o_sq = warp_reduce_sum(o_val * o_val);
        if (lane == 0) sw[warp] = o_sq;
        __syncthreads();
        float o_inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
        float normed_bf = bf16_to_f32(f32_to_bf16(o_val * o_inv));
        float z_t = bf16_to_f32(z[(uint64_t)t * 4096 + h_v * 128 + j]);
        out[(uint64_t)t * 4096 + h_v * 128 + j] = f32_to_bf16(normed_bf * nw * sigmoidf_fast(z_t));
        __syncthreads();
    }

    if (state_snaps == nullptr) {
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            s_base[i * 128 + j] = s_col[i];
        }
    }
}

// ============================================================================
// 5. Qwen Sparse Attention (QSA): Prep + Partial RoPE(64) + Indexer + Attn
// ============================================================================

__device__ __forceinline__ void rope_cos_sin(uint32_t pos, uint32_t pair_idx, float rope_dim_f, float rope_theta, float& c, float& s) {
    float inv_freq = 1.0f / powf(rope_theta, (float)(2 * pair_idx) / rope_dim_f);
    float angle = (float)pos * inv_freq;
    __sincosf(angle, &s, &c);
}

/// QSA Q/Gate split + Q RMSNorm (0-centered) + Partial RoPE(64)
/// Launch: grid=(16, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_q_gate_rope(
    const uint16_t* __restrict__ qg_in,    // [T, 16, 512]
    const uint16_t* __restrict__ q_norm_w, // [256]
    uint16_t* __restrict__ q_out,          // [T, 16, 256]
    uint16_t* __restrict__ gate_out,       // [T, 16, 256]
    uint32_t start_pos, float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;

    uint64_t in_base = (uint64_t)(t * 16 + h) * 512;
    uint64_t out_base = (uint64_t)(t * 16 + h) * 256;
    gate_out[out_base + d] = qg_in[in_base + 256 + d];

    float qv = bf16_to_f32(qg_in[in_base + d]);
    __shared__ float sm_q[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(qv * qv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(q_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(qv * sm_w[0] * ww));
    sm_q[d] = normed;
    __syncthreads();

    float fq = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(start_pos + t, d, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c - sm_q[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(start_pos + t, d - 32, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c + sm_q[d - 32] * s;
    }
    q_out[out_base + d] = f32_to_bf16(fq);
}

/// QSA K RMSNorm (0-centered) + Partial RoPE(64) + KV cache store
/// Launch: grid=(2, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_kv_rope_store(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint32_t start_pos, float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;

    uint64_t in_base = (uint64_t)(t * 2 + h) * 256;
    uint32_t pos = start_pos + t;
    uint64_t cache_base = (uint64_t)(pos * 2 + h) * 256;
    v_cache[cache_base + d] = v_in[in_base + d];

    float kv = bf16_to_f32(k_in[in_base + d]);
    __shared__ float sm_k[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(kv * kv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(k_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(kv * sm_w[0] * ww));
    sm_k[d] = normed;
    __syncthreads();

    float fk = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c - sm_k[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c + sm_k[d - 32] * s;
    }
    k_cache[cache_base + d] = f32_to_bf16(fk);
}

/// QSA Indexer Prep (handles both normal update and snapshot verify when `tail_snaps != nullptr`).
/// Launch: grid=(1, 1, 1), block=(128, 1, 1).
extern "C" __global__ void qsa_indexer_prep(
    const uint16_t* __restrict__ qk_idx,   // [T, 640]
    const uint16_t* __restrict__ q_ln_w,   // [128]
    const uint16_t* __restrict__ k_ln_w,   // [128]
    float* __restrict__ tail_k,            // [4, 128]
    float* __restrict__ tail_snaps,        // [T, 4, 128] or nullptr
    uint16_t* __restrict__ k_comp_cache,   // [max_groups, 128]
    uint16_t* __restrict__ q_idx_out,      // [T, 4, 128]
    uint32_t start_pos, uint32_t t_len, float rope_theta, float eps
) {
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;

    float qw = 1.0f + bf16_to_f32(q_ln_w[d]);
    float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    float tbuf[4];
    for (int s = 0; s < 4; ++s) tbuf[s] = tail_k[s * 128 + d];

    __shared__ float sm_x[128];
    __shared__ float sm_w[4];

    for (uint32_t t = 0; t < t_len; ++t) {
        uint32_t pos = start_pos + t;
        uint64_t rbase = (uint64_t)t * 640;

        for (uint32_t h = 0; h < 4; ++h) {
            float qv = bf16_to_f32(qk_idx[rbase + h * 128 + d]);
            float ws = warp_reduce_sum(qv * qv);
            if (lane == 0) sm_w[warp] = ws;
            __syncthreads();
            float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
            float normed = bf16_to_f32(f32_to_bf16(qv * inv * qw));
            sm_x[d] = normed;
            __syncthreads();

            float fq = normed;
            if (d < 32) {
                float c, s;
                rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
                fq = sm_x[d] * c - sm_x[d + 32] * s;
            } else if (d < 64) {
                float c, s;
                rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
                fq = sm_x[d] * c + sm_x[d - 32] * s;
            }
            q_idx_out[(uint64_t)(t * 4 + h) * 128 + d] = f32_to_bf16(fq);
            __syncthreads();
        }

        uint32_t slot = pos & 3u;
        tbuf[slot] = bf16_to_f32(qk_idx[rbase + 512 + d]);
        if (tail_snaps != nullptr) {
            uint64_t sb = (uint64_t)t * 512;
            for (int s = 0; s < 4; ++s) tail_snaps[sb + s * 128 + d] = tbuf[s];
        }

        if (slot == 3u) {
            float mean_k = 0.25f * (tbuf[0] + tbuf[1] + tbuf[2] + tbuf[3]);
            float kb = bf16_to_f32(f32_to_bf16(mean_k));
            float ws = warp_reduce_sum(kb * kb);
            if (lane == 0) sm_w[warp] = ws;
            __syncthreads();
            float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
            float normed = bf16_to_f32(f32_to_bf16(kb * inv * kw));
            sm_x[d] = normed;
            __syncthreads();

            float fk = normed;
            uint32_t grp_start = pos - 3;
            if (d < 32) {
                float c, s;
                rope_cos_sin(grp_start, d, 64.0f, rope_theta, c, s);
                fk = sm_x[d] * c - sm_x[d + 32] * s;
            } else if (d < 64) {
                float c, s;
                rope_cos_sin(grp_start, d - 32, 64.0f, rope_theta, c, s);
                fk = sm_x[d] * c + sm_x[d - 32] * s;
            }
            k_comp_cache[(uint64_t)(pos >> 2) * 128 + d] = f32_to_bf16(fk);
            __syncthreads();
        }
    }

    if (tail_snaps == nullptr) {
        for (int s = 0; s < 4; ++s) tail_k[s * 128 + d] = tbuf[s];
    }
}

extern "C" __global__ void qsa_indexer_score(
    const uint16_t* __restrict__ q_idx,
    const uint16_t* __restrict__ k_comp_cache,
    float* __restrict__ scores_out,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t start_pos, uint32_t max_groups
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t g = blockIdx.x * 8 + warp;
    if (g >= max_groups) return;
    uint32_t t = blockIdx.y;

    uint32_t pos = (pos_ptr ? *pos_ptr : start_pos) + t;
    uint32_t complete_groups = (pos + 1) >> 2;
    if (g >= complete_groups) return;

    const uint32_t* k_ptr = reinterpret_cast<const uint32_t*>(k_comp_cache) + (uint64_t)g * 64 + lane * 2;
    uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_ptr));

    float total = 0.0f;
    for (uint32_t h = 0; h < 4; ++h) {
        const uint32_t* q_ptr = reinterpret_cast<const uint32_t*>(q_idx) + (uint64_t)(t * 4 + h) * 64 + lane * 2;
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        float hd = warp_reduce_sum(dot_bf16x2(qv.x, kv.x) + dot_bf16x2(qv.y, kv.y));
        if (hd > 0.0f) total += hd;
    }
    if (lane == 0) {
        scores_out[(uint64_t)t * max_groups + g] = total * 0.08838834764831845f;
    }
}

// Exclusive scan of 256 thread-local counts. Component sums cannot exceed
// 256 when packing two ballot ranks into the low and high halves of one word.
__device__ __forceinline__ uint32_t scan_256(uint32_t value, uint32_t* warp_totals) {
    uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    uint32_t sum = value;
    #pragma unroll
    for (uint32_t d = 1; d < 32; d <<= 1) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += prev;
    }
    if (lane == 31u) warp_totals[warp] = sum;
    __syncthreads();
    uint32_t before = sum - value;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) if (i < warp) before += warp_totals[i];
    return before;
}

extern "C" __global__ void qsa_select_topk_groups(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_groups,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t start_pos, uint32_t max_groups, uint32_t group_budget
) {
    uint32_t t = blockIdx.x, tid = threadIdx.x;
    uint32_t n = ((pos_ptr ? *pos_ptr : start_pos) + t + 1u) >> 2;
    int32_t* dst = topk_groups + (uint64_t)t * group_budget;
    if (n <= group_budget) {
        for (uint32_t i = tid; i < group_budget; i += 256)
            dst[i] = (i < n) ? (int32_t)i : -1;
        return;
    }

    // Scores are sums of positive dot products, so their unsigned IEEE bits
    // sort in numeric order. Select the exact kth key with four radix passes.
    // Only the integer histogram uses atomics, never the attention order.
    const float* row = scores + (uint64_t)t * max_groups;
    __shared__ uint32_t hist[256], sums[8], cutoff, needed;
    if (tid == 0) { cutoff = 0; needed = group_budget; }
    __syncthreads();
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        uint32_t prefix = cutoff, rank = needed;
        hist[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 256u) {
            uint32_t v = __float_as_uint(row[i]);
            if ((v & mask) == prefix) atomicAdd(hist + ((v >> shift) & 255u), 1u);
        }
        __syncthreads();
        uint32_t bucket = 255u - tid, c = hist[bucket];
        uint32_t before = scan_256(c, sums);
        if (before < rank && before + c >= rank) {
            cutoff = prefix | (bucket << shift);
            needed = rank - before;
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    // Keep ties in increasing key-position order. A fixed order is necessary
    // for the sequential softmax to agree between AR and speculative passes.
    uint32_t written = 0, ties = needed, key = cutoff;
    for (uint32_t base = 0; base < n; base += 256u) {
        uint32_t i = base + tid;
        uint32_t v = i < n ? __float_as_uint(row[i]) : 0;
        bool gt = i < n && v > key, eq = i < n && v == key;
        uint32_t before = scan_256((uint32_t)gt + ((uint32_t)eq << 16), sums);
        uint32_t total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[w];
        uint32_t prior_ties = before >> 16;
        if (gt || (eq && prior_ties < ties)) {
            dst[written + (before & 65535u) + min(ties, prior_ties)] = (int32_t)i;
        }
        uint32_t take = min(ties, total >> 16);
        written += (total & 65535u) + take;
        ties -= take;
        __syncthreads();
    }
}

/// Qwen Sparse Attention (GQA 16Q/2KV, head_dim=256) + Sigmoid Output Gate!
/// Launch: grid=(16, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_attention_gated(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ topk_groups,
    uint16_t* __restrict__ out,
    uint32_t start_pos, uint32_t group_budget, uint32_t use_sparse
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t kv_h = h >> 3;

    uint64_t q_base = (uint64_t)(t * 16 + h) * 256;
    float q_val = bf16_to_f32(q[q_base + d]) * 0.0625f;

    uint32_t pos = start_pos + t;
    uint32_t complete_groups = (pos + 1) >> 2;
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1) - tail_start;

    __shared__ float sm_w[8];
    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;

    if (!use_sparse || complete_groups <= group_budget) {
        for (uint32_t s = 0; s <= pos; ++s) {
            uint64_t kv_off = (uint64_t)(s * 2 + kv_h) * 256 + d;
            float kv = bf16_to_f32(__ldg(k_cache + kv_off));
            float vv = bf16_to_f32(__ldg(v_cache + kv_off));

            float wd = warp_reduce_sum(q_val * kv);
            if (lane == 0) sm_w[warp] = wd;
            __syncthreads();
            float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];

            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float p = __expf(score - m_new);
            l_i = fmaf(l_i, alpha, p);
            acc = fmaf(acc, alpha, p * vv);
            m_i = m_new;
            __syncthreads();
        }
    } else {
        const int32_t* grp_row = topk_groups + (uint64_t)t * group_budget;
        for (uint32_t gi = 0; gi < group_budget; ++gi) {
            int32_t grp = grp_row[gi];
            if (grp < 0) continue;
            uint32_t base_tok = (uint32_t)grp << 2;
            for (uint32_t o4 = 0; o4 < 4; ++o4) {
                uint32_t s = base_tok + o4;
                uint64_t kv_off = (uint64_t)(s * 2 + kv_h) * 256 + d;
                float kv = bf16_to_f32(__ldg(k_cache + kv_off));
                float vv = bf16_to_f32(__ldg(v_cache + kv_off));

                float wd = warp_reduce_sum(q_val * kv);
                if (lane == 0) sm_w[warp] = wd;
                __syncthreads();
                float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];

                float m_new = fmaxf(m_i, score);
                float alpha = __expf(m_i - m_new);
                float p = __expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
                acc = fmaf(acc, alpha, p * vv);
                m_i = m_new;
                __syncthreads();
            }
        }
        for (uint32_t ti = 0; ti < tail_len; ++ti) {
            uint32_t s = tail_start + ti;
            uint64_t kv_off = (uint64_t)(s * 2 + kv_h) * 256 + d;
            float kv = bf16_to_f32(__ldg(k_cache + kv_off));
            float vv = bf16_to_f32(__ldg(v_cache + kv_off));

            float wd = warp_reduce_sum(q_val * kv);
            if (lane == 0) sm_w[warp] = wd;
            __syncthreads();
            float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];

            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float p = __expf(score - m_new);
            l_i = fmaf(l_i, alpha, p);
            acc = fmaf(acc, alpha, p * vv);
            m_i = m_new;
            __syncthreads();
        }
    }

    float attn_v = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float attn_bf = bf16_to_f32(f32_to_bf16(attn_v));
    float g_val = bf16_to_f32(gate[q_base + d]);
    out[q_base + d] = f32_to_bf16(attn_bf * sigmoidf_fast(g_val));
}

// ============================================================================
// 6. DFlash2 Speculative Decoding Kernels
// ============================================================================

/// DFlash2 Grouped Dynamic 2-Tap Causal Conv inside block (block_size = 8, group_size = 16).
/// Launch: grid=((H + 255) / 256, T, 1), block=(256, 1, 1).
extern "C" __global__ void dflash_grouped_conv_bf16(
    const uint16_t* __restrict__ x,           // [T, H]
    const uint16_t* __restrict__ coeffs,      // [T, 2(side), 2(tap), G]
    const uint16_t* __restrict__ base_kernel, // [2, 2, H]
    uint16_t* __restrict__ out,               // [T, H]
    uint32_t h_dim, uint32_t group_size, uint32_t block_size, uint32_t side
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= h_dim) return;
    uint32_t t = blockIdx.y;
    uint32_t g = c / group_size;
    uint32_t num_g = h_dim / group_size;
    uint32_t pos = t % block_size;

    uint64_t c0 = (uint64_t)(t * 4 + side * 2) * num_g + g;
    uint64_t b0 = (uint64_t)(side * 2) * h_dim + c;
    float k0 = bf16_to_f32(base_kernel[b0]) + bf16_to_f32(coeffs[c0]);
    float acc = k0 * bf16_to_f32(x[(uint64_t)t * h_dim + c]);

    if (pos >= 1u) {
        uint64_t c1 = (uint64_t)(t * 4 + side * 2 + 1) * num_g + g;
        uint64_t b1 = (uint64_t)(side * 2 + 1) * h_dim + c;
        float k1 = bf16_to_f32(base_kernel[b1]) + bf16_to_f32(coeffs[c1]);
        acc = fmaf(k1, bf16_to_f32(x[(uint64_t)(t - 1) * h_dim + c]), acc);
    }
    out[(uint64_t)t * h_dim + c] = f32_to_bf16(acc);
}

/// DFlash2 per-head 1-centered RMSNorm + full RoPE(128).
/// Launch: grid=(num_heads, T, 1), block=(128, 1, 1).
extern "C" __global__ void dflash_norm_rope128_bf16(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst,
    uint32_t num_heads, uint32_t start_pos, uint32_t ring_size,
    float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;

    uint64_t in_base = (uint64_t)(t * num_heads + h) * 128;
    float v = bf16_to_f32(src[in_base + d]);

    __shared__ float sm_d[128];
    __shared__ float sm_w[4];
    float ws = warp_reduce_sum(v * v);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
    float normed = bf16_to_f32(f32_to_bf16(v * inv * bf16_to_f32(norm_w[d])));
    sm_d[d] = normed;
    __syncthreads();

    uint32_t pos = start_pos + t;
    float out_v;
    if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d, 128.0f, rope_theta, c, s);
        out_v = sm_d[d] * c - sm_d[d + 64] * s;
    } else {
        float c, s;
        rope_cos_sin(pos, d - 64, 128.0f, rope_theta, c, s);
        out_v = sm_d[d] * c + sm_d[d - 64] * s;
    }

    uint64_t dst_row = (ring_size > 0u)
        ? ((uint64_t)(pos % ring_size) * num_heads + h)
        : ((uint64_t)t * num_heads + h);
    dst[dst_row * 128 + d] = f32_to_bf16(out_v);
}

extern "C" __global__ void dflash_store_v_ring_bf16(
    const uint16_t* __restrict__ v_src,
    uint16_t* __restrict__ v_ring,
    uint32_t num_kv_heads, uint32_t start_pos, uint32_t ring_size
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t pos = start_pos + t;
    uint64_t dst_row = (uint64_t)(pos % ring_size) * num_kv_heads + h;
    v_ring[dst_row * 128 + d] = v_src[(uint64_t)(t * num_kv_heads + h) * 128 + d];
}

/// DFlash2 Causal Sliding-Window GQA Attention (16 Q heads, 2 KV heads, head_dim = 128, window = 2048).
/// Launch: grid=(16, block_size, 1), block=(128, 1, 1).
extern "C" __global__ void dflash_sliding_attn_bf16(
    const uint16_t* __restrict__ q_blk,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    uint16_t* __restrict__ out,
    uint32_t anchor_pos, uint32_t ring_size, uint32_t sliding_window
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t kv_h = h >> 3;

    float q_val = bf16_to_f32(q_blk[(uint64_t)(t * 16 + h) * 128 + d]) * 0.08838834764831845f;
    uint32_t pos = anchor_pos + t;
    uint32_t win_start = (pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;

    __shared__ float sm_w[4];
    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;

    for (uint32_t p = win_start; p < anchor_pos; ++p) {
        uint64_t off = (uint64_t)((p % ring_size) * 2 + kv_h) * 128 + d;
        float kv = bf16_to_f32(__ldg(k_ring + off));
        float vv = bf16_to_f32(__ldg(v_ring + off));
        float wd = warp_reduce_sum(q_val * kv);
        if (lane == 0) sm_w[warp] = wd;
        __syncthreads();
        float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3];
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float pr = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pr);
        acc = fmaf(acc, alpha, pr * vv);
        m_i = m_new;
        __syncthreads();
    }

    for (uint32_t s = 0; s <= t; ++s) {
        uint64_t off = (uint64_t)(s * 2 + kv_h) * 128 + d;
        float kv = bf16_to_f32(k_blk[off]);
        float vv = bf16_to_f32(v_blk[off]);
        float wd = warp_reduce_sum(q_val * kv);
        if (lane == 0) sm_w[warp] = wd;
        __syncthreads();
        float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3];
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float pr = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pr);
        acc = fmaf(acc, alpha, pr * vv);
        m_i = m_new;
        __syncthreads();
    }

    out[(uint64_t)(t * 16 + h) * 128 + d] = f32_to_bf16((l_i > 0.0f) ? (acc / l_i) : 0.0f);
}

// Select the best 16 from up to 2048 candidates. Each thread owns eight
// scores in registers. Reduce first within a warp, then across eight warp
// winners. All warps recover the same winning ID to exclude on the next pass.
template<bool MERGE>
__device__ __forceinline__ void select_16(
    const float* __restrict__ scores, const int32_t* __restrict__ indices,
    uint32_t start, uint32_t end, float* __restrict__ out_vals, int32_t* __restrict__ out_ids
) {
    uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    constexpr uint32_t invalid = 0xffffffffu;
    constexpr float empty = -1e38f;
    float v[8];
    uint32_t id[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t i = start + tid + 256u * j;
        v[j] = i < end ? scores[i] : empty;
        id[j] = MERGE ? (uint32_t)indices[i] : i;
    }
    __shared__ float warp_values[8];
    __shared__ uint32_t warp_ids[8];
    #pragma unroll 1
    for (int rank = 0; rank < 16; ++rank) {
        float best = empty;
        uint32_t winner = invalid;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            // For a given thread, equal scores occur in increasing ID
            // order, including the merge of disjoint vocabulary chunks.
            if (v[j] > best) { best = v[j]; winner = id[j]; }
        }
        float wmax = warp_reduce_max(best);
        uint32_t wid = __reduce_min_sync(0xffffffffu, best == wmax ? winner : invalid);
        if (lane == 0) { warp_values[warp] = wmax; warp_ids[warp] = wid; }
        __syncthreads();
        float value = lane < 8 ? warp_values[lane] : empty;
        uint32_t candidate = lane < 8 ? warp_ids[lane] : invalid;
        float maximum = warp_reduce_max(value);
        uint32_t selected = __reduce_min_sync(0xffffffffu, value == maximum ? candidate : invalid);
        if (tid == 0) {
            out_vals[rank] = maximum;
            out_ids[rank] = (int32_t)selected;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (id[j] == selected) v[j] = empty;
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk16_stage1_f32(
    const float* __restrict__ logits, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, uint32_t vocab_size
) {
    uint32_t chunk = (vocab_size + 127u) / 128u;
    uint32_t start = blockIdx.x * chunk;
    uint32_t dst = (blockIdx.y * 128u + blockIdx.x) * 16u;
    select_16<false>(logits + blockIdx.y * vocab_size, nullptr, start,
                     min(start + chunk, vocab_size), out_vals + dst, out_ids + dst);
}

extern "C" __global__ void topk16_stage2_f32(
    const float* __restrict__ cand_vals, const int32_t* __restrict__ cand_ids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids
) {
    uint32_t base = blockIdx.x * 2048u, dst = blockIdx.x * 16u;
    select_16<true>(cand_vals + base, cand_ids + base, 0u, 2048u, out_vals + dst, out_ids + dst);
}

/// DFlash2 Low-Rank Candidate Selector Lattice Scorer:
/// scores[e, p, c] = unary[e, c] + dot(pred_cb[pred] * h_proj[e], succ_cb[cand])
/// Launch: grid=(16, 16, 7), block=(256, 1, 1).
extern "C" __global__ void dflash_selector_lattice(
    const uint16_t* __restrict__ pred_cb,   // [vocab, 256] BF16
    const uint16_t* __restrict__ succ_cb,   // [vocab, 256] BF16
    const uint16_t* __restrict__ h_proj,    // [7, 256] BF16
    const int32_t* __restrict__ cand_ids,   // [7, 16]
    const float* __restrict__ unary_logits, // [7, 16]
    int32_t anchor_id,
    float* __restrict__ out_scores          // [7, 16, 16]
) {
    uint32_t c = blockIdx.x;
    uint32_t p = blockIdx.y;
    uint32_t e = blockIdx.z;
    uint32_t r = threadIdx.x;
    uint32_t lane = r & 31;
    uint32_t warp = r >> 5;

    uint32_t pred_id = (e == 0u) ? (uint32_t)anchor_id : (uint32_t)cand_ids[(e - 1) * 16 + p];
    uint32_t succ_id = (uint32_t)cand_ids[e * 16 + c];

    float pv = bf16_to_f32(__ldg(pred_cb + (uint64_t)pred_id * 256 + r));
    float hv = bf16_to_f32(h_proj[e * 256 + r]);
    float sv = bf16_to_f32(__ldg(succ_cb + (uint64_t)succ_id * 256 + r));
    float prod = bf16_to_f32(f32_to_bf16(pv * hv)) * sv;

    __shared__ float sm[8];
    float ws = warp_reduce_sum(prod);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) {
            out_scores[(e * 16 + p) * 16 + c] = unary_logits[e * 16 + c] + tot;
        }
    }
}

/// Fast GPU Argmax Stage 1 (grid=(256, rows, 1), block=(256, 1, 1))
extern "C" __global__ void argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ block_max,
    uint32_t* __restrict__ block_idx,
    uint32_t vocab_size
) {
    uint32_t bid = blockIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;
    const float* row_ptr = logits + (uint64_t)row * vocab_size;

    float bv = -1e38f;
    uint32_t bi = 0;
    for (uint32_t idx = bid * 256 + tid; idx < vocab_size; idx += 65536) {
        float v = __ldg(row_ptr + idx);
        if (v > bv) { bv = v; bi = idx; }
    }

    __shared__ float sm_v[256];
    __shared__ uint32_t sm_i[256];
    sm_v[tid] = bv; sm_i[tid] = bi;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if ((int)tid < step && sm_v[tid + step] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + step];
            sm_i[tid] = sm_i[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_max[(uint64_t)row * 256 + bid] = sm_v[0];
        block_idx[(uint64_t)row * 256 + bid] = sm_i[0];
    }
}

/// Fast GPU Argmax Stage 2 (grid=(rows, 1, 1), block=(256, 1, 1))
extern "C" __global__ void argmax_stage2_f32(
    const float* __restrict__ block_max,
    const uint32_t* __restrict__ block_idx,
    uint32_t* __restrict__ out_tokens
) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    __shared__ float sm_v[256];
    __shared__ uint32_t sm_i[256];
    sm_v[tid] = block_max[(uint64_t)row * 256 + tid];
    sm_i[tid] = block_idx[(uint64_t)row * 256 + tid];
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if ((int)tid < step && sm_v[tid + step] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + step];
            sm_i[tid] = sm_i[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) out_tokens[row] = sm_i[0];
}

// ============================================================================
// 7. Blackwell High-Bandwidth Fused Kernels + CUDA-Graph Pos-Ptr + Multi-Slot Batching
// ============================================================================

/// High-ILP 2-rows-per-warp BF16 GEMV (reuses x across 2 weight rows + 4-way FMA unroll).
/// Launch: grid=((M + 15) / 16, T, 1), block=(256, 1, 1) (8 warps, 2 rows/warp).
extern "C" __global__ void bf16_gemv_2row(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t m, uint32_t k, float scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= m) return;
    uint32_t row1 = row0 + 1;
    bool has1 = (row1 < m);
    uint32_t t = blockIdx.y;

    uint32_t k_u32 = k >> 1;
    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(w) + (uint64_t)row0 * k_u32;
    const uint32_t* w1 = has1 ? (reinterpret_cast<const uint32_t*>(w) + (uint64_t)row1 * k_u32) : w0;
    const uint32_t* xr = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * k_u32;

    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    for (uint32_t idx = lane * 4; idx + 3 < k_u32; idx += 128) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + idx));
        uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w0 + idx));
        a0 += dot_bf16x2(wv0.x, xv.x) + dot_bf16x2(wv0.y, xv.y);
        a1 += dot_bf16x2(wv0.z, xv.z) + dot_bf16x2(wv0.w, xv.w);
        if (has1) {
            uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w1 + idx));
            b0 += dot_bf16x2(wv1.x, xv.x) + dot_bf16x2(wv1.y, xv.y);
            b1 += dot_bf16x2(wv1.z, xv.z) + dot_bf16x2(wv1.w, xv.w);
        }
    }
    float s0 = warp_reduce_sum(a0 + a1) * scale;
    if (lane == 0) y[(uint64_t)t * m + row0] = f32_to_bf16(s0);
    if (has1) {
        float s1 = warp_reduce_sum(b0 + b1) * scale;
        if (lane == 0) y[(uint64_t)t * m + row1] = f32_to_bf16(s1);
    }
}

extern "C" __global__ void bf16_gemv_2row_f32(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    uint32_t m, uint32_t k, float scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= m) return;
    uint32_t row1 = row0 + 1;
    bool has1 = (row1 < m);
    uint32_t t = blockIdx.y;

    uint32_t k_u32 = k >> 1;
    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(w) + (uint64_t)row0 * k_u32;
    const uint32_t* w1 = has1 ? (reinterpret_cast<const uint32_t*>(w) + (uint64_t)row1 * k_u32) : w0;
    const uint32_t* xr = reinterpret_cast<const uint32_t*>(x) + (uint64_t)t * k_u32;

    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    for (uint32_t idx = lane * 4; idx + 3 < k_u32; idx += 128) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + idx));
        uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w0 + idx));
        a0 += dot_bf16x2(wv0.x, xv.x) + dot_bf16x2(wv0.y, xv.y);
        a1 += dot_bf16x2(wv0.z, xv.z) + dot_bf16x2(wv0.w, xv.w);
        if (has1) {
            uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w1 + idx));
            b0 += dot_bf16x2(wv1.x, xv.x) + dot_bf16x2(wv1.y, xv.y);
            b1 += dot_bf16x2(wv1.z, xv.z) + dot_bf16x2(wv1.w, xv.w);
        }
    }
    float s0 = warp_reduce_sum(a0 + a1) * scale;
    if (lane == 0) y[(uint64_t)t * m + row0] = s0;
    if (has1) {
        float s1 = warp_reduce_sum(b0 + b1) * scale;
        if (lane == 0) y[(uint64_t)t * m + row1] = s1;
    }
}

__device__ __forceinline__ uint4 unpack_bf16_tile(
    const uint32_t* __restrict__ packed, uint32_t tile, uint32_t lane, uint32_t base
) {
    const uint32_t* src = packed + tile * 96u;
    uint2 low = __ldg(reinterpret_cast<const uint2*>(src) + lane);
    uint32_t h = __ldg(src + 64u + lane);
    uint32_t r = __funnelshift_r(h, h, 4);
    uint32_t bias = base * 0x00800080u;
    uint4 w;
    w.x = (__byte_perm(low.x, h, 0x5140) & 0x87ff87ffu) + bias;
    w.y = (__byte_perm(low.x, h, 0x7362) & 0x87ff87ffu) + bias;
    w.z = (__byte_perm(low.y, r, 0x5140) & 0x87ff87ffu) + bias;
    w.w = (__byte_perm(low.y, r, 0x7362) & 0x87ff87ffu) + bias;
    return w;
}

__device__ __forceinline__ uint4 load_bf16_tile(
    const uint4* __restrict__ raw, const uint32_t* __restrict__ packed,
    const uint8_t* __restrict__ bases, uint32_t tile, uint32_t lane
) {
    uint32_t base = __ldg(bases + tile);
    if (base == 255u) return __ldg(raw + tile * 32u + lane);
    return unpack_bf16_tile(packed, tile, lane, base);
}

// ---- v3 Zero-Spill Compile-Time Unrolled HC & MoE Pre-Proj Helpers ----

template <int T_STATIC>
__device__ __forceinline__ void hc_mix_down_t_impl(
    const uint4* __restrict__ x_u4,
    const uint4* __restrict__ w_u4,
    uint16_t* __restrict__ out_low,
    float* __restrict__ out_inject,
    uint4 sm_x[8][64],
    float sm_red[2][8][2],
    uint32_t k_u4, uint32_t row_base, uint32_t num_rows, uint32_t lowrank, uint32_t t0, uint32_t t_cnt, float inv_div,
    const uint32_t* __restrict__ packed
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row_local = warp >> 1; // 0 or 1
    uint32_t sub_w = warp & 1;      // 0 or 1 (splits 64-uint4 K-tile across 2 warps!)
    uint32_t row = row_base + row_local;
    bool valid = (row < num_rows);
    const uint4* w_row_u4 = valid ? (w_u4 + (uint64_t)row * k_u4) : w_u4;

    float acc[T_STATIC];
    #pragma unroll
    for (int ti = 0; ti < T_STATIC; ++ti) acc[ti] = 0.0f;

    const uint8_t* bases = packed ? reinterpret_cast<const uint8_t*>(packed + num_rows * 32u * 96u) : nullptr;
    uint32_t total_load = t_cnt * 64u;
    uint32_t kk_me = sub_w * 32u + lane;
    if (packed) {
        // Keep the original two-warp reduction and FMA order. Read the
        // activations through cache to avoid a pair of barriers per tile.
        if (valid) {
            #pragma unroll 4
            for (uint32_t i = sub_w; i < 32u; i += 2u) {
                const uint4 wv = load_bf16_tile(w_u4, packed, bases, row * 32u + i, lane);
                #pragma unroll
                for (int ti = 0; ti < T_STATIC; ++ti) {
                    if (ti < (int)t_cnt) {
                        uint4 xv = __ldg(x_u4 + ti * 1024u + i * 32u + lane);
                        acc[ti] = fma_bf16x8(wv, xv, acc[ti]);
                    }
                }
            }
        }
    } else for (uint32_t k0 = 0; k0 < k_u4; k0 += 64u) {
        for (uint32_t i = tid; i < total_load; i += 128u) {
            uint32_t ti = i >> 6;
            uint32_t kk = i & 63u;
            sm_x[ti][kk] = __ldg(x_u4 + (uint64_t)ti * k_u4 + k0 + kk);
        }
        __syncthreads();
        if (valid) {
            uint4 wv = __ldg(w_row_u4 + k0 + kk_me);
            #pragma unroll
            for (int ti = 0; ti < T_STATIC; ++ti) {
                if (ti < (int)t_cnt) {
                    acc[ti] = fma_bf16x8(wv, sm_x[ti][kk_me], acc[ti]);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        constexpr uint32_t group = 32 / T_STATIC;
        float ws = warp_sum_rows(acc, lane);
        if (lane % group == 0) sm_red[row_local][lane / group][sub_w] = ws;
    }
    __syncthreads();
    if (valid && sub_w == 0 && lane < t_cnt) {
        float tot = sm_red[row_local][lane][0] + sm_red[row_local][lane][1];
        uint32_t t = t0 + lane;
        if (row < lowrank) {
            float b = bf16_to_f32(f32_to_bf16(tot));
            out_low[(uint64_t)t * lowrank + row] = f32_to_bf16(siluf_fast(b * inv_div));
        } else if (out_inject != nullptr) {
            out_inject[(uint64_t)t * 4 + (row - lowrank)] = tot;
        }
    }
}

/// Fused Multi-T HC Mix-Down + SiLU(x / hc_count) + Block-Inject (2 rows/block, K_TILE=512 SMEM x reuse!).
/// Launch: grid=((num_rows + 1) / 2, (T + 7) / 8, 1), block=(128, 1, 1).
extern "C" __global__ void hc_mix_down_silu_inject_bf16(
    const uint16_t* __restrict__ x,          // [T, 8192] BF16 (hc_normed)
    const uint16_t* __restrict__ w_stacked,  // [260 or 256, 8192] BF16
    uint16_t* __restrict__ out_low,          // [T, 256] BF16
    float* __restrict__ out_inject,          // [T, 4] F32 (nullable)
    uint32_t k_dim, uint32_t lowrank, uint32_t t_total, float inv_div,
    const uint32_t* __restrict__ packed
) {
    uint32_t num_rows = (out_inject != nullptr) ? (lowrank + 4u) : lowrank;
    uint32_t row_base = blockIdx.x * 2u;
    uint32_t t0 = blockIdx.y * 8u;
    uint32_t t_cnt = (t0 + 8u <= t_total) ? 8u : (t_total - t0);
    uint32_t k_u4 = k_dim >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_stacked);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + (uint64_t)t0 * k_u4;
    __shared__ uint4 sm_x[8][64];
    __shared__ float sm_red[2][8][2];

    if (t_cnt == 1u) {
        hc_mix_down_t_impl<1>(x_u4, w_u4, out_low, out_inject, sm_x, sm_red, k_u4, row_base, num_rows, lowrank, t0, 1u, inv_div, packed);
    } else if (t_cnt == 8u) {
        hc_mix_down_t_impl<8>(x_u4, w_u4, out_low, out_inject, sm_x, sm_red, k_u4, row_base, num_rows, lowrank, t0, 8u, inv_div, packed);
    } else if (t_cnt == 4u) {
        hc_mix_down_t_impl<4>(x_u4, w_u4, out_low, out_inject, sm_x, sm_red, k_u4, row_base, num_rows, lowrank, t0, 4u, inv_div, packed);
    } else if (t_cnt == 2u) {
        hc_mix_down_t_impl<2>(x_u4, w_u4, out_low, out_inject, sm_x, sm_red, k_u4, row_base, num_rows, lowrank, t0, 2u, inv_div, packed);
    } else {
        hc_mix_down_t_impl<8>(x_u4, w_u4, out_low, out_inject, sm_x, sm_red, k_u4, row_base, num_rows, lowrank, t0, t_cnt, inv_div, packed);
    }
}

template <int T_STATIC>
__device__ __forceinline__ void hc_mix_up_t_impl(
    const uint4* __restrict__ w_u4,
    const uint4* __restrict__ low,
    const uint16_t* __restrict__ h_norm,
    uint16_t* __restrict__ out,
    uint32_t d, uint32_t hidden_dim, uint32_t hc_count, uint32_t t0, uint32_t t_cnt,
    const uint32_t* __restrict__ packed
) {
    uint32_t lane = threadIdx.x & 31;
    constexpr uint32_t group = 32 / T_STATIC;
    uint32_t pos = lane / group;
    float my_acc = 0.0f;
    uint32_t hc_stride = hc_count * hidden_dim;

    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        uint64_t row = (uint64_t)s * hidden_dim + d;
        uint4 wv = packed ? load_bf16_tile(w_u4, packed, reinterpret_cast<const uint8_t*>(packed + 8192u * 96u), (uint32_t)row, lane)
                          : __ldg(w_u4 + row * 32 + lane);
        float acc[T_STATIC] = {};
        #pragma unroll
        for (int ti = 0; ti < T_STATIC; ++ti) {
            if (ti < (int)t_cnt) {
                acc[ti] = fma_bf16x8(wv, __ldg(low + ti * 32 + lane), 0.0f);
            }
        }
        float my_dot = warp_sum_rows(acc, lane);
        if (lane % group == 0 && pos < t_cnt) {
            float mw = sigmoidf_fast(bf16_to_f32(f32_to_bf16(my_dot)));
            float hn = bf16_to_f32(__ldg(h_norm + (uint64_t)(t0 + pos) * hc_stride + row));
            my_acc = fmaf(mw, hn, my_acc);
        }
    }
    if (lane % group == 0 && pos < t_cnt) {
        out[(uint64_t)(t0 + pos) * hidden_dim + d] = f32_to_bf16(my_acc * (1.0f / (float)hc_count));
    }
}

/// Fused HC mix-up and sigmoid reduction across four streams.
/// The 128-thread blocks here and in the shared down projection target
/// full warp occupancy for these short dot products on Blackwell.
/// Launch: grid=(2048 / 4 = 512, (T + 7) / 8, 1), block=(128, 1, 1) (4 warps/block, 1 warp = 1 hidden coord d).
extern "C" __global__ void __launch_bounds__(128, 12) hc_mix_up_reduce_bf16(
    const uint16_t* __restrict__ w_up,       // [8192, 256] BF16
    const uint16_t* __restrict__ low,        // [T, 256] BF16
    const uint16_t* __restrict__ h_norm,     // [T, 8192] BF16
    uint16_t* __restrict__ out,              // [T, 2048] BF16
    uint32_t hidden_dim, uint32_t hc_count, uint32_t t_total,
    const uint32_t* __restrict__ packed
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t d = blockIdx.x * 4 + warp;
    uint32_t t0 = blockIdx.y * 8u;
    uint32_t t_cnt = (t0 + 8u <= t_total) ? 8u : (t_total - t0);

    const uint4* low_u4 = reinterpret_cast<const uint4*>(low) + (uint64_t)t0 * 32;
    if (d >= hidden_dim) return;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_up);

    if (t_cnt == 1u) {
        hc_mix_up_t_impl<1>(w_u4, low_u4, h_norm, out, d, hidden_dim, hc_count, t0, 1u, packed);
    } else if (t_cnt == 8u) {
        hc_mix_up_t_impl<8>(w_u4, low_u4, h_norm, out, d, hidden_dim, hc_count, t0, 8u, packed);
    } else if (t_cnt == 4u) {
        hc_mix_up_t_impl<4>(w_u4, low_u4, h_norm, out, d, hidden_dim, hc_count, t0, 4u, packed);
    } else if (t_cnt == 2u) {
        hc_mix_up_t_impl<2>(w_u4, low_u4, h_norm, out, d, hidden_dim, hc_count, t0, 2u, packed);
    } else {
        hc_mix_up_t_impl<8>(w_u4, low_u4, h_norm, out, d, hidden_dim, hc_count, t0, t_cnt, packed);
    }
}

template <int T_STATIC>
__device__ __forceinline__ void moe_preproj_t_impl(
    const uint4* __restrict__ w_u4,
    const uint4* __restrict__ x_u4,
    uint4 sm_x[8][64],
    float sm_s[8][4],
    float* __restrict__ router_logits,
    uint16_t* __restrict__ shared_inter,
    float* __restrict__ shared_gate_logit,
    uint32_t k_u4, uint32_t bid, uint32_t t0, uint32_t t_cnt,
    const uint32_t* __restrict__ packed
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;

    const uint8_t* bases = packed ? reinterpret_cast<const uint8_t*>(packed + 1281u * 8u * 96u) : nullptr;
    if (bid < 128u) {
        uint32_t r = bid * 2u + warp;
        const uint4* wr = w_u4 + (uint64_t)r * k_u4;
        float acc[T_STATIC];
        #pragma unroll
        for (int ti = 0; ti < T_STATIC; ++ti) acc[ti] = 0.0f;

        if (packed) {
            #pragma unroll 2
            for (uint32_t i = 0; i < 8u; ++i) {
                uint4 w = load_bf16_tile(w_u4, packed, bases, r * 8u + i, lane);
                #pragma unroll
                for (int ti = 0; ti < T_STATIC; ++ti) {
                    if (ti < (int)t_cnt) {
                        uint4 x = __ldg(x_u4 + ti * 256u + i * 32u + lane);
                        acc[ti] = fma_bf16x8(w, x, acc[ti]);
                    }
                }
            }
        } else for (uint32_t k0 = 0; k0 < k_u4; k0 += 64u) {
            uint32_t total = t_cnt * 64u;
            for (uint32_t i = tid; i < total; i += 64u) {
                uint32_t ti = i >> 6;
                uint32_t kk = i & 63u;
                sm_x[ti][kk] = __ldg(x_u4 + (uint64_t)ti * k_u4 + k0 + kk);
            }
            __syncthreads();
            uint4 w0 = __ldg(wr + k0 + lane);
            uint4 w1 = __ldg(wr + k0 + lane + 32u);
            #pragma unroll
            for (int ti = 0; ti < T_STATIC; ++ti) {
                if (ti < (int)t_cnt) {
                    acc[ti] = fma_bf16x8(w0, sm_x[ti][lane], acc[ti]);
                    acc[ti] = fma_bf16x8(w1, sm_x[ti][lane + 32u], acc[ti]);
                }
            }
            __syncthreads();
        }
        constexpr uint32_t group = 32 / T_STATIC;
        uint32_t ti = lane / group;
        float sum = warp_sum_rows(acc, lane);
        if (lane % group == 0 && ti < t_cnt) router_logits[(uint64_t)(t0 + ti) * 256 + r] = sum;
    } else if (bid < 384u) {
        uint32_t ch = (bid - 128u) * 2u + warp;
        const uint4* wg = w_u4 + (uint64_t)(256u + ch) * k_u4;
        const uint4* wu = w_u4 + (uint64_t)(768u + ch) * k_u4;
        float ga[T_STATIC];
        float ua[T_STATIC];
        #pragma unroll
        for (int ti = 0; ti < T_STATIC; ++ti) { ga[ti] = 0.0f; ua[ti] = 0.0f; }

        if (packed) {
            #pragma unroll 2
            for (uint32_t i = 0; i < 8u; ++i) {
                uint4 g = load_bf16_tile(w_u4, packed, bases, (256u + ch) * 8u + i, lane);
                uint4 u = load_bf16_tile(w_u4, packed, bases, (768u + ch) * 8u + i, lane);
                #pragma unroll
                for (int ti = 0; ti < T_STATIC; ++ti) {
                    if (ti < (int)t_cnt) {
                        uint4 x = __ldg(x_u4 + ti * 256u + i * 32u + lane);
                        ga[ti] = fma_bf16x8(g, x, ga[ti]);
                        ua[ti] = fma_bf16x8(u, x, ua[ti]);
                    }
                }
            }
        } else for (uint32_t k0 = 0; k0 < k_u4; k0 += 64u) {
            uint32_t total = t_cnt * 64u;
            for (uint32_t i = tid; i < total; i += 64u) {
                uint32_t ti = i >> 6;
                uint32_t kk = i & 63u;
                sm_x[ti][kk] = __ldg(x_u4 + (uint64_t)ti * k_u4 + k0 + kk);
            }
            __syncthreads();
            uint4 wg0 = __ldg(wg + k0 + lane);
            uint4 wg1 = __ldg(wg + k0 + lane + 32u);
            uint4 wu0 = __ldg(wu + k0 + lane);
            uint4 wu1 = __ldg(wu + k0 + lane + 32u);
            #pragma unroll
            for (int ti = 0; ti < T_STATIC; ++ti) {
                if (ti < (int)t_cnt) {
                    uint4 x0 = sm_x[ti][lane];
                    uint4 x1 = sm_x[ti][lane + 32u];
                    ga[ti] = fma_bf16x8(wg0, x0, ga[ti]);
                    ga[ti] = fma_bf16x8(wg1, x1, ga[ti]);
                    ua[ti] = fma_bf16x8(wu0, x0, ua[ti]);
                    ua[ti] = fma_bf16x8(wu1, x1, ua[ti]);
                }
            }
            __syncthreads();
        }
        constexpr uint32_t group = 32 / T_STATIC;
        uint32_t ti = lane / group;
        float gs = warp_sum_rows(ga, lane);
        float us = warp_sum_rows(ua, lane);
        if (lane % group == 0 && ti < t_cnt) {
            float gb = bf16_to_f32(f32_to_bf16(gs));
            float ub = bf16_to_f32(f32_to_bf16(us));
            shared_inter[(uint64_t)(t0 + ti) * 512 + ch] = f32_to_bf16(siluf_fast(gb) * ub);
        }
    } else {
        const uint4* ws = w_u4 + (uint64_t)1280u * k_u4;
        float acc[T_STATIC];
        #pragma unroll
        for (int ti = 0; ti < T_STATIC; ++ti) acc[ti] = 0.0f;
        for (uint32_t idx = tid; idx < k_u4; idx += 64u) {
            uint4 wv = packed ? load_bf16_tile(w_u4, packed, bases, 1280u * 8u + (idx >> 5), lane) : __ldg(ws + idx);
            #pragma unroll
            for (int ti = 0; ti < T_STATIC; ++ti) {
                if (ti < (int)t_cnt) {
                    uint4 xv = __ldg(x_u4 + (uint64_t)ti * k_u4 + idx);
                    acc[ti] = fma_bf16x8(wv, xv, acc[ti]);
                }
            }
        }
        #pragma unroll
        for (int ti = 0; ti < T_STATIC; ++ti) {
            if (ti < (int)t_cnt) {
                float wsum = warp_reduce_sum(acc[ti]);
                if (lane == 0) sm_s[ti][warp] = wsum;
            }
        }
        __syncthreads();
        if (tid < t_cnt) {
            shared_gate_logit[t0 + tid] = sm_s[tid][0] + sm_s[tid][1];
        }
    }
}

/// Fused MoE pre-projection, two warps per block, 385 blocks per token tile.
extern "C" __global__ void moe_preproj_fused_bf16(
    const uint16_t* __restrict__ w_pre,        // [1281, 2048] BF16
    const uint16_t* __restrict__ x,            // [T, 2048] BF16
    float* __restrict__ router_logits,         // [T, 256] F32
    uint16_t* __restrict__ shared_inter,       // [T, 512] BF16
    float* __restrict__ shared_gate_logit,     // [T] F32
    uint32_t k_dim, uint32_t t_total,
    const uint32_t* __restrict__ packed
) {
    uint32_t bid = blockIdx.x;
    uint32_t t0 = blockIdx.y * 8u;
    uint32_t t_cnt = (t0 + 8u <= t_total) ? 8u : (t_total - t0);
    uint32_t k_u4 = k_dim >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_pre);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + (uint64_t)t0 * k_u4;
    __shared__ uint4 sm_x[8][64];
    __shared__ float sm_s[8][4];

    if (t_cnt == 1u) {
        moe_preproj_t_impl<1>(w_u4, x_u4, sm_x, sm_s, router_logits, shared_inter, shared_gate_logit, k_u4, bid, t0, 1u, packed);
    } else if (t_cnt == 8u) {
        moe_preproj_t_impl<8>(w_u4, x_u4, sm_x, sm_s, router_logits, shared_inter, shared_gate_logit, k_u4, bid, t0, 8u, packed);
    } else if (t_cnt == 4u) {
        moe_preproj_t_impl<4>(w_u4, x_u4, sm_x, sm_s, router_logits, shared_inter, shared_gate_logit, k_u4, bid, t0, 4u, packed);
    } else if (t_cnt == 2u) {
        moe_preproj_t_impl<2>(w_u4, x_u4, sm_x, sm_s, router_logits, shared_inter, shared_gate_logit, k_u4, bid, t0, 2u, packed);
    } else {
        moe_preproj_t_impl<8>(w_u4, x_u4, sm_x, sm_s, router_logits, shared_inter, shared_gate_logit, k_u4, bid, t0, t_cnt, packed);
    }
}

/// High-BW Multi-T Shared-Down Projection [2048, 512]: 4 warps/block -> 512 blocks (3.01 blocks/SM!).
/// Launch: grid=(2048 / 4 = 512, (T + 7) / 8, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 12) shared_down_fast_bf16(
    const uint16_t* __restrict__ w_down,   // [2048, 512] BF16
    const uint16_t* __restrict__ x_inter,  // [T, 512] BF16
    uint16_t* __restrict__ out,            // [T, 2048] BF16
    uint32_t hidden_dim, uint32_t t_total,
    const uint32_t* __restrict__ packed
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t t0 = blockIdx.y * 8u;
    uint32_t t_cnt = (t0 + 8u <= t_total) ? 8u : (t_total - t0);

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_inter) + (uint64_t)t0 * 64;
    if (row >= hidden_dim) return;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_down) + (uint64_t)row * 64;
    const uint8_t* bases = packed ? reinterpret_cast<const uint8_t*>(packed + 2048u * 2u * 96u) : nullptr;
    const uint4* raw = reinterpret_cast<const uint4*>(w_down);
    uint4 wv0 = packed ? load_bf16_tile(raw, packed, bases, row * 2u, lane) : __ldg(w_u4 + lane);
    uint4 wv1 = packed ? load_bf16_tile(raw, packed, bases, row * 2u + 1u, lane) : __ldg(w_u4 + lane + 32u);

    float sums[8] = {};
    #pragma unroll
    for (uint32_t ti = 0; ti < 8u; ++ti) {
        if (ti < t_cnt) {
            sums[ti] = fma_bf16x8(wv0, __ldg(x_u4 + ti * 64u + lane), 0.0f);
            sums[ti] = fma_bf16x8(wv1, __ldg(x_u4 + ti * 64u + lane + 32u), sums[ti]);
        }
    }
    float sum = warp_sum_rows(sums, lane);
    uint32_t ti = lane / 4;
    if (lane % 4 == 0 && ti < t_cnt) out[(uint64_t)(t0 + ti) * hidden_dim + row] = f32_to_bf16(sum);
}

/// Strided Causal Conv1D + SiLU (supports fused QKVZ input stride directly with ZERO copy!).
/// Launch: grid=((C + 255) / 256, 1, 1), block=(256, 1, 1).
extern "C" __global__ void causal_conv1d_silu_strided_bf16(
    const uint16_t* __restrict__ x,          // [T, in_stride]
    uint16_t* __restrict__ conv_state,       // [state_len, C]
    uint16_t* __restrict__ conv_snaps,       // [T, state_len, C] or nullptr
    const uint16_t* __restrict__ weight,     // [C, kernel_size]
    uint16_t* __restrict__ out,              // [T, C]
    uint32_t c_dim, uint32_t in_stride, uint32_t t_len,
    uint32_t kernel_size, uint32_t dilation
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c_dim) return;
    if (kernel_size == 4u && dilation == 1u) {
        float w0 = bf16_to_f32(weight[(uint64_t)ch * 4u + 0u]);
        float w1 = bf16_to_f32(weight[(uint64_t)ch * 4u + 1u]);
        float w2 = bf16_to_f32(weight[(uint64_t)ch * 4u + 2u]);
        float w3 = bf16_to_f32(weight[(uint64_t)ch * 4u + 3u]);
        float h0 = bf16_to_f32(conv_state[0ULL * c_dim + ch]);
        float h1 = bf16_to_f32(conv_state[1ULL * c_dim + ch]);
        float h2 = bf16_to_f32(conv_state[2ULL * c_dim + ch]);
        for (uint32_t t = 0; t < t_len; ++t) {
            float cur = bf16_to_f32(x[(uint64_t)t * in_stride + ch]);
            float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
            out[(uint64_t)t * c_dim + ch] = f32_to_bf16(siluf_fast(acc));
            h0 = h1; h1 = h2; h2 = cur;
            if (conv_snaps != nullptr) {
                uint64_t sbase = (uint64_t)t * 3ULL * c_dim;
                conv_snaps[sbase + 0ULL * c_dim + ch] = f32_to_bf16(h0);
                conv_snaps[sbase + 1ULL * c_dim + ch] = f32_to_bf16(h1);
                conv_snaps[sbase + 2ULL * c_dim + ch] = f32_to_bf16(h2);
            }
        }
        if (conv_snaps == nullptr) {
            conv_state[0ULL * c_dim + ch] = f32_to_bf16(h0);
            conv_state[1ULL * c_dim + ch] = f32_to_bf16(h1);
            conv_state[2ULL * c_dim + ch] = f32_to_bf16(h2);
        }
        return;
    }
    uint32_t state_len = (kernel_size - 1) * dilation;

    float w[4];
    for (uint32_t k = 0; k < kernel_size; ++k) {
        w[k] = bf16_to_f32(weight[(uint64_t)ch * kernel_size + k]);
    }
    float hist[12];
    for (uint32_t s = 0; s < state_len; ++s) {
        hist[s] = bf16_to_f32(conv_state[(uint64_t)s * c_dim + ch]);
    }

    for (uint32_t t = 0; t < t_len; ++t) {
        float cur = bf16_to_f32(x[(uint64_t)t * in_stride + ch]);
        float acc = w[kernel_size - 1] * cur;
        for (uint32_t tap = 1; tap < kernel_size; ++tap) {
            acc = fmaf(w[kernel_size - 1 - tap], hist[state_len - tap * dilation], acc);
        }
        out[(uint64_t)t * c_dim + ch] = f32_to_bf16(siluf_fast(acc));

        if (state_len > 0) {
            for (uint32_t sh = 0; sh + 1 < state_len; ++sh) hist[sh] = hist[sh + 1];
            hist[state_len - 1] = cur;
            if (conv_snaps != nullptr) {
                uint64_t sbase = (uint64_t)t * state_len * c_dim;
                for (uint32_t s2 = 0; s2 < state_len; ++s2) {
                    conv_snaps[sbase + (uint64_t)s2 * c_dim + ch] = f32_to_bf16(hist[s2]);
                }
            }
        }
    }

    if (conv_snaps == nullptr) {
        for (uint32_t s2 = 0; s2 < state_len; ++s2) {
            conv_state[(uint64_t)s2 * c_dim + ch] = f32_to_bf16(hist[s2]);
        }
    }
}

/// 4x SM-Parallel Gated DeltaNet Stage 1 (128 blocks across 170 SMs! Zero register spills!).
/// Launch: grid=(32, 4, 1), block=(32, 1, 1).
/// Reads strided AB ([T, 64]: a=0..31, b=32..63) and writes unnormalized o_raw [T, 32, 128] F32.
extern "C" __global__ void gated_deltanet_split4_stage1(
    const uint16_t* __restrict__ qkv,      // [T, 8192]
    const float* __restrict__ ab,          // [T, 64] (a at +0, b at +32)
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    float* __restrict__ state,             // [32, 128, 128]
    float* __restrict__ state_snaps,       // [T, 32, 128, 128] or nullptr
    float* __restrict__ o_raw,             // [T, 32, 128] F32
    uint32_t t_len
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y; // 0..3
    uint32_t lane = threadIdx.x;  // 0..31
    uint32_t h_k = h_v >> 1;
    uint32_t j = j_tile * 32 + lane;

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);
    const float q_scale = 0.08838834764831845f;

    float* s_base = state + (uint64_t)h_v * 128 * 128 + j;
    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_col[i] = s_base[i * 128];
    }

    __shared__ float sq[128];
    __shared__ float sk[128];

    for (uint32_t t = 0; t < t_len; ++t) {
        uint64_t qkv_base = (uint64_t)t * 8192;
        float q_sq_p = 0.0f, k_sq_p = 0.0f;
        float qr[4], kr[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t idx = lane + c * 32;
            qr[c] = bf16_to_f32(__ldg(qkv + qkv_base + h_k * 128 + idx));
            kr[c] = bf16_to_f32(__ldg(qkv + qkv_base + 2048 + h_k * 128 + idx));
            q_sq_p = fmaf(qr[c], qr[c], q_sq_p);
            k_sq_p = fmaf(kr[c], kr[c], k_sq_p);
        }
        float q_inv = rsqrtf(warp_reduce_sum(q_sq_p) + 1e-6f) * q_scale;
        float k_inv = rsqrtf(warp_reduce_sum(k_sq_p) + 1e-6f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t idx = lane + c * 32;
            sq[idx] = qr[c] * q_inv;
            sk[idx] = kr[c] * k_inv;
        }
        __syncwarp();

        float v_t = bf16_to_f32(__ldg(qkv + qkv_base + 4096 + h_v * 128 + j));
        float a_t = ab[(uint64_t)t * 64 + h_v];
        float b_t = ab[(uint64_t)t * 64 + 32 + h_v];
        float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
        float beta_t = sigmoidf_fast(b_t);

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float sr = s_col[r] * decay_t;
            s_col[r] = sr;
            kv_mem = fmaf(sr, sk[r], kv_mem);
        }

        float delta = (v_t - kv_mem) * beta_t;
        float o_val = 0.0f;
        if (state_snaps != nullptr) {
            float* snap_base = state_snaps + (uint64_t)(t * 32 + h_v) * 128 * 128 + j;
            #pragma unroll 8
            for (int r = 0; r < 128; ++r) {
                float sr = fmaf(sk[r], delta, s_col[r]);
                s_col[r] = sr;
                snap_base[r * 128] = sr;
                o_val = fmaf(sr, sq[r], o_val);
            }
        } else {
            #pragma unroll 8
            for (int r = 0; r < 128; ++r) {
                float sr = fmaf(sk[r], delta, s_col[r]);
                s_col[r] = sr;
                o_val = fmaf(sr, sq[r], o_val);
            }
        }
        o_raw[(uint64_t)(t * 32 + h_v) * 128 + j] = o_val;
    }

    if (state_snaps == nullptr) {
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            s_base[i * 128] = s_col[i];
        }
    }
}

/// Gated DeltaNet Stage 2: 1-centered RMSNorm + sigmoid(z) gate (supports strided QKVZ z_stride!).
/// Launch: grid=(32, T, 1), block=(128, 1, 1).
extern "C" __global__ void gdn_gated_rmsnorm_strided(
    const float* __restrict__ o_raw,       // [T, 32, 128] F32
    const uint16_t* __restrict__ z_base,   // [T, z_stride] BF16 (z starts at z_offset)
    const uint16_t* __restrict__ norm_w,   // [128] BF16 (1-centered)
    uint16_t* __restrict__ out,            // [T, 4096] BF16
    uint32_t z_stride, uint32_t z_offset, float eps
) {
    uint32_t h_v = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t j = threadIdx.x;
    uint32_t lane = j & 31;
    uint32_t warp = j >> 5;

    float ov = o_raw[(uint64_t)(t * 32 + h_v) * 128 + j];
    __shared__ float sw[4];
    float ws = warp_reduce_sum(ov * ov);
    if (lane == 0) sw[warp] = ws;
    __syncthreads();
    float o_inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    float normed_bf = bf16_to_f32(f32_to_bf16(ov * o_inv));
    float nw = bf16_to_f32(norm_w[j]);
    float zt = bf16_to_f32(z_base[(uint64_t)t * z_stride + z_offset + h_v * 128 + j]);
    out[(uint64_t)t * 4096 + h_v * 128 + j] = f32_to_bf16(normed_bf * nw * sigmoidf_fast(zt));
}

/// Strided + Device-Pos-Ptr QSA Prep Q/Gate + Partial RoPE(64) (CUDA-Graph safe!).
/// Reads from fused qkv_idx [T, in_stride] at offset 0.
/// Launch: grid=(16, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_q_gate_rope_v2(
    const uint16_t* __restrict__ qg_in,    // [T, in_stride]
    const uint16_t* __restrict__ q_norm_w, // [256]
    uint16_t* __restrict__ q_out,          // [T, 16, 256]
    uint16_t* __restrict__ gate_out,       // [T, 16, 256]
    const uint32_t* __restrict__ pos_ptr,  // nullable: if non-null, start_pos = *pos_ptr
    uint32_t start_pos_imm, uint32_t in_stride, float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;

    uint64_t in_base = (uint64_t)t * in_stride + (uint64_t)h * 512;
    uint64_t out_base = (uint64_t)(t * 16 + h) * 256;
    gate_out[out_base + d] = qg_in[in_base + 256 + d];

    float qv = bf16_to_f32(qg_in[in_base + d]);
    __shared__ float sm_q[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(qv * qv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(q_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(qv * sm_w[0] * ww));
    sm_q[d] = normed;
    __syncthreads();

    float fq = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(start_pos + t, d, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c - sm_q[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(start_pos + t, d - 32, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c + sm_q[d - 32] * s;
    }
    q_out[out_base + d] = f32_to_bf16(fq);
}

/// Strided + Device-Pos-Ptr QSA K/V Prep + Partial RoPE(64) + KV Cache Store (CUDA-Graph safe!).
/// Reads K at k_offset (8192) and V at v_offset (8704) inside [T, in_stride].
/// Launch: grid=(2, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_kv_rope_store_v2(
    const uint16_t* __restrict__ qkv_in,
    const uint16_t* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t start_pos_imm, uint32_t in_stride, uint32_t k_offset, uint32_t v_offset,
    float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;

    uint64_t row_base = (uint64_t)t * in_stride;
    uint64_t k_base = row_base + k_offset + (uint64_t)h * 256;
    uint64_t v_base = row_base + v_offset + (uint64_t)h * 256;
    uint32_t pos = start_pos + t;
    uint64_t cache_base = (uint64_t)(pos * 2 + h) * 256;
    v_cache[cache_base + d] = qkv_in[v_base + d];

    float kv = bf16_to_f32(qkv_in[k_base + d]);
    __shared__ float sm_k[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(kv * kv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(k_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(kv * sm_w[0] * ww));
    sm_k[d] = normed;
    __syncthreads();

    float fk = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c - sm_k[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c + sm_k[d - 32] * s;
    }
    k_cache[cache_base + d] = f32_to_bf16(fk);
}

/// Strided + Device-Pos-Ptr QSA Indexer Prep (CUDA-Graph safe!).
/// Launch: grid=(1, 1, 1), block=(128, 1, 1).
extern "C" __global__ void qsa_indexer_prep_v2(
    const uint16_t* __restrict__ qkv_in,   // [T, in_stride], idx_qk at idx_offset (9216)
    const uint16_t* __restrict__ q_ln_w,
    const uint16_t* __restrict__ k_ln_w,
    float* __restrict__ tail_k,
    float* __restrict__ tail_snaps,
    uint16_t* __restrict__ k_comp_cache,
    uint16_t* __restrict__ q_idx_out,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t start_pos_imm, uint32_t in_stride, uint32_t idx_offset,
    uint32_t t_len, float rope_theta, float eps
) {
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;

    float qw = 1.0f + bf16_to_f32(q_ln_w[d]);
    float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    float tbuf[4];
    for (int s = 0; s < 4; ++s) tbuf[s] = tail_k[s * 128 + d];

    __shared__ float sm_x[128];
    __shared__ float sm_w[4];

    for (uint32_t t = 0; t < t_len; ++t) {
        uint32_t pos = start_pos + t;
        uint64_t rbase = (uint64_t)t * in_stride + idx_offset;

        for (uint32_t h = 0; h < 4; ++h) {
            float qv = bf16_to_f32(qkv_in[rbase + h * 128 + d]);
            float ws = warp_reduce_sum(qv * qv);
            if (lane == 0) sm_w[warp] = ws;
            __syncthreads();
            float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
            float normed = bf16_to_f32(f32_to_bf16(qv * inv * qw));
            sm_x[d] = normed;
            __syncthreads();

            float fq = normed;
            if (d < 32) {
                float c, s;
                rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
                fq = sm_x[d] * c - sm_x[d + 32] * s;
            } else if (d < 64) {
                float c, s;
                rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
                fq = sm_x[d] * c + sm_x[d - 32] * s;
            }
            q_idx_out[(uint64_t)(t * 4 + h) * 128 + d] = f32_to_bf16(fq);
            __syncthreads();
        }

        uint32_t slot = pos & 3u;
        tbuf[slot] = bf16_to_f32(qkv_in[rbase + 512 + d]);
        if (tail_snaps != nullptr) {
            uint64_t sb = (uint64_t)t * 512;
            for (int s = 0; s < 4; ++s) tail_snaps[sb + s * 128 + d] = tbuf[s];
        }

        if (slot == 3u) {
            float mean_k = 0.25f * (tbuf[0] + tbuf[1] + tbuf[2] + tbuf[3]);
            float kb = bf16_to_f32(f32_to_bf16(mean_k));
            float ws = warp_reduce_sum(kb * kb);
            if (lane == 0) sm_w[warp] = ws;
            __syncthreads();
            float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
            float normed = bf16_to_f32(f32_to_bf16(kb * inv * kw));
            sm_x[d] = normed;
            __syncthreads();

            float fk = normed;
            uint32_t grp_start = pos - 3;
            if (d < 32) {
                float c, s;
                rope_cos_sin(grp_start, d, 64.0f, rope_theta, c, s);
                fk = sm_x[d] * c - sm_x[d + 32] * s;
            } else if (d < 64) {
                float c, s;
                rope_cos_sin(grp_start, d - 32, 64.0f, rope_theta, c, s);
                fk = sm_x[d] * c + sm_x[d - 32] * s;
            }
            k_comp_cache[(uint64_t)(pos >> 2) * 128 + d] = f32_to_bf16(fk);
            __syncthreads();
        }
    }

    if (tail_snaps == nullptr) {
        for (int s = 0; s < 4; ++s) tail_k[s * 128 + d] = tbuf[s];
    }
}

/// Parallel QSA Indexer Prefill Stage 1: processes all T tokens and complete 4-token K groups in parallel!
/// Bit-exact match with `qsa_indexer_prep_v2` for `tail_snaps == nullptr` and `t_len >= 4`.
/// Launch: grid=(t_len, 1, 1), block=(128, 1, 1).
extern "C" __global__ void qsa_indexer_prep_prefill_main(
    const uint16_t* __restrict__ qkv_in,   // [T, in_stride], idx_qk at idx_offset (9216)
    const uint16_t* __restrict__ q_ln_w,
    const uint16_t* __restrict__ k_ln_w,
    const float* __restrict__ tail_k,      // [4, 128] read-only here!
    uint16_t* __restrict__ k_comp_cache,
    uint16_t* __restrict__ q_idx_out,
    uint32_t start_pos, uint32_t in_stride, uint32_t idx_offset,
    float rope_theta, float eps
) {
    uint32_t t = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t pos = start_pos + t;

    float qw = 1.0f + bf16_to_f32(q_ln_w[d]);
    __shared__ float sm_x[128];
    __shared__ float sm_w[4];
    uint64_t rbase = (uint64_t)t * in_stride + idx_offset;

    for (uint32_t h = 0; h < 4; ++h) {
        float qv = bf16_to_f32(qkv_in[rbase + h * 128 + d]);
        float ws = warp_reduce_sum(qv * qv);
        if (lane == 0) sm_w[warp] = ws;
        __syncthreads();
        float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
        float normed = bf16_to_f32(f32_to_bf16(qv * inv * qw));
        sm_x[d] = normed;
        __syncthreads();

        float fq = normed;
        if (d < 32) {
            float c, s;
            rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
            fq = sm_x[d] * c - sm_x[d + 32] * s;
        } else if (d < 64) {
            float c, s;
            rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
            fq = sm_x[d] * c + sm_x[d - 32] * s;
        }
        q_idx_out[(uint64_t)(t * 4 + h) * 128 + d] = f32_to_bf16(fq);
        __syncthreads();
    }

    if ((pos & 3u) == 3u) {
        uint32_t grp_start = pos - 3u;
        float tk[4];
        #pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
            uint32_t tp = grp_start + s;
            if (tp < start_pos) {
                tk[s] = tail_k[s * 128 + d];
            } else {
                uint32_t dt = tp - start_pos;
                tk[s] = bf16_to_f32(qkv_in[(uint64_t)dt * in_stride + idx_offset + 512 + d]);
            }
        }
        float mean_k = 0.25f * (tk[0] + tk[1] + tk[2] + tk[3]);
        float kb = bf16_to_f32(f32_to_bf16(mean_k));
        float ws = warp_reduce_sum(kb * kb);
        if (lane == 0) sm_w[warp] = ws;
        __syncthreads();
        float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
        float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
        float normed = bf16_to_f32(f32_to_bf16(kb * inv * kw));
        sm_x[d] = normed;
        __syncthreads();

        float fk = normed;
        if (d < 32) {
            float c, s;
            rope_cos_sin(grp_start, d, 64.0f, rope_theta, c, s);
            fk = sm_x[d] * c - sm_x[d + 32] * s;
        } else if (d < 64) {
            float c, s;
            rope_cos_sin(grp_start, d - 32, 64.0f, rope_theta, c, s);
            fk = sm_x[d] * c + sm_x[d - 32] * s;
        }
        k_comp_cache[(uint64_t)(pos >> 2) * 128 + d] = f32_to_bf16(fk);
    }
}

/// Parallel QSA Indexer Prefill Stage 2: writes final 4-slot tail_k after `t_len >= 4` tokens.
/// Launch: grid=(1, 1, 1), block=(128, 1, 1).
extern "C" __global__ void qsa_indexer_prep_prefill_tail(
    const uint16_t* __restrict__ qkv_in,
    float* __restrict__ tail_k,
    uint32_t start_pos, uint32_t in_stride, uint32_t idx_offset, uint32_t t_len
) {
    uint32_t d = threadIdx.x;
    uint32_t last_pos = start_pos + t_len - 1u;
    uint32_t rem = last_pos & 3u;
    #pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        uint32_t back = (s <= rem) ? (rem - s) : (rem + 4u - s);
        uint32_t dt = (t_len - 1u) - back;
        tail_k[s * 128u + d] = bf16_to_f32(qkv_in[(uint64_t)dt * in_stride + idx_offset + 512u + d]);
    }
}

// Compute eight independent QK scores between barriers. Each warp sums a
// different dimension slice, then eight lanes per warp reconstruct the scores
// in the original order. Softmax and the V accumulation stay in token order.
template <int DIM, bool SPARSE = false>
__device__ __forceinline__ void attend_kv_tiles(
    float q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ values,
    uint32_t kv_head, uint32_t count, const int32_t* __restrict__ groups,
    float& maximum, float& denom, float& acc
) {
    constexpr uint32_t WARPS = DIM / 32, TILE = 32; // one score per lane
    __shared__ float partial[TILE][WARPS + 1];
    uint32_t d = threadIdx.x, lane = d & 31u, warp = d >> 5;
    for (uint32_t base = 0; base < count; base += TILE) {
        float v[TILE];
        float k[TILE];
        uint32_t valid = min(TILE, count - base);
        // Groups have four tokens each. A missing group is ignored by the
        // same rule as in the scalar kernel, including in the final tile.
        int32_t g[TILE / 4];
        #pragma unroll
        for (int i = 0; i < TILE / 4; ++i) {
            g[i] = SPARSE && valid > 4u * i ? groups[(base >> 2) + i] : 0;
        }
        #pragma unroll
        for (uint32_t j = 0; j < TILE; ++j) {
            int32_t group = g[j >> 2];
            uint32_t s = SPARSE ? ((uint32_t)group * 4u + (j & 3u)) : (base + j);
            uint32_t off = (s * 2u + kv_head) * DIM + d;
            bool active = j < valid && group >= 0;
            k[j] = active ? bf16_to_f32(__ldg(keys + off)) : 0.0f;
            v[j] = active ? bf16_to_f32(__ldg(values + off)) : 0.0f;
        }
        #pragma unroll
        for (uint32_t j = 0; j < TILE; ++j) k[j] *= q;
        float sum = warp_sum_rows(k, lane);
        partial[lane][warp] = sum;
        __syncthreads();
        float score = 0.0f;
        if (lane < TILE) {
            score = partial[lane][0];
            #pragma unroll
            for (uint32_t w = 1; w < WARPS; ++w) score += partial[lane][w];
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0; j < TILE; ++j) {
            if (j < valid && (g[j >> 2]) >= 0) {
                float s = __shfl_sync(0xffffffffu, score, j);
                float next = fmaxf(maximum, s);
                float alpha = __expf(maximum - next);
                float p = __expf(s - next);
                denom = fmaf(denom, alpha, p);
                acc = fmaf(acc, alpha, p * v[j]);
                maximum = next;
            }
        }
    }
}

/// Device-Pos-Ptr QSA Attention (CUDA-Graph safe dense path + sparse path!).
/// Launch: grid=(16, T, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_attention_gated_v2(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ topk_groups,
    uint16_t* __restrict__ out,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t start_pos_imm, uint32_t group_budget, uint32_t use_sparse
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t kv_h = h >> 3;
    uint32_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;

    uint64_t q_base = (uint64_t)(t * 16 + h) * 256;
    float q_val = bf16_to_f32(q[q_base + d]) * 0.0625f;

    uint32_t pos = start_pos + t;
    uint32_t complete_groups = (pos + 1) >> 2;
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1) - tail_start;

    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
    if (!use_sparse || complete_groups <= group_budget) {
        attend_kv_tiles<256>(q_val, k_cache, v_cache, kv_h, pos + 1u, nullptr, m_i, l_i, acc);
    } else {
        const int32_t* groups = topk_groups + (uint64_t)t * group_budget;
        attend_kv_tiles<256, true>(q_val, k_cache, v_cache, kv_h, 4u * group_budget, groups, m_i, l_i, acc);
        uint64_t off = (uint64_t)tail_start * 512u;
        attend_kv_tiles<256>(q_val, k_cache + off, v_cache + off, kv_h, tail_len, nullptr, m_i, l_i, acc);
    }

    float attn_v = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float attn_bf = bf16_to_f32(f32_to_bf16(attn_v));
    float g_val = bf16_to_f32(gate[q_base + d]);
    out[q_base + d] = f32_to_bf16(attn_bf * sigmoidf_fast(g_val));
}

// ---- Blackwell BF16 Tensor Core MMA Helper & QSA FlashAttention Prefill Kernels ----

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ float warp_group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

__device__ __forceinline__ float warp_group8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

/// QSA Dense FlashAttention Prefill using Blackwell BF16 Tensor Cores (GQA 8:1, D=256, Bc=32, zero-conflict V^T).
/// 4 warps = 4 consecutive tokens x 8 GQA heads = 32 query rows sharing each 32-key KV tile!
/// Launch: grid=(2, (T + 3) / 4, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) qsa_attention_prefill_dense_tc(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ out,
    uint32_t start_pos, uint32_t t_len
) {
    uint32_t kv_h = blockIdx.x;
    uint32_t t0 = blockIdx.y * 4u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;      // 0..7
    uint32_t tig = lane & 3u;      // 0..3
    uint32_t t = t0 + warp;
    bool active_t = (t < t_len);
    uint32_t pos = start_pos + t;

    uint32_t t_last = min(t0 + 4u, t_len) - 1u;
    uint32_t kv_end = start_pos + t_last + 1u;

    __shared__ uint16_t sm_q[4][8][264];
    __shared__ union {
        uint16_t k[32][264];
        uint16_t vt[256][34]; // stride 34 uint16 = 17 banks (odd) -> low write conflict, fast LDS.32!
    } sm_kv;
    __shared__ uint16_t sm_p[4][8][32];

    if (active_t) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(q + (uint64_t)(t * 16u + kv_h * 8u) * 256u);
        #pragma unroll
        for (uint32_t h = 0; h < 8u; ++h) {
            reinterpret_cast<uint4*>(sm_q[warp][h])[lane] = __ldg(q_u4 + h * 32u + lane);
        }
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    uint32_t h0 = tig * 2u;
    uint32_t h1 = h0 + 1u;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    for (uint32_t k_base = 0; k_base < kv_end; k_base += 32u) {
        #pragma unroll
        for (uint32_t r = warp; r < 32u; r += 4u) {
            uint32_t s = k_base + r;
            uint4 kv = (s < kv_end) ? __ldg(k_u4 + ((uint64_t)s * 2u + kv_h) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm_kv.k[r])[lane] = kv;
        }
        __syncthreads();

        bool run_tile = active_t && (k_base <= pos);
        if (run_tile) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            #pragma unroll 4
            for (uint32_t kk = 0; kk < 256u; kk += 16u) {
                uint32_t k_off = kk + tig * 2u;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[warp][gid][k_off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[warp][gid][k_off + 8u]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid][k_off]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 8u][k_off]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid][k_off + 8u]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 8u][k_off + 8u]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);

                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 16u][k_off]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 24u][k_off]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 16u][k_off + 8u]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 24u][k_off + 8u]);
                mma_m16n8k16_bf16(s4, s5, s6, s7, c0, c1, c2, c3, b0, b1, s4, s5, s6, s7);
            }
            s0 *= 0.0625f; s1 *= 0.0625f; s2 *= 0.0625f; s3 *= 0.0625f;
            s4 *= 0.0625f; s5 *= 0.0625f; s6 *= 0.0625f; s7 *= 0.0625f;
            bool v0 = (k_base + gid) <= pos;
            bool v2 = (k_base + gid + 8u) <= pos;
            bool v4 = (k_base + gid + 16u) <= pos;
            bool v6 = (k_base + gid + 24u) <= pos;
            if (!v0) { s0 = -1e30f; s1 = -1e30f; }
            if (!v2) { s2 = -1e30f; s3 = -1e30f; }
            if (!v4) { s4 = -1e30f; s5 = -1e30f; }
            if (!v6) { s6 = -1e30f; s7 = -1e30f; }

            float tm0 = warp_group8_max(fmaxf(fmaxf(s0, s2), fmaxf(s4, s6)));
            float tm1 = warp_group8_max(fmaxf(fmaxf(s1, s3), fmaxf(s5, s7)));
            float mn0 = fmaxf(m0, tm0);
            float mn1 = fmaxf(m1, tm1);
            float al0 = (m0 > -1e29f) ? __expf(m0 - mn0) : 0.0f;
            float al1 = (m1 > -1e29f) ? __expf(m1 - mn1) : 0.0f;
            float p0 = v0 ? __expf(s0 - mn0) : 0.0f;
            float p2 = v2 ? __expf(s2 - mn0) : 0.0f;
            float p4 = v4 ? __expf(s4 - mn0) : 0.0f;
            float p6 = v6 ? __expf(s6 - mn0) : 0.0f;
            float p1 = v0 ? __expf(s1 - mn1) : 0.0f;
            float p3 = v2 ? __expf(s3 - mn1) : 0.0f;
            float p5 = v4 ? __expf(s5 - mn1) : 0.0f;
            float p7 = v6 ? __expf(s7 - mn1) : 0.0f;
            l0 = fmaf(l0, al0, warp_group8_sum((p0 + p2) + (p4 + p6)));
            l1 = fmaf(l1, al1, warp_group8_sum((p1 + p3) + (p5 + p7)));
            m0 = mn0;
            m1 = mn1;

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o0[i] *= al0; o2[i] *= al0;
                o1[i] *= al1; o3[i] *= al1;
            }
            sm_p[warp][h0][gid]       = f32_to_bf16(p0);
            sm_p[warp][h1][gid]       = f32_to_bf16(p1);
            sm_p[warp][h0][gid + 8u]  = f32_to_bf16(p2);
            sm_p[warp][h1][gid + 8u]  = f32_to_bf16(p3);
            sm_p[warp][h0][gid + 16u] = f32_to_bf16(p4);
            sm_p[warp][h1][gid + 16u] = f32_to_bf16(p5);
            sm_p[warp][h0][gid + 24u] = f32_to_bf16(p6);
            sm_p[warp][h1][gid + 24u] = f32_to_bf16(p7);
        }
        __syncthreads();

        // Cooperatively load V[k_base..k_base+31, kv_h, 0..255] transposed into sm_kv.vt[256][40]
        uint32_t d_load = lane * 8u;
        #pragma unroll
        for (uint32_t r = warp; r < 32u; r += 4u) {
            uint32_t s = k_base + r;
            uint4 vv = (s < kv_end) ? __ldg(v_u4 + ((uint64_t)s * 2u + kv_h) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            sm_kv.vt[d_load + 0u][r] = (uint16_t)(vv.x & 0xFFFFu);
            sm_kv.vt[d_load + 1u][r] = (uint16_t)(vv.x >> 16);
            sm_kv.vt[d_load + 2u][r] = (uint16_t)(vv.y & 0xFFFFu);
            sm_kv.vt[d_load + 3u][r] = (uint16_t)(vv.y >> 16);
            sm_kv.vt[d_load + 4u][r] = (uint16_t)(vv.z & 0xFFFFu);
            sm_kv.vt[d_load + 5u][r] = (uint16_t)(vv.z >> 16);
            sm_kv.vt[d_load + 6u][r] = (uint16_t)(vv.w & 0xFFFFu);
            sm_kv.vt[d_load + 7u][r] = (uint16_t)(vv.w >> 16);
        }
        __syncthreads();

        if (run_tile) {
            uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][tig * 2u]);
            uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][tig * 2u + 8u]);
            uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][16u + tig * 2u]);
            uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][16u + tig * 2u + 8u]);
            uint32_t k_lo = tig * 2u;
            uint32_t k_hi = 16u + tig * 2u;
            #pragma unroll
            for (uint32_t dt = 0; dt < 16u; ++dt) {
                uint32_t d_a = dt * 16u + gid;
                uint32_t d_b = d_a + 8u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_lo]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_lo]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_lo + 8u]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_lo + 8u]);
                mma_m16n8k16_bf16(o0[dt], o1[dt], o2[dt], o3[dt], a0, a1, a2, a3, b0_lo, b1_lo, o0[dt], o1[dt], o2[dt], o3[dt]);

                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_hi]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_hi]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_hi + 8u]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_hi + 8u]);
                mma_m16n8k16_bf16(o0[dt], o1[dt], o2[dt], o3[dt], c0, c1, c2, c3, b0_hi, b1_hi, o0[dt], o1[dt], o2[dt], o3[dt]);
            }
        }
        __syncthreads();
    }

    if (!active_t) return;
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    uint64_t base0 = (uint64_t)(t * 16u + kv_h * 8u + h0) * 256u;
    uint64_t base1 = (uint64_t)(t * 16u + kv_h * 8u + h1) * 256u;
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        uint32_t d_a = dt * 16u + gid;
        uint32_t d_b = d_a + 8u;
        float v0 = bf16_to_f32(f32_to_bf16(o0[dt] * inv0));
        float v1 = bf16_to_f32(f32_to_bf16(o1[dt] * inv1));
        float v2 = bf16_to_f32(f32_to_bf16(o2[dt] * inv0));
        float v3 = bf16_to_f32(f32_to_bf16(o3[dt] * inv1));
        out[base0 + d_a] = f32_to_bf16(v0 * sigmoidf_fast(bf16_to_f32(gate[base0 + d_a])));
        out[base1 + d_a] = f32_to_bf16(v1 * sigmoidf_fast(bf16_to_f32(gate[base1 + d_a])));
        out[base0 + d_b] = f32_to_bf16(v2 * sigmoidf_fast(bf16_to_f32(gate[base0 + d_b])));
        out[base1 + d_b] = f32_to_bf16(v3 * sigmoidf_fast(bf16_to_f32(gate[base1 + d_b])));
    }
}

/// QSA Sparse (and straddling dense+sparse) FlashAttention Prefill using Blackwell BF16 Tensor Cores.
/// 1 block = (kv_h, t) = 8 GQA heads sharing the exact same topk_groups[t]! 4 warps split D=256 into 4x64.
/// Launch: grid=(2, T, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) qsa_attention_prefill_sparse_tc(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ topk_groups,
    uint16_t* __restrict__ out,
    uint32_t start_pos, uint32_t group_budget
) {
    uint32_t kv_h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t pos = start_pos + t;

    uint32_t complete_groups = (pos + 1u) >> 2;
    uint32_t tail_start = complete_groups << 2;
    uint32_t tail_len = (pos + 1u) - tail_start;
    bool is_sparse = (complete_groups > group_budget);
    const int32_t* grp_row = topk_groups + (uint64_t)t * group_budget;

    __shared__ uint16_t sm_q[8][264];
    __shared__ union {
        uint16_t k[16][264];
        uint16_t vt[256][24]; // stride 24 uint16 = 12 banks -> zero bank conflicts on LDS.32!
    } sm_kv;
    __shared__ float sm_s[4][32][4];
    __shared__ uint16_t sm_p[8][16];
    __shared__ int32_t sm_keys[16];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + (uint64_t)(t * 16u + kv_h * 8u) * 256u);
    #pragma unroll
    for (uint32_t h = warp; h < 8u; h += 4u) {
        reinterpret_cast<uint4*>(sm_q[h])[lane] = __ldg(q_u4 + h * 32u + lane);
    }
    __syncthreads();

    float o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    uint32_t h0 = tig * 2u;
    uint32_t h1 = h0 + 1u;
    uint32_t d_warp = warp * 64u;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    uint32_t total_keys = is_sparse ? (group_budget * 4u + tail_len) : (pos + 1u);
    uint32_t sparse_key_end = group_budget * 4u;

    for (uint32_t base = 0; base < total_keys; base += 16u) {
        if (tid < 16u) {
            uint32_t idx = base + tid;
            int32_t key = -1;
            if (idx < total_keys) {
                if (!is_sparse) {
                    key = (int32_t)idx;
                } else if (idx < sparse_key_end) {
                    int32_t g = grp_row[idx >> 2];
                    if (g >= 0) key = (g << 2) + (int32_t)(idx & 3u);
                } else {
                    key = (int32_t)(tail_start + (idx - sparse_key_end));
                }
            }
            sm_keys[tid] = key;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t r = warp; r < 16u; r += 4u) {
            int32_t key = sm_keys[r];
            uint4 kv = (key >= 0) ? __ldg(k_u4 + ((uint64_t)(uint32_t)key * 2u + kv_h) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(sm_kv.k[r])[lane] = kv;
        }
        __syncthreads();

        float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f, ps3 = 0.0f;
        #pragma unroll
        for (uint32_t kk = 0; kk < 64u; kk += 16u) {
            uint32_t k_off = d_warp + kk + tig * 2u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid][k_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 8u][k_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid][k_off + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.k[gid + 8u][k_off + 8u]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][k_off]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][k_off + 8u]);
            mma_m16n8k16_bf16(ps0, ps1, ps2, ps3, a0, a1, a2, a3, b0, b1, ps0, ps1, ps2, ps3);
        }
        sm_s[warp][lane][0] = ps0;
        sm_s[warp][lane][1] = ps1;
        sm_s[warp][lane][2] = ps2;
        sm_s[warp][lane][3] = ps3;
        __syncthreads();

        float s0 = (sm_s[0][lane][0] + sm_s[1][lane][0] + sm_s[2][lane][0] + sm_s[3][lane][0]) * 0.0625f;
        float s1 = (sm_s[0][lane][1] + sm_s[1][lane][1] + sm_s[2][lane][1] + sm_s[3][lane][1]) * 0.0625f;
        float s2 = (sm_s[0][lane][2] + sm_s[1][lane][2] + sm_s[2][lane][2] + sm_s[3][lane][2]) * 0.0625f;
        float s3 = (sm_s[0][lane][3] + sm_s[1][lane][3] + sm_s[2][lane][3] + sm_s[3][lane][3]) * 0.0625f;

        bool v0 = sm_keys[gid] >= 0;
        bool v2 = sm_keys[gid + 8u] >= 0;
        if (!v0) { s0 = -1e30f; s1 = -1e30f; }
        if (!v2) { s2 = -1e30f; s3 = -1e30f; }

        float tm0 = warp_group8_max(fmaxf(s0, s2));
        float tm1 = warp_group8_max(fmaxf(s1, s3));
        float mn0 = fmaxf(m0, tm0);
        float mn1 = fmaxf(m1, tm1);
        float al0 = (m0 > -1e29f) ? __expf(m0 - mn0) : 0.0f;
        float al1 = (m1 > -1e29f) ? __expf(m1 - mn1) : 0.0f;
        float p0 = v0 ? __expf(s0 - mn0) : 0.0f;
        float p2 = v2 ? __expf(s2 - mn0) : 0.0f;
        float p1 = v0 ? __expf(s1 - mn1) : 0.0f;
        float p3 = v2 ? __expf(s3 - mn1) : 0.0f;
        l0 = fmaf(l0, al0, warp_group8_sum(p0 + p2));
        l1 = fmaf(l1, al1, warp_group8_sum(p1 + p3));
        m0 = mn0;
        m1 = mn1;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o0[i] *= al0; o2[i] *= al0;
            o1[i] *= al1; o3[i] *= al1;
        }
        if (warp == 0u) {
            sm_p[h0][gid]      = f32_to_bf16(p0);
            sm_p[h1][gid]      = f32_to_bf16(p1);
            sm_p[h0][gid + 8u] = f32_to_bf16(p2);
            sm_p[h1][gid + 8u] = f32_to_bf16(p3);
        }

        uint32_t d_load = lane * 8u;
        #pragma unroll
        for (uint32_t r = warp; r < 16u; r += 4u) {
            int32_t key = sm_keys[r];
            uint4 vv = (key >= 0) ? __ldg(v_u4 + ((uint64_t)(uint32_t)key * 2u + kv_h) * 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
            sm_kv.vt[d_load + 0u][r] = (uint16_t)(vv.x & 0xFFFFu);
            sm_kv.vt[d_load + 1u][r] = (uint16_t)(vv.x >> 16);
            sm_kv.vt[d_load + 2u][r] = (uint16_t)(vv.y & 0xFFFFu);
            sm_kv.vt[d_load + 3u][r] = (uint16_t)(vv.y >> 16);
            sm_kv.vt[d_load + 4u][r] = (uint16_t)(vv.z & 0xFFFFu);
            sm_kv.vt[d_load + 5u][r] = (uint16_t)(vv.z >> 16);
            sm_kv.vt[d_load + 6u][r] = (uint16_t)(vv.w & 0xFFFFu);
            sm_kv.vt[d_load + 7u][r] = (uint16_t)(vv.w >> 16);
        }
        __syncthreads();

        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][tig * 2u]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_p[gid][tig * 2u + 8u]);
        uint32_t k_off = tig * 2u;
        #pragma unroll
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            uint32_t d_a = d_warp + dt * 16u + gid;
            uint32_t d_b = d_a + 8u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_a][k_off + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt[d_b][k_off + 8u]);
            mma_m16n8k16_bf16(o0[dt], o1[dt], o2[dt], o3[dt], a0, a1, a2, a3, b0, b1, o0[dt], o1[dt], o2[dt], o3[dt]);
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    uint64_t base0 = (uint64_t)(t * 16u + kv_h * 8u + h0) * 256u;
    uint64_t base1 = (uint64_t)(t * 16u + kv_h * 8u + h1) * 256u;
    #pragma unroll
    for (uint32_t dt = 0; dt < 4u; ++dt) {
        uint32_t d_a = d_warp + dt * 16u + gid;
        uint32_t d_b = d_a + 8u;
        float v0 = bf16_to_f32(f32_to_bf16(o0[dt] * inv0));
        float v1 = bf16_to_f32(f32_to_bf16(o1[dt] * inv1));
        float v2 = bf16_to_f32(f32_to_bf16(o2[dt] * inv0));
        float v3 = bf16_to_f32(f32_to_bf16(o3[dt] * inv1));
        out[base0 + d_a] = f32_to_bf16(v0 * sigmoidf_fast(bf16_to_f32(gate[base0 + d_a])));
        out[base1 + d_a] = f32_to_bf16(v1 * sigmoidf_fast(bf16_to_f32(gate[base1 + d_a])));
        out[base0 + d_b] = f32_to_bf16(v2 * sigmoidf_fast(bf16_to_f32(gate[base0 + d_b])));
        out[base1 + d_b] = f32_to_bf16(v3 * sigmoidf_fast(bf16_to_f32(gate[base1 + d_b])));
    }
}

/// Single-Kernel Fused Verify Snapshot Commit across ALL 71 buffers (30 GDN + 30 GDN Conv + 1 PLE + 10 QSA Tails)!
/// Replaces 71 separate cuMemcpyDtoDAsync API calls with ONE 170-SM high-bandwidth copy!
/// Launch: grid=(64, num_bufs, 1), block=(256, 1, 1).
extern "C" __global__ void commit_verify_snaps_fused(
    const uint64_t* __restrict__ dst_ptrs,
    const uint64_t* __restrict__ src_base_ptrs,
    const uint32_t* __restrict__ bytes_per_snap,
    uint32_t snap_idx
) {
    uint32_t buf_idx = blockIdx.y;
    uint32_t byte_len = bytes_per_snap[buf_idx];
    uint32_t u4_count = byte_len >> 4; // all state buffers are 16B aligned multiples
    uint4* dst = reinterpret_cast<uint4*>(dst_ptrs[buf_idx]);
    const uint4* src = reinterpret_cast<const uint4*>(src_base_ptrs[buf_idx] + (uint64_t)snap_idx * byte_len);

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < u4_count; i += stride) {
        dst[i] = __ldg(src + i);
    }
}

/// Fused Strided SiLU * Up for DFlash2 fused gateUpProj [T, 12288] -> [T, 6144]!
/// Launch: grid=((inter + 255) / 256, T, 1), block=(256, 1, 1).
extern "C" __global__ void silu_mul_strided_bf16(
    const uint16_t* __restrict__ gate_up, // [T, 2 * inter]
    uint16_t* __restrict__ out,           // [T, inter]
    uint32_t inter
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= inter) return;
    uint32_t t = blockIdx.y;
    uint64_t in_base = (uint64_t)t * (2u * inter);
    float g = bf16_to_f32(gate_up[in_base + c]);
    float u = bf16_to_f32(gate_up[in_base + inter + c]);
    out[(uint64_t)t * inter + c] = f32_to_bf16(siluf_fast(g) * u);
}

/// Strided + Device-Meta-Ptr DFlash2 Q/K Norm + RoPE-128 (reads from fused qkvProj [T, 2560]!).
/// meta_ptr[0] = anchor_pos, meta_ptr[1] = anchor_id.
/// Launch: grid=(num_heads, T, 1), block=(128, 1, 1).
extern "C" __global__ void dflash_norm_rope128_v2(
    const uint16_t* __restrict__ src,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst,
    const uint32_t* __restrict__ meta_ptr,
    uint32_t start_pos_imm, uint32_t in_stride, uint32_t in_offset,
    uint32_t num_heads, uint32_t ring_size, float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t start_pos = meta_ptr ? meta_ptr[0] : start_pos_imm;

    uint64_t in_base = (uint64_t)t * in_stride + in_offset + (uint64_t)h * 128;
    float v = bf16_to_f32(src[in_base + d]);

    __shared__ float sm_d[128];
    __shared__ float sm_w[4];
    float ws = warp_reduce_sum(v * v);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
    float normed = bf16_to_f32(f32_to_bf16(v * inv * bf16_to_f32(norm_w[d])));
    sm_d[d] = normed;
    __syncthreads();

    uint32_t pos = start_pos + t;
    float out_v;
    if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d, 128.0f, rope_theta, c, s);
        out_v = sm_d[d] * c - sm_d[d + 64] * s;
    } else {
        float c, s;
        rope_cos_sin(pos, d - 64, 128.0f, rope_theta, c, s);
        out_v = sm_d[d] * c + sm_d[d - 64] * s;
    }

    uint64_t dst_row = (ring_size > 0u)
        ? ((uint64_t)(pos % ring_size) * num_heads + h)
        : ((uint64_t)t * num_heads + h);
    dst[dst_row * 128 + d] = f32_to_bf16(out_v);
}

/// Device-Meta-Ptr Strided DFlash2 V-Ring Store (CUDA-Graph safe for materializeContextKV!).
/// Launch: grid=(num_kv_heads, T, 1), block=(128, 1, 1).
extern "C" __global__ void dflash_store_v_ring_v2(
    const uint16_t* __restrict__ v_src,
    uint16_t* __restrict__ v_ring,
    const uint32_t* __restrict__ meta_ptr,
    uint32_t start_pos_imm, uint32_t in_stride, uint32_t in_offset,
    uint32_t num_kv_heads, uint32_t ring_size
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t start_pos = meta_ptr ? meta_ptr[0] : start_pos_imm;
    uint32_t pos = start_pos + t;
    uint64_t dst_row = (uint64_t)(pos % ring_size) * num_kv_heads + h;
    v_ring[dst_row * 128u + d] = v_src[(uint64_t)t * in_stride + in_offset + (uint64_t)h * 128u + d];
}

/// Device-Meta-Ptr DFlash2 Sliding-Window GQA Attention (supports strided v_blk from fused qkvProj!).
/// Launch: grid=(16, block_size, 1), block=(128, 1, 1).
extern "C" __global__ void dflash_sliding_attn_v2(
    const uint16_t* __restrict__ q_blk,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk_src,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    uint16_t* __restrict__ out,
    const uint32_t* __restrict__ meta_ptr,
    uint32_t v_stride, uint32_t v_offset,
    uint32_t ring_size, uint32_t sliding_window
) {
    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t kv_h = h >> 3;
    uint32_t anchor_pos = meta_ptr[0];

    float q_val = bf16_to_f32(q_blk[(uint64_t)(t * 16 + h) * 128 + d]) * 0.08838834764831845f;
    uint32_t pos = anchor_pos + t;
    uint32_t win_start = (pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;

    __shared__ float sm_w[4];
    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;

    // Split a wrapped window into at most two contiguous ranges, so there
    // is no division or modulo in the inner loop.
    uint32_t first = win_start % ring_size;
    uint32_t length = anchor_pos - win_start;
    uint32_t run = min(length, ring_size - first);
    attend_kv_tiles<128>(q_val, k_ring + first * 256u, v_ring + first * 256u,
                         kv_h, run, nullptr, m_i, l_i, acc);
    if (length > run) {
        attend_kv_tiles<128>(q_val, k_ring, v_ring, kv_h, length - run, nullptr, m_i, l_i, acc);
    }

    for (uint32_t s = 0; s <= t; ++s) {
        uint64_t k_off = (uint64_t)(s * 2 + kv_h) * 128 + d;
        uint64_t v_off = (uint64_t)s * v_stride + v_offset + (uint64_t)kv_h * 128 + d;
        float kv = bf16_to_f32(k_blk[k_off]);
        float vv = bf16_to_f32(v_blk_src[v_off]);
        float wd = warp_reduce_sum(q_val * kv);
        if (lane == 0) sm_w[warp] = wd;
        __syncthreads();
        float score = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3];
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float pr = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pr);
        acc = fmaf(acc, alpha, pr * vv);
        m_i = m_new;
        __syncthreads();
    }

    out[(uint64_t)(t * 16 + h) * 128 + d] = f32_to_bf16((l_i > 0.0f) ? (acc / l_i) : 0.0f);
}

/// Device-Meta-Ptr DFlash2 Low-Rank Candidate Selector Lattice (CUDA-Graph safe!).
/// meta_ptr[1] = anchor_id.
extern "C" __global__ void dflash_selector_lattice_v2(
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const uint16_t* __restrict__ h_proj,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const uint32_t* __restrict__ meta_ptr,
    float* __restrict__ out_scores
) {
    uint32_t c = blockIdx.x;
    uint32_t p = blockIdx.y;
    uint32_t e = blockIdx.z;
    uint32_t r = threadIdx.x;
    uint32_t lane = r & 31;
    uint32_t warp = r >> 5;
    uint32_t anchor_id = meta_ptr[1];

    uint32_t pred_id = (e == 0u) ? anchor_id : (uint32_t)cand_ids[(e - 1) * 16 + p];
    uint32_t succ_id = (uint32_t)cand_ids[e * 16 + c];

    float pv = bf16_to_f32(__ldg(pred_cb + (uint64_t)pred_id * 256 + r));
    float hv = bf16_to_f32(h_proj[e * 256 + r]);
    float sv = bf16_to_f32(__ldg(succ_cb + (uint64_t)succ_id * 256 + r));
    float prod = bf16_to_f32(f32_to_bf16(pv * hv)) * sv;

    __shared__ float sm[8];
    float ws = warp_reduce_sum(prod);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) {
            out_scores[(e * 16 + p) * 16 + c] = unary_logits[e * 16 + c] + tot;
        }
    }
}

// ============================================================================
// 8. Multi-Slot GPU Batched Decode Kernels (B concurrent independent sequences!)
// ============================================================================

/// Multi-slot Batched Causal Conv1D + SiLU (1 token per active sequence slot b in 0..<B).
/// Launch: grid=((C + 255) / 256, B, 1), block=(256, 1, 1).
extern "C" __global__ void causal_conv1d_silu_batched_bf16(
    const uint16_t* __restrict__ x,               // [B, in_stride]
    const uint64_t* __restrict__ conv_state_ptrs, // [B] -> each [state_len, C] BF16
    const uint16_t* __restrict__ weight,          // [C, kernel_size]
    uint16_t* __restrict__ out,                   // [B, C]
    uint32_t c_dim, uint32_t in_stride,
    uint32_t kernel_size, uint32_t dilation
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c_dim) return;
    uint32_t b = blockIdx.y;
    uint16_t* conv_state = reinterpret_cast<uint16_t*>(conv_state_ptrs[b]);
    if (kernel_size == 4u && dilation == 1u) {
        float w0 = bf16_to_f32(weight[(uint64_t)ch * 4u + 0u]);
        float w1 = bf16_to_f32(weight[(uint64_t)ch * 4u + 1u]);
        float w2 = bf16_to_f32(weight[(uint64_t)ch * 4u + 2u]);
        float w3 = bf16_to_f32(weight[(uint64_t)ch * 4u + 3u]);
        float h0 = bf16_to_f32(conv_state[0ULL * c_dim + ch]);
        float h1 = bf16_to_f32(conv_state[1ULL * c_dim + ch]);
        float h2 = bf16_to_f32(conv_state[2ULL * c_dim + ch]);
        float cur = bf16_to_f32(x[(uint64_t)b * in_stride + ch]);
        float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
        out[(uint64_t)b * c_dim + ch] = f32_to_bf16(siluf_fast(acc));
        conv_state[0ULL * c_dim + ch] = f32_to_bf16(h1);
        conv_state[1ULL * c_dim + ch] = f32_to_bf16(h2);
        conv_state[2ULL * c_dim + ch] = f32_to_bf16(cur);
        return;
    }
    uint32_t state_len = (kernel_size - 1) * dilation;

    float cur = bf16_to_f32(x[(uint64_t)b * in_stride + ch]);
    float acc = bf16_to_f32(weight[(uint64_t)ch * kernel_size + (kernel_size - 1)]) * cur;

    float hist[12];
    for (uint32_t s = 0; s < state_len; ++s) {
        hist[s] = bf16_to_f32(conv_state[(uint64_t)s * c_dim + ch]);
    }
    for (uint32_t tap = 1; tap < kernel_size; ++tap) {
        acc = fmaf(bf16_to_f32(weight[(uint64_t)ch * kernel_size + (kernel_size - 1 - tap)]),
                   hist[state_len - tap * dilation], acc);
    }
    out[(uint64_t)b * c_dim + ch] = f32_to_bf16(siluf_fast(acc));

    if (state_len > 0) {
        for (uint32_t sh = 0; sh + 1 < state_len; ++sh) {
            conv_state[(uint64_t)sh * c_dim + ch] = f32_to_bf16(hist[sh + 1]);
        }
        conv_state[(uint64_t)(state_len - 1) * c_dim + ch] = f32_to_bf16(cur);
    }
}

/// Multi-slot Batched 4x-SM Gated DeltaNet Stage 1 (1 token per active slot b in 0..<B).
/// Launch: grid=(32, 4, B), block=(32, 1, 1).
extern "C" __global__ void gated_deltanet_batched_stage1(
    const uint16_t* __restrict__ qkv,         // [B, 8192]
    const float* __restrict__ ab,             // [B, 64]
    const uint16_t* __restrict__ a_log,       // [32]
    const uint16_t* __restrict__ dt_bias,     // [32]
    const uint64_t* __restrict__ state_ptrs,  // [B] -> each [32, 128, 128] F32
    float* __restrict__ o_raw                 // [B, 32, 128] F32
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t lane = threadIdx.x;
    uint32_t h_k = h_v >> 1;
    uint32_t j = j_tile * 32 + lane;

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);
    const float q_scale = 0.08838834764831845f;

    float* s_base = reinterpret_cast<float*>(state_ptrs[b]) + (uint64_t)h_v * 128 * 128 + j;

    __shared__ float sq[128];
    __shared__ float sk[128];

    uint64_t qkv_base = (uint64_t)b * 8192;
    float q_sq_p = 0.0f, k_sq_p = 0.0f;
    float qr[4], kr[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t idx = lane + c * 32;
        qr[c] = bf16_to_f32(__ldg(qkv + qkv_base + h_k * 128 + idx));
        kr[c] = bf16_to_f32(__ldg(qkv + qkv_base + 2048 + h_k * 128 + idx));
        q_sq_p = fmaf(qr[c], qr[c], q_sq_p);
        k_sq_p = fmaf(kr[c], kr[c], k_sq_p);
    }
    float q_inv = rsqrtf(warp_reduce_sum(q_sq_p) + 1e-6f) * q_scale;
    float k_inv = rsqrtf(warp_reduce_sum(k_sq_p) + 1e-6f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t idx = lane + c * 32;
        sq[idx] = qr[c] * q_inv;
        sk[idx] = kr[c] * k_inv;
    }
    __syncwarp();

    float v_t = bf16_to_f32(__ldg(qkv + qkv_base + 4096 + h_v * 128 + j));
    float a_t = ab[(uint64_t)b * 64 + h_v];
    float b_t = ab[(uint64_t)b * 64 + 32 + h_v];
    float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
    float beta_t = sigmoidf_fast(b_t);

    float s_col[128];
    float kv_mem = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < 128; ++r) {
        float sr = s_base[r * 128] * decay_t;
        s_col[r] = sr;
        kv_mem = fmaf(sr, sk[r], kv_mem);
    }
    float delta = (v_t - kv_mem) * beta_t;
    float o_val = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < 128; ++r) {
        float sr = fmaf(sk[r], delta, s_col[r]);
        s_base[r * 128] = sr;
        o_val = fmaf(sr, sq[r], o_val);
    }
    o_raw[(uint64_t)(b * 32 + h_v) * 128 + j] = o_val;
}

/// Multi-slot Batched QSA Q/Gate Prep + Partial RoPE(64) using per-slot positions[b].
/// Launch: grid=(16, B, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_q_gate_rope_batched(
    const uint16_t* __restrict__ qg_in,      // [B, in_stride]
    const uint16_t* __restrict__ q_norm_w,   // [256]
    uint16_t* __restrict__ q_out,            // [B, 16, 256]
    uint16_t* __restrict__ gate_out,         // [B, 16, 256]
    const uint32_t* __restrict__ positions,  // [B]
    uint32_t in_stride, float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t pos = positions[b];

    uint64_t in_base = (uint64_t)b * in_stride + (uint64_t)h * 512;
    uint64_t out_base = (uint64_t)(b * 16 + h) * 256;
    gate_out[out_base + d] = qg_in[in_base + 256 + d];

    float qv = bf16_to_f32(qg_in[in_base + d]);
    __shared__ float sm_q[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(qv * qv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(q_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(qv * sm_w[0] * ww));
    sm_q[d] = normed;
    __syncthreads();

    float fq = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c - sm_q[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
        fq = sm_q[d] * c + sm_q[d - 32] * s;
    }
    q_out[out_base + d] = f32_to_bf16(fq);
}

/// Multi-slot Batched QSA K/V Prep + Partial RoPE(64) + Store into per-slot KV caches.
/// Launch: grid=(2, B, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_prep_kv_rope_store_batched(
    const uint16_t* __restrict__ qkv_in,       // [B, in_stride]
    const uint16_t* __restrict__ k_norm_w,     // [256]
    const uint64_t* __restrict__ k_cache_ptrs, // [B]
    const uint64_t* __restrict__ v_cache_ptrs, // [B]
    const uint32_t* __restrict__ positions,    // [B]
    uint32_t in_stride, uint32_t k_offset, uint32_t v_offset,
    float rope_theta, float eps
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t pos = positions[b];

    uint16_t* k_cache = reinterpret_cast<uint16_t*>(k_cache_ptrs[b]);
    uint16_t* v_cache = reinterpret_cast<uint16_t*>(v_cache_ptrs[b]);

    uint64_t row_base = (uint64_t)b * in_stride;
    uint64_t k_base = row_base + k_offset + (uint64_t)h * 256;
    uint64_t v_base = row_base + v_offset + (uint64_t)h * 256;
    uint64_t cache_base = (uint64_t)(pos * 2 + h) * 256;
    v_cache[cache_base + d] = qkv_in[v_base + d];

    float kv = bf16_to_f32(qkv_in[k_base + d]);
    __shared__ float sm_k[256];
    __shared__ float sm_w[8];

    float ws = warp_reduce_sum(kv * kv);
    if (lane == 0) sm_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float ww = 1.0f + bf16_to_f32(k_norm_w[d]);
    float normed = bf16_to_f32(f32_to_bf16(kv * sm_w[0] * ww));
    sm_k[d] = normed;
    __syncthreads();

    float fk = normed;
    if (d < 32) {
        float c, s;
        rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c - sm_k[d + 32] * s;
    } else if (d < 64) {
        float c, s;
        rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
        fk = sm_k[d] * c + sm_k[d - 32] * s;
    }
    k_cache[cache_base + d] = f32_to_bf16(fk);
}

/// Multi-slot Batched QSA Indexer Prep (maintains per-slot compressed indexer cache for long context).
/// Launch: grid=(B, 1, 1), block=(128, 1, 1).
extern "C" __global__ void qsa_indexer_prep_batched(
    const uint16_t* __restrict__ qkv_in,       // [B, in_stride]
    const uint16_t* __restrict__ q_ln_w,
    const uint16_t* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs,    // [B] -> each [4, 128] F32
    const uint64_t* __restrict__ k_comp_ptrs,  // [B] -> each [max_groups, 128] BF16
    uint16_t* __restrict__ q_idx_out,          // [B, 4, 128] BF16
    const uint32_t* __restrict__ positions,    // [B]
    uint32_t in_stride, uint32_t idx_offset, float rope_theta, float eps
) {
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t lane = d & 31;
    uint32_t warp = d >> 5;
    uint32_t pos = positions[b];

    float* tail_k = reinterpret_cast<float*>(tail_ptrs[b]);
    uint16_t* k_comp_cache = reinterpret_cast<uint16_t*>(k_comp_ptrs[b]);

    float qw = 1.0f + bf16_to_f32(q_ln_w[d]);
    float kw = 1.0f + bf16_to_f32(k_ln_w[d]);

    __shared__ float sm_x[128];
    __shared__ float sm_w[4];
    uint64_t rbase = (uint64_t)b * in_stride + idx_offset;

    for (uint32_t h = 0; h < 4; ++h) {
        float qv = bf16_to_f32(qkv_in[rbase + h * 128 + d]);
        float ws = warp_reduce_sum(qv * qv);
        if (lane == 0) sm_w[warp] = ws;
        __syncthreads();
        float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
        float normed = bf16_to_f32(f32_to_bf16(qv * inv * qw));
        sm_x[d] = normed;
        __syncthreads();

        float fq = normed;
        if (d < 32) {
            float c, s;
            rope_cos_sin(pos, d, 64.0f, rope_theta, c, s);
            fq = sm_x[d] * c - sm_x[d + 32] * s;
        } else if (d < 64) {
            float c, s;
            rope_cos_sin(pos, d - 32, 64.0f, rope_theta, c, s);
            fq = sm_x[d] * c + sm_x[d - 32] * s;
        }
        q_idx_out[(uint64_t)(b * 4 + h) * 128 + d] = f32_to_bf16(fq);
        __syncthreads();
    }

    uint32_t slot = pos & 3u;
    tail_k[slot * 128 + d] = bf16_to_f32(qkv_in[rbase + 512 + d]);
    if (slot == 3u) {
        float mean_k = 0.25f * (tail_k[0 * 128 + d] + tail_k[1 * 128 + d] + tail_k[2 * 128 + d] + tail_k[3 * 128 + d]);
        float kb = bf16_to_f32(f32_to_bf16(mean_k));
        float ws = warp_reduce_sum(kb * kb);
        if (lane == 0) sm_w[warp] = ws;
        __syncthreads();
        float inv = rsqrtf((sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3]) * (1.0f / 128.0f) + eps);
        float normed = bf16_to_f32(f32_to_bf16(kb * inv * kw));
        sm_x[d] = normed;
        __syncthreads();

        float fk = normed;
        uint32_t grp_start = pos - 3;
        if (d < 32) {
            float c, s;
            rope_cos_sin(grp_start, d, 64.0f, rope_theta, c, s);
            fk = sm_x[d] * c - sm_x[d + 32] * s;
        } else if (d < 64) {
            float c, s;
            rope_cos_sin(grp_start, d - 32, 64.0f, rope_theta, c, s);
            fk = sm_x[d] * c + sm_x[d - 32] * s;
        }
        k_comp_cache[(uint64_t)(pos >> 2) * 128 + d] = f32_to_bf16(fk);
    }
}

/// Multi-slot Batched QSA Attention + Sigmoid Output Gate over per-slot KV caches [0..<=positions[b]].
/// Launch: grid=(16, B, 1), block=(256, 1, 1).
extern "C" __global__ void qsa_attention_gated_batched(
    const uint16_t* __restrict__ q,            // [B, 16, 256]
    const uint16_t* __restrict__ gate,         // [B, 16, 256]
    const uint64_t* __restrict__ k_cache_ptrs, // [B]
    const uint64_t* __restrict__ v_cache_ptrs, // [B]
    uint16_t* __restrict__ out,                // [B, 16, 256]
    const uint32_t* __restrict__ positions     // [B]
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    uint32_t kv_h = h >> 3;
    uint32_t pos = positions[b];

    const uint16_t* k_cache = reinterpret_cast<const uint16_t*>(k_cache_ptrs[b]);
    const uint16_t* v_cache = reinterpret_cast<const uint16_t*>(v_cache_ptrs[b]);

    uint64_t q_base = (uint64_t)(b * 16 + h) * 256;
    float q_val = bf16_to_f32(q[q_base + d]) * 0.0625f;

    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
    attend_kv_tiles<256>(q_val, k_cache, v_cache, kv_h, pos + 1u, nullptr, m_i, l_i, acc);

    float attn_v = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float attn_bf = bf16_to_f32(f32_to_bf16(attn_v));
    float g_val = bf16_to_f32(gate[q_base + d]);
    out[q_base + d] = f32_to_bf16(attn_bf * sigmoidf_fast(g_val));
}


// ============================================================================
// 8. v3 Blackwell Zero-Spill High-BW Kernels (NVFP4 Down Fast, Fused HC+Norm, Skinny-M GEMM)
// ============================================================================

// Each uint4 spans four banks. Eight consecutive lanes read vectors
// 0,4,...,28 of a tile. XOR bits 3 and 4 into the low two bits so the
// eight reads use distinct bank groups while sequential stores still do too.
__device__ __forceinline__ uint32_t moe_vector_slot(uint32_t i) {
    return i ^ ((i >> 3) & 3u);
}

/// Fast NVFP4 down_proj + top-8 reduction + shared expert gate for inter_dim == 512, top_k == 8!
/// Caches all 8 active experts' inter[8, 512] (8 KB) ONCE in SMEM, uses 16-lane half-warps with
/// 128-bit uint4 (32 FP4 weights) + uint16_t (2 FP8 scales) per expert!
/// Launch: grid=(hidden_dim / 8, T, 1), block=(128, 1, 1) (8 half-warps = 8 rows/block).
extern "C" __global__ void nvfp4_moe_down_reduce_fast(
    const uint16_t* __restrict__ inter,          // [T, 8, 512] BF16
    const int32_t* __restrict__ expert_ids,      // [T, 8]
    const float* __restrict__ expert_weights,    // [T, 8]
    const uint8_t* __restrict__ down_fp4,        // [256, hidden_dim, 256]
    const uint8_t* __restrict__ down_scales,     // [256, hidden_dim, 32]
    const float* __restrict__ down_gscale,       // [256]
    const uint16_t* __restrict__ shared_out,     // [T, hidden_dim] BF16 (nullable)
    const float* __restrict__ shared_gate,       // [T] F32 pre-sigmoid (nullable)
    uint16_t* __restrict__ out,                  // [T, hidden_dim] BF16
    uint32_t hidden_dim, uint32_t scale_stride
) {
    uint32_t tid = threadIdx.x;
    uint32_t hwarp = tid >> 4;   // 0..7 (row within block)
    uint32_t hlane = tid & 15;   // 0..15 (each lane handles 2 blocks of 16 = 32 weights!)
    uint32_t row = blockIdx.x * 8 + hwarp;
    uint32_t t = blockIdx.y;

    __shared__ uint32_t sm_exp[8];
    __shared__ float sm_gs[8];
    __shared__ uint4 sm_inter[512]; // 8 * 64 uint4s = 8 KB

    if (tid < 8u) {
        uint32_t e = (uint32_t)expert_ids[t * 8u + tid];
        sm_exp[tid] = e;
        sm_gs[tid] = down_gscale[e] * expert_weights[t * 8u + tid];
    }
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter) + (uint64_t)t * 512u;
    sm_inter[moe_vector_slot(tid)]        = __ldg(inter_u4 + tid);
    sm_inter[moe_vector_slot(tid + 128u)] = __ldg(inter_u4 + tid + 128u);
    sm_inter[moe_vector_slot(tid + 256u)] = __ldg(inter_u4 + tid + 256u);
    sm_inter[moe_vector_slot(tid + 384u)] = __ldg(inter_u4 + tid + 384u);
    __syncthreads();

    if (row >= hidden_dim) return;

    uint64_t exp_q_stride = (uint64_t)hidden_dim * 256ULL;

    float total_acc = 0.0f;
    #pragma unroll
    for (uint32_t slot = 0; slot < 8u; ++slot) {
        uint32_t expert = sm_exp[slot];
        float gs = sm_gs[slot];
        const uint4* q_row = reinterpret_cast<const uint4*>(down_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)row * 256ULL);

        uint4 wv = __ldg(q_row + hlane);
        float s0, s1;
        fp8x2_to_f32x2(down_scale_pair(down_scales, expert * hidden_dim + row, hlane, scale_stride), s0, s1);

        uint32_t sm_off = slot * 64u + hlane * 4u;
        float e0 = dot_fp4_block16_reg(wv.x, wv.y, sm_inter[moe_vector_slot(sm_off + 0u)], sm_inter[moe_vector_slot(sm_off + 1u)]);
        float e1 = dot_fp4_block16_reg(wv.z, wv.w, sm_inter[moe_vector_slot(sm_off + 2u)], sm_inter[moe_vector_slot(sm_off + 3u)]);
        // Reduce per-slot before summing across slots -> BIT-EXACT match with grouped MoE down kernel!
        float slot_acc = fmaf(e0, s0, e1 * s1) * gs;
        slot_acc += __shfl_xor_sync(0xffffffffu, slot_acc, 8);
        slot_acc += __shfl_xor_sync(0xffffffffu, slot_acc, 4);
        slot_acc += __shfl_xor_sync(0xffffffffu, slot_acc, 2);
        slot_acc += __shfl_xor_sync(0xffffffffu, slot_acc, 1);
        total_acc += slot_acc;
    }

    if (hlane == 0u) {
        if (shared_out != nullptr) {
            float sg = sigmoidf_fast(shared_gate[t]);
            float sh = bf16_to_f32(__ldg(shared_out + (uint64_t)t * hidden_dim + row));
            total_acc = fmaf(sg, sh, total_acc);
        }
        out[(uint64_t)t * hidden_dim + row] = f32_to_bf16(total_acc);
    }
}

/// Fused HC Residual Inject-Add + Next HC RMSNorm (0-centered, 1+w) in ONE uint4 (8xBF16) pass!
/// Bit-exact match to `hc_inject_add_bf16` followed by `qwen4_rmsnorm_bf16` for hidden_dim == 2048.
/// Launch: grid=(hc_count, T, 1), block=(256, 1, 1).
extern "C" __global__ void hc_inject_add_rmsnorm_bf16(
    uint16_t* __restrict__ hyper_states,       // [T, 4, 2048] in-place updated!
    const uint16_t* __restrict__ block_out,    // [T, 2048]
    const float* __restrict__ inject_logits,   // [T, 4]
    const uint16_t* __restrict__ next_norm_w,  // [4, 2048] (or [2048] if weight_shared)
    uint16_t* __restrict__ hc_normed_out,      // [T, 4, 2048]
    uint32_t hc_count, uint32_t weight_shared, float eps
) {
    uint32_t s = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;
    uint32_t warp = tid >> 5;

    uint64_t st_u4_off = (uint64_t)(t * hc_count + s) * 256ULL;
    uint4* h_u4 = reinterpret_cast<uint4*>(hyper_states) + st_u4_off;
    const uint4* b_u4 = reinterpret_cast<const uint4*>(block_out) + (uint64_t)t * 256ULL;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(next_norm_w) + (weight_shared ? 0ULL : (uint64_t)s * 256ULL);
    uint4* o_u4 = reinterpret_cast<uint4*>(hc_normed_out) + st_u4_off;

    float inj_w = 2.0f * sigmoidf_fast(inject_logits[t * hc_count + s] / (float)hc_count);
    uint4 hv = h_u4[tid];
    uint4 bv = __ldg(b_u4 + tid);

    // Compute exact BF16-rounded updated hyper_state elements
    uint16_t u0 = f32_to_bf16(fmaf(__uint_as_float(bv.x << 16),         inj_w, __uint_as_float(hv.x << 16)));
    uint16_t u1 = f32_to_bf16(fmaf(__uint_as_float(bv.x & 0xFFFF0000u), inj_w, __uint_as_float(hv.x & 0xFFFF0000u)));
    uint16_t u2 = f32_to_bf16(fmaf(__uint_as_float(bv.y << 16),         inj_w, __uint_as_float(hv.y << 16)));
    uint16_t u3 = f32_to_bf16(fmaf(__uint_as_float(bv.y & 0xFFFF0000u), inj_w, __uint_as_float(hv.y & 0xFFFF0000u)));
    uint16_t u4 = f32_to_bf16(fmaf(__uint_as_float(bv.z << 16),         inj_w, __uint_as_float(hv.z << 16)));
    uint16_t u5 = f32_to_bf16(fmaf(__uint_as_float(bv.z & 0xFFFF0000u), inj_w, __uint_as_float(hv.z & 0xFFFF0000u)));
    uint16_t u6 = f32_to_bf16(fmaf(__uint_as_float(bv.w << 16),         inj_w, __uint_as_float(hv.w << 16)));
    uint16_t u7 = f32_to_bf16(fmaf(__uint_as_float(bv.w & 0xFFFF0000u), inj_w, __uint_as_float(hv.w & 0xFFFF0000u)));

    uint4 hv_new;
    hv_new.x = pack_bf16x2_u16(u0, u1);
    hv_new.y = pack_bf16x2_u16(u2, u3);
    hv_new.z = pack_bf16x2_u16(u4, u5);
    hv_new.w = pack_bf16x2_u16(u6, u7);
    h_u4[tid] = hv_new;

    float f0 = bf16_to_f32(u0), f1 = bf16_to_f32(u1);
    float f2 = bf16_to_f32(u2), f3 = bf16_to_f32(u3);
    float f4 = bf16_to_f32(u4), f5 = bf16_to_f32(u5);
    float f6 = bf16_to_f32(u6), f7 = bf16_to_f32(u7);

    float sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3 + f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7;
    __shared__ float sm[8];
    float ws = warp_reduce_sum(sq);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sm[0];

    uint4 nw = __ldg(w_u4 + tid);
    uint4 ov;
    ov.x = pack_bf16x2_u16(f32_to_bf16(f0 * inv * (1.0f + __uint_as_float(nw.x << 16))),
                           f32_to_bf16(f1 * inv * (1.0f + __uint_as_float(nw.x & 0xFFFF0000u))));
    ov.y = pack_bf16x2_u16(f32_to_bf16(f2 * inv * (1.0f + __uint_as_float(nw.y << 16))),
                           f32_to_bf16(f3 * inv * (1.0f + __uint_as_float(nw.y & 0xFFFF0000u))));
    ov.z = pack_bf16x2_u16(f32_to_bf16(f4 * inv * (1.0f + __uint_as_float(nw.z << 16))),
                           f32_to_bf16(f5 * inv * (1.0f + __uint_as_float(nw.z & 0xFFFF0000u))));
    ov.w = pack_bf16x2_u16(f32_to_bf16(f6 * inv * (1.0f + __uint_as_float(nw.w << 16))),
                           f32_to_bf16(f7 * inv * (1.0f + __uint_as_float(nw.w & 0xFFFF0000u))));
    o_u4[tid] = ov;
}

/// High-BW Blackwell Skinny-M BF16 GEMM (T = 1..8) with K_TILE=512 SMEM x-reuse & zero spills!
/// 4 warps/block = 4 output rows/block -> 512 blocks for M=2048 (3.01 blocks/SM on 170-SM RTX 5090!).
/// Requires K % 512 == 0 and 1 <= T <= 8.
template <int T_STATIC, bool OUT_F32>
__device__ __forceinline__ void bf16_gemm_skinny_impl(
    const uint4* __restrict__ w_u4,
    const uint4* __restrict__ x_u4,
    uint4 sm_x[8][64],
    void* __restrict__ y_out,
    uint32_t m, uint32_t k_u4, uint32_t t_cnt, float scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31;
    uint32_t row = blockIdx.x * 4u + warp;

    const uint4* w_row = (row < m) ? (w_u4 + (uint64_t)row * k_u4) : w_u4;
    float acc[T_STATIC];
    #pragma unroll
    for (int ti = 0; ti < T_STATIC; ++ti) acc[ti] = 0.0f;

    uint32_t total_load = t_cnt * 64u;
    for (uint32_t k0 = 0; k0 < k_u4; k0 += 64u) {
        for (uint32_t i = tid; i < total_load; i += 128u) {
            uint32_t ti = i >> 6;
            uint32_t kk = i & 63u;
            sm_x[ti][kk] = __ldg(x_u4 + (uint64_t)ti * k_u4 + k0 + kk);
        }
        __syncthreads();

        if (row < m) {
            uint4 w0 = __ldg(w_row + k0 + lane);
            uint4 w1 = __ldg(w_row + k0 + lane + 32u);
            #pragma unroll
            for (int ti = 0; ti < T_STATIC; ++ti) {
                if (ti < (int)t_cnt) {
                    acc[ti] = fma_bf16x8(w0, sm_x[ti][lane], acc[ti]);
                    acc[ti] = fma_bf16x8(w1, sm_x[ti][lane + 32u], acc[ti]);
                }
            }
        }
        __syncthreads();
    }

    if (row >= m) return;
    #pragma unroll
    for (int ti = 0; ti < T_STATIC; ++ti) {
        if (ti < (int)t_cnt) {
            float sum = warp_reduce_sum(acc[ti]) * scale;
            if (lane == 0u) {
                if (OUT_F32) {
                    reinterpret_cast<float*>(y_out)[(uint64_t)(uint32_t)ti * m + row] = sum;
                } else {
                    reinterpret_cast<uint16_t*>(y_out)[(uint64_t)(uint32_t)ti * m + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

/// Launch: grid=((M + 3) / 4, 1, 1), block=(128, 1, 1). Requires K % 512 == 0 and 1 <= T <= 8.
extern "C" __global__ void bf16_gemm_skinny_bf16(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    uint32_t m, uint32_t k, uint32_t t_cnt, float scale
) {
    __shared__ uint4 sm_x[8][64];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint32_t k_u4 = k >> 3;
    if (t_cnt == 1u) {
        bf16_gemm_skinny_impl<1, false>(w_u4, x_u4, sm_x, y, m, k_u4, 1u, scale);
    } else if (t_cnt == 8u) {
        bf16_gemm_skinny_impl<8, false>(w_u4, x_u4, sm_x, y, m, k_u4, 8u, scale);
    } else if (t_cnt == 4u) {
        bf16_gemm_skinny_impl<4, false>(w_u4, x_u4, sm_x, y, m, k_u4, 4u, scale);
    } else if (t_cnt == 2u) {
        bf16_gemm_skinny_impl<2, false>(w_u4, x_u4, sm_x, y, m, k_u4, 2u, scale);
    } else {
        bf16_gemm_skinny_impl<8, false>(w_u4, x_u4, sm_x, y, m, k_u4, t_cnt, scale);
    }
}

/// Launch: grid=((M + 3) / 4, 1, 1), block=(128, 1, 1). Requires K % 512 == 0 and 1 <= T <= 8.
extern "C" __global__ void bf16_gemm_skinny_f32(
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    uint32_t m, uint32_t k, uint32_t t_cnt, float scale
) {
    __shared__ uint4 sm_x[8][64];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint32_t k_u4 = k >> 3;
    if (t_cnt == 1u) {
        bf16_gemm_skinny_impl<1, true>(w_u4, x_u4, sm_x, y, m, k_u4, 1u, scale);
    } else if (t_cnt == 8u) {
        bf16_gemm_skinny_impl<8, true>(w_u4, x_u4, sm_x, y, m, k_u4, 8u, scale);
    } else if (t_cnt == 4u) {
        bf16_gemm_skinny_impl<4, true>(w_u4, x_u4, sm_x, y, m, k_u4, 4u, scale);
    } else if (t_cnt == 2u) {
        bf16_gemm_skinny_impl<2, true>(w_u4, x_u4, sm_x, y, m, k_u4, 2u, scale);
    } else {
        bf16_gemm_skinny_impl<8, true>(w_u4, x_u4, sm_x, y, m, k_u4, t_cnt, scale);
    }
}

// Lossless BF16 decode cache. One warp covers 256 consecutive weights. A tile
// with an exponent span <= 15 needs 12 bits per value (sign, four exponent
// bits and all seven mantissa bits) and a one-byte base exponent. Wider tiles
// are marked 255 and read from the original matrix, which cuBLAS still uses.
// Each 384-byte tile is two coalesced planes: 32 uint2 and 32 uint32_t.
extern "C" __global__ void pack_bf16_tiles(
    const uint4* __restrict__ src, uint32_t* __restrict__ packed,
    uint32_t* __restrict__ fallback_count, uint32_t tiles
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tile = i >> 5, lane = i & 31;
    if (tile >= tiles) return;
    uint4 v = __ldg(src + i);
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t lo = 255, hi = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a = (words[j] >> 7) & 255u, b = (words[j] >> 23) & 255u;
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
    }
    lo = min(240u, __reduce_min_sync(0xffffffffu, lo));
    hi = __reduce_max_sync(0xffffffffu, hi);
    bool raw = hi - lo > 15u;
    if (lane == 0) {
        reinterpret_cast<uint8_t*>(packed + tiles * 96u)[tile] = raw ? 255 : (uint8_t)lo;
        if (raw) atomicAdd(fallback_count, 1u);
    }
    if (raw) return;
    uint32_t bias = lo * 0x00800080u;
    uint32_t a = v.x - bias, b = v.y - bias, c = v.z - bias, d = v.w - bias;
    uint32_t* dst = packed + tile * 96u;
    uint2 low = {__byte_perm(a, b, 0x6420), __byte_perm(c, d, 0x6420)};
    reinterpret_cast<uint2*>(dst)[lane] = low;
    // Four sign bits and four 3-bit exponent fields fill alternating
    // nibbles. Rotating the second half makes decoding just PRMT/AND/ADD.
    uint32_t high0 = __byte_perm(a, b, 0x7531) & 0x87878787u;
    uint32_t high1 = __byte_perm(c, d, 0x7531) & 0x87878787u;
    dst[64u + lane] = high0 | __funnelshift_l(high1, high1, 4);
}

// The head only needs rankings for greedy decode. Screen it with a compact
// row index and recompute every possible winner in the original BF16 order.
// Each warp handles one 2048-element output row. The index stores 2048
// six-bit signed values per row followed by (scale, error bound) for the whole table.
extern "C" __global__ void build_head_index(
    const uint16_t* __restrict__ w, uint2* __restrict__ index, uint32_t m
) {
    uint32_t lane = threadIdx.x & 31u, row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint16_t* src = w + row * 2048u;
    uint32_t peak = 0;
    #pragma unroll
    for (int i = 0; i < 64; ++i) peak = max(peak, (uint32_t)src[i * 32 + lane] & 0x7fffu);
    peak = __reduce_max_sync(0xffffffffu, peak);
    float maxw = bf16_to_f32((uint16_t)peak);
    bool safe = maxw < 1e10f;
    float scale = safe ? fmaxf(maxw / 31.0f, 1e-25f) : 1.0f;
    float norm = 0, residual = 0;
    #pragma unroll 4
    for (int i = 0; i < 8; ++i) {
        uint64_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val = bf16_to_f32(src[(i * 32 + lane) * 8 + j]);
            int q = safe ? min(31, max(-31, __float2int_rn(val / scale))) : 0;
            packed |= (uint64_t)(q & 63) << (6 * j);
            float err = fmaf(-scale, (float)q, val);
            residual = fmaf(err, err, residual);
            norm = fmaf(val, val, norm);
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(index) + row * 384u + i * 48u;
        dst[lane] = (uint32_t)packed;
        reinterpret_cast<uint16_t*>(dst + 32u)[lane] = (uint16_t)(packed >> 32);
    }
    float err = sqrtf(warp_reduce_sum(residual));
    float len = sqrtf(warp_reduce_sum(norm));
    if (lane == 0) {
        // Cauchy-Schwarz bounds the residual dot by err * ||x||. Both dot
        // orders have <= 70 FP32 rounding steps per term (gamma_70 < 4.2e-6).
        // Pad the norms, reductions, scale and subnormal terms conservatively.
        float2 meta = {scale, safe ? (1.001f * err + 0.0001f * len + 1e-15f) : 1e30f};
        reinterpret_cast<float2*>(index + m * 192u)[row] = meta;
    }
}

template<int T>
__device__ __forceinline__ void project_head_index(
    const uint2* __restrict__ index, const uint4* __restrict__ x, float* __restrict__ scores,
    uint32_t m, uint32_t t
) {
    uint32_t lane = threadIdx.x & 31u, row = blockIdx.x * 4u + (threadIdx.x >> 5);
    float sums[T] = {};
    #pragma unroll 4
    for (int i = 0; i < 8; ++i) {
        uint32_t off = i * 32 + lane;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(index) + row * 384u + i * 48u;
        uint32_t lo = __ldg(src + lane);
        uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(src + 32u) + lane);
        float weights[8];
        #pragma unroll
        for (int j = 0; j < 5; ++j) weights[j] = (float)((int32_t)(lo << (26 - j * 6)) >> 26);
        weights[5] = (float)((int32_t)((lo >> 30 | hi << 2) << 26) >> 26);
        weights[6] = (float)((int32_t)(hi << 22) >> 26);
        weights[7] = (float)((int32_t)(hi << 16) >> 26);
        #pragma unroll
        for (int r = 0; r < T; ++r) {
            if (r < (int)t) {
                uint4 xv = __ldg(x + r * 256 + off);
                uint32_t a[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sums[r] = fmaf(weights[2*j], __uint_as_float(a[j] << 16), sums[r]);
                    sums[r] = fmaf(weights[2*j+1], __uint_as_float(a[j] & 0xffff0000u), sums[r]);
                }
            }
        }
    }
    float scale = reinterpret_cast<const float2*>(index + m * 192u)[row].x;
    #pragma unroll
    for (int r = 0; r < T; ++r) {
        if (r < (int)t) {
            float v = warp_reduce_sum(sums[r]) * scale;
            if (lane == 0) scores[r * m + row] = v;
        }
    }
}

extern "C" __global__ void screen_head(
    const uint2* __restrict__ index, const uint4* __restrict__ x, float* __restrict__ scores,
    uint32_t m, uint32_t t
) {
    if (t == 1u) project_head_index<1>(index, x, scores, m, 1u);
    else if (t == 8u) project_head_index<8>(index, x, scores, m, 8u);
    else if (t == 4u) project_head_index<4>(index, x, scores, m, 4u);
    else project_head_index<8>(index, x, scores, m, t);
}

// The kth best score cannot be lower than the worst of any k distinct
// scores. Re-evaluate the index's choices with the original weights so
// one row with a large residual cannot loosen the cutoff for every row.
__device__ __forceinline__ float exact_head_dot(
    const uint4* __restrict__ raw, const uint4* __restrict__ x, uint32_t row, uint32_t lane
) {
    float acc = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t off = i * 32u + lane;
        acc = fma_bf16x8(__ldg(raw + row * 256u + off), __ldg(x + off), acc);
    }
    return __shfl_sync(0xffffffffu, warp_reduce_sum(acc), 0);
}

extern "C" __global__ void head_threshold(
    const uint4* __restrict__ raw, const uint4* __restrict__ x, const uint32_t* __restrict__ candidates,
    float2* __restrict__ bounds, uint32_t m, uint32_t k, uint64_t* __restrict__ steps
) {
    uint32_t r = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint4* data = x + r * 256u;
    uint4 xv = data[tid];
    float sum = warp_reduce_sum(fma_bf16x8(xv, xv, 0.0f));
    float lo = 1e35f;
    for (uint32_t j = warp; j < k; j += 8) {
        uint32_t v = candidates[r * k + j];
        float value = v < m ? exact_head_dot(raw, data, v, lane) : -__uint_as_float(0x7f800000u);
        lo = fminf(lo, value);
    }
    __shared__ float partial[8], lower[8];
    if (lane == 0) { partial[warp] = sum; lower[warp] = lo; }
    __syncthreads();
    if (tid >= 32) return;
    float xnorm = sqrtf(warp_reduce_sum(lane < 8 ? partial[lane] : 0.0f));
    xnorm = xnorm < 1e12f ? (xnorm * 1.001f + 1e-15f) : 1e30f;
    float cutoff = -warp_reduce_max(lane < 8 ? -lower[lane] : -1e35f);
    if (lane == 0) {
        float2 result = {xnorm, cutoff};
        bounds[r] = result;
        if (r == 0) { ++steps[0]; steps[1] += gridDim.x * k; }
    }
}

extern "C" __global__ void refine_head(
    const uint4* __restrict__ raw, const uint2* __restrict__ index, const uint4* __restrict__ x,
    float* __restrict__ scores, const float2* __restrict__ bounds,
    uint64_t* __restrict__ refined, uint32_t m
) {
    uint32_t col = blockIdx.x * 128u + threadIdx.x, r = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    float2 b = bounds[r];
    float err = reinterpret_cast<const float2*>(index + m * 192u)[col].y;
    float hi = fmaf(err, b.x, scores[r * m + col]);
    uint32_t mask = __ballot_sync(0xffffffffu, !(hi < b.y) || b.x >= 1e29f || err >= 1e29f);
    float result = -__uint_as_float(0x7f800000u);
    if (lane == 0 && mask) atomicAdd(refined, (uint64_t)__popc(mask));
    while (mask) {
        uint32_t l = __ffs(mask) - 1, row = (col & ~31u) + l;
        float value = exact_head_dot(raw, x + r * 256u, row, lane);
        if (lane == l) result = value;
        mask &= mask - 1;
    }
    scores[r * m + col] = result;
}

// Preserve the exact per-lane FMA order and warp reduction of the uncompressed
// skinny GEMM. All supported matrices have complete four-row blocks.
template <int T>
__device__ __forceinline__ void packed_bf16_accumulate(
    float (&acc)[T], uint4 w, const uint4* __restrict__ x,
    uint32_t n, uint32_t i, uint32_t lane, uint32_t t
) {
    #pragma unroll
    for (int j = 0; j < T; ++j) {
        if (j < (int)t) {
            acc[j] = fma_bf16x8(w, __ldg(x + (j * n + i) * 32u + lane), acc[j]);
        }
    }
}

template <int T>
__device__ __forceinline__ void packed_bf16_linear_impl(
    const uint4* __restrict__ raw, const uint32_t* __restrict__ packed,
    const uint4* __restrict__ x, void* __restrict__ y,
    uint32_t m, uint32_t k, uint32_t t, uint32_t out_f32, float scale, uint32_t block
) {
    uint32_t tid = threadIdx.x, lane = tid & 31u;
    uint32_t row = block * 4u + (tid >> 5);
    uint32_t n = k >> 8;
    const uint8_t* bases = reinterpret_cast<const uint8_t*>(packed + m * n * 96u);
    float acc[T] = {};
    if (k == 4096u) {
        // DeltaNet output rows contain 16 tiles. One aligned read covers
        // four bases. If all high bits are clear, none can be the 255
        // sentinel and the warp can issue the four reads without branching.
        const auto* meta = reinterpret_cast<const uint32_t*>(bases) + row * 4u;
        for (uint32_t i = 0; i < 16u; i += 4u) {
            uint32_t word = __ldg(meta + (i >> 2));
            if ((word & 0x80808080u) == 0u) {
                #pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    uint32_t base = (word >> (8u * b)) & 255u;
                    uint4 w = unpack_bf16_tile(packed, row * 16u + i + b, lane, base);
                    packed_bf16_accumulate(acc, w, x, 16u, i + b, lane, t);
                }
            } else {
                #pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    uint4 w = load_bf16_tile(raw, packed, bases, row * 16u + i + b, lane);
                    packed_bf16_accumulate(acc, w, x, 16u, i + b, lane, t);
                }
            }
        }
    } else {
        #pragma unroll 8
        for (uint32_t i = 0; i < n; ++i) {
            uint4 w = load_bf16_tile(raw, packed, bases, row * n + i, lane);
            packed_bf16_accumulate(acc, w, x, n, i, lane, t);
        }
    }
    #pragma unroll
    for (int j = 0; j < T; ++j) {
        if (j < (int)t) {
            float v = warp_reduce_sum(acc[j]) * scale;
            if (lane == 0) {
                if (out_f32) reinterpret_cast<float*>(y)[j * m + row] = v;
                else reinterpret_cast<uint16_t*>(y)[j * m + row] = f32_to_bf16(v);
            }
        }
    }
}

__device__ __forceinline__ void packed_bf16_linear_dispatch(
    const uint4* __restrict__ raw, const uint32_t* __restrict__ packed,
    const uint4* __restrict__ x, void* __restrict__ y,
    uint32_t m, uint32_t k, uint32_t t, uint32_t out_f32, float scale, uint32_t block
) {
    if (t == 1u) packed_bf16_linear_impl<1>(raw, packed, x, y, m, k, 1u, out_f32, scale, block);
    else if (t == 8u) packed_bf16_linear_impl<8>(raw, packed, x, y, m, k, 8u, out_f32, scale, block);
    else if (t == 4u) packed_bf16_linear_impl<4>(raw, packed, x, y, m, k, 4u, out_f32, scale, block);
    else packed_bf16_linear_impl<8>(raw, packed, x, y, m, k, t, out_f32, scale, block);
}

extern "C" __global__ void packed_bf16_linear(
    const uint4* __restrict__ raw, const uint32_t* __restrict__ packed,
    const uint4* __restrict__ x, void* __restrict__ y,
    uint32_t m, uint32_t k, uint32_t t, uint32_t out_f32, float scale
) {
    packed_bf16_linear_dispatch(raw, packed, x, y, m, k, t, out_f32, scale, blockIdx.x);
}

// Both DeltaNet inputs consume the same 2048 BF16 activations. Put the
// small A/B projection first so its last blocks overlap the large QKVZ read.
// Each 128-thread block handles the same eight partial sums as the original
// 256-thread small-M GEMV, in two rounds. The FP32 reduction tree is unchanged.
extern "C" __global__ void gdn_packed_input(
    const uint4* __restrict__ raw, const uint32_t* __restrict__ packed,
    const uint4* __restrict__ ab_weights, const uint4* __restrict__ x,
    uint16_t* __restrict__ qkvz, float* __restrict__ ab, uint32_t t
) {
    uint32_t block = blockIdx.x;
    if (block < 64u * t) {
        uint32_t lane = threadIdx.x & 31u;
        __shared__ float sums[8];
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < 256u; i += 128u) {
            uint4 wv = __ldg(ab_weights + (block & 63u) * 256u + i);
            uint4 xv = __ldg(x + (block >> 6) * 256u + i);
            float sum = warp_reduce_sum(accumulate_bf16x8_pairs(wv, xv, 0.0f));
            if (lane == 0u) sums[i >> 5] = sum;
        }
        __syncthreads();
        if (threadIdx.x < 32u) {
            float sum = warp_reduce_sum(lane < 8u ? sums[lane] : 0.0f);
            if (lane == 0u) ab[block] = sum;
        }
        return;
    }
    packed_bf16_linear_dispatch(raw, packed, x, qkvz, 12288u, 2048u, t, 0u, 1.0f, block - 64u * t);
}

// ============================================================================
// 9. v4 GB10 / RTX Spark N1X (sm_121a) Bandwidth-Optimal Kernels:
//    - Grouped / Deduplicated NVFP4 MoE (eliminates L2-evicted duplicate expert reads for T=2..8!)
//    - 4-Warp Split-R Zero-Spill Gated DeltaNet + Zero-Snapshot Replay-Commit (saves 480 MiB!)
// ============================================================================

// Prefill can route many more than eight tokens to the same expert. Pack
// consecutive tiles of up to eight pairs for each expert, keeping adjacent
// tiles close enough to reuse weights in L2. Every pair writes its original
// slot, so the order of the shared histogram updates cannot change any sums.
// One block, 256 threads. At most 256 tokens x 8 slots.
extern "C" __global__ void moe_build_expert_groups(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_count,
    uint16_t* __restrict__ group_pairs,
    uint32_t total_pairs,
    uint32_t* __restrict__ routed_experts
) {
    __shared__ uint32_t counts[256], offsets[256], warp_totals[8];
    __shared__ uint16_t ranks[2048];
    uint32_t tid = threadIdx.x;
    counts[tid] = 0;
    // Each new expert costs one tile, plus one for every eight extra pairs.
    uint32_t capacity = min(total_pairs, 224u + (total_pairs >> 3));
    for (uint32_t i = tid; i < capacity; i += 256u) group_count[i] = 0;
    __syncthreads();
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        ranks[p] = (uint16_t)atomicAdd(counts + expert_ids[p], 1u);
    }
    __syncthreads();

    uint32_t count = counts[tid], tiles = (count + 7u) >> 3;
    // Each half of this scan fits in 16 bits. Accumulate the number of
    // distinct experts in the same pass as the exclusive tile offsets.
    uint32_t entry = tiles + ((count != 0u) << 16);
    uint32_t prefix = scan_256(entry, warp_totals);
    if (routed_experts && tid == 255u) *routed_experts += (prefix + entry) >> 16;
    uint32_t offset = prefix & 0xffffu;
    offsets[tid] = offset;
    for (uint32_t j = 0; j < tiles; ++j) {
        group_expert[offset + j] = (int32_t)tid;
        group_count[offset + j] = min(8u, count - 8u * j);
    }
    __syncthreads();
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        group_pairs[8u * offsets[expert_ids[p]] + ranks[p]] = (uint16_t)p;
    }
}

template <int CNT_MAX>
__device__ __forceinline__ void nvfp4_moe_gate_up_grouped_impl(
    const uint4* __restrict__ x_u4,
    const uint16_t* __restrict__ pairs,
    const uint4* __restrict__ g_q,
    const uint4* __restrict__ u_q,
    const uint8_t* __restrict__ g_s,
    const uint8_t* __restrict__ u_s,
    float g_gscale, float u_gscale,
    uint16_t* __restrict__ out_inter,
    uint4 sm_x[8][128],
    uint32_t scale_stride, uint32_t ch, uint32_t cnt
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31;

    float g_acc[CNT_MAX];
    float u_acc[CNT_MAX];
    #pragma unroll
    for (int k = 0; k < CNT_MAX; ++k) { g_acc[k] = 0.0f; u_acc[k] = 0.0f; }

    uint32_t total_u4 = cnt * 128u;
    #pragma unroll
    for (uint32_t bp = 0u; bp < 2u; ++bp) {
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            uint32_t k = i >> 7;
            uint32_t kk = i & 127u;
            uint32_t tok = (uint32_t)(pairs[k] >> 3);
            sm_x[k][moe_vector_slot(kk)] = __ldg(x_u4 + (uint64_t)tok * 256u + bp * 128u + kk);
        }
        __syncthreads();

        uint32_t idx = lane + bp * 32u;
        uint4 gw = __ldg(g_q + idx);
        uint4 uw = __ldg(u_q + idx);
        float gs0, gs1, us0, us1;
        fp8x2_to_f32x2(expert_scale_pair(g_s, idx, scale_stride), gs0, gs1);
        fp8x2_to_f32x2(expert_scale_pair(u_s, idx, scale_stride), us0, us1);

        // Finish one 16-weight group across the tokens before decoding
        // the next. This bounds the live FP4 conversions per thread and
        // preserves each token's original pair of scaled FP32 additions.
        #pragma unroll
        for (int k = 0; k < CNT_MAX; ++k) {
            if (k < (int)cnt) {
                uint4 xa0 = sm_x[k][moe_vector_slot(lane * 4u + 0u)];
                uint4 xb0 = sm_x[k][moe_vector_slot(lane * 4u + 1u)];
                g_acc[k] = fmaf(dot_fp4_block16_reg(gw.x, gw.y, xa0, xb0), gs0, g_acc[k]);
                u_acc[k] = fmaf(dot_fp4_block16_reg(uw.x, uw.y, xa0, xb0), us0, u_acc[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < CNT_MAX; ++k) {
            if (k < (int)cnt) {
                uint4 xa1 = sm_x[k][moe_vector_slot(lane * 4u + 2u)];
                uint4 xb1 = sm_x[k][moe_vector_slot(lane * 4u + 3u)];
                g_acc[k] = fmaf(dot_fp4_block16_reg(gw.z, gw.w, xa1, xb1), gs1, g_acc[k]);
                u_acc[k] = fmaf(dot_fp4_block16_reg(uw.z, uw.w, xa1, xb1), us1, u_acc[k]);
            }
        }
        if (bp == 0) __syncthreads();
    }

    constexpr uint32_t group = 32 / CNT_MAX;
    float g_sum = warp_sum_rows(g_acc, lane) * g_gscale;
    float u_sum = warp_sum_rows(u_acc, lane) * u_gscale;
    uint32_t k = lane / group;
    if (lane % group == 0 && k < cnt) {
        out_inter[(uint64_t)pairs[k] * 512u + ch] = f32_to_bf16(siluf_fast(g_sum) * u_sum);
    }
}

/// Grouped NVFP4 MoE Gate/Up/SiLU: reads each unique expert's 1.125 MiB weights ONCE across all tokens sharing it!
/// 8 warps/block = 8 output channels/block -> halves SMEM x loads & block launches!
/// Launch: grid=(64, tile capacity, 1), block=(256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 3) nvfp4_moe_gate_up_silu_grouped(
    const uint16_t* __restrict__ x,              // [T, 2048] BF16
    const int32_t* __restrict__ group_expert,    // [tiles]
    const uint32_t* __restrict__ group_count,    // [tiles]
    const uint16_t* __restrict__ group_pairs,    // [tiles * 8]
    const uint8_t* __restrict__ gate_up_fp4,     // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_scales,  // [256, 1024, 128]
    const float* __restrict__ gate_up_gscale,    // [256, 2]
    uint16_t* __restrict__ out_inter,            // [T * 8, 512] BF16
    uint32_t scale_stride
) {
    uint32_t g = blockIdx.y;
    uint32_t cnt = group_count[g];
    if (cnt == 0u) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t ch = blockIdx.x * 8u + warp;
    uint32_t expert = (uint32_t)group_expert[g];

    const uint16_t* pairs = group_pairs + g * 8u;
    __shared__ uint4 sm_x[8][128];
    float g_gscale = gate_up_gscale[expert * 2u];
    float u_gscale = gate_up_gscale[expert * 2u + 1u];

    const uint64_t exp_q_stride = 1024ULL * 1024ULL;
    const uint4* g_q = reinterpret_cast<const uint4*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)ch * 1024ULL);
    const uint4* u_q = reinterpret_cast<const uint4*>(gate_up_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)(512u + ch) * 1024ULL);
    const uint8_t* g_s = gate_up_scales + (expert * 1024u + ch) * scale_stride;
    const uint8_t* u_s = g_s + 512u * scale_stride;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    if (cnt == 1u) {
        nvfp4_moe_gate_up_grouped_impl<1>(x_u4, pairs, g_q, u_q, g_s, u_s, g_gscale, u_gscale, out_inter, sm_x, scale_stride, ch, 1u);
    } else if (cnt == 2u) {
        nvfp4_moe_gate_up_grouped_impl<2>(x_u4, pairs, g_q, u_q, g_s, u_s, g_gscale, u_gscale, out_inter, sm_x, scale_stride, ch, 2u);
    } else if (cnt <= 4u) {
        nvfp4_moe_gate_up_grouped_impl<4>(x_u4, pairs, g_q, u_q, g_s, u_s, g_gscale, u_gscale, out_inter, sm_x, scale_stride, ch, cnt);
    } else {
        nvfp4_moe_gate_up_grouped_impl<8>(x_u4, pairs, g_q, u_q, g_s, u_s, g_gscale, u_gscale, out_inter, sm_x, scale_stride, ch, cnt);
    }
}

template <int CNT_MAX>
__device__ __forceinline__ void nvfp4_moe_down_grouped_impl(
    const uint4 sm_inter[8][64],
    const uint16_t sm_pairs[8],
    const float sm_gs[8],
    uint4 wv, float s0, float s1,
    float* __restrict__ partial_out,
    uint32_t row, uint32_t hidden_dim, uint32_t cnt
) {
    uint32_t hlane = threadIdx.x & 15u;
    // The staging step pads short groups to CNT_MAX with a valid pair.
    // Every lane can do the same work. Only real pairs publish results.
    const uint32_t off = hlane * 4u;
    float acc[CNT_MAX];
    #pragma unroll
    for (int k = 0; k < CNT_MAX; ++k) {
        acc[k] = dot_fp4_block16_reg(wv.x, wv.y, sm_inter[k][moe_vector_slot(off)], sm_inter[k][moe_vector_slot(off + 1u)]);
    }
    #pragma unroll
    for (int k = 0; k < CNT_MAX; ++k) {
        float e1 = dot_fp4_block16_reg(wv.z, wv.w, sm_inter[k][moe_vector_slot(off + 2u)], sm_inter[k][moe_vector_slot(off + 3u)]);
        acc[k] = fmaf(acc[k], s0, e1 * s1) * sm_gs[k];
    }
    constexpr uint32_t group = 16 / CNT_MAX;
    float sum = warp_sum_rows<CNT_MAX, 16>(acc, hlane);
    uint32_t k = hlane / group;
    if (hlane % group == 0 && k < cnt)
        partial_out[(uint64_t)sm_pairs[k] * hidden_dim + row] = sum;
}

// Blocks own 16 rows and walk the compact list of expert tiles. The grid
// can be smaller than the worst-case capacity, even during graph replay.
// A zero count ends the list. A full list has no sentinel.
extern "C" __global__ void __launch_bounds__(256, 5) nvfp4_moe_down_grouped(
    const uint16_t* __restrict__ inter,          // [T * 8, 512] BF16
    const int32_t* __restrict__ group_expert,    // [tiles]
    const uint32_t* __restrict__ group_count,    // [tiles]
    const uint16_t* __restrict__ group_pairs,    // [tiles * 8]
    const float* __restrict__ expert_weights,    // [T * 8]
    const uint8_t* __restrict__ down_fp4,        // [256, 2048, 256]
    const uint8_t* __restrict__ down_scales,     // [256, 2048, 32]
    const float* __restrict__ down_gscale,       // [256]
    float* __restrict__ partial_out,             // [T * 8, 2048] F32
    uint32_t hidden_dim, uint32_t capacity, uint32_t scale_stride
) {
    uint32_t tid = threadIdx.x;
    uint32_t hlane = tid & 15u;
    uint32_t row = blockIdx.x * 16u + (tid >> 4);
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);

    __shared__ uint16_t sm_pairs[8];
    __shared__ float sm_gs[8];
    __shared__ uint4 sm_inter[8][64];

    for (uint32_t g = blockIdx.y; g < capacity; g += gridDim.y) {
        uint32_t cnt = group_count[g];
        if (cnt == 0u) return;
        // All warps must finish reading the previous tile before reuse.
        if (g >= gridDim.y) __syncthreads();
        uint32_t expert = (uint32_t)group_expert[g];
        uint32_t slots = cnt > 4u ? 8u : (cnt == 3u ? 4u : cnt);
        const uint16_t* pairs = group_pairs + g * 8u;
        if (tid < slots) {
            uint16_t p = pairs[tid < cnt ? tid : 0u];
            sm_pairs[tid] = p;
            sm_gs[tid] = down_gscale[expert] * expert_weights[p];
        }
        for (uint32_t i = tid; i < slots * 64u; i += 256u) {
            uint32_t k = i >> 6;
            uint32_t kk = i & 63u;
            uint32_t pair = pairs[k < cnt ? k : 0u];
            sm_inter[k][moe_vector_slot(kk)] = __ldg(inter_u4 + pair * 64u + kk);
        }
        __syncthreads();
        if (row >= hidden_dim) continue;

        const uint64_t exp_q_stride = (uint64_t)hidden_dim * 256ULL;
        const uint4* q_row = reinterpret_cast<const uint4*>(down_fp4 + (uint64_t)expert * exp_q_stride + (uint64_t)row * 256ULL);

        uint4 wv = __ldg(q_row + hlane);
        float s0, s1;
        fp8x2_to_f32x2(down_scale_pair(down_scales, expert * hidden_dim + row, hlane, scale_stride), s0, s1);

        if (cnt == 1u) {
            nvfp4_moe_down_grouped_impl<1>(sm_inter, sm_pairs, sm_gs, wv, s0, s1, partial_out, row, hidden_dim, 1u);
        } else if (cnt == 2u) {
            nvfp4_moe_down_grouped_impl<2>(sm_inter, sm_pairs, sm_gs, wv, s0, s1, partial_out, row, hidden_dim, 2u);
        } else if (cnt <= 4u) {
            nvfp4_moe_down_grouped_impl<4>(sm_inter, sm_pairs, sm_gs, wv, s0, s1, partial_out, row, hidden_dim, cnt);
        } else {
            nvfp4_moe_down_grouped_impl<8>(sm_inter, sm_pairs, sm_gs, wv, s0, s1, partial_out, row, hidden_dim, cnt);
        }
    }
}

/// Bit-exact FP32 reduction across top-8 slots + gated shared expert addition (reads <= 512 KB hot from L2!).
/// Launch: grid=(hidden_dim / 256, T, 1), block=(256, 1, 1).
extern "C" __global__ void moe_sum_slots_shared(
    const float* __restrict__ partial_out,    // [T * 8, hidden_dim] F32
    const uint16_t* __restrict__ shared_out,  // [T, hidden_dim] BF16 (nullable)
    const float* __restrict__ shared_gate,    // [T] F32 (nullable)
    uint16_t* __restrict__ out,               // [T, hidden_dim] BF16
    uint32_t hidden_dim
) {
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= hidden_dim) return;
    uint32_t t = blockIdx.y;
    const float* base = partial_out + (uint64_t)(t * 8u) * hidden_dim + row;
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        sum += base[(uint64_t)s * hidden_dim];
    }
    if (shared_out != nullptr) {
        float sg = sigmoidf_fast(shared_gate[t]);
        float sh = bf16_to_f32(__ldg(shared_out + (uint64_t)t * hidden_dim + row));
        sum = fmaf(sg, sh, sum);
    }
    out[(uint64_t)t * hidden_dim + row] = f32_to_bf16(sum);
}

/// 4-Warp Split-R High-Occupancy Gated DeltaNet Stage 1 (ONLY 32 registers/thread for s_col -> ZERO spills, 4x occupancy!).
/// Supports zero-snapshot verify (`read_only_state == 1`: leaves `state` untouched and writes 0 snapshot bytes!).
/// Launch: grid=(32, 4, 1), block=(32, 4, 1).
extern "C" __global__ void gated_deltanet_split4_fast(
    const uint16_t* __restrict__ qkv,      // [T, 8192]
    const float* __restrict__ ab,          // [T, 64]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    float* __restrict__ state,             // [32, 128, 128]
    float* __restrict__ o_raw,             // [T, 32, 128] F32
    uint32_t t_len, uint32_t read_only_state
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y;
    uint32_t lane = threadIdx.x; // 0..31
    uint32_t wr = threadIdx.y;   // 0..3 (owns rows wr*32 .. wr*32+31)
    uint32_t h_k = h_v >> 1;
    uint32_t j = j_tile * 32u + lane;
    uint32_t r0 = wr * 32u;

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);
    const float q_scale = 0.08838834764831845f;

    float* s_base = state + (uint64_t)h_v * 128ULL * 128ULL + j;
    float s_col[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_col[i] = s_base[(r0 + (uint32_t)i) * 128u];
    }

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sm_qnorm[4];
    __shared__ float sm_knorm[4];
    __shared__ float sm_red[4][32];

    for (uint32_t t = 0u; t < t_len; ++t) {
        uint64_t qkv_base = (uint64_t)t * 8192ULL;
        uint32_t idx = r0 + lane;
        float qr = bf16_to_f32(__ldg(qkv + qkv_base + h_k * 128u + idx));
        float kr = bf16_to_f32(__ldg(qkv + qkv_base + 2048u + h_k * 128u + idx));

        float qw = warp_reduce_sum(qr * qr);
        float kw = warp_reduce_sum(kr * kr);
        if (lane == 0u) {
            sm_qnorm[wr] = qw;
            sm_knorm[wr] = kw;
        }
        __syncthreads();
        float q_inv = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * q_scale;
        float k_inv = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sq[idx] = qr * q_inv;
        sk[idx] = kr * k_inv;
        __syncthreads();

        float v_t = bf16_to_f32(__ldg(qkv + qkv_base + 4096u + h_v * 128u + j));
        float a_t = ab[(uint64_t)t * 64u + h_v];
        float b_t = ab[(uint64_t)t * 64u + 32u + h_v];
        float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
        float beta_t = sigmoidf_fast(b_t);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float sr = s_col[i] * decay_t;
            s_col[i] = sr;
            kv_part = fmaf(sr, sk[r0 + (uint32_t)i], kv_part);
        }
        sm_red[wr][lane] = kv_part;
        __syncthreads();
        float kv_mem = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
        float delta = (v_t - kv_mem) * beta_t;

        float o_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float sr = fmaf(sk[r0 + (uint32_t)i], delta, s_col[i]);
            s_col[i] = sr;
            o_part = fmaf(sr, sq[r0 + (uint32_t)i], o_part);
        }
        sm_red[wr][lane] = o_part;
        __syncthreads();
        if (wr == 0u) {
            o_raw[(uint64_t)(t * 32u + h_v) * 128u + j] = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
        }
        __syncthreads();
    }

    if (read_only_state == 0u) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_base[(r0 + (uint32_t)i) * 128u] = s_col[i];
        }
    }
}

/// Single-Kernel Fused Replay-Commit across ALL 30 Gated DeltaNet layers (saves 480 MiB VRAM & 472 MiB DRAM traffic/step!).
/// Replays exact FP32 recurrence for `committed_count` (1..8) accepted tokens directly into `state_ptrs[li]`!
/// Launch: grid=(32, 4, 30), block=(32, 4, 1).
extern "C" __global__ void commit_gdn_replay_all30(
    const uint64_t* __restrict__ state_ptrs,   // [30] -> each [32, 128, 128] F32
    const uint64_t* __restrict__ qkv_ptrs,     // [30] -> each [8, 8192] BF16
    const uint64_t* __restrict__ ab_ptrs,      // [30] -> each [8, 64] F32
    const uint64_t* __restrict__ a_log_ptrs,   // [30] -> each [32] BF16
    const uint64_t* __restrict__ dt_bias_ptrs, // [30] -> each [32] BF16
    uint32_t committed_count
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y;
    uint32_t li = blockIdx.z;
    uint32_t lane = threadIdx.x;
    uint32_t wr = threadIdx.y;
    uint32_t h_k = h_v >> 1;
    uint32_t j = j_tile * 32u + lane;
    uint32_t r0 = wr * 32u;

    float* state = reinterpret_cast<float*>(state_ptrs[li]);
    const uint16_t* qkv = reinterpret_cast<const uint16_t*>(qkv_ptrs[li]);
    const float* ab = reinterpret_cast<const float*>(ab_ptrs[li]);
    const uint16_t* a_log = reinterpret_cast<const uint16_t*>(a_log_ptrs[li]);
    const uint16_t* dt_bias = reinterpret_cast<const uint16_t*>(dt_bias_ptrs[li]);

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);

    float* s_base = state + (uint64_t)h_v * 128ULL * 128ULL + j;
    float s_col[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_col[i] = s_base[(r0 + (uint32_t)i) * 128u];
    }

    __shared__ float sk[128];
    __shared__ float sm_knorm[4];
    __shared__ float sm_red[4][32];

    for (uint32_t t = 0u; t < committed_count; ++t) {
        uint64_t qkv_base = (uint64_t)t * 8192ULL;
        uint32_t idx = r0 + lane;
        float kr = bf16_to_f32(__ldg(qkv + qkv_base + 2048u + h_k * 128u + idx));
        float kw = warp_reduce_sum(kr * kr);
        if (lane == 0u) sm_knorm[wr] = kw;
        __syncthreads();
        float k_inv = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sk[idx] = kr * k_inv;
        __syncthreads();

        float v_t = bf16_to_f32(__ldg(qkv + qkv_base + 4096u + h_v * 128u + j));
        float a_t = ab[(uint64_t)t * 64u + h_v];
        float b_t = ab[(uint64_t)t * 64u + 32u + h_v];
        float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
        float beta_t = sigmoidf_fast(b_t);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float sr = s_col[i] * decay_t;
            s_col[i] = sr;
            kv_part = fmaf(sr, sk[r0 + (uint32_t)i], kv_part);
        }
        sm_red[wr][lane] = kv_part;
        __syncthreads();
        float kv_mem = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
        float delta = (v_t - kv_mem) * beta_t;

        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_col[i] = fmaf(sk[r0 + (uint32_t)i], delta, s_col[i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_base[(r0 + (uint32_t)i) * 128u] = s_col[i];
    }
}

/// 4-Warp Split-R High-Occupancy Batched Gated DeltaNet Stage 1 (B independent sequence slots).
/// Launch: grid=(32, 4, B), block=(32, 4, 1).
extern "C" __global__ void gated_deltanet_batched_fast(
    const uint16_t* __restrict__ qkv,         // [B, 8192]
    const float* __restrict__ ab,             // [B, 64]
    const uint16_t* __restrict__ a_log,       // [32]
    const uint16_t* __restrict__ dt_bias,     // [32]
    const uint64_t* __restrict__ state_ptrs,  // [B] -> each [32, 128, 128] F32
    float* __restrict__ o_raw                 // [B, 32, 128] F32
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t lane = threadIdx.x;
    uint32_t wr = threadIdx.y;
    uint32_t h_k = h_v >> 1;
    uint32_t j = j_tile * 32u + lane;
    uint32_t r0 = wr * 32u;

    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);
    const float q_scale = 0.08838834764831845f;

    float* s_base = reinterpret_cast<float*>(state_ptrs[b]) + (uint64_t)h_v * 128ULL * 128ULL + j;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sm_qnorm[4];
    __shared__ float sm_knorm[4];
    __shared__ float sm_red[4][32];

    uint64_t qkv_base = (uint64_t)b * 8192ULL;
    uint32_t idx = r0 + lane;
    float qr = bf16_to_f32(__ldg(qkv + qkv_base + h_k * 128u + idx));
    float kr = bf16_to_f32(__ldg(qkv + qkv_base + 2048u + h_k * 128u + idx));

    float qw = warp_reduce_sum(qr * qr);
    float kw = warp_reduce_sum(kr * kr);
    if (lane == 0u) {
        sm_qnorm[wr] = qw;
        sm_knorm[wr] = kw;
    }
    __syncthreads();
    float q_inv = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * q_scale;
    float k_inv = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
    sq[idx] = qr * q_inv;
    sk[idx] = kr * k_inv;
    __syncthreads();

    float v_t = bf16_to_f32(__ldg(qkv + qkv_base + 4096u + h_v * 128u + j));
    float a_t = ab[(uint64_t)b * 64u + h_v];
    float b_t = ab[(uint64_t)b * 64u + 32u + h_v];
    float decay_t = __expf(a_neg_exp * softplusf_fast(a_t + dt_b));
    float beta_t = sigmoidf_fast(b_t);

    float s_col[32];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float sr = s_base[(r0 + (uint32_t)i) * 128u] * decay_t;
        s_col[i] = sr;
        kv_part = fmaf(sr, sk[r0 + (uint32_t)i], kv_part);
    }
    sm_red[wr][lane] = kv_part;
    __syncthreads();
    float kv_mem = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
    float delta = (v_t - kv_mem) * beta_t;

    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float sr = fmaf(sk[r0 + (uint32_t)i], delta, s_col[i]);
        s_base[(r0 + (uint32_t)i) * 128u] = sr;
        o_part = fmaf(sr, sq[r0 + (uint32_t)i], o_part);
    }
    sm_red[wr][lane] = o_part;
    __syncthreads();
    if (wr == 0u) {
        o_raw[(uint64_t)(b * 32u + h_v) * 128u + j] = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
    }
}

// ============================================================================
// 10. v5 Prefill-Specialized Blackwell Tensor Core NVFP4 MoE Kernels
//     (32-pair adaptive expert tiles, lossless E2M1 -> BF16 MMA + exact FP32 block-16 scales!)
// ============================================================================

/// Lossless branchless E2M1x2 (1 byte) -> BF16x2 (uint32_t) in pure INT32 ALU (runs parallel to Tensor Cores!).
__device__ __forceinline__ uint32_t fp4x2_to_bf16x2(uint8_t b) {
    uint32_t n0 = (uint32_t)(b & 15u);
    uint32_t n1 = (uint32_t)(b >> 4);
    uint32_t m0 = n0 & 7u;
    uint32_t m1 = n1 & 7u;
    uint32_t h0 = (m0 ? (0x3F00u + ((m0 > 1u) ? (m0 << 6) : 0u)) : 0u) | ((n0 & 8u) << 12);
    uint32_t h1 = (m1 ? (0x3F00u + ((m1 > 1u) ? (m1 << 6) : 0u)) : 0u) | ((n1 & 8u) << 12);
    return h0 | (h1 << 16);
}

/// Prefill Expert Grouping with 32-pair tiles (supports up to 512 tokens x 8 = 4,096 pairs!).
/// Launch: grid=(1, 1, 1), block=(256, 1, 1).
extern "C" __global__ void moe_build_expert_groups_prefill(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_count,
    uint16_t* __restrict__ group_pairs,
    uint32_t total_pairs,
    uint32_t* __restrict__ routed_experts
) {
    __shared__ uint32_t counts[256], offsets[256], warp_totals[8];
    __shared__ uint16_t ranks[4096];
    uint32_t tid = threadIdx.x;
    counts[tid] = 0;
    uint32_t capacity = min(total_pairs, 256u + (total_pairs >> 5));
    for (uint32_t i = tid; i < capacity; i += 256u) group_count[i] = 0;
    __syncthreads();
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        ranks[p] = (uint16_t)atomicAdd(counts + expert_ids[p], 1u);
    }
    __syncthreads();

    uint32_t count = counts[tid], tiles = (count + 31u) >> 5;
    uint32_t entry = tiles + ((count != 0u) << 16);
    uint32_t prefix = scan_256(entry, warp_totals);
    if (routed_experts && tid == 255u) *routed_experts += (prefix + entry) >> 16;
    uint32_t offset = prefix & 0xffffu;
    offsets[tid] = offset;
    for (uint32_t j = 0; j < tiles; ++j) {
        group_expert[offset + j] = (int32_t)tid;
        group_count[offset + j] = min(32u, count - 32u * j);
    }
    __syncthreads();
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        group_pairs[32u * offsets[expert_ids[p]] + ranks[p]] = (uint16_t)p;
    }
}

template <int N_GROUPS>
__device__ __forceinline__ void nvfp4_moe_gate_up_tc_impl(
    const uint4* __restrict__ x_u4,
    const uint16_t sm_pairs[32],
    const uint16_t sm_toks[32],
    uint16_t sm_x[32][136],
    const uint4* __restrict__ g_q_a, const uint4* __restrict__ g_q_b,
    const uint4* __restrict__ u_q_a, const uint4* __restrict__ u_q_b,
    const uint8_t* __restrict__ g_s_a, const uint8_t* __restrict__ g_s_b,
    const uint8_t* __restrict__ u_s_a, const uint8_t* __restrict__ u_s_b,
    float g_gscale, float u_gscale,
    uint16_t* __restrict__ out_inter,
    uint32_t scale_stride, uint32_t ch_a, uint32_t ch_b, uint32_t cnt
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t shift = tig * 8u;

    float g_acc[N_GROUPS][4];
    float u_acc[N_GROUPS][4];
    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        g_acc[ng][0] = 0.0f; g_acc[ng][1] = 0.0f; g_acc[ng][2] = 0.0f; g_acc[ng][3] = 0.0f;
        u_acc[ng][0] = 0.0f; u_acc[ng][1] = 0.0f; u_acc[ng][2] = 0.0f; u_acc[ng][3] = 0.0f;
    }

    constexpr uint32_t total_u4 = (uint32_t)N_GROUPS * 8u * 16u;
    for (uint32_t k0 = 0; k0 < 2048u; k0 += 128u) {
        uint32_t k0_u4 = k0 >> 3;
        #pragma unroll
        for (uint32_t i = tid; i < total_u4; i += 128u) {
            uint32_t k = i >> 4;
            uint32_t kk = i & 15u;
            reinterpret_cast<uint4*>(sm_x[k])[kk] = __ldg(x_u4 + (uint64_t)sm_toks[k] * 256u + k0_u4 + kk);
        }
        __syncthreads();

        uint32_t kp = (k0 >> 5) + tig;

        // ---- Gate projection (16 rows x 128 K) ----
        {
            uint4 gw_a = __ldg(g_q_a + kp);
            uint4 gw_b = __ldg(g_q_b + kp);
            float gs_a0, gs_a1, gs_b0, gs_b1;
            fp8x2_to_f32x2(expert_scale_pair(g_s_a, kp, scale_stride), gs_a0, gs_a1);
            fp8x2_to_f32x2(expert_scale_pair(g_s_b, kp, scale_stride), gs_b0, gs_b1);

            #pragma unroll
            for (uint32_t src = 0; src < 4u; ++src) {
                uint32_t sl = (gid << 2) | src;
                // Block 2*src
                {
                    uint32_t wa0 = __shfl_sync(0xffffffffu, gw_a.x, sl);
                    uint32_t wa1 = __shfl_sync(0xffffffffu, gw_a.y, sl);
                    uint32_t wb0 = __shfl_sync(0xffffffffu, gw_b.x, sl);
                    uint32_t wb1 = __shfl_sync(0xffffffffu, gw_b.y, sl);
                    float sca = __shfl_sync(0xffffffffu, gs_a0, sl);
                    float scb = __shfl_sync(0xffffffffu, gs_b0, sl);
                    uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                    uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                    uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                    uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                    uint32_t k_off = (src * 32u) + tig * 2u;
                    #pragma unroll
                    for (int ng = 0; ng < N_GROUPS; ++ng) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                        float t0, t1, t2, t3;
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                        g_acc[ng][0] = fmaf(t0, sca, g_acc[ng][0]);
                        g_acc[ng][1] = fmaf(t1, sca, g_acc[ng][1]);
                        g_acc[ng][2] = fmaf(t2, scb, g_acc[ng][2]);
                        g_acc[ng][3] = fmaf(t3, scb, g_acc[ng][3]);
                    }
                }
                // Block 2*src + 1
                {
                    uint32_t wa0 = __shfl_sync(0xffffffffu, gw_a.z, sl);
                    uint32_t wa1 = __shfl_sync(0xffffffffu, gw_a.w, sl);
                    uint32_t wb0 = __shfl_sync(0xffffffffu, gw_b.z, sl);
                    uint32_t wb1 = __shfl_sync(0xffffffffu, gw_b.w, sl);
                    float sca = __shfl_sync(0xffffffffu, gs_a1, sl);
                    float scb = __shfl_sync(0xffffffffu, gs_b1, sl);
                    uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                    uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                    uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                    uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                    uint32_t k_off = (src * 32u + 16u) + tig * 2u;
                    #pragma unroll
                    for (int ng = 0; ng < N_GROUPS; ++ng) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                        float t0, t1, t2, t3;
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                        g_acc[ng][0] = fmaf(t0, sca, g_acc[ng][0]);
                        g_acc[ng][1] = fmaf(t1, sca, g_acc[ng][1]);
                        g_acc[ng][2] = fmaf(t2, scb, g_acc[ng][2]);
                        g_acc[ng][3] = fmaf(t3, scb, g_acc[ng][3]);
                    }
                }
            }
        }

        // ---- Up projection (reuses sm_x already resident in SMEM!) ----
        {
            uint4 uw_a = __ldg(u_q_a + kp);
            uint4 uw_b = __ldg(u_q_b + kp);
            float us_a0, us_a1, us_b0, us_b1;
            fp8x2_to_f32x2(expert_scale_pair(u_s_a, kp, scale_stride), us_a0, us_a1);
            fp8x2_to_f32x2(expert_scale_pair(u_s_b, kp, scale_stride), us_b0, us_b1);

            #pragma unroll
            for (uint32_t src = 0; src < 4u; ++src) {
                uint32_t sl = (gid << 2) | src;
                {
                    uint32_t wa0 = __shfl_sync(0xffffffffu, uw_a.x, sl);
                    uint32_t wa1 = __shfl_sync(0xffffffffu, uw_a.y, sl);
                    uint32_t wb0 = __shfl_sync(0xffffffffu, uw_b.x, sl);
                    uint32_t wb1 = __shfl_sync(0xffffffffu, uw_b.y, sl);
                    float sca = __shfl_sync(0xffffffffu, us_a0, sl);
                    float scb = __shfl_sync(0xffffffffu, us_b0, sl);
                    uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                    uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                    uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                    uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                    uint32_t k_off = (src * 32u) + tig * 2u;
                    #pragma unroll
                    for (int ng = 0; ng < N_GROUPS; ++ng) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                        float t0, t1, t2, t3;
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                        u_acc[ng][0] = fmaf(t0, sca, u_acc[ng][0]);
                        u_acc[ng][1] = fmaf(t1, sca, u_acc[ng][1]);
                        u_acc[ng][2] = fmaf(t2, scb, u_acc[ng][2]);
                        u_acc[ng][3] = fmaf(t3, scb, u_acc[ng][3]);
                    }
                }
                {
                    uint32_t wa0 = __shfl_sync(0xffffffffu, uw_a.z, sl);
                    uint32_t wa1 = __shfl_sync(0xffffffffu, uw_a.w, sl);
                    uint32_t wb0 = __shfl_sync(0xffffffffu, uw_b.z, sl);
                    uint32_t wb1 = __shfl_sync(0xffffffffu, uw_b.w, sl);
                    float sca = __shfl_sync(0xffffffffu, us_a1, sl);
                    float scb = __shfl_sync(0xffffffffu, us_b1, sl);
                    uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                    uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                    uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                    uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                    uint32_t k_off = (src * 32u + 16u) + tig * 2u;
                    #pragma unroll
                    for (int ng = 0; ng < N_GROUPS; ++ng) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                        float t0, t1, t2, t3;
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                        u_acc[ng][0] = fmaf(t0, sca, u_acc[ng][0]);
                        u_acc[ng][1] = fmaf(t1, sca, u_acc[ng][1]);
                        u_acc[ng][2] = fmaf(t2, scb, u_acc[ng][2]);
                        u_acc[ng][3] = fmaf(t3, scb, u_acc[ng][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        uint32_t k0 = (uint32_t)ng * 8u + tig * 2u;
        uint32_t k1 = k0 + 1u;
        if (k0 < cnt) {
            uint64_t p0 = (uint64_t)sm_pairs[k0] * 512u;
            out_inter[p0 + ch_a] = f32_to_bf16(siluf_fast(g_acc[ng][0] * g_gscale) * (u_acc[ng][0] * u_gscale));
            out_inter[p0 + ch_b] = f32_to_bf16(siluf_fast(g_acc[ng][2] * g_gscale) * (u_acc[ng][2] * u_gscale));
        }
        if (k1 < cnt) {
            uint64_t p1 = (uint64_t)sm_pairs[k1] * 512u;
            out_inter[p1 + ch_a] = f32_to_bf16(siluf_fast(g_acc[ng][1] * g_gscale) * (u_acc[ng][1] * u_gscale));
            out_inter[p1 + ch_b] = f32_to_bf16(siluf_fast(g_acc[ng][3] * g_gscale) * (u_acc[ng][3] * u_gscale));
        }
    }
}

/// Prefill Tensor-Core NVFP4 MoE Gate/Up/SiLU (64 channels/block, adaptive 8/16/24/32 token tiles).
/// Launch: grid=(8, capacity, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) nvfp4_moe_gate_up_silu_prefill_tc(
    const uint16_t* __restrict__ x,              // [T, 2048] BF16
    const int32_t* __restrict__ group_expert,    // [capacity]
    const uint32_t* __restrict__ group_count,    // [capacity]
    const uint16_t* __restrict__ group_pairs,    // [capacity * 32]
    const uint8_t* __restrict__ gate_up_fp4,     // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_scales,  // [256, 1024, scale_stride]
    const float* __restrict__ gate_up_gscale,    // [256, 2]
    uint16_t* __restrict__ out_inter,            // [T * 8, 512] BF16
    uint32_t scale_stride
) {
    uint32_t g = blockIdx.y;
    uint32_t cnt = group_count[g];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t expert = (uint32_t)group_expert[g];
    const uint16_t* pairs = group_pairs + (uint64_t)g * 32u;

    __shared__ uint16_t sm_pairs[32];
    __shared__ uint16_t sm_toks[32];
    __shared__ uint16_t sm_x[32][136];

    if (tid < 32u) {
        uint16_t p = pairs[tid < cnt ? tid : 0u];
        sm_pairs[tid] = p;
        sm_toks[tid] = p >> 3;
    }
    __syncthreads();

    uint32_t ch_a = blockIdx.x * 64u + warp * 16u + gid;
    uint32_t ch_b = ch_a + 8u;
    float g_gscale = gate_up_gscale[expert * 2u];
    float u_gscale = gate_up_gscale[expert * 2u + 1u];

    const uint64_t exp_q_stride = 1024ULL * 1024ULL;
    const uint8_t* exp_q = gate_up_fp4 + (uint64_t)expert * exp_q_stride;
    const uint4* g_q_a = reinterpret_cast<const uint4*>(exp_q + (uint64_t)ch_a * 1024ULL);
    const uint4* g_q_b = reinterpret_cast<const uint4*>(exp_q + (uint64_t)ch_b * 1024ULL);
    const uint4* u_q_a = reinterpret_cast<const uint4*>(exp_q + (uint64_t)(512u + ch_a) * 1024ULL);
    const uint4* u_q_b = reinterpret_cast<const uint4*>(exp_q + (uint64_t)(512u + ch_b) * 1024ULL);
    const uint8_t* g_s_a = gate_up_scales + (uint64_t)(expert * 1024u + ch_a) * scale_stride;
    const uint8_t* g_s_b = gate_up_scales + (uint64_t)(expert * 1024u + ch_b) * scale_stride;
    const uint8_t* u_s_a = g_s_a + (uint64_t)512u * scale_stride;
    const uint8_t* u_s_b = g_s_b + (uint64_t)512u * scale_stride;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    if (cnt <= 8u) {
        nvfp4_moe_gate_up_tc_impl<1>(x_u4, sm_pairs, sm_toks, sm_x, g_q_a, g_q_b, u_q_a, u_q_b, g_s_a, g_s_b, u_s_a, u_s_b, g_gscale, u_gscale, out_inter, scale_stride, ch_a, ch_b, cnt);
    } else if (cnt <= 16u) {
        nvfp4_moe_gate_up_tc_impl<2>(x_u4, sm_pairs, sm_toks, sm_x, g_q_a, g_q_b, u_q_a, u_q_b, g_s_a, g_s_b, u_s_a, u_s_b, g_gscale, u_gscale, out_inter, scale_stride, ch_a, ch_b, cnt);
    } else if (cnt <= 24u) {
        nvfp4_moe_gate_up_tc_impl<3>(x_u4, sm_pairs, sm_toks, sm_x, g_q_a, g_q_b, u_q_a, u_q_b, g_s_a, g_s_b, u_s_a, u_s_b, g_gscale, u_gscale, out_inter, scale_stride, ch_a, ch_b, cnt);
    } else {
        nvfp4_moe_gate_up_tc_impl<4>(x_u4, sm_pairs, sm_toks, sm_x, g_q_a, g_q_b, u_q_a, u_q_b, g_s_a, g_s_b, u_s_a, u_s_b, g_gscale, u_gscale, out_inter, scale_stride, ch_a, ch_b, cnt);
    }
}

template <int N_GROUPS>
__device__ __forceinline__ void nvfp4_moe_down_tc_impl(
    const uint4* __restrict__ inter_u4,
    const uint16_t sm_pairs[32],
    const float sm_gs[32],
    uint16_t sm_x[32][136],
    const uint4* __restrict__ d_q_a, const uint4* __restrict__ d_q_b,
    const uint8_t* __restrict__ down_scales,
    float* __restrict__ partial_out,
    uint32_t expert, uint32_t hidden_dim, uint32_t scale_stride,
    uint32_t row_a, uint32_t row_b, uint32_t cnt
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t shift = tig * 8u;

    float acc[N_GROUPS][4];
    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

    constexpr uint32_t total_u4 = (uint32_t)N_GROUPS * 8u * 16u;
    uint32_t srow_a = expert * hidden_dim + row_a;
    uint32_t srow_b = expert * hidden_dim + row_b;

    #pragma unroll
    for (uint32_t k0 = 0; k0 < 512u; k0 += 128u) {
        uint32_t k0_u4 = k0 >> 3;
        #pragma unroll
        for (uint32_t i = tid; i < total_u4; i += 128u) {
            uint32_t k = i >> 4;
            uint32_t kk = i & 15u;
            reinterpret_cast<uint4*>(sm_x[k])[kk] = __ldg(inter_u4 + (uint64_t)sm_pairs[k] * 64u + k0_u4 + kk);
        }
        __syncthreads();

        uint32_t kp = (k0 >> 5) + tig;
        uint4 dw_a = __ldg(d_q_a + kp);
        uint4 dw_b = __ldg(d_q_b + kp);
        float ds_a0, ds_a1, ds_b0, ds_b1;
        fp8x2_to_f32x2(down_scale_pair(down_scales, srow_a, kp, scale_stride), ds_a0, ds_a1);
        fp8x2_to_f32x2(down_scale_pair(down_scales, srow_b, kp, scale_stride), ds_b0, ds_b1);

        #pragma unroll
        for (uint32_t src = 0; src < 4u; ++src) {
            uint32_t sl = (gid << 2) | src;
            {
                uint32_t wa0 = __shfl_sync(0xffffffffu, dw_a.x, sl);
                uint32_t wa1 = __shfl_sync(0xffffffffu, dw_a.y, sl);
                uint32_t wb0 = __shfl_sync(0xffffffffu, dw_b.x, sl);
                uint32_t wb1 = __shfl_sync(0xffffffffu, dw_b.y, sl);
                float sca = __shfl_sync(0xffffffffu, ds_a0, sl);
                float scb = __shfl_sync(0xffffffffu, ds_b0, sl);
                uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                uint32_t k_off = (src * 32u) + tig * 2u;
                #pragma unroll
                for (int ng = 0; ng < N_GROUPS; ++ng) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                    float t0, t1, t2, t3;
                    mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[ng][0] = fmaf(t0, sca, acc[ng][0]);
                    acc[ng][1] = fmaf(t1, sca, acc[ng][1]);
                    acc[ng][2] = fmaf(t2, scb, acc[ng][2]);
                    acc[ng][3] = fmaf(t3, scb, acc[ng][3]);
                }
            }
            {
                uint32_t wa0 = __shfl_sync(0xffffffffu, dw_a.z, sl);
                uint32_t wa1 = __shfl_sync(0xffffffffu, dw_a.w, sl);
                uint32_t wb0 = __shfl_sync(0xffffffffu, dw_b.z, sl);
                uint32_t wb1 = __shfl_sync(0xffffffffu, dw_b.w, sl);
                float sca = __shfl_sync(0xffffffffu, ds_a1, sl);
                float scb = __shfl_sync(0xffffffffu, ds_b1, sl);
                uint32_t a0 = fp4x2_to_bf16x2((uint8_t)((wa0 >> shift) & 0xFFu));
                uint32_t a1 = fp4x2_to_bf16x2((uint8_t)((wb0 >> shift) & 0xFFu));
                uint32_t a2 = fp4x2_to_bf16x2((uint8_t)((wa1 >> shift) & 0xFFu));
                uint32_t a3 = fp4x2_to_bf16x2((uint8_t)((wb1 >> shift) & 0xFFu));
                uint32_t k_off = (src * 32u + 16u) + tig * 2u;
                #pragma unroll
                for (int ng = 0; ng < N_GROUPS; ++ng) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[ng * 8u + gid][k_off + 8u]);
                    float t0, t1, t2, t3;
                    mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[ng][0] = fmaf(t0, sca, acc[ng][0]);
                    acc[ng][1] = fmaf(t1, sca, acc[ng][1]);
                    acc[ng][2] = fmaf(t2, scb, acc[ng][2]);
                    acc[ng][3] = fmaf(t3, scb, acc[ng][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        uint32_t k0 = (uint32_t)ng * 8u + tig * 2u;
        uint32_t k1 = k0 + 1u;
        if (k0 < cnt) {
            uint64_t p0 = (uint64_t)sm_pairs[k0] * hidden_dim;
            float gs0 = sm_gs[k0];
            partial_out[p0 + row_a] = acc[ng][0] * gs0;
            partial_out[p0 + row_b] = acc[ng][2] * gs0;
        }
        if (k1 < cnt) {
            uint64_t p1 = (uint64_t)sm_pairs[k1] * hidden_dim;
            float gs1 = sm_gs[k1];
            partial_out[p1 + row_a] = acc[ng][1] * gs1;
            partial_out[p1 + row_b] = acc[ng][3] * gs1;
        }
    }
}

/// Prefill Tensor-Core NVFP4 MoE Down Projection (64 rows/block, adaptive 8/16/24/32 token tiles).
/// Launch: grid=(hidden_dim / 64, capacity, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 5) nvfp4_moe_down_prefill_tc(
    const uint16_t* __restrict__ inter,          // [T * 8, 512] BF16
    const int32_t* __restrict__ group_expert,    // [capacity]
    const uint32_t* __restrict__ group_count,    // [capacity]
    const uint16_t* __restrict__ group_pairs,    // [capacity * 32]
    const float* __restrict__ expert_weights,    // [T * 8]
    const uint8_t* __restrict__ down_fp4,        // [256, 2048, 256]
    const uint8_t* __restrict__ down_scales,     // [256, 2048, scale_stride]
    const float* __restrict__ down_gscale,       // [256]
    float* __restrict__ partial_out,             // [T * 8, 2048] F32
    uint32_t hidden_dim, uint32_t scale_stride
) {
    uint32_t g = blockIdx.y;
    uint32_t cnt = group_count[g];
    if (cnt == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t expert = (uint32_t)group_expert[g];
    const uint16_t* pairs = group_pairs + (uint64_t)g * 32u;

    __shared__ uint16_t sm_pairs[32];
    __shared__ float sm_gs[32];
    __shared__ uint16_t sm_x[32][136];

    if (tid < 32u) {
        uint16_t p = pairs[tid < cnt ? tid : 0u];
        sm_pairs[tid] = p;
        sm_gs[tid] = down_gscale[expert] * expert_weights[p];
    }
    __syncthreads();

    uint32_t row_a = blockIdx.x * 64u + warp * 16u + gid;
    uint32_t row_b = row_a + 8u;
    const uint64_t exp_q_stride = (uint64_t)hidden_dim * 256ULL;
    const uint8_t* exp_q = down_fp4 + (uint64_t)expert * exp_q_stride;
    const uint4* d_q_a = reinterpret_cast<const uint4*>(exp_q + (uint64_t)row_a * 256ULL);
    const uint4* d_q_b = reinterpret_cast<const uint4*>(exp_q + (uint64_t)row_b * 256ULL);
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);

    if (cnt <= 8u) {
        nvfp4_moe_down_tc_impl<1>(inter_u4, sm_pairs, sm_gs, sm_x, d_q_a, d_q_b, down_scales, partial_out, expert, hidden_dim, scale_stride, row_a, row_b, cnt);
    } else if (cnt <= 16u) {
        nvfp4_moe_down_tc_impl<2>(inter_u4, sm_pairs, sm_gs, sm_x, d_q_a, d_q_b, down_scales, partial_out, expert, hidden_dim, scale_stride, row_a, row_b, cnt);
    } else if (cnt <= 24u) {
        nvfp4_moe_down_tc_impl<3>(inter_u4, sm_pairs, sm_gs, sm_x, d_q_a, d_q_b, down_scales, partial_out, expert, hidden_dim, scale_stride, row_a, row_b, cnt);
    } else {
        nvfp4_moe_down_tc_impl<4>(inter_u4, sm_pairs, sm_gs, sm_x, d_q_a, d_q_b, down_scales, partial_out, expert, hidden_dim, scale_stride, row_a, row_b, cnt);
    }
}

// ============================================================================
// 11. v5 Prefill-Specialized Hyper-Connection Kernels
//     (Single-pass 4-row inject + Fused Tensor-Core MixUp-Reduce, 0 scratch!)
// ============================================================================

/// Single-pass 4-row BF16->F32 HC block_inject projection for prefill (reads x ONCE from L2!).
/// Launch: grid=(T, 1, 1), block=(256, 1, 1). Requires k_dim % 8 == 0.
extern "C" __global__ void hc_inject_4row_bf16(
    const uint16_t* __restrict__ x,          // [T, k_dim] BF16
    const uint16_t* __restrict__ w_inj,      // [4, k_dim] BF16
    float* __restrict__ out_inject,          // [T, 4] F32
    uint32_t k_dim
) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k_u4 = k_dim >> 3;

    const uint4* x_row = reinterpret_cast<const uint4*>(x) + (uint64_t)t * k_u4;
    const uint4* w0 = reinterpret_cast<const uint4*>(w_inj);
    const uint4* w1 = w0 + k_u4;
    const uint4* w2 = w1 + k_u4;
    const uint4* w3 = w2 + k_u4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t idx = tid; idx < k_u4; idx += 256u) {
        uint4 xv = __ldg(x_row + idx);
        a0 = accumulate_bf16x8_pairs(__ldg(w0 + idx), xv, a0);
        a1 = accumulate_bf16x8_pairs(__ldg(w1 + idx), xv, a1);
        a2 = accumulate_bf16x8_pairs(__ldg(w2 + idx), xv, a2);
        a3 = accumulate_bf16x8_pairs(__ldg(w3 + idx), xv, a3);
    }

    __shared__ float sm[4][8];
    float s0 = warp_reduce_sum(a0);
    float s1 = warp_reduce_sum(a1);
    float s2 = warp_reduce_sum(a2);
    float s3 = warp_reduce_sum(a3);
    if (lane == 0u) {
        sm[0][warp] = s0;
        sm[1][warp] = s1;
        sm[2][warp] = s2;
        sm[3][warp] = s3;
    }
    __syncthreads();

    if (warp < 4u) {
        float v = (lane < 8u) ? sm[warp][lane] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane == 0u) out_inject[(uint64_t)t * 4u + warp] = tot;
    }
}

/// Fused Blackwell BF16 Tensor-Core HC MixUp + Sigmoid + 4-Stream Weighted Mean Reduction!
/// Eliminates the entire [T, 8192] mixUp scratch write+read (saves 16 MiB/call = 1.28 GB at T=512!).
/// Launch: grid=(hidden_dim / 64, (T + 31) / 32, 1), block=(128, 1, 1).
/// Requires hidden_dim % 64 == 0, hc_count == 4, lowrank == 256.
extern "C" __global__ void __launch_bounds__(128, 4) hc_mix_up_reduce_prefill_tc(
    const uint16_t* __restrict__ w_up,       // [4 * hidden_dim, 256] BF16
    const uint16_t* __restrict__ low,        // [T, 256] BF16
    const uint16_t* __restrict__ h_norm,     // [T, 4, hidden_dim] BF16
    uint16_t* __restrict__ out,              // [T, hidden_dim] BF16
    uint32_t hidden_dim, uint32_t t_len
) {
    uint32_t d_blk = blockIdx.x * 64u;
    uint32_t t0 = blockIdx.y * 32u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tig = lane & 3u;

    __shared__ uint16_t sm_low[32][264]; // 16.5 KiB, 0 bank conflicts for MMA B-operand!

    const uint4* low_u4 = reinterpret_cast<const uint4*>(low);
    #pragma unroll
    for (uint32_t i = tid; i < 1024u; i += 128u) {
        uint32_t tk = i >> 5;
        uint32_t kk = i & 31u;
        uint32_t tok = t0 + tk;
        uint4 v = (tok < t_len) ? __ldg(low_u4 + (uint64_t)tok * 32u + kk) : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(sm_low[tk])[kk] = v;
    }
    __syncthreads();

    uint32_t d_a = d_blk + warp * 16u + gid;
    uint32_t d_b = d_a + 8u;

    float out_acc[4][4];
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        out_acc[ng][0] = 0.0f; out_acc[ng][1] = 0.0f; out_acc[ng][2] = 0.0f; out_acc[ng][3] = 0.0f;
    }

    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t* w_a = reinterpret_cast<const uint32_t*>(w_up + (uint64_t)(s * hidden_dim + d_a) * 256u);
        const uint32_t* w_b = reinterpret_cast<const uint32_t*>(w_up + (uint64_t)(s * hidden_dim + d_b) * 256u);
        float acc[4][4];
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
        #pragma unroll 4
        for (uint32_t k0 = 0u; k0 < 256u; k0 += 16u) {
            uint32_t kw = (k0 >> 1) + tig;
            uint32_t a0 = __ldg(w_a + kw);
            uint32_t a1 = __ldg(w_b + kw);
            uint32_t a2 = __ldg(w_a + kw + 4u);
            uint32_t a3 = __ldg(w_b + kw + 4u);
            uint32_t k_off = k0 + tig * 2u;
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_low[ng * 8u + gid][k_off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_low[ng * 8u + gid][k_off + 8u]);
                mma_m16n8k16_bf16(acc[ng][0], acc[ng][1], acc[ng][2], acc[ng][3],
                                  a0, a1, a2, a3, b0, b1,
                                  acc[ng][0], acc[ng][1], acc[ng][2], acc[ng][3]);
            }
        }
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            uint32_t tok0 = t0 + (uint32_t)ng * 8u + tig * 2u;
            uint32_t tok1 = tok0 + 1u;
            if (tok0 < t_len) {
                uint64_t hb0 = ((uint64_t)tok0 * 4u + s) * hidden_dim;
                float g0 = sigmoidf_fast(bf16_to_f32(f32_to_bf16(acc[ng][0])));
                float g2 = sigmoidf_fast(bf16_to_f32(f32_to_bf16(acc[ng][2])));
                out_acc[ng][0] = fmaf(g0, bf16_to_f32(__ldg(h_norm + hb0 + d_a)), out_acc[ng][0]);
                out_acc[ng][2] = fmaf(g2, bf16_to_f32(__ldg(h_norm + hb0 + d_b)), out_acc[ng][2]);
            }
            if (tok1 < t_len) {
                uint64_t hb1 = ((uint64_t)tok1 * 4u + s) * hidden_dim;
                float g1 = sigmoidf_fast(bf16_to_f32(f32_to_bf16(acc[ng][1])));
                float g3 = sigmoidf_fast(bf16_to_f32(f32_to_bf16(acc[ng][3])));
                out_acc[ng][1] = fmaf(g1, bf16_to_f32(__ldg(h_norm + hb1 + d_a)), out_acc[ng][1]);
                out_acc[ng][3] = fmaf(g3, bf16_to_f32(__ldg(h_norm + hb1 + d_b)), out_acc[ng][3]);
            }
        }
    }

    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        uint32_t tok0 = t0 + (uint32_t)ng * 8u + tig * 2u;
        uint32_t tok1 = tok0 + 1u;
        if (tok0 < t_len) {
            uint64_t ob0 = (uint64_t)tok0 * hidden_dim;
            out[ob0 + d_a] = f32_to_bf16(out_acc[ng][0] * 0.25f);
            out[ob0 + d_b] = f32_to_bf16(out_acc[ng][2] * 0.25f);
        }
        if (tok1 < t_len) {
            uint64_t ob1 = (uint64_t)tok1 * hidden_dim;
            out[ob1 + d_a] = f32_to_bf16(out_acc[ng][1] * 0.25f);
            out[ob1 + d_b] = f32_to_bf16(out_acc[ng][3] * 0.25f);
        }
    }
}

// ============================================================================
// 12. v5 Prefill-Specialized Parallel Conv1D & Chunkwise Parallel Gated DeltaNet
//     (C = 32 WY Representation + Blackwell TF32 Tensor Cores, L2-resident FP16!)
// ============================================================================

/// Parallel Strided Causal Conv1D + SiLU (kernel_size=4, dilation=1, read-only on conv_state!).
/// Bit-exact match with `causal_conv1d_silu_strided_bf16`.
/// Launch: grid=((c_dim + 255) / 256, (t_len + 15) / 16, 1), block=(256, 1, 1).
extern "C" __global__ void causal_conv1d_silu_strided_prefill(
    const uint16_t* __restrict__ x,          // [T, in_stride]
    const uint16_t* __restrict__ conv_state, // [3, C] read-only here!
    const uint16_t* __restrict__ weight,     // [C, 4]
    uint16_t* __restrict__ out,              // [T, C]
    uint32_t c_dim, uint32_t in_stride, uint32_t t_len
) {
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= c_dim) return;
    uint32_t t0 = blockIdx.y * 16u;
    if (t0 >= t_len) return;
    uint32_t t_end = min(t0 + 16u, t_len);

    float w0 = bf16_to_f32(__ldg(weight + (uint64_t)ch * 4u + 0u));
    float w1 = bf16_to_f32(__ldg(weight + (uint64_t)ch * 4u + 1u));
    float w2 = bf16_to_f32(__ldg(weight + (uint64_t)ch * 4u + 2u));
    float w3 = bf16_to_f32(__ldg(weight + (uint64_t)ch * 4u + 3u));

    float h0 = (t0 >= 3u) ? bf16_to_f32(__ldg(x + (uint64_t)(t0 - 3u) * in_stride + ch))
                          : bf16_to_f32(__ldg(conv_state + (uint64_t)t0 * c_dim + ch));
    float h1 = (t0 >= 2u) ? bf16_to_f32(__ldg(x + (uint64_t)(t0 - 2u) * in_stride + ch))
                          : bf16_to_f32(__ldg(conv_state + (uint64_t)(t0 + 1u) * c_dim + ch));
    float h2 = (t0 >= 1u) ? bf16_to_f32(__ldg(x + (uint64_t)(t0 - 1u) * in_stride + ch))
                          : bf16_to_f32(__ldg(conv_state + (uint64_t)(t0 + 2u) * c_dim + ch));

    for (uint32_t t = t0; t < t_end; ++t) {
        float cur = bf16_to_f32(__ldg(x + (uint64_t)t * in_stride + ch));
        float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
        out[(uint64_t)t * c_dim + ch] = f32_to_bf16(siluf_fast(acc));
        h0 = h1; h1 = h2; h2 = cur;
    }
}

/// Writes final 3-step conv_state after parallel Conv1D prefill (requires t_len >= 3).
/// Launch: grid=((c_dim + 255) / 256, 1, 1), block=(256, 1, 1).
extern "C" __global__ void causal_conv1d_state_tail_bf16(
    const uint16_t* __restrict__ x,          // [T, in_stride]
    uint16_t* __restrict__ conv_state,       // [3, C]
    uint32_t c_dim, uint32_t in_stride, uint32_t t_len
) {
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= c_dim) return;
    conv_state[0ULL * c_dim + ch] = x[(uint64_t)(t_len - 3u) * in_stride + ch];
    conv_state[1ULL * c_dim + ch] = x[(uint64_t)(t_len - 2u) * in_stride + ch];
    conv_state[2ULL * c_dim + ch] = x[(uint64_t)(t_len - 1u) * in_stride + ch];
}

__device__ __forceinline__ uint16_t f32_to_fp16(float x) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

/// Zero-Scratch Single-Kernel Fused Chunkwise Parallel Gated DeltaNet Prefill (C = 16, Blackwell FP16 Tensor Cores!):
/// Fits in 31.2 KiB static SMEM (3 blocks/SM = 12 warps/SM!), holds 128x128 FP32 state S in registers,
/// uses coalesced uint2 Q/K loads, in-place FP32 inversion, skips Q_hat & K^T SMEM copies, and fuses WS+QS!
/// Launch: grid=(32, 4, 1), block=(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 3) gdn_chunk16_fused_f16tc(
    const uint16_t* __restrict__ qkv,       // [T, 8192] BF16
    const float* __restrict__ ab,           // [T, 64] F32
    const uint16_t* __restrict__ a_log,     // [32] BF16
    const uint16_t* __restrict__ dt_bias,   // [32] BF16
    float* __restrict__ state,              // [32, 128, 128] F32
    float* __restrict__ o_raw,              // [T, 32, 128] F32
    uint32_t t_len, uint32_t read_only_state
) {
    uint32_t h_v = blockIdx.x;
    uint32_t j_tile = blockIdx.y;
    uint32_t h_k = h_v >> 1;
    uint32_t j0 = j_tile * 32u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t r0 = warp * 32u;
    const float q_scale = 0.08838834764831845f;
    float a_neg_exp = -__expf(bf16_to_f32(a_log[h_v]));
    float dt_b = bf16_to_f32(dt_bias[h_v]);

    // Load FP32 state S[r0..r0+31, j0..j0+31] into registers in m16n8k16 C/D fragment layout!
    float* s_head = state + (uint64_t)h_v * 128ULL * 128ULL;
    float sr[2][4][4];
    #pragma unroll
    for (int rm = 0; rm < 2; ++rm) {
        uint32_t ra = r0 + (uint32_t)rm * 16u + gid;
        uint32_t rb = ra + 8u;
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            uint32_t ja = j0 + (uint32_t)jn * 8u + tig * 2u;
            uint32_t jb = ja + 1u;
            sr[rm][jn][0] = s_head[ra * 128u + ja];
            sr[rm][jn][1] = s_head[ra * 128u + jb];
            sr[rm][jn][2] = s_head[rb * 128u + ja];
            sr[rm][jn][3] = s_head[rb * 128u + jb];
        }
    }

    // 31.2 KiB static SMEM -> 3 resident blocks/SM on Blackwell, zero bank conflicts on MMA operands!
    __shared__ uint16_t sm_q[16][136];    //  4,352 B (normalized Q, never modified!)
    __shared__ uint16_t sm_k[16][136];    //  4,352 B (normalized K, never modified!)
    __shared__ uint16_t sm_m[16][24];     //    768 B (M, stride 24 uint16 = 12 banks -> 0-conflict!)
    __shared__ uint16_t sm_dt[32][24];    //  1,536 B (Delta^T -> Delta_end^T)
    __shared__ float    sm_u[16][33];     //  2,112 B (U_tile = T @ v_tilde)
    __shared__ union {
        struct {
            float    A[16][17];           //  1,088 B (A -> in-place FP32 T)
            uint16_t T[16][24];           //    768 B (FP16 T)
            uint16_t v_tilde[16][36];     //  1,152 B (32 cols of beta*V)
        } wy;                             //  3,008 B
        uint16_t st[4][32][40];           // 10,240 B (FP16 S^T, 0-conflict!)
    } sm_swy;                             // 10,240 B
    __shared__ union {
        uint16_t w[16][136];              //  4,352 B (W = T_k @ K)
        float    red[4][16][33];          //  8,448 B (single-pass warp reduction!)
    } sm_tmp;                             //  8,448 B
    __shared__ float sm_G[16];            //     64 B
    __shared__ float sm_beta[16];         //     64 B

    uint32_t num_chunks = (t_len + 15u) >> 4;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t t0 = c * 16u;
        uint32_t L = min(16u, t_len - t0);

        // ---- Step 1: Coalesced uint2 load & L2-normalize Q, K (4 tokens/warp), compute G & beta ----
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            uint32_t i = warp + step * 4u;
            uint32_t d0 = lane * 4u;
            if (i < L) {
                uint64_t qkv_base = (uint64_t)(t0 + i) * 8192ULL;
                uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(qkv + qkv_base + h_k * 128u + d0));
                uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(qkv + qkv_base + 2048u + h_k * 128u + d0));
                float q0 = __uint_as_float(q_raw.x << 16);
                float q1 = __uint_as_float(q_raw.x & 0xFFFF0000u);
                float q2 = __uint_as_float(q_raw.y << 16);
                float q3 = __uint_as_float(q_raw.y & 0xFFFF0000u);
                float k0 = __uint_as_float(k_raw.x << 16);
                float k1 = __uint_as_float(k_raw.x & 0xFFFF0000u);
                float k2 = __uint_as_float(k_raw.y << 16);
                float k3 = __uint_as_float(k_raw.y & 0xFFFF0000u);
                float q_sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
                float k_sq = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
                float q_inv = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * q_scale;
                float k_inv = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
                *reinterpret_cast<uint32_t*>(&sm_q[i][d0])      = (uint32_t)f32_to_fp16(q0 * q_inv) | ((uint32_t)f32_to_fp16(q1 * q_inv) << 16);
                *reinterpret_cast<uint32_t*>(&sm_q[i][d0 + 2u]) = (uint32_t)f32_to_fp16(q2 * q_inv) | ((uint32_t)f32_to_fp16(q3 * q_inv) << 16);
                *reinterpret_cast<uint32_t*>(&sm_k[i][d0])      = (uint32_t)f32_to_fp16(k0 * k_inv) | ((uint32_t)f32_to_fp16(k1 * k_inv) << 16);
                *reinterpret_cast<uint32_t*>(&sm_k[i][d0 + 2u]) = (uint32_t)f32_to_fp16(k2 * k_inv) | ((uint32_t)f32_to_fp16(k3 * k_inv) << 16);
            } else {
                *reinterpret_cast<uint32_t*>(&sm_q[i][d0])      = 0u;
                *reinterpret_cast<uint32_t*>(&sm_q[i][d0 + 2u]) = 0u;
                *reinterpret_cast<uint32_t*>(&sm_k[i][d0])      = 0u;
                *reinterpret_cast<uint32_t*>(&sm_k[i][d0 + 2u]) = 0u;
            }
        }
        if (warp == 0u) {
            float g_val = 0.0f, b_val = 0.0f;
            if (lane < L) {
                uint64_t ab_off = (uint64_t)(t0 + lane) * 64ULL;
                g_val = a_neg_exp * softplusf_fast(ab[ab_off + h_v] + dt_b);
                b_val = sigmoidf_fast(ab[ab_off + 32u + h_v]);
            }
            float G_val = g_val;
            #pragma unroll
            for (uint32_t d = 1u; d < 16u; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, G_val, d);
                if (lane >= d && lane < 16u) G_val += prev;
            }
            if (lane < 16u) {
                sm_G[lane] = G_val;
                sm_beta[lane] = b_val;
            }
        }
        __syncthreads();

        // ---- Step 2: Parallel 16x16 K@K^T (warps 0,1) & Q@K^T (warps 2,3) — ONLY 8 FP16 MMAs/warp! ----
        {
            uint32_t is_q = warp >> 1;
            uint32_t j_base = (warp & 1u) * 8u;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const uint16_t (*src_a)[136] = is_q ? sm_q : sm_k;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                uint32_t k_off = kk + tig * 2u;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&src_a[gid][k_off]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&src_a[gid + 8u][k_off]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&src_a[gid][k_off + 8u]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&src_a[gid + 8u][k_off + 8u]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[j_base + gid][k_off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[j_base + gid][k_off + 8u]);
                mma_m16n8k16_f16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, acc0, acc1, acc2, acc3);
            }
            uint32_t ra = gid, rb = gid + 8u;
            uint32_t ca = j_base + tig * 2u, cb = ca + 1u;
            float ga = sm_G[ra], gb = sm_G[rb], gca = sm_G[ca], gcb = sm_G[cb];
            float d0 = (ra < L && ca <= ra) ? __expf(ga - gca) : 0.0f;
            float d1 = (ra < L && cb <= ra) ? __expf(ga - gcb) : 0.0f;
            float d2 = (rb < L && ca <= rb) ? __expf(gb - gca) : 0.0f;
            float d3 = (rb < L && cb <= rb) ? __expf(gb - gcb) : 0.0f;
            if (!is_q) {
                float ba = sm_beta[ra], bb = sm_beta[rb];
                sm_swy.wy.A[ra][ca] = (ra < L && ca < ra) ? (ba * d0 * acc0) : 0.0f;
                sm_swy.wy.A[ra][cb] = (ra < L && cb < ra) ? (ba * d1 * acc1) : 0.0f;
                sm_swy.wy.A[rb][ca] = (rb < L && ca < rb) ? (bb * d2 * acc2) : 0.0f;
                sm_swy.wy.A[rb][cb] = (rb < L && cb < rb) ? (bb * d3 * acc3) : 0.0f;
            } else {
                sm_m[ra][ca] = f32_to_fp16(d0 * acc0);
                sm_m[ra][cb] = f32_to_fp16(d1 * acc1);
                sm_m[rb][ca] = f32_to_fp16(d2 * acc2);
                sm_m[rb][cb] = f32_to_fp16(d3 * acc3);
            }
        }
        __syncthreads();

        // ---- Step 3: Warp 0 inverts 16x16 (I+A)^{-1} in-place FP32 WHILE Warps 1..3 load v_tilde! ----
        if (warp == 0u) {
            if (lane < 16u) {
                float t0v = (lane == 0u) ? 1.0f : 0.0f;
                sm_swy.wy.A[0][lane] = t0v;
                sm_swy.wy.T[0][lane] = f32_to_fp16(t0v);
            }
            __syncwarp();
            for (uint32_t i = 1u; i < 16u; ++i) {
                float val = 0.0f;
                if (i < L && lane < 16u) {
                    if (lane < i) {
                        for (uint32_t m = lane; m < i; ++m) {
                            val = fmaf(-sm_swy.wy.A[i][m], sm_swy.wy.A[m][lane], val);
                        }
                    } else if (lane == i) {
                        val = 1.0f;
                    }
                }
                __syncwarp();
                if (lane < 16u) {
                    sm_swy.wy.A[i][lane] = val;
                    sm_swy.wy.T[i][lane] = f32_to_fp16(val);
                }
                __syncwarp();
            }
        } else {
            for (uint32_t i = warp - 1u; i < 16u; i += 3u) {
                bool valid = (i < L);
                float vv = valid ? bf16_to_f32(__ldg(qkv + (uint64_t)(t0 + i) * 8192ULL + 4096u + h_v * 128u + j0 + lane)) : 0.0f;
                sm_swy.wy.v_tilde[i][lane] = f32_to_fp16(vv * (valid ? sm_beta[i] : 0.0f));
            }
        }
        __syncthreads();

        // ---- Step 4: U_tile = T @ v_tilde (1 MMA!) + W = T_k @ K (4 MMAs!) — ZERO barrier between them! ----
        {
            uint32_t ra = gid, rb = gid + 8u;
            uint32_t k_off = tig * 2u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_swy.wy.T[ra][k_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_swy.wy.T[rb][k_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_swy.wy.T[ra][k_off + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_swy.wy.T[rb][k_off + 8u]);

            // 4a. U_tile[16, 32] (warp owns 8 cols = warp*8 .. warp*8+7)
            uint32_t j_base = warp * 8u;
            uint32_t jl_col = j_base + gid;
            uint32_t bv0 = (uint32_t)sm_swy.wy.v_tilde[k_off][jl_col] | ((uint32_t)sm_swy.wy.v_tilde[k_off + 1u][jl_col] << 16);
            uint32_t bv1 = (uint32_t)sm_swy.wy.v_tilde[k_off + 8u][jl_col] | ((uint32_t)sm_swy.wy.v_tilde[k_off + 9u][jl_col] << 16);
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, bv0, bv1, 0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t ua = j_base + tig * 2u;
            sm_u[ra][ua] = u0; sm_u[ra][ua + 1u] = u1;
            sm_u[rb][ua] = u2; sm_u[rb][ua + 1u] = u3;

            // 4b. Scale T -> T_k in registers and compute W[16, 128] = T_k @ K (4 MMAs!)
            float sc0 = (k_off < L) ? (sm_beta[k_off] * __expf(sm_G[k_off])) : 0.0f;
            float sc1 = (k_off + 1u < L) ? (sm_beta[k_off + 1u] * __expf(sm_G[k_off + 1u])) : 0.0f;
            float sc2 = (k_off + 8u < L) ? (sm_beta[k_off + 8u] * __expf(sm_G[k_off + 8u])) : 0.0f;
            float sc3 = (k_off + 9u < L) ? (sm_beta[k_off + 9u] * __expf(sm_G[k_off + 9u])) : 0.0f;
            uint32_t tk0 = (uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a0 & 0xFFFFu)) * sc0) |
                           ((uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a0 >> 16)) * sc1) << 16);
            uint32_t tk1 = (uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a1 & 0xFFFFu)) * sc0) |
                           ((uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a1 >> 16)) * sc1) << 16);
            uint32_t tk2 = (uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a2 & 0xFFFFu)) * sc2) |
                           ((uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a2 >> 16)) * sc3) << 16);
            uint32_t tk3 = (uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a3 & 0xFFFFu)) * sc2) |
                           ((uint32_t)f32_to_fp16(fp16_to_f32((uint16_t)(a3 >> 16)) * sc3) << 16);

            uint32_t d_base = warp * 32u;
            #pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                uint32_t col = d_base + (uint32_t)dn * 8u + gid;
                uint32_t bk0 = (uint32_t)sm_k[k_off][col] | ((uint32_t)sm_k[k_off + 1u][col] << 16);
                uint32_t bk1 = (uint32_t)sm_k[k_off + 8u][col] | ((uint32_t)sm_k[k_off + 9u][col] << 16);
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                mma_m16n8k16_f16(w0, w1, w2, w3, tk0, tk1, tk2, tk3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                uint32_t ca = d_base + (uint32_t)dn * 8u + tig * 2u;
                sm_tmp.w[ra][ca] = f32_to_fp16(w0); sm_tmp.w[ra][ca + 1u] = f32_to_fp16(w1);
                sm_tmp.w[rb][ca] = f32_to_fp16(w2); sm_tmp.w[rb][ca + 1u] = f32_to_fp16(w3);
            }
        }
        __syncthreads();

        // ---- Step 5: Stage S^T into sm_swy.st[warp] & compute BOTH WS_part + QS_part in ONE pass! ----
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            uint32_t ra = (uint32_t)rm * 16u + gid;
            uint32_t rb = ra + 8u;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                uint32_t ja = (uint32_t)jn * 8u + tig * 2u;
                sm_swy.st[warp][ja][ra]      = f32_to_fp16(sr[rm][jn][0]);
                sm_swy.st[warp][ja + 1u][ra] = f32_to_fp16(sr[rm][jn][1]);
                sm_swy.st[warp][ja][rb]      = f32_to_fp16(sr[rm][jn][2]);
                sm_swy.st[warp][ja + 1u][rb] = f32_to_fp16(sr[rm][jn][3]);
            }
        }
        __syncwarp();

        float ws_acc[4][4], qs_acc[4][4];
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            ws_acc[jn][0] = 0.0f; ws_acc[jn][1] = 0.0f; ws_acc[jn][2] = 0.0f; ws_acc[jn][3] = 0.0f;
            qs_acc[jn][0] = 0.0f; qs_acc[jn][1] = 0.0f; qs_acc[jn][2] = 0.0f; qs_acc[jn][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t kr = 0u; kr < 32u; kr += 16u) {
            uint32_t k_off = r0 + kr + tig * 2u;
            uint32_t aw0 = *reinterpret_cast<const uint32_t*>(&sm_tmp.w[gid][k_off]);
            uint32_t aw1 = *reinterpret_cast<const uint32_t*>(&sm_tmp.w[gid + 8u][k_off]);
            uint32_t aw2 = *reinterpret_cast<const uint32_t*>(&sm_tmp.w[gid][k_off + 8u]);
            uint32_t aw3 = *reinterpret_cast<const uint32_t*>(&sm_tmp.w[gid + 8u][k_off + 8u]);

            uint32_t aq0 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][k_off]);
            uint32_t aq1 = *reinterpret_cast<const uint32_t*>(&sm_q[gid + 8u][k_off]);
            uint32_t aq2 = *reinterpret_cast<const uint32_t*>(&sm_q[gid][k_off + 8u]);
            uint32_t aq3 = *reinterpret_cast<const uint32_t*>(&sm_q[gid + 8u][k_off + 8u]);

            uint32_t sk_off = kr + tig * 2u;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                uint32_t j_row = (uint32_t)jn * 8u + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_swy.st[warp][j_row][sk_off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_swy.st[warp][j_row][sk_off + 8u]);
                mma_m16n8k16_f16(ws_acc[jn][0], ws_acc[jn][1], ws_acc[jn][2], ws_acc[jn][3],
                                 aw0, aw1, aw2, aw3, b0, b1,
                                 ws_acc[jn][0], ws_acc[jn][1], ws_acc[jn][2], ws_acc[jn][3]);
                mma_m16n8k16_f16(qs_acc[jn][0], qs_acc[jn][1], qs_acc[jn][2], qs_acc[jn][3],
                                 aq0, aq1, aq2, aq3, b0, b1,
                                 qs_acc[jn][0], qs_acc[jn][1], qs_acc[jn][2], qs_acc[jn][3]);
            }
        }
        __syncthreads();

        // ---- Step 6: Reduce WS -> Delta = U_tile - WS -> sm_dt[32][24] ----
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            uint32_t ja = (uint32_t)jn * 8u + tig * 2u;
            sm_tmp.red[warp][gid][ja]           = ws_acc[jn][0];
            sm_tmp.red[warp][gid][ja + 1u]      = ws_acc[jn][1];
            sm_tmp.red[warp][gid + 8u][ja]      = ws_acc[jn][2];
            sm_tmp.red[warp][gid + 8u][ja + 1u] = ws_acc[jn][3];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            uint32_t tk = idx >> 5;
            uint32_t jl = idx & 31u;
            float ws = sm_tmp.red[0][tk][jl] + sm_tmp.red[1][tk][jl] + sm_tmp.red[2][tk][jl] + sm_tmp.red[3][tk][jl];
            sm_dt[jl][tk] = f32_to_fp16((tk < L) ? (sm_u[tk][jl] - ws) : 0.0f);
        }
        __syncthreads();

        // ---- Step 7: Reduce QS, multiply by exp(G[i]), add M @ Delta (1 MMA!) -> write o_raw ----
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            uint32_t ja = (uint32_t)jn * 8u + tig * 2u;
            sm_tmp.red[warp][gid][ja]           = qs_acc[jn][0];
            sm_tmp.red[warp][gid][ja + 1u]      = qs_acc[jn][1];
            sm_tmp.red[warp][gid + 8u][ja]      = qs_acc[jn][2];
            sm_tmp.red[warp][gid + 8u][ja + 1u] = qs_acc[jn][3];
        }
        __syncthreads();

        {
            uint32_t j_w = warp * 8u;
            uint32_t ja_w = j_w + tig * 2u;
            uint32_t jb_w = ja_w + 1u;
            float ega = (gid < L) ? __expf(sm_G[gid]) : 0.0f;
            float egb = (gid + 8u < L) ? __expf(sm_G[gid + 8u]) : 0.0f;
            float o0 = (sm_tmp.red[0][gid][ja_w] + sm_tmp.red[1][gid][ja_w] + sm_tmp.red[2][gid][ja_w] + sm_tmp.red[3][gid][ja_w]) * ega;
            float o1 = (sm_tmp.red[0][gid][jb_w] + sm_tmp.red[1][gid][jb_w] + sm_tmp.red[2][gid][jb_w] + sm_tmp.red[3][gid][jb_w]) * ega;
            float o2 = (sm_tmp.red[0][gid + 8u][ja_w] + sm_tmp.red[1][gid + 8u][ja_w] + sm_tmp.red[2][gid + 8u][ja_w] + sm_tmp.red[3][gid + 8u][ja_w]) * egb;
            float o3 = (sm_tmp.red[0][gid + 8u][jb_w] + sm_tmp.red[1][gid + 8u][jb_w] + sm_tmp.red[2][gid + 8u][jb_w] + sm_tmp.red[3][gid + 8u][jb_w]) * egb;

            uint32_t k_off = tig * 2u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_m[gid][k_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_m[gid + 8u][k_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_m[gid][k_off + 8u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_m[gid + 8u][k_off + 8u]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_dt[j_w + gid][k_off]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_dt[j_w + gid][k_off + 8u]);
            mma_m16n8k16_f16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1, o0, o1, o2, o3);

            if (gid < L) {
                uint64_t ob = (uint64_t)((t0 + gid) * 32u + h_v) * 128ULL + j0;
                o_raw[ob + ja_w] = o0;
                o_raw[ob + jb_w] = o1;
            }
            if (gid + 8u < L) {
                uint64_t ob = (uint64_t)((t0 + gid + 8u) * 32u + h_v) * 128ULL + j0;
                o_raw[ob + ja_w] = o2;
                o_raw[ob + jb_w] = o3;
            }
        }
        __syncthreads();

        // ---- Step 8: Scale sm_dt -> Delta_end^T & update S = g_end*S + K^T @ Delta_end directly from sm_k! ----
        float G_last = sm_G[L - 1u];
        if (lane < 16u) {
            float ek = (lane < L) ? __expf(G_last - sm_G[lane]) : 0.0f;
            #pragma unroll
            for (uint32_t jl = warp; jl < 32u; jl += 4u) {
                sm_dt[jl][lane] = f32_to_fp16(fp16_to_f32(sm_dt[jl][lane]) * ek);
            }
        }
        __syncthreads();

        float g_end = __expf(G_last);
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                sr[rm][jn][0] *= g_end; sr[rm][jn][1] *= g_end;
                sr[rm][jn][2] *= g_end; sr[rm][jn][3] *= g_end;
            }
        }
        uint32_t k_off = tig * 2u;
        uint32_t ra0 = r0 + gid, rb0 = ra0 + 8u, ra1 = ra0 + 16u, rb1 = ra0 + 24u;
        uint32_t a0_0 = (uint32_t)sm_k[k_off][ra0]      | ((uint32_t)sm_k[k_off + 1u][ra0] << 16);
        uint32_t a1_0 = (uint32_t)sm_k[k_off][rb0]      | ((uint32_t)sm_k[k_off + 1u][rb0] << 16);
        uint32_t a2_0 = (uint32_t)sm_k[k_off + 8u][ra0] | ((uint32_t)sm_k[k_off + 9u][ra0] << 16);
        uint32_t a3_0 = (uint32_t)sm_k[k_off + 8u][rb0] | ((uint32_t)sm_k[k_off + 9u][rb0] << 16);

        uint32_t a0_1 = (uint32_t)sm_k[k_off][ra1]      | ((uint32_t)sm_k[k_off + 1u][ra1] << 16);
        uint32_t a1_1 = (uint32_t)sm_k[k_off][rb1]      | ((uint32_t)sm_k[k_off + 1u][rb1] << 16);
        uint32_t a2_1 = (uint32_t)sm_k[k_off + 8u][ra1] | ((uint32_t)sm_k[k_off + 9u][ra1] << 16);
        uint32_t a3_1 = (uint32_t)sm_k[k_off + 8u][rb1] | ((uint32_t)sm_k[k_off + 9u][rb1] << 16);
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            uint32_t j_row = (uint32_t)jn * 8u + gid;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_dt[j_row][k_off]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_dt[j_row][k_off + 8u]);
            mma_m16n8k16_f16(sr[0][jn][0], sr[0][jn][1], sr[0][jn][2], sr[0][jn][3],
                             a0_0, a1_0, a2_0, a3_0, b0, b1,
                             sr[0][jn][0], sr[0][jn][1], sr[0][jn][2], sr[0][jn][3]);
            mma_m16n8k16_f16(sr[1][jn][0], sr[1][jn][1], sr[1][jn][2], sr[1][jn][3],
                             a0_1, a1_1, a2_1, a3_1, b0, b1,
                             sr[1][jn][0], sr[1][jn][1], sr[1][jn][2], sr[1][jn][3]);
        }
        __syncthreads();
    }

    if (read_only_state == 0u) {
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            uint32_t ra = r0 + (uint32_t)rm * 16u + gid;
            uint32_t rb = ra + 8u;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                uint32_t ja = j0 + (uint32_t)jn * 8u + tig * 2u;
                s_head[ra * 128u + ja]      = sr[rm][jn][0];
                s_head[ra * 128u + ja + 1u] = sr[rm][jn][1];
                s_head[rb * 128u + ja]      = sr[rm][jn][2];
                s_head[rb * 128u + ja + 1u] = sr[rm][jn][3];
            }
        }
    }
}
