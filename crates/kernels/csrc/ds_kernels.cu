#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <cmath>
#include <algorithm>

// UE8M0 power-of-2 scale decoding: value = 2^(u - 127) (exact IEEE-754 exponent shift!)
__device__ __host__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    return *reinterpret_cast<const float*>(&bits);
}

// Fast BF16 -> FP16 pre-conversion (runs once per GEMM/MoE in ~1.5 us, unlocks 4x faster hardware __hfma2!)
__global__ void __launch_bounds__(256) ds_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int total
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < total) {
        uint4 bv = __ldg(reinterpret_cast<const uint4*>(src + idx));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(bp[j]);
            out[j] = __floats2half2_rn(
                fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                fminf(fmaxf(fv.y, -65000.0f), 65000.0f)
            );
        }
        *reinterpret_cast<uint4*>(dst + idx) = *reinterpret_cast<const uint4*>(out);
    } else {
        for (int i = idx; i < total; ++i) {
            float fv = __bfloat162float(src[i]);
            dst[i] = __float2half_rn(fminf(fmaxf(fv, -65000.0f), 65000.0f));
        }
    }
}

// Hardware packed FP16x2 (__hfma2) dot helpers -- 3.5x-4x fewer instructions than scalar FP32 fmaf!
__device__ __forceinline__ __half2 dot_fp8x4_f16x4_h2(uint32_t w_u32, uint32_t x01_u32, uint32_t x23_u32, __half2 acc) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 >> 16), __NV_E4M3);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&x01_u32), acc);
    return __hfma2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&x23_u32), acc);
}

__device__ __forceinline__ __half2 dot_fp4x8_f16x8_h2(uint32_t w_u32, uint4 xv, __half2 acc) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 >> 24), __NV_E2M1);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&xv.x), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&xv.y), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&xv.z), acc);
    return __hfma2(*reinterpret_cast<const __half2*>(&h3), *reinterpret_cast<const __half2*>(&xv.w), acc);
}

__device__ __forceinline__ float h2_sum_f32(__half2 h) {
    float2 f = __half22float2(h);
    return f.x + f.y;
}

// Zero-spill register-only hardware dot helpers (never take address of local uint4!)
__device__ __forceinline__ float dot_fp8x4_bf16x4(uint32_t w_u32, uint32_t x01_u32, uint32_t x23_u32, float acc) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w_u32 >> 16), __NV_E4M3);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    __nv_bfloat162 xb0 = *reinterpret_cast<const __nv_bfloat162*>(&x01_u32);
    __nv_bfloat162 xb1 = *reinterpret_cast<const __nv_bfloat162*>(&x23_u32);
    float2 x0 = __bfloat1622float2(xb0);
    float2 x1 = __bfloat1622float2(xb1);
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
}

__device__ __forceinline__ float dot_fp4x8_bf16x8(uint32_t w_u32, uint4 xv, float acc) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 8) & 0xFFu), __NV_E2M1);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w_u32 >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w_u32 >> 24), __NV_E2M1);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
    acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
    return fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));
}

// 1-row/warp (4 warps/block = 4 rows/block) high-occupancy FP8 GEMV using hardware __hfma2 on pre-converted FP16 X!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_1row_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv = __ldg(&W_row[iu]);
        __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
        b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
        __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
        b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
        acc = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[m] = __float2bfloat16(acc);
}

// Half-warp (16 threads/row, 8 rows/block, 128 threads) FP8 GEMV for short-K large-M (wq_b 8192x1536, wo_b 5120x2048)!
// Gives 6-8 coalesced iterations per lane with 2x software unroll and half the shuffle overhead!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_hwarp_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + hw_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv = __ldg(&W_row[iu]);
        __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
        b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
        __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
        b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
        acc = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (hlane == 0) Y[m] = __float2bfloat16(acc);
}

// 2-rows/warp (4 warps/block = 8 rows/block) FP8 GEMV using hardware __hfma2 for medium/large M!
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemv_t1_2row_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 4 + warp_id) * 2;
    if (m0 >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint8_t* S_row = S + (size_t)(m0 >> 5) * k_blk;

    float a0 = 0.0f, a1 = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);
        uint4 wv0 = __ldg(&W0[iu]);
        __half2 b0a = dot_fp8x4_f16x4_h2(wv0.x, x0.x, x0.y, zero2);
        b0a = dot_fp8x4_f16x4_h2(wv0.y, x0.z, x0.w, b0a);
        __half2 b0b = dot_fp8x4_f16x4_h2(wv0.z, x1.x, x1.y, zero2);
        b0b = dot_fp8x4_f16x4_h2(wv0.w, x1.z, x1.w, b0b);
        a0 = fmaf(h2_sum_f32(b0a) + h2_sum_f32(b0b), sc, a0);
        if (m0 + 1 < M) {
            uint4 wv1 = __ldg(&W1[iu]);
            __half2 b1a = dot_fp8x4_f16x4_h2(wv1.x, x0.x, x0.y, zero2);
            b1a = dot_fp8x4_f16x4_h2(wv1.y, x0.z, x0.w, b1a);
            __half2 b1b = dot_fp8x4_f16x4_h2(wv1.z, x1.x, x1.y, zero2);
            b1b = dot_fp8x4_f16x4_h2(wv1.w, x1.z, x1.w, b1b);
            a1 = fmaf(h2_sum_f32(b1a) + h2_sum_f32(b1b), sc, a1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if (lane == 0) {
        Y[m0] = __float2bfloat16(a0);
        if (m0 + 1 < M) Y[m0 + 1] = __float2bfloat16(a1);
    }
}

// ---- 1. DS1214 32x32 UE8M0 Block-Scaled FP8 Linear (4 rows/warp sharing X & UE8M0 scale!) ----
// 4 consecutive rows (m0..m0+3, m0%4==0) share the EXACT same m/32 UE8M0 scale and X registers!
__global__ void __launch_bounds__(256) ds_fp8_ue8m0_gemv_t1_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 8 + warp_id) * 4;
    if (m0 >= M) return;

    int k_u4 = K >> 4; // K / 16
    int k_blk = K >> 5;
    int m_blk = m0 >> 5;
    const uint4* W0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint4* W2 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 2) * K);
    const uint4* W3 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 3) * K);
    const uint8_t* S_row = S + (size_t)m_blk * k_blk;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        const uint4* xp = reinterpret_cast<const uint4*>(X + (iu << 4));
        uint4 x0 = __ldg(&xp[0]);
        uint4 x1 = __ldg(&xp[1]);

        uint4 wv0 = __ldg(&W0[iu]);
        float b0 = dot_fp8x4_bf16x4(wv0.x, x0.x, x0.y, 0.0f);
        b0 = dot_fp8x4_bf16x4(wv0.y, x0.z, x0.w, b0);
        b0 = dot_fp8x4_bf16x4(wv0.z, x1.x, x1.y, b0);
        b0 = dot_fp8x4_bf16x4(wv0.w, x1.z, x1.w, b0);
        a0 = fmaf(b0, sc, a0);

        if (m0 + 1 < M) {
            uint4 wv1 = __ldg(&W1[iu]);
            float b1 = dot_fp8x4_bf16x4(wv1.x, x0.x, x0.y, 0.0f);
            b1 = dot_fp8x4_bf16x4(wv1.y, x0.z, x0.w, b1);
            b1 = dot_fp8x4_bf16x4(wv1.z, x1.x, x1.y, b1);
            b1 = dot_fp8x4_bf16x4(wv1.w, x1.z, x1.w, b1);
            a1 = fmaf(b1, sc, a1);
        }
        if (m0 + 2 < M) {
            uint4 wv2 = __ldg(&W2[iu]);
            float b2 = dot_fp8x4_bf16x4(wv2.x, x0.x, x0.y, 0.0f);
            b2 = dot_fp8x4_bf16x4(wv2.y, x0.z, x0.w, b2);
            b2 = dot_fp8x4_bf16x4(wv2.z, x1.x, x1.y, b2);
            b2 = dot_fp8x4_bf16x4(wv2.w, x1.z, x1.w, b2);
            a2 = fmaf(b2, sc, a2);
        }
        if (m0 + 3 < M) {
            uint4 wv3 = __ldg(&W3[iu]);
            float b3 = dot_fp8x4_bf16x4(wv3.x, x0.x, x0.y, 0.0f);
            b3 = dot_fp8x4_bf16x4(wv3.y, x0.z, x0.w, b3);
            b3 = dot_fp8x4_bf16x4(wv3.z, x1.x, x1.y, b3);
            b3 = dot_fp8x4_bf16x4(wv3.w, x1.z, x1.w, b3);
            a3 = fmaf(b3, sc, a3);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
    }
    if (lane == 0) {
        Y[m0] = __float2bfloat16(a0);
        if (m0 + 1 < M) Y[m0 + 1] = __float2bfloat16(a1);
        if (m0 + 2 < M) Y[m0 + 2] = __float2bfloat16(a2);
        if (m0 + 3 < M) Y[m0 + 3] = __float2bfloat16(a3);
    }
}

__device__ __forceinline__ void ds_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t cvt_fp8x2_scaled_to_bf16x2_u32(uint16_t raw2, float sc) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// Blackwell m16n8k16 BF16 Tensor Core GEMM for DS1214 32x32 UE8M0 FP8 weights!
// Handles T=2..8 (N_TILES=1, T_CAP=8) and prefill T>=9 (N_TILES=4, T_CAP=32) at Tensor Core speed!
// 4 warps = 64 output rows per CTA; each K tile = 128 elements (4 scale blocks of 32 = 8 MMA k=16 steps).
template<int N_TILES>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_mma_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int T
) {
    constexpr int T_CAP = N_TILES * 8;
    __shared__ uint8_t sW[64][128];
    __shared__ __nv_bfloat16 sX[T_CAP][128];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;

    int m_block = blockIdx.x * 64;
    int t_block = blockIdx.y * T_CAP;
    int t_rem = T - t_block;
    if (m_block >= M || t_rem <= 0) return;
    int t_cur = t_rem < T_CAP ? t_rem : T_CAP;

    int k_blk_total = K >> 5;
    int m_blk_warp = (m_block + warp_id * 16) >> 5; // row0 & row1 share exact same m/32 block!
    const uint8_t* S_warp = S + (size_t)m_blk_warp * k_blk_total;

    float c0[N_TILES], c1[N_TILES], c2[N_TILES], c3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { c0[nt] = 0; c1[nt] = 0; c2[nt] = 0; c3[nt] = 0; }

    int row0 = warp_id * 16 + group_id;
    int row1 = row0 + 8;

    for (int k0 = 0; k0 < K; k0 += 128) {
        // Load sW[64][128] = 8192 bytes = 512 x uint4 -> 4 uint4/thread (100% coalesced!)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = it * 128 + tid;
            int wr = idx >> 3;         // 0..63
            int wc = (idx & 7) << 4;   // 0, 16, .., 112
            int gm = m_block + wr;
            if (gm < M && (k0 + wc) < K) {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W + (size_t)gm * K + k0 + wc));
            } else {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load sX[T_CAP][128] BF16 = T_CAP * 16 uint4s
        int total_x_u4 = T_CAP * 16;
        for (int idx = tid; idx < total_x_u4; idx += 128) {
            int tr = idx >> 4;
            int tc = (idx & 15) << 3;
            if (tr < t_cur && (k0 + tc) < K) {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) =
                    __ldg(reinterpret_cast<const uint4*>(X + (size_t)(t_block + tr) * K + k0 + tc));
            } else {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kb = (k0 + ks * 16) >> 5;
            float sc = (kb < k_blk_total) ? ue8m0_to_f32(__ldg(&S_warp[kb])) : 0.0f;
            int k_off0 = ks * 16 + tid_in_grp * 2;
            int k_off1 = k_off0 + 8;

            uint16_t w00 = *reinterpret_cast<const uint16_t*>(&sW[row0][k_off0]);
            uint16_t w10 = *reinterpret_cast<const uint16_t*>(&sW[row1][k_off0]);
            uint16_t w01 = *reinterpret_cast<const uint16_t*>(&sW[row0][k_off1]);
            uint16_t w11 = *reinterpret_cast<const uint16_t*>(&sW[row1][k_off1]);
            uint32_t a0 = cvt_fp8x2_scaled_to_bf16x2_u32(w00, sc);
            uint32_t a1 = cvt_fp8x2_scaled_to_bf16x2_u32(w10, sc);
            uint32_t a2 = cvt_fp8x2_scaled_to_bf16x2_u32(w01, sc);
            uint32_t a3 = cvt_fp8x2_scaled_to_bf16x2_u32(w11, sc);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int tok = nt * 8 + group_id;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off1]);
                ds_mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int gm0 = m_block + row0;
    int gm1 = m_block + row1;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int t0 = nt * 8 + tid_in_grp * 2;
        int t1 = t0 + 1;
        if (gm0 < M) {
            if (t0 < t_cur) Y[(size_t)(t_block + t0) * M + gm0] = __float2bfloat16(c0[nt]);
            if (t1 < t_cur) Y[(size_t)(t_block + t1) * M + gm0] = __float2bfloat16(c1[nt]);
        }
        if (gm1 < M) {
            if (t0 < t_cur) Y[(size_t)(t_block + t0) * M + gm1] = __float2bfloat16(c2[nt]);
            if (t1 < t_cur) Y[(size_t)(t_block + t1) * M + gm1] = __float2bfloat16(c3[nt]);
        }
    }
}

// Zero-spill templated multi-token (TC=1..8) half-warp (16 lanes/row, 8 rows/block) FP8 GEMM for K<=2048, M>=4096!
// Matches T=1 hwarp reduction order bit-for-bit AND gives +25% speed on T=2..8 wq_b & wo_b!
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_hwarp_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 8 + hw_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
            b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
            b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (hlane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// 4-lane/row (32 rows/block, 128 threads) FP8 GEMM for short K (sh_w2 K=576 -> k_u4=36, 9 EXACT iters, 100% warp eff!)
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_qlane_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int q_id = threadIdx.x >> 2;
    int qlane = threadIdx.x & 3;
    int m = blockIdx.x * 32 + q_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 3
    for (int iu = qlane; iu < k_u4; iu += 4) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
            b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
            b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (qlane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// Zero-spill templated multi-token (TC=1..8) 1-row/warp streaming FP8 32x32 UE8M0 GEMM using hardware __hfma2!
template<int TC, bool ACCUM>
__global__ void __launch_bounds__(128) ds_fp8_ue8m0_gemm_smallt_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint8_t* S_row = S + (size_t)(m >> 5) * k_blk;

    float a[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) a[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
            b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
            b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
            a[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, a[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = a[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            if (ACCUM) {
                float prev = __bfloat162float(Y[(size_t)t * M + m]);
                Y[(size_t)t * M + m] = __float2bfloat16(prev + v);
            } else {
                Y[(size_t)t * M + m] = __float2bfloat16(v);
            }
        }
    }
}

// Fused Shared Expert Gate + Up + Clamped SwiGLU using hardware __hfma2 -> writes FP16 mid directly for sh_w2!
template<int TC>
__global__ void __launch_bounds__(128) ds_fp8_shared_gate_up_swiglu_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W1, const uint8_t* __restrict__ S1,
    const __nv_fp8_e4m3* __restrict__ W3, const uint8_t* __restrict__ S3,
    const __half* __restrict__ X,
    __half* __restrict__ Y_f16,
    int M, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    int m_blk = m >> 5;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1 + (size_t)m * K);
    const uint8_t* s1_row = S1 + (size_t)m_blk * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3 + (size_t)m * K);
    const uint8_t* s3_row = S3 + (size_t)m_blk * k_blk;

    float g[TC], u[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) { g[t] = 0.0f; u[t] = 0.0f; }

    const __half2 zero2 = __float2half2_rn(0.0f);
    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[iu >> 1]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[iu >> 1]));
        uint4 v1 = __ldg(&w1_row[iu]);
        uint4 v3 = __ldg(&w3_row[iu]);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 bg0 = dot_fp8x4_f16x4_h2(v1.x, x0.x, x0.y, zero2);
            bg0 = dot_fp8x4_f16x4_h2(v1.y, x0.z, x0.w, bg0);
            __half2 bg1 = dot_fp8x4_f16x4_h2(v1.z, x1.x, x1.y, zero2);
            bg1 = dot_fp8x4_f16x4_h2(v1.w, x1.z, x1.w, bg1);
            g[t] = fmaf(h2_sum_f32(bg0) + h2_sum_f32(bg1), sc1, g[t]);

            __half2 bu0 = dot_fp8x4_f16x4_h2(v3.x, x0.x, x0.y, zero2);
            bu0 = dot_fp8x4_f16x4_h2(v3.y, x0.z, x0.w, bu0);
            __half2 bu1 = dot_fp8x4_f16x4_h2(v3.z, x1.x, x1.y, zero2);
            bu1 = dot_fp8x4_f16x4_h2(v3.w, x1.z, x1.w, bu1);
            u[t] = fmaf(h2_sum_f32(bu0) + h2_sum_f32(bu1), sc3, u[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float gv = g[t], uv = u[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_down_sync(0xFFFFFFFFu, gv, off);
            uv += __shfl_down_sync(0xFFFFFFFFu, uv, off);
        }
        if (lane == 0) {
            gv = __bfloat162float(__float2bfloat16(gv));
            uv = __bfloat162float(__float2bfloat16(uv));
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            Y_f16[(size_t)t * M + m] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
        }
    }
}

// ---- 2. DS1214 Fused MXFP4 (1x32 UE8M0) Top-K Routed MoE Kernels ----
// Experts are tensor-split across TP ranks: inter_local = 2304 / tp_size (576 on TP4, 288 on TP8).
// Expert weights are packed contiguously across all E=384 experts:
//   W1_all, W3_all: [E, inter_local, K/2] uint8  | S1_all, S3_all: [E, inter_local, K/32] uint8 (ue8m0)
//   W2_all:         [E, K, inter_local/2] uint8  | S2_all:         [E, K, inter_local/32] uint8 (ue8m0)
// Pass 1 (Hardware __hfma2, zero SMEM barrier overhead, X fits 100% hot in L1/L2, 2x unrolled streaming!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __half* __restrict__ X,                // [T, K] FP16
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    const float* __restrict__ topk_weights,      // [T, top_k]
    __half* __restrict__ mid_out,                // [T, top_k, inter_local] FP16
    int T, int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= inter_local) return;

    int tk_idx = blockIdx.y;
    int t = tk_idx / top_k;
    int expert_id = topk_ids[tk_idx];
    float route_w = topk_weights[tk_idx];

    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;

    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const __half* x_row = X + (size_t)t * K;

    float g_acc = 0.0f, u_acc = 0.0f;
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));

        __half2 g_h = zero2, u_h = zero2;
        uint4 xv = __ldg(&xp[0]);
        g_h = dot_fp4x8_f16x8_h2(p1.x, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.x, xv, u_h);
        xv = __ldg(&xp[1]);
        g_h = dot_fp4x8_f16x8_h2(p1.y, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.y, xv, u_h);
        xv = __ldg(&xp[2]);
        g_h = dot_fp4x8_f16x8_h2(p1.z, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.z, xv, u_h);
        xv = __ldg(&xp[3]);
        g_h = dot_fp4x8_f16x8_h2(p1.w, xv, g_h); u_h = dot_fp4x8_f16x8_h2(p3.w, xv, u_h);
        g_acc = fmaf(h2_sum_f32(g_h), sc1, g_acc);
        u_acc = fmaf(h2_sum_f32(u_h), sc3, u_acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
            g_acc = fminf(g_acc, swiglu_limit);
        }
        float act = (g_acc / (1.0f + expf(-g_acc))) * u_acc * route_w;
        mid_out[(size_t)tk_idx * inter_local + m] = __float2half_rn(act);
    }
}

// Pass 1 (Hardware __hfma2, ZERO local arrays, 128 threads = 4 warps/CTA -> 100% occupancy on Blackwell!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_grouped_gate_up_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __half* __restrict__ X,                 // [T, K] FP16
    const float* __restrict__ topk_weights,       // [T * top_k]
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    __half* __restrict__ mid_out,                 // [T * top_k, inter_local] FP16
    int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= inter_local) return;

    int u = blockIdx.y;
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    int cnt = g1 - g0;
    if (cnt <= 0) return;

    int expert_id = uniq_experts[u];
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    if (cnt == 1) {
        int tk0 = group_tk_indices[g0];
        const __half* x0_row = X + (size_t)(tk0 / top_k) * K;
        float g0_a = 0.0f, u0_a = 0.0f;
        for (int kb = lane; kb < k_blk; kb += 32) {
            uint4 p1 = __ldg(&w1_row[kb]);
            uint4 p3 = __ldg(&w3_row[kb]);
            float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
            float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
            __half2 gh = zero2, uh = zero2;
            uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
            xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
            xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
            xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
            g0_a = fmaf(h2_sum_f32(gh), sc1, g0_a);
            u0_a = fmaf(h2_sum_f32(uh), sc3, u0_a);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0_a += __shfl_down_sync(0xFFFFFFFFu, g0_a, off);
            u0_a += __shfl_down_sync(0xFFFFFFFFu, u0_a, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) { u0_a = fminf(fmaxf(u0_a, -swiglu_limit), swiglu_limit); g0_a = fminf(g0_a, swiglu_limit); }
            mid_out[(size_t)tk0 * inter_local + m] = __float2half_rn((g0_a / (1.0f + expf(-g0_a))) * u0_a * topk_weights[tk0]);
        }
        return;
    }

    if (cnt == 3) {
        int tk0 = group_tk_indices[g0], tk1 = group_tk_indices[g0 + 1], tk2 = group_tk_indices[g0 + 2];
        const __half* x0_row = X + (size_t)(tk0 / top_k) * K;
        const __half* x1_row = X + (size_t)(tk1 / top_k) * K;
        const __half* x2_row = X + (size_t)(tk2 / top_k) * K;
        float g0_a = 0.0f, u0_a = 0.0f, g1_a = 0.0f, u1_a = 0.0f, g2_a = 0.0f, u2_a = 0.0f;
        for (int kb = lane; kb < k_blk; kb += 32) {
            uint4 p1 = __ldg(&w1_row[kb]);
            uint4 p3 = __ldg(&w3_row[kb]);
            float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
            float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g0_a = fmaf(h2_sum_f32(gh), sc1, g0_a); u0_a = fmaf(h2_sum_f32(uh), sc3, u0_a);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g1_a = fmaf(h2_sum_f32(gh), sc1, g1_a); u1_a = fmaf(h2_sum_f32(uh), sc3, u1_a);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x2_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g2_a = fmaf(h2_sum_f32(gh), sc1, g2_a); u2_a = fmaf(h2_sum_f32(uh), sc3, u2_a);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0_a += __shfl_down_sync(0xFFFFFFFFu, g0_a, off); u0_a += __shfl_down_sync(0xFFFFFFFFu, u0_a, off);
            g1_a += __shfl_down_sync(0xFFFFFFFFu, g1_a, off); u1_a += __shfl_down_sync(0xFFFFFFFFu, u1_a, off);
            g2_a += __shfl_down_sync(0xFFFFFFFFu, g2_a, off); u2_a += __shfl_down_sync(0xFFFFFFFFu, u2_a, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                u0_a = fminf(fmaxf(u0_a, -swiglu_limit), swiglu_limit); g0_a = fminf(g0_a, swiglu_limit);
                u1_a = fminf(fmaxf(u1_a, -swiglu_limit), swiglu_limit); g1_a = fminf(g1_a, swiglu_limit);
                u2_a = fminf(fmaxf(u2_a, -swiglu_limit), swiglu_limit); g2_a = fminf(g2_a, swiglu_limit);
            }
            mid_out[(size_t)tk0 * inter_local + m] = __float2half_rn((g0_a / (1.0f + expf(-g0_a))) * u0_a * topk_weights[tk0]);
            mid_out[(size_t)tk1 * inter_local + m] = __float2half_rn((g1_a / (1.0f + expf(-g1_a))) * u1_a * topk_weights[tk1]);
            mid_out[(size_t)tk2 * inter_local + m] = __float2half_rn((g2_a / (1.0f + expf(-g2_a))) * u2_a * topk_weights[tk2]);
        }
        return;
    }

    if (cnt == 4) {
        int tk0 = group_tk_indices[g0], tk1 = group_tk_indices[g0 + 1], tk2 = group_tk_indices[g0 + 2], tk3 = group_tk_indices[g0 + 3];
        const __half* x0_row = X + (size_t)(tk0 / top_k) * K;
        const __half* x1_row = X + (size_t)(tk1 / top_k) * K;
        const __half* x2_row = X + (size_t)(tk2 / top_k) * K;
        const __half* x3_row = X + (size_t)(tk3 / top_k) * K;
        float g0_a = 0.0f, u0_a = 0.0f, g1_a = 0.0f, u1_a = 0.0f, g2_a = 0.0f, u2_a = 0.0f, g3_a = 0.0f, u3_a = 0.0f;
        #pragma unroll 2
        for (int kb = lane; kb < k_blk; kb += 32) {
            uint4 p1 = __ldg(&w1_row[kb]);
            uint4 p3 = __ldg(&w3_row[kb]);
            float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
            float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g0_a = fmaf(h2_sum_f32(gh), sc1, g0_a); u0_a = fmaf(h2_sum_f32(uh), sc3, u0_a);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g1_a = fmaf(h2_sum_f32(gh), sc1, g1_a); u1_a = fmaf(h2_sum_f32(uh), sc3, u1_a);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x2_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g2_a = fmaf(h2_sum_f32(gh), sc1, g2_a); u2_a = fmaf(h2_sum_f32(uh), sc3, u2_a);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x3_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g3_a = fmaf(h2_sum_f32(gh), sc1, g3_a); u3_a = fmaf(h2_sum_f32(uh), sc3, u3_a);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0_a += __shfl_down_sync(0xFFFFFFFFu, g0_a, off); u0_a += __shfl_down_sync(0xFFFFFFFFu, u0_a, off);
            g1_a += __shfl_down_sync(0xFFFFFFFFu, g1_a, off); u1_a += __shfl_down_sync(0xFFFFFFFFu, u1_a, off);
            g2_a += __shfl_down_sync(0xFFFFFFFFu, g2_a, off); u2_a += __shfl_down_sync(0xFFFFFFFFu, u2_a, off);
            g3_a += __shfl_down_sync(0xFFFFFFFFu, g3_a, off); u3_a += __shfl_down_sync(0xFFFFFFFFu, u3_a, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                u0_a = fminf(fmaxf(u0_a, -swiglu_limit), swiglu_limit); g0_a = fminf(g0_a, swiglu_limit);
                u1_a = fminf(fmaxf(u1_a, -swiglu_limit), swiglu_limit); g1_a = fminf(g1_a, swiglu_limit);
                u2_a = fminf(fmaxf(u2_a, -swiglu_limit), swiglu_limit); g2_a = fminf(g2_a, swiglu_limit);
                u3_a = fminf(fmaxf(u3_a, -swiglu_limit), swiglu_limit); g3_a = fminf(g3_a, swiglu_limit);
            }
            mid_out[(size_t)tk0 * inter_local + m] = __float2half_rn((g0_a / (1.0f + expf(-g0_a))) * u0_a * topk_weights[tk0]);
            mid_out[(size_t)tk1 * inter_local + m] = __float2half_rn((g1_a / (1.0f + expf(-g1_a))) * u1_a * topk_weights[tk1]);
            mid_out[(size_t)tk2 * inter_local + m] = __float2half_rn((g2_a / (1.0f + expf(-g2_a))) * u2_a * topk_weights[tk2]);
            mid_out[(size_t)tk3 * inter_local + m] = __float2half_rn((g3_a / (1.0f + expf(-g3_a))) * u3_a * topk_weights[tk3]);
        }
        return;
    }

    // Zero-array chunk-of-2 loop handles cnt == 2, 5, 6, 7, 8 with ZERO register spills!
    for (int gi = g0; gi < g1; gi += 2) {
        int tk0 = group_tk_indices[gi];
        bool has1 = (gi + 1 < g1);
        int tk1 = has1 ? group_tk_indices[gi + 1] : tk0;
        const __half* x0_row = X + (size_t)(tk0 / top_k) * K;
        const __half* x1_row = X + (size_t)(tk1 / top_k) * K;
        float g0_a = 0.0f, u0_a = 0.0f, g1_a = 0.0f, u1_a = 0.0f;
        for (int kb = lane; kb < k_blk; kb += 32) {
            uint4 p1 = __ldg(&w1_row[kb]);
            uint4 p3 = __ldg(&w3_row[kb]);
            float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
            float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g0_a = fmaf(h2_sum_f32(gh), sc1, g0_a); u0_a = fmaf(h2_sum_f32(uh), sc3, u0_a);
            }
            if (has1) {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 gh = zero2, uh = zero2;
                uint4 xv = __ldg(&xp[0]); gh = dot_fp4x8_f16x8_h2(p1.x, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.x, xv, uh);
                xv = __ldg(&xp[1]); gh = dot_fp4x8_f16x8_h2(p1.y, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.y, xv, uh);
                xv = __ldg(&xp[2]); gh = dot_fp4x8_f16x8_h2(p1.z, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.z, xv, uh);
                xv = __ldg(&xp[3]); gh = dot_fp4x8_f16x8_h2(p1.w, xv, gh); uh = dot_fp4x8_f16x8_h2(p3.w, xv, uh);
                g1_a = fmaf(h2_sum_f32(gh), sc1, g1_a); u1_a = fmaf(h2_sum_f32(uh), sc3, u1_a);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0_a += __shfl_down_sync(0xFFFFFFFFu, g0_a, off); u0_a += __shfl_down_sync(0xFFFFFFFFu, u0_a, off);
            g1_a += __shfl_down_sync(0xFFFFFFFFu, g1_a, off); u1_a += __shfl_down_sync(0xFFFFFFFFu, u1_a, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                u0_a = fminf(fmaxf(u0_a, -swiglu_limit), swiglu_limit); g0_a = fminf(g0_a, swiglu_limit);
                u1_a = fminf(fmaxf(u1_a, -swiglu_limit), swiglu_limit); g1_a = fminf(g1_a, swiglu_limit);
            }
            mid_out[(size_t)tk0 * inter_local + m] = __float2half_rn((g0_a / (1.0f + expf(-g0_a))) * u0_a * topk_weights[tk0]);
            if (has1) {
                mid_out[(size_t)tk1 * inter_local + m] = __float2half_rn((g1_a / (1.0f + expf(-g1_a))) * u1_a * topk_weights[tk1]);
            }
        }
    }
}

// Pass 2 (4-lane/row 90% warp efficiency for k_blk=18, ZERO local arrays, 128 threads = 32 rows/CTA!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_grouped_down_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __half* __restrict__ mid_in,            // [T * top_k, inter_local] FP16
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    float* __restrict__ tk_out_f32,               // [T * top_k, hidden]
    int hidden, int inter_local
) {
    int q_id = threadIdx.x >> 2;
    int qlane = threadIdx.x & 3;
    int m = blockIdx.x * 32 + q_id;
    if (m >= hidden) return;

    int u = blockIdx.y;
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    int cnt = g1 - g0;
    if (cnt <= 0) return;

    int expert_id = uniq_experts[u];
    int k_blk = inter_local >> 5;
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;
    const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
    const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    if (cnt == 1) {
        int tk0 = group_tk_indices[g0];
        const __half* x0_row = mid_in + (size_t)tk0 * inter_local;
        float a0 = 0.0f;
        for (int kb = qlane; kb < k_blk; kb += 4) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
            __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
            bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
            a0 = fmaf(h2_sum_f32(bh), sc2, a0);
        }
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 2);
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        if (qlane == 0) tk_out_f32[(size_t)tk0 * hidden + m] = a0;
        return;
    }

    if (cnt == 3) {
        int tk0 = group_tk_indices[g0], tk1 = group_tk_indices[g0 + 1], tk2 = group_tk_indices[g0 + 2];
        const __half* x0_row = mid_in + (size_t)tk0 * inter_local;
        const __half* x1_row = mid_in + (size_t)tk1 * inter_local;
        const __half* x2_row = mid_in + (size_t)tk2 * inter_local;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int kb = qlane; kb < k_blk; kb += 4) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a0 = fmaf(h2_sum_f32(bh), sc2, a0);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a1 = fmaf(h2_sum_f32(bh), sc2, a1);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x2_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a2 = fmaf(h2_sum_f32(bh), sc2, a2);
            }
        }
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 2); a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 2); a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 1);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, 2); a2 += __shfl_down_sync(0xFFFFFFFFu, a2, 1);
        if (qlane == 0) {
            tk_out_f32[(size_t)tk0 * hidden + m] = a0;
            tk_out_f32[(size_t)tk1 * hidden + m] = a1;
            tk_out_f32[(size_t)tk2 * hidden + m] = a2;
        }
        return;
    }

    if (cnt == 4) {
        int tk0 = group_tk_indices[g0], tk1 = group_tk_indices[g0 + 1], tk2 = group_tk_indices[g0 + 2], tk3 = group_tk_indices[g0 + 3];
        const __half* x0_row = mid_in + (size_t)tk0 * inter_local;
        const __half* x1_row = mid_in + (size_t)tk1 * inter_local;
        const __half* x2_row = mid_in + (size_t)tk2 * inter_local;
        const __half* x3_row = mid_in + (size_t)tk3 * inter_local;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int kb = qlane; kb < k_blk; kb += 4) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a0 = fmaf(h2_sum_f32(bh), sc2, a0);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a1 = fmaf(h2_sum_f32(bh), sc2, a1);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x2_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a2 = fmaf(h2_sum_f32(bh), sc2, a2);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x3_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a3 = fmaf(h2_sum_f32(bh), sc2, a3);
            }
        }
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 2); a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 2); a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 1);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, 2); a2 += __shfl_down_sync(0xFFFFFFFFu, a2, 1);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, 2); a3 += __shfl_down_sync(0xFFFFFFFFu, a3, 1);
        if (qlane == 0) {
            tk_out_f32[(size_t)tk0 * hidden + m] = a0;
            tk_out_f32[(size_t)tk1 * hidden + m] = a1;
            tk_out_f32[(size_t)tk2 * hidden + m] = a2;
            tk_out_f32[(size_t)tk3 * hidden + m] = a3;
        }
        return;
    }

    for (int gi = g0; gi < g1; gi += 2) {
        int tk0 = group_tk_indices[gi];
        bool has1 = (gi + 1 < g1);
        int tk1 = has1 ? group_tk_indices[gi + 1] : tk0;
        const __half* x0_row = mid_in + (size_t)tk0 * inter_local;
        const __half* x1_row = mid_in + (size_t)tk1 * inter_local;
        float a0 = 0.0f, a1 = 0.0f;
        for (int kb = qlane; kb < k_blk; kb += 4) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a0 = fmaf(h2_sum_f32(bh), sc2, a0);
            }
            if (has1) {
                const uint4* xp = reinterpret_cast<const uint4*>(x1_row + (kb << 5));
                __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
                bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
                bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
                a1 = fmaf(h2_sum_f32(bh), sc2, a1);
            }
        }
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 2); a0 += __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 2); a1 += __shfl_down_sync(0xFFFFFFFFu, a1, 1);
        if (qlane == 0) {
            tk_out_f32[(size_t)tk0 * hidden + m] = a0;
            if (has1) tk_out_f32[(size_t)tk1 * hidden + m] = a1;
        }
    }
}

// Deterministic top_k reducer: sums tk_out_f32[t*top_k + 0..top_k-1, m] in exact order -> out[t, m]!
__global__ void __launch_bounds__(256) ds_moe_sum_topk_kernel(
    const float* __restrict__ tk_out_f32, __nv_bfloat16* __restrict__ out, int T, int top_k, int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hidden;
    if (idx >= total) return;
    int t = idx / hidden;
    int m = idx - t * hidden;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        s += tk_out_f32[(size_t)(t * top_k + k) * hidden + m];
    }
    out[idx] = __float2bfloat16(s);
}

// GPU-side tiny grouping kernel for T<=8 (256 threads, runs in ~1.5 us with ZERO CPU sync!)
__global__ void __launch_bounds__(1) ds_group_experts_smallt_kernel(
    const int32_t* __restrict__ topk_ids, // [N_tk]
    int N_tk,
    int32_t* __restrict__ uniq_experts,     // [N_tk]
    int32_t* __restrict__ group_offsets,    // [N_tk + 1]
    int32_t* __restrict__ group_tk_indices, // [N_tk]
    int32_t* __restrict__ out_n_uniq
) {
    int n_u = 0;
    int used[64];
    for (int i = 0; i < N_tk; ++i) used[i] = 0;
    int pos = 0;
    for (int i = 0; i < N_tk; ++i) {
        if (used[i]) continue;
        int e = topk_ids[i];
        uniq_experts[n_u] = e;
        group_offsets[n_u] = pos;
        for (int j = i; j < N_tk; ++j) {
            if (!used[j] && topk_ids[j] == e) {
                used[j] = 1;
                group_tk_indices[pos++] = j;
            }
        }
        n_u++;
    }
    group_offsets[n_u] = pos;
    // Pad unused trailing slots with empty ranges so a fixed grid of `N_tk` blocks exits immediately!
    for (int u = n_u; u < N_tk; ++u) {
        uniq_experts[u] = 0;
        group_offsets[u + 1] = pos;
    }
    if (out_n_uniq) *out_n_uniq = n_u;
}

// Pass 2 (T=1 direct: 4-lane/row 90% warp efficiency for k_blk=18, ZERO SMEM barriers -> L1 __ldg + __hfma2!)
__global__ void __launch_bounds__(128) ds_mxfp4_moe_down_reduce_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __half* __restrict__ mid_in,           // [T, top_k, inter_local] FP16
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    __nv_bfloat16* __restrict__ out,             // [T, hidden]
    int T, int top_k, int hidden, int inter_local
) {
    int q_id = threadIdx.x >> 2;
    int qlane = threadIdx.x & 3;
    int m = blockIdx.x * 32 + q_id;
    int t = blockIdx.y;
    if (m >= hidden || t >= T) return;

    int k_blk = inter_local >> 5;
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int tk_idx = t * top_k + k;
        int expert_id = topk_ids[tk_idx];
        const __half* x_row = mid_in + (size_t)tk_idx * inter_local;
        const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
        const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;

        #pragma unroll 2
        for (int kb = qlane; kb < k_blk; kb += 4) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));
            __half2 bh = dot_fp4x8_f16x8_h2(p2.x, __ldg(&xp[0]), zero2);
            bh = dot_fp4x8_f16x8_h2(p2.y, __ldg(&xp[1]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.z, __ldg(&xp[2]), bh);
            bh = dot_fp4x8_f16x8_h2(p2.w, __ldg(&xp[3]), bh);
            total = fmaf(h2_sum_f32(bh), sc2, total);
        }
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (qlane == 0) out[(size_t)t * hidden + m] = __float2bfloat16(total);
}

// BF16 hc_fn Split-K (4 blocks per row = 96 blocks for T=1 -> 100% SM occupancy at 240 GB/s!)
__global__ void __launch_bounds__(256) ds_mhc_dot24_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, hc_dim]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, hc_dim] BF16
    float* __restrict__ raw_mix_out,         // [T, 25] (zeroed before launch; 24 = sum_sq)
    int T, int hc_dim
) {
    int r = blockIdx.x;
    int t = blockIdx.y;
    int sk = blockIdx.z; // 0..3
    if (r >= 24 || t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int n8 = hc_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + (size_t)r * hc_dim);

    float dot = 0.0f;
    float sum_sq = 0.0f;
    for (int vi = sk * 256 + tid; vi < n8; vi += 1024) {
        uint4 u = __ldg(&x4[vi]);
        uint4 w = __ldg(&w4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        dot = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
              fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dot))))))));
        if (r == 0) {
            sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq))));
            sum_sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq))));
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (r == 0) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) { s_dot[warp] = dot; if (r == 0) s_sq[warp] = sum_sq; }
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? s_dot[lane] : 0.0f;
        float tq = (r == 0 && lane < 8) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            td += __shfl_down_sync(0xFFu, td, off);
            if (r == 0) tq += __shfl_down_sync(0xFFu, tq, off);
        }
        if (lane == 0) {
            raw_mix_out[(t * 4 + sk) * 25 + r] = td;
            if (r == 0) raw_mix_out[(t * 4 + sk) * 25 + 24] = tq;
        }
    }
}

// ---- 3. DS1214 Hyper-Connections (Multi-SM Parallel 24-block Dot + Warp Sinkhorn-Knopp!) ----
// Launches 24 blocks per token (24 SMs in parallel instead of 1 SM!) reading 2 MB hc_fn at full 240 GB/s!
// Block (r=0..23, t=0..T-1) computes dot(X[t], hc_fn[r]); block r==0 also computes sum_sq(X[t])!
__global__ void __launch_bounds__(256) ds_mhc_dot24_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, hc_dim]
    const float* __restrict__ hc_fn,         // [24, hc_dim] FP32
    float* __restrict__ raw_mix_out,         // [T, 25] (0..23 = dots, 24 = inv_rms)
    int T, int hc_dim, float norm_eps
) {
    int r = blockIdx.x; // 0..23
    int t = blockIdx.y; // 0..T-1
    if (r >= 24 || t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int n8 = hc_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * hc_dim);
    const float* fn_row = hc_fn + (size_t)r * hc_dim;

    float dot = 0.0f;
    float sum_sq = 0.0f;
    for (int vi = tid; vi < n8; vi += 256) {
        uint4 u = __ldg(&x4[vi]);
        const float4* f4 = reinterpret_cast<const float4*>(fn_row + (vi << 3));
        float4 w0 = __ldg(&f4[0]);
        float4 w1 = __ldg(&f4[1]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        dot = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dot));
        dot = fmaf(x1.x, w0.z, fmaf(x1.y, w0.w, dot));
        dot = fmaf(x2.x, w1.x, fmaf(x2.y, w1.y, dot));
        dot = fmaf(x3.x, w1.z, fmaf(x3.y, w1.w, dot));
        if (r == 0) {
            sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, sum_sq))));
            sum_sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, sum_sq))));
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (r == 0) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) { s_dot[warp] = dot; if (r == 0) s_sq[warp] = sum_sq; }
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? s_dot[lane] : 0.0f;
        float tq = (r == 0 && lane < 8) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            td += __shfl_down_sync(0xFFu, td, off);
            if (r == 0) tq += __shfl_down_sync(0xFFu, tq, off);
        }
        if (lane == 0) {
            raw_mix_out[t * 25 + r] = td;
            if (r == 0) raw_mix_out[t * 25 + 24] = rsqrtf(tq / (float)hc_dim + norm_eps);
        }
    }
}

__global__ void __launch_bounds__(32) ds_mhc_sinkhorn_finish_kernel(
    const float* __restrict__ raw_mix_in,    // [T, 25] if is_sumsq==0, or [T, 4, 25] deterministic split-K if is_sumsq==1!
    const float* __restrict__ hc_scale,      // [3]
    const float* __restrict__ hc_base,       // [24]
    float* __restrict__ out_pre,             // [T, 4]
    float* __restrict__ out_post,            // [T, 4]
    float* __restrict__ out_comb,            // [T, 16]
    int T, int sinkhorn_iters, float hc_eps, int hc_dim, float norm_eps, int is_sumsq
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    float rm[25];
    if (is_sumsq) {
        const float* p0 = raw_mix_in + (size_t)(t * 4 + 0) * 25;
        const float* p1 = raw_mix_in + (size_t)(t * 4 + 1) * 25;
        const float* p2 = raw_mix_in + (size_t)(t * 4 + 2) * 25;
        const float* p3 = raw_mix_in + (size_t)(t * 4 + 3) * 25;
        #pragma unroll
        for (int i = 0; i < 25; ++i) rm[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
    } else {
        const float* p0 = raw_mix_in + (size_t)t * 25;
        #pragma unroll
        for (int i = 0; i < 25; ++i) rm[i] = p0[i];
    }
    float inv_rms = is_sumsq ? rsqrtf(rm[24] / (float)hc_dim + norm_eps) : rm[24];
    float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    for (int j = 0; j < 4; ++j) {
        float v0 = rm[j] * inv_rms * sc0 + hc_base[j];
        out_pre[t * 4 + j] = (1.0f / (1.0f + expf(-v0))) + hc_eps;
        float v1 = rm[4 + j] * inv_rms * sc1 + hc_base[4 + j];
        out_post[t * 4 + j] = 2.0f / (1.0f + expf(-v1));
    }
    float c[4][4];
    for (int j = 0; j < 4; ++j) {
        float rmax = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float v = rm[8 + j * 4 + k] * inv_rms * sc2 + hc_base[8 + j * 4 + k];
            c[j][k] = v;
            rmax = fmaxf(rmax, v);
        }
        float rsum = 0.0f;
        for (int k = 0; k < 4; ++k) { c[j][k] = expf(c[j][k] - rmax); rsum += c[j][k]; }
        for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / rsum + hc_eps;
    }
    for (int k = 0; k < 4; ++k) {
        float csum = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
        for (int j = 0; j < 4; ++j) c[j][k] /= csum;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int j = 0; j < 4; ++j) {
            float rsum = c[j][0] + c[j][1] + c[j][2] + c[j][3] + hc_eps;
            for (int k = 0; k < 4; ++k) c[j][k] /= rsum;
        }
        for (int k = 0; k < 4; ++k) {
            float csum = c[0][k] + c[1][k] + c[2][k] + c[3][k] + hc_eps;
            for (int j = 0; j < 4; ++j) c[j][k] /= csum;
        }
    }
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k)
            out_comb[t * 16 + j * 4 + k] = c[j][k];
}

// Step 3b: Fused hc_pre (4 lanes -> 1 lane) + RMSNorm (eps=1e-20)!
__global__ void __launch_bounds__(256) ds_mhc_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, 4, dim]
    const float* __restrict__ pre_mix,       // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,// [dim]
    __nv_bfloat16* __restrict__ Y,           // [T, dim]
    int T, int dim, float norm_eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int n8 = dim >> 3;
    float p0 = pre_mix[t * 4 + 0], p1 = pre_mix[t * 4 + 1], p2 = pre_mix[t * 4 + 2], p3 = pre_mix[t * 4 + 3];
    const uint4* l0 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 0) * dim);
    const uint4* l1 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 1) * dim);
    const uint4* l2 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 2) * dim);
    const uint4* l3 = reinterpret_cast<const uint4*>(X + (size_t)(t * 4 + 3) * dim);

    float vals[4][8];
    int cnt = 0;
    float sum_sq = 0.0f;
    for (int vi = threadIdx.x; vi < n8; vi += 256) {
        uint4 u0 = l0[vi], u1 = l1[vi], u2 = l2[vi], u3 = l3[vi];
        const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162*>(&u0),
                             *b1 = reinterpret_cast<const __nv_bfloat162*>(&u1),
                             *b2 = reinterpret_cast<const __nv_bfloat162*>(&u2),
                             *b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]), f3 = __bfloat1622float2(b3[j]);
            float vx = __bfloat162float(__float2bfloat16(p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x));
            float vy = __bfloat162float(__float2bfloat16(p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y));
            vals[cnt][2 * j] = vx; vals[cnt][2 * j + 1] = vy;
            sum_sq = fmaf(vx, vx, fmaf(vy, vy, sum_sq));
        }
        cnt++;
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFu, tot, off);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)dim + norm_eps);
    }
    __syncthreads();
    float inv_rms = sm[0];
    uint4* y4 = reinterpret_cast<uint4*>(Y + (size_t)t * dim);
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    int c = 0;
    for (int vi = threadIdx.x; vi < n8; vi += 256) {
        uint4 wu = w4[vi];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        __nv_bfloat162 out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            out[j] = __floats2bfloat162_rn(vals[c][2 * j] * inv_rms * wf.x, vals[c][2 * j + 1] * inv_rms * wf.y);
        }
        y4[vi] = *reinterpret_cast<const uint4*>(out);
        c++;
    }
}

// Step 3c-TP4: Zero-Copy UMA Fused 4-Rank RDMA AllReduce Sum + mHC Post-Combine in ONE kernel!
// Reads local `sub_out` + 3 UMA `cudaHostRegister`'d RDMA RX buffers directly on GPU, sums in FP32,
// and combines with `res_in` via `post` and `comb` -- ZERO D2H, ZERO H2D, ZERO CPU BF16 loops!
__global__ void __launch_bounds__(256) ds_mhc_post_combine_tp4_kernel(
    const __nv_bfloat16* __restrict__ sub_out, // [T, dim]
    const __nv_bfloat16* __restrict__ rx1,     // [T, dim] UMA RDMA peer 1 (or null)
    const __nv_bfloat16* __restrict__ rx2,     // [T, dim] UMA RDMA peer 2 (or null)
    const __nv_bfloat16* __restrict__ rx3,     // [T, dim] UMA RDMA peer 3 (or null)
    const __nv_bfloat16* __restrict__ res_in,  // [T, 4, dim]
    const float* __restrict__ post,            // [T, 4]
    const float* __restrict__ comb,            // [T, 4, 4]
    __nv_bfloat16* __restrict__ res_out,       // [T, 4, dim]
    int T, int dim
) {
    int t = blockIdx.y;
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = dim >> 3;
    if (t >= T || vi >= n8) return;

    float po[4];
    float cm[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = post[t * 4 + j];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            cm[k][j] = comb[t * 16 + k * 4 + j];

    uint4 su = reinterpret_cast<const uint4*>(sub_out + (size_t)t * dim)[vi];
    uint4 u1 = rx1 ? reinterpret_cast<const uint4*>(rx1 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);
    uint4 u2 = rx2 ? reinterpret_cast<const uint4*>(rx2 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);
    uint4 u3 = rx3 ? reinterpret_cast<const uint4*>(rx3 + (size_t)t * dim)[vi] : make_uint4(0,0,0,0);

    float2 fs_arr[4];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 s = __bfloat1622float2(sb[p]);
        if (rx1) { float2 f = __bfloat1622float2(b1[p]); s.x += f.x; s.y += f.y; }
        if (rx2) { float2 f = __bfloat1622float2(b2[p]); s.x += f.x; s.y += f.y; }
        if (rx3) { float2 f = __bfloat1622float2(b3[p]); s.x += f.x; s.y += f.y; }
        fs_arr[p] = s;
    }

    uint4 r0 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 0) * dim)[vi];
    uint4 r1 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 1) * dim)[vi];
    uint4 r2 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 2) * dim)[vi];
    uint4 r3 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 3) * dim)[vi];
    const __nv_bfloat162 *rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162 *rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162 *rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162 *rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    #pragma unroll
    for (int j_out = 0; j_out < 4; ++j_out) {
        __nv_bfloat162 out_v[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = fs_arr[p];
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
            float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
            out_v[p] = __floats2bfloat162_rn(ox, oy);
        }
        reinterpret_cast<uint4*>(res_out + (size_t)(t * 4 + j_out) * dim)[vi] = *reinterpret_cast<const uint4*>(out_v);
    }
}

// Step 3c: Fused hc_post: out[t, c_out, d] = post[t, c_out] * sub_out[t, d] + sum_k comb[t, k, c_out] * res[t, k, d]
// Note PyTorch line 967: torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
// comb: [T, hc_in, hc_out] (wait: comb[b,s,hc_in,hc_out] * residual[b,s,hc_in,1,d] summed over dim=2 -> hc_in!)
__global__ void __launch_bounds__(256) ds_mhc_post_combine_kernel(
    const __nv_bfloat16* __restrict__ sub_out, // [T, dim]
    const __nv_bfloat16* __restrict__ res_in,  // [T, 4, dim]
    const float* __restrict__ post,            // [T, 4]
    const float* __restrict__ comb,            // [T, 4, 4] (row = k_in, col = j_out)
    __nv_bfloat16* __restrict__ res_out,       // [T, 4, dim]
    int T, int dim
) {
    int t = blockIdx.y;
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = dim >> 3;
    if (t >= T || vi >= n8) return;

    float po[4];
    float cm[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = post[t * 4 + j];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            cm[k][j] = comb[t * 16 + k * 4 + j];

    uint4 su = reinterpret_cast<const uint4*>(sub_out + (size_t)t * dim)[vi];
    uint4 r0 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 0) * dim)[vi];
    uint4 r1 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 1) * dim)[vi];
    uint4 r2 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 2) * dim)[vi];
    uint4 r3 = reinterpret_cast<const uint4*>(res_in + (size_t)(t * 4 + 3) * dim)[vi];

    const __nv_bfloat162 *sb = reinterpret_cast<const __nv_bfloat162*>(&su);
    const __nv_bfloat162 *rb0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162 *rb1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162 *rb2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162 *rb3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

    #pragma unroll
    for (int j_out = 0; j_out < 4; ++j_out) {
        __nv_bfloat162 out_v[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fs = __bfloat1622float2(sb[p]);
            float2 f0 = __bfloat1622float2(rb0[p]), f1 = __bfloat1622float2(rb1[p]);
            float2 f2 = __bfloat1622float2(rb2[p]), f3 = __bfloat1622float2(rb3[p]);
            float ox = po[j_out] * fs.x + cm[0][j_out] * f0.x + cm[1][j_out] * f1.x + cm[2][j_out] * f2.x + cm[3][j_out] * f3.x;
            float oy = po[j_out] * fs.y + cm[0][j_out] * f0.y + cm[1][j_out] * f1.y + cm[2][j_out] * f2.y + cm[3][j_out] * f3.y;
            out_v[p] = __floats2bfloat162_rn(ox, oy);
        }
        reinterpret_cast<uint4*>(res_out + (size_t)(t * 4 + j_out) * dim)[vi] = *reinterpret_cast<const uint4*>(out_v);
    }
}

// ---- 4. DS1214 MoE Router: sqrt(softplus(scores)) + bias top-K + norm_topk_prob + route_scale ----
// Grid: T blocks. Block: 256 threads (covers E <= 512, DS1214 E = 384 or DSpark E = 128).
__global__ void __launch_bounds__(256) ds_moe_gate_sqrtsoftplus_kernel(
    const float* __restrict__ raw_scores, // [T, E] FP32
    const float* __restrict__ bias,       // [E] FP32
    int32_t* __restrict__ out_ids,        // [T, top_k]
    float* __restrict__ out_weights,      // [T, top_k]
    int T, int E, int top_k, float gate_temp, float route_scale, int norm_topk_prob
) {
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_sc[512];
    __shared__ float s_biased[512];
    int tid = threadIdx.x;
    float inv_temp = 1.0f / gate_temp;
    for (int e = tid; e < E; e += blockDim.x) {
        float x = raw_scores[(size_t)t * E + e] * inv_temp;
        // Exact stable softplus(x) = log1p(exp(x)) for x <= 20, x for x > 20
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float sc = sqrtf(sp);
        s_sc[e] = sc;
        s_biased[e] = sc + bias[e];
    }
    __syncthreads();

    // Thread 0 selects exact top_k (top_k = 6 or 3, E = 384 -> ~2 us!)
    if (tid == 0) {
        int chosen[8];
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < E; ++e) {
                float v = s_biased[e];
                if (v > best_v) { best_v = v; best_e = e; }
            }
            chosen[k] = best_e;
            s_biased[best_e] = -1e30f;
            w_sum += s_sc[best_e];
        }
        float inv_sum = (norm_topk_prob && top_k > 1) ? (1.0f / (w_sum + 1e-20f)) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[t * top_k + k] = chosen[k];
            out_weights[t * top_k + k] = s_sc[chosen[k]] * inv_sum * route_scale;
        }
    }
}

// ---- 5. DS1214 Sparse MLA Attention (Warp-per-Head ZERO-Barrier, head_dim=512, coalesced uint4!) ----
// Grid: (T, (n_heads + 7) / 8). Block: 256 threads (8 warps = 8 heads, ZERO __syncthreads() in hot loop!).
// Each lane holds 16 dims of 512 (2 x uint4 = 32B/lane = 1024B/warp coalesced!) in registers.
__global__ void __launch_bounds__(256) ds_sparse_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_heads, 512]
    const __nv_bfloat16* __restrict__ KV_all,  // [n_kv_slots, 512] (concat of window + compressed)
    const float* __restrict__ attn_sink,       // [n_heads] FP32
    const int32_t* __restrict__ topk_idxs,     // [T, topk] (-1 = masked)
    __nv_bfloat16* __restrict__ Out,           // [T, n_heads, 512]
    int T, int n_heads, int topk, float softmax_scale
) {
    int t = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.y * 8 + warp;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = 0; i < topk; ++i) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const uint4* kv4 = reinterpret_cast<const uint4*>(KV_all + (size_t)slot * 512);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    l_sum += expf(attn_sink[h] - m_max);
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
    __nv_bfloat162 ob0[4], ob1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(acc[2 * j] * inv_l, acc[2 * j + 1] * inv_l);
        ob1[j] = __floats2bfloat162_rn(acc[8 + 2 * j] * inv_l, acc[8 + 2 * j + 1] * inv_l);
    }
    o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
    o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
}

// Dual-buffer Sparse MLA (4 warps/block = 128 threads splitting KV 4-way -> 4x faster at ALL context lengths!)
__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_heads, 512]
    const __nv_bfloat16* __restrict__ KV_win,  // [win_kv_slots, 512]
    const __nv_bfloat16* __restrict__ KV_cmp,  // [cmp_len, 512] (or null)
    const float* __restrict__ attn_sink,       // [n_heads]
    const int32_t* __restrict__ topk_idxs,     // [T, topk]
    __nv_bfloat16* __restrict__ Out,           // [T, n_heads, 512]
    int T, int n_heads, int topk, int win_kv_slots, float softmax_scale
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) {
        sm_m[wid] = m_max;
        sm_l[wid] = l_sum;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sm_acc[wid][lane * 16 + j] = acc[j];
    }
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            out_v[j] = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
        }
        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob0[j] = __floats2bfloat162_rn(out_v[2 * j], out_v[2 * j + 1]);
            ob1[j] = __floats2bfloat162_rn(out_v[8 + 2 * j], out_v[8 + 2 * j + 1]);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

// ---- 6. DS1214 Engram Signed-Sqrt Sigmoid Gate + 4-Lane Residual Add ----
// Grid: (T, 4). Block: 256 threads.
__global__ void __launch_bounds__(256) ds_engram_gate_kernel(
    __nv_bfloat16* __restrict__ H,            // [T, 4, dim] (in-place update!)
    const __nv_bfloat16* __restrict__ KV,     // [T, 5 * dim] (keys[4, dim] + value[dim])
    const __nv_bfloat16* __restrict__ qk_w,   // [4, dim] pre-multiplied q_weight * k_weight
    int T, int dim, float norm_eps
) {
    int t = blockIdx.x;
    int c = blockIdx.y; // 0..3 HC lane
    if (t >= T || c >= 4) return;

    __nv_bfloat16* h_row = H + (size_t)(t * 4 + c) * dim;
    const __nv_bfloat16* k_row = KV + (size_t)(t * 5 + c) * dim;
    const __nv_bfloat16* v_row = KV + (size_t)(t * 5 + 4) * dim;
    const __nv_bfloat16* w_row = qk_w + (size_t)c * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float hv = __bfloat162float(h_row[i]);
        float kv = __bfloat162float(k_row[i]);
        float wv = __bfloat162float(w_row[i]);
        h_sq = fmaf(hv, hv, h_sq);
        k_sq = fmaf(kv, kv, k_sq);
        dot = fmaf(hv * wv, kv, dot);
    }
    __shared__ float sh[8], sk[8], sd[8];
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_down_sync(0xFFFFFFFFu, h_sq, off);
        k_sq += __shfl_down_sync(0xFFFFFFFFu, k_sq, off);
        dot  += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sh[warp] = h_sq; sk[warp] = k_sq; sd[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? sh[lane] : 0.0f;
        float tk = (lane < 8) ? sk[lane] : 0.0f;
        float td = (lane < 8) ? sd[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            th += __shfl_down_sync(0xFFu, th, off);
            tk += __shfl_down_sync(0xFFu, tk, off);
            td += __shfl_down_sync(0xFFu, td, off);
        }
        if (lane == 0) {
            float rstd = rsqrtf(th / (float)dim + norm_eps) * rsqrtf(tk / (float)dim + norm_eps);
            float ndot = td * rstd * rsqrtf((float)dim);
            float s = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            sh[0] = 1.0f / (1.0f + expf(-s));
        }
    }
    __syncthreads();
    float gate = sh[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float hv = __bfloat162float(h_row[i]);
        float vv = __bfloat162float(v_row[i]);
        h_row[i] = __float2bfloat16(hv + gate * vv);
    }
}

// ---- 7. DS1214 Complex-Pair YaRN RoPE (forward & inverse, applied to tail `rope_dim` of `head_dim`) ----
// X: [T, n_heads, head_dim] bf16 (in-place on dims [head_dim - rope_dim .. head_dim]).
// cos_tab, sin_tab: [max_seq, rope_dim / 2] FP32.
// pos_ids: [T] int32 (exact position for each token/compressed group).
__global__ void __launch_bounds__(256) ds_rope_complex_kernel(
    __nv_bfloat16* __restrict__ X,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    int T, int n_heads, int head_dim, int rope_dim, int inverse
) {
    int half = rope_dim >> 1; // 32
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * n_heads * half;
    if (idx >= total) return;

    int pair = idx % half;
    int tmp = idx / half;
    int h = tmp % n_heads;
    int t = tmp / n_heads;

    int pos = pos_ids[t];
    float c = __ldg(&cos_tab[(size_t)pos * half + pair]);
    float s = __ldg(&sin_tab[(size_t)pos * half + pair]);
    if (inverse) s = -s;

    int off = head_dim - rope_dim + pair * 2;
    __nv_bfloat16* p = X + ((size_t)t * n_heads + h) * head_dim + off;
    float x0 = __bfloat162float(p[0]);
    float x1 = __bfloat162float(p[1]);
    p[0] = __float2bfloat16(x0 * c - x1 * s);
    p[1] = __float2bfloat16(x0 * s + x1 * c);
}

// ---- 8. DS1214 Exact In-Place Quant-Dequant Helpers (FP8 1x32 UE8M0 & FP4 1x16 E4M3 / 1x32 UE8M0) ----
__device__ __forceinline__ float ds_round_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp_x = (bits >> 23) & 0xFFu;
    uint32_t man = bits & 0x7FFFFFu;
    int e = (int)exp_x - 127 + (man != 0 ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    uint32_t obits = (uint32_t)(e + 127) << 23;
    return __uint_as_float(obits);
}

// Grid: (rows * (D / 32)) blocks, 32 threads/block (1 warp per 32-elem block!)
__global__ void __launch_bounds__(32) ds_act_quant_fp8_ue8m0_inplace_kernel(
    __nv_bfloat16* __restrict__ X, int total_blocks
) {
    int blk = blockIdx.x;
    if (blk >= total_blocks) return;
    int lane = threadIdx.x;
    __nv_bfloat16* p = X + (size_t)blk * 32;
    float v = __bfloat162float(p[lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    amax = fmaxf(amax, 1e-4f);
    float s = ds_round_pow2_ceil(amax * (1.0f / 448.0f));
    float q = fminf(fmaxf(v / s, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(q);
    p[lane] = __float2bfloat16(float(f8) * s);
}

// Grid: (rows * (D / group_size)) blocks, group_size threads (16 for E4M3 compressed KV, 32 for UE8M0 indexer!)
__global__ void __launch_bounds__(32) ds_act_quant_fp4_inplace_kernel(
    __nv_bfloat16* __restrict__ X, int total_blocks, int group_size, int use_e4m3_scale
) {
    int blk = blockIdx.x;
    if (blk >= total_blocks) return;
    int lane = threadIdx.x;
    if (lane >= group_size) return;
    __nv_bfloat16* p = X + (size_t)blk * group_size;
    float v = __bfloat162float(p[lane]);
    float amax = fabsf(v);
    unsigned mask = (group_size == 16) ? 0xFFFFu : 0xFFFFFFFFu;
    for (int off = group_size >> 1; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    float s;
    if (use_e4m3_scale) {
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        __nv_fp8_e4m3 s8 = __nv_fp8_e4m3(amax / 6.0f);
        s = float(s8);
    } else {
        amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
        s = ds_round_pow2_ceil(amax * (1.0f / 6.0f));
    }
    float q = fminf(fmaxf(v / s, -6.0f), 6.0f);
    // Round to nearest E2M1 FP4 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} with ties-to-even via hardware cvt!
    __nv_fp4_storage_t f4 = __nv_cvt_float_to_fp4(q, __NV_E2M1, cudaRoundNearest);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)f4, __NV_E2M1);
    float dq = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
    p[lane] = __float2bfloat16(dq * s);
}

// ---- 9. DS1214 Zero-Spill Templated Grouped Block-Diagonal wo_a FP8 (16-lane half-warp + __hfma2!) ----
template<int TC>
__global__ void __launch_bounds__(128) ds_grouped_wo_a_fp8_t_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ O,
    __nv_bfloat16* __restrict__ Out,
    int n_groups, int o_lora_rank, int group_in
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int r = blockIdx.x * 8 + hw_id;
    int g = blockIdx.y;
    if (r >= o_lora_rank || g >= n_groups) return;

    int k_blk = group_in >> 5;
    int r_blk = r >> 5;
    int nr_blk = o_lora_rank >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + ((size_t)g * o_lora_rank + r) * group_in);
    const uint8_t* S_row = S + ((size_t)g * nr_blk + r_blk) * k_blk;

    int k_u4 = group_in >> 4;
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll 2
    for (int iu = hlane; iu < k_u4; iu += 16) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(O + ((size_t)t * n_groups + g) * group_in + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);
            __half2 b0 = dot_fp8x4_f16x4_h2(wv.x, x0.x, x0.y, zero2);
            b0 = dot_fp8x4_f16x4_h2(wv.y, x0.z, x0.w, b0);
            __half2 b1 = dot_fp8x4_f16x4_h2(wv.z, x1.x, x1.y, zero2);
            b1 = dot_fp8x4_f16x4_h2(wv.w, x1.z, x1.w, b1);
            acc[t] = fmaf(h2_sum_f32(b0) + h2_sum_f32(b1), sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (hlane == 0) Out[((size_t)t * n_groups + g) * o_lora_rank + r] = __float2bfloat16(v);
    }
}

// ---- 10. General Zero-Spill BF16 GEMV/GEMM (1-row/warp for small M=gate_w/comp; templated TC=2..8!) ----
__global__ void __launch_bounds__(128) ds_bf16_linear_t1_1row_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;
    int n8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc = 0.0f;
    for (int vi = lane; vi < n8; vi += 32) {
        uint4 xu = __ldg(&x4[vi]);
        uint4 wu = __ldg(&w4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        acc = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
              fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        acc *= scale;
        if (Y_f32) Y_f32[m] = acc;
        if (Y_bf16) Y_bf16[m] = __float2bfloat16(acc);
    }
}

__global__ void __launch_bounds__(256) ds_bf16_linear_t1_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 8 + warp_id) * 4;
    if (m0 >= M) return;

    int n8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint4* w2 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 2) * K);
    const uint4* w3 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 3) * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int vi = lane; vi < n8; vi += 32) {
        uint4 xu = __ldg(&x4[vi]);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));

        #define DOT_ROW(WP, ACC) do { \
            uint4 wu = __ldg(&(WP)[vi]); \
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x)); \
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y)); \
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z)); \
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w)); \
            ACC = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, \
                  fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, ACC)))))))); \
        } while (0)

        DOT_ROW(w0, a0);
        if (m0 + 1 < M) { DOT_ROW(w1, a1); }
        if (m0 + 2 < M) { DOT_ROW(w2, a2); }
        if (m0 + 3 < M) { DOT_ROW(w3, a3); }
        #undef DOT_ROW
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
    }
    if (lane == 0) {
        a0 *= scale; a1 *= scale; a2 *= scale; a3 *= scale;
        if (Y_f32) {
            Y_f32[m0] = a0;
            if (m0 + 1 < M) Y_f32[m0 + 1] = a1;
            if (m0 + 2 < M) Y_f32[m0 + 2] = a2;
            if (m0 + 3 < M) Y_f32[m0 + 3] = a3;
        }
        if (Y_bf16) {
            Y_bf16[m0] = __float2bfloat16(a0);
            if (m0 + 1 < M) Y_bf16[m0 + 1] = __float2bfloat16(a1);
            if (m0 + 2 < M) Y_bf16[m0 + 2] = __float2bfloat16(a2);
            if (m0 + 3 < M) Y_bf16[m0 + 3] = __float2bfloat16(a3);
        }
    }
}

template<int TC>
__global__ void __launch_bounds__(128) ds_bf16_linear_smallt_t_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int n8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    for (int vi = lane; vi < n8; vi += 32) {
        uint4 wu = __ldg(&w4[vi]);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            uint4 xu = __ldg(&reinterpret_cast<const uint4*>(X + (size_t)t * K)[vi]);
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))))))));
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            v *= scale;
            if (Y_f32) Y_f32[(size_t)t * M + m] = v;
            if (Y_bf16) Y_bf16[(size_t)t * M + m] = __float2bfloat16(v);
        }
    }
}

// Zero-D2H GPU DSpark Markov head add + argmax (1 block, 256 threads -> ~3 us instead of 0.7 ms CPU loop!)
__global__ void __launch_bounds__(256) ds_add_argmax_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, int V, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = a[i] + b[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { *out_id = id; *out_val = v; }
    }
}

// GPU DSpark confidence dot: dot([x_coll, markov_emb], conf_w) -> out_val
__global__ void __launch_bounds__(256) ds_dspark_conf_dot_kernel(
    const __nv_bfloat16* __restrict__ x_coll,
    const __nv_bfloat16* __restrict__ m_emb,
    const __nv_bfloat16* __restrict__ conf_w,
    int h_dim, int mr, float* __restrict__ out_val
) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < h_dim; i += blockDim.x)
        s = fmaf(__bfloat162float(x_coll[i]), __bfloat162float(conf_w[i]), s);
    for (int i = threadIdx.x; i < mr; i += blockDim.x)
        s = fmaf(__bfloat162float(m_emb[i]), __bfloat162float(conf_w[h_dim + i]), s);
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) *out_val = v;
    }
}

// ---- 11. Clamped SwiGLU (for shared_experts) + Compressor Ratio-2 Softmax Pool + Small Helpers ----
__global__ void __launch_bounds__(256) ds_clamped_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total, float swiglu_limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

// Pool pairs of FP32 [n_pairs, 2, head_dim] with softmax over dim=1 -> BF16 [n_pairs, head_dim]
__global__ void __launch_bounds__(256) ds_compressor_pool2_kernel(
    const float* __restrict__ kv_pair,     // [n_pairs, 2, head_dim]
    const float* __restrict__ score_pair,  // [n_pairs, 2, head_dim]
    __nv_bfloat16* __restrict__ out_bf16,  // [n_pairs, head_dim]
    int n_pairs, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_pairs * head_dim;
    if (idx >= total) return;
    int p = idx / head_dim;
    int d = idx % head_dim;
    float s0 = score_pair[(size_t)(p * 2 + 0) * head_dim + d];
    float s1 = score_pair[(size_t)(p * 2 + 1) * head_dim + d];
    float mx = fmaxf(s0, s1);
    float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
    float inv = 1.0f / (e0 + e1);
    float k0 = kv_pair[(size_t)(p * 2 + 0) * head_dim + d];
    float k1 = kv_pair[(size_t)(p * 2 + 1) * head_dim + d];
    out_bf16[idx] = __float2bfloat16((k0 * e0 + k1 * e1) * inv);
}

// DS1214 RMSNorm (supports eps=1e-20, dim=128/512/1280/5120)
__global__ void __launch_bounds__(256) ds_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int T, int dim, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = X + (size_t)t * dim;
    __nv_bfloat16* yr = Y + (size_t)t * dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float sm[8];
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFu, tot, off);
        if (lane == 0) sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(W[i]));
    }
}

// Expand [T, dim] -> [T, 4, dim] (identical 4 HC lanes)
__global__ void __launch_bounds__(256) ds_hc_expand_kernel(
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ H, int T, int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * dim;
    if (idx >= total) return;
    int t = idx / dim, d = idx % dim;
    __nv_bfloat16 v = X[idx];
    #pragma unroll
    for (int c = 0; c < 4; ++c) H[(size_t)(t * 4 + c) * dim + d] = v;
}

// Collapse [T, 4, dim] -> [T, dim] via mean (for DSpark target layer hiddens!) or pre_mix
__global__ void __launch_bounds__(256) ds_hc_collapse_kernel(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ pre_mix, __nv_bfloat16* __restrict__ Y,
    int T, int dim, int use_mean
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * dim;
    if (idx >= total) return;
    int t = idx / dim, d = idx % dim;
    float p0 = use_mean ? 0.25f : pre_mix[t * 4 + 0];
    float p1 = use_mean ? 0.25f : pre_mix[t * 4 + 1];
    float p2 = use_mean ? 0.25f : pre_mix[t * 4 + 2];
    float p3 = use_mean ? 0.25f : pre_mix[t * 4 + 3];
    float s = p0 * __bfloat162float(H[(size_t)(t * 4 + 0) * dim + d])
            + p1 * __bfloat162float(H[(size_t)(t * 4 + 1) * dim + d])
            + p2 * __bfloat162float(H[(size_t)(t * 4 + 2) * dim + d])
            + p3 * __bfloat162float(H[(size_t)(t * 4 + 3) * dim + d]);
    Y[idx] = __float2bfloat16(s);
}

// In-place BF16 vector add: dst[i] += src[i]
__global__ void __launch_bounds__(256) ds_bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// Dequantize Engram rows fetched from NVMe/LRU: FP8 [N_rows, 256] + UE8M0 [N_rows, 8] -> BF16 [N_rows, 256]
__global__ void __launch_bounds__(256) ds_engram_dequant_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_u8,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_rows, int head_dim
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= n_rows || d >= head_dim) return;
    int blk = d >> 5;
    float sc = ue8m0_to_f32(s_u8[(size_t)row * (head_dim >> 5) + blk]);
    float v = float(w_fp8[(size_t)row * head_dim + d]) * sc;
    out_bf16[(size_t)row * head_dim + d] = __float2bfloat16(v);
}

// ---- 12. DS1214 Sparse Indexer Scoring + Causal Mask + Candidate Pre-Filter + Top-K ----
// Q_idx: [T, n_heads, 128] bf16, K_idx: [cmp_len, 128] bf16, weights: [T, n_heads] f32
// Out scores: [T, cmp_len] f32 (each block computes 8 compressed positions for 1 token).
__global__ void __launch_bounds__(256) ds_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx,
    const float* __restrict__ weights,
    float* __restrict__ scores_out,
    int T, int n_heads, int cmp_len
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp_id;
    int t = blockIdx.y;
    if (j >= cmp_len || t >= T) return;

    // Load K_idx[j, 0..127] into 4 floats per lane (32 lanes x 4 = 128 dims!)
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(K_idx + (size_t)j * 128);
    float2 k0 = __bfloat1622float2(__ldg(&k2[lane * 2]));
    float2 k1 = __bfloat1622float2(__ldg(&k2[lane * 2 + 1]));

    float total = 0.0f;
    const __nv_bfloat162* q_base = reinterpret_cast<const __nv_bfloat162*>(Q_idx + (size_t)t * n_heads * 128);
    const float* w_row = weights + (size_t)t * n_heads;

    for (int h = 0; h < n_heads; ++h) {
        const __nv_bfloat162* q2 = q_base + (size_t)h * 64;
        float2 q0 = __bfloat1622float2(__ldg(&q2[lane * 2]));
        float2 q1 = __bfloat1622float2(__ldg(&q2[lane * 2 + 1]));
        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0 && dot > 0.0f) {
            total = fmaf(dot, w_row[h], total);
        }
    }
    if (lane == 0) scores_out[(size_t)t * cmp_len + j] = total;
}

// Exact greedy argmax over FP32 logits [V] -> (best_id, best_val)
__global__ void __launch_bounds__(256) ds_argmax_f32_kernel(
    const float* __restrict__ logits, int V, int32_t* __restrict__ out_id, float* __restrict__ out_val
) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int id = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { *out_id = id; *out_val = v; }
    }
}

// Tiny zero-copy GPU metadata fill kernels (eliminates ALL host Vec allocs, H2D copies, and UAFs on GB10 UMA!)
__global__ void __launch_bounds__(256) ds_fill_pos_pre_kernel(
    int32_t* __restrict__ pos_ids,
    float* __restrict__ pre_mix,
    int start_pos, int T, int hc_mult
) {
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= T) return;
    pos_ids[ti] = start_pos + ti;
    for (int c = 0; c < hc_mult; ++c) {
        pre_mix[ti * hc_mult + c] = (c == 0) ? 1.0f : 0.0f;
    }
}

__global__ void __launch_bounds__(256) ds_fill_latent_pos_kernel(
    int32_t* __restrict__ latent_pos_ids,
    int start_pos, int n_new, int ratio
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_new) return;
    if (ratio == 1) {
        latent_pos_ids[i] = start_pos + i;
    } else {
        // First completed pair index g0 = start_pos / ratio -> starts at token g0 * ratio
        int g0 = start_pos / ratio;
        latent_pos_ids[i] = (g0 + i) * ratio;
    }
}

// Fill exact causal sliding-window + short-context compressed KV indices directly on GPU!
// Layout: [T, win_topk + cmp_topk], where cmp_topk = 0 if compress_ratio == 0 or cmp_len == 0.
__global__ void __launch_bounds__(256) ds_fill_short_topk_idxs_kernel(
    int32_t* __restrict__ out_idxs,
    int start_pos, int T, int win, int win_kv_slots, int win_topk,
    int compress_ratio, int cmp_len
) {
    int qi = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int total_topk = win_topk + cmp_len;
    if (qi >= T || col >= total_topk) return;

    int val = -1;
    if (col < win_topk) {
        if (start_pos == 0) {
            int base = qi - win + 1;
            if (base < 0) base = 0;
            int pos = base + col;
            val = (pos <= qi) ? pos : -1;
        } else if (start_pos + T <= win) {
            // Contiguous prefix in window_kv[0 .. start_pos + T - 1]: ZERO wasted -1 slots!
            int q_pos = start_pos + qi;
            val = (col <= q_pos) ? col : -1;
        } else {
            int q_pos = start_pos + qi;
            int last_end = start_pos + T - 1;
            int oldest = (q_pos % win) + 1;
            int s = (oldest + col) % win;
            if (s <= last_end) {
                int rem = last_end % win;
                int slot_pos = (s <= rem) ? (last_end - (rem - s)) : (last_end - rem - (win - s));
                if (slot_pos <= q_pos && (q_pos - slot_pos) < win) {
                    val = s;
                }
            }
        }
    } else if (compress_ratio > 0 && cmp_len > 0) {
        int j = col - win_topk;
        int clen = (start_pos + qi + 1) / compress_ratio;
        if (j < clen) {
            val = j + win_kv_slots;
        }
    }
    out_idxs[(size_t)qi * total_topk + col] = val;
}

// Blackwell L2 Cache Prefetch kernel (streams up to 4 tensors into GB10's 24 MB L2 during ~30 us RDMA windows!)
__global__ void __launch_bounds__(256) ds_l2_prefetch_kernel(
    const uint8_t* p0, size_t b0,
    const uint8_t* p1, size_t b1,
    const uint8_t* p2, size_t b2,
    const uint8_t* p3, size_t b3
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t c0 = (b0 + 127) >> 7;
    size_t c1 = (b1 + 127) >> 7;
    size_t c2 = (b2 + 127) >> 7;
    size_t c3 = (b3 + 127) >> 7;
    size_t tot = c0 + c1 + c2 + c3;
    for (size_t i = tid; i < tot; i += stride) {
        const uint8_t* addr;
        if (i < c0) addr = p0 + (i << 7);
        else if (i < c0 + c1) addr = p1 + ((i - c0) << 7);
        else if (i < c0 + c1 + c2) addr = p2 + ((i - c0 - c1) << 7);
        else addr = p3 + ((i - c0 - c1 - c2) << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}

// Quantize BF16 weight [M, K] -> MXFP4 (1x32 UE8M0) once at load time (~2 ms) for 4x faster DSpark draft head!
__global__ void __launch_bounds__(128) ds_quant_bf16_to_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ out_w, uint8_t* __restrict__ out_s, int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int blk_idx = blockIdx.x * 4 + warp_id;
    int total_blks = M * k_blk;
    if (blk_idx >= total_blks) return;

    int m = blk_idx / k_blk;
    int kb = blk_idx - m * k_blk;
    float v = __bfloat162float(src[(size_t)m * K + (kb << 5) + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    uint8_t s_u8 = 0;
    float inv_s = 0.0f;
    if (amax > 1e-30f) {
        int exp_i = (int)ceilf(log2f(amax / 6.0f)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        s_u8 = (uint8_t)exp_i;
        inv_s = 1.0f / ue8m0_to_f32(s_u8);
    }
    if (lane == 0) out_s[(size_t)m * k_blk + kb] = s_u8;

    float qv = v * inv_s;
    uint32_t sign = (qv < 0.0f) ? 8u : 0u;
    float a = fabsf(qv);
    uint32_t mag;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else mag = 7u;
    uint32_t nib = sign | mag;
    uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
    if ((lane & 1) == 0) {
        out_w[(size_t)m * (K >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(nib | (hi_nib << 4));
    }
}

// Ultra-fast MXFP4 (1x32 UE8M0) -> F32 linear for DSpark draft head (T=1..8, 4x less DRAM than BF16!)
template<int TC>
__global__ void __launch_bounds__(128) ds_mxfp4_linear_f32_t_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X,
    float* __restrict__ Y_f32,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    int k_blk = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)m * (K >> 1));
    const uint8_t* s_row = S + (size_t)m * k_blk;
    const __half2 zero2 = __float2half2_rn(0.0f);

    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    #pragma unroll 2
    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 pw = __ldg(&w_row[kb]);
        float sc = ue8m0_to_f32(__ldg(&s_row[kb]));
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (kb << 5));
            __half2 bh = dot_fp4x8_f16x8_h2(pw.x, __ldg(&xp[0]), zero2);
            bh = dot_fp4x8_f16x8_h2(pw.y, __ldg(&xp[1]), bh);
            bh = dot_fp4x8_f16x8_h2(pw.z, __ldg(&xp[2]), bh);
            bh = dot_fp4x8_f16x8_h2(pw.w, __ldg(&xp[3]), bh);
            acc[t] = fmaf(h2_sum_f32(bh), sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Y_f32[(size_t)t * M + m] = v;
    }
}

__global__ void __launch_bounds__(256) ds_dspark_fill_topk_kernel(
    int32_t* __restrict__ out_idxs, int n_hist, int win, int bs
) {
    int topk = n_hist + bs;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * topk) return;
    int col = idx % topk;
    out_idxs[idx] = (col < n_hist) ? col : (win + col - n_hist);
}

// ---- CUDA-Graph-safe Device-Meta Kernels (step_meta = [start_pos, win_topk, cmp_len_r2, cmp_len_r1, dspark_start_pos, dspark_n_hist]) ----
__global__ void __launch_bounds__(256) ds_scatter_window_kv_meta_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ window_kv,
    const int32_t* __restrict__ step_meta,
    int T, int win, int head_dim
) {
    int ti = blockIdx.x;
    if (ti >= T) return;
    int start_pos = step_meta[0];
    int slot = (start_pos + ti) % win;
    int n8 = head_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(kv_cur + (size_t)ti * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(window_kv + (size_t)slot * head_dim);
    for (int i = threadIdx.x; i < n8; i += 256) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) ds_fill_short_topk_idxs_meta_kernel(
    int32_t* __restrict__ out_idxs,
    const int32_t* __restrict__ step_meta,
    int T, int win, int compress_ratio
) {
    int start_pos = step_meta[0];
    int win_topk = step_meta[1];
    int cmp_len = (compress_ratio == 2) ? step_meta[2] : ((compress_ratio == 1) ? step_meta[3] : 0);
    int total_topk = win_topk + cmp_len;
    int qi = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= T || col >= total_topk) return;

    int val = -1;
    if (col < win_topk) {
        if (start_pos + T <= win) {
            int q_pos = start_pos + qi;
            val = (col <= q_pos) ? col : -1;
        } else {
            int q_pos = start_pos + qi;
            int last_end = start_pos + T - 1;
            int oldest = (q_pos % win) + 1;
            int s = (oldest + col) % win;
            if (s <= last_end) {
                int rem = last_end % win;
                int slot_pos = (s <= rem) ? (last_end - (rem - s)) : (last_end - rem - (win - s));
                if (slot_pos <= q_pos && (q_pos - slot_pos) < win) {
                    val = s;
                }
            }
        }
    } else if (compress_ratio > 0 && cmp_len > 0) {
        int j = col - win_topk;
        int clen = (start_pos + qi + 1) / compress_ratio;
        if (j < clen) {
            val = j + win;
        }
    }
    out_idxs[(size_t)qi * total_topk + col] = val;
}

__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_fused_meta_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ step_meta,
    __nv_bfloat16* __restrict__ Out,
    int T, int n_heads, int win, int compress_ratio, int rope_dim, float softmax_scale, int is_dspark
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    int topk;
    if (is_dspark) {
        topk = step_meta[5] + T;
    } else {
        int win_topk = step_meta[1];
        int cmp_len = (compress_ratio == 2) ? step_meta[2] : ((compress_ratio == 1) ? step_meta[3] : 0);
        topk = win_topk + cmp_len;
    }

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm_acc[wid][lane * 16 + j] = acc[j];
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            float v = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
            out_v[j] = __bfloat162float(__float2bfloat16(v));
        }

        int rope_start_lane = (512 - rope_dim - 256) >> 3;
        if (lane >= rope_start_lane) {
            int half = rope_dim >> 1;
            int pos = pos_ids[t];
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p];
                float x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }

        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

__global__ void __launch_bounds__(256) ds_dspark_scatter_and_topk_meta_kernel(
    const __nv_bfloat16* __restrict__ kv_cur,
    __nv_bfloat16* __restrict__ kv_win,
    int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ step_meta,
    int win, int bs, int head_dim, int fill_topk
) {
    int tid = threadIdx.x;
    int start_pos = step_meta[4];
    int slot = start_pos % win;
    int n8 = head_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(kv_cur);
    uint4* dst = reinterpret_cast<uint4*>(kv_win + (size_t)slot * head_dim);
    for (int i = tid; i < n8; i += 256) {
        dst[i] = src[i];
    }
    if (fill_topk) {
        int n_hist = step_meta[5];
        int topk = n_hist + bs;
        int tot = bs * topk;
        for (int idx = tid; idx < tot; idx += 256) {
            int col = idx % topk;
            topk_idxs[idx] = (col < n_hist) ? col : (win + col - n_hist);
        }
    }
}

// Shared reusable pre-converted FP16 activation scratch (zero alloc in hot loop, 100% CUDA Graph safe!)
static __half* ds_ensure_f16_buf(int n_elems) {
    static __half* d_f16 = nullptr;
    static int d_cap = 0;
    if (n_elems > d_cap) {
        if (d_f16) cudaFree(d_f16);
        d_cap = n_elems < 1048576 ? 1048576 : n_elems; // min 2 MB (covers up to T=32 x 32768!)
        cudaMalloc(&d_f16, (size_t)d_cap * sizeof(__half));
    }
    return d_f16;
}

// Fused Dual-buffer Sparse MLA + Inverse RoPE + FP8 1x32 UE8M0 act quant (1 kernel instead of 3 -> kills 80 launches!)
__global__ void __launch_bounds__(128) ds_sparse_mla_attn_dual_fused_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KV_win,
    const __nv_bfloat16* __restrict__ KV_cmp,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_ids,
    __nv_bfloat16* __restrict__ Out,
    int T, int n_heads, int topk, int win_kv_slots, int rope_dim, float softmax_scale
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= T || h >= n_heads) return;

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((size_t)t * n_heads + h) * 512);
    uint4 qu0 = __ldg(&q4[lane]);
    uint4 qu1 = __ldg(&q4[lane + 32]);
    float qv[16];
    {
        float2 f;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.x)); qv[0] = f.x * softmax_scale; qv[1] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.y)); qv[2] = f.x * softmax_scale; qv[3] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.z)); qv[4] = f.x * softmax_scale; qv[5] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu0.w)); qv[6] = f.x * softmax_scale; qv[7] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.x)); qv[8] = f.x * softmax_scale; qv[9] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.y)); qv[10] = f.x * softmax_scale; qv[11] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.z)); qv[12] = f.x * softmax_scale; qv[13] = f.y * softmax_scale;
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu1.w)); qv[14] = f.x * softmax_scale; qv[15] = f.y * softmax_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const int32_t* idx_row = topk_idxs + (size_t)t * topk;
    for (int i = wid; i < topk; i += 4) {
        int slot = __ldg(&idx_row[i]);
        if (slot < 0) continue;
        const __nv_bfloat16* kv_ptr = (slot < win_kv_slots || !KV_cmp)
            ? (KV_win + (size_t)slot * 512)
            : (KV_cmp + (size_t)(slot - win_kv_slots) * 512);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        uint4 ku0 = __ldg(&kv4[lane]);
        uint4 ku1 = __ldg(&kv4[lane + 32]);
        float kv[16];
        {
            float2 f;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.x)); kv[0] = f.x; kv[1] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.y)); kv[2] = f.x; kv[3] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.z)); kv[4] = f.x; kv[5] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku0.w)); kv[6] = f.x; kv[7] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.x)); kv[8] = f.x; kv[9] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.y)); kv[10] = f.x; kv[11] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.z)); kv[12] = f.x; kv[13] = f.y;
            f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku1.w)); kv[14] = f.x; kv[15] = f.y;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dot = fmaf(qv[j], kv[j], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float w = expf(dot - nm);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fmaf(w, kv[j], acc[j] * alpha);
        m_max = nm;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][512];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm_acc[wid][lane * 16 + j] = acc[j];
    __syncthreads();

    if (wid == 0) {
        float sink_v = attn_sink[h];
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        m_all = fmaxf(m_all, sink_v);
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink_v - m_all);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float out_v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = lane * 16 + j;
            float v = (sm_acc[0][idx] * w0 + sm_acc[1][idx] * w1 + sm_acc[2][idx] * w2 + sm_acc[3][idx] * w3) * inv_l;
            out_v[j] = __bfloat162float(__float2bfloat16(v));
        }

        // Fused Inverse Complex YaRN RoPE on tail `rope_dim` (64 dims = lanes 24..31, out_v[8..15])!
        int rope_start_lane = (512 - rope_dim - 256) >> 3; // 24 for rope_dim=64
        if (lane >= rope_start_lane) {
            int half = rope_dim >> 1;
            int pos = pos_ids[t];
            int base_pair = (lane - rope_start_lane) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float c = __ldg(&cos_tab[(size_t)pos * half + base_pair + p]);
                float s = -__ldg(&sin_tab[(size_t)pos * half + base_pair + p]);
                float x0 = out_v[8 + 2 * p];
                float x1 = out_v[8 + 2 * p + 1];
                out_v[8 + 2 * p]     = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                out_v[8 + 2 * p + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
        }

        // Fused FP8 1x32 UE8M0 round-trip act quant (4 consecutive lanes = 32 dims, 2 xor shuffles!)
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            am0 = fmaxf(am0, fabsf(out_v[j]));
            am1 = fmaxf(am1, fabsf(out_v[8 + j]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        float s0 = ds_round_pow2_ceil(fmaxf(am0, 1e-4f) * (1.0f / 448.0f));
        float s1 = ds_round_pow2_ceil(fmaxf(am1, 1e-4f) * (1.0f / 448.0f));
        float inv_s0 = 1.0f / s0, inv_s1 = 1.0f / s1;

        uint4* o4 = reinterpret_cast<uint4*>(Out + ((size_t)t * n_heads + h) * 512);
        __nv_bfloat162 ob0[4], ob1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j] * inv_s0, -448.0f), 448.0f))) * s0;
            float q0y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[2 * j + 1] * inv_s0, -448.0f), 448.0f))) * s0;
            float q1x = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j] * inv_s1, -448.0f), 448.0f))) * s1;
            float q1y = float(__nv_fp8_e4m3(fminf(fmaxf(out_v[8 + 2 * j + 1] * inv_s1, -448.0f), 448.0f))) * s1;
            ob0[j] = __floats2bfloat162_rn(q0x, q0y);
            ob1[j] = __floats2bfloat162_rn(q1x, q1y);
        }
        o4[lane]      = *reinterpret_cast<const uint4*>(ob0);
        o4[lane + 32] = *reinterpret_cast<const uint4*>(ob1);
    }
}

extern "C" {

void fuego_launch_l2_prefetch(
    const void* ptr0, size_t bytes0,
    const void* ptr1, size_t bytes1,
    const void* ptr2, size_t bytes2,
    const void* ptr3, size_t bytes3,
    cudaStream_t stream
) {
    if ((bytes0 | bytes1 | bytes2 | bytes3) == 0) return;
    // Gentle 16-CTA background L2 prefetch (zero NIC/PCIe UMA contention!)
    ds_l2_prefetch_kernel<<<16, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(ptr0), bytes0,
        reinterpret_cast<const uint8_t*>(ptr1), bytes1,
        reinterpret_cast<const uint8_t*>(ptr2), bytes2,
        reinterpret_cast<const uint8_t*>(ptr3), bytes3
    );
}

void fuego_launch_ds_quant_bf16_to_mxfp4(
    const void* src_bf16, uint8_t* out_w, uint8_t* out_s, int M, int K, cudaStream_t stream
) {
    int total_blks = M * (K >> 5);
    ds_quant_bf16_to_mxfp4_kernel<<<(total_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), out_w, out_s, M, K
    );
}

void fuego_launch_ds_mxfp4_linear_f32(
    const uint8_t* W, const uint8_t* S, const void* X_bf16, float* Y_f32,
    int M, int K, int T, cudaStream_t stream
) {
    int total_x = T * K;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), d_xf16, total_x
    );
    int grid = (M + 3) / 4;
    switch (T) {
        case 1: ds_mxfp4_linear_f32_t_kernel<1><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 2: ds_mxfp4_linear_f32_t_kernel<2><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 3: ds_mxfp4_linear_f32_t_kernel<3><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 4: ds_mxfp4_linear_f32_t_kernel<4><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 5: ds_mxfp4_linear_f32_t_kernel<5><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 6: ds_mxfp4_linear_f32_t_kernel<6><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        case 7: ds_mxfp4_linear_f32_t_kernel<7><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
        default: ds_mxfp4_linear_f32_t_kernel<8><<<grid, 128, 0, stream>>>(W, S, d_xf16, Y_f32, M, K); break;
    }
}

void fuego_launch_ds_dspark_fill_topk(
    int32_t* out_idxs, int n_hist, int win, int bs, cudaStream_t stream
) {
    int tot = bs * (n_hist + bs);
    ds_dspark_fill_topk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(out_idxs, n_hist, win, bs);
}

void fuego_launch_ds_scatter_window_kv_meta(
    const void* kv_cur, void* window_kv, const int32_t* step_meta,
    int T, int win, int head_dim, cudaStream_t stream
) {
    ds_scatter_window_kv_meta_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(window_kv),
        step_meta, T, win, head_dim
    );
}

void fuego_launch_ds_fill_short_topk_idxs_meta(
    int32_t* out_idxs, const int32_t* step_meta, int T, int win,
    int compress_ratio, int max_total_topk, cudaStream_t stream
) {
    ds_fill_short_topk_idxs_meta_kernel<<<dim3((max_total_topk + 255) / 256, T), 256, 0, stream>>>(
        out_idxs, step_meta, T, win, compress_ratio
    );
}

void fuego_launch_ds_sparse_mla_attn_dual_fused_meta(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, const int32_t* step_meta, void* Out,
    int T, int n_heads, int win, int compress_ratio, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_fused_meta_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids, step_meta,
        reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, win, compress_ratio, rope_dim, softmax_scale, 0
    );
}

void fuego_launch_ds_dspark_scatter_and_topk_meta(
    const void* kv_cur, void* kv_win, int32_t* topk_idxs, const int32_t* step_meta,
    int win, int bs, int head_dim, int fill_topk, cudaStream_t stream
) {
    ds_dspark_scatter_and_topk_meta_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_cur),
        reinterpret_cast<__nv_bfloat16*>(kv_win),
        topk_idxs, step_meta, win, bs, head_dim, fill_topk
    );
}

void fuego_launch_ds_dspark_mla_fused_meta(
    const void* Q, const void* KV_win, const void* KV_cur, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, const int32_t* step_meta, void* Out,
    int bs, int n_heads, int win, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_fused_meta_kernel<<<dim3(bs, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cur),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids, step_meta,
        reinterpret_cast<__nv_bfloat16*>(Out),
        bs, n_heads, win, 0, rope_dim, softmax_scale, 1
    );
}

void fuego_launch_ds_fill_pos_pre(int32_t* pos_ids, float* pre_mix, int start_pos, int T, int hc_mult, cudaStream_t stream) {
    ds_fill_pos_pre_kernel<<<(T + 255) / 256, 256, 0, stream>>>(pos_ids, pre_mix, start_pos, T, hc_mult);
}

void fuego_launch_ds_fill_latent_pos(int32_t* latent_pos_ids, int start_pos, int n_new, int ratio, cudaStream_t stream) {
    if (n_new <= 0) return;
    ds_fill_latent_pos_kernel<<<(n_new + 255) / 256, 256, 0, stream>>>(latent_pos_ids, start_pos, n_new, ratio);
}

void fuego_launch_ds_fill_short_topk_idxs(
    int32_t* out_idxs, int start_pos, int T, int win, int win_kv_slots, int win_topk,
    int compress_ratio, int cmp_len, cudaStream_t stream
) {
    int total_topk = win_topk + cmp_len;
    if (T <= 0 || total_topk <= 0) return;
    ds_fill_short_topk_idxs_kernel<<<dim3((total_topk + 255) / 256, T), 256, 0, stream>>>(
        out_idxs, start_pos, T, win, win_kv_slots, win_topk, compress_ratio, cmp_len
    );
}

static void launch_ds_fp8_smallt_dispatch(
    const __nv_fp8_e4m3* W, const uint8_t* S, const __half* X_f16, __nv_bfloat16* Y,
    int M, int K, int tc, bool accum, cudaStream_t stream
) {
    if (K <= 768) {
        // 4-lane/row 100% warp efficiency for short K (sh_w2 K=576 -> k_u4=36 = 9 exact iters!)
        int grid = (M + 31) / 32;
        if (!accum) {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        } else {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_qlane_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        }
        return;
    }
    if (K <= 2048 && M >= 4096) {
        // 16-lane half-warp matches T=1 hwarp reduction order bit-for-bit AND boosts T=2..8 wq_b & wo_b!
        int grid = (M + 7) / 8;
        if (!accum) {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        } else {
            switch (tc) {
                case 1: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 2: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 3: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 4: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 5: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 6: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                case 7: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
                default: ds_fp8_ue8m0_gemm_smallt_hwarp_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            }
        }
        return;
    }
    int grid = (M + 3) / 4;
    if (!accum) {
        switch (tc) {
            case 1: ds_fp8_ue8m0_gemm_smallt_t_kernel<1, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 2: ds_fp8_ue8m0_gemm_smallt_t_kernel<2, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 3: ds_fp8_ue8m0_gemm_smallt_t_kernel<3, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 4: ds_fp8_ue8m0_gemm_smallt_t_kernel<4, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 5: ds_fp8_ue8m0_gemm_smallt_t_kernel<5, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 6: ds_fp8_ue8m0_gemm_smallt_t_kernel<6, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 7: ds_fp8_ue8m0_gemm_smallt_t_kernel<7, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            default: ds_fp8_ue8m0_gemm_smallt_t_kernel<8, false><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
        }
    } else {
        switch (tc) {
            case 1: ds_fp8_ue8m0_gemm_smallt_t_kernel<1, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 2: ds_fp8_ue8m0_gemm_smallt_t_kernel<2, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 3: ds_fp8_ue8m0_gemm_smallt_t_kernel<3, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 4: ds_fp8_ue8m0_gemm_smallt_t_kernel<4, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 5: ds_fp8_ue8m0_gemm_smallt_t_kernel<5, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 6: ds_fp8_ue8m0_gemm_smallt_t_kernel<6, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            case 7: ds_fp8_ue8m0_gemm_smallt_t_kernel<7, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
            default: ds_fp8_ue8m0_gemm_smallt_t_kernel<8, true><<<grid, 128, 0, stream>>>(W, S, X_f16, Y, M, K); break;
        }
    }
}

void fuego_launch_ds_fp8_ue8m0_gemm(
    const void* W, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Xp = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* Yp = reinterpret_cast<__nv_bfloat16*>(Y);
    if (T <= 8) {
        int total_x = T * K;
        __half* d_xf16 = ds_ensure_f16_buf(total_x);
        ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
        if (T == 1) {
            if (K <= 2048 && M >= 4096) {
                ds_fp8_ue8m0_gemv_t1_hwarp_kernel<<<(M + 7) / 8, 128, 0, stream>>>(Wp, S, d_xf16, Yp, M, K);
            } else if (M <= 1536) {
                ds_fp8_ue8m0_gemv_t1_1row_kernel<<<(M + 3) / 4, 128, 0, stream>>>(Wp, S, d_xf16, Yp, M, K);
            } else {
                ds_fp8_ue8m0_gemv_t1_2row_kernel<<<(M + 7) / 8, 128, 0, stream>>>(Wp, S, d_xf16, Yp, M, K);
            }
        } else {
            launch_ds_fp8_smallt_dispatch(Wp, S, d_xf16, Yp, M, K, T, false, stream);
        }
    } else if ((M & 31) == 0 && (K & 31) == 0) {
        ds_fp8_ue8m0_mma_bf16_kernel<4><<<dim3((M + 63) / 64, (T + 31) / 32), 128, 0, stream>>>(Wp, S, Xp, Yp, M, K, T);
    } else {
        int total_x = T * K;
        __half* d_xf16 = ds_ensure_f16_buf(total_x);
        ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            launch_ds_fp8_smallt_dispatch(Wp, S, d_xf16 + (size_t)off * K, Yp + (size_t)off * M, M, K, tc, false, stream);
            off += tc;
        }
    }
}

void fuego_launch_ds_shared_mlp_accum(
    const void* W1, const uint8_t* S1,
    const void* W3, const uint8_t* S3,
    const void* W2, const uint8_t* S2,
    const void* X, void* mid, void* out_accum,
    int M_inter, int K_hidden, int T, float swiglu_limit, cudaStream_t stream
) {
    const auto* W1p = reinterpret_cast<const __nv_fp8_e4m3*>(W1);
    const auto* W3p = reinterpret_cast<const __nv_fp8_e4m3*>(W3);
    const auto* W2p = reinterpret_cast<const __nv_fp8_e4m3*>(W2);
    const auto* Xp  = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* Mp_f16    = reinterpret_cast<__half*>(mid);
    auto* Op        = reinterpret_cast<__nv_bfloat16*>(out_accum);
    int total_x = T * K_hidden;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(Xp, d_xf16, total_x);
    int grid_m = (M_inter + 3) / 4;
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* x_off = d_xf16 + (size_t)off * K_hidden;
        __half* m_off = Mp_f16 + (size_t)off * M_inter;
        __nv_bfloat16* o_off = Op + (size_t)off * K_hidden;
        switch (tc) {
            case 1: ds_fp8_shared_gate_up_swiglu_t_kernel<1><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 2: ds_fp8_shared_gate_up_swiglu_t_kernel<2><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 3: ds_fp8_shared_gate_up_swiglu_t_kernel<3><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 4: ds_fp8_shared_gate_up_swiglu_t_kernel<4><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 5: ds_fp8_shared_gate_up_swiglu_t_kernel<5><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 6: ds_fp8_shared_gate_up_swiglu_t_kernel<6><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            case 7: ds_fp8_shared_gate_up_swiglu_t_kernel<7><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
            default: ds_fp8_shared_gate_up_swiglu_t_kernel<8><<<grid_m, 128, 0, stream>>>(W1p, S1, W3p, S3, x_off, m_off, M_inter, K_hidden, swiglu_limit); break;
        }
        launch_ds_fp8_smallt_dispatch(W2p, S2, m_off, o_off, K_hidden, M_inter, tc, true, stream);
        off += tc;
    }
}

void fuego_launch_ds_mxfp4_moe(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X, const int32_t* topk_ids, const float* topk_weights,
    void* mid_buf, void* out,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
) {
    int total_x = T * hidden;
    __half* d_xf16 = ds_ensure_f16_buf(total_x);
    ds_bf16_to_f16_kernel<<<(total_x + 2047) / 2048, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), d_xf16, total_x
    );
    __half* mid_f16 = reinterpret_cast<__half*>(mid_buf);
    if (T >= 2 && T <= 8 && T * top_k <= 64) {
        // Zero-CPU-sync, ZERO-atomicAdd, ZERO-spill, hardware __hfma2 deterministic GPU expert-grouped MoE!
        static int32_t* d_meta = nullptr;
        static float* d_tk_out_f32 = nullptr;
        if (!d_meta) {
            cudaMalloc(&d_meta, 256 * sizeof(int32_t));
            cudaMalloc(&d_tk_out_f32, 64 * 5120 * sizeof(float));
        }
        int n_tk = T * top_k;
        int32_t* d_uniq = d_meta;
        int32_t* d_offs = d_meta + 64;
        int32_t* d_tki  = d_meta + 132;
        ds_group_experts_smallt_kernel<<<1, 1, 0, stream>>>(topk_ids, n_tk, d_uniq, d_offs, d_tki, nullptr);
        ds_mxfp4_moe_grouped_gate_up_kernel<<<dim3((inter_local + 3) / 4, n_tk), 128, 0, stream>>>(
            W1_all, S1_all, W3_all, S3_all,
            d_xf16, topk_weights,
            d_uniq, d_offs, d_tki, mid_f16,
            top_k, inter_local, hidden, swiglu_limit
        );
        ds_mxfp4_moe_grouped_down_kernel<<<dim3((hidden + 31) / 32, n_tk), 128, 0, stream>>>(
            W2_all, S2_all, mid_f16,
            d_uniq, d_offs, d_tki, d_tk_out_f32, hidden, inter_local
        );
        int tot = T * hidden;
        ds_moe_sum_topk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_tk_out_f32, reinterpret_cast<__nv_bfloat16*>(out), T, top_k, hidden
        );
        return;
    }
    ds_mxfp4_moe_gate_up_swiglu_kernel<<<dim3((inter_local + 3) / 4, T * top_k), 128, 0, stream>>>(
        W1_all, S1_all, W3_all, S3_all,
        d_xf16, topk_ids, topk_weights, mid_f16,
        T, top_k, inter_local, hidden, swiglu_limit
    );
    ds_mxfp4_moe_down_reduce_kernel<<<dim3((hidden + 31) / 32, T), 128, 0, stream>>>(
        W2_all, S2_all,
        mid_f16, topk_ids,
        reinterpret_cast<__nv_bfloat16*>(out),
        T, top_k, hidden, inter_local
    );
}

void fuego_launch_ds_mhc_mix_sinkhorn_bf16(
    const void* X, const void* hc_fn_bf16, const float* hc_scale, const float* hc_base,
    float* out_pre, float* out_post, float* out_comb,
    int T, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    static float* d_raw_mix = nullptr;
    static int d_raw_cap = 0;
    if (T > d_raw_cap) {
        if (d_raw_mix) cudaFree(d_raw_mix);
        d_raw_cap = T < 1024 ? 1024 : T;
        cudaMalloc(&d_raw_mix, (size_t)d_raw_cap * 4 * 25 * sizeof(float));
    }
    ds_mhc_dot24_bf16_kernel<<<dim3(24, T, 4), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(hc_fn_bf16),
        d_raw_mix, T, hc_dim
    );
    ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
        d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 1
    );
}

void fuego_launch_ds_mhc_mix_sinkhorn(
    const void* X, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* out_pre, float* out_post, float* out_comb,
    int T, int hc_dim, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream
) {
    static float* d_raw_mix = nullptr;
    static int d_raw_cap = 0;
    if (T > d_raw_cap) {
        if (d_raw_mix) cudaFree(d_raw_mix);
        d_raw_cap = T < 1024 ? 1024 : T;
        cudaMalloc(&d_raw_mix, (size_t)d_raw_cap * 25 * sizeof(float));
    }
    ds_mhc_dot24_kernel<<<dim3(24, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), hc_fn, d_raw_mix, T, hc_dim, norm_eps
    );
    ds_mhc_sinkhorn_finish_kernel<<<T, 32, 0, stream>>>(
        d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps, hc_dim, norm_eps, 0
    );
}

void fuego_launch_ds_mhc_pre_norm(
    const void* X, const float* pre_mix, const void* norm_w, void* Y,
    int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_mhc_pre_norm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), pre_mix,
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(Y), T, dim, norm_eps
    );
}

void fuego_launch_ds_mhc_post_combine(
    const void* sub_out, const void* res_in, const float* post, const float* comb, void* res_out,
    int T, int dim, cudaStream_t stream
) {
    int n8 = dim >> 3;
    ds_mhc_post_combine_kernel<<<dim3((n8 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(res_in),
        post, comb, reinterpret_cast<__nv_bfloat16*>(res_out), T, dim
    );
}

void fuego_launch_ds_mhc_post_combine_tp4(
    const void* sub_out, const void* rx1, const void* rx2, const void* rx3,
    const void* res_in, const float* post, const float* comb, void* res_out,
    int T, int dim, cudaStream_t stream
) {
    int n8 = dim >> 3;
    ds_mhc_post_combine_tp4_kernel<<<dim3((n8 + 255) / 256, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(rx1),
        reinterpret_cast<const __nv_bfloat16*>(rx2),
        reinterpret_cast<const __nv_bfloat16*>(rx3),
        reinterpret_cast<const __nv_bfloat16*>(res_in),
        post, comb, reinterpret_cast<__nv_bfloat16*>(res_out), T, dim
    );
}

void fuego_launch_ds_moe_gate(
    const float* raw_scores, const float* bias, int32_t* out_ids, float* out_weights,
    int T, int E, int top_k, float gate_temp, float route_scale, int norm_topk_prob, cudaStream_t stream
) {
    ds_moe_gate_sqrtsoftplus_kernel<<<T, 256, 0, stream>>>(
        raw_scores, bias, out_ids, out_weights, T, E, top_k, gate_temp, route_scale, norm_topk_prob
    );
}

void fuego_launch_ds_sparse_mla_attn(
    const void* Q, const void* KV_all, const float* attn_sink, const int32_t* topk_idxs, void* Out,
    int T, int n_heads, int topk, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_all),
        nullptr,
        attn_sink, topk_idxs, reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, 0x7FFFFFFF, softmax_scale
    );
}

void fuego_launch_ds_sparse_mla_attn_dual(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs, void* Out,
    int T, int n_heads, int topk, int win_kv_slots, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, win_kv_slots, softmax_scale
    );
}

void fuego_launch_ds_sparse_mla_attn_dual_fused(
    const void* Q, const void* KV_win, const void* KV_cmp, const float* attn_sink, const int32_t* topk_idxs,
    const float* cos_tab, const float* sin_tab, const int32_t* pos_ids, void* Out,
    int T, int n_heads, int topk, int win_kv_slots, int rope_dim, float softmax_scale, cudaStream_t stream
) {
    ds_sparse_mla_attn_dual_fused_kernel<<<dim3(T, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_win),
        reinterpret_cast<const __nv_bfloat16*>(KV_cmp),
        attn_sink, topk_idxs, cos_tab, sin_tab, pos_ids,
        reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, win_kv_slots, rope_dim, softmax_scale
    );
}

void fuego_launch_ds_engram_gate(
    void* H, const void* KV, const void* qk_w, int T, int dim, float norm_eps, cudaStream_t stream
) {
    ds_engram_gate_kernel<<<dim3(T, 4), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(H),
        reinterpret_cast<const __nv_bfloat16*>(KV),
        reinterpret_cast<const __nv_bfloat16*>(qk_w), T, dim, norm_eps
    );
}

void fuego_launch_ds_rope_complex(
    void* X, const float* cos_tab, const float* sin_tab, const int32_t* pos_ids,
    int T, int n_heads, int head_dim, int rope_dim, int inverse, cudaStream_t stream
) {
    int total = T * n_heads * (rope_dim >> 1);
    ds_rope_complex_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), cos_tab, sin_tab, pos_ids,
        T, n_heads, head_dim, rope_dim, inverse
    );
}

void fuego_launch_ds_act_quant_fp8_inplace(void* X, int total_elems, cudaStream_t stream) {
    int n_blk = total_elems / 32;
    ds_act_quant_fp8_ue8m0_inplace_kernel<<<n_blk, 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), n_blk
    );
}

void fuego_launch_ds_act_quant_fp4_inplace(
    void* X, int total_elems, int group_size, int use_e4m3_scale, cudaStream_t stream
) {
    int n_blk = total_elems / group_size;
    ds_act_quant_fp4_inplace_kernel<<<n_blk, 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(X), n_blk, group_size, use_e4m3_scale
    );
}

void fuego_launch_ds_grouped_wo_a_fp8(
    const void* W, const uint8_t* S, const void* O, void* Out,
    int T, int n_groups, int o_lora_rank, int group_in, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_fp8_e4m3*>(W);
    const auto* Op = reinterpret_cast<const __nv_bfloat16*>(O);
    auto* Outp = reinterpret_cast<__nv_bfloat16*>(Out);
    int total_o = T * n_groups * group_in;
    __half* d_of16 = ds_ensure_f16_buf(total_o);
    ds_bf16_to_f16_kernel<<<(total_o + 2047) / 2048, 256, 0, stream>>>(Op, d_of16, total_o);
    dim3 grid((o_lora_rank + 7) / 8, n_groups);
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        const __half* o_off = d_of16 + (size_t)off * n_groups * group_in;
        __nv_bfloat16* out_off = Outp + (size_t)off * n_groups * o_lora_rank;
        switch (tc) {
            case 1: ds_grouped_wo_a_fp8_t_kernel<1><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 2: ds_grouped_wo_a_fp8_t_kernel<2><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 3: ds_grouped_wo_a_fp8_t_kernel<3><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 4: ds_grouped_wo_a_fp8_t_kernel<4><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 5: ds_grouped_wo_a_fp8_t_kernel<5><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 6: ds_grouped_wo_a_fp8_t_kernel<6><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            case 7: ds_grouped_wo_a_fp8_t_kernel<7><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
            default: ds_grouped_wo_a_fp8_t_kernel<8><<<grid, 128, 0, stream>>>(Wp, S, o_off, out_off, n_groups, o_lora_rank, group_in); break;
        }
        off += tc;
    }
}

void fuego_launch_ds_bf16_linear(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
) {
    const auto* Wp = reinterpret_cast<const __nv_bfloat16*>(W);
    const auto* Xp = reinterpret_cast<const __nv_bfloat16*>(X);
    auto* Ybp = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    if (T == 1) {
        if (M <= 1024) {
            ds_bf16_linear_t1_1row_kernel<<<(M + 3) / 4, 128, 0, stream>>>(Wp, Xp, Y_f32, Ybp, M, K, scale);
        } else {
            ds_bf16_linear_t1_kernel<<<(M + 31) / 32, 256, 0, stream>>>(Wp, Xp, Y_f32, Ybp, M, K, scale);
        }
    } else {
        int grid = (M + 3) / 4;
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            const __nv_bfloat16* x_off = Xp + (size_t)off * K;
            float* yf_off = Y_f32 ? (Y_f32 + (size_t)off * M) : nullptr;
            __nv_bfloat16* yb_off = Ybp ? (Ybp + (size_t)off * M) : nullptr;
            switch (tc) {
                case 1: ds_bf16_linear_smallt_t_kernel<1><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 2: ds_bf16_linear_smallt_t_kernel<2><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 3: ds_bf16_linear_smallt_t_kernel<3><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 4: ds_bf16_linear_smallt_t_kernel<4><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 5: ds_bf16_linear_smallt_t_kernel<5><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 6: ds_bf16_linear_smallt_t_kernel<6><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                case 7: ds_bf16_linear_smallt_t_kernel<7><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
                default: ds_bf16_linear_smallt_t_kernel<8><<<grid, 128, 0, stream>>>(Wp, x_off, yf_off, yb_off, M, K, scale); break;
            }
            off += tc;
        }
    }
}

void fuego_launch_ds_add_argmax_f32(
    const float* a, const float* b, int V, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    ds_add_argmax_f32_kernel<<<1, 256, 0, stream>>>(a, b, V, out_id, out_val);
}

void fuego_launch_ds_dspark_conf_dot(
    const void* x_coll, const void* m_emb, const void* conf_w, int h_dim, int mr, float* out_val, cudaStream_t stream
) {
    ds_dspark_conf_dot_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_coll),
        reinterpret_cast<const __nv_bfloat16*>(m_emb),
        reinterpret_cast<const __nv_bfloat16*>(conf_w),
        h_dim, mr, out_val
    );
}

void fuego_launch_ds_clamped_swiglu(
    const void* gate, const void* up, void* out, int total, float swiglu_limit, cudaStream_t stream
) {
    ds_clamped_swiglu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out), total, swiglu_limit
    );
}

void fuego_launch_ds_compressor_pool2(
    const float* kv_pair, const float* score_pair, void* out_bf16,
    int n_pairs, int head_dim, cudaStream_t stream
) {
    int total = n_pairs * head_dim;
    ds_compressor_pool2_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        kv_pair, score_pair, reinterpret_cast<__nv_bfloat16*>(out_bf16), n_pairs, head_dim
    );
}

void fuego_launch_ds_rmsnorm(
    const void* X, const void* W, void* Y, int T, int dim, float eps, cudaStream_t stream
) {
    ds_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(Y), T, dim, eps
    );
}

void fuego_launch_ds_hc_expand(const void* X, void* H, int T, int dim, cudaStream_t stream) {
    int total = T * dim;
    ds_hc_expand_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<__nv_bfloat16*>(H), T, dim
    );
}

void fuego_launch_ds_hc_collapse(
    const void* H, const float* pre_mix, void* Y, int T, int dim, int use_mean, cudaStream_t stream
) {
    int total = T * dim;
    ds_hc_collapse_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(H), pre_mix,
        reinterpret_cast<__nv_bfloat16*>(Y), T, dim, use_mean
    );
}

void fuego_launch_ds_bf16_add_inplace(void* dst, const void* src, int total, cudaStream_t stream) {
    ds_bf16_add_inplace_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst), reinterpret_cast<const __nv_bfloat16*>(src), total
    );
}

void fuego_launch_ds_engram_dequant(
    const void* w_fp8, const uint8_t* s_u8, void* out_bf16, int n_rows, int head_dim, cudaStream_t stream
) {
    ds_engram_dequant_kernel<<<n_rows, 256, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8), s_u8,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_rows, head_dim
    );
}

void fuego_launch_ds_indexer_score(
    const void* Q_idx, const void* K_idx, const float* weights, float* scores_out,
    int T, int n_heads, int cmp_len, cudaStream_t stream
) {
    ds_indexer_score_kernel<<<dim3((cmp_len + 7) / 8, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q_idx),
        reinterpret_cast<const __nv_bfloat16*>(K_idx),
        weights, scores_out, T, n_heads, cmp_len
    );
}

void fuego_launch_ds_argmax_f32(
    const float* logits, int V, int32_t* out_id, float* out_val, cudaStream_t stream
) {
    ds_argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, V, out_id, out_val);
}

// Comprehensive GB10 self-test + microbenchmark for DS1214 kernels!
int fuego_ds_kernels_self_test(
    float* out_fp8_err, float* out_moe_err, float* out_mhc_err, float* out_attn_err,
    float* out_moe_us_t1, float* out_fp8_gbs_t1
) {
    uint32_t rng = 20261223u;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    float fp4_lut[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

    // 1. Test 32x32 UE8M0 FP8 GEMV on real DS1214 shape (M=5120, K=5120)
    {
        int M = 5120, K = 5120;
        std::vector<__nv_fp8_e4m3> hW((size_t)M * K);
        std::vector<uint8_t> hS((M / 32) * (K / 32));
        std::vector<__nv_bfloat16> hX(K);
        for (auto& w : hW) w = __nv_fp8_e4m3(((int)(nxt() & 255) - 128) / 32.0f);
        for (auto& s : hS) s = (uint8_t)(123 + (nxt() & 7)); // 2^-4 .. 2^3
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 128.0f);

        __nv_fp8_e4m3* dW; uint8_t* dS; __nv_bfloat16 *dX, *dY;
        cudaMalloc(&dW, hW.size()); cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dS, hS.size()); cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dX, K * 2); cudaMemcpy(dX, hX.data(), K * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dY, M * 2);

        fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dX, dY, M, K, 1, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hY(M);
        cudaMemcpy(hY.data(), dY, M * 2, cudaMemcpyDeviceToHost);

        float max_rel = 0.0f;
        for (int m = 0; m < M; m += 97) {
            double ref = 0, mag = 0;
            for (int kb = 0; kb < K / 32; ++kb) {
                float sc = ue8m0_to_f32(hS[(m / 32) * (K / 32) + kb]);
                for (int j = 0; j < 32; ++j) {
                    double v = (double)float(hW[(size_t)m * K + kb * 32 + j]) * sc * __bfloat162float(hX[kb * 32 + j]);
                    ref += v; mag += std::abs(v);
                }
            }
            float rel = (float)(std::abs(__bfloat162float(hY[m]) - ref) / (mag + 1e-6));
            if (rel > max_rel) max_rel = rel;
        }
        *out_fp8_err = max_rel;

        // Time T=1 streaming BW across 16 copies (~420 MB > L2)
        int nc = 16;
        std::vector<__nv_fp8_e4m3*> dWs(nc);
        for (int c = 0; c < nc; ++c) { cudaMalloc(&dWs[c], hW.size()); cudaMemcpy(dWs[c], hW.data(), hW.size(), cudaMemcpyHostToDevice); }
        for (int i = 0; i < 16; ++i) fuego_launch_ds_fp8_ue8m0_gemm(dWs[i % nc], dS, dX, dY, M, K, 1, 0);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < 32; ++i) fuego_launch_ds_fp8_ue8m0_gemm(dWs[i % nc], dS, dX, dY, M, K, 1, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 32.0f;
        *out_fp8_gbs_t1 = (float)((double)(hW.size() + hS.size()) / (ms * 1e-3) / 1e9);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        for (int c = 0; c < nc; ++c) cudaFree(dWs[c]);

        // Also verify Blackwell m16n8k16 FP8 MMA accuracy & latency on T=6 (DSpark verify) and T=32 (prefill)
        for (int test_t : {6, 32}) {
            std::vector<__nv_bfloat16> hXt(test_t * K);
            for (auto& x : hXt) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
            __nv_bfloat16 *dXt, *dYt;
            cudaMalloc(&dXt, hXt.size() * 2); cudaMemcpy(dXt, hXt.data(), hXt.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&dYt, (size_t)test_t * M * 2);
            fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaDeviceSynchronize();
            std::vector<__nv_bfloat16> hYt((size_t)test_t * M);
            cudaMemcpy(hYt.data(), dYt, hYt.size() * 2, cudaMemcpyDeviceToHost);
            float mma_err = 0.0f;
            for (int ti = 0; ti < test_t; ti += (test_t == 6 ? 1 : 7)) {
                for (int m = 0; m < M; m += 257) {
                    double ref = 0.0, mag = 0.0;
                    for (int k = 0; k < K; ++k) {
                        float sc = ue8m0_to_f32(hS[(m / 32) * (K / 32) + (k / 32)]);
                        double wv = (float)hW[(size_t)m * K + k] * sc;
                        double xv = __bfloat162float(hXt[(size_t)ti * K + k]);
                        ref += wv * xv; mag += std::abs(wv * xv);
                    }
                    float rel = (float)(std::abs(__bfloat162float(hYt[(size_t)ti * M + m]) - ref) / (mag + 1e-6));
                    if (rel > mma_err) mma_err = rel;
                }
            }
            if (mma_err > *out_fp8_err) *out_fp8_err = mma_err;
            cudaEvent_t m0, m1; cudaEventCreate(&m0); cudaEventCreate(&m1);
            for (int w = 0; w < 5; ++w) fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaDeviceSynchronize();
            cudaEventRecord(m0);
            for (int w = 0; w < 30; ++w) fuego_launch_ds_fp8_ue8m0_gemm(dW, dS, dXt, dYt, M, K, test_t, 0);
            cudaEventRecord(m1); cudaEventSynchronize(m1);
            float mms = 0; cudaEventElapsedTime(&mms, m0, m1); mms /= 30.0f;
            double tflops = (2.0 * M * K * test_t) / (mms * 1e-3) / 1e12;
            printf("[DS1214 FP8 MMA T=%d (%dx%d)] err=%.3e | %.3f ms | %.2f TFLOPS\n", test_t, M, K, mma_err, mms, tflops);
            cudaEventDestroy(m0); cudaEventDestroy(m1);
            cudaFree(dXt); cudaFree(dYt);
        }
        cudaFree(dW); cudaFree(dS); cudaFree(dX); cudaFree(dY);
    }

    // 2. Test Fused MXFP4 1x32 UE8M0 Top-6 MoE on real DS1214 TP4 shape (H=5120, inter_local=576, E=16, top_k=6)
    {
        int E = 16, H = 5120, inter = 576, top_k = 6;
        size_t w1_sz = (size_t)E * inter * (H / 2), s1_sz = (size_t)E * inter * (H / 32);
        size_t w2_sz = (size_t)E * H * (inter / 2), s2_sz = (size_t)E * H * (inter / 32);
        std::vector<uint8_t> hW1(w1_sz), hS1(s1_sz), hW3(w1_sz), hS3(s1_sz), hW2(w2_sz), hS2(s2_sz);
        std::vector<__nv_bfloat16> hX(H);
        for (auto& b : hW1) b = (uint8_t)(nxt() >> 24);
        for (auto& b : hW3) b = (uint8_t)(nxt() >> 24);
        for (auto& b : hW2) b = (uint8_t)(nxt() >> 24);
        for (auto& s : hS1) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& s : hS3) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& s : hS2) s = (uint8_t)(122 + (nxt() & 3));
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        int32_t hIds[6] = {1, 4, 7, 9, 12, 15};
        float hWts[6] = {0.35f, 0.30f, 0.25f, 0.22f, 0.20f, 0.18f};

        uint8_t *dW1, *dS1, *dW3, *dS3, *dW2, *dS2;
        __nv_bfloat16 *dX, *dMid, *dOut;
        int32_t *dIds; float *dWts;
        cudaMalloc(&dW1, w1_sz); cudaMemcpy(dW1, hW1.data(), w1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS1, s1_sz); cudaMemcpy(dS1, hS1.data(), s1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dW3, w1_sz); cudaMemcpy(dW3, hW3.data(), w1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS3, s1_sz); cudaMemcpy(dS3, hS3.data(), s1_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dW2, w2_sz); cudaMemcpy(dW2, hW2.data(), w2_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dS2, s2_sz); cudaMemcpy(dS2, hS2.data(), s2_sz, cudaMemcpyHostToDevice);
        cudaMalloc(&dX, H * 2); cudaMemcpy(dX, hX.data(), H * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dIds, 24); cudaMemcpy(dIds, hIds, 24, cudaMemcpyHostToDevice);
        cudaMalloc(&dWts, 24); cudaMemcpy(dWts, hWts, 24, cudaMemcpyHostToDevice);
        cudaMalloc(&dMid, top_k * inter * 2);
        cudaMalloc(&dOut, H * 2);

        fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hOut(H);
        cudaMemcpy(hOut.data(), dOut, H * 2, cudaMemcpyDeviceToHost);

        // CPU exact reference
        std::vector<std::vector<double>> mid_ref(top_k, std::vector<double>(inter, 0.0));
        for (int k = 0; k < top_k; ++k) {
            int eid = hIds[k];
            for (int m = 0; m < inter; ++m) {
                double g = 0, u = 0;
                for (int kb = 0; kb < H / 32; ++kb) {
                    float s1 = ue8m0_to_f32(hS1[((size_t)eid * inter + m) * (H / 32) + kb]);
                    float s3 = ue8m0_to_f32(hS3[((size_t)eid * inter + m) * (H / 32) + kb]);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b1 = hW1[((size_t)eid * inter + m) * (H / 2) + kb * 16 + i];
                        uint8_t b3 = hW3[((size_t)eid * inter + m) * (H / 2) + kb * 16 + i];
                        double x0 = __bfloat162float(hX[kb * 32 + 2 * i]);
                        double x1 = __bfloat162float(hX[kb * 32 + 2 * i + 1]);
                        g += (fp4_lut[b1 & 15] * x0 + fp4_lut[b1 >> 4] * x1) * s1;
                        u += (fp4_lut[b3 & 15] * x0 + fp4_lut[b3 >> 4] * x1) * s3;
                    }
                }
                u = std::min(std::max(u, -10.0), 10.0);
                g = std::min(g, 10.0);
                mid_ref[k][m] = __bfloat162float(__float2bfloat16((float)((g / (1.0 + std::exp(-g))) * u * hWts[k])));
            }
        }
        float max_rel = 0.0f;
        for (int m = 0; m < H; m += 137) {
            double ref = 0, mag = 0;
            for (int k = 0; k < top_k; ++k) {
                int eid = hIds[k];
                for (int kb = 0; kb < inter / 32; ++kb) {
                    float s2 = ue8m0_to_f32(hS2[((size_t)eid * H + m) * (inter / 32) + kb]);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b2 = hW2[((size_t)eid * H + m) * (inter / 2) + kb * 16 + i];
                        double v0 = fp4_lut[b2 & 15] * s2 * mid_ref[k][kb * 32 + 2 * i];
                        double v1 = fp4_lut[b2 >> 4] * s2 * mid_ref[k][kb * 32 + 2 * i + 1];
                        ref += v0 + v1; mag += std::abs(v0) + std::abs(v1);
                    }
                }
            }
            float rel = (float)(std::abs(__bfloat162float(hOut[m]) - ref) / (mag + 1e-6));
            if (rel > max_rel) max_rel = rel;
        }
        *out_moe_err = max_rel;

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 10; ++i) fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) fuego_launch_ds_mxfp4_moe(dW1, dS1, dW3, dS3, dW2, dS2, dX, dIds, dWts, dMid, dOut, 1, top_k, H, inter, 10.0f, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        *out_moe_us_t1 = (ms / 50.0f) * 1000.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dW1); cudaFree(dS1); cudaFree(dW3); cudaFree(dS3); cudaFree(dW2); cudaFree(dS2);
        cudaFree(dX); cudaFree(dIds); cudaFree(dWts); cudaFree(dMid); cudaFree(dOut);
    }

    // 3. Test mHC Sinkhorn-Knopp doubly stochastic property (row sums & col sums == 1.0!)
    {
        int hc_dim = 4 * 5120;
        std::vector<__nv_bfloat16> hX(hc_dim);
        std::vector<float> hFn(24 * hc_dim), hBase(24, 0.0f), hScale = {0.1f, 0.1f, 0.1f};
        for (auto& x : hX) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 128.0f);
        for (auto& f : hFn) f = ((int)(nxt() & 255) - 128) / 512.0f;
        __nv_bfloat16* dX; float *dFn, *dSc, *dBs, *dPre, *dPost, *dComb;
        cudaMalloc(&dX, hc_dim * 2); cudaMemcpy(dX, hX.data(), hc_dim * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dFn, hFn.size() * 4); cudaMemcpy(dFn, hFn.data(), hFn.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dSc, 12); cudaMemcpy(dSc, hScale.data(), 12, cudaMemcpyHostToDevice);
        cudaMalloc(&dBs, 96); cudaMemcpy(dBs, hBase.data(), 96, cudaMemcpyHostToDevice);
        cudaMalloc(&dPre, 16); cudaMalloc(&dPost, 16); cudaMalloc(&dComb, 64);
        fuego_launch_ds_mhc_mix_sinkhorn(dX, dFn, dSc, dBs, dPre, dPost, dComb, 1, hc_dim, 20, 1e-20f, 1e-6f, 0);
        cudaDeviceSynchronize();
        float hComb[16]; cudaMemcpy(hComb, dComb, 64, cudaMemcpyDeviceToHost);
        float max_dev = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float rs = 0, cs = 0;
            for (int j = 0; j < 4; ++j) { rs += hComb[i * 4 + j]; cs += hComb[j * 4 + i]; }
            max_dev = std::max(max_dev, std::max(std::abs(rs - 1.0f), std::abs(cs - 1.0f)));
        }
        *out_mhc_err = max_dev;
        cudaFree(dX); cudaFree(dFn); cudaFree(dSc); cudaFree(dBs); cudaFree(dPre); cudaFree(dPost); cudaFree(dComb);
    }

    // 4. Test DS1214 Sparse MLA Attention (head_dim=512, n_heads=16, attn_sink) vs CPU FP64!
    {
        int n_heads = 16, topk = 64, n_slots = 128;
        std::vector<__nv_bfloat16> hQ(n_heads * 512), hKV(n_slots * 512);
        std::vector<float> hSink(n_heads, -1.5f);
        std::vector<int32_t> hIdx(topk);
        for (auto& x : hQ) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        for (auto& x : hKV) x = __float2bfloat16(((int)(nxt() & 255) - 128) / 256.0f);
        for (int i = 0; i < topk; ++i) hIdx[i] = (i < 50) ? (i * 2) : -1;

        __nv_bfloat16 *dQ, *dKV, *dO; float* dSink; int32_t* dIdx;
        cudaMalloc(&dQ, hQ.size() * 2); cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dKV, hKV.size() * 2); cudaMemcpy(dKV, hKV.data(), hKV.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dSink, n_heads * 4); cudaMemcpy(dSink, hSink.data(), n_heads * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dIdx, topk * 4); cudaMemcpy(dIdx, hIdx.data(), topk * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dO, hQ.size() * 2);

        float scale = 1.0f / std::sqrt(512.0f);
        fuego_launch_ds_sparse_mla_attn(dQ, dKV, dSink, dIdx, dO, 1, n_heads, topk, scale, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hO(hQ.size());
        cudaMemcpy(hO.data(), dO, hO.size() * 2, cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int h = 0; h < n_heads; h += 3) {
            std::vector<double> sc(50);
            double mx = -1e30;
            for (int i = 0; i < 50; ++i) {
                double dot = 0;
                for (int d = 0; d < 512; ++d) dot += __bfloat162float(hQ[h * 512 + d]) * __bfloat162float(hKV[hIdx[i] * 512 + d]);
                sc[i] = dot * scale;
                if (sc[i] > mx) mx = sc[i];
            }
            double sm = std::exp(hSink[h] - mx);
            for (int i = 0; i < 50; ++i) { sc[i] = std::exp(sc[i] - mx); sm += sc[i]; }
            for (int d = 0; d < 512; d += 19) {
                double ref = 0;
                for (int i = 0; i < 50; ++i) ref += (sc[i] / sm) * __bfloat162float(hKV[hIdx[i] * 512 + d]);
                max_err = std::max(max_err, (float)std::abs(__bfloat162float(hO[h * 512 + d]) - ref));
            }
        }
        *out_attn_err = max_err;
        cudaFree(dQ); cudaFree(dKV); cudaFree(dSink); cudaFree(dIdx); cudaFree(dO);
    }
    return 0;
}

} // extern "C"
