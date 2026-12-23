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

// Multi-token (T=2..8) 2-rows/warp coalesced streaming FP8 32x32 UE8M0 GEMM (shares X & scale across 2 rows!)
__global__ void __launch_bounds__(256) ds_fp8_ue8m0_gemm_smallt_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M, int K, int T
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = (blockIdx.x * 8 + warp_id) * 2;
    if (m0 >= M) return;

    int k_u4 = K >> 4;
    int k_blk = K >> 5;
    int m_blk = m0 >> 5;
    const uint4* W0 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 0) * K);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + (size_t)(m0 + 1) * K);
    const uint8_t* S_row = S + (size_t)m_blk * k_blk;

    float a0[8], a1[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv0 = __ldg(&W0[iu]);
        uint4 wv1 = (m0 + 1 < M) ? __ldg(&W1[iu]) : make_uint4(0, 0, 0, 0);
        for (int t = 0; t < T; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)t * K + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            uint4 x1 = __ldg(&xp[1]);

            float b0 = dot_fp8x4_bf16x4(wv0.x, x0.x, x0.y, 0.0f);
            b0 = dot_fp8x4_bf16x4(wv0.y, x0.z, x0.w, b0);
            b0 = dot_fp8x4_bf16x4(wv0.z, x1.x, x1.y, b0);
            b0 = dot_fp8x4_bf16x4(wv0.w, x1.z, x1.w, b0);
            a0[t] = fmaf(b0, sc, a0[t]);

            if (m0 + 1 < M) {
                float b1 = dot_fp8x4_bf16x4(wv1.x, x0.x, x0.y, 0.0f);
                b1 = dot_fp8x4_bf16x4(wv1.y, x0.z, x0.w, b1);
                b1 = dot_fp8x4_bf16x4(wv1.z, x1.x, x1.y, b1);
                b1 = dot_fp8x4_bf16x4(wv1.w, x1.z, x1.w, b1);
                a1[t] = fmaf(b1, sc, a1[t]);
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        float v0 = a0[t], v1 = a1[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
        }
        if (lane == 0) {
            Y[(size_t)t * M + m0] = __float2bfloat16(v0);
            if (m0 + 1 < M) Y[(size_t)t * M + m0 + 1] = __float2bfloat16(v1);
        }
    }
}

// ---- 2. DS1214 Fused MXFP4 (1x32 UE8M0) Top-K Routed MoE Kernels ----
// Experts are tensor-split across TP ranks: inter_local = 2304 / tp_size (576 on TP4, 288 on TP8).
// Expert weights are packed contiguously across all E=384 experts:
//   W1_all, W3_all: [E, inter_local, K/2] uint8  | S1_all, S3_all: [E, inter_local, K/32] uint8 (ue8m0)
//   W2_all:         [E, K, inter_local/2] uint8  | S2_all:         [E, K, inter_local/32] uint8 (ue8m0)
// Pass 1: fused W1 + W3 + clamped SwiGLU (swiglu_limit=10.0) + routing weight multiply!
// Grid: ((inter_local + 7) / 8, T * top_k). Block: 256 (8 warps = 8 intermediate rows).
__global__ void __launch_bounds__(256) ds_mxfp4_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __nv_bfloat16* __restrict__ X,         // [T, K]
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    const float* __restrict__ topk_weights,      // [T, top_k]
    __nv_bfloat16* __restrict__ mid_out,         // [T, top_k, inter_local]
    int T, int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 8 + warp_id;
    if (m >= inter_local) return;

    int tk_idx = blockIdx.y;
    int t = tk_idx / top_k;
    int expert_id = topk_ids[tk_idx];
    float route_w = topk_weights[tk_idx];

    int k_blk = K >> 5; // K / 32 (each block = 16 bytes of FP4 = 1 uint4, 1 byte of ue8m0!)
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;

    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const __nv_bfloat16* x_row = X + (size_t)t * K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));

        float g_blk = 0.0f, u_blk = 0.0f;
        uint4 xv = __ldg(&xp[0]);
        g_blk = dot_fp4x8_bf16x8(p1.x, xv, g_blk); u_blk = dot_fp4x8_bf16x8(p3.x, xv, u_blk);
        xv = __ldg(&xp[1]);
        g_blk = dot_fp4x8_bf16x8(p1.y, xv, g_blk); u_blk = dot_fp4x8_bf16x8(p3.y, xv, u_blk);
        xv = __ldg(&xp[2]);
        g_blk = dot_fp4x8_bf16x8(p1.z, xv, g_blk); u_blk = dot_fp4x8_bf16x8(p3.z, xv, u_blk);
        xv = __ldg(&xp[3]);
        g_blk = dot_fp4x8_bf16x8(p1.w, xv, g_blk); u_blk = dot_fp4x8_bf16x8(p3.w, xv, u_blk);
        g_acc = fmaf(g_blk, sc1, g_acc);
        u_acc = fmaf(u_blk, sc3, u_acc);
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
        mid_out[(size_t)tk_idx * inter_local + m] = __float2bfloat16(act);
    }
}

// Pass 1 (Expert-Grouped): Each unique active expert `u` is read ONCE from DRAM across all `cnt` tokens hitting it!
// `uniq_experts[u]` = expert_id, `group_offsets[u..u+1]` = range into `group_tk_indices` (each entry = t * top_k + k).
// For T=6 DSpark verify, cuts MXFP4 DRAM reads by ~35-45% because repeated experts are reused in registers!
__global__ void __launch_bounds__(256) ds_mxfp4_moe_grouped_gate_up_kernel(
    const uint8_t* __restrict__ W1_all,
    const uint8_t* __restrict__ S1_all,
    const uint8_t* __restrict__ W3_all,
    const uint8_t* __restrict__ S3_all,
    const __nv_bfloat16* __restrict__ X,          // [T, K]
    const float* __restrict__ topk_weights,       // [T * top_k]
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    __nv_bfloat16* __restrict__ mid_out,          // [T * top_k, inter_local]
    int top_k, int inter_local, int K, float swiglu_limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 8 + warp_id;
    if (m >= inter_local) return;

    int u = blockIdx.y;
    int expert_id = uniq_experts[u];
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    int cnt = g1 - g0;
    if (cnt <= 0) return;

    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)inter_local * (K >> 1);
    size_t s_exp_stride = (size_t)inter_local * k_blk;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s1_row = S1_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_all + (size_t)expert_id * w_exp_stride + (size_t)m * (K >> 1));
    const uint8_t* s3_row = S3_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;

    // Handle up to 8 tokens hitting the same expert in a single DRAM pass!
    int tk_ids[8];
    int tok_ids[8];
    float g_acc[8], u_acc[8];
    int n_cur = cnt < 8 ? cnt : 8;
    for (int i = 0; i < n_cur; ++i) {
        int tk = group_tk_indices[g0 + i];
        tk_ids[i] = tk;
        tok_ids[i] = tk / top_k;
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    for (int kb = lane; kb < k_blk; kb += 32) {
        uint4 p1 = __ldg(&w1_row[kb]);
        uint4 p3 = __ldg(&w3_row[kb]);
        float sc1 = ue8m0_to_f32(__ldg(&s1_row[kb]));
        float sc3 = ue8m0_to_f32(__ldg(&s3_row[kb]));
        for (int i = 0; i < n_cur; ++i) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)tok_ids[i] * K + (kb << 5));
            float gb = 0.0f, ub = 0.0f;
            uint4 xv = __ldg(&xp[0]);
            gb = dot_fp4x8_bf16x8(p1.x, xv, gb); ub = dot_fp4x8_bf16x8(p3.x, xv, ub);
            xv = __ldg(&xp[1]);
            gb = dot_fp4x8_bf16x8(p1.y, xv, gb); ub = dot_fp4x8_bf16x8(p3.y, xv, ub);
            xv = __ldg(&xp[2]);
            gb = dot_fp4x8_bf16x8(p1.z, xv, gb); ub = dot_fp4x8_bf16x8(p3.z, xv, ub);
            xv = __ldg(&xp[3]);
            gb = dot_fp4x8_bf16x8(p1.w, xv, gb); ub = dot_fp4x8_bf16x8(p3.w, xv, ub);
            g_acc[i] = fmaf(gb, sc1, g_acc[i]);
            u_acc[i] = fmaf(ub, sc3, u_acc[i]);
        }
    }
    for (int i = 0; i < n_cur; ++i) {
        float g = g_acc[i], u_v = u_acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xFFFFFFFFu, g, off);
            u_v += __shfl_down_sync(0xFFFFFFFFu, u_v, off);
        }
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                u_v = fminf(fmaxf(u_v, -swiglu_limit), swiglu_limit);
                g = fminf(g, swiglu_limit);
            }
            float rw = topk_weights[tk_ids[i]];
            float act = (g / (1.0f + expf(-g))) * u_v * rw;
            mid_out[(size_t)tk_ids[i] * inter_local + m] = __float2bfloat16(act);
        }
    }
}

// Pass 2 (Expert-Grouped, 16-lane half-warp per output row -> 90% utilization at inter_local=576!)
__global__ void __launch_bounds__(256) ds_mxfp4_moe_grouped_down_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __nv_bfloat16* __restrict__ mid_in,     // [T * top_k, inter_local]
    const int32_t* __restrict__ uniq_experts,     // [n_uniq]
    const int32_t* __restrict__ group_offsets,    // [n_uniq + 1]
    const int32_t* __restrict__ group_tk_indices, // [T * top_k]
    float* __restrict__ out_f32,                  // [T, hidden] (pre-zeroed)
    int top_k, int hidden, int inter_local
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 16 + hw_id;
    if (m >= hidden) return;

    int u = blockIdx.y;
    int expert_id = uniq_experts[u];
    int g0 = group_offsets[u];
    int g1 = group_offsets[u + 1];
    int n_cur = (g1 - g0) < 8 ? (g1 - g0) : 8;
    if (n_cur <= 0) return;

    int k_blk = inter_local >> 5;
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;
    const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
    const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;

    int tk_ids[8], tok_ids[8];
    float acc[8];
    for (int i = 0; i < n_cur; ++i) {
        tk_ids[i] = group_tk_indices[g0 + i];
        tok_ids[i] = tk_ids[i] / top_k;
        acc[i] = 0.0f;
    }
    for (int kb = hlane; kb < k_blk; kb += 16) {
        uint4 p2 = __ldg(&w2_row[kb]);
        float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
        for (int i = 0; i < n_cur; ++i) {
            const uint4* xp = reinterpret_cast<const uint4*>(mid_in + (size_t)tk_ids[i] * inter_local + (kb << 5));
            float blk = dot_fp4x8_bf16x8(p2.x, __ldg(&xp[0]), 0.0f);
            blk = dot_fp4x8_bf16x8(p2.y, __ldg(&xp[1]), blk);
            blk = dot_fp4x8_bf16x8(p2.z, __ldg(&xp[2]), blk);
            blk = dot_fp4x8_bf16x8(p2.w, __ldg(&xp[3]), blk);
            acc[i] = fmaf(blk, sc2, acc[i]);
        }
    }
    for (int i = 0; i < n_cur; ++i) {
        float v = acc[i];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (hlane == 0) atomicAdd(&out_f32[(size_t)tok_ids[i] * hidden + m], v);
    }
}

__global__ void __launch_bounds__(256) ds_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16(src[i]);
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

// Pass 2 (T=1 direct, 16-lane half-warp per output row -> 90% lane utilization at inter_local=576!)
// Grid: ((hidden + 15) / 16, T). Block: 256 (16 half-warps = 16 hidden output dims).
__global__ void __launch_bounds__(256) ds_mxfp4_moe_down_reduce_kernel(
    const uint8_t* __restrict__ W2_all,
    const uint8_t* __restrict__ S2_all,
    const __nv_bfloat16* __restrict__ mid_in,    // [T, top_k, inter_local]
    const int32_t* __restrict__ topk_ids,        // [T, top_k]
    __nv_bfloat16* __restrict__ out,             // [T, hidden]
    int T, int top_k, int hidden, int inter_local
) {
    int hw_id = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int m = blockIdx.x * 16 + hw_id;
    int t = blockIdx.y;
    if (m >= hidden || t >= T) return;

    int k_blk = inter_local >> 5; // 576 / 32 = 18 blocks on TP4 -> 16 lanes cover 18 blocks cleanly!
    size_t w_exp_stride = (size_t)hidden * (inter_local >> 1);
    size_t s_exp_stride = (size_t)hidden * k_blk;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int tk_idx = t * top_k + k;
        int expert_id = topk_ids[tk_idx];
        const uint4* w2_row = reinterpret_cast<const uint4*>(W2_all + (size_t)expert_id * w_exp_stride + (size_t)m * (inter_local >> 1));
        const uint8_t* s2_row = S2_all + (size_t)expert_id * s_exp_stride + (size_t)m * k_blk;
        const __nv_bfloat16* x_row = mid_in + (size_t)tk_idx * inter_local;

        for (int kb = hlane; kb < k_blk; kb += 16) {
            uint4 p2 = __ldg(&w2_row[kb]);
            float sc2 = ue8m0_to_f32(__ldg(&s2_row[kb]));
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + (kb << 5));
            float blk = dot_fp4x8_bf16x8(p2.x, __ldg(&xp[0]), 0.0f);
            blk = dot_fp4x8_bf16x8(p2.y, __ldg(&xp[1]), blk);
            blk = dot_fp4x8_bf16x8(p2.z, __ldg(&xp[2]), blk);
            blk = dot_fp4x8_bf16x8(p2.w, __ldg(&xp[3]), blk);
            total = fmaf(blk, sc2, total);
        }
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    if (hlane == 0) out[(size_t)t * hidden + m] = __float2bfloat16(total);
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
    const float* __restrict__ raw_mix_in,    // [T, 25]
    const float* __restrict__ hc_scale,      // [3]
    const float* __restrict__ hc_base,       // [24]
    float* __restrict__ out_pre,             // [T, 4]
    float* __restrict__ out_post,            // [T, 4]
    float* __restrict__ out_comb,            // [T, 16]
    int T, int sinkhorn_iters, float hc_eps
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    float inv_rms = raw_mix_in[t * 25 + 24];
    float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    for (int j = 0; j < 4; ++j) {
        float v0 = raw_mix_in[t * 25 + j] * inv_rms * sc0 + hc_base[j];
        out_pre[t * 4 + j] = (1.0f / (1.0f + expf(-v0))) + hc_eps;
        float v1 = raw_mix_in[t * 25 + 4 + j] * inv_rms * sc1 + hc_base[4 + j];
        out_post[t * 4 + j] = 2.0f / (1.0f + expf(-v1));
    }
    float c[4][4];
    for (int j = 0; j < 4; ++j) {
        float rmax = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float v = raw_mix_in[t * 25 + 8 + j * 4 + k] * inv_rms * sc2 + hc_base[8 + j * 4 + k];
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

// ---- 9. DS1214 Grouped Block-Diagonal wo_a FP8 32x32 UE8M0 Projection (Reuses wo_a across T<=8!) ----
// Cuts wo_a DRAM traffic by 6x during T=6 DSpark verify (1.92 GB -> 320 MB across 40 layers!).
__global__ void __launch_bounds__(256) ds_grouped_wo_a_fp8_kernel(
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ O,
    __nv_bfloat16* __restrict__ Out,
    int T, int n_groups, int o_lora_rank, int group_in
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp_id;
    int g = blockIdx.y;
    if (r >= o_lora_rank || g >= n_groups) return;

    int k_blk = group_in >> 5;
    int r_blk = r >> 5;
    int nr_blk = o_lora_rank >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + ((size_t)g * o_lora_rank + r) * group_in);
    const uint8_t* S_row = S + ((size_t)g * nr_blk + r_blk) * k_blk;

    int k_u4 = group_in >> 4;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int iu = lane; iu < k_u4; iu += 32) {
        float sc = ue8m0_to_f32(__ldg(&S_row[iu >> 1]));
        uint4 wv = __ldg(&W_row[iu]);
        for (int t = 0; t < T; ++t) {
            const uint4* xp = reinterpret_cast<const uint4*>(O + ((size_t)t * n_groups + g) * group_in + (iu << 4));
            uint4 x0 = __ldg(&xp[0]);
            float blk = dot_fp8x4_bf16x4(wv.x, x0.x, x0.y, 0.0f);
            blk = dot_fp8x4_bf16x4(wv.y, x0.z, x0.w, blk);
            uint4 x1 = __ldg(&xp[1]);
            blk = dot_fp8x4_bf16x4(wv.z, x1.x, x1.y, blk);
            blk = dot_fp8x4_bf16x4(wv.w, x1.z, x1.w, blk);
            acc[t] = fmaf(blk, sc, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Out[((size_t)t * n_groups + g) * o_lora_rank + r] = __float2bfloat16(v);
    }
}

// ---- 10. General BF16 GEMV/GEMM (4 rows/warp for T=1; W-reusing multi-T for T=2..8!) ----
// Cuts lm_head verify DRAM reads by 6x (reads 331 MB head.weight ONCE across all 6 verify tokens!).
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

__global__ void __launch_bounds__(256) ds_bf16_linear_smallt_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int K, int T, float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 8 + warp_id;
    if (m >= M) return;

    int n8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)m * K);
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int vi = lane; vi < n8; vi += 32) {
        uint4 wu = __ldg(&w4[vi]);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        for (int t = 0; t < T; ++t) {
            uint4 xu = __ldg(&reinterpret_cast<const uint4*>(X + (size_t)t * K)[vi]);
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
            float a = acc[t];
            a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a))))))));
            acc[t] = a;
        }
    }
    for (int t = 0; t < T; ++t) {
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

extern "C" {

void fuego_launch_ds_fp8_ue8m0_gemm(
    const void* W, const uint8_t* S, const void* X, void* Y,
    int M, int K, int T, cudaStream_t stream
) {
    if (T == 1) {
        ds_fp8_ue8m0_gemv_t1_kernel<<<(M + 31) / 32, 256, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(W), S,
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<__nv_bfloat16*>(Y), M, K
        );
    } else {
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            ds_fp8_ue8m0_gemm_smallt_kernel<<<(M + 15) / 16, 256, 0, stream>>>(
                reinterpret_cast<const __nv_fp8_e4m3*>(W), S,
                reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)off * K,
                reinterpret_cast<__nv_bfloat16*>(Y) + (size_t)off * M, M, K, tc
            );
            off += tc;
        }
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
    if (T >= 2 && T <= 8 && T * top_k <= 64) {
        // Zero-CPU-sync GPU expert-grouped MoE! Reads each unique active expert ONCE across all T tokens!
        static int32_t* d_meta = nullptr; // [64 uniq + 65 offsets + 64 tk_idx]
        static float* d_out_f32 = nullptr;
        if (!d_meta) {
            cudaMalloc(&d_meta, 256 * sizeof(int32_t));
            cudaMalloc(&d_out_f32, 8 * 5120 * sizeof(float));
        }
        int n_tk = T * top_k;
        int32_t* d_uniq = d_meta;
        int32_t* d_offs = d_meta + 64;
        int32_t* d_tki  = d_meta + 132;
        ds_group_experts_smallt_kernel<<<1, 1, 0, stream>>>(topk_ids, n_tk, d_uniq, d_offs, d_tki, nullptr);
        ds_mxfp4_moe_grouped_gate_up_kernel<<<dim3((inter_local + 7) / 8, n_tk), 256, 0, stream>>>(
            W1_all, S1_all, W3_all, S3_all,
            reinterpret_cast<const __nv_bfloat16*>(X), topk_weights,
            d_uniq, d_offs, d_tki, reinterpret_cast<__nv_bfloat16*>(mid_buf),
            top_k, inter_local, hidden, swiglu_limit
        );
        cudaMemsetAsync(d_out_f32, 0, (size_t)T * hidden * sizeof(float), stream);
        ds_mxfp4_moe_grouped_down_kernel<<<dim3((hidden + 15) / 16, n_tk), 256, 0, stream>>>(
            W2_all, S2_all, reinterpret_cast<const __nv_bfloat16*>(mid_buf),
            d_uniq, d_offs, d_tki, d_out_f32, top_k, hidden, inter_local
        );
        int tot = T * hidden;
        ds_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_out_f32, reinterpret_cast<__nv_bfloat16*>(out), tot
        );
        return;
    }
    ds_mxfp4_moe_gate_up_swiglu_kernel<<<dim3((inter_local + 7) / 8, T * top_k), 256, 0, stream>>>(
        W1_all, S1_all, W3_all, S3_all,
        reinterpret_cast<const __nv_bfloat16*>(X), topk_ids, topk_weights,
        reinterpret_cast<__nv_bfloat16*>(mid_buf),
        T, top_k, inter_local, hidden, swiglu_limit
    );
    ds_mxfp4_moe_down_reduce_kernel<<<dim3((hidden + 15) / 16, T), 256, 0, stream>>>(
        W2_all, S2_all,
        reinterpret_cast<const __nv_bfloat16*>(mid_buf), topk_ids,
        reinterpret_cast<__nv_bfloat16*>(out),
        T, top_k, hidden, inter_local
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
        d_raw_mix, hc_scale, hc_base, out_pre, out_post, out_comb, T, sinkhorn_iters, hc_eps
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
    ds_sparse_mla_attn_kernel<<<dim3(T, (n_heads + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(KV_all),
        attn_sink, topk_idxs, reinterpret_cast<__nv_bfloat16*>(Out),
        T, n_heads, topk, softmax_scale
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
    int off = 0;
    while (off < T) {
        int tc = min(8, T - off);
        ds_grouped_wo_a_fp8_kernel<<<dim3((o_lora_rank + 7) / 8, n_groups), 256, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(W), S,
            reinterpret_cast<const __nv_bfloat16*>(O) + (size_t)off * n_groups * group_in,
            reinterpret_cast<__nv_bfloat16*>(Out) + (size_t)off * n_groups * o_lora_rank,
            tc, n_groups, o_lora_rank, group_in
        );
        off += tc;
    }
}

void fuego_launch_ds_bf16_linear(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
) {
    if (T == 1) {
        ds_bf16_linear_t1_kernel<<<(M + 31) / 32, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const __nv_bfloat16*>(X),
            Y_f32, reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            M, K, scale
        );
    } else {
        int off = 0;
        while (off < T) {
            int tc = min(8, T - off);
            ds_bf16_linear_smallt_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)off * K,
                Y_f32 ? (Y_f32 + (size_t)off * M) : nullptr,
                Y_bf16 ? (reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)off * M) : nullptr,
                M, K, tc, scale
            );
            off += tc;
        }
    }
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
