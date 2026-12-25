#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <algorithm>

extern "C" int fuego_cublaslt_nvfp4_gemm(
    const uint8_t* W_fp4, const void* S_e4m3, float scale2, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
);
extern "C" int fuego_cublaslt_nvfp4_seg_gemm(
    const uint8_t* W_fp4, const void* S_e4m3,
    int n_seg, const int* m_start, const int* m_end, const float* s2, void* const* y_ptrs,
    const void* X_bf16, int K, int T, cudaStream_t stream
);

struct SegDesc {
    int n_seg;
    int m_start[4];
    int m_end[4];
    float s2[4];
    __nv_bfloat16* y[4];
};

__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t q) {
    uint32_t sign = (q & 8u) << 28;
    uint32_t mag  = q & 7u;
    uint32_t bits = (mag == 0u) ? 0u : (mag == 1u) ? 0x3f000000u : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(uint8_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ __nv_bfloat162 cvt_e2m1x2_scaled_to_bf16x2(uint8_t byte_val, float sg) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    return __floats2bfloat162_rn(fv.x * sg, fv.y * sg);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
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

__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Fast BF16 -> FP16 pre-conversion (runs once per GEMM, ~3 us, eliminates per-block conversion!)
__global__ void bf16_to_f16_pre_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < n) {
        uint4 bv = *reinterpret_cast<const uint4*>(src + idx);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(bp[j]);
            out[j] = __floats2half2_rn(
                fminf(fmaxf(fv.x, -65000.f), 65000.f),
                fminf(fmaxf(fv.y, -65000.f), 65000.f)
            );
        }
        *reinterpret_cast<uint4*>(dst + idx) = *reinterpret_cast<const uint4*>(out);
    } else {
        for (int i = idx; i < n; ++i) {
            float fv = __bfloat162float(src[i]);
            dst[i] = __float2half_rn(fminf(fmaxf(fv, -65000.f), 65000.f));
        }
    }
}

// T=1 vectorized branchless GEMV supporting 1..4 fused output segments (zero divergence!)
__global__ void __launch_bounds__(256) nvfp4_w4a16_gemv_t1_seg_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    SegDesc seg,
    const __nv_bfloat16* __restrict__ X,
    int M, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int m       = blockIdx.x * 8 + warp_id;
    if (m >= M) return;

    int si = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < seg.n_seg && m >= seg.m_start[i]) si = i;
    }
    float scale2 = seg.s2[si];
    int local_m = m - seg.m_start[si];
    __nv_bfloat16* Y = seg.y[si];

    const int n_pairs = K >> 5;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)m * (K >> 1));
    const uint16_t* S_row = reinterpret_cast<const uint16_t*>(S + (size_t)m * (K >> 4));

    float acc = 0.0f;
    for (int p = lane; p < n_pairs; p += 32) {
        uint4 packed = __ldg(&W_row[p]);
        uint16_t sp  = __ldg(&S_row[p]);
        __nv_fp8_e4m3 s0_raw, s1_raw;
        s0_raw.__x = (uint8_t)(sp & 0xFFu);
        s1_raw.__x = (uint8_t)(sp >> 8);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
        const uint4* xp = reinterpret_cast<const uint4*>(X + (p << 5));
        float g0 = 0.0f, g1 = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint4 xv = __ldg(&xp[wi]);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)wb[wi * 4 + j], __NV_E2M1);
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                s = fmaf(wf.x, f.x, fmaf(wf.y, f.y, s));
            }
            if (wi < 2) g0 += s; else g1 += s;
        }
        acc = fmaf(g0, float(s0_raw), fmaf(g1, float(s1_raw), acc));
    }
    acc *= scale2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[local_m] = __float2bfloat16(acc);
}

// K_TILE=256 + Native BF16-X (zero FP16 clamping/conversion!) + Adaptive Split-K + 1..4 Fused Output Segments
// Every segment boundary is a multiple of 64, so each 64-row block belongs to exactly one segment!
template <int N_TILES>
__global__ void __launch_bounds__(128) nvfp4_splitk_bf16x_seg_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    SegDesc seg,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_part,
    int M, int K, int T, int split_k
) {
    constexpr int T_CAP = N_TILES * 8;
    __shared__ uint8_t sW[64][128];
    __shared__ uint8_t sS[64][16];
    __shared__ __nv_bfloat16 sX[T_CAP][256];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_block = blockIdx.x * 64;
    int m_warp  = m_block + warp_id * 16;
    int sk = blockIdx.y;

    int si = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < seg.n_seg && m_block >= seg.m_start[i]) si = i;
    }
    float scale2 = seg.s2[si];

    int total_ktiles = (K + 255) >> 8;
    int tiles_per_sk = (total_ktiles + split_k - 1) / split_k;
    int kt_start = sk * tiles_per_sk;
    int kt_end   = min(total_ktiles, kt_start + tiles_per_sk);
    if (kt_start >= kt_end) return;

    float c0[N_TILES], c1[N_TILES], c2[N_TILES], c3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { c0[nt]=0; c1[nt]=0; c2[nt]=0; c3[nt]=0; }

    const int K_half = K >> 1;
    const int K_grp  = K >> 4;
    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        int k0 = kt << 8;
        int k_rem = K - k0;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int wr = it * 16 + (tid >> 3);
            int wc = (tid & 7) << 4;
            int gm = m_block + wr;
            if (gm < M && (wc * 2) < k_rem) {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W + (size_t)gm * K_half + (k0 >> 1) + wc));
            } else {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            int gm = m_block + tid;
            if (gm < M && k_rem >= 256) {
                const uint8_t* sp = reinterpret_cast<const uint8_t*>(S) + (size_t)gm * K_grp + (k0 >> 4);
                if ((K_grp & 15) == 0) {
                    *reinterpret_cast<uint4*>(&sS[tid][0]) = __ldg(reinterpret_cast<const uint4*>(sp));
                } else {
                    *reinterpret_cast<uint64_t*>(&sS[tid][0]) = __ldg(reinterpret_cast<const uint64_t*>(sp));
                    *reinterpret_cast<uint64_t*>(&sS[tid][8]) = __ldg(reinterpret_cast<const uint64_t*>(sp + 8));
                }
            } else if (gm < M) {
                for (int g = 0; g < 16; ++g)
                    sS[tid][g] = (g * 16 < k_rem) ? reinterpret_cast<const uint8_t*>(S)[(size_t)gm * K_grp + (k0 >> 4) + g] : 0;
            }
        }
        int total_vecs = T_CAP * 32;
        for (int idx = tid; idx < total_vecs; idx += 128) {
            int tr = idx >> 5;
            int tc = (idx & 31) << 3;
            if (tr < T && tc < k_rem) {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) =
                    __ldg(reinterpret_cast<const uint4*>(X_bf16 + (size_t)tr * K + k0 + tc));
            } else {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            __nv_fp8_e4m3 f8_0, f8_1;
            f8_0.__x = sS[row0][ks];
            f8_1.__x = sS[row1][ks];
            float sg0 = float(f8_0) * scale2;
            float sg1 = float(f8_1) * scale2;

            __nv_bfloat162 h0 = cvt_e2m1x2_scaled_to_bf16x2(sW[row0][ks*8 + tid_in_grp],     sg0);
            __nv_bfloat162 h1 = cvt_e2m1x2_scaled_to_bf16x2(sW[row1][ks*8 + tid_in_grp],     sg1);
            __nv_bfloat162 h2 = cvt_e2m1x2_scaled_to_bf16x2(sW[row0][ks*8 + 4 + tid_in_grp], sg0);
            __nv_bfloat162 h3 = cvt_e2m1x2_scaled_to_bf16x2(sW[row1][ks*8 + 4 + tid_in_grp], sg1);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h3);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int tok = nt * 8 + group_id;
                int k_off0 = ks * 16 + tid_in_grp * 2;
                int k_off1 = k_off0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off1]);
                mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int gm0 = m_warp + group_id;
    int gm1 = gm0 + 8;
    if (split_k == 1) {
        __nv_bfloat16* Y_seg = seg.y[si];
        int m_seg_len = seg.m_end[si] - seg.m_start[si];
        int lm0 = gm0 - seg.m_start[si];
        int lm1 = gm1 - seg.m_start[si];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t0 = nt * 8 + tid_in_grp * 2;
            int t1 = t0 + 1;
            if (gm0 < seg.m_end[si]) {
                if (t0 < T) Y_seg[(size_t)t0 * m_seg_len + lm0] = __float2bfloat16(c0[nt]);
                if (t1 < T) Y_seg[(size_t)t1 * m_seg_len + lm0] = __float2bfloat16(c1[nt]);
            }
            if (gm1 < seg.m_end[si]) {
                if (t0 < T) Y_seg[(size_t)t0 * m_seg_len + lm1] = __float2bfloat16(c2[nt]);
                if (t1 < T) Y_seg[(size_t)t1 * m_seg_len + lm1] = __float2bfloat16(c3[nt]);
            }
        }
    } else {
        float* yp = Y_part + (size_t)sk * T * M;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int t0 = nt * 8 + tid_in_grp * 2;
            int t1 = t0 + 1;
            if (gm0 < M) {
                if (t0 < T) yp[(size_t)t0 * M + gm0] = c0[nt];
                if (t1 < T) yp[(size_t)t1 * M + gm0] = c1[nt];
            }
            if (gm1 < M) {
                if (t0 < T) yp[(size_t)t0 * M + gm1] = c2[nt];
                if (t1 < T) yp[(size_t)t1 * M + gm1] = c3[nt];
            }
        }
    }
}

__global__ void splitk_reduce_seg_kernel(
    const float* __restrict__ Y_part, SegDesc seg, int T, int M, int split_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * M;
    if (idx >= total) return;
    int t = idx / M;
    int m = idx - t * M;
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        s += Y_part[(size_t)k * total + idx];
    }
    int si = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < seg.n_seg && m >= seg.m_start[i]) si = i;
    }
    int m_seg_len = seg.m_end[si] - seg.m_start[si];
    seg.y[si][(size_t)t * m_seg_len + (m - seg.m_start[si])] = __float2bfloat16(s);
}

// Fast T_CAP=128 (N_TILES=16), K_TILE=128 prefill kernel: 4x fewer weight reads per prompt chunk!
__global__ void __launch_bounds__(128) nvfp4_prefill_t128_seg_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    SegDesc seg,
    const __half* __restrict__ X_f16,
    int M, int K, int T
) {
    constexpr int N_TILES = 16;
    constexpr int T_CAP = 128;
    __shared__ uint8_t sW[64][64];
    __shared__ uint8_t sS[64][8];
    __shared__ __half  sX[T_CAP][128];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_block = blockIdx.x * 64;
    int m_warp  = m_block + warp_id * 16;

    int si = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < seg.n_seg && m_block >= seg.m_start[i]) si = i;
    }
    float scale2 = seg.s2[si];

    float c0[N_TILES], c1[N_TILES], c2[N_TILES], c3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { c0[nt]=0; c1[nt]=0; c2[nt]=0; c3[nt]=0; }

    const int K_half = K >> 1;
    const int K_grp  = K >> 4;
    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;
    const int total_ktiles = (K + 127) >> 7;

    for (int kt = 0; kt < total_ktiles; ++kt) {
        int k0 = kt << 7;
        int k_rem = K - k0;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 128 + tid;
            int wr = idx >> 2;
            int wc = (idx & 3) << 4;
            int gm = m_block + wr;
            if (gm < M && (wc * 2) < k_rem) {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W + (size_t)gm * K_half + (k0 >> 1) + wc));
            } else {
                *reinterpret_cast<uint4*>(&sW[wr][wc]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            int gm = m_block + tid;
            if (gm < M && k_rem >= 128) {
                *reinterpret_cast<uint64_t*>(&sS[tid][0]) =
                    __ldg(reinterpret_cast<const uint64_t*>(S + (size_t)gm * K_grp + (k0 >> 4)));
            } else if (gm < M) {
                for (int g = 0; g < 8; ++g)
                    sS[tid][g] = (g * 16 < k_rem) ? reinterpret_cast<const uint8_t*>(S)[(size_t)gm * K_grp + (k0 >> 4) + g] : 0;
            }
        }
        for (int idx = tid; idx < 2048; idx += 128) {
            int tr = idx >> 4;
            int tc = (idx & 15) << 3;
            if (tr < T && tc < k_rem) {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) =
                    __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tr * K + k0 + tc));
            } else {
                *reinterpret_cast<uint4*>(&sX[tr][tc]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            __nv_fp8_e4m3 f8_0, f8_1;
            f8_0.__x = sS[row0][ks];
            f8_1.__x = sS[row1][ks];
            __half2 sg0 = __float2half2_rn(float(f8_0) * scale2);
            __half2 sg1 = __float2half2_rn(float(f8_1) * scale2);

            __half2 h0 = __hmul2(cvt_e2m1x2_to_f16x2(sW[row0][ks*8 + tid_in_grp]),     sg0);
            __half2 h1 = __hmul2(cvt_e2m1x2_to_f16x2(sW[row1][ks*8 + tid_in_grp]),     sg1);
            __half2 h2 = __hmul2(cvt_e2m1x2_to_f16x2(sW[row0][ks*8 + 4 + tid_in_grp]), sg0);
            __half2 h3 = __hmul2(cvt_e2m1x2_to_f16x2(sW[row1][ks*8 + 4 + tid_in_grp]), sg1);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h3);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int tok = nt * 8 + group_id;
                int k_off0 = ks * 16 + tid_in_grp * 2;
                int k_off1 = k_off0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][k_off1]);
                mma_m16n8k16_f16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int gm0 = m_warp + group_id;
    int gm1 = gm0 + 8;
    __nv_bfloat16* Y_seg = seg.y[si];
    int m_seg_len = seg.m_end[si] - seg.m_start[si];
    int lm0 = gm0 - seg.m_start[si];
    int lm1 = gm1 - seg.m_start[si];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int t0 = nt * 8 + tid_in_grp * 2;
        int t1 = t0 + 1;
        if (gm0 < seg.m_end[si]) {
            if (t0 < T) Y_seg[(size_t)t0 * m_seg_len + lm0] = __float2bfloat16(c0[nt]);
            if (t1 < T) Y_seg[(size_t)t1 * m_seg_len + lm0] = __float2bfloat16(c1[nt]);
        }
        if (gm1 < seg.m_end[si]) {
            if (t0 < T) Y_seg[(size_t)t0 * m_seg_len + lm1] = __float2bfloat16(c2[nt]);
            if (t1 < T) Y_seg[(size_t)t1 * m_seg_len + lm1] = __float2bfloat16(c3[nt]);
        }
    }
}

// L2-resident NVFP4 -> BF16 strip dequantization (16 elems/thread = 1 FP8 scale group)
__global__ void __launch_bounds__(256) dequant_nvfp4_tile_bf16_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    float scale2,
    __nv_bfloat16* __restrict__ out_bf16,
    int m_start, int m_chunk, int K
) {
    int k_grp = K >> 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_chunk * k_grp;
    if (idx >= total) return;
    int r = (int)(idx / k_grp);
    int g = (int)(idx - (size_t)r * k_grp);
    int gm = m_start + r;

    float sg = float(S[(size_t)gm * k_grp + g]) * scale2;
    uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t)gm * (K >> 1) + (size_t)g * 8);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    __nv_bfloat162 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(wb[i]), __NV_E2M1);
        float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        out[i] = __floats2bfloat162_rn(fv.x * sg, fv.y * sg);
    }
    __nv_bfloat16* dst = out_bf16 + (size_t)r * K + (size_t)g * 16;
    *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(&out[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&out[4]);
}

// L2-resident NVFP4 -> FP8 E4M3 strip dequantization (16 elems/thread = 1 FP8 scale group)
// Scales by (1/6) so |(fp4 / 6) * s1| <= 448.0 guaranteed (zero overflow/underflow); fold 6.0*scale2 into alpha!
__global__ void __launch_bounds__(256) dequant_nvfp4_tile_fp8_kernel(
    const uint8_t* __restrict__ W,
    const __nv_fp8_e4m3* __restrict__ S,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    int m_start, int m_chunk, int K
) {
    int k_grp = K >> 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_chunk * k_grp;
    if (idx >= total) return;
    int r = (int)(idx / k_grp);
    int g = (int)(idx - (size_t)r * k_grp);
    int gm = m_start + r;
    float sg = float(S[(size_t)gm * k_grp + g]) * (1.0f / 6.0f);
    uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t)gm * (K >> 1) + (size_t)g * 8);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    uint8_t out[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)wb[i], __NV_E2M1);
        float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        out[2 * i]     = __nv_fp8_e4m3(fv.x * sg).__x;
        out[2 * i + 1] = __nv_fp8_e4m3(fv.y * sg).__x;
    }
    *reinterpret_cast<uint4*>(out_fp8 + (size_t)r * K + (size_t)g * 16) = *reinterpret_cast<const uint4*>(out);
}

__global__ void absmax_reset_kernel(unsigned int* d_bits) { *d_bits = 0; }

__global__ void __launch_bounds__(256) absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, int N, unsigned int* __restrict__ d_max_bits
) {
    float mx = 0.0f;
    int n8 = N >> 3;
    const uint4* X4 = reinterpret_cast<const uint4*>(X);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 v = X4[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 8) {
        mx = sm[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFu, mx, off));
        if (threadIdx.x == 0) atomicMax(d_max_bits, __float_as_uint(mx));
    }
}

__global__ void finalize_x_scale_kernel(const unsigned int* d_max_bits, float* d_scale, float* d_inv_scale) {
    float mx = __uint_as_float(*d_max_bits);
    float sc = fmaxf(mx * (1.0f / 448.0f), 1e-12f);
    *d_scale = sc;
    *d_inv_scale = 1.0f / sc;
}

__global__ void __launch_bounds__(256) quant_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ X, __nv_fp8_e4m3* __restrict__ X8,
    const float* __restrict__ d_inv_scale, int N
) {
    float inv_sc = *d_inv_scale;
    int n8 = N >> 3;
    const uint4* X4 = reinterpret_cast<const uint4*>(X);
    uint64_t* Y8 = reinterpret_cast<uint64_t*>(X8);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 v = X4[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t out[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            out[2 * j]     = __nv_fp8_e4m3(f.x * inv_sc).__x;
            out[2 * j + 1] = __nv_fp8_e4m3(f.y * inv_sc).__x;
        }
        Y8[i] = *reinterpret_cast<const uint64_t*>(out);
    }
}

// Persistent static workspace (allocated once outside CUDA Graph capture)
static __half* g_x_f16 = nullptr;
static float*  g_splitk_part = nullptr;
static __nv_bfloat16* g_w_bf16 = nullptr;
static size_t g_w_bf16_cap = 0;
static cublasHandle_t g_cublas = nullptr;

// FP8 cuBLASLt prefill workspace
static cublasLtHandle_t g_cublas_lt = nullptr;
static void* g_lt_ws = nullptr;
static constexpr size_t G_LT_WS_BYTES = 32 * 1024 * 1024;
static __nv_fp8_e4m3* g_w_fp8 = nullptr;
static size_t g_w_fp8_cap = 0;
static __nv_fp8_e4m3* g_x_fp8 = nullptr;
static size_t g_x_fp8_cap = 0;
static unsigned int* g_absmax_bits = nullptr;
static float* g_x_scale_dev = nullptr;
static float* g_x_inv_scale_dev = nullptr;

struct LtAlgoEntry {
    bool valid;
    cublasLtMatmulAlgo_t algo;
};
static std::unordered_map<uint64_t, LtAlgoEntry> g_fp8_algo_cache;

static void ensure_gemm_workspace() {
    if (!g_x_f16) {
        cudaMalloc(&g_x_f16, (size_t)128 * 33280 * sizeof(__half));
        cudaMalloc(&g_splitk_part, (size_t)4 * 32 * 20480 * sizeof(float));
    }
}

static void ensure_prefill_cublas(size_t need_bf16_elems, size_t need_w8_elems, size_t need_x8_elems) {
    if (!g_cublas) {
        cublasCreate(&g_cublas);
        cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    }
    if (!g_cublas_lt) {
        cublasLtCreate(&g_cublas_lt);
        cudaMalloc(&g_lt_ws, G_LT_WS_BYTES);
        cudaMalloc(&g_absmax_bits, sizeof(unsigned int));
        cudaMalloc(&g_x_scale_dev, sizeof(float));
        cudaMalloc(&g_x_inv_scale_dev, sizeof(float));
    }
    if (need_bf16_elems > g_w_bf16_cap) {
        if (g_w_bf16) cudaFree(g_w_bf16);
        size_t alloc_elems = std::max(need_bf16_elems, (size_t)1024 * 33280);
        cudaMalloc(&g_w_bf16, alloc_elems * sizeof(__nv_bfloat16));
        g_w_bf16_cap = alloc_elems;
    }
    if (need_w8_elems > g_w_fp8_cap) {
        if (g_w_fp8) cudaFree(g_w_fp8);
        size_t alloc_elems = std::max(need_w8_elems, (size_t)1024 * 33280);
        cudaMalloc(&g_w_fp8, alloc_elems);
        g_w_fp8_cap = alloc_elems;
    }
    if (need_x8_elems > g_x_fp8_cap) {
        if (g_x_fp8) cudaFree(g_x_fp8);
        size_t alloc_elems = std::max(need_x8_elems, (size_t)1024 * 33280);
        cudaMalloc(&g_x_fp8, alloc_elems);
        g_x_fp8_cap = alloc_elems;
    }
}

static bool launch_fp8_lt_tile(
    const __nv_fp8_e4m3* dW8, const __nv_fp8_e4m3* dX8, __nv_bfloat16* dY,
    int mc, int T, int K, int ldc, float alpha, cudaStream_t stream
) {
    cublasLtMatmulDesc_t opDesc;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    void* pSB = g_x_scale_dev;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB));

    cublasLtMatrixLayout_t aL, bL, cL, dL;
    cublasLtMatrixLayoutCreate(&aL, CUDA_R_8F_E4M3, K, mc, K);
    cublasLtMatrixLayoutCreate(&bL, CUDA_R_8F_E4M3, K, T, K);
    cublasLtMatrixLayoutCreate(&cL, CUDA_R_16BF, mc, T, ldc);
    cublasLtMatrixLayoutCreate(&dL, CUDA_R_16BF, mc, T, ldc);

    uint64_t key = ((uint64_t)(uint16_t)mc << 48) | ((uint64_t)(uint16_t)T << 32) |
                   ((uint64_t)(uint16_t)K << 16)  | (uint64_t)(uint16_t)(ldc & 0xFFFF);
    auto it = g_fp8_algo_cache.find(key);
    LtAlgoEntry entry = { false, {} };
    if (it != g_fp8_algo_cache.end()) {
        entry = it->second;
    } else {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = G_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t res;
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_cublas_lt, opDesc, aL, bL, cL, dL, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            entry.valid = true;
            entry.algo = res.algo;
        }
        g_fp8_algo_cache[key] = entry;
    }

    bool ok = false;
    if (entry.valid) {
        float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            g_cublas_lt, opDesc, &alpha,
            dW8, aL, dX8, bL, &beta,
            dY, cL, dY, dL,
            &entry.algo, g_lt_ws, G_LT_WS_BYTES, stream
        );
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }

    cublasLtMatrixLayoutDestroy(aL);
    cublasLtMatrixLayoutDestroy(bL);
    cublasLtMatrixLayoutDestroy(cL);
    cublasLtMatrixLayoutDestroy(dL);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

static void launch_nvfp4_seg_internal(
    const uint8_t* W, const __nv_fp8_e4m3* S, const SegDesc& seg,
    const __nv_bfloat16* X, int M, int K, int T, cudaStream_t stream
) {
    static int s_fast_t1_gemv = -1;
    if (s_fast_t1_gemv < 0) {
        const char* e = getenv("FUEGO_MUSE_FAST_T1_GEMV");
        s_fast_t1_gemv = (e && e[0] == '1') ? 1 : 0;
    }
    if (T == 1 && s_fast_t1_gemv) {
        int blocks = (M + 7) / 8;
        nvfp4_w4a16_gemv_t1_seg_kernel<<<blocks, 256, 0, stream>>>(W, S, seg, X, M, K);
        return;
    }
    // Fast native Blackwell FP4xFP4 cuBLASLt (297 TFLOPS/Spark) for ALL single- and multi-segment T >= 33,
    // quantizing X once across QKV+Gate (n_seg=4) and Gate+Up (n_seg=2)!
    if (T >= 33) {
        static int s_nvfp4_seg_lt = -1;
        if (s_nvfp4_seg_lt < 0) {
            const char* e = getenv("FUEGO_MUSE_NVFP4_SEG_LT");
            s_nvfp4_seg_lt = (e && e[0] == '0') ? 0 : 1;
        }
        if ((K & 63) == 0) {
            if (seg.n_seg == 1 && (M & 15) == 0) {
                if (fuego_cublaslt_nvfp4_gemm(W, S, seg.s2[0], X, seg.y[0], M, K, T, 0, stream)) {
                    return;
                }
            } else if (s_nvfp4_seg_lt && seg.n_seg >= 2 && seg.n_seg <= 4) {
                void* y_ptrs[4] = { seg.y[0], seg.y[1], seg.y[2], seg.y[3] };
                if (fuego_cublaslt_nvfp4_seg_gemm(W, S, seg.n_seg, seg.m_start, seg.m_end, seg.s2, y_ptrs, X, K, T, stream)) {
                    return;
                }
            }
        }
        int m_tile = (K > 10000) ? 512 : 1024;
        ensure_prefill_cublas((size_t)m_tile * (size_t)K, (size_t)m_tile * (size_t)K, (size_t)T * (size_t)K);
        bool can_fp8 = ((T & 15) == 0) && ((K & 15) == 0);
        if (can_fp8) {
            int n_x = T * K;
            absmax_reset_kernel<<<1, 1, 0, stream>>>(g_absmax_bits);
            absmax_bf16_kernel<<<128, 256, 0, stream>>>(X, n_x, g_absmax_bits);
            finalize_x_scale_kernel<<<1, 1, 0, stream>>>(g_absmax_bits, g_x_scale_dev, g_x_inv_scale_dev);
            quant_bf16_to_fp8_kernel<<<256, 256, 0, stream>>>(X, g_x_fp8, g_x_inv_scale_dev, n_x);
        }
        cublasSetStream(g_cublas, stream);
        float alpha_bf16 = 1.0f, beta = 0.0f;
        for (int si = 0; si < seg.n_seg; ++si) {
            int m0 = seg.m_start[si];
            int m_seg_len = seg.m_end[si] - m0;
            float s2 = seg.s2[si];
            __nv_bfloat16* Y_seg = seg.y[si];
            for (int lm = 0; lm < m_seg_len; lm += m_tile) {
                int mc = min(m_tile, m_seg_len - lm);
                size_t total_g = (size_t)mc * (size_t)(K >> 4);
                int blocks = (int)((total_g + 255) / 256);
                if (can_fp8 && ((mc & 15) == 0) && ((m_seg_len & 15) == 0)) {
                    dequant_nvfp4_tile_fp8_kernel<<<blocks, 256, 0, stream>>>(
                        W, S, g_w_fp8, m0 + lm, mc, K
                    );
                    if (launch_fp8_lt_tile(g_w_fp8, g_x_fp8, Y_seg + lm, mc, T, K, m_seg_len, 6.0f * s2, stream)) {
                        continue;
                    }
                }
                dequant_nvfp4_tile_bf16_kernel<<<blocks, 256, 0, stream>>>(
                    W, S, s2, g_w_bf16, m0 + lm, mc, K
                );
                cublasGemmEx(
                    g_cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    mc, T, K,
                    &alpha_bf16,
                    g_w_bf16, CUDA_R_16BF, K,
                    X, CUDA_R_16BF, K,
                    &beta,
                    Y_seg + lm, CUDA_R_16BF, m_seg_len,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
        }
        return;
    }
    ensure_gemm_workspace();
    if (T > 32) {
        int t_off = 0;
        while (t_off < T) {
            int tc = min(128, T - t_off);
            SegDesc sub = seg;
            for (int i = 0; i < sub.n_seg; ++i) {
                sub.y[i] += (size_t)t_off * (sub.m_end[i] - sub.m_start[i]);
            }
            const __nv_bfloat16* x_chunk = X + (size_t)t_off * K;
            int n_x = tc * K;
            bf16_to_f16_pre_kernel<<<(n_x / 8 + 255) / 256 + 1, 256, 0, stream>>>(x_chunk, g_x_f16, n_x);
            nvfp4_prefill_t128_seg_kernel<<<(M + 63) / 64, 128, 0, stream>>>(W, S, sub, g_x_f16, M, K, tc);
            t_off += tc;
        }
        return;
    }
    int t_off = 0;
    while (t_off < T) {
        int tc = min(32, T - t_off);
        SegDesc sub = seg;
        for (int i = 0; i < sub.n_seg; ++i) {
            sub.y[i] += (size_t)t_off * (sub.m_end[i] - sub.m_start[i]);
        }
        const __nv_bfloat16* x_chunk = X + (size_t)t_off * K;

        int sk = 1;
        if (tc <= 16 && M <= 9000 && K >= 2048) sk = 4;
        else if (tc <= 16 && M <= 20480 && K >= 4096) sk = 2;
        int total_ktiles = (K + 255) >> 8;
        if (sk > total_ktiles) sk = 1;

        dim3 grid((M + 63) / 64, sk);
        if (tc <= 8) {
            nvfp4_splitk_bf16x_seg_kernel<1><<<grid, 128, 0, stream>>>(W, S, sub, x_chunk, g_splitk_part, M, K, tc, sk);
        } else if (tc <= 16) {
            nvfp4_splitk_bf16x_seg_kernel<2><<<grid, 128, 0, stream>>>(W, S, sub, x_chunk, g_splitk_part, M, K, tc, sk);
        } else {
            nvfp4_splitk_bf16x_seg_kernel<4><<<grid, 128, 0, stream>>>(W, S, sub, x_chunk, g_splitk_part, M, K, tc, sk);
        }
        if (sk > 1) {
            int total = tc * M;
            splitk_reduce_seg_kernel<<<(total + 255) / 256, 256, 0, stream>>>(g_splitk_part, sub, tc, M, sk);
        }
        t_off += tc;
    }
}

extern "C" void spark_launch_nvfp4_gemm(
    const uint8_t* W, const void* S, float scale2,
    const void* X, void* Y, int M, int K, int T, cudaStream_t stream
) {
    SegDesc seg = {};
    seg.n_seg = 1;
    seg.m_start[0] = 0;
    seg.m_end[0] = M;
    seg.s2[0] = scale2;
    seg.y[0] = reinterpret_cast<__nv_bfloat16*>(Y);
    launch_nvfp4_seg_internal(W, reinterpret_cast<const __nv_fp8_e4m3*>(S), seg,
                              reinterpret_cast<const __nv_bfloat16*>(X), M, K, T, stream);
}

extern "C" void spark_launch_nvfp4_fused2_gemm(
    const uint8_t* W, const void* S,
    int m0, float s2_0, void* y0,
    int m1, float s2_1, void* y1,
    const void* X, int K, int T, cudaStream_t stream
) {
    SegDesc seg = {};
    seg.n_seg = 2;
    seg.m_start[0] = 0;  seg.m_end[0] = m0;      seg.s2[0] = s2_0; seg.y[0] = reinterpret_cast<__nv_bfloat16*>(y0);
    seg.m_start[1] = m0; seg.m_end[1] = m0 + m1; seg.s2[1] = s2_1; seg.y[1] = reinterpret_cast<__nv_bfloat16*>(y1);
    launch_nvfp4_seg_internal(W, reinterpret_cast<const __nv_fp8_e4m3*>(S), seg,
                              reinterpret_cast<const __nv_bfloat16*>(X), m0 + m1, K, T, stream);
}

extern "C" void spark_launch_nvfp4_fused3_gemm(
    const uint8_t* W, const void* S,
    int m0, float s2_0, void* y0,
    int m1, float s2_1, void* y1,
    int m2, float s2_2, void* y2,
    const void* X, int K, int T, cudaStream_t stream
) {
    SegDesc seg = {};
    seg.n_seg = 3;
    seg.m_start[0] = 0;       seg.m_end[0] = m0;           seg.s2[0] = s2_0; seg.y[0] = reinterpret_cast<__nv_bfloat16*>(y0);
    seg.m_start[1] = m0;      seg.m_end[1] = m0 + m1;      seg.s2[1] = s2_1; seg.y[1] = reinterpret_cast<__nv_bfloat16*>(y1);
    seg.m_start[2] = m0 + m1; seg.m_end[2] = m0 + m1 + m2; seg.s2[2] = s2_2; seg.y[2] = reinterpret_cast<__nv_bfloat16*>(y2);
    launch_nvfp4_seg_internal(W, reinterpret_cast<const __nv_fp8_e4m3*>(S), seg,
                              reinterpret_cast<const __nv_bfloat16*>(X), m0 + m1 + m2, K, T, stream);
}

extern "C" void spark_launch_nvfp4_fused4_gemm(
    const uint8_t* W, const void* S,
    int m0, float s2_0, void* y0,
    int m1, float s2_1, void* y1,
    int m2, float s2_2, void* y2,
    int m3, float s2_3, void* y3,
    const void* X, int K, int T, cudaStream_t stream
) {
    SegDesc seg = {};
    seg.n_seg = 4;
    seg.m_start[0] = 0;            seg.m_end[0] = m0;                seg.s2[0] = s2_0; seg.y[0] = reinterpret_cast<__nv_bfloat16*>(y0);
    seg.m_start[1] = m0;           seg.m_end[1] = m0 + m1;           seg.s2[1] = s2_1; seg.y[1] = reinterpret_cast<__nv_bfloat16*>(y1);
    seg.m_start[2] = m0 + m1;      seg.m_end[2] = m0 + m1 + m2;      seg.s2[2] = s2_2; seg.y[2] = reinterpret_cast<__nv_bfloat16*>(y2);
    seg.m_start[3] = m0 + m1 + m2; seg.m_end[3] = m0 + m1 + m2 + m3; seg.s2[3] = s2_3; seg.y[3] = reinterpret_cast<__nv_bfloat16*>(y3);
    launch_nvfp4_seg_internal(W, reinterpret_cast<const __nv_fp8_e4m3*>(S), seg,
                              reinterpret_cast<const __nv_bfloat16*>(X), m0 + m1 + m2 + m3, K, T, stream);
}

extern "C" int spark_nvfp4_self_test_and_bench(
    int M, int K, float* out_max_rel_err,
    float* out_ms_t1, float* out_ms_t8, float* out_ms_t16, float* out_gbs_t1
) {
    int n_groups = K / 16;
    size_t w_bytes = (size_t)M * (K / 2);
    size_t s_bytes = (size_t)M * n_groups;
    std::vector<uint8_t> hW(w_bytes);
    std::vector<__nv_fp8_e4m3> hS(s_bytes);
    std::vector<__nv_bfloat16> hX(32 * K);
    float lut[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};

    uint32_t rng = 1234567u;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (size_t i = 0; i < w_bytes; ++i) hW[i] = (uint8_t)(nxt() >> 24);
    for (size_t i = 0; i < s_bytes; ++i) {
        float sv = 0.05f + 0.15f * ((nxt() & 0xFF) / 255.0f);
        hS[i] = __nv_fp8_e4m3(sv);
    }
    for (size_t i = 0; i < hX.size(); ++i) {
        float xv = ((int)(nxt() & 0xFF) - 128) / 128.0f;
        hX[i] = __float2bfloat16(xv);
    }
    float scale2 = 0.25f;

    size_t one_copy = w_bytes + s_bytes;
    int n_copies = std::max(3, (int)(550000000ULL / one_copy) + 1);
    std::vector<uint8_t*> dW(n_copies);
    std::vector<__nv_fp8_e4m3*> dS(n_copies);
    for (int c = 0; c < n_copies; ++c) {
        if (cudaMalloc(&dW[c], w_bytes) != cudaSuccess) return -1;
        if (cudaMalloc(&dS[c], s_bytes) != cudaSuccess) return -2;
        cudaMemcpy(dW[c], hW.data(), w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dS[c], hS.data(), s_bytes, cudaMemcpyHostToDevice);
    }
    __nv_bfloat16 *dX = nullptr, *dY = nullptr;
    cudaMalloc(&dX, 32 * K * sizeof(__nv_bfloat16));
    cudaMalloc(&dY, 32 * M * sizeof(__nv_bfloat16));
    cudaMemcpy(dX, hX.data(), 32 * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    spark_launch_nvfp4_gemm(dW[0], dS[0], scale2, dX, dY, M, K, 16, 0);
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) return -3;

    std::vector<__nv_bfloat16> hY(16 * M);
    cudaMemcpy(hY.data(), dY, 16 * M * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    float max_rel = 0.0f;
    for (int t = 0; t < 16; t += 3) {
        for (int m = 0; m < std::min(M, 96); ++m) {
            double ref = 0.0, mag = 0.0;
            for (int g = 0; g < n_groups; ++g) {
                float sg = float(hS[(size_t)m * n_groups + g]) * scale2;
                for (int i = 0; i < 8; ++i) {
                    uint8_t b = hW[(size_t)m * (K/2) + g*8 + i];
                    float w0 = lut[b & 0xF] * sg;
                    float w1 = lut[(b >> 4) & 0xF] * sg;
                    float x0 = __bfloat162float(hX[t * K + g*16 + 2*i]);
                    float x1 = __bfloat162float(hX[t * K + g*16 + 2*i + 1]);
                    ref += (double)w0 * x0 + (double)w1 * x1;
                    mag += std::abs((double)w0 * x0) + std::abs((double)w1 * x1);
                }
            }
            float got = __bfloat162float(hY[t * M + m]);
            float rel = (float)(std::abs(got - ref) / (mag + 1e-6));
            if (rel > max_rel) max_rel = rel;
        }
    }
    *out_max_rel_err = max_rel;

    auto time_k = [&](int T_run) {
        for (int i = 0; i < 10; ++i) spark_launch_nvfp4_gemm(dW[i % n_copies], dS[i % n_copies], scale2, dX, dY, M, K, T_run, 0);
        cudaDeviceSynchronize();
        std::vector<float> ms_list;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        for (int i = 0; i < 40; ++i) {
            cudaEventRecord(ev0);
            spark_launch_nvfp4_gemm(dW[i % n_copies], dS[i % n_copies], scale2, dX, dY, M, K, T_run, 0);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            ms_list.push_back(ms);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        std::sort(ms_list.begin(), ms_list.end());
        return ms_list[ms_list.size() / 2];
    };

    *out_ms_t1  = time_k(1);
    *out_ms_t8  = time_k(8);
    *out_ms_t16 = time_k(16);
    *out_gbs_t1 = (float)((double)one_copy / ((*out_ms_t1) * 1e-3) / 1e9);

    for (int c = 0; c < n_copies; ++c) { cudaFree(dW[c]); cudaFree(dS[c]); }
    cudaFree(dX); cudaFree(dY);
    return 0;
}
