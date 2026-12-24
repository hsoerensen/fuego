// Shared Blackwell sm_121a cuBLASLt Tensor Core GEMM module (DRY across DS1214, Muse, and future models).
// Provides:
//   1. fuego_cublaslt_bf16_gemm  : Native BF16xBF16 -> FP32/BF16 Tensor Cores (~100 TFLOPS/Spark)
//   2. fuego_cublaslt_mxfp8_gemm : Native FP8xFP8 (VEC32_UE8M0) Tensor Cores (~177 TFLOPS/Spark)
//   3. fuego_cublaslt_mxfp4_gemm : Native FP4xFP4 (MXFP4 UE8M0 -> VEC16_UE4M3 exact shift, ~297 TFLOPS/Spark)
//   4. fuego_cublaslt_nvfp4_gemm : Native FP4xFP4 (NVFP4 VEC16_UE4M3, ~297 TFLOPS/Spark, used by Muse)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <unordered_map>

// Blackwell 128x4 swizzled block-scale layout index for logical (row r, k-block kb)
__device__ __forceinline__ size_t fuego_sf_swizzle_idx(int r, int kb, int kb_tiles) {
    int r_tile = r >> 7;
    int r_in   = r & 127;
    int r_sub  = r_in & 31;
    int r_grp  = r_in >> 5;
    int k_tile = kb >> 2;
    int k_in   = kb & 3;
    return (((size_t)r_tile * kb_tiles + k_tile) << 9) + (r_sub << 4) + (r_grp << 2) + k_in;
}

// Convert MXFP4 UE8M0 power-of-2 scale byte `u` shifted by +6 (2^6 = 64x) into exact E4M3 byte!
// Covers u in [112, 129] (2^-15 .. 2^2) bit-exact (DS1214 MXFP4 weights are in [119, 123]).
__device__ __forceinline__ uint8_t ue8m0_shift6_to_e4m3(uint8_t u) {
    if (u == 0) return 0u;
    int s = (int)u + 6;
    if (s >= 121) {
        int e = s - 120; // 1..15 (E4M3 normal exponent, mantissa=0)
        if (e > 15) return 0x7Eu; // clamp to max finite 448.0
        return (uint8_t)(e << 3);
    }
    if (s == 120) return 0x04u; // 2^-7
    if (s == 119) return 0x02u; // 2^-8
    if (s == 118) return 0x01u; // 2^-9
    return 0u;
}

// Fast E2M1 FP4 scalar quantizer (nearest grid point in {0, 0.5, 1, 1.5, 2, 3, 4, 6})
__device__ __forceinline__ uint8_t quant_f32_to_e2m1(float v) {
    uint8_t sgn = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sgn | mag;
}

// 1. Expand DS1214 [M/32, K/32] block-32x32 UE8M0 scales into 128x4 swizzled [M_pad, K/32_pad]
__global__ void __launch_bounds__(256) fuego_expand_32x32_ue8m0_swizz_kernel(
    const uint8_t* __restrict__ S_blk, // [M/32, K/32]
    uint8_t* __restrict__ S_swizz,     // [M_pad * kb_pad]
    int M, int kb_cnt, int m_pad, int kb_tiles
) {
    int kb_pad = kb_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb_pad);
    int kb = (int)(idx - (size_t)r * kb_pad);
    uint8_t val = 0u;
    if (r < M && kb < kb_cnt) {
        val = __ldg(&S_blk[(size_t)(r >> 5) * kb_cnt + kb]);
    }
    S_swizz[fuego_sf_swizzle_idx(r, kb, kb_tiles)] = val;
}

// 2. Quantize X [T, K] BF16 -> X_fp8 [T_pad, K] E4M3 + 128x4 swizzled [T_pad, K/32_pad] UE8M0
//    One warp per (row t, 32-element k-block kb). Zero-pads t >= T.
__global__ void __launch_bounds__(256) fuego_quant_bf16_to_mxfp8_swizz_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_fp8_e4m3* __restrict__ X_fp8,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int kb_tiles
) {
    int kb_cnt = K >> 5;
    int kb_pad = kb_tiles * 4;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = T_pad * kb_pad;
    if (warp_global >= total_warps) return;
    int t = warp_global / kb_pad;
    int kb = warp_global - t * kb_pad;

    if (t >= T || kb >= kb_cnt) {
        if (lane == 0) S_swizz[fuego_sf_swizzle_idx(t, kb, kb_tiles)] = 0u;
        if (t < T_pad && kb < kb_cnt) {
            X_fp8[(size_t)t * K + (kb << 5) + lane] = __nv_fp8_e4m3(0.0f);
        }
        return;
    }

    int k = (kb << 5) + lane;
    float v = __bfloat162float(__ldg(&X[(size_t)t * K + k]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    uint8_t ue8 = 0u;
    float inv_sc = 0.0f;
    if (mx > 0.0f) {
        float sc_raw = mx * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sc_raw);
        // Round up to next power-of-2 (ceil_log2) matching DeepSeek-V4.1 MXFP8 UE8M0
        int exp_u = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
        if (exp_u < 1) exp_u = 1;
        if (exp_u > 254) exp_u = 254;
        ue8 = (uint8_t)exp_u;
        uint32_t inv_bits = (uint32_t)(254 - exp_u) << 23;
        inv_sc = __uint_as_float(inv_bits);
    }
    X_fp8[(size_t)t * K + k] = __nv_fp8_e4m3(v * inv_sc);
    if (lane == 0) {
        S_swizz[fuego_sf_swizzle_idx(t, kb, kb_tiles)] = ue8;
    }
}

// 3. Expand MXFP4 [M, K/32] UE8M0 scales -> 128x4 swizzled [M_pad, K/16_pad] E4M3 (shifted by +6 -> alpha *= 1/64)
__global__ void __launch_bounds__(256) fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel(
    const uint8_t* __restrict__ S_ue8, // [M, K/32]
    uint8_t* __restrict__ S_swizz,     // [M_pad * kb16_pad]
    int M, int kb16_cnt, int m_pad, int kb16_tiles
) {
    int kb16_pad = kb16_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb16_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb16_pad);
    int kb16 = (int)(idx - (size_t)r * kb16_pad);
    uint8_t val = 0u;
    if (r < M && kb16 < kb16_cnt) {
        int kb32 = kb16 >> 1;
        val = ue8m0_shift6_to_e4m3(__ldg(&S_ue8[(size_t)r * (kb16_cnt >> 1) + kb32]));
    }
    S_swizz[fuego_sf_swizzle_idx(r, kb16, kb16_tiles)] = val;
}

// 4. Swizzle NVFP4 [M, K/16] E4M3 scales -> 128x4 swizzled [M_pad, K/16_pad] E4M3 (for Muse DRY!)
__global__ void __launch_bounds__(256) fuego_swizzle_nvfp4_e4m3_kernel(
    const uint8_t* __restrict__ S_e4m3, // [M, K/16]
    uint8_t* __restrict__ S_swizz,      // [M_pad * kb16_pad]
    int M, int kb16_cnt, int m_pad, int kb16_tiles
) {
    int kb16_pad = kb16_tiles * 4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m_pad * kb16_pad;
    if (idx >= total) return;
    int r = (int)(idx / kb16_pad);
    int kb16 = (int)(idx - (size_t)r * kb16_pad);
    uint8_t val = (r < M && kb16 < kb16_cnt) ? __ldg(&S_e4m3[(size_t)r * kb16_cnt + kb16]) : 0u;
    S_swizz[fuego_sf_swizzle_idx(r, kb16, kb16_tiles)] = val;
}

// 5. Quantize X [T, K] BF16 -> X_fp4 [T_pad, K/2] E2M1 + 128x4 swizzled [T_pad, K/16_pad] E4M3
//    Applies x_shift = 4.0f (absorbed into cublasLt alpha *= 0.25f) so small activations stay in normal E4M3.
//    16 threads (half-warp) per 16-element block!
__global__ void __launch_bounds__(256) fuego_quant_bf16_to_nvfp4_swizz_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ S_swizz,
    int T, int T_pad, int K, int kb16_tiles
) {
    int kb16_cnt = K >> 4;
    int kb16_pad = kb16_tiles * 4;
    int hw_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int hlane = threadIdx.x & 15;
    int total_hw = T_pad * kb16_pad;
    if (hw_global >= total_hw) return;
    int t = hw_global / kb16_pad;
    int kb16 = hw_global - t * kb16_pad;

    if (t >= T || kb16 >= kb16_cnt) {
        if (hlane == 0) S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = 0u;
        if (t < T_pad && kb16 < kb16_cnt && hlane < 8) {
            X_fp4[(size_t)t * (K >> 1) + (kb16 << 3) + hlane] = 0u;
        }
        return;
    }

    int k = (kb16 << 4) + hlane;
    float v = __bfloat162float(__ldg(&X[(size_t)t * K + k]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    // Scale = (mx / 6.0f) * 4.0f stored in E4M3 (caller divides alpha by 4.0f)
    __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(mx * (4.0f / 6.0f), 448.0f));
    float sc_val = float(sc_fp8) * 0.25f;
    float inv_sc = (sc_val > 1e-12f) ? (1.0f / sc_val) : 0.0f;
    uint8_t q = quant_f32_to_e2m1(v * inv_sc);
    uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    if ((hlane & 1) == 0) {
        uint8_t packed = (uint8_t)((q & 0xFu) | ((q_hi & 0xFu) << 4));
        X_fp4[(size_t)t * (K >> 1) + (kb16 << 3) + (hlane >> 1)] = packed;
    }
    if (hlane == 0) {
        S_swizz[fuego_sf_swizzle_idx(t, kb16, kb16_tiles)] = sc_fp8.__x;
    }
}

// Helper: copy [T, M] BF16 out of [T_pad, M] BF16 (only when T % 16 != 0)
__global__ void __launch_bounds__(256) fuego_copy_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total, int accum
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (accum) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    } else {
        dst[idx] = src[idx];
    }
}

// Helper: gather rows of X [T, K] by token index -> X_e [cnt, K]
__global__ void __launch_bounds__(256) fuego_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int cnt, int K
) {
    int r = blockIdx.y;
    if (r >= cnt) return;
    int t = tok_ids[r];
    int n8 = K >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(X + (size_t)t * K);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * K);
    for (int vi = blockIdx.x * blockDim.x + threadIdx.x; vi < n8; vi += gridDim.x * blockDim.x) {
        dst[vi] = __ldg(&src[vi]);
    }
}

// Helper: fused clamped SwiGLU * route_w on [cnt, inter] BF16
__global__ void __launch_bounds__(256) fuego_moe_prefill_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int cnt, int inter, float swiglu_limit
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = cnt * inter;
    if (idx >= total) return;
    int r = idx / inter;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    float act = (g / (1.0f + expf(-g))) * u * weights[r];
    out[idx] = __float2bfloat16(act);
}

// Helper: scatter-add expert output [cnt, hidden] into FP32 accumulator [T, hidden]
__global__ void __launch_bounds__(256) fuego_scatter_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ dst_f32,
    int cnt, int hidden
) {
    int r = blockIdx.y;
    if (r >= cnt) return;
    int t = tok_ids[r];
    const __nv_bfloat16* s_row = src + (size_t)r * hidden;
    float* d_row = dst_f32 + (size_t)t * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        d_row[i] += __bfloat162float(s_row[i]);
    }
}

__global__ void __launch_bounds__(256) fuego_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total
) {
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx4 << 2;
    if (base + 3 < total) {
        float4 v = __ldg(reinterpret_cast<const float4*>(src + base));
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&p0);
        u.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(dst + base) = u;
    } else {
        for (int i = base; i < total && i < base + 4; ++i) dst[i] = __float2bfloat16(src[i]);
    }
}

// ---- Persistent cuBLASLt state & scratch buffers ----
static cublasLtHandle_t g_fuego_lt = nullptr;
static void* g_fuego_lt_ws = nullptr;
static constexpr size_t FUEGO_LT_WS_BYTES = 32 * 1024 * 1024;

static uint8_t* g_sa_swizz = nullptr;
static size_t   g_sa_swizz_cap = 0;
static uint8_t* g_sb_swizz = nullptr;
static size_t   g_sb_swizz_cap = 0;
static uint8_t* g_xb_quant = nullptr;
static size_t   g_xb_quant_cap = 0;
static __nv_bfloat16* g_c_pad = nullptr;
static size_t   g_c_pad_cap = 0;

struct FuegoLtAlgo {
    bool ok;
    cublasLtMatmulAlgo_t algo;
};
static std::unordered_map<uint64_t, FuegoLtAlgo> g_algo_cache;

static void ensure_lt() {
    if (!g_fuego_lt) {
        cublasLtCreate(&g_fuego_lt);
        cudaMalloc(&g_fuego_lt_ws, FUEGO_LT_WS_BYTES);
    }
}

static uint8_t* ensure_buf_u8(uint8_t*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) cudaFree(ptr);
        cap = need < (1u << 20) ? (1u << 20) : (need + (need >> 2));
        cudaMalloc(&ptr, cap);
    }
    return ptr;
}

static __nv_bfloat16* ensure_c_pad(size_t elems) {
    if (elems > g_c_pad_cap) {
        if (g_c_pad) cudaFree(g_c_pad);
        g_c_pad_cap = elems + (elems >> 2);
        cudaMalloc(&g_c_pad, g_c_pad_cap * sizeof(__nv_bfloat16));
    }
    return g_c_pad;
}

static uint64_t algo_key(int mode, int M, int N, int K, int out_ty) {
    return ((uint64_t)mode << 56) ^ ((uint64_t)out_ty << 48) ^ ((uint64_t)M << 32) ^ ((uint64_t)N << 16) ^ (uint64_t)K;
}

extern "C" {

// 1. Native BF16xBF16 -> FP32/BF16 Tensor Core GEMM (returns 1 if executed, 0 if unsupported)
int fuego_cublaslt_bf16_gemm(
    const void* W, const void* X, float* Y_f32, void* Y_bf16,
    int M, int K, int T, float scale, cudaStream_t stream
) {
    ensure_lt();
    cublasLtMatmulDesc_t desc;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, K, T, K);

    int ok_all = 1;
    float alpha = scale, beta = 0.0f;
    auto run_out = [&](cudaDataType_t out_ty, void* out_ptr) -> int {
        cublasLtMatrixLayoutCreate(&lC, out_ty, M, T, M);
        uint64_t key = algo_key(1, M, T, K, (int)out_ty);
        auto it = g_algo_cache.find(key);
        FuegoLtAlgo ent{};
        if (it != g_algo_cache.end()) {
            ent = it->second;
        } else {
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsb = FUEGO_LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
            cublasLtMatmulHeuristicResult_t res;
            int ret = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
            cublasLtMatmulPreferenceDestroy(pref);
            ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
            if (ent.ok) ent.algo = res.algo;
            g_algo_cache[key] = ent;
        }
        int ran = 0;
        if (ent.ok) {
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W, lA, X, lB, &beta,
                out_ptr, lC, out_ptr, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        }
        cublasLtMatrixLayoutDestroy(lC);
        return ran;
    };

    if (Y_f32)  ok_all &= run_out(CUDA_R_32F, Y_f32);
    if (Y_bf16) ok_all &= run_out(CUDA_R_16BF, Y_bf16);

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatmulDescDestroy(desc);
    return ok_all;
}

// 2. Native Blackwell MXFP8 (CUDA_R_8F_E4M3 + VEC32_UE8M0) Tensor Core GEMM for DS1214 32x32 block-scaled FP8!
int fuego_cublaslt_mxfp8_gemm(
    const void* W_fp8, const uint8_t* S_blk32x32, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if ((M & 15) != 0 || (K & 31) != 0 || T < 16) return 0;
    ensure_lt();

    int T_pad = (T + 15) & ~15;
    int m_pad = (M + 127) & ~127;
    int t_spad = (T_pad + 127) & ~127;
    int kb_cnt = K >> 5;
    int kb_tiles = (kb_cnt + 3) >> 2;
    int kb_pad = kb_tiles * 4;

    uint8_t* dSA = ensure_buf_u8(g_sa_swizz, g_sa_swizz_cap, (size_t)m_pad * kb_pad);
    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb_pad);
    __nv_fp8_e4m3* dXB = reinterpret_cast<__nv_fp8_e4m3*>(
        ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * K)
    );

    size_t sa_tot = (size_t)m_pad * kb_pad;
    fuego_expand_32x32_ue8m0_swizz_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
        S_blk32x32, dSA, M, kb_cnt, m_pad, kb_tiles
    );
    int xb_warps = T_pad * kb_pad;
    fuego_quant_bf16_to_mxfp8_swizz_kernel<<<(xb_warps + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb_tiles
    );

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);

    uint64_t key = algo_key(2, M, T_pad, K, (int)CUDA_R_16BF);
    auto it = g_algo_cache.find(key);
    FuegoLtAlgo ent{};
    if (it != g_algo_cache.end()) {
        ent = it->second;
    } else {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res;
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
    }

    int ran = 0;
    if (ent.ok) {
        float alpha = 1.0f;
        if (T_pad == T) {
            float beta = accum ? 1.0f : 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp8, lA, dXB, lB, &beta,
                Y_bf16, lC, Y_bf16, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        } else {
            __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
            float beta = 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp8, lA, dXB, lB, &beta,
                c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            if (ran) {
                int tot = T * M;
                fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    c_tmp, reinterpret_cast<__nv_bfloat16*>(Y_bf16), tot, accum
                );
            }
        }
    }

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return ran;
}

// 3. Native Blackwell FP4xFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3, 297 TFLOPS/Spark)
//    is_mxfp4=1: S is [M, K/32] UE8M0 (exact +6 shift -> alpha = 1/256)
//    is_mxfp4=0: S is [M, K/16] E4M3  (NVFP4 with scale2 -> alpha = scale2 / 4)
static int fuego_cublaslt_fp4_common(
    const uint8_t* W_fp4, const uint8_t* S_in, float scale2, int is_mxfp4,
    const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if ((M & 15) != 0 || (K & 63) != 0 || T < 8) return 0;
    ensure_lt();

    int T_pad = (T + 15) & ~15;
    int m_pad = (M + 127) & ~127;
    int t_spad = (T_pad + 127) & ~127;
    int kb16_cnt = K >> 4;
    int kb16_tiles = (kb16_cnt + 3) >> 2;
    int kb16_pad = kb16_tiles * 4;

    uint8_t* dSA = ensure_buf_u8(g_sa_swizz, g_sa_swizz_cap, (size_t)m_pad * kb16_pad);
    uint8_t* dSB = ensure_buf_u8(g_sb_swizz, g_sb_swizz_cap, (size_t)t_spad * kb16_pad);
    uint8_t* dXB = ensure_buf_u8(g_xb_quant, g_xb_quant_cap, (size_t)T_pad * (K >> 1));

    size_t sa_tot = (size_t)m_pad * kb16_pad;
    if (is_mxfp4) {
        fuego_expand_mxfp4_ue8m0_to_e4m3_swizz_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
            S_in, dSA, M, kb16_cnt, m_pad, kb16_tiles
        );
    } else {
        fuego_swizzle_nvfp4_e4m3_kernel<<<(int)((sa_tot + 255) / 256), 256, 0, stream>>>(
            S_in, dSA, M, kb16_cnt, m_pad, kb16_tiles
        );
    }
    int xb_hw = T_pad * kb16_pad;
    fuego_quant_bf16_to_nvfp4_swizz_kernel<<<(xb_hw + 15) / 16, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXB, dSB, T, T_pad, K, kb16_tiles
    );

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, T_pad, K);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, M, T_pad, M);

    uint64_t key = algo_key(3, M, T_pad, K, (int)CUDA_R_16BF);
    auto it = g_algo_cache.find(key);
    FuegoLtAlgo ent{};
    if (it != g_algo_cache.end()) {
        ent = it->second;
    } else {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t wsb = FUEGO_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
        cublasLtMatmulHeuristicResult_t res;
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_fuego_lt, desc, lA, lB, lC, lC, pref, 1, &res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        ent.ok = (st == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (ent.ok) ent.algo = res.algo;
        g_algo_cache[key] = ent;
    }

    int ran = 0;
    if (ent.ok) {
        float alpha = is_mxfp4 ? (1.0f / 256.0f) : (scale2 * 0.25f);
        if (T_pad == T) {
            float beta = accum ? 1.0f : 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp4, lA, dXB, lB, &beta,
                Y_bf16, lC, Y_bf16, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
        } else {
            __nv_bfloat16* c_tmp = ensure_c_pad((size_t)T_pad * M);
            float beta = 0.0f;
            cublasStatus_t r = cublasLtMatmul(
                g_fuego_lt, desc, &alpha, W_fp4, lA, dXB, lB, &beta,
                c_tmp, lC, c_tmp, lC, &ent.algo, g_fuego_lt_ws, FUEGO_LT_WS_BYTES, stream
            );
            ran = (r == CUBLAS_STATUS_SUCCESS) ? 1 : 0;
            if (ran) {
                int tot = T * M;
                fuego_copy_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    c_tmp, reinterpret_cast<__nv_bfloat16*>(Y_bf16), tot, accum
                );
            }
        }
    }

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return ran;
}

int fuego_cublaslt_mxfp4_gemm(
    const uint8_t* W_fp4, const uint8_t* S_ue8m0, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    return fuego_cublaslt_fp4_common(W_fp4, S_ue8m0, 1.0f, 1, X_bf16, Y_bf16, M, K, T, accum, stream);
}

int fuego_cublaslt_nvfp4_gemm(
    const uint8_t* W_fp4, const void* S_e4m3, float scale2, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    return fuego_cublaslt_fp4_common(
        W_fp4, reinterpret_cast<const uint8_t*>(S_e4m3), scale2, 0, X_bf16, Y_bf16, M, K, T, accum, stream
    );
}

} // extern "C"

// 4. Single-Launch GPU-Parallel Tensor Core (mma.m16n8k16) Grouped MXFP4 MoE Prefill (T >= 32)!
// Replaces 256 sequential cublasLt calls with 6 parallel GPU launches across all 48 SMs (ZERO CPU sync!).
__device__ __forceinline__ void fuego_mma_m16n8k16_f16(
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

__device__ __forceinline__ float fuego_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 0.0f;
    uint32_t bits = ((uint32_t)u) << 23;
    return *reinterpret_cast<const float*>(&bits);
}

__device__ __forceinline__ uint32_t fuego_fp4x2_scaled_f16x2_u32(uint8_t byte_val, __half2 sc2) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&hr), sc2);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// GPU-only expert counting + prefix sum + scatter for arbitrary T (up to E=512 experts, 1 CTA, ~4 us, ZERO CPU sync!)
__global__ void __launch_bounds__(256) fuego_moe_prefill_group_kernel(
    const int32_t* __restrict__ topk_ids, // [n_tk]
    int n_tk, int n_experts,
    int32_t* __restrict__ offsets,        // [n_experts + 1]
    int32_t* __restrict__ grouped_tk_ids  // [n_tk]
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[513];
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_tk; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            s_off[e] = acc;
            offsets[e] = acc;
            acc += s_cnt[e];
            s_cnt[e] = s_off[e]; // reuse as write cursor
        }
        s_off[n_experts] = acc;
        offsets[n_experts] = acc;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_tk; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < n_experts) {
            int pos = atomicAdd(&s_cnt[e], 1);
            grouped_tk_ids[pos] = i;
        }
    }
}

// Native Blackwell sm_121a hardware Tensor Core MMA: MXFP4 (e2m1) x MXFP8 (e4m3) with hardware UE8M0 block-32 scaling!
// Verified 0.0000000 exact bit-for-bit parity on GB10 sm_121a!
__device__ __forceinline__ uint32_t fuego_unpack_fp4x4_shift2(uint16_t raw2) {
    return ((uint32_t)(raw2 & 0x000Fu) << 2)
         | ((uint32_t)(raw2 & 0x00F0u) << 6)
         | ((uint32_t)(raw2 & 0x0F00u) << 10)
         | ((uint32_t)(raw2 & 0xF000u) << 14);
}

__device__ __forceinline__ void fuego_mma_m16n8k32_mxf4_fp8(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB)
    );
}

// Fast 1-warp-per-32-elems BF16 -> MXFP8 (E4M3 + UE8M0 1x32) quantizer for MoE prefill & verify (~3 us!)
__global__ void __launch_bounds__(128) fuego_quant_bf16_to_mxfp8_row_kernel(
    const __nv_bfloat16* __restrict__ X, // [rows, K] BF16
    uint8_t* __restrict__ X_fp8,         // [rows, K] E4M3
    uint8_t* __restrict__ X_s,           // [rows, K/32] UE8M0
    int rows, int K
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int k_blk = K >> 5;
    int total_blks = rows * k_blk;
    if (warp_global >= total_blks) return;
    int r = warp_global / k_blk;
    int kb = warp_global - r * k_blk;
    int k = (kb << 5) + lane;
    float v = __bfloat162float(__ldg(&X[(size_t)r * K + k]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u;
    float inv_sc = 0.0f;
    if (mx > 0.0f) {
        float sc_raw = mx * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sc_raw);
        int exp_u = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
        if (exp_u < 1) exp_u = 1;
        if (exp_u > 254) exp_u = 254;
        ue8 = (uint8_t)exp_u;
        uint32_t inv_bits = (uint32_t)(254 - exp_u) << 23;
        inv_sc = __uint_as_float(inv_bits);
    }
    __nv_fp8_e4m3 q(v * inv_sc);
    X_fp8[(size_t)r * K + k] = q.__x;
    if (lane == 0) X_s[(size_t)r * k_blk + kb] = ue8;
}

// Fused Native Blackwell sm_121a MXFP4xMXFP8 Tensor Core W1 + W3 + Clamped SwiGLU * route_w -> BF16 mid!
// ZERO FP4->FP16 dequantization, ZERO quad-shuffles, 1.4 KB SMEM (100% occupancy), hardware UE8M0 scaling!
__global__ void __launch_bounds__(128) fuego_moe_prefill_tc_mxfp4_gu_swiglu_kernel(
    const uint8_t* __restrict__ W1_all,  // [E, inter, K/2] MXFP4
    const uint8_t* __restrict__ S1_all,  // [E, inter, K/32] UE8M0
    const uint8_t* __restrict__ W3_all,  // [E, inter, K/2] MXFP4
    const uint8_t* __restrict__ S3_all,  // [E, inter, K/32] UE8M0
    const uint8_t* __restrict__ X_fp8,   // [T, K] E4M3
    const uint8_t* __restrict__ X_s,     // [T, K/32] UE8M0
    const float* __restrict__ weights,   // [n_tk] F32
    const int32_t* __restrict__ offsets, // [E + 1]
    const int32_t* __restrict__ g_tki,   // [n_tk]
    __nv_bfloat16* __restrict__ Mid_bf16,// [n_tk, inter] BF16
    int top_k, int M, int K, float swiglu_limit
) {
    int e = blockIdx.y;
    int g0 = offsets[e];
    int g1 = offsets[e + 1];
    if (g1 <= g0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_base = blockIdx.x * 64 + warp * 16;
    if (m_base >= M) return;

    int gm0 = m_base + group_id;
    int gm1 = gm0 + 8;
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)M * (K >> 1);
    size_t s_exp_stride = (size_t)M * k_blk;
    const uint8_t* w1_0 = (gm0 < M) ? (W1_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w1_1 = (gm1 < M) ? (W1_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s1_0 = (gm0 < M) ? (S1_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s1_1 = (gm1 < M) ? (S1_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;
    const uint8_t* w3_0 = (gm0 < M) ? (W3_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w3_1 = (gm1 < M) ? (W3_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s3_0 = (gm0 < M) ? (S3_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s3_1 = (gm1 < M) ? (S3_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;

    __shared__ int32_t s_tk[32];
    __shared__ int32_t s_row[32];
    __shared__ float   s_wt[32];
    __shared__ uint8_t sX[32][40];  // 32 tokens x 32 FP8 bytes (stride 40: 8B aligned + zero bank conflicts)
    __shared__ uint8_t sXS[32];

    for (int gb = g0; gb < g1; gb += 32) {
        int n_cur = g1 - gb;
        if (n_cur > 32) n_cur = 32;
        if (threadIdx.x < 32) {
            if (threadIdx.x < n_cur) {
                int tk = g_tki[gb + threadIdx.x];
                s_tk[threadIdx.x] = tk;
                s_row[threadIdx.x] = tk / top_k;
                s_wt[threadIdx.x] = weights[tk];
            } else {
                s_tk[threadIdx.x] = -1;
                s_row[threadIdx.x] = -1;
                s_wt[threadIdx.x] = 0.0f;
            }
        }
        __syncthreads();

        float g0_c[4] = {0,0,0,0}, g1_c[4] = {0,0,0,0}, g2_c[4] = {0,0,0,0}, g3_c[4] = {0,0,0,0};
        float u0_c[4] = {0,0,0,0}, u1_c[4] = {0,0,0,0}, u2_c[4] = {0,0,0,0}, u3_c[4] = {0,0,0,0};
        int n_nt = (n_cur + 7) >> 3;

        for (int kb = 0; kb < k_blk; ++kb) {
            int tr = threadIdx.x >> 2;
            int kc = (threadIdx.x & 3) << 3;
            if (tr < (n_nt << 3)) {
                int r_idx = s_row[tr];
                if (r_idx >= 0) {
                    *reinterpret_cast<uint2*>(&sX[tr][kc]) = __ldg(reinterpret_cast<const uint2*>(X_fp8 + (size_t)r_idx * K + (kb << 5) + kc));
                    if (kc == 0) sXS[tr] = __ldg(&X_s[(size_t)r_idx * k_blk + kb]);
                } else {
                    *reinterpret_cast<uint2*>(&sX[tr][kc]) = make_uint2(0, 0);
                    if (kc == 0) sXS[tr] = 0u;
                }
            }
            __syncthreads();

            int bo = (kb << 4) + (tid_in_grp << 1);
            {
                uint32_t a0 = w1_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_0 + bo))) : 0u;
                uint32_t a1 = w1_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_1 + bo))) : 0u;
                uint32_t a2 = w1_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_0 + bo + 8))) : 0u;
                uint32_t a3 = w1_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_1 + bo + 8))) : 0u;
                uint32_t sA = (tid_in_grp == 0) ? (s1_0 ? (uint32_t)__ldg(&s1_0[kb]) : 0u)
                            : ((tid_in_grp == 1) ? (s1_1 ? (uint32_t)__ldg(&s1_1[kb]) : 0u) : 0u);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = (nt << 3) + group_id;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                        uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                        fuego_mma_m16n8k32_mxf4_fp8(g0_c[nt], g1_c[nt], g2_c[nt], g3_c[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                }
            }
            {
                uint32_t a0 = w3_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_0 + bo))) : 0u;
                uint32_t a1 = w3_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_1 + bo))) : 0u;
                uint32_t a2 = w3_0 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_0 + bo + 8))) : 0u;
                uint32_t a3 = w3_1 ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w3_1 + bo + 8))) : 0u;
                uint32_t sA = (tid_in_grp == 0) ? (s3_0 ? (uint32_t)__ldg(&s3_0[kb]) : 0u)
                            : ((tid_in_grp == 1) ? (s3_1 ? (uint32_t)__ldg(&s3_1[kb]) : 0u) : 0u);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt < n_nt) {
                        int tok = (nt << 3) + group_id;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                        uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                        fuego_mma_m16n8k32_mxf4_fp8(u0_c[nt], u1_c[nt], u2_c[nt], u3_c[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                    }
                }
            }
            __syncthreads();
        }

        auto swiglu_bf = [&](float gv, float uv, float wt) -> __nv_bfloat16 {
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            return __float2bfloat16((gv / (1.0f + expf(-gv))) * uv * wt);
        };
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = (nt << 3) + (tid_in_grp << 1);
                int t1 = t0 + 1;
                if (t0 < n_cur) {
                    int tk = s_tk[t0]; float wt = s_wt[t0];
                    if (gm0 < M) Mid_bf16[(size_t)tk * M + gm0] = swiglu_bf(g0_c[nt], u0_c[nt], wt);
                    if (gm1 < M) Mid_bf16[(size_t)tk * M + gm1] = swiglu_bf(g2_c[nt], u2_c[nt], wt);
                }
                if (t1 < n_cur) {
                    int tk = s_tk[t1]; float wt = s_wt[t1];
                    if (gm0 < M) Mid_bf16[(size_t)tk * M + gm0] = swiglu_bf(g1_c[nt], u1_c[nt], wt);
                    if (gm1 < M) Mid_bf16[(size_t)tk * M + gm1] = swiglu_bf(g3_c[nt], u3_c[nt], wt);
                }
            }
        }
        __syncthreads();
    }
}

// Wide 8-warp (128 output rows x 32 tokens/tile) Native Blackwell sm_121a MXFP4xMXFP8 Tensor Core W2!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxfp4_w2_kernel(
    const uint8_t* __restrict__ W2_all,  // [E, hidden, inter/2] MXFP4
    const uint8_t* __restrict__ S2_all,  // [E, hidden, inter/32] UE8M0
    const uint8_t* __restrict__ Mid_fp8, // [n_tk, inter] E4M3
    const uint8_t* __restrict__ Mid_s,   // [n_tk, inter/32] UE8M0
    const int32_t* __restrict__ offsets, // [E + 1]
    const int32_t* __restrict__ g_tki,   // [n_tk]
    float* __restrict__ Out_f32,         // [T, hidden] F32
    int top_k, int M, int K
) {
    int e = blockIdx.y;
    int g0 = offsets[e];
    int g1 = offsets[e + 1];
    if (g1 <= g0) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m_base = blockIdx.x * 128 + warp * 16;
    if (m_base >= M) return;

    int gm0 = m_base + group_id;
    int gm1 = gm0 + 8;
    int k_blk = K >> 5;
    size_t w_exp_stride = (size_t)M * (K >> 1);
    size_t s_exp_stride = (size_t)M * k_blk;
    const uint8_t* w0_ptr = (gm0 < M) ? (W2_all + (size_t)e * w_exp_stride + (size_t)gm0 * (K >> 1)) : nullptr;
    const uint8_t* w1_ptr = (gm1 < M) ? (W2_all + (size_t)e * w_exp_stride + (size_t)gm1 * (K >> 1)) : nullptr;
    const uint8_t* s0_ptr = (gm0 < M) ? (S2_all + (size_t)e * s_exp_stride + (size_t)gm0 * k_blk) : nullptr;
    const uint8_t* s1_ptr = (gm1 < M) ? (S2_all + (size_t)e * s_exp_stride + (size_t)gm1 * k_blk) : nullptr;

    __shared__ int32_t s_tk[32];
    __shared__ uint8_t sX[32][40];
    __shared__ uint8_t sXS[32];

    for (int gb = g0; gb < g1; gb += 32) {
        int n_cur = g1 - gb;
        if (n_cur > 32) n_cur = 32;
        if (threadIdx.x < 32) {
            s_tk[threadIdx.x] = (threadIdx.x < n_cur) ? g_tki[gb + threadIdx.x] : -1;
        }
        __syncthreads();

        float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};
        int n_nt = (n_cur + 7) >> 3;

        for (int kb = 0; kb < k_blk; ++kb) {
            if (threadIdx.x < 128) {
                int tr = threadIdx.x >> 2;
                int kc = (threadIdx.x & 3) << 3;
                if (tr < (n_nt << 3)) {
                    int tk = s_tk[tr];
                    if (tk >= 0) {
                        *reinterpret_cast<uint2*>(&sX[tr][kc]) = __ldg(reinterpret_cast<const uint2*>(Mid_fp8 + (size_t)tk * K + (kb << 5) + kc));
                        if (kc == 0) sXS[tr] = __ldg(&Mid_s[(size_t)tk * k_blk + kb]);
                    } else {
                        *reinterpret_cast<uint2*>(&sX[tr][kc]) = make_uint2(0, 0);
                        if (kc == 0) sXS[tr] = 0u;
                    }
                }
            }
            __syncthreads();

            int bo = (kb << 4) + (tid_in_grp << 1);
            uint32_t a0 = w0_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w0_ptr + bo))) : 0u;
            uint32_t a1 = w1_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_ptr + bo))) : 0u;
            uint32_t a2 = w0_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w0_ptr + bo + 8))) : 0u;
            uint32_t a3 = w1_ptr ? fuego_unpack_fp4x4_shift2(__ldg(reinterpret_cast<const uint16_t*>(w1_ptr + bo + 8))) : 0u;
            uint32_t sA = (tid_in_grp == 0) ? (s0_ptr ? (uint32_t)__ldg(&s0_ptr[kb]) : 0u)
                        : ((tid_in_grp == 1) ? (s1_ptr ? (uint32_t)__ldg(&s1_ptr[kb]) : 0u) : 0u);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt < n_nt) {
                    int tok = (nt << 3) + group_id;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][tid_in_grp << 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][16 + (tid_in_grp << 2)]);
                    uint32_t sB = (tid_in_grp == 0) ? (uint32_t)sXS[tok] : 0u;
                    fuego_mma_m16n8k32_mxf4_fp8(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt < n_nt) {
                int t0 = (nt << 3) + (tid_in_grp << 1);
                int t1 = t0 + 1;
                if (t0 < n_cur) {
                    int tok_out = s_tk[t0] / top_k;
                    if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm0], c0[nt]);
                    if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm1], c2[nt]);
                }
                if (t1 < n_cur) {
                    int tok_out = s_tk[t1] / top_k;
                    if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm0], c1[nt]);
                    if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok_out * M + gm1], c3[nt]);
                }
            }
        }
        __syncthreads();
    }
}

static uint8_t*       g_moe_xfp8 = nullptr;
static size_t         g_moe_xfp8_cap = 0;
static uint8_t*       g_moe_xs = nullptr;
static size_t         g_moe_xs_cap = 0;
static __nv_bfloat16* g_moe_mid_bf16 = nullptr;
static size_t         g_moe_mid_cap = 0;
static uint8_t*       g_moe_mfp8 = nullptr;
static size_t         g_moe_mfp8_cap = 0;
static uint8_t*       g_moe_ms = nullptr;
static size_t         g_moe_ms_cap = 0;
static float*         g_moe_out_f32 = nullptr;
static size_t         g_moe_out_f32_cap = 0;
static int32_t*       g_moe_offs = nullptr;
static int32_t*       g_moe_tki  = nullptr;
static size_t         g_moe_tki_cap = 0;

// Native Blackwell sm_121a 297 TFLOPS m16n8k64.kind::mxf4.scale_vec::2X MMA (ZERO bit-unpacking, 0.0000000 exact!)
__device__ __forceinline__ void fuego_mma_m16n8k64_mxf4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB)
    );
}

// Fast 1-warp-per-32-elems BF16 -> MXFP4 (E2M1 + UE8M0 1x32) quantizer for 297 TFLOPS m16n8k64 prefill!
__global__ void __launch_bounds__(128) fuego_quant_bf16_to_mxf4_row_kernel(
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ X4, uint8_t* __restrict__ XS, int rows, int K
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int kb_cnt = K >> 5;
    if (wg >= rows * kb_cnt) return;
    int r = wg / kb_cnt, kb = wg - r * kb_cnt;
    float v = __bfloat162float(__ldg(&X[(size_t)r * K + (kb << 5) + lane]));
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int e = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) e += 1;
        e = max(1, min(254, e));
        ue8 = (uint8_t)e;
        inv_sc = __uint_as_float((uint32_t)(254 - e) << 23);
    }
    uint8_t q = quant_f32_to_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    if ((lane & 1) == 0) X4[(size_t)r * (K >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(q | ((qh & 0xFu) << 4));
    if (lane == 0) XS[(size_t)r * kb_cnt + kb] = ue8;
}

// Fused Clamped SwiGLU * route_w + direct MXFP4 (E2M1 + UE8M0 1x32) quantization (zero Mid_bf16 round-trip!)
__global__ void __launch_bounds__(128) fuego_moe_swiglu_to_mxf4_kernel(
    const __nv_bfloat16* __restrict__ Gate, const __nv_bfloat16* __restrict__ Up,
    const float* __restrict__ wts,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int n_tk, int inter, float swiglu_limit
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int kb_cnt = inter >> 5;
    if (wg >= n_tk * kb_cnt) return;
    int tk = wg / kb_cnt, kb = wg - tk * kb_cnt;
    size_t idx = (size_t)tk * inter + (kb << 5) + lane;
    float g = __bfloat162float(__ldg(&Gate[idx]));
    float u = __bfloat162float(__ldg(&Up[idx]));
    if (swiglu_limit > 0.0f) {
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        g = fminf(g, swiglu_limit);
    }
    float v = (g / (1.0f + expf(-g))) * u * __ldg(&wts[tk]);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    uint8_t ue8 = 0u; float inv_sc = 0.0f;
    if (mx > 0.0f) {
        uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
        int e = (int)((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) e += 1;
        e = max(1, min(254, e));
        ue8 = (uint8_t)e;
        inv_sc = __uint_as_float((uint32_t)(254 - e) << 23);
    }
    uint8_t q = quant_f32_to_e2m1(v * inv_sc);
    uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
    if ((lane & 1) == 0) M4[(size_t)tk * (inter >> 1) + (kb << 4) + (lane >> 1)] = (uint8_t)(q | ((qh & 0xFu) << 4));
    if (lane == 0) MS[(size_t)tk * kb_cnt + kb] = ue8;
}

// 100% 128-Byte LPDDR5X Cacheline-Aligned K=256 (4 x k64!) Native m16n8k64.kind::mxf4 MoE Prefill (64M x 128N)!
// 4 M-warps (64 rows) x 2 N-warps (128 tokens per sweep!) -> 99% of experts at 4K-5K read weights ONCE instead of twice!
template<int MODE>
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_k64_kernel(
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    __nv_bfloat16* __restrict__ Out1, __nv_bfloat16* __restrict__ Out3,
    float* __restrict__ Out_f32,
    int top_k, int M, int K, int m_tiles
) {
    int e = blockIdx.y;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g1 <= g0) return;

    int bx = blockIdx.x;
    bool is_w3 = (MODE == 0) && (bx >= m_tiles);
    if (is_w3) bx -= m_tiles;
    const uint8_t* W = is_w3 ? W3 : W1;
    const uint8_t* S = is_w3 ? S3 : S1;
    __nv_bfloat16* OutB = is_w3 ? Out3 : Out1;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int wm = warp & 3;            // 0..3 (4 M-warps = 64 rows)
    int wn = warp >> 2;           // 0..1 (2 N-warps = 128 tokens)
    int m_blk = bx * 64;
    int m_base = m_blk + wm * 16;
    int gm0 = m_base + g, gm1 = gm0 + 8;
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t ws = (size_t)M * halfK, ss = (size_t)M * kb32;
    const uint8_t* We = W + (size_t)e * ws;
    const uint8_t* Se = S + (size_t)e * ss;

    int r_sub = tid >> 3;         // 0..31
    int c16   = (tid & 7) << 4;   // 0, 16, ..., 112 (128 contiguous bytes = 1 full LPDDR5X cacheline!)

    __shared__ int32_t s_tk[128];
    __shared__ int32_t s_row[128];
    __shared__ uint8_t sW[64][128];  // 8 KB (4 k64 steps!)
    __shared__ uint16_t sWS[64][4];  // 512 B
    __shared__ uint8_t sX[128][128]; // 16 KB (128 tokens x 4 k64 steps!)
    __shared__ uint16_t sXS[128][4]; // 1 KB

    for (int gb = g0; gb < g1; gb += 128) {
        int n_cur = g1 - gb;
        if (n_cur > 128) n_cur = 128;
        if (tid < 128) {
            if (tid < n_cur) {
                int tk = gtki[gb + tid];
                s_tk[tid] = tk;
                s_row[tid] = (MODE == 0) ? (tk / top_k) : tk;
            } else {
                s_tk[tid] = -1;
                s_row[tid] = -1;
            }
        }
        __syncthreads();

        float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
        int wn_tok0 = wn * 64;
        int wn_rem = n_cur - wn_tok0;
        int n_nt = (wn_rem > 0) ? ((wn_rem > 64 ? 64 : wn_rem) + 7) >> 3 : 0;

        for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
            int rem = kb64 - k64_0;
            if (rem > 4) rem = 4;
            int byte_off = (k64_0 << 5) + c16;
            bool in_k = (c16 < (rem << 5));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub;
                int gr = m_blk + lr;
                if (gr < M && in_k) {
                    *reinterpret_cast<uint4*>(&sW[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(We + (size_t)gr * halfK + byte_off));
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(Se + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
                }
            }
            int n_load = ((n_cur + 7) >> 3) << 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int tr = p * 32 + r_sub;
                if (tr < n_load) {
                    int r = s_row[tr];
                    if (r >= 0 && in_k) {
                        *reinterpret_cast<uint4*>(&sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)r * halfK + byte_off));
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)r * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                        if ((tid & 7) < 4) sXS[tr][tid & 7] = 0u;
                    }
                }
            }
            __syncthreads();

            int lr0 = wm * 16 + g, lr1 = lr0 + 8;
            if (m_base < M && n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = wn_tok0 + (nt << 3) + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (m_base < M && n_nt > 0) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_nt) {
                    int t0 = wn_tok0 + (nt << 3) + (ti << 1), t1 = t0 + 1;
                    if (MODE == 0) {
                        if (t0 < n_cur) { int tk = s_tk[t0]; if (gm0 < M) OutB[(size_t)tk * M + gm0] = __float2bfloat16(c0[nt]); if (gm1 < M) OutB[(size_t)tk * M + gm1] = __float2bfloat16(c2[nt]); }
                        if (t1 < n_cur) { int tk = s_tk[t1]; if (gm0 < M) OutB[(size_t)tk * M + gm0] = __float2bfloat16(c1[nt]); if (gm1 < M) OutB[(size_t)tk * M + gm1] = __float2bfloat16(c3[nt]); }
                    } else {
                        if (t0 < n_cur) { int tok = s_tk[t0] / top_k; if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm0], c0[nt]); if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm1], c2[nt]); }
                        if (t1 < n_cur) { int tok = s_tk[t1] / top_k; if (gm0 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm0], c1[nt]); if (gm1 < M) atomicAdd(&Out_f32[(size_t)tok * M + gm1], c3[nt]); }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Cache-streaming (evict-first) 128-bit weight load: keeps X4 (10.5 MB) and M4 (7.1 MB) pinned in GB10 24 MB L2!
__device__ __forceinline__ uint4 fuego_ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void fuego_red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
    uint32_t v = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(addr), "r"(v) : "memory");
}

// Fast 128-Token Single-Sweep Persistent-M4 Multi-Tile W2 Prefill Kernel!
// Launches dim3(384, 8): sweeps all 384 experts on one 5.2 MB Out_bf16 slice at a time so
// M4 (7.1 MB) + Out_bf16_slice (5.2 MB) BOTH stay 100% pinned in GB10's 24 MB L2 cache,
// and uses native Blackwell red.global.add.noftz.bf16x2 (zero Out_f32, zero f32_to_bf16)!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_w2_fast_kernel(
    const uint8_t* __restrict__ W2, const uint8_t* __restrict__ S2,
    const uint8_t* __restrict__ M4, const uint8_t* __restrict__ MS,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    __nv_bfloat16* __restrict__ Out_bf16, int top_k, int M, int K, int m_tiles_per_cta, int n_sweeps
) {
    int e = blockIdx.x / n_sweeps;
    int sw = blockIdx.x - e * n_sweeps;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g0 + sw * 128 >= g1) return;
    bool hot_e = (g1 - g0) > 128;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, ti = lane & 3;
    int wm = wid >> 1;      // 0..3 -> 16 rows/warp (64 rows/inner tile)
    int wn = wid & 1;       // 0..1 -> interleaved 64 tokens/warp (8 x n8 tiles = 128 tokens/CTA!)
    int kb64 = K >> 6, kb32 = K >> 5, halfK = K >> 1;
    size_t ws = (size_t)M * halfK, ss = (size_t)M * kb32;
    const uint8_t* We = W2 + (size_t)e * ws;
    const uint8_t* Se = S2 + (size_t)e * ss;

    int m_chunk_start = blockIdx.y * (m_tiles_per_cta * 64);
    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t  s_tok[128];
    __shared__ uint8_t  sX[128][288];  // exact K=576 (halfK=288): 36 KB PINNED across all 10 M-tiles!
    __shared__ uint16_t sXS[128][9];   // 2.25 KB
    __shared__ uint8_t  sW[64][128];   // 8 KB
    __shared__ uint16_t sWS[64][4];    // 512 B

    for (int gb = g0 + sw * 128; gb < g1; gb += n_sweeps * 128) {
        int n_cur = min(128, g1 - gb);
        if (tid < 128) s_tok[tid] = (tid < n_cur) ? (gtki[gb + tid] / top_k) : -1;
        __syncthreads();
        int u4_per_row = halfK >> 4;
        int total_u4 = n_cur * u4_per_row;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int tr = idx / u4_per_row;
            int u4 = idx - tr * u4_per_row;
            int tk = gtki[gb + tr];
            *reinterpret_cast<uint4*>(&sX[tr][u4 << 4]) = __ldg(reinterpret_cast<const uint4*>(M4 + (size_t)tk * halfK) + u4);
        }
        int total_sc = n_cur * kb64;
        for (int idx = tid; idx < total_sc; idx += 256) {
            int tr = idx / kb64;
            int sub = idx - tr * kb64;
            int tk = gtki[gb + tr];
            sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(MS + (size_t)tk * kb32 + (sub << 1)));
        }
        __syncthreads();

        int n_tiles_tot = (n_cur + 7) >> 3;
        int n_nt = (n_tiles_tot - wn + 1) >> 1; // interleaved wn: BOTH wn=0 and wn=1 busy for any n_cur >= 16!
        if (n_nt < 0) n_nt = 0;

        for (int mt = 0; mt < m_tiles_per_cta; ++mt) {
            int m_blk = m_chunk_start + mt * 64;
            if (m_blk >= M) break;
            int m_base = m_blk + wm * 16;

            float c0[8]={0}, c1[8]={0}, c2[8]={0}, c3[8]={0};
            for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
                int rem = min(4, kb64 - k64_0);
                int byte_off = (k64_0 << 5) + c16;
                bool in_k = (c16 < (rem << 5));
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int lr = p * 32 + r_sub, gr = m_blk + lr;
                    if (gr < M && in_k) {
                        const void* wp = We + (size_t)gr * halfK + byte_off;
                        *reinterpret_cast<uint4*>(&sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(Se + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0,0,0,0);
                        if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
                    }
                }
                __syncthreads();
                int lr0 = wm * 16 + g, lr1 = lr0 + 8;
                if (m_base < M && n_nt > 0) {
                    #pragma unroll 1
                    for (int sub = 0; sub < rem; ++sub) {
                        int so = sub << 5;
                        int xo = (k64_0 + sub) << 5;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + (ti << 2)]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + (ti << 2)]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[lr0][so + 16 + (ti << 2)]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[lr1][so + 16 + (ti << 2)]);
                        uint32_t sA = (ti == 0) ? (uint32_t)sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sWS[lr1][sub] : 0u);
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            if (nt < n_nt) {
                                int tok = ((nt << 1) + wn) * 8 + g;
                                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + (ti << 2)]);
                                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[tok][xo + 16 + (ti << 2)]);
                                uint32_t sB = (ti == 0) ? (uint32_t)sXS[tok][k64_0 + sub] : 0u;
                                fuego_mma_m16n8k64_mxf4(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            // Coalesced 64-col SMEM epilogue reusing sW[64][128] (8 KB = 32 x 64 floats!) -> 16x fewer L2 atomic sectors!
            float* sOut = reinterpret_cast<float*>(&sW[0][0]); // [32][64] floats
            int lm0 = wm * 16 + g, lm1 = lm0 + 8;
            for (int c_blk = 0; c_blk < n_cur; c_blk += 32) {
                int c_cur = min(32, n_cur - c_blk);
                int nt_base = c_blk >> 4; // 32 tokens = 2 nt steps per wn!
                if (m_base < M) {
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        int nt = nt_base + d;
                        if (nt < n_nt) {
                            int lt0 = (d * 2 + wn) * 8 + (ti << 1);
                            int lt1 = lt0 + 1;
                            if (lt0 < c_cur) {
                                sOut[lt0 * 64 + lm0] = c0[nt];
                                sOut[lt0 * 64 + lm1] = c2[nt];
                            }
                            if (lt1 < c_cur) {
                                sOut[lt1 * 64 + lm0] = c1[nt];
                                sOut[lt1 * 64 + lm1] = c3[nt];
                            }
                        }
                    }
                }
                __syncthreads();
                // 32 coalesced bf16x2 (128B cacheline!) hardware red.global.add.noftz.bf16x2 per token,
                // 8 tokens concurrently across 256 threads!
                int col2 = tid & 31;       // 0..31 -> 64 bf16 cols
                int gm = m_blk + (col2 << 1);
                int t_sub = tid >> 5;      // 0..7 (8 tokens concurrently!)
                if (gm + 1 < M) {
                    for (int lt = t_sub; lt < c_cur; lt += 8) {
                        int tok = s_tok[c_blk + lt];
                        __nv_bfloat162 pair = __floats2bfloat162_rn(
                            sOut[lt * 64 + (col2 << 1)],
                            sOut[lt * 64 + (col2 << 1) + 1]
                        );
                        fuego_red_add_bf16x2(
                            reinterpret_cast<__nv_bfloat162*>(Out_bf16 + (size_t)tok * M + gm),
                            pair
                        );
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Fused 128-Token Single-Sweep W1 + W3 + Clamped SwiGLU * route_w -> M4 (MXFP4 + UE8M0) Prefill Kernel!
// 128-token sweep reads W1+W3 ONCE for 99.5% of experts at 4K prefill, uses ld.global.cs to keep X4 hot in L2,
// halves X4 loads (reused by both W1 and W3), and eliminates Out1/Out3 (113 MB/layer) + swiglu_to_mxf4 kernel!
__global__ void __launch_bounds__(256) fuego_moe_prefill_tc_mxf4_gu_fast_kernel(
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    const uint8_t* __restrict__ X4, const uint8_t* __restrict__ XS,
    const float* __restrict__ wts,
    const int32_t* __restrict__ offs, const int32_t* __restrict__ gtki,
    uint8_t* __restrict__ M4, uint8_t* __restrict__ MS,
    int top_k, int inter, int hidden, float swiglu_limit, int n_sweeps
) {
    int e = blockIdx.x / n_sweeps;
    int sw = blockIdx.x - e * n_sweeps;
    int g0 = offs[e], g1 = offs[e + 1];
    if (g0 + sw * 128 >= g1) return;
    bool hot_e = (g1 - g0) > 128;

    int m_base = blockIdx.y * 64;
    if (m_base >= inter) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = wid >> 1;      // 0..3 -> 16 rows/warp (64 rows/CTA = exact 2 MXFP4 scale blocks!)
    int wn = wid & 1;       // 0..1 -> 64 tokens/warp (8 x n8 tiles = 128 tokens/sweep!)
    int g = lane >> 2, ti = lane & 3;
    int kb64 = hidden >> 6, kb32 = hidden >> 5, halfK = hidden >> 1;
    int halfM = inter >> 1, kbM = inter >> 5;

    size_t ws = (size_t)inter * halfK, ss = (size_t)inter * kb32;
    const uint8_t* W1e = W1 + (size_t)e * ws;
    const uint8_t* S1e = S1 + (size_t)e * ss;
    const uint8_t* W3e = W3 + (size_t)e * ws;
    const uint8_t* S3e = S3 + (size_t)e * ss;

    int r_sub = tid >> 3, c16 = (tid & 7) << 4;

    __shared__ int32_t s_tk[128];
    __shared__ float   s_wt[128];
    // Union: 25.5 KB K-tile staging (sX[128][128] + sW[64][128]) vs 16 KB epilogue buffer (half-sweep 64 tokens at a time)
    __shared__ union {
        struct {
            uint8_t  sW[64][128];   // 8 KB
            uint16_t sWS[64][4];    // 512 B
            uint8_t  sX[128][128];  // 16 KB (128 tokens!)
            uint16_t sXS[128][4];   // 1 KB
        } k;
        float out[64][64];          // 16 KB [tok_in_half 0..63][local_m 0..63]
    } sm;

    for (int gb = g0 + sw * 128; gb < g1; gb += n_sweeps * 128) {
        int n_cur = min(128, g1 - gb);
        if (tid < 128) {
            if (tid < n_cur) {
                int tk = gtki[gb + tid];
                s_tk[tid] = tk;
                s_wt[tid] = __ldg(&wts[tk]);
            } else {
                s_tk[tid] = -1;
                s_wt[tid] = 0.0f;
            }
        }
        __syncthreads();

        int n_tiles_tot = (n_cur + 7) >> 3;
        int n_nt = (n_tiles_tot - wn + 1) >> 1; // interleaved wn: BOTH wn=0 and wn=1 busy for any n_cur >= 16!
        if (n_nt < 0) n_nt = 0;
        float cg0[8]={0}, cg1[8]={0}, cg2[8]={0}, cg3[8]={0};
        float cu0[8]={0}, cu1[8]={0}, cu2[8]={0}, cu3[8]={0};

        int n_load = ((n_cur + 7) >> 3) << 3;
        for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
            int rem = min(4, kb64 - k64_0);
            int byte_off = (k64_0 << 5) + c16;
            bool in_k = (c16 < (rem << 5));

            // 1. Load X4 [n_cur<=128, 256] ONCE into SMEM (reused by BOTH W1 and W3!)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int tr = p * 32 + r_sub;
                if (tr < n_load) {
                    if (tr < n_cur && in_k) {
                        int tok = s_tk[tr] / top_k;
                        *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)tok * halfK + byte_off));
                        if ((tid & 7) < rem) {
                            int sub = tid & 7;
                            sm.k.sXS[tr][sub] = __ldg(reinterpret_cast<const uint16_t*>(XS + (size_t)tok * kb32 + ((k64_0 + sub) << 1)));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sm.k.sX[tr][c16]) = make_uint4(0, 0, 0, 0);
                        if ((tid & 7) < 4) sm.k.sXS[tr][tid & 7] = 0u;
                    }
                }
            }
            // 2. Load W1 [64, 256] (L2-cached when hot_e shares across concurrent sweeps, cs otherwise!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub, gr = m_base + lr;
                if (gr < inter && in_k) {
                    const void* wp = W1e + (size_t)gr * halfK + byte_off;
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(S1e + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sm.k.sWS[lr][tid & 7] = 0u;
                }
            }
            __syncthreads();

            int lr0 = wm * 16 + g, lr1 = lr0 + 8;
            if (n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sm.k.sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sm.k.sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = ((nt << 1) + wn) * 8 + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(cg0[nt], cg1[nt], cg2[nt], cg3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();

            // 3. Load W3 [64, 256] (sX stays HOT in SMEM!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int lr = p * 32 + r_sub, gr = m_base + lr;
                if (gr < inter && in_k) {
                    const void* wp = W3e + (size_t)gr * halfK + byte_off;
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = hot_e ? __ldg(reinterpret_cast<const uint4*>(wp)) : fuego_ld_cs_u4(wp);
                    if ((tid & 7) < rem) {
                        int sub = tid & 7;
                        sm.k.sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(S3e + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 7) < 4) sm.k.sWS[lr][tid & 7] = 0u;
                }
            }
            __syncthreads();

            if (n_nt > 0) {
                #pragma unroll 1
                for (int sub = 0; sub < rem; ++sub) {
                    int so = sub << 5;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + (ti << 2)]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + (ti << 2)]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr0][so + 16 + (ti << 2)]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sW[lr1][so + 16 + (ti << 2)]);
                    uint32_t sA = (ti == 0) ? (uint32_t)sm.k.sWS[lr0][sub] : ((ti == 1) ? (uint32_t)sm.k.sWS[lr1][sub] : 0u);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt < n_nt) {
                            int tok = ((nt << 1) + wn) * 8 + g;
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + (ti << 2)]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sX[tok][so + 16 + (ti << 2)]);
                            uint32_t sB = (ti == 0) ? (uint32_t)sm.k.sXS[tok][sub] : 0u;
                            fuego_mma_m16n8k64_mxf4(cu0[nt], cu1[nt], cu2[nt], cu3[nt], a0, a1, a2, a3, b0, b1, sA, sB);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue in two 64-token halves (half=0: nt 0..3, half=1: nt 4..7) using 16 KB union sm.out[64][64]
        auto swiglu_w = [&](float gv, float uv, float wt) -> float {
            if (swiglu_limit > 0.0f) {
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                gv = fminf(gv, swiglu_limit);
            }
            return (gv / (1.0f + expf(-gv))) * uv * wt;
        };
        int lm0 = wm * 16 + g, lm1 = lm0 + 8;
        int n_blks_m = min(2, (inter - m_base) >> 5);
        for (int half = 0; half < 2; ++half) {
            int h_off = half * 64;
            int h_cur = min(64, max(0, n_cur - h_off));
            if (h_cur <= 0) break;
            int nt_base = half * 4;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int nt = nt_base + d;
                if (nt < n_nt) {
                    int t0 = (d * 2 + wn) * 8 + (ti << 1), t1 = t0 + 1;
                    if (t0 < h_cur) {
                        float w0 = s_wt[h_off + t0];
                        sm.out[t0][lm0] = swiglu_w(cg0[nt], cu0[nt], w0);
                        sm.out[t0][lm1] = swiglu_w(cg2[nt], cu2[nt], w0);
                    }
                    if (t1 < h_cur) {
                        float w1 = s_wt[h_off + t1];
                        sm.out[t1][lm0] = swiglu_w(cg1[nt], cu1[nt], w1);
                        sm.out[t1][lm1] = swiglu_w(cg3[nt], cu3[nt], w1);
                    }
                }
            }
            __syncthreads();

            int tot_b = h_cur * n_blks_m;
            for (int b = wid; b < tot_b; b += 8) {
                int tr = b / n_blks_m;
                int mb = b - tr * n_blks_m;
                int tk = s_tk[h_off + tr];
                float v = sm.out[tr][(mb << 5) + lane];
                float mx = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                uint8_t ue8 = 0u; float inv_sc = 0.0f;
                if (mx > 0.0f) {
                    uint32_t bits = __float_as_uint(mx * (1.0f / 6.0f));
                    int ex = (int)((bits >> 23) & 0xFFu);
                    if ((bits & 0x7FFFFFu) != 0u) ex += 1;
                    ex = max(1, min(254, ex));
                    ue8 = (uint8_t)ex;
                    inv_sc = __uint_as_float((uint32_t)(254 - ex) << 23);
                }
                uint8_t q = quant_f32_to_e2m1(v * inv_sc);
                uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, (uint32_t)q, 1);
                uint32_t pair = (uint32_t)(q | ((qh & 0xFu) << 4));
                uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
                uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
                uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
                int m_off_b = (m_base >> 1) + (mb << 4);
                if ((lane & 7) == 0) {
                    uint32_t w32 = pair | (p1 << 8) | (p2 << 16) | (p3 << 24);
                    reinterpret_cast<uint32_t*>(M4 + (size_t)tk * halfM + m_off_b)[lane >> 3] = w32;
                }
                if (lane == 0) MS[(size_t)tk * kbM + (m_base >> 5) + mb] = ue8;
            }
            __syncthreads();
        }
    }
}

static __nv_bfloat16* g_moe_up_bf16 = nullptr;
static size_t         g_moe_up_cap = 0;

extern "C" int fuego_launch_ds_mxfp4_moe_prefill(
    const uint8_t* W1_all, const uint8_t* S1_all,
    const uint8_t* W3_all, const uint8_t* S3_all,
    const uint8_t* W2_all, const uint8_t* S2_all,
    const void* X_bf16, const int32_t* topk_ids, const float* topk_weights,
    void* out_bf16,
    int T, int top_k, int hidden, int inter_local, float swiglu_limit, cudaStream_t stream
) {
    if (T < 20 || (inter_local & 31) != 0 || (hidden & 31) != 0) return 0;
    constexpr int N_EXPERTS = 384;
    int n_tk = T * top_k;
    if (!g_moe_offs) cudaMalloc(&g_moe_offs, 513 * sizeof(int32_t));
    if ((size_t)n_tk > g_moe_tki_cap) {
        if (g_moe_tki) cudaFree(g_moe_tki);
        g_moe_tki_cap = (size_t)n_tk + 4096;
        cudaMalloc(&g_moe_tki, g_moe_tki_cap * sizeof(int32_t));
    }
    size_t x_elems = (size_t)T * hidden;
    uint8_t* dXfp8 = ensure_buf_u8(g_moe_xfp8, g_moe_xfp8_cap, x_elems);
    uint8_t* dXs   = ensure_buf_u8(g_moe_xs, g_moe_xs_cap, x_elems >> 5);
    size_t mid_elems = (size_t)n_tk * inter_local;
    if (mid_elems > g_moe_mid_cap) {
        if (g_moe_mid_bf16) cudaFree(g_moe_mid_bf16);
        g_moe_mid_cap = mid_elems + (mid_elems >> 2);
        cudaMalloc(&g_moe_mid_bf16, g_moe_mid_cap * sizeof(__nv_bfloat16));
    }
    uint8_t* dMfp8 = ensure_buf_u8(g_moe_mfp8, g_moe_mfp8_cap, mid_elems);
    uint8_t* dMs   = ensure_buf_u8(g_moe_ms, g_moe_ms_cap, mid_elems >> 5);
    size_t out_elems = (size_t)T * hidden;
    if (out_elems > g_moe_out_f32_cap) {
        if (g_moe_out_f32) cudaFree(g_moe_out_f32);
        g_moe_out_f32_cap = out_elems + (out_elems >> 2);
        cudaMalloc(&g_moe_out_f32, g_moe_out_f32_cap * sizeof(float));
    }

    // 1. GPU-only expert grouping
    fuego_moe_prefill_group_kernel<<<1, 256, 0, stream>>>(topk_ids, n_tk, N_EXPERTS, g_moe_offs, g_moe_tki);

    // For T >= 256 with K%64==0, use 128B-cacheline K=256 native m16n8k64.kind::mxf4 (128-tok single sweep!)
    static int use_k64 = -1;
    if (use_k64 < 0) {
        const char* ev = getenv("FUEGO_MOE_PREFILL_MXF4");
        use_k64 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_k64 && T >= 20 && (hidden & 63) == 0 && (inter_local & 63) == 0) {
        if (mid_elems > g_moe_up_cap) {
            if (g_moe_up_bf16) cudaFree(g_moe_up_bf16);
            g_moe_up_cap = mid_elems + (mid_elems >> 2);
            cudaMalloc(&g_moe_up_bf16, g_moe_up_cap * sizeof(__nv_bfloat16));
        }
        int x_blks = (int)(x_elems >> 5);
        fuego_quant_bf16_to_mxf4_row_kernel<<<(x_blks + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXfp8, dXs, T, hidden
        );
        int mt = (inter_local + 63) / 64;
        int n_sweeps = (T >= 1536) ? 4 : ((T >= 768) ? 2 : 1);
        static int use_fused_gu = -1;
        if (use_fused_gu < 0) {
            const char* ev = getenv("FUEGO_MOE_PREFILL_FUSED_GU");
            use_fused_gu = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (use_fused_gu) {
            // Concurrent multi-sweep fused W1+W3+SwiGLU->M4: adjacent sweeps share hot expert W in L2!
            fuego_moe_prefill_tc_mxf4_gu_fast_kernel<<<dim3(N_EXPERTS * n_sweeps, mt), 256, 0, stream>>>(
                W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, topk_weights, g_moe_offs, g_moe_tki,
                dMfp8, dMs, top_k, inter_local, hidden, swiglu_limit, n_sweeps
            );
        } else {
            fuego_moe_prefill_tc_mxf4_k64_kernel<0><<<dim3(2 * mt, N_EXPERTS), 256, 0, stream>>>(
                W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, g_moe_offs, g_moe_tki,
                g_moe_mid_bf16, g_moe_up_bf16, nullptr, top_k, inter_local, hidden, mt
            );
            int m_blks = (int)(mid_elems >> 5);
            fuego_moe_swiglu_to_mxf4_kernel<<<(m_blks + 3) / 4, 128, 0, stream>>>(
                g_moe_mid_bf16, g_moe_up_bf16, topk_weights, dMfp8, dMs, n_tk, inter_local, swiglu_limit
            );
        }
        if (inter_local <= 576 && (hidden & 1) == 0) {
            cudaMemsetAsync(out_bf16, 0, out_elems * sizeof(__nv_bfloat16), stream);
            int n_m64 = (hidden + 63) / 64;
            int m_tiles_per_cta = (n_m64 >= 40) ? 10 : ((n_m64 >= 16) ? 4 : 1);
            int n_m_chunks = (n_m64 + m_tiles_per_cta - 1) / m_tiles_per_cta;
            // Grid (N_EXPERTS * n_sweeps, n_m_chunks): adjacent sweeps share hot expert W2 in L2 while
            // M4 (7.1 MB) + Out_bf16_slice (5.2 MB) BOTH stay 100% pinned in GB10's 24 MB L2 cache!
            fuego_moe_prefill_tc_mxf4_w2_fast_kernel<<<dim3(N_EXPERTS * n_sweeps, n_m_chunks), 256, 0, stream>>>(
                W2_all, S2_all, dMfp8, dMs, g_moe_offs, g_moe_tki,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), top_k, hidden, inter_local, m_tiles_per_cta, n_sweeps
            );
        } else {
            cudaMemsetAsync(g_moe_out_f32, 0, out_elems * sizeof(float), stream);
            fuego_moe_prefill_tc_mxf4_k64_kernel<1><<<dim3((hidden + 63) / 64, N_EXPERTS), 256, 0, stream>>>(
                W2_all, S2_all, nullptr, nullptr, dMfp8, dMs, g_moe_offs, g_moe_tki,
                nullptr, nullptr, g_moe_out_f32, top_k, hidden, inter_local, 0
            );
            fuego_f32_to_bf16_kernel<<<(int)(((out_elems + 3) / 4 + 255) / 256), 256, 0, stream>>>(
                g_moe_out_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), (int)out_elems
            );
        }
        return 1;
    }

    // 2. Native sm_121a m16n8k32 MXFP4xMXFP8 Tensor Core (higher precision for medium T=32..1023!)
    int x_blks = (int)(x_elems >> 5);
    fuego_quant_bf16_to_mxfp8_row_kernel<<<(x_blks + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), dXfp8, dXs, T, hidden
    );
    dim3 g13((inter_local + 63) / 64, N_EXPERTS);
    fuego_moe_prefill_tc_mxfp4_gu_swiglu_kernel<<<g13, 128, 0, stream>>>(
        W1_all, S1_all, W3_all, S3_all, dXfp8, dXs, topk_weights, g_moe_offs, g_moe_tki,
        g_moe_mid_bf16, top_k, inter_local, hidden, swiglu_limit
    );
    int m_blks = (int)(mid_elems >> 5);
    fuego_quant_bf16_to_mxfp8_row_kernel<<<(m_blks + 3) / 4, 128, 0, stream>>>(
        g_moe_mid_bf16, dMfp8, dMs, n_tk, inter_local
    );
    cudaMemsetAsync(g_moe_out_f32, 0, out_elems * sizeof(float), stream);
    dim3 g2((hidden + 127) / 128, N_EXPERTS);
    fuego_moe_prefill_tc_mxfp4_w2_kernel<<<g2, 256, 0, stream>>>(
        W2_all, S2_all, dMfp8, dMs, g_moe_offs, g_moe_tki, g_moe_out_f32, top_k, hidden, inter_local
    );
    fuego_f32_to_bf16_kernel<<<(int)(((out_elems + 3) / 4 + 255) / 256), 256, 0, stream>>>(
        g_moe_out_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), (int)out_elems
    );
    return 1;
}

// 4. Tensor-Core Causal Indexer Scoring: cuBLASLt BF16 [q_chunk * n_heads, 128] x [cmp_causal, 128]^T -> Fused ReLU*w BF16!
// Replaces O(T^2) scalar CUDA-core indexer (~2000ms at 4k) with ~3ms Tensor Core scoring + 50% causal skip!
__global__ void __launch_bounds__(256) fuego_indexer_relu_wsum_bf16_kernel(
    const __nv_bfloat16* __restrict__ dots, // [q_cur, n_heads, cmp_causal] BF16
    const float* __restrict__ weights,      // [q_cur, n_heads] F32
    __nv_bfloat16* __restrict__ out_bf16,   // [q_cur, cmp_len] BF16
    int q_cur, int n_heads, int cmp_causal, int cmp_len
) {
    int qi = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= q_cur || k >= cmp_len) return;
    if (k >= cmp_causal) {
        out_bf16[(size_t)qi * cmp_len + k] = __float2bfloat16(0.0f);
        return;
    }
    float acc = 0.0f;
    size_t base = (size_t)qi * n_heads * cmp_causal + k;
    const float* wq = weights + (size_t)qi * n_heads;
    for (int h = 0; h < n_heads; ++h) {
        float d = __bfloat162float(__ldg(&dots[base + (size_t)h * cmp_causal]));
        if (d > 0.0f) acc = fmaf(__ldg(&wq[h]), d, acc);
    }
    out_bf16[(size_t)qi * cmp_len + k] = __float2bfloat16(acc);
}

static __nv_bfloat16* g_idx_dots = nullptr;
static size_t         g_idx_dots_cap = 0;

extern "C" int fuego_launch_ds_indexer_score_tc_bf16(
    const void* idx_q, const void* idx_k, const float* weights, void* out_scores_bf16,
    int T, int n_heads, int cmp_len, int start_pos, int compress_ratio, cudaStream_t stream
) {
    if (T < 32 || cmp_len <= 0 || n_heads <= 0) return 0;
    constexpr int Q_CHUNK = 256;
    size_t need = (size_t)min(T, Q_CHUNK) * n_heads * cmp_len;
    if (need > g_idx_dots_cap) {
        if (g_idx_dots) cudaFree(g_idx_dots);
        g_idx_dots_cap = need + (need >> 2);
        cudaMalloc(&g_idx_dots, g_idx_dots_cap * sizeof(__nv_bfloat16));
    }
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(idx_q);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_scores_bf16);
    int ratio = compress_ratio > 0 ? compress_ratio : 1;
    for (int q0 = 0; q0 < T; q0 += Q_CHUNK) {
        int q_cur = min(Q_CHUNK, T - q0);
        int cmp_causal = (start_pos + q0 + q_cur) / ratio;
        if (cmp_causal > cmp_len) cmp_causal = cmp_len;
        if (cmp_causal <= 0) {
            cudaMemsetAsync(op + (size_t)q0 * cmp_len, 0, (size_t)q_cur * cmp_len * 2, stream);
            continue;
        }
        // cuBLASLt BF16 GEMM: K [cmp_causal, 128] x Q_chunk [q_cur * n_heads, 128]^T -> dots [q_cur * n_heads, cmp_causal]
        if (!fuego_cublaslt_bf16_gemm(
                idx_k,
                qp + (size_t)q0 * n_heads * 128,
                nullptr,
                g_idx_dots,
                cmp_causal, 128, q_cur * n_heads, 1.0f, stream
            )) {
            return 0;
        }
        dim3 grid((cmp_len + 255) / 256, q_cur);
        fuego_indexer_relu_wsum_bf16_kernel<<<grid, 256, 0, stream>>>(
            g_idx_dots,
            weights + (size_t)q0 * n_heads,
            op + (size_t)q0 * cmp_len,
            q_cur, n_heads, cmp_causal, cmp_len
        );
    }
    return 1;
}

// ============================================================================
// 4. Native Blackwell sm_121a 128B-Cacheline MXFP4 Dense Prefill Tensor Core GEMM
//    8 warps (256 threads) computing 128(M) x 64(T) per CTA, K-tile = 256 (128B cacheline!)
//    Supports ANY K multiple of 64 (576, 1280, 2048, 4096, 5120) with exact scale_vec::2X!
// ============================================================================
__global__ void __launch_bounds__(256) fuego_mxfp4_dense_tc_128x64_kernel(
    const uint8_t* __restrict__ W,  // [M, K/2] MXFP4 E2M1
    const uint8_t* __restrict__ SW, // [M, K/32] UE8M0
    const uint8_t* __restrict__ X4, // [T, K/2] MXFP4 E2M1
    const uint8_t* __restrict__ SX, // [T, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,  // [T, M] BF16
    int M, int T, int K, int accum
) {
    const int bm = blockIdx.x * 128;
    const int bt = blockIdx.y * 64;
    if (bm >= M || bt >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = wid >> 1;    // 0..3 -> 32 rows/warp (2 x m16)
    const int wn = wid & 1;     // 0..1 -> 32 cols/warp (4 x n8)
    const int g = lane >> 2;    // 0..7
    const int ti = lane & 3;    // 0..3

    const int kb64 = K >> 6;
    const int kb32 = K >> 5;
    const int halfK = K >> 1;

    const int r_sub = tid >> 3;        // 0..31
    const int c16   = (tid & 7) << 4;  // 0..112 (8 lanes x 16B = 128B coalesced cacheline!)

    __shared__ uint8_t  sW[128][128]; // 16 KB (4 x k64 steps!)
    __shared__ uint16_t sWS[128][4];  // 1 KB
    __shared__ uint8_t  sX[64][128];  // 8 KB
    __shared__ uint16_t sXS[64][4];   // 512 B

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    for (int k64_0 = 0; k64_0 < kb64; k64_0 += 4) {
        int rem = kb64 - k64_0;
        if (rem > 4) rem = 4;
        int byte_off = (k64_0 << 5) + c16;
        bool in_k = (c16 < (rem << 5));

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int lr = p * 32 + r_sub;
            int gr = bm + lr;
            if (gr < M && in_k) {
                *reinterpret_cast<uint4*>(&sW[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(W + (size_t)gr * halfK + byte_off));
                if ((tid & 7) < rem) {
                    int sub = tid & 7;
                    sWS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(SW + (size_t)gr * kb32 + ((k64_0 + sub) << 1)));
                }
            } else {
                *reinterpret_cast<uint4*>(&sW[lr][c16]) = make_uint4(0, 0, 0, 0);
                if ((tid & 7) < 4) sWS[lr][tid & 7] = 0u;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int lr = p * 32 + r_sub;
            int gt = bt + lr;
            if (gt < T && in_k) {
                *reinterpret_cast<uint4*>(&sX[lr][c16]) = __ldg(reinterpret_cast<const uint4*>(X4 + (size_t)gt * halfK + byte_off));
                if ((tid & 7) < rem) {
                    int sub = tid & 7;
                    sXS[lr][sub] = __ldg(reinterpret_cast<const uint16_t*>(SX + (size_t)gt * kb32 + ((k64_0 + sub) << 1)));
                }
            } else {
                *reinterpret_cast<uint4*>(&sX[lr][c16]) = make_uint4(0, 0, 0, 0);
                if ((tid & 7) < 4) sXS[lr][tid & 7] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int sub = 0; sub < rem; ++sub) {
            int so = sub << 5;
            uint32_t a_reg[2][4];
            uint32_t sa_reg[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + g;
                int r1 = r0 + 8;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&sW[r0][so + (ti << 2)]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&sW[r1][so + (ti << 2)]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&sW[r0][so + 16 + (ti << 2)]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&sW[r1][so + 16 + (ti << 2)]);
                sa_reg[mi] = (ti == 0) ? (uint32_t)sWS[r0][sub] : ((ti == 1) ? (uint32_t)sWS[r1][sub] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = wn * 32 + ni * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[c0][so + (ti << 2)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[c0][so + 16 + (ti << 2)]);
                uint32_t sb = (ti == 0) ? (uint32_t)sXS[c0][sub] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fuego_mma_m16n8k64_mxf4(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b0, b1, sa_reg[mi], sb
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wm * 32 + mi * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col0 = bt + wn * 32 + ni * 8 + ti * 2;
            int col1 = col0 + 1;
            if (col0 < T) {
                if (r0 < M) {
                    float v = acc[mi][ni][0] + (accum ? __bfloat162float(Y[(size_t)col0 * M + r0]) : 0.0f);
                    Y[(size_t)col0 * M + r0] = __float2bfloat16(v);
                }
                if (r1 < M) {
                    float v = acc[mi][ni][2] + (accum ? __bfloat162float(Y[(size_t)col0 * M + r1]) : 0.0f);
                    Y[(size_t)col0 * M + r1] = __float2bfloat16(v);
                }
            }
            if (col1 < T) {
                if (r0 < M) {
                    float v = acc[mi][ni][1] + (accum ? __bfloat162float(Y[(size_t)col1 * M + r0]) : 0.0f);
                    Y[(size_t)col1 * M + r0] = __float2bfloat16(v);
                }
                if (r1 < M) {
                    float v = acc[mi][ni][3] + (accum ? __bfloat162float(Y[(size_t)col1 * M + r1]) : 0.0f);
                    Y[(size_t)col1 * M + r1] = __float2bfloat16(v);
                }
            }
        }
    }
}

static uint8_t* g_d4_x = nullptr;
static size_t   g_d4_x_cap = 0;
static uint8_t* g_d4_s = nullptr;
static size_t   g_d4_s_cap = 0;

extern "C" int fuego_cublaslt_mxfp4_dense_gemm(
    const uint8_t* W4, const uint8_t* S4, const void* X_bf16, void* Y_bf16,
    int M, int K, int T, int accum, cudaStream_t stream
) {
    if (T < 16 || (K & 63) != 0) return 0;
    // Use NVIDIA 297 TFLOPS cuBLASLt hardware FP4xFP4 Tensor Cores for prefill (T >= 64)!
    static int use_lt_fp4 = -1;
    if (use_lt_fp4 < 0) {
        const char* ev = getenv("FUEGO_CUBLASLT_MXFP4_DENSE");
        use_lt_fp4 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_lt_fp4 && T >= 16 && (M & 15) == 0 && (K & 63) == 0) {
        if (fuego_cublaslt_mxfp4_gemm(W4, S4, X_bf16, Y_bf16, M, K, T, accum, stream)) return 1;
    }
    size_t need_x = (size_t)T * (K >> 1);
    size_t need_s = (size_t)T * (K >> 5);
    if (need_x > g_d4_x_cap) {
        if (g_d4_x) cudaFree(g_d4_x);
        g_d4_x_cap = need_x + (need_x >> 2);
        cudaMalloc(&g_d4_x, g_d4_x_cap);
    }
    if (need_s > g_d4_s_cap) {
        if (g_d4_s) cudaFree(g_d4_s);
        g_d4_s_cap = need_s + (need_s >> 2);
        cudaMalloc(&g_d4_s, g_d4_s_cap);
    }
    int total_warps = T * (K >> 5);
    fuego_quant_bf16_to_mxf4_row_kernel<<<(total_warps + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), g_d4_x, g_d4_s, T, K
    );
    dim3 grid((M + 127) / 128, (T + 63) / 64);
    fuego_mxfp4_dense_tc_128x64_kernel<<<grid, 256, 0, stream>>>(
        W4, S4, g_d4_x, g_d4_s, reinterpret_cast<__nv_bfloat16*>(Y_bf16), M, T, K, accum
    );
    return 1;
}


