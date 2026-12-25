#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

static constexpr int SWA_RING_CAP = 4096;
static constexpr int SWA_RING_MASK = 4095;

// Nearest-level FP4 E2M1 quantization: levels {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
__device__ __forceinline__ uint32_t quant_fp4_e2m1(float x) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint32_t mag = (a < 0.25f) ? 0u :
                   (a < 0.75f) ? 1u :
                   (a < 1.25f) ? 2u :
                   (a < 1.75f) ? 3u :
                   (a < 2.50f) ? 4u :
                   (a < 3.50f) ? 5u :
                   (a < 5.00f) ? 6u : 7u;
    return sign | mag;
}

// ---- 1. SWA QK-norm + RoPE + Ring-Buffer (4096) Multi-Slot KV Write ----
__global__ void qk_norm_rope_kv_write_swa_v3_kernel(
    __nv_bfloat16* __restrict__ Q,          // [T, n_q * 128]
    const __nv_bfloat16* __restrict__ K_in, // [T, n_kv * 128]
    const __nv_bfloat16* __restrict__ V_in, // [T, n_kv * 128]
    __nv_bfloat16* __restrict__ K_cache,    // [n_slots * 4096, n_kv * 128]
    __nv_bfloat16* __restrict__ V_cache,    // [n_slots * 4096, n_kv * 128]
    const int* __restrict__ pos_ids,        // [T]
    const int* __restrict__ slot_ids,       // [T]
    const int* __restrict__ seq_ids,        // [T] or nullptr (all 0)
    int T, int n_q, int n_kv,
    float qk_scale_factor, float eps, float rope_theta
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (t >= T || d >= 128) return;

    int is_q = (h < n_q);
    int head_idx = is_q ? h : (h - n_q);
    const __nv_bfloat16* src = is_q
        ? (Q + (size_t)t * (n_q * 128) + head_idx * 128)
        : (K_in + (size_t)t * (n_kv * 128) + head_idx * 128);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    float v = __bfloat162float(src[d]);
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    int warp = d >> 5;
    int lane = d & 31;
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float norm_v = v * s_red[0];
    if (is_q) norm_v *= qk_scale_factor;
    s_vec[d] = norm_v;
    __syncthreads();

    // Half-split RoPE (local SWA layers always use RoPE)
    int pair_d = (d < 64) ? d : (d - 64);
    float inv_freq = powf(rope_theta, -2.0f * (float)pair_d * (1.0f / 128.0f));
    float angle = (float)pos_ids[t] * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float out_v = (d < 64)
        ? (s_vec[d] * c - s_vec[d + 64] * s)
        : (s_vec[d] * c + s_vec[d - 64] * s);

    if (is_q) {
        Q[(size_t)t * (n_q * 128) + head_idx * 128 + d] = __float2bfloat16(out_v);
    } else {
        int sid = seq_ids ? seq_ids[t] : 0;
        size_t phys = (size_t)sid * SWA_RING_CAP + (size_t)(slot_ids[t] & SWA_RING_MASK);
        size_t off = phys * (size_t)(n_kv * 128) + (size_t)head_idx * 128 + d;
        K_cache[off] = __float2bfloat16(out_v);
        V_cache[off] = V_in[(size_t)t * (n_kv * 128) + head_idx * 128 + d];
    }
}

// ---- 2. Global NoPE QK-norm + Native NVFP4 1x16 KV Cache Quantize & Write ----
// Each 128-dim KV head is quantized into 8 groups of 16 elements:
//   K_q / V_q: 64 bytes (uint8 packed FP4 E2M1 nibbles)
//   K_s / V_s: 8 bytes  (__nv_fp8_e4m3 per-16 scale, no global scale2)
__global__ void qk_norm_kv_write_nvfp4_v3_kernel(
    __nv_bfloat16* __restrict__ Q,          // [T, n_q * 128]
    const __nv_bfloat16* __restrict__ K_in, // [T, n_kv * 128]
    const __nv_bfloat16* __restrict__ V_in, // [T, n_kv * 128]
    uint8_t* __restrict__ K_q,              // [n_slots * max_seq, n_kv * 64]
    __nv_fp8_e4m3* __restrict__ K_s,        // [n_slots * max_seq, n_kv * 8]
    uint8_t* __restrict__ V_q,              // [n_slots * max_seq, n_kv * 64]
    __nv_fp8_e4m3* __restrict__ V_s,        // [n_slots * max_seq, n_kv * 8]
    const int* __restrict__ slot_ids,       // [T]
    const int* __restrict__ seq_ids,        // [T] or nullptr
    int T, int n_q, int n_kv, int max_seq_stride,
    float qk_scale_factor, float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (t >= T || d >= 128) return;

    int is_q = (h < n_q);
    int head_idx = is_q ? h : (h - n_q);
    const __nv_bfloat16* src = is_q
        ? (Q + (size_t)t * (n_q * 128) + head_idx * 128)
        : (K_in + (size_t)t * (n_kv * 128) + head_idx * 128);

    __shared__ float s_red[4];
    float v = __bfloat162float(src[d]);
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    int warp = d >> 5;
    int lane = d & 31;
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float norm_v = v * s_red[0];
    if (is_q) {
        Q[(size_t)t * (n_q * 128) + head_idx * 128 + d] = __float2bfloat16(norm_v * qk_scale_factor);
        return;
    }

    int sid = seq_ids ? seq_ids[t] : 0;
    size_t phys = (size_t)sid * (size_t)max_seq_stride + (size_t)slot_ids[t];
    size_t q_base = (phys * (size_t)n_kv + (size_t)head_idx) * 64;
    size_t s_base = (phys * (size_t)n_kv + (size_t)head_idx) * 8;

    // Quantize K (norm_v) in 16-element groups (half-warp shuffles: off = 8, 4, 2, 1)
    {
        float ax = fabsf(norm_v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xFFFFFFFFu, ax, off));
        float sc_f = fminf(ax * (1.0f / 6.0f), 448.0f);
        __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(sc_f);
        float sc_q = float(sc_fp8);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        uint32_t nib = quant_fp4_e2m1(norm_v * inv_sc);
        uint32_t odd_nib = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
        if ((d & 1) == 0) K_q[q_base + (d >> 1)] = (uint8_t)((odd_nib << 4) | nib);
        if ((d & 15) == 0) K_s[s_base + (d >> 4)] = sc_fp8;
    }

    // Quantize V (raw V_in) in 16-element groups
    {
        float vv = __bfloat162float(V_in[(size_t)t * (n_kv * 128) + head_idx * 128 + d]);
        float ax = fabsf(vv);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xFFFFFFFFu, ax, off));
        float sc_f = fminf(ax * (1.0f / 6.0f), 448.0f);
        __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(sc_f);
        float sc_q = float(sc_fp8);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        uint32_t nib = quant_fp4_e2m1(vv * inv_sc);
        uint32_t odd_nib = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
        if ((d & 1) == 0) V_q[q_base + (d >> 1)] = (uint8_t)((odd_nib << 4) | nib);
        if ((d & 15) == 0) V_s[s_base + (d >> 4)] = sc_fp8;
    }
}

// ---- Shared Split-KV workspace (supports up to 16 splits, T<=32, n_q<=32) ----
static float* g_v3_out = nullptr;
static float* g_v3_m   = nullptr;
static float* g_v3_l   = nullptr;

static void ensure_v3_fgqa_workspace() {
    if (!g_v3_out) {
        cudaMalloc(&g_v3_out, (size_t)16 * 128 * 32 * 128 * sizeof(float));
        cudaMalloc(&g_v3_m,   (size_t)16 * 128 * 32 * sizeof(float));
        cudaMalloc(&g_v3_l,   (size_t)16 * 128 * 32 * sizeof(float));
    }
}

__global__ void flash_gqa_merge_v3_kernel(
    const float* __restrict__ P_out, const float* __restrict__ P_m, const float* __restrict__ P_l,
    const __nv_bfloat16* __restrict__ Gate, __nv_bfloat16* __restrict__ Out,
    int T, int n_q, int n_splits
) {
    int t = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    float m_tot = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        m_tot = fmaxf(m_tot, P_m[(size_t)s * T * n_q + (size_t)t * n_q + qh]);
    }
    float l_tot = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        size_t b = (size_t)s * T * n_q + (size_t)t * n_q + qh;
        float ls = P_l[b];
        if (ls > 0.0f) {
            float sc = exp2f(P_m[b] - m_tot);
            l_tot += ls * sc;
            acc += P_out[b * 128 + d] * sc;
        }
    }
    float out_v = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    if (Gate) {
        float g = __bfloat162float(Gate[(size_t)t * (n_q * 128) + qh * 128 + d]);
        out_v *= 1.0f / (1.0f + expf(-g));
    }
    Out[(size_t)t * (n_q * 128) + qh * 128 + d] = __float2bfloat16(out_v);
}

// ---- 3. SWA Ring-Buffer Flash-GQA (supports Split-KV AND Direct Prefill AND Multi-Seq Batching!) ----
template<bool DIRECT_OUT>
__global__ void __launch_bounds__(256) flash_gqa_swa_v3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ P_out, float* __restrict__ P_m, float* __restrict__ P_l,
    const int* __restrict__ pos_ids,
    const uint32_t* __restrict__ tree_mask,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    const int* __restrict__ d_seq_prefix_lens,
    const int* __restrict__ d_seq_local_idx,
    int T, int n_q, int n_kv, int sliding_window, float attn_scale_log2, int n_splits
) {
    constexpr int KV_TILE = 16;
    __shared__ __nv_bfloat16 sK[KV_TILE][128];
    __shared__ __nv_bfloat16 sV[KV_TILE][128];

    int t = blockIdx.x;
    int q_grp = blockIdx.y;
    int sp = DIRECT_OUT ? 0 : blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = q_grp * 8 + warp;
    int kvh = qh / (n_q / n_kv);

    int sid = d_seq_ids ? d_seq_ids[t] : 0;
    int prefix_len = d_seq_ids ? d_seq_prefix_lens[t] : (*d_prefix_len);
    int loc_t = d_seq_ids ? d_seq_local_idx[t] : t;
    int my_pos = pos_ids[t];
    int win_start = (sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0;
    int total_kv = tree_mask ? (prefix_len + T) : (prefix_len + loc_t + 1);
    int kv_span = max(0, total_kv - win_start);

    int sp_start, sp_end;
    if (DIRECT_OUT) {
        sp_start = win_start;
        sp_end = total_kv;
    } else {
        int chunk = (kv_span + n_splits - 1) / n_splits;
        sp_start = win_start + sp * chunk;
        sp_end = min(total_kv, sp_start + chunk);
    }
    uint32_t tmask = tree_mask ? tree_mask[t] : 0u;

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (qh < n_q) {
        uint2 qv = *reinterpret_cast<const uint2*>(Q + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
        q0 = f0.x * attn_scale_log2; q1 = f0.y * attn_scale_log2;
        q2 = f1.x * attn_scale_log2; q3 = f1.y * attn_scale_log2;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t kv_stride = (size_t)n_kv * 128;
    const size_t seq_base_slot = (size_t)sid * SWA_RING_CAP;

    for (int tile_start = sp_start; tile_start < sp_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, sp_end - tile_start);
        int r = tid >> 4;
        int c = (tid & 15) << 3;
        if (r < tile_len) {
            size_t phys = seq_base_slot + (size_t)((tile_start + r) & SWA_RING_MASK);
            size_t off = phys * kv_stride + (size_t)kvh * 128 + c;
            *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_cache + off));
            *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_cache + off));
        }
        __syncthreads();

        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                if (tree_mask) {
                    int kv_idx = tile_start + i;
                    if (kv_idx >= prefix_len) {
                        int j = kv_idx - prefix_len;
                        if (((tmask >> j) & 1u) == 0u) continue;
                    }
                }
                uint2 kv = *reinterpret_cast<const uint2*>(&sK[i][lane * 4]);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

                float new_max = fmaxf(m_max, dot);
                float alpha = exp2f(m_max - new_max);
                float w = exp2f(dot - new_max);
                l_sum = l_sum * alpha + w;

                uint2 vv = *reinterpret_cast<const uint2*>(&sV[i][lane * 4]);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);
                a0 = a0 * alpha + w * vf0.x; a1 = a1 * alpha + w * vf0.y;
                a2 = a2 * alpha + w * vf1.x; a3 = a3 * alpha + w * vf1.y;
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (qh < n_q) {
        if constexpr (DIRECT_OUT) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
            size_t out_off = (size_t)t * (n_q * 128) + qh * 128 + lane * 4;
            if (Gate) {
                uint2 gv = *reinterpret_cast<const uint2*>(Gate + out_off);
                const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
                float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
                o0 *= 1.0f / (1.0f + expf(-gf0.x));
                o1 *= 1.0f / (1.0f + expf(-gf0.y));
                o2 *= 1.0f / (1.0f + expf(-gf1.x));
                o3 *= 1.0f / (1.0f + expf(-gf1.y));
            }
            __nv_bfloat162 res[2] = { __floats2bfloat162_rn(o0, o1), __floats2bfloat162_rn(o2, o3) };
            *reinterpret_cast<uint2*>(Out + out_off) = *reinterpret_cast<const uint2*>(res);
        } else {
            size_t base = (size_t)sp * T * n_q + (size_t)t * n_q + qh;
            if (lane == 0) { P_m[base] = m_max; P_l[base] = l_sum; }
            float* po = P_out + base * 128 + lane * 4;
            po[0] = a0; po[1] = a1; po[2] = a2; po[3] = a3;
        }
    }
}

// ---- 3b. Q-Tiled (4 queries x 8 Q heads = 32x KV reuse!) Flash-GQA Prefill for SWA BF16 ----
__global__ void __launch_bounds__(256) flash_gqa_swa_prefill_q4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    const int* __restrict__ pos_ids,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    int T, int n_q, int n_kv, int sliding_window, float attn_scale_log2
) {
    constexpr int KV_TILE = 16;
    __shared__ __nv_bfloat16 sK[KV_TILE][128];
    __shared__ __nv_bfloat16 sV[KV_TILE][128];

    int t_base = blockIdx.x * 4;
    int q_grp = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = q_grp * 8 + warp;
    int kvh = qh / (n_q / n_kv);

    int sid = d_seq_ids ? d_seq_ids[t_base] : 0;
    int prefix_len = *d_prefix_len;
    int t_end = min(T, t_base + 4);
    int n_qt = t_end - t_base;

    int win_start[4];
    int max_kv[4];
    float q0[4], q1[4], q2[4], q3[4];
    float m_max[4], l_sum[4];
    float a0[4], a1[4], a2[4], a3[4];

    int tile_kv_start = 1 << 30;
    int tile_kv_end = 0;
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        m_max[qt] = -1e30f; l_sum[qt] = 0.0f;
        a0[qt] = 0; a1[qt] = 0; a2[qt] = 0; a3[qt] = 0;
        q0[qt] = 0; q1[qt] = 0; q2[qt] = 0; q3[qt] = 0;
        if (qt < n_qt) {
            int t = t_base + qt;
            int p = pos_ids[t];
            win_start[qt] = (sliding_window > 0) ? max(0, p - sliding_window + 1) : 0;
            max_kv[qt] = prefix_len + t;
            tile_kv_start = min(tile_kv_start, win_start[qt]);
            tile_kv_end = max(tile_kv_end, max_kv[qt] + 1);
            if (qh < n_q) {
                uint2 qv = *reinterpret_cast<const uint2*>(Q + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
                q0[qt] = f0.x * attn_scale_log2; q1[qt] = f0.y * attn_scale_log2;
                q2[qt] = f1.x * attn_scale_log2; q3[qt] = f1.y * attn_scale_log2;
            }
        } else {
            win_start[qt] = 1 << 30;
            max_kv[qt] = -1;
        }
    }

    const size_t kv_stride = (size_t)n_kv * 128;
    const size_t seq_base_slot = (size_t)sid * SWA_RING_CAP;

    for (int tile_start = tile_kv_start; tile_start < tile_kv_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, tile_kv_end - tile_start);
        int r = tid >> 4;
        int c = (tid & 15) << 3;
        if (r < tile_len) {
            size_t phys = seq_base_slot + (size_t)((tile_start + r) & SWA_RING_MASK);
            size_t off = phys * kv_stride + (size_t)kvh * 128 + c;
            *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_cache + off));
            *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_cache + off));
        }
        __syncthreads();

        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                int kv_idx = tile_start + i;
                uint2 kv = *reinterpret_cast<const uint2*>(&sK[i][lane * 4]);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);

                uint2 vv = *reinterpret_cast<const uint2*>(&sV[i][lane * 4]);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);

                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    if (kv_idx >= win_start[qt] && kv_idx <= max_kv[qt]) {
                        float dot = q0[qt] * kf0.x + q1[qt] * kf0.y + q2[qt] * kf1.x + q3[qt] * kf1.y;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        float nm = fmaxf(m_max[qt], dot);
                        float al = exp2f(m_max[qt] - nm);
                        float w  = exp2f(dot - nm);
                        l_sum[qt] = l_sum[qt] * al + w;
                        a0[qt] = a0[qt] * al + w * vf0.x;
                        a1[qt] = a1[qt] * al + w * vf0.y;
                        a2[qt] = a2[qt] * al + w * vf1.x;
                        a3[qt] = a3[qt] * al + w * vf1.y;
                        m_max[qt] = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qh < n_q) {
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            if (qt < n_qt) {
                int t = t_base + qt;
                float inv_l = (l_sum[qt] > 0.0f) ? (1.0f / l_sum[qt]) : 0.0f;
                float o0 = a0[qt] * inv_l, o1 = a1[qt] * inv_l, o2 = a2[qt] * inv_l, o3 = a3[qt] * inv_l;
                size_t out_off = (size_t)t * (n_q * 128) + qh * 128 + lane * 4;
                if (Gate) {
                    uint2 gv = *reinterpret_cast<const uint2*>(Gate + out_off);
                    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
                    o0 *= 1.0f / (1.0f + expf(-gf0.x));
                    o1 *= 1.0f / (1.0f + expf(-gf0.y));
                    o2 *= 1.0f / (1.0f + expf(-gf1.x));
                    o3 *= 1.0f / (1.0f + expf(-gf1.y));
                }
                __nv_bfloat162 res[2] = { __floats2bfloat162_rn(o0, o1), __floats2bfloat162_rn(o2, o3) };
                *reinterpret_cast<uint2*>(Out + out_off) = *reinterpret_cast<const uint2*>(res);
            }
        }
    }
}

// ---- 4. Global NVFP4 1x16 Flash-GQA (Blackwell hardware fp4x2 -> half2, KV_TILE=32, 3.56x less DRAM!) ----
template<bool DIRECT_OUT>
__global__ void __launch_bounds__(256) flash_gqa_nvfp4_v3_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const __nv_fp8_e4m3* __restrict__ K_s,
    const uint8_t* __restrict__ V_q,
    const __nv_fp8_e4m3* __restrict__ V_s,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ P_out, float* __restrict__ P_m, float* __restrict__ P_l,
    const uint32_t* __restrict__ tree_mask,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    const int* __restrict__ d_seq_prefix_lens,
    const int* __restrict__ d_seq_local_idx,
    int T, int n_q, int n_kv, int max_seq_stride, float attn_scale_log2, int n_splits
) {
    constexpr int KV_TILE = 32;
    __shared__ uint8_t sKq[KV_TILE][64];
    __shared__ __nv_fp8_e4m3 sKs[KV_TILE][8];
    __shared__ uint8_t sVq[KV_TILE][64];
    __shared__ __nv_fp8_e4m3 sVs[KV_TILE][8];

    int t = blockIdx.x;
    int q_grp = blockIdx.y;
    int sp = DIRECT_OUT ? 0 : blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = q_grp * 8 + warp;
    int kvh = qh / (n_q / n_kv);

    int sid = d_seq_ids ? d_seq_ids[t] : 0;
    int prefix_len = d_seq_ids ? d_seq_prefix_lens[t] : (*d_prefix_len);
    int loc_t = d_seq_ids ? d_seq_local_idx[t] : t;
    int total_kv = tree_mask ? (prefix_len + T) : (prefix_len + loc_t + 1);

    int sp_start, sp_end;
    if (DIRECT_OUT) {
        sp_start = 0;
        sp_end = total_kv;
    } else {
        int chunk = (total_kv + n_splits - 1) / n_splits;
        sp_start = sp * chunk;
        sp_end = min(total_kv, sp_start + chunk);
    }
    uint32_t tmask = tree_mask ? tree_mask[t] : 0u;

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (qh < n_q) {
        uint2 qv = *reinterpret_cast<const uint2*>(Q + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
        q0 = f0.x * attn_scale_log2; q1 = f0.y * attn_scale_log2;
        q2 = f1.x * attn_scale_log2; q3 = f1.y * attn_scale_log2;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t seq_base_slot = (size_t)sid * (size_t)max_seq_stride;
    const int grp = lane >> 2; // 0..7 (16-elem NVFP4 scale group)

    for (int tile_start = sp_start; tile_start < sp_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, sp_end - tile_start);
        // Threads 0..127 load K_q (32 rows * 4 uint4 = 128 loads)
        // Threads 128..255 load V_q (32 rows * 4 uint4 = 128 loads)
        if (tid < 128) {
            int r = tid >> 2;
            int c = (tid & 3) << 4;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)(tile_start + r);
                size_t off = (phys * (size_t)n_kv + (size_t)kvh) * 64 + c;
                *reinterpret_cast<uint4*>(&sKq[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_q + off));
                if ((tid & 3) == 0) {
                    size_t soff = (phys * (size_t)n_kv + (size_t)kvh) * 8;
                    *reinterpret_cast<uint64_t*>(&sKs[r][0]) = __ldg(reinterpret_cast<const uint64_t*>(K_s + soff));
                }
            }
        } else {
            int t2 = tid - 128;
            int r = t2 >> 2;
            int c = (t2 & 3) << 4;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)(tile_start + r);
                size_t off = (phys * (size_t)n_kv + (size_t)kvh) * 64 + c;
                *reinterpret_cast<uint4*>(&sVq[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_q + off));
                if ((t2 & 3) == 0) {
                    size_t soff = (phys * (size_t)n_kv + (size_t)kvh) * 8;
                    *reinterpret_cast<uint64_t*>(&sVs[r][0]) = __ldg(reinterpret_cast<const uint64_t*>(V_s + soff));
                }
            }
        }
        __syncthreads();

        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                if (tree_mask) {
                    int kv_idx = tile_start + i;
                    if (kv_idx >= prefix_len) {
                        int j = kv_idx - prefix_len;
                        if (((tmask >> j) & 1u) == 0u) continue;
                    }
                }
                uint8_t kb0 = sKq[i][lane * 2];
                uint8_t kb1 = sKq[i][lane * 2 + 1];
                float ks = float(sKs[i][grp]);
                __half2 kh0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)kb0, __NV_E2M1);
                __half2 kh1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)kb1, __NV_E2M1);
                float2 kf0 = __half22float2(kh0);
                float2 kf1 = __half22float2(kh1);
                float dot = (q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y) * ks;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

                float new_max = fmaxf(m_max, dot);
                float alpha = exp2f(m_max - new_max);
                float w = exp2f(dot - new_max);
                l_sum = l_sum * alpha + w;

                uint8_t vb0 = sVq[i][lane * 2];
                uint8_t vb1 = sVq[i][lane * 2 + 1];
                float wvs = w * float(sVs[i][grp]);
                __half2 vh0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)vb0, __NV_E2M1);
                __half2 vh1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)vb1, __NV_E2M1);
                float2 vf0 = __half22float2(vh0);
                float2 vf1 = __half22float2(vh1);
                a0 = fmaf(wvs, vf0.x, a0 * alpha);
                a1 = fmaf(wvs, vf0.y, a1 * alpha);
                a2 = fmaf(wvs, vf1.x, a2 * alpha);
                a3 = fmaf(wvs, vf1.y, a3 * alpha);
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (qh < n_q) {
        if constexpr (DIRECT_OUT) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
            size_t out_off = (size_t)t * (n_q * 128) + qh * 128 + lane * 4;
            if (Gate) {
                uint2 gv = *reinterpret_cast<const uint2*>(Gate + out_off);
                const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
                float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
                o0 *= 1.0f / (1.0f + expf(-gf0.x));
                o1 *= 1.0f / (1.0f + expf(-gf0.y));
                o2 *= 1.0f / (1.0f + expf(-gf1.x));
                o3 *= 1.0f / (1.0f + expf(-gf1.y));
            }
            __nv_bfloat162 res[2] = { __floats2bfloat162_rn(o0, o1), __floats2bfloat162_rn(o2, o3) };
            *reinterpret_cast<uint2*>(Out + out_off) = *reinterpret_cast<const uint2*>(res);
        } else {
            size_t base = (size_t)sp * T * n_q + (size_t)t * n_q + qh;
            if (lane == 0) { P_m[base] = m_max; P_l[base] = l_sum; }
            float* po = P_out + base * 128 + lane * 4;
            po[0] = a0; po[1] = a1; po[2] = a2; po[3] = a3;
        }
    }
}

// ---- 4b. Q-Tiled (4 queries x 8 Q heads = 32x KV reuse!) Flash-GQA Prefill for Global NVFP4 ----
__global__ void __launch_bounds__(256) flash_gqa_nvfp4_prefill_q4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const __nv_fp8_e4m3* __restrict__ K_s,
    const uint8_t* __restrict__ V_q,
    const __nv_fp8_e4m3* __restrict__ V_s,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    int T, int n_q, int n_kv, int max_seq_stride, float attn_scale_log2
) {
    constexpr int KV_TILE = 32;
    __shared__ uint8_t sKq[KV_TILE][64];
    __shared__ __nv_fp8_e4m3 sKs[KV_TILE][8];
    __shared__ uint8_t sVq[KV_TILE][64];
    __shared__ __nv_fp8_e4m3 sVs[KV_TILE][8];

    int t_base = blockIdx.x * 4;
    int q_grp = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = q_grp * 8 + warp;
    int kvh = qh / (n_q / n_kv);

    int sid = d_seq_ids ? d_seq_ids[t_base] : 0;
    int prefix_len = *d_prefix_len;
    int t_end = min(T, t_base + 4);
    int n_qt = t_end - t_base;
    int tile_kv_end = prefix_len + t_end;

    int max_kv[4];
    float q0[4], q1[4], q2[4], q3[4];
    float m_max[4], l_sum[4];
    float a0[4], a1[4], a2[4], a3[4];

    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        m_max[qt] = -1e30f; l_sum[qt] = 0.0f;
        a0[qt] = 0; a1[qt] = 0; a2[qt] = 0; a3[qt] = 0;
        q0[qt] = 0; q1[qt] = 0; q2[qt] = 0; q3[qt] = 0;
        if (qt < n_qt) {
            int t = t_base + qt;
            max_kv[qt] = prefix_len + t;
            if (qh < n_q) {
                uint2 qv = *reinterpret_cast<const uint2*>(Q + (size_t)t * (n_q * 128) + qh * 128 + lane * 4);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
                q0[qt] = f0.x * attn_scale_log2; q1[qt] = f0.y * attn_scale_log2;
                q2[qt] = f1.x * attn_scale_log2; q3[qt] = f1.y * attn_scale_log2;
            }
        } else {
            max_kv[qt] = -1;
        }
    }

    const size_t seq_base_slot = (size_t)sid * (size_t)max_seq_stride;
    const int grp = lane >> 2;

    for (int tile_start = 0; tile_start < tile_kv_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, tile_kv_end - tile_start);
        if (tid < 128) {
            int r = tid >> 2;
            int c = (tid & 3) << 4;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)(tile_start + r);
                size_t off = (phys * (size_t)n_kv + (size_t)kvh) * 64 + c;
                *reinterpret_cast<uint4*>(&sKq[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_q + off));
                if ((tid & 3) == 0) {
                    size_t soff = (phys * (size_t)n_kv + (size_t)kvh) * 8;
                    *reinterpret_cast<uint64_t*>(&sKs[r][0]) = __ldg(reinterpret_cast<const uint64_t*>(K_s + soff));
                }
            }
        } else {
            int t2 = tid - 128;
            int r = t2 >> 2;
            int c = (t2 & 3) << 4;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)(tile_start + r);
                size_t off = (phys * (size_t)n_kv + (size_t)kvh) * 64 + c;
                *reinterpret_cast<uint4*>(&sVq[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_q + off));
                if ((t2 & 3) == 0) {
                    size_t soff = (phys * (size_t)n_kv + (size_t)kvh) * 8;
                    *reinterpret_cast<uint64_t*>(&sVs[r][0]) = __ldg(reinterpret_cast<const uint64_t*>(V_s + soff));
                }
            }
        }
        __syncthreads();

        if (qh < n_q) {
            for (int i = 0; i < tile_len; ++i) {
                int kv_idx = tile_start + i;
                // Decode K and V ONCE from FP4 for all 4 query tokens!
                uint8_t kb0 = sKq[i][lane * 2];
                uint8_t kb1 = sKq[i][lane * 2 + 1];
                float ks = float(sKs[i][grp]);
                __half2 kh0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)kb0, __NV_E2M1);
                __half2 kh1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)kb1, __NV_E2M1);
                float2 kf0 = __half22float2(kh0);
                float2 kf1 = __half22float2(kh1);

                uint8_t vb0 = sVq[i][lane * 2];
                uint8_t vb1 = sVq[i][lane * 2 + 1];
                float vs = float(sVs[i][grp]);
                __half2 vh0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)vb0, __NV_E2M1);
                __half2 vh1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)vb1, __NV_E2M1);
                float2 vf0 = __half22float2(vh0);
                float2 vf1 = __half22float2(vh1);

                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    if (kv_idx <= max_kv[qt]) {
                        float dot = (q0[qt] * kf0.x + q1[qt] * kf0.y + q2[qt] * kf1.x + q3[qt] * kf1.y) * ks;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                        float nm = fmaxf(m_max[qt], dot);
                        float al = exp2f(m_max[qt] - nm);
                        float w  = exp2f(dot - nm);
                        l_sum[qt] = l_sum[qt] * al + w;
                        float wvs = w * vs;
                        a0[qt] = fmaf(wvs, vf0.x, a0[qt] * al);
                        a1[qt] = fmaf(wvs, vf0.y, a1[qt] * al);
                        a2[qt] = fmaf(wvs, vf1.x, a2[qt] * al);
                        a3[qt] = fmaf(wvs, vf1.y, a3[qt] * al);
                        m_max[qt] = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qh < n_q) {
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            if (qt < n_qt) {
                int t = t_base + qt;
                float inv_l = (l_sum[qt] > 0.0f) ? (1.0f / l_sum[qt]) : 0.0f;
                float o0 = a0[qt] * inv_l, o1 = a1[qt] * inv_l, o2 = a2[qt] * inv_l, o3 = a3[qt] * inv_l;
                size_t out_off = (size_t)t * (n_q * 128) + qh * 128 + lane * 4;
                if (Gate) {
                    uint2 gv = *reinterpret_cast<const uint2*>(Gate + out_off);
                    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    float2 gf0 = __bfloat1622float2(gb[0]), gf1 = __bfloat1622float2(gb[1]);
                    o0 *= 1.0f / (1.0f + expf(-gf0.x));
                    o1 *= 1.0f / (1.0f + expf(-gf0.y));
                    o2 *= 1.0f / (1.0f + expf(-gf1.x));
                    o3 *= 1.0f / (1.0f + expf(-gf1.y));
                }
                __nv_bfloat162 res[2] = { __floats2bfloat162_rn(o0, o1), __floats2bfloat162_rn(o2, o3) };
                *reinterpret_cast<uint2*>(Out + out_off) = *reinterpret_cast<const uint2*>(res);
            }
        }
    }
}

// ---- 5. Fused Post-Norm + Residual Add (+ optional 2-way or 4-way TP partial sum!) ----
// Single-pass uint4 (8x BF16) register-cached path for hidden <= 8192 (Muse-Glimmer hidden=6656)!
// Eliminates 104 second-pass DRAM reads and turns scalar loads into 16-byte coalesced vector loads!
__global__ void __launch_bounds__(256) fused_tp_post_norm_residual_kernel(
    __nv_bfloat16* __restrict__ H,           // [T, H] residual stream (updated in-place!)
    const __nv_bfloat16* __restrict__ X0,    // [T, H] local partial
    const __nv_bfloat16* __restrict__ X1,    // nullable peer 1 partial
    const __nv_bfloat16* __restrict__ X2,    // nullable peer 2 partial
    const __nv_bfloat16* __restrict__ X3,    // nullable peer 3 partial
    const __nv_bfloat16* __restrict__ W,     // [H] centered norm weight (1 + w)
    int T, int hidden, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    size_t row = (size_t)t * hidden;
    __nv_bfloat16* h_row = H + row;
    const __nv_bfloat16* x0 = X0 + row;
    const __nv_bfloat16* x1 = X1 ? (X1 + row) : nullptr;
    const __nv_bfloat16* x2 = X2 ? (X2 + row) : nullptr;
    const __nv_bfloat16* x3 = X3 ? (X3 + row) : nullptr;

    __shared__ float smem[32];
    if (hidden <= 8192 && (hidden & 7) == 0) {
        int n8 = hidden >> 3;
        float vals[4][8];
        int cnt = 0;
        float sum_sq = 0.0f;
        const uint4* x0_4 = reinterpret_cast<const uint4*>(x0);
        const uint4* x1_4 = reinterpret_cast<const uint4*>(x1);
        const uint4* x2_4 = reinterpret_cast<const uint4*>(x2);
        const uint4* x3_4 = reinterpret_cast<const uint4*>(x3);
        for (int vi = threadIdx.x; vi < n8; vi += 256) {
            uint4 u0 = x0_4[vi];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            uint4 u1 = x1 ? x1_4[vi] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            uint4 u2 = x2 ? x2_4[vi] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
            uint4 u3 = x3 ? x3_4[vi] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b0[j]);
                if (x1) { float2 f1 = __bfloat1622float2(b1[j]); f.x += f1.x; f.y += f1.y; }
                if (x2) { float2 f2 = __bfloat1622float2(b2[j]); f.x += f2.x; f.y += f2.y; }
                if (x3) { float2 f3 = __bfloat1622float2(b3[j]); f.x += f3.x; f.y += f3.y; }
                __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x, f.y);
                float2 fr = __bfloat1622float2(r2);
                vals[cnt][2 * j]     = fr.x;
                vals[cnt][2 * j + 1] = fr.y;
                sum_sq = fmaf(fr.x, fr.x, fmaf(fr.y, fr.y, sum_sq));
            }
            cnt++;
        }
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (lane == 0) smem[0] = rsqrtf(val / (float)hidden + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];
        uint4* h_4 = reinterpret_cast<uint4*>(h_row);
        const uint4* w_4 = reinterpret_cast<const uint4*>(W);
        int c = 0;
        for (int vi = threadIdx.x; vi < n8; vi += 256) {
            uint4 wu = w_4[vi];
            uint4 hu = h_4[vi];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
            __nv_bfloat162 out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 hf = __bfloat1622float2(hb[j]);
                float n0 = __bfloat162float(__float2bfloat16(vals[c][2 * j]     * inv_rms * (1.0f + wf.x)));
                float n1 = __bfloat162float(__float2bfloat16(vals[c][2 * j + 1] * inv_rms * (1.0f + wf.y)));
                out[j] = __floats2bfloat162_rn(hf.x + n0, hf.y + n1);
            }
            h_4[vi] = *reinterpret_cast<const uint4*>(out);
            c++;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = __bfloat162float(x0[i]);
        if (x1) v += __bfloat162float(x1[i]);
        if (x2) v += __bfloat162float(x2[i]);
        if (x3) v += __bfloat162float(x3[i]);
        v = __bfloat162float(__float2bfloat16(v));
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) smem[0] = rsqrtf(val / (float)hidden + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = __bfloat162float(x0[i]);
        if (x1) v += __bfloat162float(x1[i]);
        if (x2) v += __bfloat162float(x2[i]);
        if (x3) v += __bfloat162float(x3[i]);
        v = __bfloat162float(__float2bfloat16(v));
        float normed = __bfloat162float(__float2bfloat16(v * inv_rms * (1.0f + __bfloat162float(W[i]))));
        h_row[i] = __float2bfloat16(__bfloat162float(h_row[i]) + normed);
    }
}

// ---- 4c. Blackwell Tensor-Core (m16n8k16 BF16) Flash-GQA Prefill (64x KV reuse!) ----
__device__ __forceinline__ void tc_mma_m16n8k16_bf16(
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

__device__ __forceinline__ uint32_t tc_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Tensor-Core Flash-GQA Prefill for SWA Ring-Buffer BF16 (8 query tokens x 8 Q-heads = 64x KV reuse!)
__global__ void __launch_bounds__(128) flash_gqa_tc_swa_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    const int* __restrict__ pos_ids,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    const int* __restrict__ d_seq_prefix_lens,
    const int* __restrict__ d_seq_local_idx,
    int T, int n_q, int n_kv, int sliding_window, float scale_log2
) {
    constexpr int Q_TOKS = 8;
    constexpr int KV_TILE = 32;
    __shared__ __nv_bfloat16 sQ[64][128];
    __shared__ __nv_bfloat16 sK[KV_TILE][136];
    __shared__ __nv_bfloat16 sV[KV_TILE][136];

    int t_base = blockIdx.x * Q_TOKS;
    int q_grp = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int ti  = lane & 3;

    int sid = d_seq_ids ? d_seq_ids[t_base] : 0;
    int prefix_len = d_seq_prefix_lens ? d_seq_prefix_lens[t_base] : *d_prefix_len;
    int loc_base = d_seq_local_idx ? d_seq_local_idx[t_base] : t_base;
    int t_end = min(T, t_base + Q_TOKS);
    int n_qt = t_end - t_base;
    int qh_base = q_grp * 8;
    int kvh = qh_base / (n_q / n_kv);

    int p_first = pos_ids[t_base];
    int tile_kv_start = (sliding_window > 0) ? max(0, p_first - sliding_window + 1) : 0;
    int tile_kv_end = prefix_len + loc_base + n_qt;

    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 4;
        int c = (idx & 15) << 3;
        int tok_o = r >> 3;
        int qh_o  = r & 7;
        if (tok_o < n_qt) {
            uint4 qv = *reinterpret_cast<const uint4*>(
                Q + (size_t)(t_base + tok_o) * (n_q * 128) + (qh_base + qh_o) * 128 + c
            );
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __nv_bfloat162 out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(qb[j]);
                out[j] = __floats2bfloat162_rn(f.x * scale_log2, f.y * scale_log2);
            }
            *reinterpret_cast<uint4*>(&sQ[r][c]) = *reinterpret_cast<const uint4*>(out);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int row0 = warp * 16 + grp;
    int row1 = row0 + 8;
    int tok0 = row0 >> 3;
    int tok1 = row1 >> 3;
    int max_kv0 = (tok0 < n_qt) ? (prefix_len + loc_base + tok0) : -1;
    int max_kv1 = (tok1 < n_qt) ? (prefix_len + loc_base + tok1) : -1;
    int win0 = (tok0 < n_qt && sliding_window > 0) ? max(0, pos_ids[t_base + tok0] - sliding_window + 1) : 0;
    int win1 = (tok1 < n_qt && sliding_window > 0) ? max(0, pos_ids[t_base + tok1] - sliding_window + 1) : 0;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0; o1[d] = 0; o2[d] = 0; o3[d] = 0; }

    const size_t kv_stride = (size_t)n_kv * 128;
    const size_t seq_base_slot = (size_t)sid * SWA_RING_CAP;

    for (int tile_start = tile_kv_start; tile_start < tile_kv_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, tile_kv_end - tile_start);
        // 32 rows * 16 uint4 = 512 loads -> 4 per thread for K and 4 for V
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = it * 128 + tid;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)((tile_start + r) & SWA_RING_MASK);
                size_t off = phys * kv_stride + (size_t)kvh * 128 + c;
                *reinterpret_cast<uint4*>(&sK[r][c]) = __ldg(reinterpret_cast<const uint4*>(K_cache + off));
                *reinterpret_cast<uint4*>(&sV[r][c]) = __ldg(reinterpret_cast<const uint4*>(V_cache + off));
            } else {
                *reinterpret_cast<uint4*>(&sK[r][c]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sV[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_col = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[row0][k_col + ti * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[row1][k_col + ti * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[row0][k_col + 8 + ti * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[row1][k_col + 8 + ti * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kr = nt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kr][k_col + ti * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kr][k_col + 8 + ti * 2]);
                tc_mma_m16n8k16_bf16(s0[nt], s1[nt], s2[nt], s3[nt], a0, a1, a2, a3, b0, b1);
            }
        }

        float rmax0 = -1e30f, rmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = tile_start + nt * 8 + ti * 2;
            int c1 = c0 + 1;
            if (c0 < win0 || c0 > max_kv0) s0[nt] = -1e30f;
            if (c1 < win0 || c1 > max_kv0) s1[nt] = -1e30f;
            if (c0 < win1 || c0 > max_kv1) s2[nt] = -1e30f;
            if (c1 < win1 || c1 > max_kv1) s3[nt] = -1e30f;
            rmax0 = fmaxf(rmax0, fmaxf(s0[nt], s1[nt]));
            rmax1 = fmaxf(rmax1, fmaxf(s2[nt], s3[nt]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float nm0 = fmaxf(m0, rmax0), nm1 = fmaxf(m1, rmax1);
        float al0 = (m0 > -1e29f) ? exp2f(m0 - nm0) : 0.0f;
        float al1 = (m1 > -1e29f) ? exp2f(m1 - nm1) : 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[d] *= al0; o1[d] *= al0;
            o2[d] *= al1; o3[d] *= al1;
        }
        float rsum0 = 0.0f, rsum1 = 0.0f;
        uint32_t pA0[2], pA1[2], pA2[2], pA3[2];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int n0 = kt * 2, n1 = kt * 2 + 1;
            float e00 = (s0[n0] > -1e29f) ? exp2f(s0[n0] - nm0) : 0.0f;
            float e01 = (s1[n0] > -1e29f) ? exp2f(s1[n0] - nm0) : 0.0f;
            float e02 = (s0[n1] > -1e29f) ? exp2f(s0[n1] - nm0) : 0.0f;
            float e03 = (s1[n1] > -1e29f) ? exp2f(s1[n1] - nm0) : 0.0f;
            rsum0 += e00 + e01 + e02 + e03;

            float e10 = (s2[n0] > -1e29f) ? exp2f(s2[n0] - nm1) : 0.0f;
            float e11 = (s3[n0] > -1e29f) ? exp2f(s3[n0] - nm1) : 0.0f;
            float e12 = (s2[n1] > -1e29f) ? exp2f(s2[n1] - nm1) : 0.0f;
            float e13 = (s3[n1] > -1e29f) ? exp2f(s3[n1] - nm1) : 0.0f;
            rsum1 += e10 + e11 + e12 + e13;

            pA0[kt] = tc_pack_bf16x2(e00, e01);
            pA1[kt] = tc_pack_bf16x2(e10, e11);
            pA2[kt] = tc_pack_bf16x2(e02, e03);
            pA3[kt] = tc_pack_bf16x2(e12, e13);
        }
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        l0 = l0 * al0 + rsum0;
        l1 = l1 * al1 + rsum1;
        m0 = nm0; m1 = nm1;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kr0 = kt * 16 + ti * 2;
            int kr1 = kr0 + 8;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col = dt * 8 + grp;
                __nv_bfloat162 bv0 = __halves2bfloat162(sV[kr0][col], sV[kr0 + 1][col]);
                __nv_bfloat162 bv1 = __halves2bfloat162(sV[kr1][col], sV[kr1 + 1][col]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                tc_mma_m16n8k16_bf16(o0[dt], o1[dt], o2[dt], o3[dt], pA0[kt], pA1[kt], pA2[kt], pA3[kt], b0, b1);
            }
        }
        __syncthreads();
    }

    auto write_row = [&](int r, float inv_l, float* r_o0, float* r_o1) {
        int tok_o = r >> 3;
        int qh_o  = r & 7;
        if (tok_o >= n_qt) return;
        size_t base = (size_t)(t_base + tok_o) * (n_q * 128) + (qh_base + qh_o) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c0 = dt * 8 + ti * 2;
            float v0 = r_o0[dt] * inv_l;
            float v1 = r_o1[dt] * inv_l;
            if (Gate) {
                float g0 = __bfloat162float(Gate[base + c0]);
                float g1 = __bfloat162float(Gate[base + c0 + 1]);
                v0 *= 1.0f / (1.0f + expf(-g0));
                v1 *= 1.0f / (1.0f + expf(-g1));
            }
            __nv_bfloat162 res = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(Out + base + c0) = *reinterpret_cast<const uint32_t*>(&res);
        }
    };
    write_row(row0, (l0 > 0.0f) ? (1.0f / l0) : 0.0f, o0, o1);
    write_row(row1, (l1 > 0.0f) ? (1.0f / l1) : 0.0f, o2, o3);
}

// Tensor-Core Flash-GQA Prefill for Global NVFP4 (8 query tokens x 8 Q-heads = 64x KV reuse, 35+ TFLOPS at 120k!)
__global__ void __launch_bounds__(128) flash_gqa_tc_nvfp4_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const __nv_fp8_e4m3* __restrict__ K_s,
    const uint8_t* __restrict__ V_q,
    const __nv_fp8_e4m3* __restrict__ V_s,
    const __nv_bfloat16* __restrict__ Gate,
    __nv_bfloat16* __restrict__ Out,
    const int* __restrict__ d_prefix_len,
    const int* __restrict__ d_seq_ids,
    const int* __restrict__ d_seq_prefix_lens,
    const int* __restrict__ d_seq_local_idx,
    int T, int n_q, int n_kv, int max_seq_stride, float scale_log2
) {
    constexpr int Q_TOKS = 8;
    constexpr int KV_TILE = 32;
    __shared__ __nv_bfloat16 sQ[64][128];
    __shared__ __nv_bfloat16 sK[KV_TILE][136];
    __shared__ __nv_bfloat16 sV[KV_TILE][136];

    int t_base = blockIdx.x * Q_TOKS;
    int q_grp = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int ti  = lane & 3;

    int sid = d_seq_ids ? d_seq_ids[t_base] : 0;
    int prefix_len = d_seq_prefix_lens ? d_seq_prefix_lens[t_base] : *d_prefix_len;
    int loc_base = d_seq_local_idx ? d_seq_local_idx[t_base] : t_base;
    int t_end = min(T, t_base + Q_TOKS);
    int n_qt = t_end - t_base;
    int kv_end = prefix_len + loc_base + n_qt;
    int qh_base = q_grp * 8;
    int kvh = qh_base / (n_q / n_kv);
    const size_t seq_base_slot = (size_t)sid * (size_t)max_seq_stride;

    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 4;
        int c = (idx & 15) << 3;
        int tok_o = r >> 3;
        int qh_o  = r & 7;
        if (tok_o < n_qt) {
            uint4 qv = *reinterpret_cast<const uint4*>(
                Q + (size_t)(t_base + tok_o) * (n_q * 128) + (qh_base + qh_o) * 128 + c
            );
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __nv_bfloat162 out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(qb[j]);
                out[j] = __floats2bfloat162_rn(f.x * scale_log2, f.y * scale_log2);
            }
            *reinterpret_cast<uint4*>(&sQ[r][c]) = *reinterpret_cast<const uint4*>(out);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int row0 = warp * 16 + grp;
    int row1 = row0 + 8;
    int max_kv0 = ((row0 >> 3) < n_qt) ? (prefix_len + loc_base + (row0 >> 3)) : -1;
    int max_kv1 = ((row1 >> 3) < n_qt) ? (prefix_len + loc_base + (row1 >> 3)) : -1;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0; o1[d] = 0; o2[d] = 0; o3[d] = 0; }

    for (int tile_start = 0; tile_start < kv_end; tile_start += KV_TILE) {
        int tile_len = min(KV_TILE, kv_end - tile_start);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int g_idx = it * 128 + tid;
            int r = g_idx >> 3;
            int g = g_idx & 7;
            if (r < tile_len) {
                size_t phys = seq_base_slot + (size_t)(tile_start + r);
                size_t qb = (phys * (size_t)n_kv + (size_t)kvh) * 64 + g * 8;
                size_t sb = (phys * (size_t)n_kv + (size_t)kvh) * 8 + g;
                {
                    float ks = float(K_s[sb]);
                    uint2 wv = __ldg(reinterpret_cast<const uint2*>(K_q + qb));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    __nv_bfloat162 out[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)wb[i], __NV_E2M1);
                        float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                        out[i] = __floats2bfloat162_rn(fv.x * ks, fv.y * ks);
                    }
                    *reinterpret_cast<uint4*>(&sK[r][g * 16])     = *reinterpret_cast<const uint4*>(&out[0]);
                    *reinterpret_cast<uint4*>(&sK[r][g * 16 + 8]) = *reinterpret_cast<const uint4*>(&out[4]);
                }
                {
                    float vs = float(V_s[sb]);
                    uint2 wv = __ldg(reinterpret_cast<const uint2*>(V_q + qb));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    __nv_bfloat162 out[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)wb[i], __NV_E2M1);
                        float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                        out[i] = __floats2bfloat162_rn(fv.x * vs, fv.y * vs);
                    }
                    *reinterpret_cast<uint4*>(&sV[r][g * 16])     = *reinterpret_cast<const uint4*>(&out[0]);
                    *reinterpret_cast<uint4*>(&sV[r][g * 16 + 8]) = *reinterpret_cast<const uint4*>(&out[4]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sK[r][g * 16])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sK[r][g * 16 + 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sV[r][g * 16])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sV[r][g * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_col = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[row0][k_col + ti * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[row1][k_col + ti * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[row0][k_col + 8 + ti * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[row1][k_col + 8 + ti * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kr = nt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kr][k_col + ti * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kr][k_col + 8 + ti * 2]);
                tc_mma_m16n8k16_bf16(s0[nt], s1[nt], s2[nt], s3[nt], a0, a1, a2, a3, b0, b1);
            }
        }

        float rmax0 = -1e30f, rmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = tile_start + nt * 8 + ti * 2;
            int c1 = c0 + 1;
            if (c0 > max_kv0) s0[nt] = -1e30f;
            if (c1 > max_kv0) s1[nt] = -1e30f;
            if (c0 > max_kv1) s2[nt] = -1e30f;
            if (c1 > max_kv1) s3[nt] = -1e30f;
            rmax0 = fmaxf(rmax0, fmaxf(s0[nt], s1[nt]));
            rmax1 = fmaxf(rmax1, fmaxf(s2[nt], s3[nt]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float nm0 = fmaxf(m0, rmax0), nm1 = fmaxf(m1, rmax1);
        float al0 = (m0 > -1e29f) ? exp2f(m0 - nm0) : 0.0f;
        float al1 = (m1 > -1e29f) ? exp2f(m1 - nm1) : 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o0[d] *= al0; o1[d] *= al0;
            o2[d] *= al1; o3[d] *= al1;
        }
        float rsum0 = 0.0f, rsum1 = 0.0f;
        uint32_t pA0[2], pA1[2], pA2[2], pA3[2];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int n0 = kt * 2, n1 = kt * 2 + 1;
            float e00 = (s0[n0] > -1e29f) ? exp2f(s0[n0] - nm0) : 0.0f;
            float e01 = (s1[n0] > -1e29f) ? exp2f(s1[n0] - nm0) : 0.0f;
            float e02 = (s0[n1] > -1e29f) ? exp2f(s0[n1] - nm0) : 0.0f;
            float e03 = (s1[n1] > -1e29f) ? exp2f(s1[n1] - nm0) : 0.0f;
            rsum0 += e00 + e01 + e02 + e03;

            float e10 = (s2[n0] > -1e29f) ? exp2f(s2[n0] - nm1) : 0.0f;
            float e11 = (s3[n0] > -1e29f) ? exp2f(s3[n0] - nm1) : 0.0f;
            float e12 = (s2[n1] > -1e29f) ? exp2f(s2[n1] - nm1) : 0.0f;
            float e13 = (s3[n1] > -1e29f) ? exp2f(s3[n1] - nm1) : 0.0f;
            rsum1 += e10 + e11 + e12 + e13;

            pA0[kt] = tc_pack_bf16x2(e00, e01);
            pA1[kt] = tc_pack_bf16x2(e10, e11);
            pA2[kt] = tc_pack_bf16x2(e02, e03);
            pA3[kt] = tc_pack_bf16x2(e12, e13);
        }
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        l0 = l0 * al0 + rsum0;
        l1 = l1 * al1 + rsum1;
        m0 = nm0; m1 = nm1;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kr0 = kt * 16 + ti * 2;
            int kr1 = kr0 + 8;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col = dt * 8 + grp;
                __nv_bfloat162 bv0 = __halves2bfloat162(sV[kr0][col], sV[kr0 + 1][col]);
                __nv_bfloat162 bv1 = __halves2bfloat162(sV[kr1][col], sV[kr1 + 1][col]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                tc_mma_m16n8k16_bf16(o0[dt], o1[dt], o2[dt], o3[dt], pA0[kt], pA1[kt], pA2[kt], pA3[kt], b0, b1);
            }
        }
        __syncthreads();
    }

    auto write_row = [&](int r, float inv_l, float* r_o0, float* r_o1) {
        int tok_o = r >> 3;
        int qh_o  = r & 7;
        if (tok_o >= n_qt) return;
        size_t base = (size_t)(t_base + tok_o) * (n_q * 128) + (qh_base + qh_o) * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c0 = dt * 8 + ti * 2;
            float v0 = r_o0[dt] * inv_l;
            float v1 = r_o1[dt] * inv_l;
            if (Gate) {
                float g0 = __bfloat162float(Gate[base + c0]);
                float g1 = __bfloat162float(Gate[base + c0 + 1]);
                v0 *= 1.0f / (1.0f + expf(-g0));
                v1 *= 1.0f / (1.0f + expf(-g1));
            }
            __nv_bfloat162 res = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(Out + base + c0) = *reinterpret_cast<const uint32_t*>(&res);
        }
    };
    write_row(row0, (l0 > 0.0f) ? (1.0f / l0) : 0.0f, o0, o1);
    write_row(row1, (l1 > 0.0f) ? (1.0f / l1) : 0.0f, o2, o3);
}

// ---- 5b. Multi-Rank UMA GPU BF16 Reduce + Fan-out Kernels (TP3 Hub/Star & TP4 Switch!) ----
__global__ void add3_bf16_broadcast_kernel(
    __nv_bfloat16* __restrict__ local_io,
    const __nv_bfloat16* __restrict__ rx1,
    const __nv_bfloat16* __restrict__ rx2,
    __nv_bfloat16* __restrict__ tx1,
    __nv_bfloat16* __restrict__ tx2,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float s = __bfloat162float(local_io[i]) + __bfloat162float(rx1[i]) + __bfloat162float(rx2[i]);
        __nv_bfloat16 b = __float2bfloat16(s);
        local_io[i] = b;
        if (tx1) tx1[i] = b;
        if (tx2) tx2[i] = b;
    }
}

__global__ void add4_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ local_io,
    const __nv_bfloat16* __restrict__ rx1,
    const __nv_bfloat16* __restrict__ rx2,
    const __nv_bfloat16* __restrict__ rx3,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float s = __bfloat162float(local_io[i]) + __bfloat162float(rx1[i]) + __bfloat162float(rx2[i]);
        if (rx3) s += __bfloat162float(rx3[i]);
        local_io[i] = __float2bfloat16(s);
    }
}

__global__ void broadcast3_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst0,
    __nv_bfloat16* __restrict__ dst1,
    __nv_bfloat16* __restrict__ dst2,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        __nv_bfloat16 v = src[i];
        if (dst0) dst0[i] = v;
        if (dst1) dst1[i] = v;
        if (dst2) dst2[i] = v;
    }
}

extern "C" void spark_launch_qk_norm_rope_kv_write_swa_v3(
    void* Q, const void* K_in, const void* V_in, void* K_cache, void* V_cache,
    const int* pos_ids, const int* slot_ids, const int* seq_ids,
    int T, int n_q, int n_kv, float qk_scale_factor, float eps, float rope_theta, cudaStream_t stream
) {
    qk_norm_rope_kv_write_swa_v3_kernel<<<dim3(T, n_q + n_kv), 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const __nv_bfloat16*>(V_in),
        reinterpret_cast<__nv_bfloat16*>(K_cache),
        reinterpret_cast<__nv_bfloat16*>(V_cache),
        pos_ids, slot_ids, seq_ids, T, n_q, n_kv, qk_scale_factor, eps, rope_theta
    );
}

extern "C" void spark_launch_qk_norm_kv_write_nvfp4_v3(
    void* Q, const void* K_in, const void* V_in,
    uint8_t* K_q, void* K_s, uint8_t* V_q, void* V_s,
    const int* slot_ids, const int* seq_ids,
    int T, int n_q, int n_kv, int max_seq_stride, float qk_scale_factor, float eps, cudaStream_t stream
) {
    qk_norm_kv_write_nvfp4_v3_kernel<<<dim3(T, n_q + n_kv), 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const __nv_bfloat16*>(V_in),
        K_q, reinterpret_cast<__nv_fp8_e4m3*>(K_s),
        V_q, reinterpret_cast<__nv_fp8_e4m3*>(V_s),
        slot_ids, seq_ids, T, n_q, n_kv, max_seq_stride, qk_scale_factor, eps
    );
}

extern "C" void spark_launch_flash_gqa_swa_v3(
    const void* Q, const void* K_cache, const void* V_cache, const void* Gate, void* Out,
    const int* pos_ids, const uint32_t* tree_mask, const int* d_prefix_len,
    const int* d_seq_ids, const int* d_seq_prefix_lens, const int* d_seq_local_idx,
    int T, int n_q, int n_kv, int sliding_window, float attn_scale, cudaStream_t stream
) {
    float scale_log2 = attn_scale * 1.4426950408889634f;
    if (T <= 32 || (d_seq_prefix_lens != nullptr && T <= 128)) {
        ensure_v3_fgqa_workspace();
        int sp = (T <= 32) ? 4 : 2;
        flash_gqa_swa_v3_kernel<false><<<dim3(T, n_q / 8, sp), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K_cache),
            reinterpret_cast<const __nv_bfloat16*>(V_cache),
            nullptr, nullptr, g_v3_out, g_v3_m, g_v3_l,
            pos_ids, tree_mask, d_prefix_len, d_seq_ids, d_seq_prefix_lens, d_seq_local_idx,
            T, n_q, n_kv, sliding_window, scale_log2, sp
        );
        flash_gqa_merge_v3_kernel<<<dim3(T, n_q), 128, 0, stream>>>(
            g_v3_out, g_v3_m, g_v3_l,
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            T, n_q, sp
        );
    } else if ((n_q & 7) == 0 && (n_q % n_kv) == 0 && (n_q / n_kv) >= 8) {
        flash_gqa_tc_swa_prefill_kernel<<<dim3((T + 7) / 8, n_q / 8), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K_cache),
            reinterpret_cast<const __nv_bfloat16*>(V_cache),
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            pos_ids, d_prefix_len, d_seq_ids, d_seq_prefix_lens, d_seq_local_idx, T, n_q, n_kv, sliding_window, scale_log2
        );
    } else {
        flash_gqa_swa_prefill_q4_kernel<<<dim3((T + 3) / 4, n_q / 8), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K_cache),
            reinterpret_cast<const __nv_bfloat16*>(V_cache),
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            pos_ids, d_prefix_len, d_seq_ids, T, n_q, n_kv, sliding_window, scale_log2
        );
    }
}

extern "C" void spark_launch_flash_gqa_nvfp4_v3(
    const void* Q, const uint8_t* K_q, const void* K_s, const uint8_t* V_q, const void* V_s,
    const void* Gate, void* Out,
    const uint32_t* tree_mask, const int* d_prefix_len,
    const int* d_seq_ids, const int* d_seq_prefix_lens, const int* d_seq_local_idx,
    int T, int n_q, int n_kv, int max_seq_stride, float attn_scale, cudaStream_t stream
) {
    float scale_log2 = attn_scale * 1.4426950408889634f;
    if (T <= 32 || (d_seq_prefix_lens != nullptr && T <= 128)) {
        ensure_v3_fgqa_workspace();
        int sp = (T <= 32) ? 16 : 8; // High SM occupancy on GB10 for both solo and batched multi-user decode!
        flash_gqa_nvfp4_v3_kernel<false><<<dim3(T, n_q / 8, sp), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            K_q, reinterpret_cast<const __nv_fp8_e4m3*>(K_s),
            V_q, reinterpret_cast<const __nv_fp8_e4m3*>(V_s),
            nullptr, nullptr, g_v3_out, g_v3_m, g_v3_l,
            tree_mask, d_prefix_len, d_seq_ids, d_seq_prefix_lens, d_seq_local_idx,
            T, n_q, n_kv, max_seq_stride, scale_log2, sp
        );
        flash_gqa_merge_v3_kernel<<<dim3(T, n_q), 128, 0, stream>>>(
            g_v3_out, g_v3_m, g_v3_l,
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            T, n_q, sp
        );
    } else if ((n_q & 7) == 0 && (n_q % n_kv) == 0 && (n_q / n_kv) >= 8) {
        flash_gqa_tc_nvfp4_prefill_kernel<<<dim3((T + 7) / 8, n_q / 8), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            K_q, reinterpret_cast<const __nv_fp8_e4m3*>(K_s),
            V_q, reinterpret_cast<const __nv_fp8_e4m3*>(V_s),
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            d_prefix_len, d_seq_ids, d_seq_prefix_lens, d_seq_local_idx, T, n_q, n_kv, max_seq_stride, scale_log2
        );
    } else {
        flash_gqa_nvfp4_prefill_q4_kernel<<<dim3((T + 3) / 4, n_q / 8), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            K_q, reinterpret_cast<const __nv_fp8_e4m3*>(K_s),
            V_q, reinterpret_cast<const __nv_fp8_e4m3*>(V_s),
            reinterpret_cast<const __nv_bfloat16*>(Gate),
            reinterpret_cast<__nv_bfloat16*>(Out),
            d_prefix_len, d_seq_ids, T, n_q, n_kv, max_seq_stride, scale_log2
        );
    }
}

extern "C" void spark_launch_fused_tp_post_norm_residual(
    void* H, const void* X0, const void* X1, const void* X2, const void* X3,
    const void* W, int T, int hidden, float eps, cudaStream_t stream
) {
    fused_tp_post_norm_residual_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(H),
        reinterpret_cast<const __nv_bfloat16*>(X0),
        reinterpret_cast<const __nv_bfloat16*>(X1),
        reinterpret_cast<const __nv_bfloat16*>(X2),
        reinterpret_cast<const __nv_bfloat16*>(X3),
        reinterpret_cast<const __nv_bfloat16*>(W),
        T, hidden, eps
    );
}

extern "C" void spark_launch_add3_bf16_broadcast(
    void* local_io, const void* rx1, const void* rx2, void* tx1, void* tx2, int n, cudaStream_t stream
) {
    int blocks = (n + 255) / 256;
    add3_bf16_broadcast_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(local_io),
        reinterpret_cast<const __nv_bfloat16*>(rx1),
        reinterpret_cast<const __nv_bfloat16*>(rx2),
        reinterpret_cast<__nv_bfloat16*>(tx1),
        reinterpret_cast<__nv_bfloat16*>(tx2),
        n
    );
}

extern "C" void spark_launch_add4_bf16_inplace(
    void* local_io, const void* rx1, const void* rx2, const void* rx3, int n, cudaStream_t stream
) {
    int blocks = (n + 255) / 256;
    add4_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(local_io),
        reinterpret_cast<const __nv_bfloat16*>(rx1),
        reinterpret_cast<const __nv_bfloat16*>(rx2),
        reinterpret_cast<const __nv_bfloat16*>(rx3),
        n
    );
}

extern "C" void spark_launch_broadcast3_bf16(
    const void* src, void* dst0, void* dst1, void* dst2, int n, cudaStream_t stream
) {
    int blocks = (n + 255) / 256;
    broadcast3_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<__nv_bfloat16*>(dst0),
        reinterpret_cast<__nv_bfloat16*>(dst1),
        reinterpret_cast<__nv_bfloat16*>(dst2),
        n
    );
}
