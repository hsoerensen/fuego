// ============================================================================
// Fuego Native Blackwell (sm_121a) FITQ2 Trellis + Walsh-Hadamard Engine
//
// Spec-conformant implementation of FITQ 1.0 (Fewest-Instruction Trellis
// Quantization, Morrowmake, Apache-2.0 reference decoder):
//   - All 7 code types: t2, t2p5, t3 (SyAv monolithic) and
//     t3p5, t4, t5, t6 (Q2/Q3 split-trellis with planar fine bits)
//   - O(1) __funnelshift_l tail-biting ring extraction (zero LUT, zero branch)
//   - Native Blackwell dp4a.u32.s32 INT8x4 dot-product GEMV/small-T GEMM
//     for 2.0 / 2.5 / 3.0 / 4.0 bpw weights (1.25 instructions/weight on t2!)
//   - Fused Sylvester Walsh-Hadamard rotation (rot_in 1..4096) + sign flip +
//     dynamic A8 per-token quantization, and output inverse rotation (1..128)
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Code type IDs matching Rust FFI enum FitqCode
static constexpr int FITQ_T2   = 0;
static constexpr int FITQ_T2P5 = 1;
static constexpr int FITQ_T3   = 2;
static constexpr int FITQ_T3P5 = 3;
static constexpr int FITQ_T4   = 4;
static constexpr int FITQ_T5   = 5;
static constexpr int FITQ_T6   = 6;

__device__ __constant__ uint32_t c_syav_k[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
__device__ __constant__ uint32_t c_fitq_k0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ uint32_t c_fitq_k1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

// Native PTX unsigned-byte x signed-byte 4-way dot product accumulate:
// acc += sum_{i=0..3} ((uint8_t)q4_i) * ((int8_t)a4_i)
// Non-volatile asm so nvcc freely pipelines loads and dp4a on Blackwell!
__device__ __forceinline__ int32_t dp4a_u8_s8(uint32_t q4, uint32_t a4, int32_t acc) {
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(q4), "r"(a4), "r"(acc));
    return out;
}

// 3-instruction SyAv decoder for t2, t2p5, t3 (4 uint8 values packed in u32).
__device__ __forceinline__ uint32_t fitq_word_syav(uint32_t x, int phase) {
    uint32_t r1 = x * c_syav_k[phase & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

// Coarse Q2 (t3p5) and Q3 (t4, t5, t6) SWAR kernels.
__device__ __forceinline__ uint32_t fitq_coarse_q2(uint32_t x, int phase) {
    uint32_t a = x * c_fitq_k0[phase & 3];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_coarse_q3(uint32_t x, int phase) {
    uint32_t a = x * c_fitq_k0[phase & 3];
    uint32_t b = x * c_fitq_k1[phase & 3];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

// Planar fine bits extractor for split-trellis codes (f = 2, 3, 4).
__device__ __forceinline__ uint32_t fitq_fine_word(const uint32_t* __restrict__ wf, int t, int f_bits) {
    if (f_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        int g = t >> 3;
        int s = t & 7;
        uint32_t u0 = wf[3 * g + 0];
        uint32_t u1 = wf[3 * g + 1];
        uint32_t u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// General circular MSB-first bit-window extractor (handles both aligned 256-tiles
// and arbitrary 32*m short rings with pad bits).
__device__ __forceinline__ uint32_t fitq_window_general(
    const uint32_t* __restrict__ w,
    int B,
    int e,
    int L
) {
    int start = (e - L) % B;
    if (start < 0) start += B;
    if ((B & 31) == 0) {
        int nw = B >> 5;
        int wi0 = start >> 5;
        int off = start & 31;
        int wi1 = wi0 + 1;
        if (wi1 >= nw) wi1 = 0;
        uint32_t full = __funnelshift_l(w[wi1], w[wi0], off);
        return (L == 32) ? full : (full >> (32 - L));
    }
    // General short-ring fallback (handles non-multiple-of-32 B wrap cleanly)
    uint32_t s = 0u;
    for (int i = 0; i < L; ++i) {
        int pos = start + i;
        if (pos >= B) pos -= B;
        uint32_t bit = (w[pos >> 5] >> (31 - (pos & 31))) & 1u;
        s = (s << 1) | bit;
    }
    return s;
}

// Fast O(1) window extractor for 16x16 tiles where B is a compile-time multiple of 32.
template <int W_WORDS, int KS, int L_BITS>
__device__ __forceinline__ uint32_t fitq_window_tile(
    const uint32_t* __restrict__ w,
    int t
) {
    constexpr int B = 64 * KS;
    int start = (t + 1) * KS - L_BITS;
    if (start < 0) start += B;
    int wi0 = start >> 5;
    int off = start & 31;
    int wi1 = (wi0 + 1 == W_WORDS) ? 0 : (wi0 + 1);
    uint32_t full = __funnelshift_l(w[wi1], w[wi0], off);
    return (L_BITS == 32) ? full : (full >> (32 - L_BITS));
}

// IEEE-exact fp16 bits -> fp32 (matches FORMAT.md §6.6 even under --use_fast_math)
__device__ __forceinline__ float fitq_f16_bits_to_f32(uint16_t h) {
    __half hh = __ushort_as_half(h);
    return __half2float(hh);
}

// ============================================================================
// 1. Conformance & Reference Ring Decoder Kernel (all 7 codes, any 32*m ring)
// ============================================================================
__global__ void fuego_fitq_decode_ring_kernel(
    const uint32_t* __restrict__ w,
    int code_id,
    int nvals,
    float unit,
    uint16_t s_row_bits,
    uint8_t* __restrict__ q_out,
    float* __restrict__ w_out // nullable
) {
    int n_steps = nvals >> 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_steps) return;

    int L = 32;
    int kS = 8;
    int kS_c = 0;
    int f_bits = 0;
    int is_q2 = 0;
    uint32_t sc = 0u, delta = 0u;
    int32_t c256 = 32347;

    switch (code_id) {
        case FITQ_T2:   kS = 8;  c256 = 32347; break;
        case FITQ_T2P5: kS = 10; c256 = 32347; break;
        case FITQ_T3:   kS = 12; c256 = 32347; break;
        case FITQ_T3P5: L = 24; kS = 14; kS_c = 6; f_bits = 2; is_q2 = 1; sc = 1u; delta = 4u; c256 = 5376; break;
        case FITQ_T4:   L = 32; kS = 16; kS_c = 8; f_bits = 2; is_q2 = 0; sc = 1u; delta = 4u; c256 = 7296; break;
        case FITQ_T5:   L = 32; kS = 20; kS_c = 8; f_bits = 3; is_q2 = 0; sc = 4u; delta = 7u; c256 = 29312; break;
        case FITQ_T6:   L = 32; kS = 24; kS_c = 8; f_bits = 4; is_q2 = 0; sc = 4u; delta = 3u; c256 = 28800; break;
        default: return;
    }

    uint32_t r = 0u;
    if (f_bits == 0) {
        int B = n_steps * kS;
        uint32_t x = fitq_window_general(w, B, (t + 1) * kS, L);
        r = fitq_word_syav(x, t);
    } else {
        int B_c = n_steps * kS_c;
        int W_c = (B_c + 31) >> 5;
        const uint32_t* wf = w + W_c;
        uint32_t x = fitq_window_general(w, B_c, (t + 1) * kS_c, L);
        uint32_t cv = is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
        uint32_t fv = fitq_fine_word(wf, t, f_bits);
        r = sc * cv + delta * fv;
    }

    float c_val = (float)c256 * (1.0f / 256.0f);
    float s_row = fitq_f16_bits_to_f32(s_row_bits);

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint8_t qv = (uint8_t)((r >> (8 * v)) & 0xFFu);
        int idx = (t << 2) + v;
        q_out[idx] = qv;
        if (w_out != nullptr) {
            // Exact RNE evaluation left-to-right per FORMAT.md §6.7
            float d = __fsub_rn((float)qv, c_val);
            float u = __fmul_rn(d, unit);
            w_out[idx] = __fmul_rn(u, s_row);
        }
    }
}

// ============================================================================
// 2. Fused Sylvester Walsh-Hadamard Input Rotation + Dynamic A8 Quantization
//
// For each token row t in [0..T):
//   x_rot = had_b(sigma_in * x_bf16)   for b in {1, 2, 4, ..., 4096}
//   amax  = max(max_j |x_rot_j|, 1e-8)
//   a_j   = clamp(rint(x_rot_j * (127.0f / amax)), -127, 127)
//   sum_a = sum_j a_j
// One block per token (up to 1024 threads, dynamic SMEM = K * sizeof(float)).
// ============================================================================
__global__ void fuego_fitq_rotate_quant_a8_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, K]
    const uint32_t* __restrict__ sign_in_bits, // [ceil(K/32)] or nullptr if rot_in == 1
    int8_t* __restrict__ a_out,               // [T, K]
    float* __restrict__ amax_out,             // [T]
    int32_t* __restrict__ sum_a_out,          // [T]
    int T,
    int K,
    int rot_in
) {
    int tok = blockIdx.x;
    if (tok >= T) return;

    extern __shared__ float s_x[];
    const __nv_bfloat16* x_row = x_in + (size_t)tok * K;

    // 1. Load + apply input signs into shared memory
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float v = __bfloat162float(x_row[j]);
        if (rot_in > 1 && sign_in_bits != nullptr) {
            uint32_t bit = (sign_in_bits[j >> 5] >> (j & 31)) & 1u;
            if (bit) v = -v;
        }
        s_x[j] = v;
    }
    __syncthreads();

    // 2. Fast in-place Sylvester Walsh-Hadamard transform on consecutive blocks of size rot_in
    if (rot_in > 1) {
        int half_total = K >> 1;
        for (int len = 1; len < rot_in; len <<= 1) {
            int step = len << 1;
            int mask = len - 1;
            for (int p = threadIdx.x; p < half_total; p += blockDim.x) {
                int lo = p & mask;
                int hi = (p - lo) << 1;
                int i0 = hi + lo;
                int i1 = i0 + len;
                float a = s_x[i0];
                float b = s_x[i1];
                s_x[i0] = a + b;
                s_x[i1] = a - b;
            }
            __syncthreads();
        }
        float inv_sqrt_b = rsqrtf((float)rot_in);
        for (int j = threadIdx.x; j < K; j += blockDim.x) {
            s_x[j] *= inv_sqrt_b;
        }
        __syncthreads();
    }

    // 3. Per-token amax reduction
    float local_max = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float av = fabsf(s_x[j]);
        if (av > local_max) local_max = av;
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_warp_max[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) s_warp_max[wid] = local_max;
    __syncthreads();
    float amax = 1e-8f;
    if (wid == 0) {
        float v = (lane < nwarps) ? s_warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) s_warp_max[0] = fmaxf(v, 1e-8f);
    }
    __syncthreads();
    amax = s_warp_max[0];
    float scale = 127.0f / amax;

    // 4. Quantize to int8 [-127, 127] and accumulate sum_a
    int8_t* a_row = a_out + (size_t)tok * K;
    int32_t local_sum = 0;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float qf = rintf(s_x[j] * scale);
        int qi = (int)qf;
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        a_row[j] = (int8_t)qi;
        local_sum += qi;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    __shared__ int32_t s_warp_sum[32];
    if (lane == 0) s_warp_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        int32_t s = (lane < nwarps) ? s_warp_sum[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        }
        if (lane == 0) {
            amax_out[tok] = amax;
            sum_a_out[tok] = s;
        }
    }
}

// ============================================================================
// 3. Blackwell sm_121a High-Throughput FITQ2 GEMV / Small-T GEMM
//
// Computes y_tilde[t, r] = ((acc[t, r] - c * sum_a[t]) * (amax[t] / 127) * unit * s_row[r])
// and optional output-side inverse rotation y = sigma_out * had_out(y_tilde).
//
// Mapping for maximum LPDDR5X coalescing & zero-SMEM register decode:
//   - Grid: (N / 16, T)  (each block computes one 16-row tile strip for 1 token,
//     or multi-token batched across T <= 8!)
//   - Block: 128 threads = 4 warps = 8 half-warps (16 threads per half-warp).
//   - Each half-warp owns one K-tile (16x16 weights) at a time, striding K by 8 tiles (128 cols)!
//   - Inside each half-warp (lane16 = 0..15):
//       lane16 owns row `lane16` of the 16x16 tile (4 consecutive steps = 16 weights = 4 dp4a!).
//     Wait: for t2 (W=16 words), the 16 threads of the half-warp load the 16 words of the tile
//     in ONE coalesced 64-byte load (`uint32_t my_w = tile_ptr[lane16]`), then exchange via
//     `__shfl_sync` with ZERO shared memory traffic!
//     Two adjacent half-warps read two adjacent 64B tiles = ONE perfect 128B LPDDR5X cacheline!
// ============================================================================

template <int CODE_ID, int W_TILE, int KS_C, int L_BITS, int F_BITS, int IS_Q2, uint32_t SC, uint32_t DELTA, int32_t C256, int MAX_T>
__global__ void __launch_bounds__(128) fuego_fitq_gemm_smallt_kernel(
    const uint32_t* __restrict__ streams,   // [(N/16)*(K/16)*W_TILE]
    const __half* __restrict__ s_row,       // [N]
    const int8_t* __restrict__ a_in,        // [T, K]
    const float* __restrict__ amax_in,      // [T]
    const int32_t* __restrict__ sum_a_in,   // [T]
    __nv_bfloat16* __restrict__ y_out,      // [T, N]
    float unit,
    int N,
    int K,
    int T
) {
    // One block computes 16 output rows (one tile-row `tr`) for ALL `T <= MAX_T` tokens.
    // Decodes 4 packed uint8 weights once into 4 regs and streams uniform __ldg activations
    // across all T tokens (saves 32 regs/thread -> full occupancy on Blackwell sm_121a!).
    const int tr = blockIdx.x;
    const int row_base = tr << 4;
    if (row_base >= N) return;

    const int n_ktiles = K >> 4;
    const int hw_id = threadIdx.x >> 4;   // 0..7 (8 half-warps per 128-thread block)
    const int lane16 = threadIdx.x & 15;  // 0..15 (owns row `lane16` inside the 16x16 tile)
    const int lane32 = threadIdx.x & 31;
    const int hw_base = lane32 & 16;      // 0 or 16 within the warp
    const unsigned mask = (hw_base == 0) ? 0x0000FFFFu : 0xFFFF0000u;

    int32_t acc[MAX_T];
    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) acc[ti] = 0;

    const uint32_t* row_tiles = streams + (size_t)tr * n_ktiles * W_TILE;

    for (int kt = hw_id; kt < n_ktiles; kt += 8) {
        const uint32_t* tile = row_tiles + (size_t)kt * W_TILE;
        const int col_base = kt << 4;

        uint32_t q4[4];
        if constexpr (CODE_ID == FITQ_T2) {
            uint32_t my_w = __ldg(tile + lane16);
            uint32_t w_prev = __shfl_sync(mask, my_w, hw_base + ((lane16 - 1) & 15));
            q4[0] = fitq_word_syav(__funnelshift_l(my_w, w_prev, 8), 0);
            q4[1] = fitq_word_syav(__funnelshift_l(my_w, w_prev, 16), 1);
            q4[2] = fitq_word_syav(__funnelshift_l(my_w, w_prev, 24), 2);
            q4[3] = fitq_word_syav(my_w, 3);
        } else if constexpr (F_BITS == 0) {
            int t_base = lane16 << 2;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                q4[s] = fitq_word_syav(fitq_window_tile<W_TILE, KS_C, L_BITS>(tile, t_base + s), s);
            }
        } else {
            constexpr int W_C = (64 * KS_C + 31) >> 5;
            const uint32_t* wf = tile + W_C;
            if constexpr (CODE_ID == FITQ_T4) {
                uint32_t my_wc = __ldg(tile + lane16);
                uint32_t my_wf = __ldg(wf + lane16);
                uint32_t wc_prev = __shfl_sync(mask, my_wc, hw_base + ((lane16 - 1) & 15));
                uint32_t xs0 = __funnelshift_l(my_wc, wc_prev, 8);
                uint32_t xs1 = __funnelshift_l(my_wc, wc_prev, 16);
                uint32_t xs2 = __funnelshift_l(my_wc, wc_prev, 24);
                q4[0] = SC * fitq_coarse_q3(xs0, 0) + DELTA * (my_wf & 0x03030303u);
                q4[1] = SC * fitq_coarse_q3(xs1, 1) + DELTA * ((my_wf >> 2) & 0x03030303u);
                q4[2] = SC * fitq_coarse_q3(xs2, 2) + DELTA * ((my_wf >> 4) & 0x03030303u);
                q4[3] = SC * fitq_coarse_q3(my_wc, 3) + DELTA * ((my_wf >> 6) & 0x03030303u);
            } else {
                int t_base = lane16 << 2;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int step = t_base + s;
                    uint32_t x = fitq_window_tile<W_C, KS_C, L_BITS>(tile, step);
                    uint32_t cv = IS_Q2 ? fitq_coarse_q2(x, s) : fitq_coarse_q3(x, s);
                    uint32_t fv = fitq_fine_word(wf, step, F_BITS);
                    q4[s] = SC * cv + DELTA * fv;
                }
            }
        }

        // Uniform 128-bit activation broadcast per token (16 threads read same uint4 -> 1-cycle L1 broadcast!)
        #pragma unroll
        for (int ti = 0; ti < MAX_T; ++ti) {
            if (ti < T) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(a_in + (size_t)ti * K + col_base));
                int32_t a_cur = acc[ti];
                a_cur = dp4a_u8_s8(q4[0], av.x, a_cur);
                a_cur = dp4a_u8_s8(q4[1], av.y, a_cur);
                a_cur = dp4a_u8_s8(q4[2], av.z, a_cur);
                a_cur = dp4a_u8_s8(q4[3], av.w, a_cur);
                acc[ti] = a_cur;
            }
        }
    }

    // Reduce acc[ti] across the 8 half-warps (for each of the 16 rows) in SMEM
    __shared__ int32_t s_red[8][16 * MAX_T];
    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        if (ti < T) s_red[hw_id][ti * 16 + lane16] = acc[ti];
    }
    __syncthreads();

    if (hw_id == 0) {
        const int r = row_base + lane16;
        const float sr = __half2float(s_row[r]);
        constexpr float c_val = (float)C256 * (1.0f / 256.0f);
        #pragma unroll
        for (int ti = 0; ti < MAX_T; ++ti) {
            if (ti < T) {
                int32_t total = 0;
                #pragma unroll
                for (int h = 0; h < 8; ++h) total += s_red[h][ti * 16 + lane16];
                float y_val = ((float)total - c_val * (float)sum_a_in[ti]) * (amax_in[ti] * (1.0f / 127.0f)) * unit * sr;
                y_out[(size_t)ti * N + r] = __float2bfloat16(y_val);
            }
        }
    }
}

// ============================================================================
// 3B. Blackwell sm_121a Native INT8 Tensor Core FITQ2 GEMM (T = 2..8)
//     Uses `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`:
//       - M = 16 matches FITQ2's 16-row tile height
//       - N = 8  computes up to 8 speculative tokens in ONE Tensor Core op!
//       - K = 32 consumes TWO adjacent 16x16 t2 tiles = ONE 128B LPDDR5X cacheline!
//       - Zero shared memory for weights, zero dequant LUT, zero branches!
// ============================================================================
template <int CODE_ID, int W_TILE, int KS_C, int L_BITS, int F_BITS, int IS_Q2, uint32_t SC, uint32_t DELTA, int32_t C256>
__global__ void __launch_bounds__(128) fuego_fitq_gemm_tc_m16n8k32_kernel(
    const uint32_t* __restrict__ streams,   // [(N/16)*(K/16)*W_TILE]
    const __half* __restrict__ s_row,       // [N]
    const int8_t* __restrict__ a_in,        // [T, K]
    const float* __restrict__ amax_in,      // [T]
    const int32_t* __restrict__ sum_a_in,   // [T]
    __nv_bfloat16* __restrict__ y_out,      // [T, N]
    float unit,
    int N,
    int K,
    int T
) {
    const int tr = blockIdx.x;
    const int row_base = tr << 4;
    if (row_base >= N) return;

    const int wid = threadIdx.x >> 5;   // 0..3 (4 warps split along K)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;            // 0..7
    const int t4 = lane & 3;            // 0..3
    const int n_ktiles = K >> 4;        // K / 16 (even since K multiple of 32)
    const int n_kpairs = n_ktiles >> 1; // K / 32

    const uint32_t* row_tiles = streams + (size_t)tr * n_ktiles * W_TILE;
    const int8_t* a_tok = (g < T) ? (a_in + (size_t)g * K) : a_in;

    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    for (int kp = wid; kp < n_kpairs; kp += 4) {
        const uint32_t* tile0 = row_tiles + (size_t)(kp << 1) * W_TILE;
        const uint32_t* tile1 = tile0 + W_TILE;
        const int col_base = kp << 5;

        uint32_t a0, a1, a2, a3;
        if constexpr (CODE_ID == FITQ_T2) {
            // 32 lanes cooperatively load tile0 (64B) + tile1 (64B) = ONE 128B cacheline!
            uint32_t my_w = __ldg(((lane < 16) ? tile0 : tile1) + (lane & 15));
            int shift = (t4 + 1) << 3;
            uint32_t w0_cur  = __shfl_sync(0xFFFFFFFFu, my_w, g);
            uint32_t w0_prev = __shfl_sync(0xFFFFFFFFu, my_w, (g - 1) & 15);
            uint32_t w1_cur  = __shfl_sync(0xFFFFFFFFu, my_w, g + 8);
            uint32_t w1_prev = __shfl_sync(0xFFFFFFFFu, my_w, (g + 7) & 15);
            uint32_t w2_cur  = __shfl_sync(0xFFFFFFFFu, my_w, 16 + g);
            uint32_t w2_prev = __shfl_sync(0xFFFFFFFFu, my_w, 16 + ((g - 1) & 15));
            uint32_t w3_cur  = __shfl_sync(0xFFFFFFFFu, my_w, 16 + g + 8);
            uint32_t w3_prev = __shfl_sync(0xFFFFFFFFu, my_w, 16 + ((g + 7) & 15));
            uint32_t x0 = (t4 == 3) ? w0_cur : __funnelshift_l(w0_cur, w0_prev, shift);
            uint32_t x1 = (t4 == 3) ? w1_cur : __funnelshift_l(w1_cur, w1_prev, shift);
            uint32_t x2 = (t4 == 3) ? w2_cur : __funnelshift_l(w2_cur, w2_prev, shift);
            uint32_t x3 = (t4 == 3) ? w3_cur : __funnelshift_l(w3_cur, w3_prev, shift);
            a0 = fitq_word_syav(x0, t4);
            a1 = fitq_word_syav(x1, t4);
            a2 = fitq_word_syav(x2, t4);
            a3 = fitq_word_syav(x3, t4);
        } else if constexpr (F_BITS == 0) {
            int s0 = (g << 2) + t4;
            int s1 = ((g + 8) << 2) + t4;
            a0 = fitq_word_syav(fitq_window_tile<W_TILE, KS_C, L_BITS>(tile0, s0), t4);
            a1 = fitq_word_syav(fitq_window_tile<W_TILE, KS_C, L_BITS>(tile0, s1), t4);
            a2 = fitq_word_syav(fitq_window_tile<W_TILE, KS_C, L_BITS>(tile1, s0), t4);
            a3 = fitq_word_syav(fitq_window_tile<W_TILE, KS_C, L_BITS>(tile1, s1), t4);
        } else {
            constexpr int W_C = (64 * KS_C + 31) >> 5;
            const uint32_t* wf0 = tile0 + W_C;
            const uint32_t* wf1 = tile1 + W_C;
            if constexpr (CODE_ID == FITQ_T4) {
                uint32_t my_wc = __ldg(((lane < 16) ? tile0 : tile1) + (lane & 15));
                uint32_t my_wf = __ldg(((lane < 16) ? wf0 : wf1) + (lane & 15));
                int shift = (t4 + 1) << 3;
                int fsh = t4 << 1;
                uint32_t w0c = __shfl_sync(0xFFFFFFFFu, my_wc, g);
                uint32_t w0p = __shfl_sync(0xFFFFFFFFu, my_wc, (g - 1) & 15);
                uint32_t w1c = __shfl_sync(0xFFFFFFFFu, my_wc, g + 8);
                uint32_t w1p = __shfl_sync(0xFFFFFFFFu, my_wc, (g + 7) & 15);
                uint32_t w2c = __shfl_sync(0xFFFFFFFFu, my_wc, 16 + g);
                uint32_t w2p = __shfl_sync(0xFFFFFFFFu, my_wc, 16 + ((g - 1) & 15));
                uint32_t w3c = __shfl_sync(0xFFFFFFFFu, my_wc, 16 + g + 8);
                uint32_t w3p = __shfl_sync(0xFFFFFFFFu, my_wc, 16 + ((g + 7) & 15));
                uint32_t f0 = (__shfl_sync(0xFFFFFFFFu, my_wf, g) >> fsh) & 0x03030303u;
                uint32_t f1 = (__shfl_sync(0xFFFFFFFFu, my_wf, g + 8) >> fsh) & 0x03030303u;
                uint32_t f2 = (__shfl_sync(0xFFFFFFFFu, my_wf, 16 + g) >> fsh) & 0x03030303u;
                uint32_t f3 = (__shfl_sync(0xFFFFFFFFu, my_wf, 16 + g + 8) >> fsh) & 0x03030303u;
                uint32_t x0 = (t4 == 3) ? w0c : __funnelshift_l(w0c, w0p, shift);
                uint32_t x1 = (t4 == 3) ? w1c : __funnelshift_l(w1c, w1p, shift);
                uint32_t x2 = (t4 == 3) ? w2c : __funnelshift_l(w2c, w2p, shift);
                uint32_t x3 = (t4 == 3) ? w3c : __funnelshift_l(w3c, w3p, shift);
                a0 = SC * fitq_coarse_q3(x0, t4) + DELTA * f0;
                a1 = SC * fitq_coarse_q3(x1, t4) + DELTA * f1;
                a2 = SC * fitq_coarse_q3(x2, t4) + DELTA * f2;
                a3 = SC * fitq_coarse_q3(x3, t4) + DELTA * f3;
            } else {
                int s0 = (g << 2) + t4;
                int s1 = ((g + 8) << 2) + t4;
                uint32_t x0 = fitq_window_tile<W_C, KS_C, L_BITS>(tile0, s0);
                uint32_t x1 = fitq_window_tile<W_C, KS_C, L_BITS>(tile0, s1);
                uint32_t x2 = fitq_window_tile<W_C, KS_C, L_BITS>(tile1, s0);
                uint32_t x3 = fitq_window_tile<W_C, KS_C, L_BITS>(tile1, s1);
                a0 = SC * (IS_Q2 ? fitq_coarse_q2(x0, t4) : fitq_coarse_q3(x0, t4)) + DELTA * fitq_fine_word(wf0, s0, F_BITS);
                a1 = SC * (IS_Q2 ? fitq_coarse_q2(x1, t4) : fitq_coarse_q3(x1, t4)) + DELTA * fitq_fine_word(wf0, s1, F_BITS);
                a2 = SC * (IS_Q2 ? fitq_coarse_q2(x2, t4) : fitq_coarse_q3(x2, t4)) + DELTA * fitq_fine_word(wf1, s0, F_BITS);
                a3 = SC * (IS_Q2 ? fitq_coarse_q2(x3, t4) : fitq_coarse_q3(x3, t4)) + DELTA * fitq_fine_word(wf1, s1, F_BITS);
            }
        }

        uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(a_tok + col_base + (t4 << 2)));
        uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(a_tok + col_base + 16 + (t4 << 2)));
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }

    __shared__ int32_t s_out[4][16 * 8];
    int col0 = t4 << 1;
    s_out[wid][g * 8 + col0]           = c0;
    s_out[wid][g * 8 + col0 + 1]       = c1;
    s_out[wid][(g + 8) * 8 + col0]     = c2;
    s_out[wid][(g + 8) * 8 + col0 + 1] = c3;
    __syncthreads();

    if (wid == 0) {
        constexpr float c_val = (float)C256 * (1.0f / 256.0f);
        float sr0 = __half2float(s_row[row_base + g]);
        float sr1 = __half2float(s_row[row_base + g + 8]);
        if (col0 < T) {
            int32_t t0 = s_out[0][g * 8 + col0] + s_out[1][g * 8 + col0] + s_out[2][g * 8 + col0] + s_out[3][g * 8 + col0];
            int32_t t2 = s_out[0][(g + 8) * 8 + col0] + s_out[1][(g + 8) * 8 + col0] + s_out[2][(g + 8) * 8 + col0] + s_out[3][(g + 8) * 8 + col0];
            float ksc = (amax_in[col0] * (1.0f / 127.0f)) * unit;
            float sa = c_val * (float)sum_a_in[col0];
            y_out[(size_t)col0 * N + row_base + g]     = __float2bfloat16(((float)t0 - sa) * ksc * sr0);
            y_out[(size_t)col0 * N + row_base + g + 8] = __float2bfloat16(((float)t2 - sa) * ksc * sr1);
        }
        int col1 = col0 + 1;
        if (col1 < T) {
            int32_t t1 = s_out[0][g * 8 + col1] + s_out[1][g * 8 + col1] + s_out[2][g * 8 + col1] + s_out[3][g * 8 + col1];
            int32_t t3 = s_out[0][(g + 8) * 8 + col1] + s_out[1][(g + 8) * 8 + col1] + s_out[2][(g + 8) * 8 + col1] + s_out[3][(g + 8) * 8 + col1];
            float ksc = (amax_in[col1] * (1.0f / 127.0f)) * unit;
            float sa = c_val * (float)sum_a_in[col1];
            y_out[(size_t)col1 * N + row_base + g]     = __float2bfloat16(((float)t1 - sa) * ksc * sr0);
            y_out[(size_t)col1 * N + row_base + g + 8] = __float2bfloat16(((float)t3 - sa) * ksc * sr1);
        }
    }
}

// ============================================================================
// 4. Inverse Output Rotation Kernel: y = sigma_out * had_out(y_tilde)
//    Supports rot_out in {2, 4, 8, 16, 32, 64, 128} (FORMAT.md §7.2).
// ============================================================================
__global__ void fuego_fitq_inv_rotate_out_kernel(
    __nv_bfloat16* __restrict__ y,            // [T, N] in-place
    const uint32_t* __restrict__ out_signs,   // [ceil(N/32)]
    int T,
    int N,
    int rot_out
) {
    // Each block handles one Hadamard block of size rot_out (<= 128) for one token
    int blk = blockIdx.x;
    int tok = blockIdx.y;
    int base = blk * rot_out;
    if (tok >= T || base >= N) return;

    __shared__ float s_y[128];
    int tid = threadIdx.x;
    if (tid < rot_out) {
        s_y[tid] = __bfloat162float(y[(size_t)tok * N + base + tid]);
    }
    __syncthreads();

    for (int len = 1; len < rot_out; len <<= 1) {
        if (tid < (rot_out >> 1)) {
            int mask = len - 1;
            int lo = tid & mask;
            int hi = (tid - lo) << 1;
            int i0 = hi + lo;
            int i1 = i0 + len;
            float a = s_y[i0];
            float b = s_y[i1];
            s_y[i0] = a + b;
            s_y[i1] = a - b;
        }
        __syncthreads();
    }

    if (tid < rot_out) {
        int col = base + tid;
        float v = s_y[tid] * rsqrtf((float)rot_out);
        if (out_signs != nullptr) {
            uint32_t bit = (out_signs[col >> 5] >> (col & 31)) & 1u;
            if (bit) v = -v;
        }
        y[(size_t)tok * N + col] = __float2bfloat16(v);
    }
}

// ============================================================================
// C FFI Entrypoints
// ============================================================================
extern "C" {

void fuego_launch_fitq_decode_ring(
    const uint32_t* w,
    int code_id,
    int nvals,
    float unit,
    uint16_t s_row_bits,
    uint8_t* q_out,
    float* w_out,
    cudaStream_t stream
) {
    int n_steps = nvals >> 2;
    int threads = 128;
    int blocks = (n_steps + threads - 1) / threads;
    fuego_fitq_decode_ring_kernel<<<blocks, threads, 0, stream>>>(
        w, code_id, nvals, unit, s_row_bits, q_out, w_out
    );
}

void fuego_launch_fitq_rotate_quant_a8(
    const void* x_bf16,
    const uint32_t* sign_in_bits,
    int8_t* a_out,
    float* amax_out,
    int32_t* sum_a_out,
    int T,
    int K,
    int rot_in,
    cudaStream_t stream
) {
    int threads = (K >= 2048) ? 512 : 256;
    size_t smem = (size_t)K * sizeof(float);
    fuego_fitq_rotate_quant_a8_kernel<<<T, threads, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        sign_in_bits, a_out, amax_out, sum_a_out, T, K, rot_in
    );
}

void fuego_launch_fitq_gemm_smallt(
    const uint32_t* streams,
    const void* s_row_fp16,
    const int8_t* a_in,
    const float* amax_in,
    const int32_t* sum_a_in,
    void* y_bf16,
    int code_id,
    float unit,
    int N,
    int K,
    int T,
    cudaStream_t stream
) {
    int blocks = N >> 4;
    int threads = 128;
    const __half* sr = reinterpret_cast<const __half*>(s_row_fp16);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);

    // Dispatch T=1, T=6 (exact speculative decode size!), or general T<=8 batched
    if (T == 1) {
        switch (code_id) {
            case FITQ_T2:
                fuego_fitq_gemm_smallt_kernel<FITQ_T2, 16, 8, 32, 0, 0, 0, 0, 32347, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T2P5:
                fuego_fitq_gemm_smallt_kernel<FITQ_T2P5, 20, 10, 32, 0, 0, 0, 0, 32347, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T3:
                fuego_fitq_gemm_smallt_kernel<FITQ_T3, 24, 12, 32, 0, 0, 0, 0, 32347, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T3P5:
                fuego_fitq_gemm_smallt_kernel<FITQ_T3P5, 28, 6, 24, 2, 1, 1, 4, 5376, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T4:
                fuego_fitq_gemm_smallt_kernel<FITQ_T4, 32, 8, 32, 2, 0, 1, 4, 7296, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T5:
                fuego_fitq_gemm_smallt_kernel<FITQ_T5, 40, 8, 32, 3, 0, 4, 7, 29312, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
            case FITQ_T6:
                fuego_fitq_gemm_smallt_kernel<FITQ_T6, 48, 8, 32, 4, 0, 4, 3, 28800, 1><<<blocks, threads, 0, stream>>>(
                    streams, sr, a_in, amax_in, sum_a_in, y, unit, N, K, 1); break;
        }
    } else if ((K & 31) == 0) {
        // Blackwell native INT8 Tensor Core m16n8k32.u8.s8 for ALL T >= 2!
        int off = 0;
        while (off < T) {
            int tb = (T - off > 8) ? 8 : (T - off);
            const int8_t* a_sub = a_in + (size_t)off * K;
            const float* am_sub = amax_in + off;
            const int32_t* sa_sub = sum_a_in + off;
            __nv_bfloat16* y_sub = y + (size_t)off * N;
            switch (code_id) {
                case FITQ_T2:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T2, 16, 8, 32, 0, 0, 0, 0, 32347><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T2P5:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T2P5, 20, 10, 32, 0, 0, 0, 0, 32347><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T3:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T3, 24, 12, 32, 0, 0, 0, 0, 32347><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T3P5:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T3P5, 28, 6, 24, 2, 1, 1, 4, 5376><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T4:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T4, 32, 8, 32, 2, 0, 1, 4, 7296><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T5:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T5, 40, 8, 32, 3, 0, 4, 7, 29312><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T6:
                    fuego_fitq_gemm_tc_m16n8k32_kernel<FITQ_T6, 48, 8, 32, 4, 0, 4, 3, 28800><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
            }
            off += tb;
        }
    } else {
        int off = 0;
        while (off < T) {
            int tb = (T - off > 8) ? 8 : (T - off);
            const int8_t* a_sub = a_in + (size_t)off * K;
            const float* am_sub = amax_in + off;
            const int32_t* sa_sub = sum_a_in + off;
            __nv_bfloat16* y_sub = y + (size_t)off * N;
            switch (code_id) {
                case FITQ_T2:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T2, 16, 8, 32, 0, 0, 0, 0, 32347, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T2P5:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T2P5, 20, 10, 32, 0, 0, 0, 0, 32347, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T3:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T3, 24, 12, 32, 0, 0, 0, 0, 32347, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T3P5:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T3P5, 28, 6, 24, 2, 1, 1, 4, 5376, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T4:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T4, 32, 8, 32, 2, 0, 1, 4, 7296, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T5:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T5, 40, 8, 32, 3, 0, 4, 7, 29312, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
                case FITQ_T6:
                    fuego_fitq_gemm_smallt_kernel<FITQ_T6, 48, 8, 32, 4, 0, 4, 3, 28800, 8><<<blocks, threads, 0, stream>>>(
                        streams, sr, a_sub, am_sub, sa_sub, y_sub, unit, N, K, tb); break;
            }
            off += tb;
        }
    }
}

void fuego_launch_fitq_inv_rotate_out(
    void* y_bf16,
    const uint32_t* out_signs,
    int T,
    int N,
    int rot_out,
    cudaStream_t stream
) {
    if (rot_out <= 1) return;
    dim3 grid(N / rot_out, T);
    int threads = rot_out;
    fuego_fitq_inv_rotate_out_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(y_bf16), out_signs, T, N, rot_out
    );
}

} // extern "C"
