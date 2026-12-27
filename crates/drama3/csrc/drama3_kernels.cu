// Kernels for Fish Audio Drama 3: gated linear attention, gated full attention with a
// partial rotary embedding, routed experts in FP8 E4M3 with 128x128 float block scales,
// frame embeddings, and the seeded sampler of the audio heads.
//
// Everything position dependent is read from device memory (`d_pos`, `d_step`), so a later
// stage can replay a captured graph. BF16 linears, RMSNorm and SwiGLU are Fuego's shared ones.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

typedef __nv_bfloat16 bf16;

constexpr int D3_H = 2048;          // hidden width
constexpr int D3_FRAME = 11;        // main token + 10 codes
constexpr int D3_CB = 4096;         // codebook size
constexpr int D3_HD = 256;          // head width of full attention
constexpr int D3_NQ = 16;
constexpr int D3_NKV = 2;
constexpr int D3_LK = 128;          // key and value width of a linear-attention head
constexpr int D3_LQ = 16;           // query/key heads
constexpr int D3_LV = 32;           // value heads
constexpr int D3_LQKV = 8192;
constexpr int D3_E = 256;           // experts
constexpr int D3_TOPK = 8;
constexpr int D3_I = 512;           // expert intermediate width
constexpr int D3_G = 128;           // FP8 scale block
constexpr int D3_ITEM = 8;          // tokens per expert work item (one MMA tile)

__device__ __forceinline__ float f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ bool is_semantic(int token, int begin) {
    return token >= begin && token < begin + D3_CB;
}

__device__ __forceinline__ int clamp_code(int c) { return c < 0 ? 0 : (c >= D3_CB ? D3_CB - 1 : c); }

// Read from the bits: the file is built with fast math.
__device__ __forceinline__ bool not_finite(float x) { return (__float_as_uint(x) & 0x7F800000u) == 0x7F800000u; }

// ---- 1. Embeddings -------------------------------------------------------------------------

// Backbone input: text embedding; a semantic frame mixes in code 1 and scales by 1/sqrt(2).
__global__ void embed_kernel(
    const int* __restrict__ frames, const bf16* __restrict__ text, const bf16* __restrict__ books,
    bf16* __restrict__ out, int T, int sem_begin
) {
    int t = blockIdx.x;
    const int* fr = frames + (size_t)t * D3_FRAME;
    bool sem = is_semantic(fr[0], sem_begin);
    const bf16* e = text + (size_t)fr[0] * D3_H;
    const bf16* c = books + (size_t)(D3_CB + clamp_code(fr[2])) * D3_H;
    for (int h = threadIdx.x; h < D3_H; h += blockDim.x) {
        bf16 v = e[h];
        if (sem) v = b(f(b(f(v) + f(c[h]))) * 0.70710678118654752f);
        out[(size_t)t * D3_H + h] = v;
    }
}

// Extra input of the first shared tower layer: the sum of codes 2..9 of a semantic frame.
__global__ void shared_input_kernel(
    const int* __restrict__ frames, const bf16* __restrict__ books, bf16* __restrict__ out, int T, int sem_begin
) {
    int t = blockIdx.x;
    const int* fr = frames + (size_t)t * D3_FRAME;
    bool sem = is_semantic(fr[0], sem_begin);
    for (int h = threadIdx.x; h < D3_H; h += blockDim.x) {
        float s = 0.0f;
        if (sem) {
            for (int c = 2; c < 10; ++c) s += f(books[(size_t)(c * D3_CB + clamp_code(fr[1 + c])) * D3_H + h]);
        }
        out[(size_t)t * D3_H + h] = b(s);
    }
}

// Tower code embedding of label column `col`, zero for a non-semantic label, plus `extra`.
__global__ void tower_embed_kernel(
    const int* __restrict__ labels, const bf16* __restrict__ table, const bf16* __restrict__ extra,
    bf16* __restrict__ out, int T, int col, int sem_begin
) {
    int t = blockIdx.x;
    const int* fr = labels + (size_t)t * D3_FRAME;
    bool sem = is_semantic(fr[0], sem_begin);
    const bf16* e = table + (size_t)clamp_code(fr[col]) * D3_H;
    for (int h = threadIdx.x; h < D3_H; h += blockDim.x) {
        float v = sem ? f(e[h]) : 0.0f;
        if (extra) v += f(extra[(size_t)t * D3_H + h]);
        out[(size_t)t * D3_H + h] = b(v);
    }
}

// Row-wise concatenation [A | B] of two [T, H] matrices.
__global__ void concat_kernel(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ out, int T) {
    int t = blockIdx.x;
    for (int h = threadIdx.x; h < D3_H; h += blockDim.x) {
        out[(size_t)t * 2 * D3_H + h] = A[(size_t)t * D3_H + h];
        out[(size_t)t * 2 * D3_H + D3_H + h] = B[(size_t)t * D3_H + h];
    }
}

// ---- 2. Gated linear attention -------------------------------------------------------------

// Causal depthwise convolution (width 4) and SiLU over [T, 8192]; one thread owns a channel for
// all rows, so the three rows of state are read and replaced without a race.
__global__ void conv_kernel(
    const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ state, bf16* __restrict__ Y, int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D3_LQKV) return;
    float w[4];
    for (int j = 0; j < 4; ++j) w[j] = f(W[c * 4 + j]);
    bf16 r0 = state[c], r1 = state[D3_LQKV + c], r2 = state[2 * D3_LQKV + c];
    for (int t = 0; t < T; ++t) {
        bf16 x = X[(size_t)t * D3_LQKV + c];
        Y[(size_t)t * D3_LQKV + c] = b(silu(w[0] * f(r0) + w[1] * f(r1) + w[2] * f(r2) + w[3] * f(x)));
        r0 = r1; r1 = r2; r2 = x;
    }
    state[c] = r0; state[D3_LQKV + c] = r1; state[2 * D3_LQKV + c] = r2;
}

// Gated delta rule. State [32 heads, 128 values, 128 keys] in FP32. A warp owns 4 value rows and
// keeps them in registers over all T rows (4 keys per lane).
__global__ void __launch_bounds__(128) gdn_kernel(
    const bf16* __restrict__ QKV, const bf16* __restrict__ Bp, const bf16* __restrict__ Ap,
    const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias,
    float* __restrict__ state, bf16* __restrict__ Y, int T
) {
    const int hv = blockIdx.x >> 3;
    const int hq = hv / (D3_LV / D3_LQ);
    const int lane = threadIdx.x & 31;
    const int v0 = (blockIdx.x & 7) * 16 + (threadIdx.x >> 5) * 4;
    const int k0 = lane * 4;
    float* st = state + ((size_t)hv * D3_LK + v0) * D3_LK + k0;
    float h[4][4];
    for (int v = 0; v < 4; ++v)
        for (int k = 0; k < 4; ++k) h[v][k] = st[v * D3_LK + k];
    const float neg_a = -expf(f(A_log[hv]));
    const float bias = f(dt_bias[hv]);
    const float scale = 0.08838834764831845f; // 1/sqrt(128)

    for (int t = 0; t < T; ++t) {
        const bf16* row = QKV + (size_t)t * D3_LQKV;
        float q[4], k[4], qq = 0.0f, kk = 0.0f;
        for (int i = 0; i < 4; ++i) {
            q[i] = f(row[hq * D3_LK + k0 + i]);
            k[i] = f(row[D3_LQ * D3_LK + hq * D3_LK + k0 + i]);
            qq += q[i] * q[i];
            kk += k[i] * k[i];
        }
        const float qn = scale / sqrtf(warp_sum(qq) + 1e-6f);
        const float kn = 1.0f / sqrtf(warp_sum(kk) + 1e-6f);
        for (int i = 0; i < 4; ++i) { q[i] *= qn; k[i] *= kn; }
        const float x = f(Ap[(size_t)t * D3_LV + hv]) + bias;
        const float decay = expf(neg_a * (x <= 20.0f ? log1pf(expf(x)) : x));
        const float beta = f(b(sigmoid(f(Bp[(size_t)t * D3_LV + hv]))));
        for (int v = 0; v < 4; ++v) {
            float dot = 0.0f;
            for (int i = 0; i < 4; ++i) { h[v][i] *= decay; dot += h[v][i] * k[i]; }
            const float val = f(row[2 * D3_LQ * D3_LK + hv * D3_LK + v0 + v]);
            const float d = (val - warp_sum(dot)) * beta;
            float o = 0.0f;
            for (int i = 0; i < 4; ++i) { h[v][i] += d * k[i]; o += h[v][i] * q[i]; }
            o = warp_sum(o);
            if (lane == 0) Y[((size_t)t * D3_LV + hv) * D3_LK + v0 + v] = b(o);
        }
    }
    for (int v = 0; v < 4; ++v)
        for (int k = 0; k < 4; ++k) st[v * D3_LK + k] = h[v][k];
}

// Per-head RMSNorm (plain weight) times SiLU(z). A warp owns one head.
__global__ void gated_norm_kernel(
    const bf16* __restrict__ X, const bf16* __restrict__ Z, const bf16* __restrict__ W, bf16* __restrict__ Y, int T, float eps
) {
    const int hv = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t base = ((size_t)blockIdx.x * D3_LV + hv) * D3_LK + lane * 4;
    float x[4], s = 0.0f;
    for (int i = 0; i < 4; ++i) { x[i] = f(X[base + i]); s += x[i] * x[i]; }
    const float r = rsqrtf(warp_sum(s) / (float)D3_LK + eps);
    for (int i = 0; i < 4; ++i) Y[base + i] = b(x[i] * r * f(W[lane * 4 + i]) * silu(f(Z[base + i])));
}

// ---- 3. Gated full attention ---------------------------------------------------------------

// Zero-centred RMSNorm and rotary embedding of queries (in place) and keys, and the cache write.
// P is the joint projection [queries and gates | keys | values]; head h's query starts at
// h * q_stride. The rotary part covers the first 64 of 256 dimensions, as (i, i+32) pairs or,
// when interleaved, as (2i, 2i+1) pairs.
__global__ void __launch_bounds__(256) qk_norm_rope_kernel(
    bf16* __restrict__ P, const bf16* __restrict__ Wq, const bf16* __restrict__ Wk,
    const float* __restrict__ cos_sin, bf16* __restrict__ Kc, bf16* __restrict__ Vc,
    const int* __restrict__ d_pos, int T, int q_stride, int interleaved, float eps
) {
    constexpr int P_W = 2 * D3_NQ * D3_HD + 2 * D3_NKV * D3_HD;
    constexpr int R = 64;
    __shared__ float s_x[R];
    __shared__ float s_sum[8];
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const bool is_q = head < D3_NQ;
    const int kv = head - D3_NQ;
    bf16* row = P + (size_t)t * P_W;
    bf16* src = is_q ? row + head * q_stride : row + 2 * D3_NQ * D3_HD + kv * D3_HD;
    const int pos = *d_pos + t;

    float x = f(src[d]);
    float s = warp_sum(x * x);
    if ((d & 31) == 0) s_sum[d >> 5] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < 8; ++i) s += s_sum[i];
    x *= rsqrtf(s / (float)D3_HD + eps) * (1.0f + f((is_q ? Wq : Wk)[d]));
    // The reference rotates the rounded norm output.
    x = f(b(x));
    if (d < R) s_x[d] = x;
    __syncthreads();
    if (d < R) {
        const int i = interleaved ? (d >> 1) : (d & 31);
        const bool second = interleaved ? (d & 1) : (d >= 32);
        const float c = cos_sin[(size_t)pos * R + i], sn = cos_sin[(size_t)pos * R + 32 + i];
        const int mate = interleaved ? (d ^ 1) : (d ^ 32);
        x = second ? x * c + s_x[mate] * sn : x * c - s_x[mate] * sn;
    }
    if (is_q) {
        src[d] = b(x);
    } else {
        const size_t at = ((size_t)pos * D3_NKV + kv) * D3_HD + d;
        Kc[at] = b(x);
        Vc[at] = src[D3_NKV * D3_HD + d];
    }
}

// Causal grouped-query attention times sigmoid(gate). One block per (row, query head); each of 8
// warps folds every eighth cache row into a running softmax, and the block merges the warps.
__global__ void __launch_bounds__(256) attention_kernel(
    const bf16* __restrict__ P, const bf16* __restrict__ Kc, const bf16* __restrict__ Vc,
    bf16* __restrict__ out, const int* __restrict__ d_pos, int q_stride, int gate_offset
) {
    constexpr int P_W = 2 * D3_NQ * D3_HD + 2 * D3_NKV * D3_HD;
    __shared__ float s_max[8], s_sum[8];
    __shared__ float s_acc[8][D3_HD];
    const int t = blockIdx.x, head = blockIdx.y;
    const int kv = head / (D3_NQ / D3_NKV);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16* row = P + (size_t)t * P_W + head * q_stride;
    float q[8], acc[8];
    for (int i = 0; i < 8; ++i) { q[i] = f(row[lane * 8 + i]) * 0.0625f; acc[i] = 0.0f; }
    float top = -1e30f, sum = 0.0f;
    const int n = *d_pos + t + 1;
    // Eight rows are loaded at once, so that their memory latencies overlap, and folded in order.
    constexpr int U = 8;
    for (int j0 = warp; j0 < n; j0 += 8 * U) {
        uint4 ku[U], vu[U];
        for (int u = 0; u < U; ++u) {
            const int j = j0 + 8 * u;
            if (j >= n) break;
            const size_t at = ((size_t)j * D3_NKV + kv) * D3_HD + lane * 8;
            ku[u] = *reinterpret_cast<const uint4*>(Kc + at);
            vu[u] = *reinterpret_cast<const uint4*>(Vc + at);
        }
        for (int u = 0; u < U; ++u) {
            if (j0 + 8 * u >= n) break;
            const bf16* k = reinterpret_cast<const bf16*>(&ku[u]);
            const bf16* v = reinterpret_cast<const bf16*>(&vu[u]);
            float score = 0.0f;
            for (int i = 0; i < 8; ++i) score += q[i] * f(k[i]);
            score = warp_sum(score);
            const float new_top = fmaxf(top, score);
            const float keep = expf(top - new_top), w = expf(score - new_top);
            for (int i = 0; i < 8; ++i) acc[i] = acc[i] * keep + w * f(v[i]);
            sum = sum * keep + w;
            top = new_top;
        }
    }
    if (lane == 0) { s_max[warp] = top; s_sum[warp] = sum; }
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    top = s_max[0];
    for (int w = 1; w < 8; ++w) top = fmaxf(top, s_max[w]);
    float total = 0.0f, o = 0.0f;
    for (int w = 0; w < 8; ++w) {
        const float m = expf(s_max[w] - top);
        total += s_sum[w] * m;
        o += s_acc[w][threadIdx.x] * m;
    }
    o = f(b(o / total)) * sigmoid(f(row[gate_offset + threadIdx.x]));
    out[((size_t)t * D3_NQ + head) * D3_HD + threadIdx.x] = b(o);
}

// ---- 4. Routed experts ---------------------------------------------------------------------

// Softmax over 256 experts, best 8 (ties to the lower id), renormalized. One warp per row.
// Logits that are not finite set *fault; the ids stay in range so that later kernels are safe.
__global__ void router_kernel(
    const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ weights, int* __restrict__ fault, int T
) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    float x[8];
    for (int i = 0; i < 8; ++i) {
        x[i] = logits[(size_t)t * D3_E + i * 32 + lane];
        if (not_finite(x[i])) *fault = 1;
    }
    float val[D3_TOPK], top = 0.0f, sum = 0.0f;
    int id[D3_TOPK];
    for (int s = 0; s < D3_TOPK; ++s) {
        float bv = -INFINITY;
        int bi = D3_E;
        for (int i = 0; i < 8; ++i) if (x[i] > bv) { bv = x[i]; bi = i * 32 + lane; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        bi = min(bi, D3_E - 1);
        if ((bi & 31) == lane) x[bi >> 5] = -INFINITY;
        if (s == 0) top = bv;
        val[s] = expf(bv - top);
        id[s] = bi;
        sum += val[s];
    }
    if (lane < D3_TOPK) {
        ids[(size_t)t * D3_TOPK + lane] = id[lane];
        weights[(size_t)t * D3_TOPK + lane] = val[lane] / sum;
    }
}

// Group (row, slot) pairs by expert and cut every group into items of at most 8 pairs.
// perm lists pair indices by expert; an item is {expert, first index into perm, count}, and the
// item list is filled up to max_items with empty items. One block, at most 8192 pairs.
__global__ void __launch_bounds__(256) group_kernel(
    const int* __restrict__ ids, int* __restrict__ perm, int* __restrict__ items, int n_pairs, int max_items
) {
    __shared__ int count[D3_E], start[D3_E], next[D3_E], first_item[D3_E + 1];
    const int e = threadIdx.x;
    count[e] = 0; next[e] = 0;
    __syncthreads();
    for (int p = e; p < n_pairs; p += D3_E) atomicAdd(&count[ids[p]], 1);
    __syncthreads();
    if (e == 0) {
        int at = 0, item = 0;
        for (int i = 0; i < D3_E; ++i) {
            start[i] = at; first_item[i] = item;
            at += count[i]; item += (count[i] + D3_ITEM - 1) / D3_ITEM;
        }
        first_item[D3_E] = item;
    }
    __syncthreads();
    for (int p = e; p < n_pairs; p += D3_E) {
        const int x = ids[p];
        perm[start[x] + atomicAdd(&next[x], 1)] = p;
    }
    for (int c = 0, i = first_item[e]; c < count[e]; c += D3_ITEM, ++i) {
        items[i * 3] = e; items[i * 3 + 1] = start[e] + c; items[i * 3 + 2] = min(D3_ITEM, count[e] - c);
    }
    for (int i = first_item[D3_E] + e; i < max_items; i += D3_E) items[i * 3 + 2] = 0;
}

// Dynamic FP8 quantization per row and group of 128: scale = max(|x|, 1e-10) / 448.
__global__ void quant_kernel(const bf16* __restrict__ X, uint8_t* __restrict__ Q, float* __restrict__ S, int n_groups) {
    const int g = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= n_groups) return;
    const size_t base = (size_t)g * D3_G + lane * 4;
    float x[4], m = 0.0f;
    for (int i = 0; i < 4; ++i) { x[i] = f(X[base + i]); m = fmaxf(m, fabsf(x[i])); }
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    m = fmaxf(m, 1e-10f);
    const float inv = 448.0f / m;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const float v = fminf(fmaxf(x[i] * inv, -448.0f), 448.0f);
        out |= (uint32_t)__nv_fp8_e4m3(v).__x << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(Q + base) = out;
    if (lane == 0) S[g] = m / 448.0f;
}

__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&x)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x[0]), "r"(x[1])
    );
}

// One warp: 16 weight rows times up to 8 activation rows over K columns, with one weight scale
// per 128 columns (the 16 rows lie inside one scale block) and one activation scale per row and
// 128 columns. Leaves C(row, 2n), C(row, 2n+1), C(row+8, 2n), C(row+8, 2n+1) with
// row = lane / 4, n = lane % 4.
__device__ __forceinline__ void fp8_tile(
    float (&acc)[4], const uint8_t* W, const float* Ws, const uint8_t* const (&x_row)[2], const float* const (&x_scale)[2],
    const uint8_t* x_col, int K
) {
    const int lane = threadIdx.x & 31, r = lane >> 2, n = lane & 3;
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
    for (int g = 0; g < K / D3_G; ++g) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = g * D3_G; k < (g + 1) * D3_G; k += 32) {
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(W + (size_t)r * K + k);
            const uint32_t* w8 = reinterpret_cast<const uint32_t*>(W + (size_t)(r + 8) * K + k);
            const uint32_t a[4] = {w0[n], w8[n], w0[n + 4], w8[n + 4]};
            uint32_t x[2] = {0u, 0u};
            if (x_col) {
                const uint32_t* xc = reinterpret_cast<const uint32_t*>(x_col + k);
                x[0] = xc[n]; x[1] = xc[n + 4];
            }
            mma_fp8(c, a, x);
        }
        const float s0 = x_row[0] ? Ws[g] * x_scale[0][g] : 0.0f;
        const float s1 = x_row[1] ? Ws[g] * x_scale[1][g] : 0.0f;
        acc[0] += c[0] * s0; acc[1] += c[1] * s1; acc[2] += c[2] * s0; acc[3] += c[3] * s1;
    }
}

// Load the activation pointers a lane needs: its two output columns and its MMA column.
__device__ __forceinline__ void item_columns(
    const int* perm, int first, int count, int per_row, const uint8_t* X, const float* Xs, int K,
    const uint8_t* (&x_row)[2], const float* (&x_scale)[2], const uint8_t*& x_col
) {
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < 2; ++i) {
        const int c = (lane & 3) * 2 + i;
        x_row[i] = nullptr; x_scale[i] = nullptr;
        if (c < count) {
            const size_t row = perm[first + c] / per_row;
            x_row[i] = X + row * K;
            x_scale[i] = Xs + row * (K / D3_G);
        }
    }
    const int c = lane >> 2;
    x_col = c < count ? X + (size_t)(perm[first + c] / per_row) * K : nullptr;
}

// silu(gate) * up for 64 intermediate channels of one item. Weights [256, 1024, 2048] hold the
// gate rows and then the up rows; warps 0-3 compute gates and warps 4-7 ups. Output row = pair.
__global__ void __launch_bounds__(256) expert_up_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws, const uint8_t* __restrict__ X, const float* __restrict__ Xs,
    const int* __restrict__ perm, const int* __restrict__ items, bf16* __restrict__ act
) {
    const int* it = items + blockIdx.x * 3;
    const int count = it[2];
    if (count == 0) return;
    const int e = it[0], first = it[1];
    __shared__ float s_out[128][D3_ITEM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 64;
    const int row = (warp < 4 ? 0 : D3_I) + r0 + (warp & 3) * 16;
    const uint8_t* x_row[2]; const float* x_scale[2]; const uint8_t* x_col;
    item_columns(perm, first, count, D3_TOPK, X, Xs, D3_H, x_row, x_scale, x_col);
    float acc[4];
    fp8_tile(acc, W + ((size_t)e * 2 * D3_I + row) * D3_H, Ws + ((size_t)e * (2 * D3_I / D3_G) + row / D3_G) * (D3_H / D3_G),
             x_row, x_scale, x_col, D3_H);
    const int r = warp * 16 + (lane >> 2), n = (lane & 3) * 2;
    s_out[r][n] = acc[0]; s_out[r][n + 1] = acc[1]; s_out[r + 8][n] = acc[2]; s_out[r + 8][n + 1] = acc[3];
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * count; i += 256) {
        const int c = i / 64, j = i & 63;
        act[(size_t)perm[first + c] * D3_I + r0 + j] = b(silu(f(b(s_out[j][c]))) * f(b(s_out[64 + j][c])));
    }
}

// Down projection of 128 output channels of one item, times the routing weight. Output row = pair.
__global__ void __launch_bounds__(256) expert_down_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws, const uint8_t* __restrict__ X, const float* __restrict__ Xs,
    const float* __restrict__ route, const int* __restrict__ perm, const int* __restrict__ items, bf16* __restrict__ out
) {
    const int* it = items + blockIdx.x * 3;
    const int count = it[2];
    if (count == 0) return;
    const int e = it[0], first = it[1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * D3_G + warp * 16;
    const uint8_t* x_row[2]; const float* x_scale[2]; const uint8_t* x_col;
    item_columns(perm, first, count, 1, X, Xs, D3_I, x_row, x_scale, x_col);
    float acc[4];
    fp8_tile(acc, W + ((size_t)e * D3_H + row) * D3_I, Ws + ((size_t)e * (D3_H / D3_G) + blockIdx.y) * (D3_I / D3_G),
             x_row, x_scale, x_col, D3_I);
    for (int i = 0; i < 2; ++i) {
        const int c = (lane & 3) * 2 + i;
        if (c >= count) continue;
        const int p = perm[first + c];
        bf16* o = out + (size_t)p * D3_H + row + (lane >> 2);
        o[0] = b(acc[i] * route[p]);
        o[8] = b(acc[2 + i] * route[p]);
    }
}

// Sum of the 8 routed outputs plus sigmoid(gate) times the shared expert. The gate, its sigmoid and the
// product stay in FP32 and are rounded once with the sum, as in the reference engine.
__global__ void expert_sum_kernel(
    const bf16* __restrict__ routed, const bf16* __restrict__ shared, const float* __restrict__ gate, bf16* __restrict__ out, int T
) {
    const int t = blockIdx.x;
    const float g = sigmoid(gate[t]);
    for (int h = threadIdx.x; h < D3_H; h += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < D3_TOPK; ++k) s += f(routed[((size_t)t * D3_TOPK + k) * D3_H + h]);
        out[(size_t)t * D3_H + h] = b(f(b(s)) + g * f(shared[(size_t)t * D3_H + h]));
    }
}

// ---- 5. One row times a packed BF16 matrix --------------------------------------------------

// drama3::packed describes the exact 12-bit format. A row of K weights is K bytes of sign and
// mantissa, then K / 2 bytes of 4-bit exponent offsets; `base` has one exponent per 128 weights.
// Weights outside that window are zero there and listed in esc[first[row]..first[row + 1]] as
// column << 16 | BF16 bits.
enum D3Row {
    ROW_PLAIN = 0,  // y[row] = BF16
    ROW_ADD = 1,    // y[row] += rounded product, the residual connection
    ROW_F32 = 2,    // y[row] = FP32
    ROW_GLU = 3,    // rows are gates then ups: y[i] = silu(gate i) * up i
    ROW_EXPERT = 4  // 256 router rows (FP32 to y2), 512 gates and 512 ups (as ROW_GLU), the shared gate (FP32 to y3)
};

// Two weight rows per block. Thread i reads columns 8i..8i + 7 of every 2048.
template <int KIND>
__global__ void __launch_bounds__(256) row_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ base, const int* __restrict__ first, const uint32_t* __restrict__ esc,
    const bf16* __restrict__ X, bf16* __restrict__ Y, float* __restrict__ Y2, float* __restrict__ Y3, int M, int K
) {
    __shared__ float part[2][8], extra[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, blk = blockIdx.x;
    int row[2] = {2 * blk, 2 * blk + 1};
    bool glu = KIND == ROW_GLU;
    if (KIND == ROW_GLU) { row[0] = blk; row[1] = blk + M / 2; }
    if (KIND == ROW_EXPERT && blk >= D3_E / 2) {
        const int i = blk - D3_E / 2;
        glu = i < D3_I;
        row[0] = glu ? D3_E + i : M - 1;
        row[1] = glu ? D3_E + D3_I + i : M;
    }
    const bool two = row[1] < M;
    if (!two) row[1] = row[0];
    const size_t stride = (size_t)K * 3 / 2;
    float acc[2] = {0.0f, 0.0f};
    for (int i = tid; i < (K >> 3); i += blockDim.x) {
        uint2 m[2];
        uint32_t q[2], e0[2];
        for (int n = 0; n < 2; ++n) {
            const uint8_t* w = W + row[n] * stride;
            m[n] = reinterpret_cast<const uint2*>(w)[i];
            q[n] = reinterpret_cast<const uint32_t*>(w + K)[i];
            e0[n] = (uint32_t)base[(size_t)row[n] * (K >> 7) + (i >> 4)] << 23;
        }
        const uint4 xv = reinterpret_cast<const uint4*>(X)[i];
        const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        for (int n = 0; n < 2; ++n) {
            for (int j = 0; j < 8; ++j) {
                const uint32_t sm = (j < 4 ? m[n].x : m[n].y) >> ((j & 3) * 8), z = (q[n] >> (4 * j)) & 15u;
                const uint32_t w = z ? ((sm & 0x80u) << 24 | (sm & 0x7Fu) << 16) + e0[n] + (z << 23) : 0u;
                const uint32_t x = (j & 1) ? xs[j >> 1] & 0xFFFF0000u : xs[j >> 1] << 16;
                acc[n] = fmaf(__uint_as_float(w), __uint_as_float(x), acc[n]);
            }
        }
    }
    for (int n = 0; n < 2; ++n) {
        const float v = warp_sum(acc[n]);
        if (lane == 0) part[n][warp] = v;
    }
    if (tid < 2) {
        float v = 0.0f;
        for (int i = first[row[tid]]; i < first[row[tid] + 1]; ++i) v += __uint_as_float(esc[i] << 16) * f(X[esc[i] >> 16]);
        extra[tid] = v;
    }
    __syncthreads();
    if (tid != 0) return;
    float v[2] = {extra[0], extra[1]};
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) { v[0] += part[0][w]; v[1] += part[1][w]; }
    if (glu) {
        Y[blk - (KIND == ROW_EXPERT ? D3_E / 2 : 0)] = b(silu(f(b(v[0]))) * f(b(v[1])));
        return;
    }
    if (KIND == ROW_EXPERT && !two) { *Y3 = v[0]; return; }
    for (int n = 0; n < (two ? 2 : 1); ++n) {
        if (KIND == ROW_F32 || KIND == ROW_EXPERT) Y2[row[n]] = v[n];
        else if (KIND == ROW_ADD) Y[row[n]] = b(f(Y[row[n]]) + f(b(v[n])));
        else Y[row[n]] = b(v[n]);
    }
}

// The value of an E4M3 byte. Subnormals are rebuilt from a normal number, since fast math flushes them.
__device__ __forceinline__ float fp8_value(uint32_t byte) {
    float v = __uint_as_float(((byte & 0x7Fu) << 20) + (120u << 23));
    if ((byte & 0x78u) == 0) v = 2.0f * v - 0.015625f;
    return __uint_as_float(__float_as_uint(v) | (byte & 0x80u) << 24);
}

// quant_kernel's rounding of 16 consecutive values, as numbers. Eight neighbouring lanes hold one group of 128.
__device__ __forceinline__ void quantized(const bf16* X, float (&x)[16]) {
    const uint4* src = reinterpret_cast<const uint4*>(X);
    const uint4 u[2] = {src[0], src[1]};
    const bf16* v = reinterpret_cast<const bf16*>(u);
    float m = 0.0f;
    for (int i = 0; i < 16; ++i) { x[i] = f(v[i]); m = fmaxf(m, fabsf(x[i])); }
    for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    m = fmaxf(m, 1e-10f);
    const float inv = 448.0f / m, scale = m / 448.0f;
    for (int i = 0; i < 16; ++i) x[i] = (float)__nv_fp8_e4m3(fminf(fmaxf(x[i] * inv, -448.0f), 448.0f)) * scale;
}

__device__ __forceinline__ float fp8_dot(uint4 w, const float (&x)[16]) {
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) acc = fmaf(fp8_value(ws[i >> 2] >> ((i & 3) * 8) & 0xFFu), x[i], acc);
    return acc;
}

// One row's chosen experts: act[slot][i] = silu(gate i) * up i of expert ids[slot]. Two channels per
// block; thread i reads columns 16i..16i + 15 of their four weight rows.
__global__ void __launch_bounds__(128) expert_up_row_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws, const int* __restrict__ ids, const bf16* __restrict__ X, bf16* __restrict__ act
) {
    __shared__ float part[4][4];
    const int slot = blockIdx.y, e = ids[slot], tid = threadIdx.x;
    uint4 w[4];
    float scale[4], x[16];
    for (int n = 0; n < 4; ++n) {
        const int row = blockIdx.x * 2 + (n & 1) + (n >> 1) * D3_I;
        w[n] = reinterpret_cast<const uint4*>(W + ((size_t)e * 2 * D3_I + row) * D3_H)[tid];
        scale[n] = Ws[((size_t)e * (2 * D3_I / D3_G) + row / D3_G) * (D3_H / D3_G) + (tid >> 3)];
    }
    quantized(X + tid * 16, x);
    for (int n = 0; n < 4; ++n) {
        const float v = warp_sum(fp8_dot(w[n], x) * scale[n]);
        if ((tid & 31) == 0) part[n][tid >> 5] = v;
    }
    __syncthreads();
    if (tid >= 2) return;
    float v[2];
    for (int i = 0; i < 2; ++i) { const float* p = part[tid + 2 * i]; v[i] = p[0] + p[1] + p[2] + p[3]; }
    act[slot * D3_I + blockIdx.x * 2 + tid] = b(silu(f(b(v[0]))) * f(b(v[1])));
}

// One row's expert output added to H: the 8 routed experts (warps 0-7, FP8) and sigmoid(gate) times
// the shared expert (warp 8, packed BF16). Two channels per block.
__global__ void __launch_bounds__(288) expert_down_row_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws, const int* __restrict__ ids, const float* __restrict__ route,
    const bf16* __restrict__ act, const uint8_t* __restrict__ Sw, const uint8_t* __restrict__ Sbase, const int* __restrict__ Sfirst,
    const uint32_t* __restrict__ Sesc, const bf16* __restrict__ shared_act, const float* __restrict__ gate, bf16* __restrict__ H
) {
    __shared__ float part[2][D3_TOPK + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row[2] = {(int)blockIdx.x * 2, (int)blockIdx.x * 2 + 1};
    float v[2] = {0.0f, 0.0f};
    if (warp < D3_TOPK) {
        const int e = ids[warp];
        uint4 w[2];
        float x[16];
        for (int n = 0; n < 2; ++n) w[n] = reinterpret_cast<const uint4*>(W + ((size_t)e * D3_H + row[n]) * D3_I)[lane];
        const float scale = Ws[((size_t)e * (D3_H / D3_G) + row[0] / D3_G) * (D3_I / D3_G) + (lane >> 3)];
        quantized(act + warp * D3_I + lane * 16, x);
        for (int n = 0; n < 2; ++n) v[n] = f(b(warp_sum(fp8_dot(w[n], x) * scale) * route[warp]));
    } else {
        for (int n = 0; n < 2; ++n) {
            const uint8_t* w = Sw + (size_t)row[n] * (D3_I * 3 / 2);
            const uint4 m = reinterpret_cast<const uint4*>(w)[lane];
            const uint2 q = reinterpret_cast<const uint2*>(w + D3_I)[lane];
            const uint32_t ms[4] = {m.x, m.y, m.z, m.w}, e0 = (uint32_t)Sbase[row[n] * (D3_I / D3_G) + (lane >> 3)] << 23;
            for (int j = 0; j < 16; ++j) {
                const uint32_t sm = ms[j >> 2] >> ((j & 3) * 8), z = (j < 8 ? q.x : q.y) >> ((j & 7) * 4) & 15u;
                const uint32_t bits = z ? ((sm & 0x80u) << 24 | (sm & 0x7Fu) << 16) + e0 + (z << 23) : 0u;
                v[n] = fmaf(__uint_as_float(bits), f(shared_act[lane * 16 + j]), v[n]);
            }
            for (int i = Sfirst[row[n]] + lane; i < Sfirst[row[n] + 1]; i += 32) v[n] += __uint_as_float(Sesc[i] << 16) * f(shared_act[Sesc[i] >> 16]);
            v[n] = f(b(warp_sum(v[n])));
        }
    }
    if (lane == 0) { part[0][warp] = v[0]; part[1][warp] = v[1]; }
    __syncthreads();
    if (threadIdx.x >= 2) return;
    const float* p = part[threadIdx.x];
    float s = 0.0f;
    for (int k = 0; k < D3_TOPK; ++k) s += p[k];
    const float o = f(b(f(b(s)) + sigmoid(*gate) * p[D3_TOPK]));
    H[row[threadIdx.x]] = b(f(H[row[threadIdx.x]]) + o);
}

// Input of a tower layer's mixing product for one row: block 0 embeds the label's code and adds
// `extra`, block 1 takes the hidden row; each applies its zero-centred RMSNorm (scale 1 + weight). out = [code | hidden].
__global__ void __launch_bounds__(256) tower_input_kernel(
    const int* __restrict__ label, const bf16* __restrict__ table, const bf16* __restrict__ extra, const bf16* __restrict__ code_norm,
    const bf16* __restrict__ X, const bf16* __restrict__ hidden_norm, bf16* __restrict__ out, int col, int sem_begin, float eps
) {
    __shared__ float part[8];
    const bool code = blockIdx.x == 0, sem = is_semantic(label[0], sem_begin);
    const bf16* src = code ? table + (size_t)clamp_code(label[col]) * D3_H : X;
    const bf16* w = code ? code_norm : hidden_norm;
    float v[D3_H / 256], sum = 0.0f;
    for (int i = 0; i < D3_H / 256; ++i) {
        const int h = i * 256 + threadIdx.x;
        float x = code && !sem ? 0.0f : f(src[h]);
        if (code && extra) x = f(b(x + f(extra[h])));
        v[i] = x;
        sum += x * x;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < 8; ++i) sum += part[i];
    const float r = rsqrtf(sum / (float)D3_H + eps);
    for (int i = 0; i < D3_H / 256; ++i) {
        const int h = i * 256 + threadIdx.x;
        out[blockIdx.x * D3_H + h] = b(v[i] * r * (1.0f + f(w[h])));
    }
}

// ---- 6. Sampling ---------------------------------------------------------------------------

// Uniform (0, 1) from (seed, step, stream, column); drama3::sampling::uniform in Rust is the same.
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ double uniform01(uint64_t seed, uint32_t step, uint32_t stream, uint32_t col) {
    uint64_t z = mix64(seed + 0x9E3779B97F4A7C15ull);
    z = mix64(z ^ (((uint64_t)step << 32) | stream));
    z = mix64(z + ((uint64_t)col + 1) * 0x9E3779B97F4A7C15ull);
    return ((double)(z >> 11) + 0.5) * 1.1102230246251565e-16;
}

} // namespace

// Mirrors drama3::SamplerParams.
struct D3Sampler {
    uint64_t seed;
    double temperature;
    double top_p;
    int32_t top_k;
    int32_t greedy;
};

namespace {

constexpr int D3_SORT = 8192;
constexpr int D3_SHMEM = D3_SORT * (sizeof(float) + sizeof(uint16_t)) + 512 * sizeof(double);
constexpr int D3_SHORT = 512;       // most candidates the short sort takes
constexpr int D3_MASS = 33;         // blocks of 128 candidates

// Exclusive prefix sum over the 512 threads of a block; also returns the total.
template <class V> __device__ V scan512(V mine, V* s_warp, V& total) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    V sum = mine;
    for (int off = 1; off < 32; off <<= 1) {
        const V below = __shfl_up_sync(0xFFFFFFFFu, sum, off);
        if (lane >= off) sum += below;
    }
    if (lane == 31) s_warp[warp] = sum;
    __syncthreads();
    V before = __shfl_up_sync(0xFFFFFFFFu, sum, 1);
    if (lane == 0) before = V(0);
    total = V(0);
    for (int w = 0; w < 16; ++w) { if (w < warp) before += s_warp[w]; total += s_warp[w]; }
    __syncthreads();
    return before;
}

// Sort `cap` (a power of two) candidates, descending by value and ascending by column.
__device__ void bitonic(float* s_val, uint16_t* s_idx, int cap) {
    for (int size = 2; size <= cap; size <<= 1) {
        for (int half = size >> 1; half > 0; half >>= 1) {
            const bool flip = half == (size >> 1);
            for (int i = threadIdx.x; i < cap / 2; i += 512) {
                const int lo = ((i & ~(half - 1)) << 1) | (i & (half - 1));
                const int hi = flip ? lo ^ (2 * half - 1) : lo + half;
                const float a = s_val[lo], c = s_val[hi];
                const uint16_t ia = s_idx[lo], ic = s_idx[hi];
                if (c > a || (c == a && ic < ia)) { s_val[lo] = c; s_val[hi] = a; s_idx[lo] = ic; s_idx[hi] = ia; }
            }
            __syncthreads();
        }
    }
}

// One draw from the best n candidates in order: scale by temperature, keep ranks below top_k whose
// cumulative probability stays within top_p (the crossing rank too when keep_crossing), always
// keep rank 0, then take the arg max of p / Exp(1). `mass` is the sum of exp((x - best) / temperature)
// over all candidates, or negative when the n are all. Returns the column, or -1 when a candidate
// after the n could still belong to the kept ones.
__device__ int draw(
    const float* s_val, const uint16_t* s_idx, double* s_red, int n, double mass,
    double temperature, double top_p, int top_k, bool keep_crossing,
    uint64_t seed, uint32_t step, uint32_t stream
) {
    const int tid = threadIdx.x, per = (n + 511) / 512;
    const int lo = min(n, tid * per), hi = min(n, lo + per);
    const double top = s_val[0], inv_t = 1.0 / fmax(temperature, 1e-5);
    double mine = 0.0, total;
    for (int r = lo; r < hi; ++r) mine += exp(((double)s_val[r] - top) * inv_t);
    double cum = scan512(mine, s_red, total);
    if (mass >= 0.0) {
        if (top_k > n && !(total / mass > top_p)) return -1;
        total = mass;
    }
    double best = -1.0;
    int best_r = 0;
    for (int r = lo; r < hi; ++r) {
        const double p = per == 1 ? mine : exp(((double)s_val[r] - top) * inv_t);
        const double prev = cum;
        cum += p;
        const bool in_p = (keep_crossing ? prev : cum) / total <= top_p;
        if (r != 0 && (r >= top_k || !in_p)) continue;
        const double score = p / -log(uniform01(seed, step, stream, s_idx[r]));
        if (score > best) { best = score; best_r = r; }
    }
    // The best score of all threads; the lowest rank among equals.
    for (int off = 16; off > 0; off >>= 1) {
        const double os = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        const int o = __shfl_xor_sync(0xFFFFFFFFu, best_r, off);
        if (os > best || (os == best && o < best_r)) { best = os; best_r = o; }
    }
    if ((tid & 31) == 0) { s_red[tid >> 5] = best; reinterpret_cast<int*>(s_red + 16)[tid >> 5] = best_r; }
    __syncthreads();
    int win = 0;
    for (int w = 1; w < 16; ++w) if (s_red[w] > s_red[win]) win = w;
    const int r = reinterpret_cast<int*>(s_red + 16)[win];
    __syncthreads();
    return s_idx[r];
}

// Probability mass of 128 candidates relative to the best of all n, at the request's temperature
// and, for the second main-token draw, at 1. Double precision is slow here, so it is spread over blocks.
__global__ void __launch_bounds__(128) mass_kernel(
    const float* __restrict__ logits, const D3Sampler* __restrict__ params, double* __restrict__ mass, int* __restrict__ fault, int n
) {
    __shared__ float s_top[4];
    __shared__ double s_sum[2][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x * 128 + tid;
    float top = -INFINITY;
    for (int i = tid; i < n; i += 128) top = fmaxf(top, logits[i]);
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
    if (lane == 0) s_top[warp] = top;
    __syncthreads();
    top = fmaxf(fmaxf(s_top[0], s_top[1]), fmaxf(s_top[2], s_top[3]));
    double p[2] = {0.0, 0.0};
    if (c < n) {
        const float x = logits[c];
        if (not_finite(x)) *fault = 1;
        const double d = (double)x - (double)top, t = fmax(params->temperature, 1e-5);
        p[1] = exp(d);
        p[0] = t == 1.0 ? p[1] : exp(d * (1.0 / t));
    }
    for (int k = 0; k < 2; ++k) {
        for (int off = 16; off > 0; off >>= 1) p[k] += __shfl_xor_sync(0xFFFFFFFFu, p[k], off);
        if (lane == 0) s_sum[k][warp] = p[k];
    }
    __syncthreads();
    if (tid < 2) mass[tid * D3_MASS + blockIdx.x] = s_sum[tid][0] + s_sum[tid][1] + s_sum[tid][2] + s_sum[tid][3];
}

// Samples label column `col` of one frame. Column 0 is the main token, from [eos, semantic 0..4095],
// and also gives code 0. Unless the draw is greedy, a semantic token found in `window` (the
// last 16 main tokens) is discarded and drawn afresh with temperature 1.0, top-p 0.95 and top-k 30; the
// new token stands even if it is in the window too. Other columns draw a code, with top-k at most 30.
// The top two logits go to `top2` for diagnostics.
//
// Only the best candidates are sorted: a histogram finds a bound that at least `want` of them reach.
// All candidates are sorted when more than D3_SHORT reach it, or when the draw needs more.
__global__ void __launch_bounds__(512) sample_kernel(
    const float* __restrict__ logits, const D3Sampler* __restrict__ params, const int* __restrict__ d_step,
    const int* __restrict__ window, const double* __restrict__ mass, int* __restrict__ frame, float* __restrict__ top2,
    int col, int eos, int sem_begin
) {
    extern __shared__ char s_mem[];
    double* s_red = reinterpret_cast<double*>(s_mem);
    float* s_val = reinterpret_cast<float*>(s_mem + 512 * sizeof(double));
    uint16_t* s_idx = reinterpret_cast<uint16_t*>(s_val + D3_SORT);
    int* s_int = reinterpret_cast<int*>(s_mem);
    const int tid = threadIdx.x, n = col == 0 ? D3_CB + 1 : D3_CB, want = col == 0 ? 256 : 32;
    const D3Sampler p = *params;
    const uint32_t step = (uint32_t)*d_step;

    float top = -INFINITY;
    for (int i = tid; i < n; i += 512) top = fmaxf(top, logits[i]);
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
    if ((tid & 31) == 0) s_val[tid >> 5] = top;
    __syncthreads();
    top = s_val[0];
    for (int w = 1; w < 16; ++w) top = fmaxf(top, s_val[w]);
    s_int[tid] = 0;
    __syncthreads();
    // Bin 511 also takes everything 32 or more below the best.
    auto bin = [top](float x) { const float d = (top - x) * 16.0f; return d < 511.0f ? (int)d : 511; };
    for (int i = tid; i < n; i += 512) atomicAdd(&s_int[bin(logits[i])], 1);
    __syncthreads();
    const int here = s_int[tid];
    int all;
    const int before = scan512(here, s_int + 512, all);
    // The first bin at which `want` candidates are reached.
    if (tid == 0) { s_int[0] = 0; s_int[1] = 511; }
    __syncthreads();
    if (before < want && before + here >= want) s_int[1] = tid;
    __syncthreads();
    const int last = s_int[1];
    __syncthreads();
    for (int i = tid; i < n; i += 512) {
        const float x = logits[i];
        if (bin(x) > last) continue;
        const int at = atomicAdd(&s_int[0], 1);
        if (at < D3_SHORT) { s_val[at] = x; s_idx[at] = (uint16_t)i; }
    }
    __syncthreads();
    const int found = s_int[0];
    __syncthreads();
    bool full = found > D3_SHORT;
    int pick = -1, count = found;
    for (int attempt = 0; attempt < 2 && pick < 0; ++attempt, full = true) {
        if (attempt == 1 || full) {
            const int cap = col == 0 ? D3_SORT : D3_CB;
            for (int i = tid; i < cap; i += 512) {
                s_val[i] = i < n ? logits[i] : -INFINITY;
                s_idx[i] = (uint16_t)i;
            }
            __syncthreads();
            bitonic(s_val, s_idx, cap);
            full = true;
            count = n;
        } else {
            if (tid >= count) { s_val[tid] = -INFINITY; s_idx[tid] = 0xFFFF; }
            __syncthreads();
            bitonic(s_val, s_idx, D3_SHORT);
        }
        if (p.greedy) { pick = s_idx[0]; break; }
        double sums[2] = {-1.0, -1.0};
        if (!full) for (int k = 0; k < 2; ++k) { sums[k] = 0.0; for (int i = 0; i < D3_MASS; ++i) sums[k] += mass[k * D3_MASS + i]; }
        const int k = col == 0 ? p.top_k : min(p.top_k, 30);
        pick = draw(s_val, s_idx, s_red, count, sums[0], p.temperature, p.top_p, k, col == 0, p.seed, step, (uint32_t)col);
        if (col == 0 && pick > 0) {
            const int token = sem_begin + pick - 1;
            bool repeat = false;
            for (int i = 0; i < 16; ++i) repeat |= window[i] == token;
            if (repeat) pick = draw(s_val, s_idx, s_red, count, sums[1], 1.0, 0.95, 30, true, p.seed, step, 64u);
        }
    }
    if (threadIdx.x == 0) {
        if (col == 0) {
            frame[0] = pick == 0 ? eos : sem_begin + pick - 1;
            frame[1] = pick == 0 ? 0 : pick - 1;
        } else {
            frame[1 + col] = pick;
        }
        top2[col * 2] = s_val[0];
        top2[col * 2 + 1] = s_val[1];
    }
}

} // namespace

#define BF(p) reinterpret_cast<const bf16*>(p)
#define BFM(p) reinterpret_cast<bf16*>(p)

extern "C" {

void fuego_launch_d3_embed(const int* frames, const void* text, const void* books, void* out, int T, int sem_begin, cudaStream_t s) {
    embed_kernel<<<T, 256, 0, s>>>(frames, BF(text), BF(books), BFM(out), T, sem_begin);
}

void fuego_launch_d3_shared_input(const int* frames, const void* books, void* out, int T, int sem_begin, cudaStream_t s) {
    shared_input_kernel<<<T, 256, 0, s>>>(frames, BF(books), BFM(out), T, sem_begin);
}

void fuego_launch_d3_tower_embed(
    const int* labels, const void* table, const void* extra, void* out, int T, int col, int sem_begin, cudaStream_t s
) {
    tower_embed_kernel<<<T, 256, 0, s>>>(labels, BF(table), BF(extra), BFM(out), T, col, sem_begin);
}

void fuego_launch_d3_concat(const void* a, const void* c, void* out, int T, cudaStream_t s) {
    concat_kernel<<<T, 256, 0, s>>>(BF(a), BF(c), BFM(out), T);
}

void fuego_launch_d3_conv(const void* x, const void* w, void* state, void* y, int T, cudaStream_t s) {
    conv_kernel<<<D3_LQKV / 256, 256, 0, s>>>(BF(x), BF(w), BFM(state), BFM(y), T);
}

void fuego_launch_d3_gdn(
    const void* qkv, const void* pb, const void* pa, const void* a_log, const void* dt_bias, float* state, void* y, int T, cudaStream_t s
) {
    gdn_kernel<<<D3_LV * 8, 128, 0, s>>>(BF(qkv), BF(pb), BF(pa), BF(a_log), BF(dt_bias), state, BFM(y), T);
}

void fuego_launch_d3_gated_norm(const void* x, const void* z, const void* w, void* y, int T, float eps, cudaStream_t s) {
    gated_norm_kernel<<<dim3(T, D3_LV / 4), 128, 0, s>>>(BF(x), BF(z), BF(w), BFM(y), T, eps);
}

void fuego_launch_d3_qk_norm_rope(
    void* proj, const void* wq, const void* wk, const float* cos_sin, void* k_cache, void* v_cache,
    const int* d_pos, int T, int q_stride, int interleaved, float eps, cudaStream_t s
) {
    qk_norm_rope_kernel<<<dim3(T, D3_NQ + D3_NKV), D3_HD, 0, s>>>(
        BFM(proj), BF(wq), BF(wk), cos_sin, BFM(k_cache), BFM(v_cache), d_pos, T, q_stride, interleaved, eps);
}

void fuego_launch_d3_attention(
    const void* proj, const void* k_cache, const void* v_cache, void* out, const int* d_pos, int T, int q_stride, int gate_offset, cudaStream_t s
) {
    attention_kernel<<<dim3(T, D3_NQ), D3_HD, 0, s>>>(BF(proj), BF(k_cache), BF(v_cache), BFM(out), d_pos, q_stride, gate_offset);
}

// Routed experts of [T, 2048] activations, T <= 1024. Scratch: ids, perm [8T], items [3 * (8T)],
// route [8T], xq [8T, 512] or [T, 2048] bytes, xs [T * 32], act [8T, 512], pair_out [8T, 2048].
void fuego_launch_d3_experts(
    const float* router_logits, const void* x, const uint8_t* w13, const float* s13, const uint8_t* w2, const float* s2,
    int* ids, float* route, int* perm, int* items, uint8_t* xq, float* xs, void* act, void* pair_out, int* fault, int T, cudaStream_t s
) {
    const int pairs = T * D3_TOPK;
    const int max_items = min(pairs, D3_E + pairs / D3_ITEM);
    router_kernel<<<(T + 3) / 4, 128, 0, s>>>(router_logits, ids, route, fault, T);
    group_kernel<<<1, D3_E, 0, s>>>(ids, perm, items, pairs, max_items);
    const int g_in = T * (D3_H / D3_G);
    quant_kernel<<<(g_in + 3) / 4, 128, 0, s>>>(BF(x), xq, xs, g_in);
    expert_up_kernel<<<dim3(max_items, D3_I / 64), 256, 0, s>>>(w13, s13, xq, xs, perm, items, BFM(act));
    const int g_act = pairs * (D3_I / D3_G);
    quant_kernel<<<(g_act + 3) / 4, 128, 0, s>>>(BF(act), xq, xs, g_act);
    expert_down_kernel<<<dim3(max_items, D3_H / D3_G), 256, 0, s>>>(w2, s2, xq, xs, route, perm, items, BFM(pair_out));
}

void fuego_launch_d3_expert_sum(const void* pair_out, const void* shared, const float* gate, void* out, int T, cudaStream_t s) {
    expert_sum_kernel<<<T, 256, 0, s>>>(BF(pair_out), BF(shared), gate, BFM(out), T);
}

void fuego_launch_d3_row(
    const uint8_t* w, const uint8_t* base, const int* first, const uint32_t* esc, const void* x, void* y, float* y2, float* y3,
    int m, int k, int kind, cudaStream_t s
) {
    const int threads = min(256, k / 8);
    #define D3_ROW(KIND, BLOCKS) case KIND: row_kernel<KIND><<<BLOCKS, threads, 0, s>>>(w, base, first, esc, BF(x), BFM(y), y2, y3, m, k); break;
    switch (kind) {
        D3_ROW(ROW_PLAIN, (m + 1) / 2)
        D3_ROW(ROW_ADD, (m + 1) / 2)
        D3_ROW(ROW_F32, (m + 1) / 2)
        D3_ROW(ROW_GLU, m / 2)
        D3_ROW(ROW_EXPERT, D3_E / 2 + D3_I + 1)
    }
    #undef D3_ROW
}

// One row's experts after its ROW_EXPERT product: routes, runs the chosen and the shared expert, adds to h.
// Scratch: ids, route [8], act [8, 512].
void fuego_launch_d3_experts_row(
    const float* router_logits, const void* x, const uint8_t* w13, const float* s13, const uint8_t* w2, const float* s2,
    const uint8_t* shared_w, const uint8_t* shared_base, const int* shared_first, const uint32_t* shared_esc,
    const void* shared_act, const float* gate, int* ids, float* route, void* act, void* h, int* fault, cudaStream_t s
) {
    router_kernel<<<1, 128, 0, s>>>(router_logits, ids, route, fault, 1);
    expert_up_row_kernel<<<dim3(D3_I / 2, D3_TOPK), 128, 0, s>>>(w13, s13, ids, BF(x), BFM(act));
    expert_down_row_kernel<<<D3_H / 2, 288, 0, s>>>(
        w2, s2, ids, route, BF(act), shared_w, shared_base, shared_first, shared_esc, BF(shared_act), gate, BFM(h));
}

void fuego_launch_d3_tower_input(
    const int* label, const void* table, const void* extra, const void* code_norm, const void* x, const void* hidden_norm,
    void* out, int col, int sem_begin, float eps, cudaStream_t s
) {
    tower_input_kernel<<<2, 256, 0, s>>>(label, BF(table), BF(extra), BF(code_norm), BF(x), BF(hidden_norm), BFM(out), col, sem_begin, eps);
}

// `mass` is scratch: 66 doubles.
int fuego_launch_d3_sample(
    const float* logits, const void* params, const int* d_step, const int* window, void* mass, int* frame, float* top2, int* fault,
    int col, int eos, int sem_begin, cudaStream_t s
) {
    static const cudaError_t ready =
        cudaFuncSetAttribute(sample_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, D3_SHMEM);
    if (ready != cudaSuccess) return (int)ready;
    const D3Sampler* p = reinterpret_cast<const D3Sampler*>(params);
    double* m = reinterpret_cast<double*>(mass);
    mass_kernel<<<D3_MASS, 128, 0, s>>>(logits, p, m, fault, col == 0 ? D3_CB + 1 : D3_CB);
    sample_kernel<<<1, 512, D3_SHMEM, s>>>(logits, p, d_step, window, m, frame, top2, col, eos, sem_begin);
    return 0;
}

} // extern "C"
