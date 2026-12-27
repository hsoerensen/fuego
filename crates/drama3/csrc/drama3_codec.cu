// Kernels for the Drama 3 sound codec. Activations are channels last: [rows, channels]. They are
// float32, except in the convolution stack, which also runs on FP16 activations and weights; the
// Snake and all sums stay float32 there.
//
// One kernel does every convolution: all taps in one pass over the data, with the Snake before and
// the bias and residual sum after it. A transposed convolution is the same thing seen per input
// row: it writes the `stride` output rows of a step as stride * out channels, from two taps.
//
// The library is built with -use_fast_math, which replaces sinf by an intrinsic that is only good near
// zero and may loosen tanhf. The snake therefore reduces its argument itself, and tanh uses expm1f.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HEADS = 16;
constexpr int HEAD_DIM = 64;
constexpr int DIM = HEADS * HEAD_DIM;
constexpr int MAX_WINDOW = 512;
constexpr int CODEBOOKS = 10;
constexpr int DW_TAPS = 7;

// Runs f(i) for every i < n; each thread takes 8 elements.
template <class F>
__global__ void each_kernel(int64_t n, F f) {
    for (int j = 0; j < 8; ++j) {
        int64_t i = ((int64_t)blockIdx.x * 8 + j) * blockDim.x + threadIdx.x;
        if (i < n) f(i);
    }
}

template <class F>
void each(int64_t n, F f, cudaStream_t s) {
    if (n > 0) each_kernel<<<(unsigned)((n + 2047) / 2048), 256, 0, s>>>(n, f);
}

struct Embed {
    const int* rows; const float* table; float* out;
    __device__ void operator()(int64_t i) const {
        int64_t t = i / DIM, d = i % DIM;
        const int* r = rows + t * CODEBOOKS;
        float residual = 0.0f;
        for (int c = 1; c < CODEBOOKS; ++c) residual += table[(int64_t)r[c] * DIM + d];
        out[i] = table[(int64_t)r[0] * DIM + d] + residual;
    }
};

template <class To, class From>
struct Convert {
    const From* x; To* y;
    __device__ void operator()(int64_t i) const { y[i] = (To)(float)x[i]; }
};

struct AddBias {
    float* x; const float* bias; int c;
    __device__ void operator()(int64_t i) const { x[i] += bias[i % c]; }
};

struct Gelu {
    float* x; const float* bias; int c;
    __device__ void operator()(int64_t i) const {
        float v = x[i] + bias[i % c];
        x[i] = 0.5f * v * erfcf(-v * 0.707106781186547524f);
    }
};

struct SiluMul {
    float* gate; const float* up;
    __device__ void operator()(int64_t i) const { gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i]; }
};

// x += (y + bias) * gamma
struct ScaledAdd {
    float* x; const float* y; const float* bias; const float* gamma; int c;
    __device__ void operator()(int64_t i) const {
        int k = i % c;
        x[i] += (bias ? y[i] + bias[k] : y[i]) * gamma[k];
    }
};

struct Depthwise {
    const float* x; const float* w; const float* bias; float* y; int c;
    __device__ void operator()(int64_t i) const {
        int k = i % c;
        float sum = bias[k];
        for (int j = 0; j < DW_TAPS; ++j) sum += w[k * DW_TAPS + j] * x[i - (int64_t)(DW_TAPS - 1 - j) * c];
        y[i] = sum;
    }
};

// q and k of a [q | k | v] row, by the row's cos and sin in BF16 (the precision of the checkpoint's table).
struct Rope {
    float* qkv; const __nv_bfloat16* table;
    __device__ void operator()(int64_t i) const {
        int64_t t = i / DIM;               // i counts the DIM pairs of q and k
        int pair = i % DIM;
        const __nv_bfloat16* f = table + (t * (HEAD_DIM / 2) + pair % (HEAD_DIM / 2)) * 2;
        float c = __bfloat162float(f[0]), s = __bfloat162float(f[1]);
        float* p = qkv + t * 3 * DIM + 2 * pair;
        float a = p[0], b = p[1];
        p[0] = a * c - b * s;
        p[1] = b * c + a * s;
    }
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
    v = warp_sum(v);
    int warps = blockDim.x / 32;
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = v;
    __syncthreads();
    float sum = 0.0f;
    for (int i = 0; i < warps; ++i) sum += shared[i];
    __syncthreads();
    return sum;
}

// One block per row of DIM. center = 0: RMSNorm (bias null); center = 1: LayerNorm.
__global__ void norm_kernel(const float* x, const float* w, const float* bias, float* y, int center, float eps) {
    __shared__ float shared[8];
    int64_t row = (int64_t)blockIdx.x * DIM;
    float sum = 0.0f, squares = 0.0f, mean = 0.0f;
    if (center) {
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) sum += x[row + d];
        mean = block_sum(sum, shared) / DIM;
    }
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) { float v = x[row + d] - mean; squares += v * v; }
    float scale = rsqrtf(block_sum(squares, shared) / DIM + eps);
    for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
        float v = (x[row + d] - mean) * scale * w[d];
        y[row + d] = bias ? v + bias[d] : v;
    }
}

// One block per row and head, one thread per key of the window (t - window, t]. The `history` rows
// before qkv are keys and values too; there is nothing before them.
__global__ void attention_kernel(const float* qkv, float* out, int history) {
    __shared__ float weight[MAX_WINDOW];
    __shared__ float shared[MAX_WINDOW / 32];
    const int window = blockDim.x;
    int64_t t = blockIdx.x / HEADS;
    int h = blockIdx.x % HEADS, j = threadIdx.x;
    const float* q = qkv + t * 3 * DIM + h * HEAD_DIM;
    int64_t key = t - (window - 1) + j;
    float score = -INFINITY;
    if (key >= -history) {
        const float* k = qkv + key * 3 * DIM + DIM + h * HEAD_DIM;
        float dot = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * k[d];
        score = dot * 0.125f;  // 1 / sqrt(64)
    }
    weight[j] = score;
    __syncthreads();
    float top = -INFINITY;
    for (int i = 0; i < window; ++i) top = fmaxf(top, weight[i]);
    __syncthreads();
    float e = key >= -history ? expf(score - top) : 0.0f;
    float total = block_sum(e, shared);
    weight[j] = e / total;
    __syncthreads();
    if (j < HEAD_DIM) {
        float sum = 0.0f;
        for (int i = 0; i < window; ++i) {
            int64_t r = t - (window - 1) + i;
            if (r >= -history) sum += weight[i] * qkv[r * 3 * DIM + 2 * DIM + h * HEAD_DIM + j];
        }
        out[t * DIM + h * HEAD_DIM + j] = sum;
    }
}

// Causal convolution of [lines, x_rows, in] to [lines, y_rows, out]. Output row y_start + r of a line
// is made from its input rows x_start + r - lag * dilation. Rows more than `history` before x_start
// count as silence.
struct ConvArgs {
    const void* x; const void* w; const float* alpha; const float* bias; void* y;
    int lines, t, in, out, taps, dilation, x_rows, x_start, history, y_rows, y_start, add, half;
};

constexpr int CONV_ROWS = 128;   // output rows of a block
constexpr int CONV_COLS = 96;    // output channels of a block
constexpr int CONV_TAPS = 7;
constexpr int CONV_HALO = 54;    // (7 taps - 1) * dilation 9
constexpr int CONV_THREADS = 128;
constexpr int SLICE_BYTES = 32;  // input channels handled at a time, in bytes

// v + sin(a v)^2 / a. sin^2 has period pi, so only the fraction of a v / pi matters.
// The Snake activation as in the Descript Audio Codec (MIT, LICENSES/descript-audio-codec.txt).
__device__ __forceinline__ float snake(float v, float a) {
    float u = a * v * 0.318309886183790672f;
    float s = sinpif(u - rintf(u));
    return v + s * s / (a + 1e-9f);
}

// Reads the next slice of input channels, after the Snake, and of weights into shared memory.
__device__ __forceinline__ void load_f32(const ConvArgs& a, const float* x, const float* w, int first_channel, int first_row, int rows,
                                         float* xs, float* ws) {
    constexpr int K = SLICE_BYTES / 4;
    for (int n = threadIdx.x; n < rows * K; n += CONV_THREADS) {
        int q = n / K, i = n % K, r = first_row + q, c = first_channel + i;
        float v = 0.0f;
        if (r >= -a.history && r < a.t && c < a.in) {
            v = x[(int64_t)r * a.in + c];
            if (a.alpha) v = snake(v, a.alpha[c]);
        }
        xs[i * (CONV_ROWS + CONV_HALO) + q] = v;
    }
    int vectors = a.taps * CONV_COLS * K / 4;
    for (int n = threadIdx.x; n < vectors; n += CONV_THREADS) ((float4*)ws)[n] = ((const float4*)w)[n];
}

// Weights are packed [output block][slice][tap][channel in slice][output].
__global__ void conv_f32_kernel(ConvArgs a) {
    constexpr int K = SLICE_BYTES / 4, R = 4, V = 6;  // a thread sums 4 rows of 6 x 4 outputs
    __shared__ alignas(16) float xs[K * (CONV_ROWS + CONV_HALO)];
    __shared__ alignas(16) float ws[CONV_TAPS * K * CONV_COLS];
    const int col_blocks = (a.out + CONV_COLS - 1) / CONV_COLS, row_blocks = (a.t + CONV_ROWS - 1) / CONV_ROWS;
    const int col_block = blockIdx.x % col_blocks, row_block = blockIdx.x / col_blocks % row_blocks;
    const int64_t line = blockIdx.x / col_blocks / row_blocks;
    const int halo = (a.taps - 1) * a.dilation, slices = (a.in + K - 1) / K, step = a.taps * K * CONV_COLS;
    const float* x = (const float*)a.x + (line * a.x_rows + a.x_start) * a.in;
    const float* w = (const float*)a.w + (int64_t)col_block * slices * step;
    const int row = threadIdx.x / 4 * R, col = threadIdx.x % 4 * V;
    float4 sum[R][V];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < V; ++v) sum[r][v] = make_float4(0, 0, 0, 0);
    for (int slice = 0; slice < slices; ++slice, w += step) {
        load_f32(a, x, w, slice * K, row_block * CONV_ROWS - halo, CONV_ROWS + halo, xs, ws);
        __syncthreads();
        for (int k = 0; k < a.taps; ++k) {
            const float* xk = xs + k * a.dilation + row;
            const float4* wk = (const float4*)(ws + k * K * CONV_COLS) + col;
#pragma unroll
            for (int i = 0; i < K; ++i) {
                float in[R];
#pragma unroll
                for (int r = 0; r < R; ++r) in[r] = xk[i * (CONV_ROWS + CONV_HALO) + r];
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    float4 q = wk[i * (CONV_COLS / 4) + v];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        sum[r][v].x += q.x * in[r]; sum[r][v].y += q.y * in[r];
                        sum[r][v].z += q.z * in[r]; sum[r][v].w += q.w * in[r];
                    }
                }
            }
        }
        __syncthreads();
    }
    float* y = (float*)a.y + (line * a.y_rows + a.y_start + (int64_t)row_block * CONV_ROWS + row) * a.out;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row_block * CONV_ROWS + row + r >= a.t) break;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            const float s[4] = {sum[r][v].x, sum[r][v].y, sum[r][v].z, sum[r][v].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int o = col_block * CONV_COLS + (col + v) * 4 + j;
                if (o >= a.out) break;
                float value = a.bias ? s[j] + a.bias[o] : s[j];
                y[(int64_t)r * a.out + o] = a.add ? y[(int64_t)r * a.out + o] + value : value;
            }
        }
    }
}

// Four 8x8 FP16 tiles; each lane gives the 16-byte row lane % 8 of tile lane / 8.
__device__ __forceinline__ void load_tiles(uint32_t r[4], const half* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(row)));
}

// c[16x8] += a[16x16] b[16x8]
__device__ __forceinline__ void multiply_add(float c[4], const uint32_t a[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// FP16 on tensor cores. Weights are packed [panel of 32 outputs][slice][tap][output][channel in
// slice]. A warp sums 16 * M rows of 8 * N outputs; a block has WR x WC warps. Many rows per block
// share one read of the weights; small blocks spread a short input over more of the GPU.
constexpr int PANEL = 32;
template <int M_, int N_, int WR_, int WC_>
struct Shape {
    static constexpr int M = M_, N = N_, WR = WR_, WC = WC_;
    static constexpr int ROWS = 16 * M * WR, COLS = 8 * N * WC, THREADS = 32 * WR * WC;
    static_assert(COLS % PANEL == 0 && N % 2 == 0, "whole panels and pairs of tiles");
};

// The same Snake for FP16 results: a short series for sin(pi f), |f| <= 1/2, off by at most 4e-6.
__device__ __forceinline__ float snake_short(float v, float a) {
    float u = a * v * 0.318309886183790672f;
    float f = 3.14159265358979324f * (u - rintf(u)), g = f * f;
    float s = f * (1.0f + g * (-1.6666667e-1f + g * (8.3333333e-3f + g * (-1.9841270e-4f + g * 2.7557319e-6f))));
    return v + s * s / (a + 1e-9f);
}

template <class S>
__global__ void conv_f16_kernel(ConvArgs a) {
    constexpr int K = SLICE_BYTES / 2, M = S::M, N = S::N;
    __shared__ alignas(16) half xs[K * (S::ROWS + CONV_HALO)];
    __shared__ alignas(16) half ws[CONV_TAPS * K * S::COLS];
    const int col_blocks = (a.out + S::COLS - 1) / S::COLS, row_blocks = (a.t + S::ROWS - 1) / S::ROWS;
    const int col_block = blockIdx.x % col_blocks, row_block = blockIdx.x / col_blocks % row_blocks;
    const int64_t line = blockIdx.x / col_blocks / row_blocks;
    const int halo = (a.taps - 1) * a.dilation, slices = (a.in + K - 1) / K, step = a.taps * K * PANEL;
    const int64_t panel_size = (int64_t)slices * step;
    const int first_panel = col_block * (S::COLS / PANEL), panels = (a.out + PANEL - 1) / PANEL;
    const int first_row = row_block * S::ROWS;
    const half* x = (const half*)a.x + (line * a.x_rows + a.x_start) * a.in;
    const half* w = (const half*)a.w + first_panel * panel_size;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = warp / S::WC * 16 * M, col = warp % S::WC * 8 * N;
    const int tile = lane / 8, line8 = lane % 8;
    float sum[M][N][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[m][n][j] = 0.0f;
    constexpr int PER_TAP = PANEL * K / 8, PANELS = S::COLS / PANEL;  // vectors of a panel
    constexpr int XN = ((S::ROWS + CONV_HALO) * (K / 4) + S::THREADS - 1) / S::THREADS;
    constexpr int WN = (CONV_TAPS * PER_TAP * PANELS + S::THREADS - 1) / S::THREADS;
    uint2 next_x[XN];
    float4 next_w[WN];
    // Reads a slice of input channels, four at a time, and of weights into registers. The reads run
    // while the slice before is multiplied.
    auto fetch = [&](int slice) {
#pragma unroll
        for (int i = 0; i < XN; ++i) {
            int n = i * S::THREADS + threadIdx.x, r = first_row - halo + n / (K / 4), c = slice * K + n % (K / 4) * 4;
            next_x[i] = make_uint2(0, 0);
            if (r < first_row + S::ROWS && r >= -a.history && r < a.t && c < a.in) next_x[i] = *(const uint2*)(x + (int64_t)r * a.in + c);
        }
#pragma unroll
        for (int i = 0; i < WN; ++i) {
            int n = i * S::THREADS + threadIdx.x, panel = n / PER_TAP % PANELS, k = n / PER_TAP / PANELS;
            next_w[i] = make_float4(0, 0, 0, 0);
            if (k < a.taps && first_panel + panel < panels)
                next_w[i] = ((const float4*)(w + slice * (int64_t)step + panel * panel_size))[k * PER_TAP + n % PER_TAP];
        }
    };
    // Puts them, after the Snake, into shared memory.
    auto place = [&](int slice) {
#pragma unroll
        for (int i = 0; i < XN; ++i) {
            int n = i * S::THREADS + threadIdx.x, c = slice * K + n % (K / 4) * 4;
            if (n >= (S::ROWS + halo) * (K / 4)) break;
            uint2 four = next_x[i];  // two half2
            if (a.alpha && c < a.in) {
                float4 p = *(const float4*)(a.alpha + c);
                float2 u = __half22float2(*(half2*)&four.x), v = __half22float2(*(half2*)&four.y);
                *(half2*)&four.x = __float22half2_rn(make_float2(snake_short(u.x, p.x), snake_short(u.y, p.y)));
                *(half2*)&four.y = __float22half2_rn(make_float2(snake_short(v.x, p.z), snake_short(v.y, p.w)));
            }
            ((uint2*)xs)[n] = four;
        }
#pragma unroll
        for (int i = 0; i < WN; ++i) {
            int n = i * S::THREADS + threadIdx.x;
            if (n < a.taps * PER_TAP * PANELS) ((float4*)ws)[n] = next_w[i];
        }
    };
    fetch(0);
    for (int slice = 0; slice < slices; ++slice) {
        place(slice);
        __syncthreads();
        if (slice + 1 < slices) fetch(slice + 1);
        for (int k = 0; k < a.taps; ++k) {
            uint32_t in[M][4];
#pragma unroll
            for (int m = 0; m < M; ++m)
                load_tiles(in[m], xs + (k * a.dilation + row + m * 16 + line8 + tile % 2 * 8) * K + tile / 2 * 8);
#pragma unroll
            for (int n = 0; n < N; n += 2) {
                uint32_t weight[4];
                load_tiles(weight, ws + (k * S::COLS + col + n * 8 + line8 + tile / 2 * 8) * K + tile % 2 * 8);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    multiply_add(sum[m][n], in[m], weight);
                    multiply_add(sum[m][n + 1], in[m], weight + 2);
                }
            }
        }
        __syncthreads();
    }
    half* y = (half*)a.y + (line * a.y_rows + a.y_start) * a.out;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                int64_t r = (int64_t)first_row + row + m * 16 + j / 2 * 8 + lane / 4;
                int o = col_block * S::COLS + col + n * 8 + lane % 4 * 2;
                if (r >= a.t || o >= a.out) continue;
                float2 v = {sum[m][n][j], sum[m][n][j + 1]};
                if (a.bias) { v.x += a.bias[o]; v.y += a.bias[o + 1]; }
                half2* to = (half2*)(y + r * a.out + o);
                if (a.add) { float2 old = __half22float2(*to); v.x += old.x; v.y += old.y; }
                *to = __float22half2_rn(v);
            }
}

template <class S>
int blocks_of(const ConvArgs& a) { return a.lines * ((a.t + S::ROWS - 1) / S::ROWS) * ((a.out + S::COLS - 1) / S::COLS); }
template <class S>
void run_f16(const ConvArgs& a, cudaStream_t s) { conv_f16_kernel<S><<<blocks_of<S>(a), S::THREADS, 0, s>>>(a); }

using Large = Shape<2, 12, 8, 1>;  // 256 rows, 96 outputs
using Small = Shape<1, 2, 2, 2>;   // 32 rows, 32 outputs
constexpr int FEW_BLOCKS = 48;     // about one per core of the GPU; fewer Large blocks leave it idle

// tanh(conv(snake(x)) + bias) onto one channel. A warp walks down 32 rows; every lane keeps the
// partial sums of the seven rows its channels still contribute to.
template <class T>
__global__ void tail_kernel(ConvArgs a) {
    constexpr int ROWS = 32;
    const int row_blocks = (a.t + 4 * ROWS - 1) / (4 * ROWS), lane = threadIdx.x % 32;
    const int64_t line = blockIdx.x / row_blocks;
    const int first = (blockIdx.x % row_blocks * 4 + threadIdx.x / 32) * ROWS;
    const T* x = (const T*)a.x + (line * a.x_rows + a.x_start) * a.in;
    const float* w = (const float*)a.w;  // [taps, in]
    float* y = (float*)a.y + line * a.y_rows + a.y_start;
    float sum[CONV_TAPS] = {};
    for (int r = first - (CONV_TAPS - 1); r < first + ROWS && r < a.t; ++r) {
        if (r >= -a.history) {
            for (int c = lane; c < a.in; c += 32) {
                float v = snake((float)x[(int64_t)r * a.in + c], a.alpha[c]);
#pragma unroll
                for (int lag = 0; lag < CONV_TAPS; ++lag) sum[lag] += w[(CONV_TAPS - 1 - lag) * a.in + c] * v;
            }
        }
        if (r >= first) {
            float v = warp_sum(sum[0]) + *a.bias;
            if (lane == 0) {
                float e = expm1f(-2.0f * fabsf(v));
                y[r] = copysignf(-e / (e + 2.0f), v);
            }
        }
#pragma unroll
        for (int lag = 0; lag + 1 < CONV_TAPS; ++lag) sum[lag] = sum[lag + 1];
        sum[CONV_TAPS - 1] = 0.0f;
    }
}

// Whether every row that is read or written lies in its own line. A single line may have its history
// before the start of x: the decoder passes a pointer into a larger buffer.
bool rows_fit(const ConvArgs& a) {
    return a.lines >= 0 && a.t >= 0 && a.x_start >= 0 && a.y_start >= 0 && a.history >= 0
        && (int64_t)a.x_start + a.t <= a.x_rows && (int64_t)a.y_start + a.t <= a.y_rows
        && (a.lines <= 1 || a.history <= a.x_start);
}

}  // namespace

extern "C" {

// A stream and a cuBLAS handle that works on it. Both are null after an error.
int fuego_codec_open(cudaStream_t* s, cublasHandle_t* blas) {
    *s = nullptr;
    *blas = nullptr;
    int rc = cudaStreamCreate(s);
    if (rc != 0) { *s = nullptr; return rc; }
    rc = cublasCreate(blas);
    if (rc == 0 && (rc = cublasSetStream(*blas, *s)) == 0) return 0;
    if (*blas) cublasDestroy(*blas);
    cudaStreamDestroy(*s);
    *s = nullptr;
    *blas = nullptr;
    return rc;
}

void fuego_codec_close(cudaStream_t s, cublasHandle_t blas) {
    cudaStreamSynchronize(s);
    cublasDestroy(blas);
    cudaStreamDestroy(s);
}

// y[t] = beta y[t] + W x[t] for t rows; W is [m, k] row-major, x [t, k], y [t, m].
int fuego_codec_gemm(const float* w, const float* x, float* y, int m, int k, int t, float beta, cublasHandle_t blas) {
    if (t <= 0) return 0;
    const float one = 1.0f;
    return cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, t, k, &one, w, k, x, k, &beta, y, m);
}

int fuego_codec_conv(const ConvArgs* a, cudaStream_t s) {
    if (!rows_fit(*a) || a->taps < 1 || a->taps > CONV_TAPS || (a->taps - 1) * a->dilation > CONV_HALO) return (int)cudaErrorInvalidValue;
    int blocks = a->lines * ((a->t + CONV_ROWS - 1) / CONV_ROWS) * ((a->out + CONV_COLS - 1) / CONV_COLS);
    if (blocks <= 0) return 0;
    if (a->half) {
        if (a->in % 4 || a->out % 2) return (int)cudaErrorInvalidValue;  // vector reads and writes
        if (a->t <= Small::ROWS || blocks_of<Large>(*a) < FEW_BLOCKS) run_f16<Small>(*a, s);
        else run_f16<Large>(*a, s);
        return 0;
    }
    conv_f32_kernel<<<blocks, CONV_THREADS, 0, s>>>(*a);
    return 0;
}

int fuego_codec_tail(const ConvArgs* a, cudaStream_t s) {
    if (!rows_fit(*a) || a->taps != CONV_TAPS || a->dilation != 1 || a->out != 1 || !a->alpha || !a->bias) return (int)cudaErrorInvalidValue;
    int blocks = a->lines * ((a->t + CONV_ROWS - 1) / CONV_ROWS);
    if (blocks > 0 && a->half) tail_kernel<half><<<blocks, CONV_THREADS, 0, s>>>(*a);
    if (blocks > 0 && !a->half) tail_kernel<float><<<blocks, CONV_THREADS, 0, s>>>(*a);
    return 0;
}

void fuego_codec_to_half(const float* x, void* y, int64_t n, cudaStream_t s) { each(n, Convert<half, float>{x, (half*)y}, s); }
void fuego_codec_to_float(const void* x, float* y, int64_t n, cudaStream_t s) { each(n, Convert<float, half>{(const half*)x, y}, s); }

void fuego_codec_embed(const int* rows, const float* table, float* out, int t, cudaStream_t s) {
    each((int64_t)t * DIM, Embed{rows, table, out}, s);
}
void fuego_codec_add_bias(float* x, const float* bias, int c, int t, cudaStream_t s) {
    each((int64_t)t * c, AddBias{x, bias, c}, s);
}
void fuego_codec_gelu(float* x, const float* bias, int c, int t, cudaStream_t s) {
    each((int64_t)t * c, Gelu{x, bias, c}, s);
}
void fuego_codec_silu_mul(float* gate, const float* up, int c, int t, cudaStream_t s) {
    each((int64_t)t * c, SiluMul{gate, up}, s);
}
void fuego_codec_scaled_add(float* x, const float* y, const float* bias, const float* gamma, int c, int t, cudaStream_t s) {
    each((int64_t)t * c, ScaledAdd{x, y, bias, gamma, c}, s);
}
void fuego_codec_depthwise(const float* x, const float* w, const float* bias, float* y, int c, int t, cudaStream_t s) {
    each((int64_t)t * c, Depthwise{x, w, bias, y, c}, s);
}
void fuego_codec_rope(float* qkv, const void* table, int t, cudaStream_t s) {
    each((int64_t)t * DIM, Rope{qkv, (const __nv_bfloat16*)table}, s);
}
// Puts the `rows` rows in `kept` before the `t` rows at x, then keeps the last `rows` of them all. Rows
// at x are `pitch` bytes apart, and `width` bytes of each are carried.
int fuego_codec_carry(void* x, void* kept, int rows, int t, int64_t width, int64_t pitch, cudaStream_t s) {
    char* before = (char*)x - rows * pitch;
    int rc = cudaMemcpy2DAsync(before, pitch, kept, width, width, rows, cudaMemcpyDeviceToDevice, s);
    if (rc != 0) return rc;
    return cudaMemcpy2DAsync(kept, width, before + t * pitch, pitch, width, rows, cudaMemcpyDeviceToDevice, s);
}
void fuego_codec_norm(const float* x, const float* w, const float* bias, float* y, int t, int center, float eps, cudaStream_t s) {
    norm_kernel<<<t, 256, 0, s>>>(x, w, bias, y, center, eps);
}
// `window` rows per query, itself included: a multiple of 32 from HEAD_DIM to MAX_WINDOW.
int fuego_codec_attention(const float* qkv, float* out, int t, int window, int history, cudaStream_t s) {
    if (history < 0 || window < HEAD_DIM || window > MAX_WINDOW || window % 32) return (int)cudaErrorInvalidValue;
    attention_kernel<<<t * HEADS, window, 0, s>>>(qkv, out, history);
    return 0;
}

}  // extern "C"
