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

#include "spark.h"

namespace {

constexpr int HEADS = 16;
constexpr int HEAD_DIM = 64;
constexpr int DIM = HEADS * HEAD_DIM;
constexpr int CODEBOOKS = 10;
constexpr int DW_TAPS = 7;

// The error of the launches before, which CUDA itself reports only when asked.
int launched() { return (int)cudaGetLastError(); }

// Runs f(i) for every i < n; each thread takes 8 elements.
template <class F>
__global__ void each_kernel(int64_t n, F f) {
    for (int j = 0; j < 8; ++j) {
        int64_t i = ((int64_t)blockIdx.x * 8 + j) * blockDim.x + threadIdx.x;
        if (i < n) f(i);
    }
}

template <class F>
int each(int64_t n, F f, cudaStream_t s) {
    if (n <= 0) return 0;
    each_kernel<<<(unsigned)((n + 2047) / 2048), 256, 0, s>>>(n, f);
    return launched();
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

// Several lines in one buffer: `t` rows of each, `pitch` rows from one line to the next.
__device__ __forceinline__ int64_t row_of_line(int64_t row, int t, int pitch) { return row / t * pitch + row % t; }

// x += (y + bias) * gamma; the lines of x are `pitch` rows apart, those of y have no gaps.
struct ScaledAdd {
    float* x; const float* y; const float* bias; const float* gamma; int c, t, pitch;
    __device__ void operator()(int64_t i) const {
        int k = i % c;
        float* to = x + row_of_line(i / c, t, pitch) * c + k;
        // Written out: whether the compiler fuses x + y * gamma by itself depends on the code around it.
        *to = fmaf(bias ? y[i] + bias[k] : y[i], gamma[k], *to);
    }
};

struct Depthwise {
    const float* x; const float* w; const float* bias; float* y; int c, t, pitch;
    __device__ void operator()(int64_t i) const {
        int k = i % c;
        const float* now = x + row_of_line(i / c, t, pitch) * c + k;
        float sum = bias[k];
        for (int j = 0; j < DW_TAPS; ++j) sum += w[k * DW_TAPS + j] * now[-(int64_t)(DW_TAPS - 1 - j) * c];
        y[i] = sum;
    }
};

// Moves `t` rows of c values of each line to where the lines are `to_pitch` rows apart.
struct MoveRows {
    const float* from; float* to; int c, t, from_pitch, to_pitch;
    __device__ void operator()(int64_t i) const {
        to[row_of_line(i / c, t, to_pitch) * c + i % c] = from[row_of_line(i / c, t, from_pitch) * c + i % c];
    }
};

// Four-byte words between each line's own memory [rows, width] and `rows` rows of the line at x.
struct CarryRows {
    uint32_t* kept[MAX_LINES]; uint32_t* x; int64_t line_pitch, pitch, width; int rows, save;
    __device__ void operator()(int64_t i) const {
        int64_t line = i / (rows * width), word = i % (rows * width);
        uint32_t* here = x + line * line_pitch + word / width * pitch + word % width;
        if (save) kept[line][word] = *here;
        else *here = kept[line][word];
    }
};

// q and k of a [q | k | v] row, by the row's cos and sin in BF16 (the precision of the checkpoint's table).
// Each line has `t` rows, the first at table row `start`.
struct Rope {
    float* qkv; const __nv_bfloat16* table; int t_line; int start[MAX_LINES];
    __device__ void operator()(int64_t i) const {
        int64_t t = i / DIM;               // i counts the DIM pairs of q and k
        int pair = i % DIM;
        const __nv_bfloat16* f = table + ((start[t / t_line] + t % t_line) * (HEAD_DIM / 2) + pair % (HEAD_DIM / 2)) * 2;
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

// A block does `group` rows of one head, at most CODEC_GROUP, so that these rows share one read of their keys and values.
// Thread j weighs key j of each row's window (t - window, t]. The `history` rows before a line's first are
// keys and values too; there is nothing before them. qkv holds `t_line` rows of each line, `pitch` rows
// apart, and out the same rows without gaps.
struct Lines { int t_line, pitch, group; int history[MAX_LINES]; };
template <int WINDOW>
__global__ void __launch_bounds__(WINDOW) attention_kernel(const float* qkv, float* out, Lines lines) {
    constexpr int WARPS = WINDOW / 32, MINE = CODEC_GROUP * HEAD_DIM / WINDOW;
    __shared__ alignas(16) float queries[HEAD_DIM][CODEC_GROUP];
    __shared__ float weight[CODEC_GROUP][WINDOW];
    __shared__ float part[CODEC_GROUP][WARPS];
    const int groups = (lines.t_line + lines.group - 1) / lines.group, h = blockIdx.x % HEADS, j = threadIdx.x, warp = j / 32;
    const int line = blockIdx.x / HEADS / groups, first = blockIdx.x / HEADS % groups * lines.group;
    const int rows = min(lines.group, lines.t_line - first), history = lines.history[line];
    // Row r of the group sees key c of the block as key c - r of its window.
    const int oldest = first - (WINDOW - 1), keys = WINDOW - 1 + rows;
    qkv += (int64_t)line * lines.pitch * 3 * DIM + h * HEAD_DIM;
    for (int i = j; i < rows * HEAD_DIM; i += WINDOW) {
        const int r = i / HEAD_DIM, d = i % HEAD_DIM;
        queries[d][r] = qkv[(int64_t)(first + r) * 3 * DIM + d];
    }
    __syncthreads();
    for (int c = j; c < keys; c += WINDOW) {
        const int key = oldest + c;
        const float* k = qkv + (int64_t)key * 3 * DIM + DIM;
        float dot[CODEC_GROUP];
#pragma unroll
        for (int r = 0; r < CODEC_GROUP; ++r) dot[r] = 0.0f;
        if (key >= -history) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                const float kd = k[d];
#pragma unroll
                for (int r = 0; r < CODEC_GROUP; r += 4) {
                    if (r >= rows) break;
                    const float4 q = *(const float4*)(queries[d] + r);
                    dot[r] = fmaf(q.x, kd, dot[r]); dot[r + 1] = fmaf(q.y, kd, dot[r + 1]);
                    dot[r + 2] = fmaf(q.z, kd, dot[r + 2]); dot[r + 3] = fmaf(q.w, kd, dot[r + 3]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < CODEC_GROUP; ++r) {
            const int i = c - r;
            if (r < rows && i >= 0 && i < WINDOW) weight[r][i] = key >= -history ? dot[r] * 0.125f : -INFINITY;  // 1 / sqrt(64)
        }
    }
    __syncthreads();
    // Softmax of each row over its window.
    for (int r = 0; r < rows; ++r) {
        float top = weight[r][j];
        for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
        if (j % 32 == 0) part[r][warp] = top;
    }
    __syncthreads();
    float mine[CODEC_GROUP];
    for (int r = 0; r < rows; ++r) {
        float top = -INFINITY;
        for (int w = 0; w < WARPS; ++w) top = fmaxf(top, part[r][w]);
        mine[r] = oldest + r + j >= -history ? expf(weight[r][j] - top) : 0.0f;
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        const float v = warp_sum(mine[r]);
        if (j % 32 == 0) part[r][warp] = v;
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        float total = 0.0f;
        for (int w = 0; w < WARPS; ++w) total += part[r][w];
        weight[r][j] = mine[r] / total;
    }
    __syncthreads();
    // Thread j sums value j % 64 of every (WINDOW / 64)th row.
    const int d = j % HEAD_DIM, r0 = j / HEAD_DIM;
    float sum[MINE];
#pragma unroll
    for (int m = 0; m < MINE; ++m) sum[m] = 0.0f;
    for (int c = max(0, -history - oldest); c < keys; ++c) {
        const float v = qkv[(int64_t)(oldest + c) * 3 * DIM + 2 * DIM + d];
#pragma unroll
        for (int m = 0; m < MINE; ++m) {
            const int r = r0 + m * (WINDOW / HEAD_DIM), i = c - r;
            if (r < rows && i >= 0 && i < WINDOW) sum[m] = fmaf(weight[r][i], v, sum[m]);
        }
    }
    out += ((int64_t)line * lines.t_line + first) * DIM + h * HEAD_DIM + d;
#pragma unroll
    for (int m = 0; m < MINE; ++m) {
        const int r = r0 + m * (WINDOW / HEAD_DIM);
        if (r < rows) out[(int64_t)r * DIM] = sum[m];
    }
}

// Causal convolution of [lines, x_rows, in] to [lines, y_rows, out]. Output row y_start + r of a line
// is made from its input rows x_start + r - lag * dilation. Rows more than `history` before x_start
// count as silence.
struct ConvArgs {
    const void* x; const void* w; const float* alpha; const float* bias; void* y;
    int lines, t, in, out, taps, dilation, x_rows, x_start, history, y_rows, y_start, add, half;
};

constexpr int CONV_TAPS = 7;
constexpr int CONV_HALO = 54;    // (7 taps - 1) * dilation 9
static_assert(CONV_THREADS == CONV_ROWS / CONV_R * (CONV_COLS / 4 / CONV_V), "a thread for every sum");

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
__global__ void __launch_bounds__(CONV_THREADS) conv_f32_kernel(ConvArgs a) {
    constexpr int K = SLICE_BYTES / 4, R = CONV_R, V = CONV_V;
    __shared__ alignas(16) float xs[K * (CONV_ROWS + CONV_HALO)];
    __shared__ alignas(16) float ws[CONV_TAPS * K * CONV_COLS];
    const int col_blocks = (a.out + CONV_COLS - 1) / CONV_COLS, row_blocks = (a.t + CONV_ROWS - 1) / CONV_ROWS;
    const int col_block = blockIdx.x % col_blocks, row_block = blockIdx.x / col_blocks % row_blocks;
    const int64_t line = blockIdx.x / col_blocks / row_blocks;
    const int halo = (a.taps - 1) * a.dilation, slices = (a.in + K - 1) / K, step = a.taps * K * CONV_COLS;
    const float* x = (const float*)a.x + (line * a.x_rows + a.x_start) * a.in;
    const float* w = (const float*)a.w + (int64_t)col_block * slices * step;
    const int row = threadIdx.x / (CONV_COLS / 4 / V) * R, col = threadIdx.x % (CONV_COLS / 4 / V) * V;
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
                        sum[r][v].x = fmaf(q.x, in[r], sum[r][v].x); sum[r][v].y = fmaf(q.y, in[r], sum[r][v].y);
                        sum[r][v].z = fmaf(q.z, in[r], sum[r][v].z); sum[r][v].w = fmaf(q.w, in[r], sum[r][v].w);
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

// FP16 on tensor cores. Weights are packed [panel of CONV_PANEL outputs][slice][tap][output][channel in
// slice]. A warp sums 16 * M rows of 8 * N outputs; a block has WR x WC warps. Many rows per block
// share one read of the weights; small blocks spread a short input over more of the GPU.
template <int M_, int N_, int WR_, int WC_>
struct Shape {
    static constexpr int M = M_, N = N_, WR = WR_, WC = WC_;
    static constexpr int ROWS = 16 * M * WR, COLS = 8 * N * WC, THREADS = 32 * WR * WC;
    static_assert(COLS % CONV_PANEL == 0 && N % 2 == 0, "whole panels and pairs of tiles");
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
    const int halo = (a.taps - 1) * a.dilation, slices = (a.in + K - 1) / K, step = a.taps * K * CONV_PANEL;
    const int64_t panel_size = (int64_t)slices * step;
    const int first_panel = col_block * (S::COLS / CONV_PANEL), panels = (a.out + CONV_PANEL - 1) / CONV_PANEL;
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
    constexpr int PER_TAP = CONV_PANEL * K / 8, PANELS = S::COLS / CONV_PANEL;  // vectors of a panel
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

using Large = Shape<CONV_LARGE[0], CONV_LARGE[1], CONV_LARGE[2], CONV_LARGE[3]>;
using Small = Shape<CONV_SMALL[0], CONV_SMALL[1], CONV_SMALL[2], CONV_SMALL[3]>;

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

// A stream and a cuBLAS handle that works on it. Both are null after an error. The stream does not wait for the
// default one, nor the other way round, so every copy and every clearing for it must be on it too.
int fuego_codec_open(cudaStream_t* s, cublasHandle_t* blas) {
    *s = nullptr;
    *blas = nullptr;
    int rc = cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    if (rc != 0) { *s = nullptr; return rc; }
    rc = cublasCreate(blas);
    if (rc == 0 && (rc = cublasSetStream(*blas, *s)) == 0) return 0;
    if (*blas) cublasDestroy(*blas);
    cudaStreamDestroy(*s);
    *s = nullptr;
    *blas = nullptr;
    return rc;
}

// To or from the host, in the order of the stream. On a machine whose GPU reads the host's memory itself, the copy may
// still run when this returns: wait for the stream before the host memory is used or freed.
int fuego_codec_copy(void* to, const void* from, int64_t bytes, cudaStream_t s) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDefault, s);
}

int fuego_codec_clear(void* p, int64_t bytes, cudaStream_t s) { return cudaMemsetAsync(p, 0, bytes, s); }

int fuego_codec_wait(cudaStream_t s) { return cudaStreamSynchronize(s); }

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
        // Fewer Large blocks than cores leave the GPU idle.
        if (a->t <= Small::ROWS || blocks_of<Large>(*a) < GPU_CORES) run_f16<Small>(*a, s);
        else run_f16<Large>(*a, s);
        return launched();
    }
    conv_f32_kernel<<<blocks, CONV_THREADS, 0, s>>>(*a);
    return launched();
}

int fuego_codec_tail(const ConvArgs* a, cudaStream_t s) {
    if (!rows_fit(*a) || a->taps != CONV_TAPS || a->dilation != 1 || a->out != 1 || !a->alpha || !a->bias) return (int)cudaErrorInvalidValue;
    int blocks = a->lines * ((a->t + CONV_ROWS - 1) / CONV_ROWS);
    if (blocks <= 0) return 0;
    if (a->half) tail_kernel<half><<<blocks, CONV_THREADS, 0, s>>>(*a);
    else tail_kernel<float><<<blocks, CONV_THREADS, 0, s>>>(*a);
    return launched();
}

int fuego_codec_to_half(const float* x, void* y, int64_t n, cudaStream_t s) { return each(n, Convert<half, float>{x, (half*)y}, s); }
int fuego_codec_to_float(const void* x, float* y, int64_t n, cudaStream_t s) { return each(n, Convert<float, half>{(const half*)x, y}, s); }

int fuego_codec_embed(const int* rows, const float* table, float* out, int t, cudaStream_t s) {
    return each((int64_t)t * DIM, Embed{rows, table, out}, s);
}
int fuego_codec_add_bias(float* x, const float* bias, int c, int t, cudaStream_t s) {
    return each((int64_t)t * c, AddBias{x, bias, c}, s);
}
int fuego_codec_gelu(float* x, const float* bias, int c, int t, cudaStream_t s) {
    return each((int64_t)t * c, Gelu{x, bias, c}, s);
}
int fuego_codec_silu_mul(float* gate, const float* up, int c, int t, cudaStream_t s) {
    return each((int64_t)t * c, SiluMul{gate, up}, s);
}
int fuego_codec_scaled_add(float* x, const float* y, const float* bias, const float* gamma, int c, int t, cudaStream_t s) {
    return each((int64_t)t * c, ScaledAdd{x, y, bias, gamma, c, t, t}, s);
}
int fuego_codec_lines_scaled_add(
    float* x, const float* y, const float* bias, const float* gamma, int c, int lines, int t, int pitch, cudaStream_t s
) {
    return each((int64_t)lines * t * c, ScaledAdd{x, y, bias, gamma, c, t, pitch}, s);
}
int fuego_codec_depthwise(const float* x, const float* w, const float* bias, float* y, int c, int lines, int t, int pitch, cudaStream_t s) {
    return each((int64_t)lines * t * c, Depthwise{x, w, bias, y, c, t, pitch}, s);
}
// `start`: the table row of each line's first row.
int fuego_codec_rope(float* qkv, const void* table, const int* start, int lines, int t, cudaStream_t s) {
    if (lines < 1 || lines > MAX_LINES || t < 1) return (int)cudaErrorInvalidValue;
    Rope rope{qkv, (const __nv_bfloat16*)table, t, {}};
    for (int i = 0; i < lines; ++i) rope.start[i] = start[i];
    return each((int64_t)lines * t * DIM, rope, s);
}
// `from` and `to` are the first row of the first line.
int fuego_codec_move_rows(const float* from, int from_pitch, float* to, int to_pitch, int c, int lines, int t, cudaStream_t s) {
    return each((int64_t)lines * t * c, MoveRows{from, to, c, t, from_pitch, to_pitch}, s);
}
// fuego_codec_carry for several lines, whose first new rows are `line_pitch` bytes apart, each with its
// own memory. All byte counts are multiples of four.
int fuego_codec_lines_carry(
    void* x, void* const* kept, int lines, int64_t line_pitch, int rows, int t, int64_t width, int64_t pitch, cudaStream_t s
) {
    if (lines < 1 || lines > MAX_LINES || rows < 1 || width > pitch || (rows + t) * pitch > line_pitch) return (int)cudaErrorInvalidValue;
    if (line_pitch % 4 || width % 4 || pitch % 4) return (int)cudaErrorInvalidValue;
    uint32_t* before = (uint32_t*)((char*)x - rows * pitch);
    CarryRows carry{{}, before, line_pitch / 4, pitch / 4, width / 4, rows, 0};
    for (int i = 0; i < lines; ++i) carry.kept[i] = (uint32_t*)kept[i];
    int rc = each(lines * rows * carry.width, carry, s);
    if (rc != 0) return rc;
    carry.x = before + t * carry.pitch;
    carry.save = 1;
    return each(lines * rows * carry.width, carry, s);
}
// Puts the `rows` rows in `kept` before the `t` rows at x, then keeps the last `rows` of them all. Rows
// at x are `pitch` bytes apart, and `width` bytes of each are carried.
int fuego_codec_carry(void* x, void* kept, int rows, int t, int64_t width, int64_t pitch, cudaStream_t s) {
    char* before = (char*)x - rows * pitch;
    int rc = cudaMemcpy2DAsync(before, pitch, kept, width, width, rows, cudaMemcpyDeviceToDevice, s);
    if (rc != 0) return rc;
    return cudaMemcpy2DAsync(kept, width, before + t * pitch, pitch, width, rows, cudaMemcpyDeviceToDevice, s);
}
int fuego_codec_norm(const float* x, const float* w, const float* bias, float* y, int t, int center, float eps, cudaStream_t s) {
    norm_kernel<<<t, 256, 0, s>>>(x, w, bias, y, center, eps);
    return launched();
}
// `window` rows per query, itself included: 128 or 512. qkv is the first
// new row of the first of the lines, which are `pitch` rows apart; `history` rows before each are read.
int fuego_codec_lines_attention(const float* qkv, float* out, int lines, int t, int pitch, int window, const int* history, cudaStream_t s) {
    if (lines < 1 || lines > MAX_LINES || t < 1 || (window != 128 && window != 512)) return (int)cudaErrorInvalidValue;
    // Few rows go to more blocks, so that all cores have work.
    Lines all{t, pitch, min(CODEC_GROUP, max(1, lines * t * HEADS / (2 * GPU_CORES))), {}};
    for (int i = 0; i < lines; ++i) {
        if (history[i] < 0 || (lines > 1 && history[i] > pitch - t)) return (int)cudaErrorInvalidValue;
        all.history[i] = history[i];
    }
    const int blocks = lines * ((t + all.group - 1) / all.group) * HEADS;
    if (window == 512) attention_kernel<512><<<blocks, 512, 0, s>>>(qkv, out, all);
    else attention_kernel<128><<<blocks, 128, 0, s>>>(qkv, out, all);
    return launched();
}

}  // extern "C"
