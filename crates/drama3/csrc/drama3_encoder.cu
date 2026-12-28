// The one kernel only the Drama 3 clip encoder needs; its layers use drama3_codec.cu.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int DIM = 1024;
constexpr int CODE_DIM = 8;
constexpr int THREADS = 256;

// One block per row: the codebook entry with the largest cosine to the projected row, then the row
// minus that entry's projection. Of equal entries the first wins.
__global__ void quantize_kernel(const float* projected, const float* in_bias, const float* unit_book, const float* book, int entries,
                                const float* out_w, const float* out_bias, float* x, int* codes) {
    __shared__ float best_score[THREADS];
    __shared__ int best_entry[THREADS];
    __shared__ int chosen;
    const float* p = projected + (int64_t)blockIdx.x * CODE_DIM;
    float v[CODE_DIM];
    for (int k = 0; k < CODE_DIM; ++k) v[k] = p[k] + in_bias[k];
    // The length of v scales every score alike, so v is not normalized.
    float top = -INFINITY;
    int entry = 0;
    for (int i = threadIdx.x; i < entries; i += THREADS) {
        float score = 0.0f;
        for (int k = 0; k < CODE_DIM; ++k) score += v[k] * unit_book[i * CODE_DIM + k];
        if (score > top) { top = score; entry = i; }
    }
    best_score[threadIdx.x] = top;
    best_entry[threadIdx.x] = entry;
    __syncthreads();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 1; i < THREADS; ++i) {
            if (best_score[i] > best_score[b] || (best_score[i] == best_score[b] && best_entry[i] < best_entry[b])) b = i;
        }
        chosen = best_entry[b];
        codes[blockIdx.x] = chosen;
    }
    __syncthreads();
    const float* e = book + chosen * CODE_DIM;
    float* row = x + (int64_t)blockIdx.x * DIM;
    for (int d = threadIdx.x; d < DIM; d += THREADS) {
        float sum = out_bias[d];
        for (int k = 0; k < CODE_DIM; ++k) sum += out_w[d * CODE_DIM + k] * e[k];
        row[d] -= sum;
    }
}

}  // namespace

extern "C" int fuego_codec_quantize(const float* projected, const float* in_bias, const float* unit_book, const float* book, int entries,
                                    const float* out_w, const float* out_bias, float* x, int* codes, int t, cudaStream_t s) {
    quantize_kernel<<<t, THREADS, 0, s>>>(projected, in_bias, unit_book, book, entries, out_w, out_bias, x, codes);
    return (int)cudaGetLastError();
}
