// The clip encoder with the rounding of SGLang-Omni 4370faa, which runs it in BF16 on PyTorch 2.14.1, cuDNN 9.24.0 and cuBLAS 13.1.
// Layout: rows of the convolutions and the residual of the transformers are stored channel after channel, [channels, rows]; what a
// product writes is stored row after row. Every step rounds where PyTorch's operator of that place rounds, also between two factors.
#include "bf16_lib.h"
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#include <cuda_bf16.h>
#include <cstring>
#include <functional>
#include <unordered_map>
namespace cudnn_frontend { void* cudnn_dlhandle = nullptr; }
namespace fuego_bf16 {
using B = __nv_bfloat16;
__device__ __forceinline__ float f(B x) { return __bfloat162float(x); }
__device__ __forceinline__ float f(float x) { return x; }
template <class T> __device__ __forceinline__ T to(float x);
template <> __device__ __forceinline__ B to<B>(float x) { return __float2bfloat16(x); }
template <> __device__ __forceinline__ float to<float>(float x) { return x; }
#define EACH(i, n) for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < (n); i += gridDim.x * (int64_t)blockDim.x)

// ---- Convolution stack ----
template <class T> __global__ void k_cast(const float* x, T* y, int64_t n) { EACH(i, n) y[i] = to<T>(x[i]); }
/// `pad` zeros, then the snake of a channel's rows, with SGLang-Omni's order of operations (codec_encoder.py, Apache-2.0).
template <class T> __global__ void k_snake(const T* x, const float* alpha, B* y, int channels, int64_t rows, int pad) {
    const int64_t wide = rows + pad;
    EACH(i, channels * wide) {
        int64_t c = i / wide, r = i - c * wide - pad; if (r < 0) { y[i] = to<B>(0.f); continue; }
        float v = f(x[c * rows + r]), a = alpha[c], s = sinf(__fmul_rn(a, v)), inverse = 1.f / __fadd_rn(a, 1e-9f); y[i] = to<B>(__fmaf_rn(inverse, __fmul_rn(s, s), v));
    }
}
__global__ void k_pad(const B* x, B* y, int channels, int64_t rows, int pad) { const int64_t w = rows + pad; EACH(i, channels * w) { int64_t c = i / w, r = i - c * w - pad; y[i] = r < 0 ? to<B>(0.f) : x[c * rows + r]; } }
__global__ void k_bias(B* y, const B* b, int channels, int64_t n) { EACH(i, channels * n) y[i] = to<B>(__fadd_rn(f(y[i]), f(b[i / n]))); }
__global__ void k_add(B* x, const B* d, int64_t n) { EACH(i, n) x[i] = to<B>(__fadd_rn(f(x[i]), f(d[i]))); }
__global__ void k_depthwise(const B* x, const B* w, const B* b, B* y, int channels, int64_t rows, int taps) {
    EACH(i, channels * rows) { int64_t c = i / rows, r = i - c * rows; float v = f(b[c]); for (int k = 0; k < taps; k++) v += f(w[c * taps + k]) * f(x[c * (rows + taps - 1) + r + k]); y[i] = to<B>(v); }
}

// ---- Transformers ----
/// How PyTorch's reduction (Reduce.cuh, setReduceConfig) splits the sum over 1024 channels among threads and blocks.
struct Split { int warps = 1, blocks = 1; };
static Split split_of(int64_t rows) {
    int vec = 4; while (rows % vec) vec /= 2;
    const int most = 512 / vec, n = 1024; auto pow2 = [&](int64_t d) { if (d >= most) return most; int p = 1; while (2 * p <= d) p *= 2; return p; };
    int d0 = pow2(rows / vec), d1 = pow2(n), width = std::min(d0, 32), height = std::min(d1, most / width); width = std::min(d0, most / height);
    auto up = [](int a, int b) { return (a + b - 1) / b; }; Split s; if (n < std::min(height * 16, 256)) return s;
    s.warps = height; int each = up(n, height), grid = up(int(rows / vec), width), target = 48 * (1536 / (width * height));
    if (each >= 256 && grid <= target) s.blocks = std::min(std::max(up(target, grid), up(each, 256)), up(each, 16));
    return s;
}
__device__ __forceinline__ float over_warps(float* v, int warps) { for (int o = warps / 2; o > 0; o /= 2) for (int y = 0; y < o; y++) v[y] += v[y + o]; return v[0]; }
/// 1 / sqrt(mean of the squares + 1e-5) of every row, summed in PyTorch's order.
template <class T> __global__ void k_scale(const T* x, float* scale, int64_t rows, Split s) {
    EACH(r, rows) {
        float v[256], part[64]; const int step = s.warps * s.blocks;
        for (int b = 0; b < s.blocks; b++) {
            for (int w = 0; w < s.warps; w++) {
                float l[4] = {0, 0, 0, 0}; int i = w + b * s.warps;
                while (i + 3 * step < 1024) { for (int k = 0; k < 4; k++) { float a = f(x[(int64_t)(i + k * step) * rows + r]); l[k] = __fadd_rn(l[k], __fmul_rn(a, a)); } i += 4 * step; }
                for (int k = 0; k < 4 && i < 1024; k++, i += step) { float a = f(x[(int64_t)i * rows + r]); l[k] = __fadd_rn(l[k], __fmul_rn(a, a)); }
                v[w] = l[0] + l[1] + l[2] + l[3];
            }
            part[b] = over_warps(v, s.warps);
        }
        float sum = part[0];
        if (s.blocks > 1) { for (int w = 0; w < s.warps; w++) { v[w] = 0; for (int b = w; b < s.blocks; b += s.warps) v[w] += part[b]; } sum = over_warps(v, s.warps); }
        scale[r] = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / 1024), 1e-5f));
    }
}
/// x * scale * weight; `early` rounds the first product to BF16 too.
template <class T, class U> __global__ void k_norm(const T* x, const float* scale, const float* w, U* y, int64_t rows, bool early) {
    EACH(i, 1024 * rows) { float v = __fmul_rn(f(x[i]), scale[i % rows]); if (early) v = f(to<B>(v)); y[i] = to<U>(__fmul_rn(v, w[i / rows])); }
}
/// Queries [rows, 16, 64], keys and values [16, rows, 64] of a row [3 * 1024], queries and keys turned by their position.
__global__ void k_heads(const B* qkv, const B* turn, B* q, B* k, B* v, int64_t rows) {
    EACH(i, rows * 512) {
        int64_t r = i / 512; int h = (i % 512) / 32, d = i % 32; const B* in = qkv + r * 3072 + h * 64 + 2 * d; float c = f(turn[(r * 32 + d) * 2]), s = f(turn[(r * 32 + d) * 2 + 1]);
        int64_t row = (r * 16 + h) * 64 + 2 * d, head = (h * rows + r) * 64 + 2 * d;
        for (int part = 0; part < 2; part++) { float a = f(in[part * 1024]), b = f(in[part * 1024 + 1]); B* o = part ? k + head : q + row; o[0] = to<B>(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s))); o[1] = to<B>(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s))); }
        v[head] = in[2048]; v[head + 1] = in[2049];
    }
}
__global__ void k_mask(B* m, int64_t rows, int64_t wide, int window) { EACH(i, rows * wide) { int64_t r = i / wide, c = i - r * wide; m[i] = to<B>(c >= rows || (c <= r && c > r - window) ? 0.f : -INFINITY); } }
/// x += d * gamma, d row after row.
template <class T> __global__ void k_step(T* x, const B* d, const float* gamma, int64_t rows) { EACH(i, 1024 * rows) { int64_t c = i / rows, r = i - c * rows; x[i] = to<T>(__fadd_rn(f(x[i]), f(to<B>(__fmul_rn(f(d[r * 1024 + c]), gamma[c]))))); } }
__global__ void k_gate(B* a, const B* b, int64_t n) { EACH(i, n) { float v = f(a[i]); a[i] = to<B>(__fmul_rn(f(to<B>(v / (1.f + expf(-v)))), f(b[i]))); } }
using Attention = PyTorchMemEffAttention::AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, true, true>;
__global__ void __launch_bounds__(Attention::kNumThreads, Attention::kMinBlocksPerSm) k_attention(typename Attention::Params p) { if (p.advance_to_block()) Attention::attention_kernel(p); }

// ---- Downsampling ----
/// PyTorch's layer norm (layer_norm_kernel.cu, BSD-3-Clause): one block of 4 warps per row, mean and variance by Welford's method.
struct Welford { float mean, square, count; };
__device__ __forceinline__ Welford both(Welford b, Welford a) {
    float delta = b.mean - a.mean, count = a.count + b.count; if (!(count > 0.f)) return {0.f, 0.f, count};
    float coef = 1.0f / count, na = a.count * coef, nb = b.count * coef; return {na * a.mean + nb * b.mean, a.square + b.square + delta * delta * a.count * nb, count};
}
__global__ void k_layer_norm(const B* x, const float* gamma, const float* beta, B* y, int64_t rows) {
    __shared__ float shared[24]; const int64_t r = blockIdx.x; const int me = threadIdx.x + threadIdx.y * 32; Welford w{0.f, 0.f, 0.f};
    for (int i = me; i < 256; i += 128) for (int k = 0; k < 4; k++) { float v = f(x[(int64_t)(i * 4 + k) * rows + r]), delta = v - w.mean, count = w.count + 1.f, mean = w.mean + delta * (1.0f / count); w = {mean, w.square + delta * (v - mean), count}; }
    for (int o = 16; o > 0; o >>= 1) { Welford b{__shfl_down_sync(~0u, w.mean, o), __shfl_down_sync(~0u, w.square, o), __shfl_down_sync(~0u, w.count, o)}; w = both(w, b); }
    for (int o = 2; o > 0; o /= 2) {
        int y0 = threadIdx.y - o; if (threadIdx.x == 0 && y0 >= 0 && y0 < o) { shared[2 * y0] = w.mean; shared[2 * y0 + 1] = w.square; shared[8 + y0] = w.count; }
        __syncthreads(); if (threadIdx.x == 0 && threadIdx.y < o) w = both(w, {shared[2 * threadIdx.y], shared[2 * threadIdx.y + 1], shared[8 + threadIdx.y]}); __syncthreads();
    }
    if (me == 0) { shared[0] = w.mean; shared[1] = w.square / 1024.f; } __syncthreads();
    const float mean = shared[0], scale = rsqrtf(shared[1] + 1e-6f);
    for (int c = me * 4; c < 1024; c += (c % 4 == 3) ? 509 : 1) { float v = gamma[c] * (scale * (f(x[(int64_t)c * rows + r]) - mean)) + beta[c]; y[r * 1024 + c] = to<B>(v); }
}
__global__ void k_gelu(B* x, int64_t n) { EACH(i, n) { float v = f(x[i]); x[i] = to<B>(v * 0.5f * (1.f + erff(v * (float)M_SQRT1_2))); } }
template <class T> __global__ void k_mix(const B* x, const B* d, const float* gamma, T* y, int64_t rows) { EACH(i, 1024 * rows) { int64_t c = i / rows, r = i - c * rows; y[i] = to<T>(__fadd_rn(f(x[i]), __fmul_rn(gamma[c], f(d[r * 1024 + c])))); } }

// ---- Codebooks ----
/// Sum of 8 values as PyTorch adds them along a line of memory, and across lines.
__device__ __forceinline__ float along(const float* v) { return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])); }
__device__ __forceinline__ float across(const float* v) { return (((v[0] + v[4]) + (v[1] + v[5])) + (v[2] + v[6])) + (v[3] + v[7]); }
__global__ void k_book(const float* book, B* unit, float* squares, int entries) {
    EACH(e, entries) { float s[8]; for (int d = 0; d < 8; d++) s[d] = __fmul_rn(book[e * 8 + d], book[e * 8 + d]); float n = fmaxf(sqrtf(along(s)), 1e-12f); for (int d = 0; d < 8; d++) { float u = book[e * 8 + d] / n; s[d] = __fmul_rn(u, u); unit[e * 8 + d] = to<B>(u); } squares[e] = along(s); }
}
__global__ void k_unit(const B* z, B* twice, float* squares, int64_t rows) {
    EACH(r, rows) { float v[8], s[8]; for (int d = 0; d < 8; d++) v[d] = f(z[d * rows + r]); for (int d = 0; d < 4; d++) s[d] = __fmaf_rn(v[d + 4], v[d + 4], __fmul_rn(v[d], v[d]));
        float n = fmaxf(sqrtf(((s[0] + s[1]) + s[2]) + s[3]), 1e-12f); for (int d = 0; d < 8; d++) { float u = v[d] / n; s[d] = __fmul_rn(u, u); twice[d * rows + r] = to<B>(__fmul_rn(u, 2.f)); } squares[r] = across(s); }
}
/// The nearest entry of every row, the first of equal ones, and z + (entry - z).
__global__ void k_nearest(const B* products, const float* squares, const float* book_squares, const float* book, const B* z, B* taken, int* codes, int64_t rows, int entries) {
    const int64_t r = blockIdx.x; float best = INFINITY; int at = 0x7fffffff;
    for (int e = threadIdx.x; e < entries; e += 32) { float d = __fadd_rn(__fsub_rn(squares[r], f(products[r * entries + e])), book_squares[e]); if (d < best) { best = d; at = e; } }
    for (int o = 16; o > 0; o >>= 1) { float d = __shfl_down_sync(~0u, best, o); int e = __shfl_down_sync(~0u, at, o); if (d < best || (d == best && e < at)) { best = d; at = e; } }
    at = __shfl_sync(~0u, at, 0); if (threadIdx.x == 0) codes[r] = at; if (at >= entries) at = 0; // of a row that is not a number none is nearest; the caller refuses its code
    if (threadIdx.x < 8) { const int d = threadIdx.x; float v = f(z[d * rows + r]); taken[d * rows + r] = to<B>(__fadd_rn(v, __fsub_rn(book[at * 8 + d], v))); }
}
__global__ void k_less(float* x, const B* d, int64_t n) { EACH(i, n) x[i] = __fsub_rn(x[i], f(d[i])); }

static void ok(cudaError_t e, const char* what) { need(e == cudaSuccess, std::string("BF16 clip encoder: ") + what + ": " + cudaGetErrorString(e)); }
struct Memory { void* p = nullptr; size_t n = 0; void grow(size_t bytes) { if (bytes <= n) return; if (p) cudaFree(p); p = nullptr; n = 0; ok(cudaMalloc(&p, bytes), "memory"); n = bytes; } ~Memory() { if (p) cudaFree(p); } B* b() { return (B*)p; } float* f() { return (float*)p; } };
struct Weight { const void* data; int64_t values; bool bf16; };
/// Called with the input and the output of every convolution and product, for the comparison with a recording.
using Probe = std::function<void(const void*, size_t, const void*, size_t)>;

struct Encoder {
    Cudnn dnn; cudaStream_t stream; std::unordered_map<std::string, std::unique_ptr<Memory>> half, full;
    std::map<std::array<int64_t, 6>, Convolution> plans; Memory a, b, c, x, wide, wide2, q, k, v, mask, scale, products, squares, dnn_space, blas_space, lt_space, codes; Probe probe;
    Owned<cublasHandle_t, cublasDestroy> blas; Owned<cublasLtHandle_t, cublasLtDestroy> lt; // after the memory they use, so that they go first
    static constexpr int ENTRIES[10] = {4096, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
    static std::string book(int i) { return i ? "quantizer.quantizer.quantizers." + std::to_string(i - 1) : "quantizer.semantic_quantizer.quantizers.0"; }
    template <class F> void each(int64_t n, F launch) { const int threads = 256; launch((int)std::min<int64_t>((n + threads - 1) / threads, 48 * 24), threads); ok(cudaGetLastError(), "a kernel launch"); }

    Encoder(const std::string& folder, const std::map<std::string, Weight>& weights, cudaStream_t s) : dnn(folder), stream(s) {
        need(cudnn_frontend::detail::set_stream(dnn.handle, s) == CUDNN_STATUS_SUCCESS, "cudnnSetStream failed");
        need(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && cublasSetStream(blas, s) == CUBLAS_STATUS_SUCCESS && cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cuBLAS does not start"); fuego_bf16::check_blas(blas);
        lt_space.grow(LT_SPACE); blas_space.grow(BLAS_SPACE); need(cublasSetWorkspace(blas, blas_space.p, BLAS_SPACE) == CUBLAS_STATUS_SUCCESS, "cublasSetWorkspace failed"); Memory up;
        // On this stream: cudaMemcpy may return before the bytes have arrived, and the kernels here do not wait for it.
        auto load = [&](Memory& to, const void* from, size_t bytes) { to.grow(bytes); ok(cudaMemcpyAsync(to.p, from, bytes, cudaMemcpyHostToDevice, s), "weights"); };
        for (auto& [name, w] : weights) {
            auto ends = [&](const char* e) { size_t n = strlen(e); return name.size() >= n && !name.compare(name.size() - n, n, e); };
            const bool keep = ends("norm.weight") || ends("norm.bias") || ends("gamma") || ends("alpha") || ends("codebook.weight"); auto m = std::make_unique<Memory>();
            if (w.bf16) { load(*m, w.data, w.values * 2); half[name] = std::move(m); continue; }
            if (keep) { load(*m, w.data, w.values * 4); full[name] = std::move(m); continue; }
            m->grow(w.values * 2); load(up, w.data, w.values * 4); each(w.values, [&](int g, int t) { k_cast<B><<<g, t, 0, s>>>(up.f(), m->b(), w.values); }); ok(cudaStreamSynchronize(s), "weights"); half[name] = std::move(m);
        }
        ok(cudaStreamSynchronize(s), "weights");
        // Read back: a wrong weight would give other codes until the next start, and nothing else would show it.
        for (auto& [name, w] : weights) {
            const bool as_is = w.bf16 || full.count(name); const size_t bytes = w.values * (w.bf16 || !as_is ? 2 : 4); std::vector<char> there(bytes);
            ok(cudaMemcpyAsync(there.data(), as_is && !w.bf16 ? full[name]->p : half[name]->p, bytes, cudaMemcpyDeviceToHost, s), "weights"); ok(cudaStreamSynchronize(s), "weights");
            bool same = as_is ? !memcmp(there.data(), w.data, bytes) : true;
            if (!as_is) for (int64_t i = 0; i < w.values; i++) {
                uint32_t v; memcpy(&v, (const char*)w.data + i * 4, 4); uint16_t g; memcpy(&g, there.data() + i * 2, 2);
                same &= g == (uint16_t)((v + 0x7fff + (v >> 16 & 1)) >> 16); // to the nearest BF16, a tie to the even one
            }
            need(same, "BF16 clip encoder: the weight " + name + " did not arrive on the GPU as it was sent; start again");
        }
        for (int i = 0; i < 10; i++) {
            auto u = std::make_unique<Memory>(), n = std::make_unique<Memory>(); u->grow(ENTRIES[i] * 16); n->grow(ENTRIES[i] * 4);
            each(ENTRIES[i], [&](int g, int t) { k_book<<<g, t, 0, s>>>(F(book(i) + ".codebook.weight"), u->b(), n->f(), ENTRIES[i]); }); half[book(i) + ".unit"] = std::move(u); full[book(i) + ".squares"] = std::move(n);
        }
        ok(cudaStreamSynchronize(s), "weights");
    }
    ~Encoder() { cudaStreamSynchronize(stream); }
    B* H(const std::string& n) { auto i = half.find(n); need(i != half.end(), "BF16 clip encoder: no weight " + n); return i->second->b(); }
    float* F(const std::string& n) { auto i = full.find(n); need(i != full.end(), "BF16 clip encoder: no weight " + n); return i->second->f(); }
    void seen(const void* in, size_t n, const void* out, size_t m) { if (probe) { ok(cudaStreamSynchronize(stream), "a step"); probe(in, n, out, m); } }

    void conv(const std::string& name, B* in, B* out, Shape s) {
        auto p = plans.find(s.key()); if (p == plans.end()) p = plans.emplace(s.key(), Convolution(dnn.handle, s)).first;
        dnn_space.grow(p->second.workspace); p->second.run(dnn.handle, in, H(name + ".weight"), out, dnn_space.p);
        each(s.out * s.result(), [&](int g, int t) { k_bias<<<g, t, 0, stream>>>(out, H(name + ".bias"), s.out, s.result()); }); seen(in, s.in * s.length, out, s.out * s.result());
    }
    void mm(const B* w, const B* in, B* out, int64_t to, int64_t from, int64_t rows, bool by_column) { product(blas, w, in, out, to, from, rows, by_column); seen(in, from * rows, out, to * rows); }
    template <class T> void snake(const T* in, const std::string& name, B* out, int channels, int64_t rows, int pad) { each(channels * (rows + pad), [&](int g, int t) { k_snake<T><<<g, t, 0, stream>>>(in, F(name + ".alpha"), out, channels, rows, pad); }); }
    template <class T, class U> void norm(const T* in, const std::string& name, U* out, int64_t rows, bool early) {
        each(rows, [&](int g, int t) { k_scale<T><<<g, t, 0, stream>>>(in, scale.f(), rows, split_of(rows)); }); each(1024 * rows, [&](int g, int t) { k_norm<T, U><<<g, t, 0, stream>>>(in, scale.f(), F(name + ".weight"), out, rows, early); });
    }
    /// Changes `x` in place; `b` and `c` are scratch. SGLang rounds the residual and the norm of the first one to BF16.
    template <class T> void transformer(T* x, const std::string& p, int layers, int window, int64_t rows) {
        const bool early = sizeof(T) == 2; const int64_t keys = (rows + 7) / 8 * 8, n = rows * 1024;
        each(rows * keys, [&](int g, int t) { k_mask<<<g, t, 0, stream>>>(mask.b(), rows, keys, window); });
        for (int i = 0; i < layers; i++) {
            const std::string l = p + ".layers." + std::to_string(i) + ".";
            norm(x, l + "attention_norm", b.b(), rows, early); mm(H(l + "attention.wqkv.weight"), b.b(), wide.b(), 3072, 1024, rows, true);
            each(rows * 512, [&](int g, int t) { k_heads<<<g, t, 0, stream>>>(wide.b(), H(p + ".freqs_cis"), q.b(), k.b(), v.b(), rows); });
            typename Attention::Params o; auto as = [](Memory& m) { return (cutlass::bfloat16_t*)m.p; };
            o.query_ptr = as(q); o.key_ptr = as(k); o.value_ptr = as(v); o.attn_bias_ptr = as(mask); o.output_ptr = as(c); o.output_accum_ptr = nullptr; o.num_heads = 16; o.head_dim = o.head_dim_value = 64; o.num_queries = o.num_keys = rows; o.num_batches = 1; o.scale = float(1.0 / std::sqrt(64.0));
            o.q_strideB = o.k_strideB = o.v_strideB = n; o.q_strideM = o.o_strideM = 1024; o.q_strideH = 64; o.k_strideM = o.v_strideM = 64; o.k_strideH = o.v_strideH = rows * 64; o.bias_strideM = keys; o.bias_strideH = o.bias_strideB = 0; Attention::check_supported(o);
            k_attention<<<o.getBlocksGrid(), o.getThreadsGrid(), sizeof(typename Attention::SharedStorage), stream>>>(o); ok(cudaGetLastError(), "attention");
            mm(H(l + "attention.wo.weight"), c.b(), b.b(), 1024, 1024, rows, false); each(n, [&](int g, int t) { k_step<T><<<g, t, 0, stream>>>(x, b.b(), F(l + "attention_layer_scale.gamma"), rows); });
            norm(x, l + "ffn_norm", b.b(), rows, early); mm(H(l + "feed_forward.w1.weight"), b.b(), wide.b(), 3072, 1024, rows, true); mm(H(l + "feed_forward.w3.weight"), b.b(), wide2.b(), 3072, 1024, rows, true);
            each(3 * n, [&](int g, int t) { k_gate<<<g, t, 0, stream>>>(wide.b(), wide2.b(), 3 * n); });
            mm(H(l + "feed_forward.w2.weight"), wide.b(), b.b(), 1024, 3072, rows, false); each(n, [&](int g, int t) { k_step<T><<<g, t, 0, stream>>>(x, b.b(), F(l + "ffn_layer_scale.gamma"), rows); });
        }
    }
    /// Halves the rows of `a` into `a` or, for the last step, into `x` as float32.
    void downsample(int i, int64_t rows, bool last) {
        const std::string p = "quantizer.downsample." + std::to_string(i) + "."; const int64_t t2 = rows / 2, n = t2 * 1024; conv(p + "0.conv", a.b(), b.b(), {1024, 1024, rows, 2, 2, 1});
        each(1024 * (t2 + 6), [&](int g, int t) { k_pad<<<g, t, 0, stream>>>(b.b(), c.b(), 1024, t2, 6); }); each(n, [&](int g, int t) { k_depthwise<<<g, t, 0, stream>>>(c.b(), H(p + "1.dwconv.conv.weight"), H(p + "1.dwconv.conv.bias"), a.b(), 1024, t2, 7); }); seen(c.b(), 1024 * (t2 + 6), a.b(), n);
        k_layer_norm<<<(int)t2, dim3(32, 4), 0, stream>>>(a.b(), F(p + "1.norm.weight"), F(p + "1.norm.bias"), c.b(), t2); ok(cudaGetLastError(), "the layer norm");
        product_bias(lt, stream, H(p + "1.pwconv1.weight"), c.b(), H(p + "1.pwconv1.bias"), wide.b(), 4096, 1024, t2, lt_space.p); seen(c.b(), n, wide.b(), 4 * n);
        each(4 * n, [&](int g, int t) { k_gelu<<<g, t, 0, stream>>>(wide.b(), 4 * n); });
        product_bias(lt, stream, H(p + "1.pwconv2.weight"), wide.b(), H(p + "1.pwconv2.bias"), c.b(), 1024, 4096, t2, lt_space.p); seen(wide.b(), 4 * n, c.b(), n);
        if (last) each(n, [&](int g, int t) { k_mix<float><<<g, t, 0, stream>>>(b.b(), c.b(), F(p + "1.gamma"), x.f(), t2); }); else each(n, [&](int g, int t) { k_mix<B><<<g, t, 0, stream>>>(b.b(), c.b(), F(p + "1.gamma"), a.b(), t2); });
    }
    /// Codes [10, frames] of frames * 2048 samples.
    void encode(const float* samples, int64_t frames, int32_t* out) {
        // The largest activation: 128 channels with half the rows and the longest padding, 54.
        const int64_t length = frames * 2048, t4 = frames * 4; const size_t most = 64 * (length + 2 * 54) * 2; for (Memory* m : {&a, &b, &c}) m->grow(most);
        x.grow(t4 * 4096); for (Memory* m : {&wide, &wide2}) m->grow(t4 * 4096 * 2); for (Memory* m : {&q, &k, &v}) m->grow(t4 * 2048); mask.grow(t4 * ((t4 + 7) / 8 * 8) * 2); scale.grow(t4 * 4); products.grow(frames * 4096 * 2); squares.grow(frames * 4); codes.grow(frames * 40);
        std::vector<float> with(length + 6, 0.f); memcpy(with.data() + 6, samples, length * 4); ok(cudaMemcpyAsync(b.p, with.data(), with.size() * 4, cudaMemcpyHostToDevice, stream), "samples"); ok(cudaStreamSynchronize(stream), "samples");
        each(length + 6, [&](int g, int t) { k_cast<B><<<g, t, 0, stream>>>(b.f(), c.b(), length + 6); }); conv("encoder.block.0.conv", c.b(), a.b(), {1, 64, length + 6, 7, 1, 1});
        int64_t rows = length; int width = 64; static const int strides[] = {2, 4, 8, 8}, dilations[] = {1, 3, 9};
        for (int i = 0; i < 4; i++) {
            const std::string p = "encoder.block." + std::to_string(i + 1) + ".block.";
            for (int r = 0; r < 3; r++) {
                const std::string u = p + std::to_string(r) + ".block."; const int pad = 6 * dilations[r];
                snake(a.b(), u + "0", b.b(), width, rows, pad); conv(u + "1.conv", b.b(), c.b(), {width, width, rows + pad, 7, 1, dilations[r]}); snake(c.b(), u + "2", b.b(), width, rows, 0); conv(u + "3.conv", b.b(), c.b(), {width, width, rows, 1, 1, 1});
                each(width * rows, [&](int g, int t) { k_add<<<g, t, 0, stream>>>(a.b(), c.b(), width * rows); });
            }
            const int s = strides[i]; snake(a.b(), p + "3", b.b(), width, rows, s); conv(p + "4.conv", b.b(), a.b(), {width, 2 * width, rows + s, 2 * s, s, 1}); rows /= s; width *= 2;
        }
        transformer(a.b(), "encoder.block.4.block.5", 4, 512, t4); norm(a.b(), "encoder.block.4.block.5.norm", x.f(), t4, true);
        snake(x.f(), "encoder.block.5", b.b(), 1024, t4, 2); conv("encoder.block.6.conv", b.b(), a.b(), {1024, 1024, t4 + 2, 3, 1, 1});
        downsample(0, t4, false); downsample(1, t4 / 2, true); const int64_t n = frames * 1024;
        transformer(x.f(), "quantizer.pre_module", 8, 128, frames); norm(x.f(), "quantizer.pre_module.norm", wide.f(), frames, false); float* z = wide.f();
        for (int i = 0; i < 10; i++) {
            const std::string p = book(i); const int e = ENTRIES[i]; each(n, [&](int g, int t) { k_cast<B><<<g, t, 0, stream>>>(z, a.b(), n); }); conv(p + ".in_proj", a.b(), b.b(), {1024, 8, frames, 1, 1, 1});
            each(frames, [&](int g, int t) { k_unit<<<g, t, 0, stream>>>(b.b(), c.b(), squares.f(), frames); }); mm(H(p + ".unit"), c.b(), products.b(), e, 8, frames, true);
            k_nearest<<<(int)frames, 32, 0, stream>>>(products.b(), squares.f(), F(p + ".squares"), F(p + ".codebook.weight"), b.b(), c.b(), (int*)codes.p + i * frames, frames, e); ok(cudaGetLastError(), "the codebooks");
            if (i < 9) { conv(p + ".out_proj", c.b(), b.b(), {8, 1024, frames, 1, 1, 1}); each(n, [&](int g, int t) { k_less<<<g, t, 0, stream>>>(z, b.b(), n); }); }
        }
        ok(cudaMemcpyAsync(out, codes.p, frames * 40, cudaMemcpyDeviceToHost, stream), "codes"); ok(cudaStreamSynchronize(stream), "codes");
    }
};
}
using fuego_bf16::Encoder;
static int guarded(char* error, size_t room, const std::function<void()>& run) { try { run(); return 0; } catch (const std::exception& e) { snprintf(error, room, "%s", e.what()); } catch (...) { snprintf(error, room, "BF16 clip encoder: unknown error"); } return 1; }
extern "C" {
/// Hash of the sources and the build script this library was made from.
const char* fuego_bf16_build() { return FUEGO_BF16_BUILD; }
/// `data[i]` points at `values[i]` float32 values, or BF16 ones where `bf16[i]` is 1; they are copied.
int fuego_bf16_open(const char* cudnn_folder, int count, const char* const* names, const void* const* data, const int64_t* values, const uint8_t* bf16, void* stream, void** made, char* error, size_t room) {
    return guarded(error, room, [&] { std::map<std::string, fuego_bf16::Weight> w; for (int i = 0; i < count; i++) w[names[i]] = {data[i], values[i], bf16[i] != 0}; *made = new Encoder(cudnn_folder, w, (cudaStream_t)stream); });
}
int fuego_bf16_encode(void* encoder, const float* samples, int64_t frames, int32_t* codes, char* error, size_t room) { return guarded(error, room, [&] { ((Encoder*)encoder)->encode(samples, frames, codes); }); }
void fuego_bf16_close(void* encoder) { delete (Encoder*)encoder; }
}
