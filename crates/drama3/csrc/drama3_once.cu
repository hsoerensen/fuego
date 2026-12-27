// What `src/once.rs` needs to round every BF16 product once: where cuBLASLt does not, and the rounding itself.

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <tuple>

namespace {

// As in fuego_cublaslt.cu, whose choice of algorithm is asked for here.
constexpr size_t WORKSPACE = 32u << 20;

std::mutex lock;
cublasLtHandle_t handle = nullptr;
std::map<std::tuple<int, int, int>, int> known;

struct Question {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ~Question() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

cublasStatus_t ask(int m, int k, int t, int* parts, uint32_t* scheme) {
    Question q;
    const cublasOperation_t yes = CUBLAS_OP_T, no = CUBLAS_OP_N;
    size_t room = WORKSPACE;
    cublasLtMatmulHeuristicResult_t best;
    int count = 0;
    cublasStatus_t s = handle ? CUBLAS_STATUS_SUCCESS : cublasLtCreate(&handle);
    if (!s) s = cublasLtMatmulDescCreate(&q.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (!s) s = cublasLtMatmulDescSetAttribute(q.desc, CUBLASLT_MATMUL_DESC_TRANSA, &yes, sizeof(yes));
    if (!s) s = cublasLtMatmulDescSetAttribute(q.desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no));
    if (!s) s = cublasLtMatrixLayoutCreate(&q.w, CUDA_R_16BF, k, m, k);
    if (!s) s = cublasLtMatrixLayoutCreate(&q.x, CUDA_R_16BF, k, t, k);
    if (!s) s = cublasLtMatrixLayoutCreate(&q.y, CUDA_R_16BF, m, t, m);
    if (!s) s = cublasLtMatmulPreferenceCreate(&q.pref);
    if (!s) s = cublasLtMatmulPreferenceSetAttribute(q.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &room, sizeof(room));
    if (!s) s = cublasLtMatmulAlgoGetHeuristic(handle, q.desc, q.w, q.x, q.y, q.y, q.pref, 1, &best, &count);
    if (!s && count == 0) s = CUBLAS_STATUS_NOT_SUPPORTED;
    if (!s) s = cublasLtMatmulAlgoConfigGetAttribute(&best.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, parts, sizeof(*parts), nullptr);
    if (!s) s = cublasLtMatmulAlgoConfigGetAttribute(&best.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, scheme, sizeof(*scheme), nullptr);
    return s;
}

__global__ void round_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

}  // namespace

extern "C" {

// 0 if the algorithm that cuBLASLt chooses for `t` rows of weights [m, k] with a BF16 output rounds once: it has one part, or adds
// its parts in FP32. Else 1, also if the library has no algorithm or no answer, because FP32 rounded here is right with any.
int fuego_d3_rounds_between(int m, int k, int t) {
    std::lock_guard<std::mutex> hold(lock);
    auto found = known.find({m, k, t});
    if (found != known.end()) return found->second;
    int parts = 0;
    uint32_t scheme = 0;
    const cublasStatus_t s = ask(m, k, t, &parts, &scheme);
    return known[{m, k, t}] = s || (parts > 1 && scheme != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
}

// n numbers of FP32 to BF16, to the nearest, ties to even.
void fuego_launch_d3_round(const float* x, void* y, int n, cudaStream_t stream) {
    round_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, (__nv_bfloat16*)y, n);
}

}  // extern "C"
