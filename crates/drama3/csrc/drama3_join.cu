// Dense BF16 products of a joined prompt pass, see `Drama3Runner::join_prompts`. cuBLASLt chooses an algorithm by the
// number of rows, and another one may round differently. Here every number of rows takes the one chosen for `CHOSEN_FOR`,
// so that a row's result does not depend on how many others are multiplied with it.

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <utility>

namespace {

constexpr int CHOSEN_FOR = 512;
constexpr size_t WORKSPACE = 32u << 20;

std::mutex lock;
cublasLtHandle_t handle = nullptr;
void* workspace = nullptr;
std::map<std::pair<int, int>, cublasLtMatmulAlgo_t> algorithms;

struct Problem {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
    int status = 0;

    Problem(int m, int k, int t) {
        cublasOperation_t yes = CUBLAS_OP_T, no = CUBLAS_OP_N;
        (void)(failed(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)) ||
            failed(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &yes, sizeof(yes))) ||
            failed(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no))) ||
            failed(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, k, m, k)) || failed(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, t, k)) ||
            failed(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, m, t, m)));
    }
    ~Problem() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
    bool failed(cublasStatus_t s) { status = (int)s; return s != CUBLAS_STATUS_SUCCESS; }
};

}  // namespace

extern "C" {

// Chooses the algorithm for weights [M, K] and tries on the CPU whether it takes 2 to `most` rows. Gives the version of
// cuBLASLt, the number of the algorithm, and in `rows` the first number of rows it does not take, or 0. An error is a
// cuBLAS status, or minus a CUDA error.
int fuego_d3_join_prepare(int M, int K, int most, int* version, int* algorithm, int* rows) {
    std::lock_guard<std::mutex> hold(lock);
    *version = (int)cublasLtGetVersion(); *algorithm = -1; *rows = 0;
    if (!handle) {
        if (cublasStatus_t s = cublasLtCreate(&handle)) { handle = nullptr; return (int)s; }
    }
    if (!workspace) {
        if (cudaError_t e = cudaMalloc(&workspace, WORKSPACE)) { workspace = nullptr; return -(int)e; }
    }
    Problem p(M, K, CHOSEN_FOR);
    if (p.status) return p.status;
    cublasLtMatmulPreference_t pref;
    if (cublasStatus_t s = cublasLtMatmulPreferenceCreate(&pref)) return (int)s;
    size_t room = WORKSPACE;
    cublasLtMatmulHeuristicResult_t best;
    int count = 0;
    cublasStatus_t s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &room, sizeof(room));
    if (!s) s = cublasLtMatmulAlgoGetHeuristic(handle, p.desc, p.w, p.x, p.y, p.y, pref, 1, &best, &count);
    cublasLtMatmulPreferenceDestroy(pref);
    if (!s && count == 0) s = CUBLAS_STATUS_NOT_SUPPORTED;
    if (!s) s = cublasLtMatmulAlgoConfigGetAttribute(&best.algo, CUBLASLT_ALGO_CONFIG_ID, algorithm, sizeof(*algorithm), nullptr);
    if (s) return (int)s;
    for (int t = 2; t <= most && !*rows; ++t) {
        Problem q(M, K, t);
        if (q.status) return q.status;
        cublasLtMatmulHeuristicResult_t fits;
        if (cublasLtMatmulAlgoCheck(handle, q.desc, q.w, q.x, q.y, q.y, &best.algo, &fits) || fits.workspaceSize > WORKSPACE) *rows = t;
    }
    algorithms[{M, K}] = best.algo;
    return 0;
}

// Y [T, M] = X [T, K] W [M, K]^T, rounded to BF16. The shape must have been prepared.
int fuego_d3_join_product(const void* W, const void* X, void* Y, int M, int K, int T, cudaStream_t stream) {
    std::lock_guard<std::mutex> hold(lock);
    auto found = algorithms.find({M, K});
    if (found == algorithms.end()) return (int)CUBLAS_STATUS_NOT_INITIALIZED;
    Problem p(M, K, T);
    if (p.status) return p.status;
    const float one = 1.0f, zero = 0.0f;
    return (int)cublasLtMatmul(handle, p.desc, &one, W, p.w, X, p.x, &zero, Y, p.y, Y, p.y, &found->second, workspace, WORKSPACE, stream);
}

}  // extern "C"
