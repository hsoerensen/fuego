// The library calls of SGLang-Omni's served clip encoder, as PyTorch 2.14.1 makes them: cuDNN 9.24.0 convolutions and cuBLAS products in BF16.
// How a cuDNN engine is chosen follows aten/src/ATen/native/cudnn/Conv_v8.cpp of PyTorch v2.14.1 (BSD-3-Clause), without its benchmark mode.
#pragma once
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace cudnn_frontend { extern void* cudnn_dlhandle; }
namespace fuego_bf16 {
namespace fe = cudnn_frontend;
inline void need(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

/// A handle that is given back also when the constructor around it fails.
template <class H, auto give_back> struct Owned { H h = nullptr; Owned() = default; Owned(const Owned&) = delete; ~Owned() { if (h) give_back(h); } operator H() const { return h; } H* operator&() { return &h; } };

struct Cudnn {
    static constexpr long VERSION = 92400;
    cudnnHandle_t handle = nullptr;
    explicit Cudnn(const std::string& folder) {
        // Its parts load each other by name and would look into LD_LIBRARY_PATH first. Opened here by path, in the order of
        // their needs, they are taken as they are.
        for (const char* part : {"ext", "graph", "heuristic", "engines_precompiled", "engines_runtime_compiled", "engines_tensor_ir", "ops", "cnn", "adv"}) {
            const std::string path = folder + "/libcudnn_" + part + ".so.9"; void* p = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            need(p, "the BF16 clip encoder needs cuDNN 9.24.0 in " + folder + ": " + (p ? "" : dlerror()));
        }
        void* first = dlopen((folder + "/libcudnn.so.9").c_str(), RTLD_NOW | RTLD_GLOBAL);
        need(first, "the BF16 clip encoder needs cuDNN 9.24.0 in " + folder + ": " + (first ? "" : dlerror()));
        fe::cudnn_dlhandle = first;
        long found = (long)fe::detail::get_backend_version();
        need(found == VERSION, "the BF16 clip encoder needs cuDNN 9.24.0; " + folder + " holds version " + std::to_string(found));
        need(fe::detail::create_handle(&handle) == CUDNN_STATUS_SUCCESS, "cudnnCreate failed");
    }
    Cudnn(const Cudnn&) = delete;
    ~Cudnn() { if (handle) fe::detail::destroy_handle(handle); }
};

struct Shape { int64_t in, out, length, taps, stride, dilation; auto key() const { return std::array<int64_t, 6>{in, out, length, taps, stride, dilation}; } int64_t result() const { return (length - (taps - 1) * dilation - 1) / stride + 1; } };

/// A plan and what running it needs. x is [1, in, 1, length], w is [out, in, 1, taps], y is [1, out, 1, result()], all BF16, without padding.
class Convolution {
    std::unique_ptr<fe::ExecutionPlan> plan_;
    static std::vector<int64_t> strides(const std::vector<int64_t>& size) {
        // A dimension of size 1 gets the stride of what lies inside it, as PyTorch writes it.
        std::vector<int64_t> s(size.size()); int64_t z = 1; for (int d = (int)size.size() - 1; d >= 0; d--) { s[d] = z; z *= size[d]; } return s;
    }
    static fe::Tensor tensor(int64_t id, std::vector<int64_t> size) {
        auto s = strides(size);
        return fe::TensorBuilder().setDim(4, size.data()).setStrides(4, s.data()).setId(id).setAlignment(32).setDataType(CUDNN_DATA_BFLOAT16).setVirtual(false).build();
    }
    static bool refused(cudnnHandle_t handle, const fe::ExecutionPlan& plan) {
        static const auto engine5 = nlohmann::json::parse(R"({"version":1,"rules":[{"rule_id":"188288","operation":"ConvFwd","engine":5,"cudnn_version_start":92301,"cudnn_version_end":92400}]})");
        static const auto engine58 = nlohmann::json::parse(R"({"version":1,"rules":[{"rule_id":"sm120","operation":"ConvFwd","engine":58,"cudnn_version_start":92300,"cudnn_version_end":-1}]})");
        if (fe::check_errata(engine5, plan.getTag(), handle, [] { return true; })) return true;
        return fe::check_errata(engine58, plan.getTag(), handle, [&] { auto j = nlohmann::json::parse(plan.getJsonRepresentation()); return j.contains("engine") && j["engine"].value("smVersion", -1) == 1200; });
    }
public:
    size_t workspace = 0; std::string tag;
    Convolution(cudnnHandle_t handle, const Shape& s) {
        auto x = tensor('x', {1, s.in, 1, s.length}), w = tensor('w', {s.out, s.in, 1, s.taps}), y = tensor('y', {1, s.out, 1, s.result()});
        const int64_t stride[] = {1, s.stride}, none[] = {0, 0}, dilation[] = {1, s.dilation};
        auto c = fe::ConvDescBuilder().setDataType(CUDNN_DATA_FLOAT).setMathMode(CUDNN_CROSS_CORRELATION).setNDims(2).setStrides(2, stride).setPrePadding(2, none).setPostPadding(2, none).setDilation(2, dilation).build();
        auto op = fe::OperationBuilder(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR).setxDesc(x).setyDesc(y).setwDesc(w).setcDesc(c).build();
        std::array<fe::Operation const*, 1> ops{&op};
        auto graph = fe::OperationGraphBuilder().setHandle(handle).setOperationGraph(ops.size(), ops.data()).build();
        auto heuristics = fe::EngineHeuristicsBuilder().setOperationGraph(graph).setHeurMode(CUDNN_HEUR_MODE_INSTANT).build();
        for (auto& config : heuristics.getEngineConfig(heuristics.getEngineConfigCount())) {
            if (fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS>(config->get_backend_descriptor())) continue;
            try {
                auto plan = fe::ExecutionPlanBuilder().setHandle(handle).setEngineConfig(config, graph.getTag()).build();
                if (refused(handle, plan)) continue;
                plan_ = std::make_unique<fe::ExecutionPlan>(plan); workspace = plan.getWorkspaceSize(); tag = plan.getTag(); return;
            } catch (fe::cudnnException& e) {
                // Another engine may round differently, so it is taken only where cuDNN does not offer this one.
                need(e.getCudnnStatus() / 1000 == CUDNN_STATUS_NOT_SUPPORTED / 1000, std::string("cuDNN did not prepare a convolution of the clip encoder: ") + e.what());
            }
        }
        throw std::runtime_error("cuDNN has no engine for a convolution of the clip encoder");
    }
    void run(cudnnHandle_t handle, const void* x, const void* w, void* y, void* space) const {
        void* data[] = {const_cast<void*>(x), y, const_cast<void*>(w)}; int64_t ids[] = {'x', 'y', 'w'};
        auto pack = fe::VariantPackBuilder().setWorkspacePointer(workspace ? space : nullptr).setDataPointers(3, data).setUids(3, ids).build();
        need(fe::detail::execute(handle, plan_->get_raw_desc(), pack.get_raw_desc()) == CUDNN_STATUS_SUCCESS, "a cuDNN convolution failed");
    }
};

/// cuBLAS picks its kernels by itself, and another version may pick others: only the one whose codes were compared is accepted.
/// Its fourth number, 13.1.1.3, can be read from the file name alone.
constexpr int BLAS_VERSION = 130101;
inline void check_blas(cublasHandle_t h) {
    int found = 0; need(cublasGetVersion(h, &found) == CUBLAS_STATUS_SUCCESS, "cublasGetVersion failed");
    need(found == BLAS_VERSION, "the BF16 clip encoder needs cuBLAS 13.1.1; this machine loads version " + std::to_string(found));
}

/// Bytes PyTorch gives cuBLAS and cuBLASLt on this chip (CublasHandlePool.cpp). They decide which kernel is taken, and with it the rounding.
constexpr size_t BLAS_SPACE = 32 << 20, LT_SPACE = 1 << 20;

/// y [rows, out] = x W^T with W [out, in]; x is [rows, in], stored row by row or, with `by_column`, column by column.
inline void product(cublasHandle_t h, const void* w, const void* x, void* y, int64_t out, int64_t in, int64_t rows, bool by_column) {
    const float one = 1, zero = 0;
    need(cublasGemmEx(h, CUBLAS_OP_T, by_column ? CUBLAS_OP_T : CUBLAS_OP_N, out, rows, in, &one, w, CUDA_R_16BF, in, x, CUDA_R_16BF, by_column ? rows : in, &zero, y, CUDA_R_16BF, out, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS, "a cuBLAS product failed");
}

/// The same with a bias of `out` values added inside the kernel.
inline void product_bias(cublasLtHandle_t h, cudaStream_t stream, const void* w, const void* x, const void* bias, void* y, int64_t out, int64_t in, int64_t rows, void* space) {
    size_t bytes = LT_SPACE;
    auto ok = [](cublasStatus_t s) { need(s == CUBLAS_STATUS_SUCCESS, "a cuBLASLt product failed"); };
    Owned<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy> d; Owned<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy> a, b, c; Owned<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy> p; cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N; cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_BIAS; uint32_t align = 16; float one = 1, zero = 0;
    ok(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F)); ok(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t)); ok(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n));
    ok(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof e)); ok(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
    ok(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, in, out, in)); ok(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, in, rows, in)); ok(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, out, rows, out));
    ok(cublasLtMatmulPreferenceCreate(&p)); ok(cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof bytes));
    for (auto k : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) ok(cublasLtMatmulPreferenceSetAttribute(p, k, &align, sizeof align));
    cublasLtMatmulHeuristicResult_t r{}; int found = 0; ok(cublasLtMatmulAlgoGetHeuristic(h, d, a, b, c, c, p, 1, &r, &found)); need(found == 1, "cuBLASLt has no kernel for a product of the clip encoder");
    ok(cublasLtMatmul(h, d, &one, w, a, x, b, &zero, y, c, y, c, &r.algo, space, bytes, stream));
}
}
