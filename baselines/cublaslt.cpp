// A row-major D = X @ W.T is column-major D.T = W @ X.T.
#include <cublasLt.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasLtGetStatusString(status));
    }
}

cublasLtMatmulDesc_t descriptor(int format, const void* sx, const void* sw) {
    cublasLtMatmulDesc_t op{};
    try {
        check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto trans = CUBLAS_OP_T;
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        if (format != 16) {
            auto mode = format == 4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                    : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
            check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
            check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)));
            check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)));
        }
        return op;
    } catch (...) {
        if (op) cublasLtMatmulDescDestroy(op);
        throw;
    }
}

struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, out{};
    cublasLtMatmulPreference_t preference{};
    cublasLtMatmulHeuristicResult_t choices[32]{};
    int count{}, selected{};
    ~Plan() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (out) cublasLtMatrixLayoutDestroy(out);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
}

extern "C" {
const char* lt_error() { return error.c_str(); }

Plan* lt_create(int m, int n, int k, int stride, int format,
                const void* sx, const void* sw, size_t workspace, int limit) {
    try {
        auto p = std::make_unique<Plan>();
        check(cublasLtCreate(&p->handle));
        p->op = descriptor(format, sx, sw);
        auto type = format == 4 ? CUDA_R_4F_E2M1 : format == 8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
        check(cublasLtMatrixLayoutCreate(&p->w, type, k, n, stride));
        check(cublasLtMatrixLayoutCreate(&p->x, type, k, m, stride));
        check(cublasLtMatrixLayoutCreate(&p->out, CUDA_R_16BF, n, m, n));
        check(cublasLtMatmulPreferenceCreate(&p->preference));
        check(cublasLtMatmulPreferenceSetAttribute(p->preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)));
        if (limit < 1 || limit > 32) throw std::runtime_error("Invalid heuristic limit");
        check(cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->w, p->x, p->out,
            p->out, p->preference, limit, p->choices, &p->count));
        if (!p->count) throw std::runtime_error("cuBLASLt 未返回匹配算法");
        return p.release();
    } catch (const std::exception& exc) {
        error = exc.what();
        return nullptr;
    }
}

int lt_count(Plan* p) { return p->count; }

int lt_select(Plan* p, int index, size_t* bytes, int* id) {
    if (index < 0 || index >= p->count) return CUBLAS_STATUS_INVALID_VALUE;
    const auto& result = p->choices[index];
    if (result.state != CUBLAS_STATUS_SUCCESS) return result.state;
    *bytes = result.workspaceSize;
    size_t written = 0;
    auto status = cublasLtMatmulAlgoConfigGetAttribute(
        &result.algo, CUBLASLT_ALGO_CONFIG_ID, id, sizeof(*id), &written);
    if (status == CUBLAS_STATUS_SUCCESS) p->selected = index;
    return status;
}

void lt_destroy(Plan* plan) { delete plan; }

cublasLtMatmulDesc_t lt_bind(int format, const void* sx, const void* sw) {
    try {
        return descriptor(format, sx, sw);
    } catch (const std::exception& exc) {
        error = exc.what();
        return nullptr;
    }
}

void lt_unbind(cublasLtMatmulDesc_t op) { cublasLtMatmulDescDestroy(op); }

int lt_run(Plan* p, cublasLtMatmulDesc_t op, const void* x, const void* w, void* out, void* workspace,
           size_t bytes, cudaStream_t stream) {
    float alpha = 1, beta = 0;
    return cublasLtMatmul(p->handle, op ? op : p->op, &alpha, w, p->w, x, p->x, &beta,
                          out, p->out, out, p->out, &p->choices[p->selected].algo,
                          workspace, bytes, stream);
}
}
