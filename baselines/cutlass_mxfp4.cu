// Blackwell collective configuration adapted from NVIDIA CUTLASS example 72a.
// See CUTLASS.md for the upstream revision and license.
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace {
using namespace cute;
using MX = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
using Output = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm100;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
thread_local cutlass::Status last_status;

struct Plan {
    virtual ~Plan() = default;
    virtual cutlass::Status run(cudaStream_t) = 0;
};

template <class Tile, class Cluster, bool NoSource>
struct GemmPlan : Plan {
    using Source = std::conditional_t<NoSource, void, Output>;
    using Schedule = std::conditional_t<NoSource, cutlass::gemm::KernelTmaWarpSpecialized2SmMxf4Sm100,
                                        cutlass::gemm::collective::KernelScheduleAuto>;
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
        float, float, Source, Row, 8, Output, Row, 8,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, Op, MX, Row, 32, MX, Col, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        Schedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
    using Adapter = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    Adapter gemm;
    void* workspace = nullptr;

    ~GemmPlan() override {
        if (workspace) cudaFree(workspace);
    }

    cutlass::Status initialize(int m, int n, int k, const void* a, const void* b,
                               const void* sa, const void* sb, void* out, cudaStream_t stream) {
        using ScaleConfig = typename Mainloop::Sm1xxBlkScaledConfig;
        auto shape = make_shape(m, n, k, 1);
        auto stride_a = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(m, k, 1));
        auto stride_b = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(n, k, 1));
        auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, make_shape(m, n, 1));
        auto stride_d = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(m, n, 1));
        auto* output = static_cast<Output*>(out);
        typename Adapter::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, shape,
            {static_cast<const MX::DataType*>(a), stride_a,
             static_cast<const MX::DataType*>(b), stride_b,
             static_cast<const MX::ScaleFactorType*>(sa), ScaleConfig::tile_atom_to_shape_SFA(shape),
             static_cast<const MX::ScaleFactorType*>(sb), ScaleConfig::tile_atom_to_shape_SFB(shape)},
            {{1.f, 0.f}, NoSource ? nullptr : output, stride_c, output, stride_d},
        };
        auto status = gemm.can_implement(args);
        if (status != cutlass::Status::kSuccess) return status;
        size_t bytes = Adapter::get_workspace_size(args);
        if (bytes && cudaMalloc(&workspace, bytes) != cudaSuccess) {
            return cutlass::Status::kErrorWorkspaceNull;
        }
        return gemm.initialize(args, workspace, stream);
    }

    cutlass::Status run(cudaStream_t stream) override { return gemm.run(stream); }
};

template <class Tile, class Cluster, bool NoSource = false>
Plan* make_plan(int m, int n, int k, const void* a, const void* b, const void* sa,
                const void* sb, void* out, cudaStream_t stream) {
    auto plan = std::make_unique<GemmPlan<Tile, Cluster, NoSource>>();
    last_status = plan->initialize(m, n, k, a, b, sa, sb, out, stream);
    return last_status == cutlass::Status::kSuccess ? plan.release() : nullptr;
}
}

extern "C" {
const char* cutlass_mx_error() { return cutlassGetStatusString(last_status); }

void* cutlass_mx_create(int m, int n, int k, int config, const void* a,
                        const void* b, const void* sa, const void* sb, void* out,
                        cudaStream_t stream) {
    switch (config) {
    case 0:
        return make_plan<Shape<_128, _128, _256>, Shape<_1, _1, _1>>(m, n, k, a, b, sa, sb, out, stream);
    case 1:
        return make_plan<Shape<_256, _256, _256>, Shape<_2, _2, _1>>(m, n, k, a, b, sa, sb, out, stream);
    case 2:
        return make_plan<Shape<_256, _192, _256>, Shape<_2, _1, _1>, true>(m, n, k, a, b, sa, sb, out, stream);
    case 3:
        return make_plan<Shape<_256, _128, _256>, Shape<_2, _1, _1>, true>(m, n, k, a, b, sa, sb, out, stream);
    case 4:
        return make_plan<Shape<_256, _256, _256>, Shape<_2, _1, _1>, true>(m, n, k, a, b, sa, sb, out, stream);
    default:
        last_status = cutlass::Status::kErrorInvalidProblem;
        return nullptr;
    }
}

int cutlass_mx_run(void* handle, cudaStream_t stream) {
    last_status = static_cast<Plan*>(handle)->run(stream);
    return static_cast<int>(last_status);
}

void cutlass_mx_destroy(void* handle) { delete static_cast<Plan*>(handle); }
}
