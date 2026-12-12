// CUTLASS example 75 SM100 pointer-array grouped GEMM. See CUTLASS.md.
#include <memory>
#include <vector>
#include <string>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"

namespace {
using namespace cute;
using Problem = cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
using Tile = Shape<_128,_128,_256>;
using Cluster = Shape<_1,_1,_1>;
using Arch = cutlass::arch::Sm100;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Out = cutlass::bfloat16_t;
using Data = cutlass::float_e2m1_t;
thread_local std::string error;

template<class T> struct Array {
    std::vector<T> host;
    cutlass::DeviceAllocation<T> device;
    T* upload() {
        device.reset(host.size());
        device.copy_from_host(host.data());
        return device.get();
    }
};

struct Plan {
    virtual ~Plan() = default;
    virtual cutlass::Status run(cudaStream_t) = 0;
};

template<class F, class Schedule> struct Group : Plan {
    using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, Op, Tile, Cluster, Shape<_128,_64>, float, float, Out, Row*, 8, Out, Row*, 8,
        cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>::CollectiveOp;
    using Main = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, Op, F, Row*, 32, F, Col*, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
        Schedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem, Main, Epi>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using SF = typename Kernel::ElementSF;
    using Config = typename Main::Sm1xxBlkScaledConfig;
    Array<Problem::UnderlyingProblemShape> shapes;
    Array<const Data*> a, b;
    Array<const SF*> sa, sb;
    Array<const Out*> c;
    Array<Out*> d;
    Array<typename Kernel::InternalStrideA> da;
    Array<typename Kernel::InternalStrideB> db;
    Array<typename Kernel::InternalStrideD> dd;
    Array<typename Main::InternalLayoutSFA> la;
    Array<typename Main::InternalLayoutSFB> lb;
    cutlass::DeviceAllocation<uint8_t> workspace;
    Gemm gemm;

    cutlass::Status init(int count, const int* rows, int n, int k, void** ptr, Out* out, cudaStream_t stream) {
        for (int i = 0; i < count; ++i, ptr += 4) {
            int m = rows[i];
            shapes.host.push_back(make_shape(m,n,k));
            a.host.push_back(static_cast<Data*>(ptr[0]));
            b.host.push_back(static_cast<Data*>(ptr[1]));
            sa.host.push_back(static_cast<SF*>(ptr[2]));
            sb.host.push_back(static_cast<SF*>(ptr[3]));
            c.host.push_back(out);
            d.host.push_back(out);
            out += int64_t(m) * n;
            da.host.push_back(cutlass::make_cute_packed_stride(typename Kernel::InternalStrideA{}, {m,k,1}));
            db.host.push_back(cutlass::make_cute_packed_stride(typename Kernel::InternalStrideB{}, {n,k,1}));
            dd.host.push_back(cutlass::make_cute_packed_stride(typename Kernel::InternalStrideD{}, {m,n,1}));
            la.host.push_back(Config::tile_atom_to_shape_SFA(make_shape(m,n,k,1)));
            lb.host.push_back(Config::tile_atom_to_shape_SFB(make_shape(m,n,k,1)));
        }
        auto stride = dd.upload();
        typename Gemm::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGrouped,
            {count, shapes.upload(), shapes.host.data()},
            {a.upload(), da.upload(), b.upload(), db.upload(), sa.upload(), la.upload(), sb.upload(), lb.upload()},
            {{1.f, 0.f}, c.upload(), stride, d.upload(), stride}
        };
        // Grouped TMA descriptor workspace and the persistent grid both use this count.
        cudaGetDevice(&args.hw_info.device_id);
        args.hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
            args.hw_info.device_id);
        if (args.hw_info.sm_count <= 0) return cutlass::Status::kErrorInvalidProblem;
        auto status = gemm.can_implement(args);
        if (status != cutlass::Status::kSuccess) return status;
        workspace.reset(Gemm::get_workspace_size(args));
        return gemm.initialize(args, workspace.get(), stream);
    }
    cutlass::Status run(cudaStream_t stream) override { return gemm.run(stream); }
};

template<class T, class... Args> Plan* create(Args... args) {
    auto plan = std::make_unique<T>();
    auto status = plan->init(args...);
    if (status == cutlass::Status::kSuccess) return plan.release();
    error = cutlassGetStatusString(status);
    return nullptr;
}
using NV = Group<cutlass::nv_float4_t<Data>, cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100>;
using MX = Group<cutlass::mx_float4_t<Data>, cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmMxf4Sm100>;
}

extern "C" {
void* grouped_create(int nv, int count, const int* rows, int n, int k, void** ptr, Out* out, cudaStream_t stream) {
    try {
        return nv ? create<NV>(count, rows, n, k, ptr, out, stream)
                  : create<MX>(count, rows, n, k, ptr, out, stream);
    } catch (const std::exception& e) { error = e.what(); return nullptr; }
}
const char* grouped_error() { return error.c_str(); }
void grouped_destroy(void* plan) { delete static_cast<Plan*>(plan); }
const char* grouped_run(void* plan, cudaStream_t stream) {
    auto status = static_cast<Plan*>(plan)->run(stream);
    return status == cutlass::Status::kSuccess ? nullptr : cutlassGetStatusString(status);
}
}
