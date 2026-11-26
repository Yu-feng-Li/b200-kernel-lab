"""Native E2M1 × E2M1 GEMM with MXFP4 or NVFP4 block scaling."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_ptr
import cutlass.utils as utils
import torch

from kernels.gemm._blackwell import Sm100BlockScaledPersistentDenseGemmKernel


@cute.jit
def dispatch(
    a: cute.Pointer,
    b: cute.Pointer,
    sa: cute.Pointer,
    sb: cute.Pointer,
    c: cute.Pointer,
    stream: cuda.CUstream,
    impl: cutlass.Constexpr,
    shape: cutlass.Constexpr,
    clusters: cutlass.Constexpr,
):
    impl(
        a,
        b,
        sa,
        sb,
        c,
        (
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            utils.LayoutEnum.ROW_MAJOR,
        ),
        (*shape, 1),
        clusters,
        stream,
    )


def compile_gemm(
    case, inputs, output_dir, tile=(128, 128), cluster=(1, 1), *,
    partials=None, early_acc_release=False, mainloop_k_instructions=4,
    swizzle_size=1, raster_along_m=True,
    load_cache_policy=(None, None, None, None), ab_stage_limit=0, dynamic_schedule=False,
):
    sf_type = cutlass.Float8E4M3FN if inputs.dtype == "nvfp4" else cutlass.Float8E8M0FNU
    shape = (inputs.m_storage, case["N"], inputs.k_storage)
    split_k = 1 if partials is None else partials.shape[0]
    impl = Sm100BlockScaledPersistentDenseGemmKernel(
        inputs.scale_vector, tile, cluster, split_k,
        split_output_m=0 if partials is None else partials.shape[1],
        early_acc_release=early_acc_release,
        mainloop_k_instructions=mainloop_k_instructions,
        swizzle_size=swizzle_size, raster_along_m=raster_along_m,
        load_cache_policy=load_cache_policy, ab_stage_limit=ab_stage_limit, dynamic_schedule=dynamic_schedule,
    )
    destination = inputs.native_out if partials is None else partials
    output = inputs.out if partials is None else partials
    operands = (inputs.a, inputs.b, inputs.sa, inputs.sb, destination)
    types = (
        cutlass.Float4E2M1FN,
        cutlass.Float4E2M1FN,
        sf_type,
        sf_type,
        cutlass.BFloat16 if partials is None else cutlass.Float32,
    )
    args = [
        make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, tensor in zip(types, operands)
    ]

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch,
        *args,
        stream(),
        impl,
        shape,
        utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1]),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def bind(runtime_args, tensors, result):
        def launch():
            _ = tensors
            compiled(*runtime_args, stream())
            return result

        return launch

    launch = bind(args, operands, output)
    if partials is None:
        def with_inputs(other):
            other = other.compact_k(case["K"]) if inputs.k_storage == case["K"] else other
            tensors = (other.a, other.b, other.sa, other.sb, other.native_out)
            pointers = [
                make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                for dtype, tensor in zip(types, tensors)
            ]
            return bind(pointers, tensors, other.out)

        launch.with_inputs = with_inputs

    launch.layout = dict(
        m_storage=inputs.m_storage,
        k_storage=inputs.k_storage,
        input_policy="prepacked" if inputs.k_storage != case["K"] else "compact",
        tile=list(tile),
        cluster=list(cluster),
        ab_stages=impl.num_ab_stage,
        acc_stages=impl.num_acc_stage,
        c_stages=impl.num_c_stage,
        tmem_cols_used=impl.tmem_cols_used,
        early_acc_release=early_acc_release,
        k_tile=impl.mma_tiler[2],
        swizzle_size=swizzle_size,
        raster_along_m=raster_along_m,
        multicast={"A": impl.num_mcast_ctas_a, "B": impl.num_mcast_ctas_b,
                   "SFA": impl.num_mcast_ctas_a, "SFB": impl.num_mcast_ctas_sfb},
    )
    if dynamic_schedule:
        launch.layout["scheduler"] = "clc"
    return launch


def build(case, inputs, output_dir):
    return compile_gemm(case, inputs, output_dir)


def build_online_pad(case, inputs, output_dir):
    """Measure expansion of a fresh packed activation with prepacked weights."""
    from dataclasses import replace

    k = case["K"]
    compact = inputs.compact_k(k)
    a = torch.empty_like(inputs.a)
    sa = torch.empty_like(inputs.sa)
    padded = replace(inputs, a=a, sa=sa)
    gemm = build(case, padded, output_dir)
    valid_bytes = k // 2
    valid_atoms = compact.sa.shape[1]
    scale_one = 0x38 if inputs.dtype == "nvfp4" else 127

    def launch():
        a[:, :valid_bytes].copy_(compact.a)
        a[:, valid_bytes:].zero_()
        sa[:, :valid_atoms].copy_(compact.sa)
        if sa.shape[1] > valid_atoms:
            sa[:, valid_atoms:].fill_(scale_one)
        return gemm()

    launch.layout = dict(gemm.layout, input_policy="online_activation_pad")
    return launch
