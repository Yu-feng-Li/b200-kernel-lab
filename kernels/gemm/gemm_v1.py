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
    partials=None, early_acc_release=False,
):
    sf_type = cutlass.Float8E4M3FN if inputs.dtype == "nvfp4" else cutlass.Float8E8M0FNU
    shape = (inputs.m_storage, case["N"], inputs.k_storage)
    split_k = 1 if partials is None else partials.shape[0]
    impl = Sm100BlockScaledPersistentDenseGemmKernel(
        inputs.scale_vector, tile, cluster, split_k,
        split_output_m=0 if partials is None else partials.shape[1],
        early_acc_release=early_acc_release,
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

    def launch():
        compiled(*args, stream())
        return output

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
    )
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
