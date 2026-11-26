"""Persistent FP4 expert tiles with the SM100 TMA and MMA pipeline."""

from functools import partial
from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_ptr

from integration.custom_ops import bind_grouped
from integration.grouped_check import build as build_v1
from integration.test_custom_ops import verify_grouped
from kernels.gemm._blackwell import Sm100BlockScaledPersistentDenseGemmKernel
from lab import save_json


TILE_M = 128
FP4 = cutlass.Float4E2M1FN


@cute.jit
def dispatch(a: cute.Pointer, b: cute.Pointer, sa: cute.Pointer, sb: cute.Pointer, c: cute.Pointer,
             stream: cuda.CUstream, kernel: cutlass.Constexpr, shape: cutlass.Constexpr,
             clusters: cutlass.Constexpr):
    major = tcgen05.OperandMajorMode.K
    kernel(a, b, sa, sb, c, (major, major, utils.LayoutEnum.ROW_MAJOR), shape, clusters, stream)


def packed_operands(experts, order, padded_rows, scale_one):
    a = torch.cat([torch.nn.functional.pad(experts[i].a, (0, 0, 0, padded_rows - experts[i].a.shape[0]))
                   for i in order])
    b = torch.cat([experts[i].b for i in order])
    scales_a = torch.cat([
        torch.nn.functional.pad(experts[i].sa,
                                (0, 0, 0, 0, 0, 0, 0, 0, 0, padded_rows // TILE_M - experts[i].sa.shape[0]),
                                value=scale_one)
        for i in order
    ])
    scales_b = torch.cat([experts[i].sb for i in order])
    return a, b, scales_a.view(a.shape[0], -1), scales_b.view(b.shape[0], -1)


def build(case, inputs, output_dir, *, tile_n=192, clc=True, lpt=True, swizzle=1):
    rows, n, k = tuple(case["M_list"]), case["N"], case["K"]
    if k % 256 or n % 32 or len(rows) != len(inputs.experts):
        raise ValueError("Grouped TMA needs matching experts, aligned N and complete K256 tiles")
    padded_rows = (max(rows) + TILE_M - 1) // TILE_M * TILE_M
    order = tuple(sorted(range(len(rows)), key=rows.__getitem__, reverse=True)) if lpt else tuple(range(len(rows)))
    positions = {expert: position for position, expert in enumerate(order)}
    device = inputs.out.device
    gather = torch.tensor([positions[expert] * padded_rows + row
                           for expert, count in enumerate(rows) for row in range(count)],
                          device=device, dtype=torch.int64)
    nvfp4 = case["dtype"] == "nvfp4"
    scale = cutlass.Float8E4M3FN if nvfp4 else cutlass.Float8E8M0FNU
    scale_one = 0x38 if nvfp4 else 127
    kernel = Sm100BlockScaledPersistentDenseGemmKernel(
        16 if nvfp4 else 32, (TILE_M, tile_n), (1, 1),
        early_acc_release=tile_n < 256, swizzle_size=swizzle,
        raster_along_m=False, dynamic_schedule=clc,
    )
    shape = (padded_rows, n, k, len(rows))

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def arguments(tensors):
        return tuple(make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
                     for dtype, tensor in zip((FP4, FP4, scale, scale, cutlass.BFloat16), tensors))

    def workspace():
        return torch.empty((padded_rows * len(rows), n), device=device, dtype=torch.bfloat16)

    tensors = packed_operands(inputs.experts, order, padded_rows, scale_one)
    buffer = workspace()
    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        dispatch, *arguments((*tensors, buffer)), stream(), kernel, shape,
        utils.HardwareInfo().get_max_active_clusters(1),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def bind(operands, dest, padded, *, validate=False):
        def launch_into(a, b, sa, sb, out):
            compiled(*arguments((a, b, sa, sb, padded)), stream())
            torch.index_select(padded, 0, gather, out=out)

        def direct():
            launch_into(*operands, dest)
            return dest

        direct.native_inputs = operands
        direct.launch_into = launch_into
        apply = bind_grouped(direct, dest)

        def launch():
            apply(dest)
            return dest

        if validate:
            diagnostics = verify_grouped(direct, apply)
            save_json(output_dir / "graph_validation.json", diagnostics)
            launch.layout = dict(
                experts=len(rows), expert_rows=rows, problem_order=order,
                tile=[TILE_M, tile_n, 256], ab_stages=kernel.num_ab_stage, acc_stages=kernel.num_acc_stage,
                tiles=len(rows) * (padded_rows // TILE_M) * ((n + tile_n - 1) // tile_n),
                scheduler="clc" if clc else "static_persistent", output_compaction="index_select", graph_validation=diagnostics,
            )
        return launch

    launch = bind(tensors, inputs.out, buffer, validate=True)

    def with_inputs(other):
        return bind(packed_operands(other.experts, order, padded_rows, scale_one), other.out, workspace())

    launch.with_inputs = with_inputs
    return launch


build.compact_inputs = True
build.comparisons = (
    ("Grouped v1 custom_op", build_v1),
    ("Native 128x256 static LPT", partial(build, tile_n=256, clc=False)),
    ("Native 128x256 CLC input order", partial(build, tile_n=256, lpt=False)),
    ("Native 128x192 CLC input order", partial(build, lpt=False)),
)
