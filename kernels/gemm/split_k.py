"""Double-buffered FP4 GEMM with parallel K partitions for narrow decode."""

import torch
import triton
import triton.language as tl

from kernels.gemm.compile import compile_gemm


@triton.jit
def reduce_split_k(
    partials, output, elements: tl.constexpr, splits: tl.constexpr,
    split_block: tl.constexpr, block: tl.constexpr,
):
    cols = tl.program_id(0) * block + tl.arange(0, block)
    planes = tl.arange(0, split_block)
    values = tl.load(
        partials + planes[:, None] * elements + cols[None, :],
        (planes[:, None] < splits) & (cols[None, :] < elements),
        other=0.0,
    )
    tl.store(output + cols, tl.sum(values, axis=0), cols < elements)


def build_split_k(case, inputs, output_dir, splits, tile=(128, 128)):
    partials = torch.empty(
        (splits, case["M"], case["N"]), device=inputs.a.device, dtype=torch.float32
    )
    gemm = compile_gemm(case, inputs, output_dir, tile, partials=partials)
    elements = inputs.out.numel()
    block = 128
    grid = (triton.cdiv(elements, block),)
    args = (partials, inputs.out, elements, splits, triton.next_power_of_2(splits), block)
    reduce_kernel = reduce_split_k.warmup(*args, grid=grid)
    (output_dir / "reduce_split_k.ptx").write_text(reduce_kernel.asm["ptx"])
    (output_dir / "reduce_split_k.cubin").write_bytes(reduce_kernel.asm["cubin"])

    def bind(gemm_launch, runtime_args):
        def launch():
            gemm_launch()
            reduce_kernel[(grid[0], 1, 1)](*runtime_args)
            return runtime_args[1]
        return launch

    def with_inputs(other):
        workspace = torch.empty_like(partials)
        return bind(gemm.with_inputs(other, workspace), (workspace, other.out, *args[2:]))

    launch = bind(gemm, args)
    launch.with_inputs = with_inputs
    launch.layout = dict(
        gemm.layout,
        split_k=splits,
        workspace_bytes=partials.nbytes,
        input_policy="split_k",
    )
    return launch
