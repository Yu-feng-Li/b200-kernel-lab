"""Double-buffered FP4 GEMM with parallel K partitions for narrow decode."""

import torch
import triton
import triton.language as tl

from kernels.gemm.gemm_v1 import compile_gemm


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

    def launch():
        gemm()
        reduce_split_k[grid](*args)
        return inputs.out

    launch.layout = dict(
        gemm.layout,
        split_k=splits,
        workspace_bytes=partials.nbytes,
        input_policy="split_k",
    )
    return launch


def build_prefill(case, inputs, output_dir, tile_n, cluster):
    # Two accumulator banks and the scale-factor columns share 512 TMEM columns.
    return compile_gemm(
        case, inputs, output_dir, tile=(256, tile_n), cluster=cluster,
        early_acc_release=True,
    )


def build_prefill_256x128(case, inputs, output_dir):
    return build_prefill(case, inputs, output_dir, 128, (2, 1))


def build(case, inputs, output_dir):
    m, n, k = (case[key] for key in ("M", "N", "K"))
    inputs = inputs.compact_k(k)
    if (m, n, k) == (16, 1024, 5120):
        return build_split_k(case, inputs, output_dir, 8, (128, 64))
    if m >= 1024:
        cluster = (2, 2) if n == 4608 else (2, 1)
        return build_prefill(case, inputs, output_dir, 192, cluster)
    launch = compile_gemm(case, inputs, output_dir)
    if k % 256:
        launch.layout.update(
            input_policy="tma_oob",
            scale_k_storage=inputs.sa.shape[1] * inputs.scale_vector * 4,
        )
    return launch


build.compact_inputs = True
