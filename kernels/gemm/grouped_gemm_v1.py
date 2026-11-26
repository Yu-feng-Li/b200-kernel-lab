"""One persistent Blackwell FP4 launch for a non-uniform MoE group."""

from itertools import accumulate

import torch
import triton
import triton.language as tl

from kernels.gemm.gemm_tuning import expert_tile_ends


@triton.jit
def grouped_kernel(
    a, b, sa, sb, out, ms, a_starts, c_starts, tile_ends,
    N: tl.constexpr, K: tl.constexpr, EXPERTS: tl.constexpr, PADDED_EXPERTS: tl.constexpr,
    TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SCALE_VECTOR: tl.constexpr,
):
    experts = tl.arange(0, PADDED_EXPERTS)
    ends = tl.load(tile_ends + experts, experts < EXPERTS, other=TILES)
    n_tiles: tl.constexpr = (N + BN - 1) // BN
    k_bytes: tl.constexpr = K // 2
    scale_cols: tl.constexpr = K // SCALE_VECTOR
    for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
        expert = tl.sum((tile >= ends).to(tl.int32), axis=0)
        first = tl.load(tile_ends + expert - 1, expert > 0, other=0)
        local = tile - first
        a_base = tl.load(a_starts + expert)
        c_base = tl.load(c_starts + expert)
        m = tl.load(ms + expert)
        rows = (local // n_tiles) * BM + tl.arange(0, BM)
        cols = (local % n_tiles) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0, tl.float32)
        for kk in range(K // BK):
            k_offsets = kk * (BK // 2) + tl.arange(0, BK // 2)
            s_offsets = kk * (BK // SCALE_VECTOR) + tl.arange(0, BK // SCALE_VECTOR)
            va = tl.load(a + ((a_base + rows[:, None]) * k_bytes + k_offsets[None, :]),
                         rows[:, None] < m, other=0)
            vb = tl.load(b + ((expert * N + cols[:, None]) * k_bytes + k_offsets[None, :]),
                         cols[:, None] < N, other=0)
            ascale = tl.load(sa + ((a_base + rows[:, None]) * scale_cols + s_offsets[None, :]),
                             rows[:, None] < m, other=0)
            bscale = tl.load(sb + ((expert * N + cols[:, None]) * scale_cols + s_offsets[None, :]),
                             cols[:, None] < N, other=0)
            if SCALE_VECTOR == 16:
                ascale = ascale.to(tl.float8e4nv, bitcast=True)
                bscale = bscale.to(tl.float8e4nv, bitcast=True)
            acc = tl.dot_scaled(va, ascale, "e2m1", vb.T, bscale, "e2m1", acc)
        tl.store(out + (c_base + rows[:, None]) * N + cols[None, :],
                 acc, (rows[:, None] < m) & (cols[None, :] < N))


def unpack_scales(tiled, rows, k, vector):
    return tiled.permute(0, 3, 2, 1, 4).contiguous().reshape(-1, k // vector)[:rows]


def build(case, inputs, output_dir, *, tile=(128, 128, 256)):
    sizes, n, k = tuple(case["M_list"]), case["N"], case["K"]
    bm, bn, bk = tile
    if n % bn or k % bk or len(sizes) != len(inputs.experts):
        raise ValueError("Grouped FP4 requires matching expert count and aligned N/K")
    vector = 16 if case["dtype"] == "nvfp4" else 32
    physical_rows = tuple(g.m_storage for g in inputs.experts)
    a = torch.cat([g.a for g in inputs.experts])
    b = torch.cat([g.b for g in inputs.experts])
    sa = torch.cat([unpack_scales(g.sa, g.m_storage, k, vector).view(torch.uint8) for g in inputs.experts])
    sb = torch.cat([unpack_scales(g.sb, n, k, vector).view(torch.uint8) for g in inputs.experts])

    def ints(values):
        return torch.tensor(values, device=a.device, dtype=torch.int32)

    ends = expert_tile_ends(sizes, n, tile_m=bm, tile_n=bn)
    positions = ints(sizes), ints((0, *accumulate(physical_rows[:-1]))), ints((0, *accumulate(sizes[:-1]))), ints(ends)
    grid = (min(ends[-1], torch.cuda.get_device_properties(a.device).multi_processor_count),)
    args = (a, b, sa, sb, inputs.out, *positions, n, k, len(sizes), triton.next_power_of_2(len(sizes)),
            ends[-1], bm, bn, bk, vector)
    options = dict(num_warps=4, num_stages=2)
    compiled = grouped_kernel.warmup(*args, grid=grid, **options)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "grouped.ptx").write_text(compiled.asm["ptx"])
    (output_dir / "grouped.cubin").write_bytes(compiled.asm["cubin"])

    def launch():
        grouped_kernel[grid](*args, **options)
        return inputs.out

    def launch_into(a, b, sa, sb, out):
        grouped_kernel[grid](a, b, sa, sb, out, *args[5:], **options)

    launch.launch_into = launch_into
    launch.native_inputs = (a, b, sa, sb)
    launch.layout = dict(experts=len(sizes), expert_rows=list(sizes), physical_rows=list(physical_rows),
                         tiles=ends[-1], persistent_ctas=grid[0], tile=[bm, bn, bk])
    return launch
