"""G5 cluster raster, TMA cache hints and accumulator/operand pipeline candidates."""

from functools import partial

from lab.errors import Unavailable
from kernels.gemm.compile import compile_gemm
from kernels.gemm.legacy.gemm_v4 import build as build_v4


def peak_shape(case):
    return (case["M"], case["N"], case["K"]) == (8192, 8192, 16384)


def peak_candidate(
    case, inputs, output_dir, *, swizzle=16, along_m=False,
    cache=(None, None, None, None), tile_n=256, early_acc=False, k_mmas=4, ab_limit=0, clc=False,
):
    if not peak_shape(case):
        raise Unavailable("候选仅用于 G5")
    launch = compile_gemm(
        case, inputs.compact_k(case["K"]), output_dir,
        tile=(256, tile_n), cluster=(2, 1), early_acc_release=early_acc,
        mainloop_k_instructions=k_mmas, swizzle_size=swizzle, raster_along_m=along_m,
        load_cache_policy=cache, ab_stage_limit=ab_limit, dynamic_schedule=clc,
    )
    launch.layout["tma_cache_policy"] = dict(zip(("A", "B", "SFA", "SFB"), cache))
    return launch


def build(case, inputs, output_dir):
    if peak_shape(case):
        if case["dtype"] == "nvfp4":
            return peak_candidate(case, inputs, output_dir, clc=True, cache=("last", None, None, None))
        return peak_candidate(case, inputs, output_dir, swizzle=8, clc=True)
    return build_v4(case, inputs, output_dir)


def candidate(name, **options):
    variant = partial(peak_candidate, **options)
    variant.compact_inputs = True
    return name, variant


build.compact_inputs = True
build.comparisons = (
    ("gemm_v4", build_v4),
    *(
        candidate(f"Raster {axis} sw{size}", swizzle=size, along_m=axis == "M")
        for axis in ("N", "M") for size in (4, 8, 12, 16)
        if (axis, size) != ("N", 4)
    ),
    candidate("Cache A first", cache=("first", None, None, None)),
    candidate("Cache B first", cache=(None, "first", None, None)),
    candidate("Cache A last", cache=("last", None, None, None)),
    candidate("Cache B last", cache=(None, "last", None, None)),
    candidate("Cache SFA SFB last", cache=(None, None, "last", "last")),
    candidate("Cache SFA SFB first", cache=(None, None, "first", "first")),
    candidate("Pipeline K128", k_mmas=2),
    candidate("Pipeline K512", k_mmas=8),
    candidate("Pipeline AB4", ab_limit=4),
    candidate("Pipeline ACC2 N128", tile_n=128),
    candidate("Pipeline ACC2 N192", tile_n=192),
    candidate("Pipeline ACC2 N192 early", tile_n=192, early_acc=True),
    candidate("CLC N sw16", clc=True),
    candidate("CLC N sw8", clc=True, swizzle=8),
    candidate("CLC cache A last", clc=True, cache=("last", None, None, None)),
    candidate("CLC cache scale last", clc=True, cache=(None, None, "last", "last")),
)
