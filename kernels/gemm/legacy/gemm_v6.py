"""Short-K G3 tile and scheduler comparisons with the v5 shape fallback."""

from functools import partial

from lab.errors import Unavailable
from kernels.gemm.compile import compile_gemm
from kernels.gemm.legacy.gemm_v5 import build as build_v5


def is_g3(case):
    return (case["M"], case["N"], case["K"]) == (4096, 4608, 5120)


def g3_candidate(case, inputs, output_dir, *, tile, cluster, clc=True,
                 swizzle=1, along_m=False, ab_limit=0, cache=(None, None, None, None)):
    if not is_g3(case):
        raise Unavailable("此 Tile 和调度候选仅用于 G3")
    launch = compile_gemm(
        case, inputs.compact_k(case["K"]), output_dir,
        tile=tile, cluster=cluster, early_acc_release=tile[1] < 256,
        dynamic_schedule=clc, swizzle_size=swizzle, raster_along_m=along_m,
        ab_stage_limit=ab_limit, load_cache_policy=cache,
    )
    launch.layout["tma_cache_policy"] = dict(zip(("A", "B", "SFA", "SFB"), cache))
    return launch


def candidate(name, tile, cluster, **options):
    build_variant = partial(g3_candidate, tile=tile, cluster=cluster, **options)
    build_variant.compact_inputs = True
    return name, build_variant


def build(case, inputs, output_dir):
    if is_g3(case):
        return g3_candidate(case, inputs, output_dir, tile=(256, 256), cluster=(2, 1))
    return build_v5(case, inputs, output_dir)


build.compact_inputs = True
build.comparisons = (
    ("gemm_v5", build_v5),
    candidate("G3 256x256 2x1 CLC", (256, 256), (2, 1)),
    candidate("G3 256x256 2x1 CLC AB5", (256, 256), (2, 1), ab_limit=5),
    candidate("G3 256x256 2x1 static", (256, 256), (2, 1), clc=False),
    candidate("G3 256x192 2x2 CLC", (256, 192), (2, 2), along_m=True),
    candidate("G3 256x192 2x1 CLC", (256, 192), (2, 1)),
    candidate("G3 256x192 2x1 CLC N4", (256, 192), (2, 1), swizzle=4),
    candidate("G3 256x192 2x1 CLC M4", (256, 192), (2, 1), swizzle=4, along_m=True),
    candidate("G3 256x192 2x1 CLC A-last", (256, 192), (2, 1), cache=("last", None, None, None)),
    candidate("G3 256x128 2x1 CLC", (256, 128), (2, 1), swizzle=4),
    candidate("G3 128x128 1x1 CLC", (128, 128), (1, 1), swizzle=4),
    candidate("G3 128x256 1x1 CLC", (128, 256), (1, 1)),
)
