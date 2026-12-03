"""FP4 GEMM with shape dispatch and static cluster-raster candidates."""

from functools import partial

from lab.errors import Unavailable
from lab.gemm_policy import initial_gemm_policy
from kernels.gemm.compile import compile_gemm
from kernels.gemm.legacy.gemm_v2 import build as build_v2
from kernels.gemm.legacy.gemm_v3 import build as build_v3, build_split_k
from kernels.gemm.legacy.grouped_gemm_v1 import build as build_grouped


def build(case, inputs, output_dir):
    if "M_list" in case:
        tile = (128, 128, 256) if case["N"] % 256 else (128, 256, 256)
        return build_grouped(case, inputs, output_dir, tile=tile)
    policy = initial_gemm_policy(case)
    inputs = inputs.compact_k(case["K"])
    if policy.get("splits"):
        return build_split_k(case, inputs, output_dir, policy["splits"], policy["tile"])
    return compile_gemm(case, inputs, output_dir, **policy)


def g5_candidate(case, inputs, output_dir, **policy):
    if not case["id"].startswith("G5_"):
        raise Unavailable("此候选仅用于 G5")
    return compile_gemm(case, inputs.compact_k(case["K"]), output_dir, **policy)


def dense_control(builder):
    def build_control(case, inputs, output_dir):
        if "M_list" in case:
            raise Unavailable("单矩阵 GEMM 对照不适用于非均匀 expert 批次")
        return builder(case, inputs, output_dir)

    build_control.compact_inputs = True
    return build_control


build.compact_inputs = True
build.comparisons = (
    ("gemm_v2", dense_control(build_v2)),
    ("gemm_v3", dense_control(build_v3)),
    ("v4 · 256×256 / 2×1 N sw2",
     partial(g5_candidate, tile=(256, 256), cluster=(2, 1), swizzle_size=2, raster_along_m=False)),
    ("v4 · 256×256 / 2×1 M sw4",
     partial(g5_candidate, tile=(256, 256), cluster=(2, 1), swizzle_size=4, raster_along_m=True)),
)
