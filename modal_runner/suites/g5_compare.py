"""G5 NVFP4 experiment. Keep the reference policy frozen across retests."""
from functools import partial

from kernels.gemm.compile import compile_gemm
from kernels.gemm.dense import build as dense
from lab.errors import Unavailable


def build(case, inputs, output_dir):
    if (case["M"], case["N"], case["K"], case["dtype"]) != (8192, 8192, 16384, "nvfp4"):
        raise Unavailable("G5 NVFP4 only")
    return dense(case, inputs, output_dir)


build.compact_inputs = True
build.comparisons = []
BASE = dict(tile=(256, 256), cluster=(2, 1), dynamic_schedule=True,
            raster_along_m=False, swizzle_size=16, load_cache_policy=("last", None, None, None))


def add(name, **overrides):
    fn = partial(compile_gemm, **(BASE | overrides))
    fn.compact_inputs = True
    build.comparisons.append((name, fn))


add("original")
