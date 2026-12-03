"""Test D128 and D512 prefill candidates on one B200 worker."""
from kernels.attention.legacy.mxfp4_prefill_d512_v2 import build as build_d512
from kernels.attention.legacy.mxfp4_prefill_v7 import build as build_d128
from kernels.attention.prefill import build as production_build
from lab.errors import Unavailable


def build(*args, **kwargs):
    return production_build(*args, **kwargs)


def for_dimension(dimension, builder):
    def selected(case, inputs, output_dir):
        if case["D_qk"] != dimension:
            raise Unavailable(f"适用于 D{dimension} Prefill")
        return builder(case, inputs, output_dir)

    return selected


build.comparisons = tuple(
    (label, for_dimension(dimension, candidate))
    for dimension, builder in ((128, build_d128), (512, build_d512))
    for label, candidate in builder.comparisons
)
