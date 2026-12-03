"""A1 MXFP4 prefill with vectorized shared-memory numerator updates."""

from kernels.attention.legacy.mxfp4_prefill import build as build_prefill
from kernels.attention.legacy.mxfp4_prefill_v2 import build as build_v2


def build(case, inputs, output_dir):
    return build_prefill(case, inputs, output_dir, streamed=True, vector_o=True)


build.comparisons = (("mxfp4_prefill · v1", build_prefill), ("mxfp4_prefill · v2", build_v2))
