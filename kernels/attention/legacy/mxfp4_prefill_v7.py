"""Two independent causal Q blocks sharing a K/V ring and a score buffer."""
from functools import partial

from kernels.attention.legacy.mxfp4_prefill_v6 import build as build_v6
from kernels.attention.prefill_d128 import build as production_build


def build(*args, **kwargs):
    return production_build(*args, **kwargs)


build.comparisons = (
    ("A1 prefill v6", build_v6),
    ("A1 paired sequence", partial(build, head_pair=False)),
)
