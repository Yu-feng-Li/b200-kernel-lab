"""D512 causal prefill using E4M3 probabilities and native E2M1 values."""
from functools import partial

from kernels.attention.legacy.mxfp4_prefill_d512 import build as build_v1
from kernels.attention.prefill_d512 import build as production_build


def build(*args, **kwargs):
    return production_build(*args, **kwargs)


build.comparisons = (
    ("A2 v1 E2M1 P", build_v1),
    ("A2 E4M3 P panel128", partial(build, value_panel=128, packed_mul=True)),
    ("A2 E4M3 P packed panel256", partial(build, packed_mul=True)),
    ("A2 pipeline 3 P stages", partial(build, p_stages=3)),
    ("A2 pipeline split QK/PV", partial(build, split_mma=True)),
    ("A2 pipeline split QK/PV 3 P stages", partial(build, split_mma=True, p_stages=3)),
)
