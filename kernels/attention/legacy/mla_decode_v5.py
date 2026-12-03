"""SM100 MLA with two Softmax groups processing disjoint probability scales."""
from functools import partial

from kernels.attention.legacy.mla_decode_v4 import build as build_v4
from kernels.attention.legacy.mla_decode_v4 import sweep_splits
from kernels.attention.mla_decode import build as production_build
from kernels.attention.mla_decode import build_variant


def build(*args, **kwargs):
    return production_build(*args, **kwargs)


def candidate(case, inputs, output_dir, **options):
    return build_variant(case, inputs, output_dir, splits=sweep_splits(case), **options)


build.comparisons = (
    ("mla_decode_v4", build_v4),
    ("Two groups 32 KV4 conditional PV", partial(candidate, wait_for_correction=True)),
    ("Two groups 32 KV5", partial(candidate, kv_stages=5)),
    ("Two groups 32 KV5 conditional PV", partial(candidate, kv_stages=5, wait_for_correction=True)),
    ("Two groups 32 KV6 P1", partial(candidate, kv_stages=6, p_stages=1)),
    ("Two groups 32 KV6 panel128", partial(candidate, kv_stages=6, value_panel=128)),
    ("Two groups 64 KV3 P1 panel128", partial(candidate, tokens=64, kv_stages=3, value_panel=128, p_stages=1)),
)
