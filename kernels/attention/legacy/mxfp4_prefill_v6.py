"""Causal MXFP4 prefill with separate QK/PV issue warps and diagonal mask specialization."""
from functools import partial

from kernels.attention.legacy.mxfp4_prefill import TILE, compile_prefill
from kernels.attention.legacy.mxfp4_prefill_v4 import STAGES, THREADS, TMEM_COLUMNS
from kernels.attention.legacy.mxfp4_prefill_v5 import build as build_v5
from kernels.attention.prefill_fp8 import (
    apply_diagonal_mask,
    dispatch,
    fp8_probabilities,
)


def build_variant(
    case, inputs, output_dir, *, split_mma=False, packed_mul=True, p_stages=STAGES,
    mask_prepass=True, emulation_period=0,
):
    launch = compile_prefill(
        case, inputs, output_dir, dispatch, TILE, TILE, STAGES, 8,
        split_mma, packed_mul, p_stages, mask_prepass, emulation_period,
    )
    launch.dtype = "mxfp4_qkv_fp8p"
    launch.validation = dict(atol=0.08, rtol=0.05, relative_l2=0.02)
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS + (32 if split_mma else 0), v_scale_axis="token",
        prob_dtype="e4m3", numerator_storage="tmem", tmem_columns=TMEM_COLUMNS,
        score_stages=STAGES, kv_stages=STAGES, probability_stages=p_stages,
        split_mma_issue=split_mma, packed_probability_mul=packed_mul,
        separate_diagonal_mask=mask_prepass, exp2_emulation_period=emulation_period,
    )
    return launch


def build(case, inputs, output_dir):
    return build_variant(case, inputs, output_dir, mask_prepass=False, packed_mul=False)


build.comparisons = (
    ("mxfp4_prefill_v5", build_v5),
    ("Prepass · scalar P", partial(build_variant, packed_mul=False)),
    ("Separate QK/PV · P2", partial(build_variant, split_mma=True)),
    ("Separate QK/PV · P3", partial(build_variant, split_mma=True, p_stages=3)),
    ("In-loop mask · native ex2", partial(build_variant, mask_prepass=False, packed_mul=False)),
    ("In-loop mask · quarter polynomial", partial(build_variant, mask_prepass=False, emulation_period=1)),
    ("Prepass · quarter polynomial", partial(build_variant, emulation_period=1)),
)
