"""D512 causal prefill using E4M3 probabilities and native E2M1 values."""

from copy import copy

from kernels.attention.prefill_fp8 import STAGES, THREADS, TMEM_COLUMNS, dispatch
from kernels.attention.prefill_layout import TILE, compile_prefill


def build(case, inputs, output_dir, *, value_panel=256, packed_mul=False, p_stages=STAGES, split_mma=False):
    head_dim = 512
    score_stages = 1 if value_panel == 256 else 2
    # The shared dispatcher uses the D128 softmax temperature. Fold
    # sqrt(128 / 512) into the E8M0 Q scales during layout preparation.
    # The packer emits exponents >= -126, leaving room for this exact shift.
    scaled = copy(inputs)
    scaled.q_scales = inputs.q_scales - 1
    launch = compile_prefill(
        case, scaled, output_dir, dispatch, head_dim, value_panel, score_stages, 16,
        split_mma, packed_mul, p_stages, False, 0, head_dim=head_dim,
    )
    launch.dtype = "mxfp4_qkv_fp8p"
    launch.validation = dict(atol=0.10, rtol=0.05, relative_l2=0.025)
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS + 32 * split_mma, v_scale_axis="token",
        prob_dtype="e4m3", tmem_columns=TMEM_COLUMNS, numerator_storage="tmem",
        pv_channels_per_cta=value_panel, output_panels=head_dim // value_panel,
        qk_repeats=head_dim // value_panel, score_stages=score_stages,
        kv_stages=STAGES, probability_stages=p_stages, packed_probability_mul=packed_mul, split_mma=split_mma,
        iket_head_stride=16, query_scale_exponent_offset=-1,
    )
    return launch
