"""D=512 SM100 MXFP4 prefill, with two disjoint 256-channel output panels."""

from kernels.attention.legacy.mxfp4_prefill import TILE, compile_prefill
from kernels.attention.legacy.mxfp4_prefill_v4 import (
    STAGES,
    THREADS,
    TMEM_COLUMNS,
    dispatch,
)

HEAD_DIM = 512
VALUE_PANEL = 256
SCORE_STAGES = 1
TRACE_HEAD_STRIDE = 16


def build(case, inputs, output_dir):
    launch = compile_prefill(
        case, inputs, output_dir, dispatch, HEAD_DIM, VALUE_PANEL, SCORE_STAGES,
        TRACE_HEAD_STRIDE, head_dim=HEAD_DIM,
    )
    launch.layout = dict(
        tile=[TILE, TILE], threads=THREADS, v_scale_axis="token",
        tmem_columns=TMEM_COLUMNS, numerator_storage="tmem",
        pv_channels_per_cta=VALUE_PANEL, output_panels=HEAD_DIM // VALUE_PANEL,
        qk_repeats=HEAD_DIM // VALUE_PANEL, score_stages=SCORE_STAGES,
        kv_stages=STAGES, probability_stages=STAGES, iket_head_stride=TRACE_HEAD_STRIDE,
    )
    return launch
