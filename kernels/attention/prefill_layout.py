"""Prefill operand layout, compilation and causal masks."""

from shlex import quote

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

from kernels.common.inputs import tiled_scales

TILE = 128
GROUP = 32
QK_SCALE_LOG2 = 1.4426950408889634 / TILE**0.5
FP4 = cutlass.Float4E2M1FN
SF = cutlass.Float8E8M0FNU
FP32 = cutlass.Float32
BF16 = cutlass.BFloat16
U8 = cutlass.Uint8
U32 = cutlass.Uint32


@cute.jit
def mask_logit(value, causal_edge, column, row, score_scale: cutlass.Constexpr = QK_SCALE_LOG2):
    logit = value * FP32(score_scale)
    if causal_edge and column > row:
        logit = FP32(float("-inf"))
    return logit


def compile_prefill(case, x, output_dir, kernel, *specialization, head_dim=TILE):
    b, hq, hk, seq = (case[key] for key in ("B", "H_q", "H_kv", "S_q"))
    if (
        case["operation"] != "attention" or not case["causal"] or
        (case["D_qk"], case["D_v"]) != (head_dim, head_dim) or case["S_kv"] != seq or
        seq % TILE or hq % hk or case.get("v_scale_axis") != "token" or
        (case["q_dtype"], case["kv_dtype"]) != ("mxfp4", "mxfp4")
    ):
        raise ValueError(f"MXFP4 prefill 需要 D={head_dim} 的因果布局和按 token 缩放的 V")

    def block_v(t, columns):
        return t.reshape(b * hk, head_dim, seq // TILE, columns).transpose(1, 2).contiguous()

    v = block_v(x.v_native, TILE // 2)
    sq = tiled_scales(x.q_scales.reshape(-1, head_dim // GROUP))
    sk = tiled_scales(x.k_scales.reshape(-1, head_dim // GROUP))
    sv = tiled_scales(block_v(x.v_scales, TILE // GROUP).reshape(-1, TILE // GROUP))
    out = torch.empty((b, hq, head_dim, seq), device=x.q.device, dtype=torch.bfloat16).transpose(-1, -2)
    tensors = (x.q_native, x.k_native, v, sq, sk, sv, out)
    args = tuple(
        make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for dtype, t in zip((FP4, FP4, FP4, SF, SF, SF, BF16), tensors)
    )

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        kernel, *args, b, hq, hk, seq, *specialization, stream(),
        options=f"--keep-ptx --keep-cubin --dump-dir {quote(str(output_dir))}",
    )

    def launch():
        _ = tensors
        compiled(*args, stream())
        return out

    launch.dtype = "mxfp4_qkvp"
    launch.validation = dict(atol=0.5, rtol=0.12, relative_l2=0.14)
    return launch
