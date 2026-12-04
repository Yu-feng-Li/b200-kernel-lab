"""Split-KV reduction for FP8 latent attention."""
import triton
import triton.language as tl

SCORE_STAGES = 2


@triton.jit
def merge_head_tiles(partial, lse, out, SPLITS: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, BH: tl.constexpr, BD: tl.constexpr):
    batch = tl.program_id(2)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    split = tl.arange(0, SPLITS)
    logs = tl.load(lse + (batch * SPLITS + split[:, None]) * H + head[None, :])
    peak = tl.max(logs, axis=0)
    weights = tl.exp2(logs - peak[None, :])
    norm = tl.sum(weights, axis=0)
    result = tl.full((BH, BD), 0, tl.float32)
    for part in tl.static_range(SPLITS):
        weight = tl.exp2(tl.load(lse + (batch * SPLITS + part) * H + head) - peak)
        offsets = ((batch * SPLITS + part) * H + head[:, None]) * D + col[None, :]
        result += weight[:, None] * tl.load(partial + offsets)
    tl.store(out + (batch * H + head[:, None]) * D + col[None, :], result / norm[:, None])
