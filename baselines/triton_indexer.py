"""SM100 pageless indexer with the same FP8 Q and MXFP4 K as the CuTe kernel."""

import triton
import triton.language as tl
import torch

from baselines.common import Unavailable


@triton.jit
def score_tiles(q, k, scales, weights, out, SK: tl.constexpr, TOKENS: tl.constexpr):
    block, batch = tl.program_id(0), tl.program_id(1)
    tokens = block * TOKENS + tl.arange(0, TOKENS)
    heads = tl.arange(0, 32)
    features = tl.arange(0, 128)
    packed_features = tl.arange(0, 64)
    groups = tl.arange(0, 4)

    packed = tl.load(k + (batch * SK + tokens[:, None]) * 64 + packed_features[None, :])
    k_scale = tl.load(scales + (batch * SK + tokens[:, None]) * 4 + groups[None, :])
    query = tl.load(q + (batch * 32 + heads[:, None]) * 128 + features[None, :])
    query_scale = tl.full((32, 4), 127, tl.uint8)
    scores = tl.dot_scaled(packed, k_scale, "e2m1", query.T, query_scale, "e4m3")
    weight = tl.load(weights + batch * 32 + heads).to(tl.float32)
    result = tl.sum(tl.maximum(scores, 0) * weight[None, :], axis=1)
    tl.store(out + batch * SK + tokens, result)


def build(case, x, output_dir):
    if (
        case["operation"] != "index_scores" or
        (case["H_q"], case["H_kv"], case["S_q"], case["D_qk"]) != (32, 1, 1, 128) or
        (case["q_dtype"], case["kv_dtype"]) != ("fp8", "mxfp4") or
        case["S_kv"] % 128
    ):
        raise Unavailable("Triton Indexer 需要 A4 的 FP8 Q、MXFP4 K 和完整 128-token tile")
    b, sk = case["B"], case["S_kv"]
    out = torch.empty((b, 1, sk), device=x.q.device, dtype=torch.float32)
    grid = (sk // 128, b)
    args = (x.q_native, x.k_native, x.k_scales, x.weights, out, sk, 128)
    kernel = score_tiles.warmup(*args, grid=grid, num_warps=4)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "indexer.ptx").write_text(kernel.asm["ptx"])
    (output_dir / "indexer.cubin").write_bytes(kernel.asm["cubin"])

    def launch():
        score_tiles[grid](*args, num_warps=4)
        return out

    return launch
