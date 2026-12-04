"""FP8 row gathering and Top-K score validation."""
import torch
import triton
import triton.language as tl


def selection_check(inputs, indices):
    from lab.errors import ValidationFailure

    ranked = inputs.reference_scores.gather(-1, indices).sort(dim=-1, descending=True).values
    error = float((ranked - inputs.reference_topk_scores).abs().max())
    if error > 1e-4:
        raise ValidationFailure(f"Top-K score verification failed: max error {error:.6g}")
    return {"topk_max_abs_score_error": error}


@triton.jit
def _gather_fp8_rows(cache, selected_ids, output, length: tl.constexpr, top: tl.constexpr,
                     dim: tl.constexpr, rows: tl.constexpr):
    block, batch = tl.program_id(0), tl.program_id(1)
    row = block * rows + tl.arange(0, rows)
    source = batch * length + tl.load(selected_ids + batch * top + row)
    channels = tl.arange(0, dim)
    data = tl.load(cache + source[:, None] * dim + channels[None, :])
    tl.store(output + (batch * top + row[:, None]) * dim + channels[None, :], data)


def gather_fp8_rows(indices, cache, gathered):
    batch, _, length, dim = cache.shape
    top = gathered.shape[-2]
    if top % 8:
        raise ValueError("FP8 gather requires complete eight-row tiles")
    _gather_fp8_rows[(top // 8, batch)](cache.view(torch.uint8), indices, gathered, length, top, dim, 8, num_warps=4)
