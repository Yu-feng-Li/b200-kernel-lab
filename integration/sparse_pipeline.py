"""Native A4 scores, GPU Top-K and direct packed gathering for A3."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from kernels.attention.legacy.indexer_v2 import build_topk
from kernels.attention.legacy.mla_decode_v3 import build_variant


@triton.jit
def gather_latent(
    packed, scales, indices, dest, tiled, SOURCE: tl.constexpr, SELECTED: tl.constexpr,
    D: tl.constexpr, TILE: tl.constexpr, ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    source_row = row // SELECTED * SOURCE + tl.load(indices + row).to(tl.int32)
    byte = tl.arange(0, D // 2)
    payload = tl.load(packed + source_row[:, None] * (D // 2) + byte[None, :])
    tl.store(dest + row[:, None] * (D // 2) + byte[None, :], payload)

    groups = tl.arange(0, D // 32)
    exponents = tl.load(scales + source_row[:, None] * (D // 32) + groups[None, :])
    token = row % TILE
    slot = row // TILE * (128 * D // 32)
    offset = groups[None, :] // 4 * 512 + groups[None, :] % 4
    offset = offset + ((token % 32) * 16 + (token // 32) * 4)[:, None]
    tl.store(tiled + slot[:, None] + offset, exponents)


def selection_check(inputs, indices):
    from lab.errors import ValidationFailure

    ranked = inputs.reference_scores.gather(-1, indices).sort(dim=-1, descending=True).values
    error = float((ranked - inputs.reference_topk_scores).abs().max())
    if error > 1e-4:
        raise ValidationFailure(f"Top-K score verification failed: max error {error:.6g}")
    return {"topk_max_abs_score_error": error}


def build_native_pipeline(case, inputs, output_dir, *, decorate=None, project=None,
                          indexer=build_topk, decoder=build_variant):
    top = case["top_k"]
    select = indexer(inputs.index_case, inputs.index, output_dir / "indexer", top)
    x = inputs.latent
    selected = SimpleNamespace(
        q_native=x.q_native,
        k_native=x.k_native[:, :, :top].clone(),
        k_scales=x.k_scales[:, :, :top].clone(),
    )
    decode = decoder(inputs.decode_case, selected, output_dir / "decode", splits=2)
    q, dest, tiled = decode.native_inputs
    config = case["S_kv"], top, case["D_qk"], decode.layout["kv_tokens_per_tile"], 8
    grid = (case["B"] * top // config[-1],)
    output = torch.empty((case["B"], case["H_q"], 1, case["D_v"]), device=q.device, dtype=torch.bfloat16)
    apply = decorate(decode) if decorate is not None else decode.launch_into
    current = {}

    def launch():
        if project is not None:
            project(select.tiled_scales)
        _, indices = select()
        current["indices"] = indices
        gather_latent[grid](x.k_native, x.k_scales, indices, dest, tiled, *config)
        apply(q, dest, tiled, output)
        return output

    launch.dtype = "fp8_index_mxfp4_mla"
    launch.layout = dict(index_tokens=case["S_kv"], selected_tokens=top, decode_splits=decode.layout["splits"])
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.025)
    launch.verify_selection = lambda: selection_check(inputs, current["indices"])
    launch.decode_inputs = q, dest, tiled, output
    return launch


def build(case, inputs, output_dir):
    return build_native_pipeline(case, inputs, output_dir)
