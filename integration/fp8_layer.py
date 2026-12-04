"""CUDA-Graph-capturable E4M3 sparse MLA decode layer.

Chains BF16 hidden projections, fused FP8 KV cache update, 4K E4M3 Indexer,
paged Top-512 selection, gather-free indexed MLA decode (via torch.library.custom_op),
and BF16 output projection against a matched FlashInfer FP8 library stack.
"""

from types import SimpleNamespace

import torch
from torch.nn.functional import linear

from integration.custom_ops import bind_mla_fp8, mla_fp8_out, mla_fp8_indexed_out
from integration.selection import gather_fp8_rows, selection_check
from integration.test_custom_ops import verify_dispatch, verify_layer_graph
from kernels.attention.cache_update import pack_queries, project_fp8_cache
from kernels.attention.indexer_fp8 import build as native_index
from kernels.attention.mla_fp8 import build as native_decode, build_variant


def build_layer(case, inputs, output_dir, *, indexer=native_index, decoder=native_decode, paged_selector, official=False, indexed=False, splits=4):
    latent, index = inputs.latent, inputs.index
    rank, width = case["D_qk"], case["index_dim"]
    batch, heads, top = case["B"], case["H_q"], case["top_k"]
    scores = indexer(inputs.index_case, index, output_dir / "indexer")
    cache = getattr(scores, "paged_cache", None)
    if cache is None:
        payload = index.k_native.view(torch.uint8).view(-1, 64 * width)
        scales = index.k_scales.reshape(-1, 64).view(torch.uint8)
        cache = torch.cat((payload, scales), dim=1)
    indices = torch.zeros((batch, 1, top), device=index.q.device, dtype=torch.int32)
    physical = torch.arange(batch, device=index.q.device, dtype=torch.int32)[:, None, None] * case["S_kv"]
    physical = (physical + torch.arange(top, device=index.q.device, dtype=torch.int32)).contiguous()
    select = paged_selector(latent.k_native, indices, physical)
    if official:
        mla = decoder(inputs.decode_case, latent, output_dir / "decode", physical_indices=physical)
    elif indexed:
        query_storage = torch.empty((batch, 2, heads, 1, rank), dtype=latent.q_native.dtype, device=index.q.device)
        mla = build_variant(inputs.decode_case, latent, output_dir / "decode", tokens=64, kv_stages=3,
                            p_stages=1, splits=splits, value_panel=256, physical_indices=physical, query_storage=query_storage)
        native_inputs = query_storage, latent.k_native, physical
    else:
        gathered = torch.empty((batch, 1, top, rank), device=index.q.device, dtype=torch.uint8)
        selected = SimpleNamespace(q_native=latent.q_native, k_native=gathered.view(torch.float8_e4m3fn))
        native_inputs = selected.q_native, selected.k_native
        mla = decoder(inputs.decode_case, selected, output_dir / "decode")
    context = torch.empty((batch, heads, 1, rank), device=index.q.device, dtype=torch.bfloat16)
    custom = None if official else bind_mla_fp8(mla, indexed=indexed)

    def launch():
        queries = linear(inputs.hidden, inputs.w_query)
        pack_queries(queries, query_storage if indexed and not official else latent.q_native,
                     index.q_native, 2 if indexed and not official else 1)
        project_fp8_cache(inputs.hidden, inputs.w_kv, latent, index, cache)
        select(scores())
        if official:
            result = mla()
        else:
            if not indexed:
                gather_fp8_rows(indices, latent.k_native, gathered)
            custom(*native_inputs, context)
            result = context
        return linear(result.flatten(1), inputs.w_out)

    launch.layout = {"hidden": case["hidden"], "top_k": top, "cuda_graph": verify_layer_graph(launch, inputs.hidden)}
    if custom is not None:
        expected = torch.empty_like(context)
        mla.launch_into(*native_inputs, expected)
        launch.layout["custom_op"] = verify_dispatch(
            mla_fp8_indexed_out if indexed else mla_fp8_out, native_inputs, custom.plan, expected, lambda out: custom(*native_inputs, out),
        )
    launch.verify_selection = lambda: selection_check(inputs, indices.long())
    launch.dtype = "fp8_index_fp8_mla"
    launch.validation = dict(atol=0.03, rtol=0.045, relative_l2=0.03)
    return launch
