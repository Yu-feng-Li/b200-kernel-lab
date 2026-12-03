"""One sparse decode forward pass, including projections and a KV cache update."""

from functools import partial

import torch
from torch.nn.functional import linear

from integration.custom_ops import bind_mla
from integration.test_custom_ops import verify_layer_graph, verify_mla
from kernels.attention.legacy.indexer_v2 import build_topk
from kernels.attention.inputs import MXFP4_LEVELS, prepare, quantize_mxfp4, reference
from kernels.attention.legacy.mla_decode_v3 import build_variant
from integration.sparse_pipeline import build_native_pipeline
from lab import save_json


def prepare_layer(case):
    x = prepare(dict(case, operation="sparse_decode"))
    hidden = case["hidden"]
    generator = torch.Generator(device="cuda").manual_seed(43)

    def normal(*shape):
        return torch.randn(shape, device="cuda", generator=generator)

    query_features = case["H_q"] * case["D_qk"] + case["index_heads"] * case["index_dim"]
    kv_features = case["D_qk"] + case["index_dim"]
    context_features = case["H_q"] * case["D_v"]
    x.hidden = normal(case["B"], hidden).bfloat16()
    x.w_query = (normal(query_features, hidden) * hidden ** -0.5).bfloat16()
    x.w_kv = (normal(kv_features, hidden) * hidden ** -0.5).bfloat16()
    x.w_out = (normal(hidden, context_features) * context_features ** -0.5).bfloat16()
    x.levels = torch.tensor(MXFP4_LEVELS, device="cuda", dtype=torch.float32)
    return x


def project_inputs(x, index_scales=None, *, latent_query_copies=None):
    queries = linear(x.hidden, x.w_query)
    cache_rows = linear(x.hidden, x.w_kv)
    query_offset = kv_offset = 0
    for target in (x.latent, x.index):
        heads, dim = target.q.shape[1], target.q.shape[-1]
        query_end, kv_end = query_offset + heads * dim, kv_offset + dim
        q = queries[:, query_offset:query_end].reshape_as(target.q).to(torch.float8_e4m3fn)
        if latent_query_copies is not None and target is x.latent:
            latent_query_copies.view(torch.uint8).copy_(q.view(torch.uint8).unsqueeze(1))
        else:
            target.q_native.copy_(q)
        target.q.copy_(q)
        values, payload, exponents = quantize_mxfp4(cache_rows[:, kv_offset:kv_end].float(), x.levels)
        target.k[:, 0, -1].copy_(values)
        target.k_native[:, 0, -1].copy_(payload)
        target.k_scales[:, 0, -1].copy_(exponents)
        query_offset, kv_offset = query_end, kv_end

    if index_scales is not None:
        # The last context row is row 127 of its final 128-row index scale tile.
        tail = index_scales.view(x.hidden.shape[0], -1, 512)[:, -1, -4:]
        tail.copy_(x.index.k_scales[:, 0, -1])


def reference_layer(case, x):
    project_inputs(x)
    value = reference(dict(case, operation="sparse_decode"), x)
    return linear(value.flatten(1), x.w_out.float())


def build_layer(case, x, output_dir, *, library_pipeline=None, indexer=build_topk, decoder=build_variant,
                projector=project_inputs):
    project = partial(projector, x)
    diagnostics = {}
    if library_pipeline is not None:
        attention = library_pipeline(case, x, output_dir, project=project, indexer=indexer)
    else:
        def decorate(decode):
            apply = bind_mla(decode)
            diagnostics["mla_custom_op"] = verify_mla(decode, apply)
            return apply

        attention = build_native_pipeline(case, x, output_dir, decorate=decorate, project=project,
                                          indexer=indexer, decoder=decoder)

    def launch():
        return linear(attention().flatten(1), x.w_out)

    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics["layer"] = verify_layer_graph(launch)
    save_json(output_dir / "graph_validation.json", diagnostics)
    launch.verify_selection = attention.verify_selection
    launch.validation = dict(atol=0.03, rtol=0.045, relative_l2=0.03)
    launch.dtype = attention.dtype
    launch.layout = dict(hidden=case["hidden"], context=case["S_kv"], graph_validation=diagnostics)
    return launch
