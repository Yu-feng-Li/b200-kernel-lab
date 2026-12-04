"""Inputs and FP32 reference for the FP8 decode layer."""
import torch
from torch.nn.functional import linear

from kernels.attention.inputs import prepare, reference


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
    return x


def project_inputs(x):
    queries = linear(x.hidden, x.w_query)
    cache_rows = linear(x.hidden, x.w_kv)
    query_offset = kv_offset = 0
    for target in (x.latent, x.index):
        heads, dim = target.q.shape[1], target.q.shape[-1]
        query_end, kv_end = query_offset + heads * dim, kv_offset + dim
        q = queries[:, query_offset:query_end].reshape_as(target.q).to(torch.float8_e4m3fn)
        target.q_native.copy_(q)
        target.q.copy_(q)
        rows = cache_rows[:, kv_offset:kv_end].float()
        if target.k_scales is not None:
            factor = rows.abs().amax(-1).clamp_min(1e-12) / 448
            codes = (rows / factor[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            target.k_scales[:, 0, -1].copy_(factor)
            values = codes.float() * factor[:, None]
        else:
            codes = rows.to(torch.float8_e4m3fn)
            values = codes
        target.k_native[:, 0, -1].copy_(codes)
        target.k[:, 0, -1].copy_(values)
        query_offset, kv_offset = query_end, kv_end


def reference_layer(case, x):
    project_inputs(x)
    value = reference(dict(case, operation="sparse_decode"), x)
    return linear(value.flatten(1), x.w_out.float())
