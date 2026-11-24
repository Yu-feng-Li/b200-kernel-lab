"""Attention and Indexer tensors on the requested precision boundaries."""

from types import SimpleNamespace
import torch

from kernels.common.inputs import mxfp4


def prepare(case):
    b, hq, hk, sq, sk, d, dv = (
        case[key] for key in ("B", "H_q", "H_kv", "S_q", "S_kv", "D_qk", "D_v")
    )
    gen = torch.Generator(device="cuda").manual_seed(41)

    def tensor(shape, dtype):
        rows = shape[0] * shape[1] * shape[2]
        if dtype == "mxfp4":
            packed, scales, value = mxfp4(rows, shape[-1], gen)
            return value.reshape(shape), packed.reshape(*shape[:-1], -1), scales.reshape(*shape[:-1], -1)
        native = torch.randn(shape, device="cuda", generator=gen).to(torch.float8_e4m3fn)
        return native.bfloat16(), native, None

    q, q_native, q_scales = tensor((b, hq, sq, d), case["q_dtype"])
    k, k_native, k_scales = tensor((b, hk, sk, d), case["kv_dtype"])
    v = v_native = v_scales = None
    if case["operation"] == "attention":
        if case.get("kv_layout") == "shared_latent":
            if dv != d:
                raise ValueError("Shared latent K/V requires equal QK and V head dimensions")
            v, v_native, v_scales = k, k_native, k_scales
        elif case.get("v_scale_axis") == "token":
            # PV reduces over tokens, so MXFP4 V groups span tokens per output channel.
            v, v_native, v_scales = tensor((b, hk, dv, sk), case["kv_dtype"])
            v = v.transpose(-1, -2).contiguous()
        else:
            v, v_native, v_scales = tensor((b, hk, sk, dv), case["kv_dtype"])
    weights = None
    if v is None:
        weights = (
            torch.randn((b, hq, sq, 1), device="cuda", generator=gen) * (d * hq) ** -0.5
        ).bfloat16()
    return SimpleNamespace(
        q=q, k=k, v=v, weights=weights,
        q_native=q_native, q_scales=q_scales, k_native=k_native, k_scales=k_scales,
        v_native=v_native, v_scales=v_scales,
    )


def reference(case, x):
    """FP32 oracle, chunking Q to bound intermediate memory."""
    groups = case["H_q"] // case["H_kv"]
    k = x.k.float().repeat_interleave(groups, dim=1)
    v = x.v.float().repeat_interleave(groups, dim=1) if x.v is not None else None
    if v is None:
        scores = x.q.float() @ k.transpose(-2, -1)
        return (scores.relu() * x.weights.float()).sum(dim=1)
    out = torch.empty((*x.q.shape[:-1], case["D_v"]), device="cuda", dtype=torch.float32)
    columns = torch.arange(case["S_kv"], device="cuda")
    for start in range(0, case["S_q"], 64):
        stop = min(start + 64, case["S_q"])
        logits = (x.q[:, :, start:stop].float() @ k.transpose(-2, -1)) * case[
            "D_qk"
        ] ** -0.5
        if case["causal"]:
            rows = torch.arange(start, stop, device="cuda")
            logits.masked_fill_(columns[None, :] > rows[:, None], -torch.inf)
        out[:, :, start:stop] = logits.softmax(dim=-1) @ v
    return out
