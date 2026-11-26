"""Attention and Indexer tensors on the requested precision boundaries."""

from types import SimpleNamespace
import torch

from kernels.common.inputs import mxfp4


MXFP4_LEVELS = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def quantize_mxfp4(values, levels=None):
    blocks = values.unflatten(-1, (-1, 32))
    exponent = torch.ceil(torch.log2((blocks.abs().amax(-1) / 6).clamp_min(2**-126)))
    exponent = exponent.clamp(-126, 127)
    scale = torch.exp2(exponent).unsqueeze(-1)
    magnitude = (blocks / scale).abs().contiguous()
    if levels is None:
        levels = values.new_tensor(MXFP4_LEVELS)
    thresholds = (levels[:-1] + levels[1:]) / 2
    code = torch.bucketize(magnitude, thresholds)
    # Adjacent E2M1 codes alternate even/odd low bits.
    ties = (code < len(thresholds)) & (magnitude == thresholds[code.clamp_max(6)])
    code += (ties & ((code & 1) != 0)).long()
    signed = code.to(torch.uint8) | ((blocks < 0).to(torch.uint8) << 3)
    packed = (signed[..., ::2] | (signed[..., 1::2] << 4)).flatten(-2)
    decoded = levels[code] * torch.where(blocks < 0, -scale, scale)
    return decoded.flatten(-2).bfloat16(), packed, (exponent + 127).to(torch.uint8)


def distributed_values(shape, generator, distribution, role, feature_axis):
    values = torch.randn(shape, dtype=torch.float32, device=generator.device, generator=generator)
    if distribution == "gaussian":
        return values
    if distribution != "outlier":
        raise ValueError(f"Unknown Attention distribution: {distribution}")
    features = torch.arange(shape[feature_axis], device=values.device)
    scale_shape = [1] * values.ndim
    scale_shape[feature_axis] = len(features)
    values *= torch.where(features % 20 == 0, 8.0, 1.0).reshape(scale_shape)
    # Align an early key with a shared query direction on eight channels.
    if role == "q":
        values[..., :8] += 0.75
    elif role == "k":
        values[..., 0, :8] += 8.0
    return values


def prepare(case):
    if case["operation"] == "decode_layer":
        from integration.decode_layer import prepare_layer

        return prepare_layer(case)
    if case["operation"] == "sparse_decode":
        index_case = dict(case, id="A4_pipeline_indexer", H_q=case["index_heads"],
                          D_qk=case["index_dim"], D_v=case["index_dim"],
                          operation="index_scores", score_reduction="weighted_relu")
        latent_case = dict(case, id="A3_pipeline_latent", operation="attention",
                           kv_layout="shared_latent", seed=42)
        index, latent = prepare(index_case), prepare(latent_case)
        selected = int(case["top_k"])
        return SimpleNamespace(index=index, latent=latent, index_case=index_case,
                               decode_case=dict(latent_case, S_kv=selected, sweep="pipeline"))

    b, hq, hk, sq, sk, d, dv = (
        case[key] for key in ("B", "H_q", "H_kv", "S_q", "S_kv", "D_qk", "D_v")
    )
    gen = torch.Generator(device="cuda").manual_seed(case.get("seed", 41))

    distribution = case.get("distribution", "packed")

    def tensor(shape, dtype, role, feature_axis=-1):
        if distribution != "packed":
            dense = distributed_values(shape, gen, distribution, role, feature_axis)
            if dtype == "mxfp4":
                return quantize_mxfp4(dense)
            native = dense.to(torch.float8_e4m3fn)
            return native.bfloat16(), native, None
        rows = shape[0] * shape[1] * shape[2]
        if dtype == "mxfp4":
            packed, scales, value = mxfp4(rows, shape[-1], gen)
            return value.reshape(shape), packed.reshape(*shape[:-1], -1), scales.reshape(*shape[:-1], -1)
        native = torch.randn(shape, device="cuda", generator=gen).to(torch.float8_e4m3fn)
        return native.bfloat16(), native, None

    q, q_native, q_scales = tensor((b, hq, sq, d), case["q_dtype"], "q")
    k, k_native, k_scales = tensor((b, hk, sk, d), case["kv_dtype"], "k")
    v = v_native = v_scales = None
    if case["operation"] == "attention":
        if case.get("kv_layout") == "shared_latent":
            if dv != d:
                raise ValueError("Shared latent K/V requires equal QK and V head dimensions")
            v, v_native, v_scales = k, k_native, k_scales
        elif case.get("v_scale_axis") == "token":
            # PV reduces over tokens, so MXFP4 V groups span tokens per output channel.
            v, v_native, v_scales = tensor((b, hk, dv, sk), case["kv_dtype"], "v", feature_axis=-2)
            v = v.transpose(-1, -2).contiguous()
        else:
            v, v_native, v_scales = tensor((b, hk, sk, dv), case["kv_dtype"], "v")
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
    if case["operation"] == "decode_layer":
        from integration.decode_layer import reference_layer

        return reference_layer(case, x)
    if case["operation"] == "sparse_decode":
        scores = reference(x.index_case, x.index)
        values, indices = scores.topk(case["top_k"], dim=-1, sorted=True)
        x.reference_scores, x.reference_topk_scores = scores, values
        k = x.latent.k[:, 0]
        latent = k.gather(1, indices.squeeze(1).unsqueeze(-1).expand(-1, -1, k.shape[-1])).float()
        q = x.latent.q[:, :, 0].float()
        p = ((q @ latent.transpose(-1, -2)) * case["D_qk"] ** -0.5).softmax(dim=-1)
        return (p @ latent).unsqueeze(2)
    if case.get("kv_layout") == "shared_latent" and case["H_kv"] == case["S_q"] == 1 and not case["causal"]:
        q, latent = x.q[:, :, 0].float(), x.k[:, 0].float()
        logits = (q @ latent.transpose(-1, -2)) * case["D_qk"] ** -0.5
        return (logits.softmax(-1) @ latent).unsqueeze(2)
    if case["operation"] == "index_scores" and case["H_kv"] == case["S_q"] == 1:
        scores = x.q[:, :, 0].float() @ x.k[:, 0].float().transpose(-1, -2)
        weights = x.weights[:, :, 0, 0].float().unsqueeze(-1)
        return (scores.relu() * weights).sum(dim=1, keepdim=True)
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
