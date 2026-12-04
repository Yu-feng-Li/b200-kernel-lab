"""Attention and Indexer tensors on the requested precision boundaries."""

from types import SimpleNamespace
import torch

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

    if case["q_dtype"] != "fp8" or case["kv_dtype"] != "fp8":
        raise ValueError("Expected FP8 query and KV inputs")
    b, hq, hk, sq, sk, d, dv = (
        case[key] for key in ("B", "H_q", "H_kv", "S_q", "S_kv", "D_qk", "D_v")
    )
    gen = torch.Generator(device="cuda").manual_seed(case.get("seed", 41))

    distribution = case.get("distribution", "packed")

    def tensor(shape, role):
        if distribution != "packed":
            dense = distributed_values(shape, gen, distribution, role, -1)
            native = dense.to(torch.float8_e4m3fn)
            return native.bfloat16(), native, None
        # Draw finite native codes spanning both signs and four exponent bins.
        code = torch.randint(0, 64, shape, device="cuda", generator=gen, dtype=torch.uint8)
        native = ((code & 31) + 0x28 | (code >> 5) << 7).view(torch.float8_e4m3fn)
        return native.bfloat16(), native, None

    q, q_native, q_scales = tensor((b, hq, sq, d), "q")
    k, k_native, k_scales = tensor((b, hk, sk, d), "k")
    if case["operation"] == "index_scores" and case["kv_dtype"] == "fp8":
        shape = (b, hk, sk, d)
        if distribution == "packed":
            # Vary the dequantization scale independently of the stored E4M3 codes.
            k_scales = torch.rand(shape[:-1], device=q.device, generator=gen) + 0.5
        else:
            dense = distributed_values(shape, gen, distribution, "k", -1)
            k_scales = dense.abs().amax(-1).clamp_min(1e-12) / 448
            k_native = (dense / k_scales.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
        k = k_native.float() * k_scales.unsqueeze(-1)
    v = v_native = v_scales = None
    if case["operation"] == "attention":
        if case.get("kv_layout") == "shared_latent":
            if dv != d:
                raise ValueError("Shared latent K/V requires equal QK and V head dimensions")
            v, v_native, v_scales = k, k_native, k_scales
        else:
            raise ValueError("Expected shared FP8 latent cache")
    weights = None
    if v is None:
        weights = (
            torch.randn((b, hq, sq, 1), device="cuda", generator=gen) * (d * hq) ** -0.5
        )
    return SimpleNamespace(
        q=q, k=k, v=v, weights=weights,
        q_native=q_native, q_scales=q_scales, k_native=k_native, k_scales=k_scales,
        v_native=v_native, v_scales=v_scales,
    )


def reference(case, x):
    """FP32 oracle, chunking Q to bound intermediate memory."""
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
    raise ValueError(f"Unsupported FP8 attention operation: {case['operation']}")
