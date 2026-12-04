import torch

from lab.errors import Unavailable


def torch_attention(case, x, output_dir):
    groups = case["H_q"] // case["H_kv"]
    k = x.k.repeat_interleave(groups, dim=1)
    if case["operation"] == "index_scores":

        def index_scores():
            scores = (x.q @ k.transpose(-2, -1)).float()
            return (scores.relu_() * x.weights).sum(dim=1)

        return index_scores
    v = x.v.repeat_interleave(groups, dim=1)
    return lambda: torch.nn.functional.scaled_dot_product_attention(
        x.q, k, v, is_causal=case["causal"]
    )


def fa4(case, x, output_dir):
    if case["operation"] != "attention":
        raise Unavailable("FA4 BF16 对照用于吸收态 MLA")
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError as exc:
        raise Unavailable(f"FA4 依赖导入失败：{exc}") from exc
    dtype = torch.bfloat16
    q, k, v = (t.transpose(1, 2).to(dtype).contiguous() for t in (x.q, x.k, x.v))
    causal = case["causal"]
    if case.get("kv_layout") == "shared_latent":
        # Absorbed MLA has a single latent dot product qv @ v.T.
        args, kwargs = (None, None, v), dict(qv=q, softmax_scale=q.shape[-1] ** -0.5)
    else:
        args, kwargs = (q, k, v), {}

    def launch():
        return flash_attn_func(*args, causal=causal, **kwargs)[0].transpose(1, 2)

    try:
        launch()
    except (AssertionError, NotImplementedError, ValueError) as exc:
        reason = str(exc) or f"{type(exc).__name__} in FA4 CuTe-DSL"
        raise Unavailable(f"FA4 D={case['D_qk']}, Dv={case['D_v']}: {reason}") from exc
    return launch


def flashinfer_indexer_fp8(case, x, output_dir):
    if not case["id"].startswith("A4_"):
        raise Unavailable("FlashInfer Paged MQA Scorer 对照用于 A4")
    from flashinfer import compute_paged_mqa_logits_schedule, fp8_paged_mqa_logits
    from flashinfer.attn_scores import padded_seq_len

    b, heads, _, d = x.q_native.shape
    sk, page = case["S_kv"], 64
    q = x.q_native.transpose(1, 2).contiguous()
    # A4's decoded MXFP4 values are exactly representable as E4M3.
    if case["kv_dtype"] == "fp8":
        k = x.k_native.view(torch.uint8).reshape(-1, page * d)
        scales = x.k_scales.reshape(-1, page)
    else:
        k = x.k.to(torch.float8_e4m3fn).view(torch.uint8).view(-1, page * d)
        scales = torch.ones((k.shape[0], page), device=q.device, dtype=torch.float32)
    kv = torch.cat((k, scales.view(torch.uint8)), dim=-1).view(-1, page, 1, d + 4)
    weights = x.weights.reshape(b, heads).float()
    block_table = torch.arange(k.shape[0], device=q.device, dtype=torch.int32).view(b, -1)
    lengths = torch.full((b,), sk, device=q.device, dtype=torch.int32)
    schedule = compute_paged_mqa_logits_schedule(lengths)
    out = torch.empty((b, padded_seq_len(sk)), device=q.device, dtype=torch.float32)

    def launch():
        fp8_paged_mqa_logits(q, kv, weights, block_table, lengths, sk, schedule_meta=schedule, out=out)
        return out[:, None, :sk]

    launch.paged_cache = kv
    return launch


def paged_topk(cache, logical_indices, physical_indices):
    from flashinfer import top_k_page_table_transform

    batch, _, length, _ = cache.shape
    page_table = torch.arange(batch * length // 64, device=cache.device, dtype=torch.int32).view(batch, -1)
    lengths = torch.full((batch,), length, device=cache.device, dtype=torch.int32)
    top = logical_indices.shape[-1]

    def select(scores):
        top_k_page_table_transform(
            scores.reshape(batch, length), page_table, lengths, top, deterministic=True,
            dsa_graph_safe=True, page_size=64, out=physical_indices.view(batch, top),
            out_raw_indices=logical_indices.view(batch, top),
        )

    return select


def flashinfer_fp8_latent(case, x, output_dir, *, physical_indices=None):
    if case.get("kv_layout") != "shared_latent" or case["kv_dtype"] != "fp8":
        raise Unavailable("FlashInfer FP8 MLA requires a shared E4M3 latent cache")
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    batch, length, dim = case["B"], case["S_kv"], case["D_qk"]
    q = x.q_native.transpose(1, 2)
    cache = x.k_native.view(-1, 1, 64, dim)
    workspace = torch.zeros(128 << 20, device=q.device, dtype=torch.uint8)
    indices = physical_indices
    if indices is None:
        indices = torch.arange(batch * length, device=q.device, dtype=torch.int32).view(batch, 1, length)
    cache_length = x.k_native.shape[2]
    lengths = torch.full((batch,), length, device=q.device, dtype=torch.int32)
    physical_lengths = torch.full_like(lengths, cache_length)
    output = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)

    def launch():
        trtllm_batch_decode_with_kv_cache_mla(
            q, cache, workspace, 256, 512, 0, indices, physical_lengths, cache_length, sparse_mla_top_k=length,
            sparse_mla_top_k_lens=lengths, out=output, bmm1_scale=dim**-0.5,
            bmm2_scale=1.0, backend="trtllm-gen",
        )
        return output.transpose(1, 2)

    try:
        launch()
    except (ValueError, RuntimeError, NotImplementedError, AssertionError) as exc:
        raise Unavailable(f"TRTLLM-GEN FP8 no-RoPE sparse MLA: {exc}") from exc
    launch.validation = dict(atol=0.02, rtol=0.04, relative_l2=0.02)
    return launch


BASELINES = [
    ("FlashInfer FP8 latent MLA", "开源", "fp8", flashinfer_fp8_latent),
    ("PyTorch attention / Indexer", "开源接口", "bf16", torch_attention),
    ("FlashAttention-4 BF16", "开源", "bf16", fa4),
    ("FlashInfer Paged MQA FP8", "开源", "fp8", flashinfer_indexer_fp8),
]
