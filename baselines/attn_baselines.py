"""Library baselines with explicit precision and operation boundaries."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


from baselines.common import Unavailable
from baselines.triton_indexer import build as triton_indexer


def sdpa(case, x, output_dir, backend=SDPBackend.CUDNN_ATTENTION):
    if case["operation"] != "attention":
        raise Unavailable("Indexer 输出按头加权汇总的 QK 分数")

    def launch():
        with sdpa_kernel(backend):
            return torch.nn.functional.scaled_dot_product_attention(
                x.q, x.k, x.v, is_causal=case["causal"], enable_gqa=True
            )

    try:
        launch()
    except RuntimeError as exc:
        if (
            "No available kernel" in str(exc)
            or "No viable backend" in str(exc)
            or "cuDNN Frontend error" in str(exc)
        ):
            raise Unavailable(str(exc)) from exc
        raise
    return launch


def sdpa_efficient(case, x, output_dir):
    if not case["id"].startswith("A2_"):
        raise Unavailable("D512 BF16 对照仅用于 A2")
    return sdpa(case, x, output_dir, backend=SDPBackend.EFFICIENT_ATTENTION)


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


def flashinfer(case, x, output_dir):
    if case["operation"] != "attention" or case["D_qk"] != 128:
        raise Unavailable("该适配器测试 128 维 GQA attention")
    try:
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper
    except ImportError as exc:
        raise Unavailable(f"FlashInfer 可选依赖：{exc}") from exc
    q, k, v = (t.transpose(1, 2).contiguous() for t in (x.q, x.k, x.v))
    b, sq, heads, d = q.shape
    sk, kv_heads = k.shape[1:3]
    workspace = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    wrapper = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="fa2")
    indptr = torch.arange(b + 1, device="cuda", dtype=torch.int32)
    wrapper.plan(
        indptr * sq,
        indptr * sk,
        heads,
        kv_heads,
        d,
        v.shape[-1],
        causal=case["causal"],
        q_data_type=q.dtype,
        kv_data_type=k.dtype,
    )
    tensors = (q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1))
    out = torch.empty_like(tensors[0])

    def launch():
        wrapper.run(*tensors, out=out)
        return out.view(b, sq, heads, d).transpose(1, 2)

    return launch


def flashinfer_fp8_prefill(case, x, output_dir):
    if not case["id"].startswith(("A1_", "A2_")):
        raise Unavailable("FP8 Ragged FMHA 对照用于 A1/A2")
    from flashinfer.prefill import trtllm_ragged_attention_deepseek

    b, hq, sq, d = x.q.shape
    sk = x.k.shape[2]
    # A1's decoded MXFP4 inputs are exactly representable in E4M3.
    q, k, v = (t.transpose(1, 2).flatten(0, 1).to(torch.float8_e4m3fn) for t in (x.q, x.k, x.v))
    q, k, v = (t.contiguous() for t in (q, k, v))
    offsets = torch.arange(b + 1, device=q.device, dtype=torch.int32)
    qo, ko = offsets * sq, offsets * sk
    lengths = torch.full((b,), sk, device=q.device, dtype=torch.int32)
    workspace = torch.zeros(128 * 1024**2, device=q.device, dtype=torch.uint8)
    out = torch.empty_like(q, dtype=torch.bfloat16)

    def launch():
        trtllm_ragged_attention_deepseek(
            q, k, v, workspace, lengths, sq, sk, d**-0.5, 1.0, 1.0,
            b, -1, qo, ko, False, case["causal"], False, out=out, backend="trtllm-gen",
        )
        return out.view(b, sq, hq, d).transpose(1, 2)

    # Native FP8 also rounds the probabilities used by the PV MMA.
    launch.validation = dict(atol=0.08, rtol=0.03, relative_l2=0.03)
    if case["id"].startswith("A2_"):
        try:
            launch()
        except (AssertionError, ValueError, RuntimeError, NotImplementedError) as exc:
            raise Unavailable(f"FlashInfer TRTLLM-GEN FP8 D512: {exc}") from exc
    return launch


def pack_cake_pages(x, start, stop, page_size):
    # Each page is data rows first, then scale rows. MXFP4's group-32
    # scale is exactly representable in E4M3 for this input distribution.
    codes = x.k_native[:, 0, start:stop, :224]
    rope = x.k[:, 0, start:stop, 448:].contiguous().view(torch.uint8)
    ue8m0 = x.k_scales[:, 0, start:stop, :14]
    scale = torch.exp2(ue8m0.float() - 127).to(torch.float8_e4m3fn)
    scale = scale.view(torch.uint8).repeat_interleave(2, dim=-1)
    data = torch.cat((codes, rope), dim=-1).reshape(-1, page_size * 352)
    footer = torch.nn.functional.pad(scale, (0, 4)).reshape(-1, page_size * 32)
    return torch.cat((data, footer), dim=-1).view(-1, 1, page_size, 384)


def flashinfer_cake_nvfp4(case, x, output_dir):
    if case.get("kv_layout") != "shared_latent":
        raise Unavailable("NVFP4 Cake MLA 需要共享 latent K/V 的 A3 场景")
    from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4
    from flashinfer.mla.cake_dsv4 import get_cake_dsv4_workspace_bytes

    b, hq, sq, d = x.q.shape
    sk = x.k.shape[2]
    # Bind separate page pools for the 128 SWA rows and the remaining candidates.
    swa_size, page_size = 128, 64
    extra_size = sk - swa_size
    assert sq == 1 and d == 512 and extra_size > 0 and extra_size % page_size == 0
    q = x.q[:, :, 0].contiguous()
    out = torch.empty_like(q)
    swa = pack_cake_pages(x, 0, swa_size, page_size)
    extra = pack_cake_pages(x, swa_size, sk, page_size)
    swa_idx = torch.arange(b * swa_size, device=q.device, dtype=torch.int32).view(b, swa_size)
    extra_idx = torch.arange(b * extra_size, device=q.device, dtype=torch.int32).view(b, extra_size)
    size = get_cake_dsv4_workspace_bytes(
        b, hq, swa_size, q.dtype, kv_cache_format="nvfp4", extra_topk=extra_size,
    )
    workspace = torch.zeros(size, device=q.device, dtype=torch.uint8)
    scale = torch.tensor([d**-0.5], device=q.device, dtype=torch.float32)
    unit = torch.ones_like(scale)

    def launch():
        trtllm_batch_decode_sparse_mla_dsv4(
            q, swa, workspace, sparse_indices=swa_idx, compressed_kv_cache=extra,
            extra_sparse_indices=extra_idx, out=out, bmm1_scale=scale, bmm2_scale=unit,
            backend="cake", kv_cache_format="nvfp4", enable_pdl=False,
        )
        return out.unsqueeze(2)

    # SM100 Cake quantizes the BF16 NoPE query to group-16 NVFP4 internally.
    launch.validation = dict(atol=0.09, rtol=0.03, relative_l2=0.11)
    if case.get("sweep"):
        try:
            launch()
        except (AssertionError, ValueError, NotImplementedError) as exc:
            raise Unavailable(f"Cake {sk} candidates: {exc}") from exc
    return launch


def sageattention(case, x, output_dir):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        raise Unavailable("所用上游 SageAttention3 接口要求 SM120/SM121，B200 为 SM100")
    if (
        case["operation"] != "attention"
        or case["D_qk"] != 128
        or case["H_q"] != case["H_kv"]
    ):
        raise Unavailable("该适配器需要 128 维且 Q/KV 头数相同")
    try:
        from sageattn3 import sageattn3_blackwell
    except ImportError as exc:
        raise Unavailable(f"SageAttention3 可选依赖：{exc}") from exc
    return lambda: sageattn3_blackwell(x.q, x.k, x.v, is_causal=case["causal"])


def fa4(case, x, output_dir, *, fp8=False):
    if case["operation"] != "attention" or (fp8 and not case["id"].startswith("A1_")):
        raise Unavailable("FA4 FP8 对照用于 A1，FA4 BF16 对照用于 A1–A3")
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError as exc:
        raise Unavailable(f"FA4 依赖导入失败：{exc}") from exc
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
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
    if fp8:
        launch.validation = dict(atol=0.08, rtol=0.03, relative_l2=0.03)
    return launch


def fa4_fp8(case, x, output_dir):
    return fa4(case, x, output_dir, fp8=True)


def fa4_value_panels(case, x, output_dir):
    """D512 QK with sliced V. Each panel reproduces the original softmax."""
    if not case["id"].startswith("A2_"):
        raise Unavailable("FA4 V 分片对照仅用于 A2")
    from flash_attn.cute import flash_attn_func

    q, k, v = (t.transpose(1, 2).contiguous() for t in (x.q, x.k, x.v))
    reasons = []
    for width in (256, 128, 64):
        panels = tuple(panel.contiguous() for panel in v.split(width, dim=-1))

        def launch(panels=panels):
            return torch.cat([
                flash_attn_func(q, k, panel, causal=case["causal"])[0] for panel in panels
            ], dim=-1).transpose(1, 2)

        try:
            # Only probe one panel; all panels have identical descriptors.
            flash_attn_func(q, k, panels[0], causal=case["causal"])
        except (AssertionError, NotImplementedError, ValueError, RuntimeError) as exc:
            reasons.append(f"Dv={width}: {type(exc).__name__} {str(exc)[:240]}")
            continue
        launch.layout = dict(head_dim_qk=case["D_qk"], pv_channels=width, qk_repeats=len(panels))
        return launch
    raise Unavailable(" / ".join(reasons))


def fa4_mxfp4(case, x, output_dir):
    if not case["id"].startswith("A1_"):
        raise Unavailable("FA4 低精度对照用于 A1")
    raise Unavailable(
        "FA4 4.0.0b40 的 CuTe 接口支持 tensorwise FP8 和 MXFP8，"
        "未公开 FP4 路径。Meta LP-FA4 的 MXFP8 接口要求非因果 MHA。"
    )


def cudnn_fp8(case, x, output_dir):
    if not case["id"].startswith(("A1_", "A2_")):
        raise Unavailable("cuDNN FP8 SDPA 对照用于 A1/A2")
    try:
        import cudnn
    except ImportError as exc:
        raise Unavailable(f"cuDNN Frontend: {exc}") from exc

    q, k, v = (
        t.transpose(1, 2).to(torch.float8_e4m3fn).contiguous().transpose(1, 2)
        for t in (x.q, x.k, x.v)
    )
    out = torch.empty_like(q, dtype=torch.bfloat16)
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    values = dict(q=q, k=k, v=v)
    pack = {}
    args = {}
    for name, t in values.items():
        args[name] = graph.tensor_like(t)
        pack[args[name]] = t
    for name, value in (
        ("descale_q", 1), ("descale_k", 1), ("descale_v", 1),
        ("scale_s", 256), ("descale_s", 1 / 256), ("scale_o", 1),
    ):
        desc = graph.tensor(
            name=name, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT,
        )
        args[name] = desc
        pack[desc] = torch.full((1,), value, device=q.device, dtype=torch.float32)
    o, _, _, _ = graph.sdpa_fp8(
        **args, attn_scale=q.shape[-1] ** -0.5, generate_stats=False, use_causal_mask=True,
    )
    o.set_output(True).set_dim(out.shape).set_stride(out.stride()).set_data_type(cudnn.data_type.BFLOAT16)
    pack[o] = out
    try:
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A])
        graph.check_support()
        graph.build_plans()
    except RuntimeError as exc:
        raise Unavailable(f"cuDNN FP8 GQA 计划构建失败：{exc}") from exc
    workspace = torch.empty(max(graph.get_workspace_size(), 1), device=q.device, dtype=torch.uint8)

    def launch():
        graph.execute(pack, workspace)
        return out

    launch.validation = dict(atol=0.08, rtol=0.03, relative_l2=0.03)
    return launch


def flex_attention(case, x, output_dir):
    if not case["id"].startswith("A2_"):
        raise Unavailable("编译版 FlexAttention 对照用于 A2 D=512 因果 Prefill")
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention as flex

    def causal(batch, head, q, k):
        return q >= k

    mask = torch.compile(create_block_mask, dynamic=False)(
        causal, None, None, case["S_q"], case["S_kv"], device=x.q.device
    )
    compiled = torch.compile(flex, dynamic=False, fullgraph=True)

    def launch():
        return compiled(
            x.q, x.k, x.v, block_mask=mask,
            kernel_options=dict(BLOCK_M=32, BLOCK_N=32, num_stages=2),
        )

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

    return launch


def flashinfer_indexer_fp4(case, x, output_dir):
    if not case["id"].startswith("A4_"):
        raise Unavailable("FlashInfer MXFP4 Paged MQA Scorer 对照用于 A4")
    raise Unavailable(
        f"FlashInfer 0.7.5.post1 的 fp4_paged_mqa_logits 需要 64 个 MXFP4 Q 头，"
        f"A4 有 {case['H_q']} 个 FP8 Q 头"
    )


BASELINES = [
    ("PyTorch attention / Indexer", "开源接口", "bf16", torch_attention),
    ("PyTorch SDPA · cuDNN", "闭源库", "bf16", sdpa),
    ("FlashInfer", "开源", "bf16", flashinfer),
    ("FlashInfer TRTLLM-GEN FP8", "开源", "fp8", flashinfer_fp8_prefill),
    ("FlashAttention-4 BF16", "开源", "bf16", fa4),
    ("FlashAttention-4 BF16 · V 分片", "开源", "bf16", fa4_value_panels),
    ("PyTorch SDPA · Efficient", "开源", "bf16", sdpa_efficient),
    ("FlashAttention-4 FP8", "开源", "fp8", fa4_fp8),
    ("FlashAttention-4 MXFP4", "开源", "mxfp4", fa4_mxfp4),
    ("cuDNN FP8 SDPA", "闭源库", "fp8", cudnn_fp8),
    ("PyTorch FlexAttention · Triton", "开源", "bf16", flex_attention),
    ("FlashInfer Cake NVFP4 KV", "开源", "bf16q_nvfp4kv", flashinfer_cake_nvfp4),
    ("FlashInfer Paged MQA FP8", "开源", "fp8", flashinfer_indexer_fp8),
    ("FlashInfer Paged MQA MXFP4", "开源", "mxfp4", flashinfer_indexer_fp4),
    ("Triton Indexer FP8 Q × MXFP4 K", "开源", "fp8q_mxfp4k", triton_indexer),
    ("SageAttention3", "开源", "内部 FP4 量化", sageattention),
]
