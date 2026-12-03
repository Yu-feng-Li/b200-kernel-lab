"""Sparse pipeline and library comparison for the worker."""
from baselines.attn_baselines import flashinfer_indexer_fp8
from integration.sparse_pipeline import build_native_pipeline, selection_check
from kernels.attention.legacy.indexer_v2 import build_topk


def build(case, inputs, output_dir):
    return build_native_pipeline(case, inputs, output_dir)


def library_pipeline(case, inputs, output_dir, *, project=None, indexer=build_topk):
    from flash_attn.cute import flash_attn_func

    if project is None:
        index = flashinfer_indexer_fp8(inputs.index_case, inputs.index, output_dir / "indexer")
    else:
        index = indexer(inputs.index_case, inputs.index, output_dir / "indexer", case["top_k"])
    x = inputs.latent
    latent = x.k[:, 0]
    q = x.q.transpose(1, 2)
    current = {}

    def launch():
        if project is None:
            indices = index().topk(case["top_k"], dim=-1, sorted=True).indices
        else:
            project(index.tiled_scales)
            _, indices = index()
        current["indices"] = indices
        key = latent.gather(1, indices.squeeze(1).unsqueeze(-1).expand(-1, -1, latent.shape[-1]))
        output, _ = flash_attn_func(None, None, key.unsqueeze(2), qv=q, softmax_scale=q.shape[-1] ** -0.5)
        return output.transpose(1, 2)

    launch.dtype = "fp8_index_bf16_mla"
    launch.verify_selection = lambda: selection_check(inputs, current["indices"])
    return launch


build.comparisons = (("FlashInfer FP8 + Top-K + FA4 BF16", library_pipeline),)
