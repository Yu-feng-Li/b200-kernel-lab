"""Matched FP8 single-layer executions on the same projected inputs."""
from functools import partial

from baselines.attn_baselines import flashinfer_fp8_latent, flashinfer_indexer_fp8, paged_topk
from integration.fp8_layer import build_layer
from kernels.attention.indexer_fp8 import build as native_index


def build(case, inputs, output_dir):
    return build_layer(case, inputs, output_dir, paged_selector=paged_topk, indexed=True, splits=8,
                       indexer=partial(native_index, tiles_per_cta=1))


build.comparisons = [
    ("FlashInfer FP8 Indexer + FP8 MLA", partial(build_layer, indexer=flashinfer_indexer_fp8,
                                                decoder=flashinfer_fp8_latent, official=True, paged_selector=paged_topk)),
]
