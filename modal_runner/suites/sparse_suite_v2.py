"""Matched regression for Indexer v3 and the complete sparse decode path."""

from functools import partial

from integration.decode_layer import build_layer
from kernels.attention.legacy.indexer_v2 import build as indexer_v2
from kernels.attention.indexer import build as indexer_v3, build_topk
from kernels.attention.legacy.mla_decode_v4 import build_variant as mla_v4
from modal_runner.suites.sparse_pipeline import build_native_pipeline, library_pipeline
from modal_runner.suites.sparse_suite import comparison


def build(case, inputs, output_dir):
    builder = {
        "index_scores": indexer_v3,
        "sparse_decode": partial(build_native_pipeline, indexer=build_topk),
        "decode_layer": partial(build_layer, indexer=build_topk),
    }[case["operation"]]
    return builder(case, inputs, output_dir)


build.comparisons = (
    ("indexer_v2", comparison("index_scores", indexer_v2)),
    ("Indexer v2 + MLA v3", comparison("sparse_decode", build_native_pipeline)),
    ("Indexer v3 + MLA v4", comparison("sparse_decode", partial(build_native_pipeline, indexer=build_topk, decoder=mla_v4))),
    ("FlashInfer FP8 + Top-K + FA4 BF16", comparison("sparse_decode", library_pipeline)),
    ("Layer · Indexer v2 + MLA v3", comparison("decode_layer", build_layer)),
    ("Layer · Indexer v3 + MLA v4", comparison("decode_layer", partial(build_layer, indexer=build_topk, decoder=mla_v4))),
    ("Layer · shared Indexer v3 + FA4 BF16", comparison("decode_layer", partial(build_layer, library_pipeline=library_pipeline, indexer=build_topk))),
)
