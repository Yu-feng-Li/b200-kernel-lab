"""Benchmark the Indexer, its sparse pipeline, and the projected decode layer in one app."""

from functools import partial

from lab.errors import Unavailable
from integration.decode_layer import build_layer
from kernels.attention.legacy.indexer_v1 import build as build_indexer_v1
from kernels.attention.legacy.indexer_v2 import build as build_indexer_v2
from modal_runner.suites.sparse_pipeline import build as build_sparse, library_pipeline


def build(case, inputs, output_dir):
    builder = {
        "index_scores": build_indexer_v2,
        "sparse_decode": build_sparse,
        "decode_layer": build_layer,
    }[case["operation"]]
    return builder(case, inputs, output_dir)


def comparison(operation, builder):
    def selected(case, inputs, output_dir):
        if case["operation"] != operation:
            raise Unavailable(f"适用于 {operation}")
        return builder(case, inputs, output_dir)

    return selected


build.comparisons = (
    ("indexer_v1", comparison("index_scores", build_indexer_v1)),
    ("FlashInfer FP8 + Top-K + FA4 BF16", comparison("sparse_decode", library_pipeline)),
    ("Layer · shared Indexer + FA4 BF16", comparison("decode_layer", partial(build_layer, library_pipeline=library_pipeline))),
)
