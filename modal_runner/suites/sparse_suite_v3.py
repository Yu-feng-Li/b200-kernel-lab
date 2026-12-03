"""Co-batch standalone MLA and integrated sparse decode validation."""

from copy import copy
from functools import partial

from lab.errors import Unavailable
from integration.decode_layer import build_layer, project_inputs
from kernels.attention.indexer import build_topk
from kernels.attention.legacy.mla_decode_v4 import build as standalone_v4, build_variant as mla_v4
from kernels.attention.mla_decode import build as standalone_v5, build_variant as mla_v5
from modal_runner.suites.sparse_pipeline import build_native_pipeline, library_pipeline
from modal_runner.suites.sparse_suite import comparison


def native(operation, decoder):
    builder = {"sparse_decode": build_native_pipeline, "decode_layer": build_layer}[operation]
    return partial(builder, indexer=build_topk, decoder=decoder)


def with_splits(count):
    def decode(case, inputs, output_dir, *, splits):
        return mla_v5(case, inputs, output_dir, splits=count)

    return decode


def standalone_split(case, inputs, output_dir, *, splits):
    if case["B"] != 64 or case["S_kv"] < 2048:
        raise Unavailable("用于 B64 长 KV 的调度对照")
    return mla_v5(case, inputs, output_dir, splits=splits)


def projected_layer_v5(case, inputs, output_dir):
    import torch

    x = copy(inputs)
    x.latent = copy(inputs.latent)
    query = x.latent.q_native
    # One broadcast copy in the existing projection writes both native Q panels.
    query_storage = torch.empty((query.shape[0], 2, *query.shape[1:]), device=query.device, dtype=query.dtype)
    query_storage.view(torch.uint8).copy_(query.view(torch.uint8).unsqueeze(1))
    x.latent.q_native = query_storage[:, 0]

    def decoder(case, inputs, output_dir, *, splits):
        return mla_v5(case, inputs, output_dir, splits=4, query_storage=query_storage)

    launch = build_layer(
        case, x, output_dir, indexer=build_topk, decoder=decoder,
        projector=partial(project_inputs, latent_query_copies=query_storage),
    )
    launch.layout.update(decode_splits=4, query_update="projection")
    return launch


def build(case, inputs, output_dir):
    operation = case["operation"]
    if operation == "attention":
        return standalone_v5(case, inputs, output_dir)
    if operation == "sparse_decode":
        return native(operation, with_splits(4))(case, inputs, output_dir)
    if operation == "decode_layer":
        return projected_layer_v5(case, inputs, output_dir)
    raise Unavailable("适用于 A3 与稀疏 Decode 链路")


def integrated_comparisons(operation, name):
    return (
        (f"{name} · Indexer v3 + MLA v4", comparison(operation, native(operation, mla_v4))),
        (f"{name} · MLA v5 split 1", comparison(operation, native(operation, with_splits(1)))),
        (f"{name} · MLA v5 split 2", comparison(operation, native(operation, mla_v5))),
    )


build.comparisons = (
    ("mla_decode_v4", comparison("attention", standalone_v4)),
    ("B64 standalone MLA v5 split 2", comparison("attention", partial(standalone_split, splits=2))),
    ("B64 standalone MLA v5 split 4", comparison("attention", partial(standalone_split, splits=4))),
    *integrated_comparisons("sparse_decode", "Sparse"),
    *integrated_comparisons("decode_layer", "Layer"),
    ("Layer · MLA v5 split 4 separate Q copy", comparison("decode_layer", native("decode_layer", with_splits(4)))),
    ("Sparse · FlashInfer FP8 + Top-K + FA4 BF16", comparison("sparse_decode", library_pipeline)),
    ("Layer · shared Indexer v3 + FA4 BF16", comparison(
        "decode_layer", partial(build_layer, library_pipeline=library_pipeline, indexer=build_topk),
    )),
)
