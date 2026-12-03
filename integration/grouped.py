"""Validate and benchmark the PyTorch grouped FP4 custom operator."""
from functools import partial

from integration.custom_ops import bind_grouped
from integration.grouped_check import build as build_v1
from integration.test_custom_ops import verify_grouped
from kernels.gemm.grouped import build as native_grouped
from lab import save_json


def build(case, inputs, output_dir, **options):
    native = native_grouped(case, inputs, output_dir, **options)

    def bind(direct, dest):
        apply = bind_grouped(direct, dest)

        def launch():
            apply(dest)
            return dest

        return launch, apply

    launch, apply = bind(native, inputs.out)
    diagnostics = verify_grouped(native, apply)
    save_json(output_dir / "graph_validation.json", diagnostics)
    launch.layout = dict(native.layout, graph_validation=diagnostics)

    def with_inputs(other):
        rebound, _ = bind(native.with_inputs(other), other.out)
        return rebound

    launch.with_inputs = with_inputs
    return launch


build.compact_inputs = True
build.comparisons = (
    ("Grouped v1 custom_op", build_v1),
    ("Native 128x256 static LPT", partial(build, tile_n=256, clc=False)),
    ("Native 128x256 CLC input order", partial(build, tile_n=256, lpt=False)),
    ("Native 128x192 CLC input order", partial(build, lpt=False)),
)
