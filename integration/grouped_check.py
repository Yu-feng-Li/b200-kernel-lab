"""Benchmark the registered Grouped FP4 operation after validating CUDA Graph replay."""

from integration.custom_ops import bind_grouped
from integration.test_custom_ops import verify_grouped
from kernels.gemm.legacy.grouped_gemm_v1 import build as build_grouped
from lab import save_json


def build(case, inputs, output_dir):
    tile_n = 128 if case["N"] % 256 else 256
    grouped = build_grouped(case, inputs, output_dir, tile=(128, tile_n, 256))
    apply = bind_grouped(grouped, inputs.out)
    diagnostics = verify_grouped(grouped, apply)
    save_json(output_dir / "graph_validation.json", diagnostics)

    def launch():
        apply(inputs.out)
        return inputs.out

    launch.layout = dict(grouped.layout, graph_validation=diagnostics)
    return launch


build.compact_inputs = True
