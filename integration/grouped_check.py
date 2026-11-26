"""Benchmark the registered Grouped FP4 operation after validating CUDA Graph replay."""

from integration.custom_ops import bind_grouped
from integration.test_custom_ops import verify_grouped
from kernels.gemm.gemm_v4 import build as build_gemm
from lab import save_json


def build(case, inputs, output_dir):
    grouped = build_gemm(case, inputs, output_dir)
    apply = bind_grouped(grouped, inputs.out)
    diagnostics = verify_grouped(grouped, apply)
    save_json(output_dir / "graph_validation.json", diagnostics)

    def launch():
        apply(inputs.out)
        return inputs.out

    launch.layout = dict(grouped.layout, graph_validation=diagnostics)
    return launch


build.compact_inputs = True
