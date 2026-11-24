"""Use the logical K in the TMA tensor map and let hardware fill the last tile."""

from kernels.gemm.gemm_v1 import compile_gemm


def build(case, inputs, output_dir):
    compact = inputs.compact_k(case["K"])
    # Large prefill tiles share A across neighboring CTA groups.
    if case["M"] >= 1024:
        launch = compile_gemm(
            case, compact, output_dir, tile=(256, 256), cluster=(2, 2)
        )
    else:
        launch = compile_gemm(case, compact, output_dir)
    if case["K"] % 256:
        launch.layout["input_policy"] = "tma_oob"
        launch.layout["scale_k_storage"] = (
            compact.sa.shape[1] * compact.scale_vector * 4
        )
    return launch


build.compact_inputs = True
