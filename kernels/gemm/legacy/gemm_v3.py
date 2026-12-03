from kernels.gemm.compile import compile_gemm
from kernels.gemm.split_k import build_split_k


def build_prefill(case, inputs, output_dir, tile_n, cluster):
    # Two accumulator banks and the scale-factor columns share 512 TMEM columns.
    return compile_gemm(
        case, inputs, output_dir, tile=(256, tile_n), cluster=cluster,
        early_acc_release=True,
    )


def build_prefill_256x128(case, inputs, output_dir):
    return build_prefill(case, inputs, output_dir, 128, (2, 1))


def build(case, inputs, output_dir):
    m, n, k = (case[key] for key in ("M", "N", "K"))
    inputs = inputs.compact_k(k)
    if (m, n, k) == (16, 1024, 5120):
        return build_split_k(case, inputs, output_dir, 8, (128, 64))
    if m >= 1024:
        cluster = (2, 2) if n == 4608 else (2, 1)
        return build_prefill(case, inputs, output_dir, 192, cluster)
    launch = compile_gemm(case, inputs, output_dir)
    if k % 256:
        launch.layout.update(
            input_policy="tma_oob",
            scale_k_storage=inputs.sa.shape[1] * inputs.scale_vector * 4,
        )
    return launch


build.compact_inputs = True
