"""Shape-dispatched dense NVFP4 GEMM on SM100."""
from lab.errors import Unavailable
from lab.gemm_policy import dense_nvfp4_policy
from kernels.gemm.compile import compile_gemm
from kernels.gemm.legacy.gemm_v6 import build as build_v6


def build(case, inputs, output_dir):
    if case["dtype"] != "nvfp4" or "M_list" in case:
        raise Unavailable("v7 is a dense NVFP4 implementation")
    policy = dense_nvfp4_policy(case["M"], case["N"], case["K"], case["dtype"])
    return compile_gemm(case, inputs, output_dir, **policy)


build.compact_inputs = True
build.comparisons = (("gemm_v6", build_v6),)
