"""Unified SM100 dense FP4 GEMM entry point (supports both NVFP4 and MXFP4).

Dispatches logical shapes via `lab.gemm_policy`:
- NVFP4: decode (M <= 128) uses Swap-AB + narrow non-persistent CTAs + PDL;
  prefill/wide-N/peak (M > 128) uses 2-CTA 256x256 with overlapping TMEM ACC.
- MXFP4: dispatches tuned 2-CTA / Split-K configurations with compact K tails.
"""
from lab.errors import Unavailable
from lab.gemm_policy import dense_mxfp4_policy, dense_nvfp4_policy
from kernels.gemm.compile import compile_gemm
from kernels.gemm.split_k import build_split_k


def build(case, inputs, output_dir):
    if "M_list" in case:
        raise Unavailable("Dense GEMM expects one matrix per operand")
    if case["dtype"] == "nvfp4":
        policy = dense_nvfp4_policy(case["M"], case["N"], case["K"])
    elif case["dtype"] == "mxfp4":
        policy = dense_mxfp4_policy(case)
        inputs = inputs.compact_k(case["K"])
    else:
        raise Unavailable(f"Unsupported dense GEMM format {case['dtype']}")
    if "splits" in policy:
        return build_split_k(case, inputs, output_dir, policy["splits"], policy["tile"])
    return compile_gemm(case, inputs, output_dir, **policy)


build.compact_inputs = True
