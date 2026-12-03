"""Dispatch causal MXFP4 prefill by head dimension."""

from kernels.attention.prefill_d128 import build as build_d128
from kernels.attention.prefill_d512 import build as build_d512


def build(case, inputs, output_dir):
    return {128: build_d128, 512: build_d512}[case["D_qk"]](case, inputs, output_dir)
