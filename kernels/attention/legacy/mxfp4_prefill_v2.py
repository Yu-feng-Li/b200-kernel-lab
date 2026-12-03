"""A1 MXFP4 prefill with streamed probability quantization."""

from kernels.attention.legacy.mxfp4_prefill import build as build_prefill


def build(case, inputs, output_dir):
    return build_prefill(case, inputs, output_dir, streamed=True)


build.comparisons = (("mxfp4_prefill · v1", build_prefill),)
