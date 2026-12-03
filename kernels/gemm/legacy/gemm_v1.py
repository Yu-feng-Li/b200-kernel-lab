import torch
from kernels.gemm.compile import compile_gemm


def build(case, inputs, output_dir):
    return compile_gemm(case, inputs, output_dir)


def build_online_pad(case, inputs, output_dir):
    """Measure expansion of a fresh packed activation with prepacked weights."""
    from dataclasses import replace

    k = case["K"]
    compact = inputs.compact_k(k)
    a = torch.empty_like(inputs.a)
    sa = torch.empty_like(inputs.sa)
    padded = replace(inputs, a=a, sa=sa)
    gemm = build(case, padded, output_dir)
    valid_bytes = k // 2
    valid_atoms = compact.sa.shape[1]
    scale_one = 0x38 if inputs.dtype == "nvfp4" else 127

    def bind(compact, a, sa, gemm):
        def launch():
            a[:, :valid_bytes].copy_(compact.a)
            a[:, valid_bytes:].zero_()
            sa[:, :valid_atoms].copy_(compact.sa)
            if sa.shape[1] > valid_atoms:
                sa[:, valid_atoms:].fill_(scale_one)
            return gemm()

        return launch

    def with_inputs(other):
        padded = replace(other, a=torch.empty_like(other.a), sa=torch.empty_like(other.sa))
        return bind(other.compact_k(k), padded.a, padded.sa, gemm.with_inputs(padded))

    launch = bind(compact, a, sa, gemm)
    launch.with_inputs = with_inputs
    launch.layout = dict(gemm.layout, input_policy="online_activation_pad")
    return launch
