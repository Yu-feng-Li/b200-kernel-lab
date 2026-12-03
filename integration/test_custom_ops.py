"""Checks that run on the same B200 as the integration benchmark."""

import torch

from integration.custom_ops import grouped_fp4_out, mla_decode_out
from kernels.common.graphs import capture_sequence


def verify_dispatch(op, native_inputs, plan, expected, apply):
    from torch._subclasses.fake_tensor import FakeTensorMode

    out = torch.empty_like(expected)
    with FakeTensorMode() as mode:
        fake = tuple(mode.from_tensor(t) for t in (*native_inputs, out))
        assert op(*fake, plan) is None

    apply(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    graph = capture_sequence(torch, (lambda: apply(out),))
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    return dict(fake_tensor="passed", direct_match="bitwise", cuda_graph="passed", replays=2)


def verify_mla(decode, launch):
    inputs = decode.native_inputs
    expected = torch.empty_like(inputs[0], dtype=torch.bfloat16)
    decode.launch_into(*inputs, expected)
    return verify_dispatch(mla_decode_out, inputs, launch.plan, expected, lambda out: launch(*inputs, out))


def verify_grouped(grouped, launch):
    return verify_dispatch(grouped_fp4_out, grouped.native_inputs, launch.plan, grouped().clone(), launch)


def verify_layer_graph(launch):
    expected = launch().clone()
    output = None

    def run():
        nonlocal output
        output = launch()

    graph = capture_sequence(torch, (run,))
    for _ in range(2):
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, atol=1e-5, rtol=0)
    return dict(cuda_graph="passed", replays=2, max_abs_error=float((output - expected).abs().max()))
