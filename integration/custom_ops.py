"""Torch dispatch for a compiled CuTe MLA plan and its owned workspace."""

from itertools import count
from weakref import WeakValueDictionary

import torch


_next_plan = count()
_plans = WeakValueDictionary()


@torch.library.custom_op("b200_lab::mla_decode_out", mutates_args=("out",), device_types="cuda")
def mla_decode_out(query: torch.Tensor, latent: torch.Tensor, scale: torch.Tensor,
                   out: torch.Tensor, plan: int) -> None:
    _plans[plan](query, latent, scale, out)


@mla_decode_out.register_fake
def _fake_mla_decode_out(query, latent, scale, out, plan):
    torch._check(query.ndim == out.ndim == 4)
    torch._check(out.shape == query.shape)
    torch._check(query.dtype == torch.float8_e4m3fn)
    torch._check(out.dtype == torch.bfloat16)
    torch._check(latent.dtype == scale.dtype == torch.uint8)


@torch.library.custom_op("b200_lab::grouped_fp4_out", mutates_args=("out",), device_types="cuda")
def grouped_fp4_out(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor,
                    out: torch.Tensor, plan: int) -> None:
    _plans[plan](a, b, scale_a, scale_b, out)


@grouped_fp4_out.register_fake
def _fake_grouped_fp4_out(a, b, scale_a, scale_b, out, plan):
    torch._check(a.ndim == b.ndim == scale_a.ndim == scale_b.ndim == out.ndim == 2)
    torch._check(a.shape[1] == b.shape[1])
    torch._check(scale_a.shape[0] == a.shape[0] and scale_b.shape[0] == b.shape[0])
    torch._check(a.dtype == b.dtype == scale_a.dtype == scale_b.dtype == torch.uint8)
    torch._check(out.dtype == torch.bfloat16)


def bind_grouped(grouped, output):
    plan = next(_next_plan)
    apply = grouped.launch_into
    _plans[plan] = apply
    inputs = grouped.native_inputs

    def launch(out):
        if out.shape != output.shape or out.device != output.device or out.dtype != output.dtype or not out.is_contiguous():
            raise ValueError("Grouped GEMM custom op needs contiguous BF16 output for the compiled expert plan")
        grouped_fp4_out(*inputs, out, plan)

    launch.plan = plan
    launch.compiled = apply
    return launch


def bind_mla(decode):
    """Keep the workspace and descriptors alive for this serial decode stream."""
    plan = next(_next_plan)
    apply = decode.launch_into
    _plans[plan] = apply
    expected = tuple((x.shape, x.stride(), x.dtype, x.device) for x in decode.native_inputs)

    def launch(query, latent, scale, out):
        if tuple((x.shape, x.stride(), x.dtype, x.device) for x in (query, latent, scale)) != expected:
            raise ValueError("MLA custom op received inputs that do not match the compiled plan")
        if out.shape != query.shape or out.device != query.device or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError("MLA custom op needs contiguous BF16 output on the input device")
        mla_decode_out(query, latent, scale, out, plan)

    # Keep a strong reference only as long as the bound launch exists.
    launch.plan = plan
    launch.compiled = apply
    return launch
