"""Torch dispatch for a compiled CuTe MLA plan and its owned workspace."""

from itertools import count
from weakref import WeakValueDictionary

import torch


_next_plan = count()
_plans = WeakValueDictionary()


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


@torch.library.custom_op("b200_lab::mla_fp8_out", mutates_args=("out",), device_types="cuda")
def mla_fp8_out(query: torch.Tensor, latent: torch.Tensor, out: torch.Tensor, plan: int) -> None:
    _plans[plan](query, latent, out)


@mla_fp8_out.register_fake
def _fake_mla_fp8_out(query, latent, out, plan):
    torch._check(query.ndim == latent.ndim == out.ndim == 4)
    torch._check(query.dtype == latent.dtype == torch.float8_e4m3fn)
    torch._check(query.shape == out.shape)
    torch._check(out.dtype == torch.bfloat16)


@torch.library.custom_op("b200_lab::mla_fp8_indexed_out", mutates_args=("out",), device_types="cuda")
def mla_fp8_indexed_out(query: torch.Tensor, latent: torch.Tensor, indices: torch.Tensor, out: torch.Tensor, plan: int) -> None:
    _plans[plan](query, latent, indices, out)


@mla_fp8_indexed_out.register_fake
def _fake_indexed(query, latent, indices, out, plan):
    torch._check(query.ndim == 5 and query.shape[1] == 2)
    _fake_mla_fp8_out(query[:, 0], latent, out, plan)
    torch._check(indices.dtype == torch.int32)
    torch._check(indices.ndim == 3)
    torch._check(indices.shape[0] == query.shape[0])


def bind_mla_fp8(decode, *, indexed=False):
    plan = next(_next_plan)
    apply = decode.launch_into
    _plans[plan] = apply

    op = mla_fp8_indexed_out if indexed else mla_fp8_out

    def launch(*args):
        op(*args, plan)

    launch.compiled = apply
    launch.plan = plan
    return launch
