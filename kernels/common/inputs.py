"""Generate packed MXFP4 with independent, exactly decoded reference tensors."""

from dataclasses import dataclass, replace

import torch


def mxfp4(rows, k, generator, storage=None):
    return packed_fp4(rows, k, generator, storage, "mxfp4")


def packed_fp4(rows, k, generator, storage, dtype):
    storage = storage or k
    payload = torch.randint(
        0,
        256,
        (rows, storage // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    payload[:, k // 2 :] = 0
    vector = 16 if dtype == "nvfp4" else 32
    bounds = (0x20, 0x39) if dtype == "nvfp4" else (123, 127)
    scales = torch.randint(
        *bounds,
        (rows, storage // vector),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).reshape(rows, storage)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    decoded = levels[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    real_scales = (
        scales.view(torch.float8_e4m3fn).float()
        if dtype == "nvfp4"
        else torch.exp2(scales.float() - 127)
    )
    decoded *= real_scales.repeat_interleave(vector, dim=1)
    return payload, scales, decoded.bfloat16()


def tiled_scales(raw, one=127):
    rows, cols = raw.shape
    padded = torch.nn.functional.pad(raw, (0, (-cols) % 4, 0, (-rows) % 128), value=one)
    return (
        padded.reshape(-1, 4, 32, padded.shape[1] // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
    )


@dataclass
class GemmInputs:
    a: torch.Tensor
    b: torch.Tensor
    sa: torch.Tensor
    sb: torch.Tensor
    a_bf16: torch.Tensor
    b_bf16: torch.Tensor
    out: torch.Tensor
    native_out: torch.Tensor
    k_storage: int
    m_storage: int
    dtype: str

    @property
    def scale_vector(self):
        return 16 if self.dtype == "nvfp4" else 32

    def padded_k(self, physical_k):
        if physical_k == self.k_storage:
            return self
        delta = physical_k - self.k_storage
        scale_block = self.scale_vector * 4
        atoms = (physical_k + scale_block - 1) // scale_block - self.sa.shape[1]
        assert delta > 0 and atoms >= 0
        pad = torch.nn.functional.pad
        one = 0x38 if self.dtype == "nvfp4" else 127
        return replace(
            self,
            a=pad(self.a, (0, delta // 2)),
            b=pad(self.b, (0, delta // 2)),
            sa=pad(self.sa, (0, 0, 0, 0, 0, 0, 0, atoms), value=one),
            sb=pad(self.sb, (0, 0, 0, 0, 0, 0, 0, atoms), value=one),
            a_bf16=pad(self.a_bf16, (0, delta)),
            b_bf16=pad(self.b_bf16, (0, delta)),
            k_storage=physical_k,
        )

    def compact_k(self, logical_k):
        if logical_k == self.k_storage:
            return self
        atoms = (logical_k + self.scale_vector * 4 - 1) // (self.scale_vector * 4)
        return replace(
            self,
            a=self.a[:, : logical_k // 2].contiguous(),
            b=self.b[:, : logical_k // 2].contiguous(),
            sa=self.sa[:, :atoms].contiguous(),
            sb=self.sb[:, :atoms].contiguous(),
            k_storage=logical_k,
        )


def gemm_inputs(case, compact=False, seed=41):
    m, n, k = (case[key] for key in ("M", "N", "K"))
    padded_k = (k + 255) // 256 * 256
    gen = torch.Generator(device="cuda").manual_seed(seed)
    m_storage = (m + 31) // 32 * 32
    dtype = case["dtype"]
    a, sa, af = packed_fp4(m_storage, k, gen, k, dtype)
    a[m:] = 0
    b, sb, bf = packed_fp4(n, k, gen, k, dtype)
    scale_one = 0x38 if dtype == "nvfp4" else 127
    out = torch.empty((m_storage, n), device="cuda", dtype=torch.bfloat16)
    inputs = GemmInputs(
        a,
        b,
        tiled_scales(sa, scale_one),
        tiled_scales(sb, scale_one),
        af[:m],
        bf,
        out[:m],
        out,
        k,
        m_storage,
        dtype,
    )
    return inputs if compact else inputs.padded_k(padded_k)


@dataclass
class GroupedInputs:
    experts: tuple
    out: torch.Tensor
    m_storage: int
    k_storage: int
    dtype: str


def grouped_inputs(case):
    if case["M"] != sum(case["M_list"]) or min(case["M_list"]) < 1:
        raise ValueError("Grouped GEMM requires positive expert sizes whose sum equals M")
    experts = tuple(
        gemm_inputs(dict(case, M=m), compact=True, seed=41 + index)
        for index, m in enumerate(case["M_list"])
    )
    out = torch.empty((case["M"], case["N"]), device=experts[0].a.device, dtype=torch.bfloat16)
    return GroupedInputs(
        experts, out, sum(expert.m_storage for expert in experts), case["K"], case["dtype"],
    )
