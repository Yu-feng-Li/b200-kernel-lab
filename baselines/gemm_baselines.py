"""Triton native MXFP4 baseline and PyTorch CUDA GEMM baseline."""

import ctypes as ct
import weakref

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from lab.errors import Unavailable


@triton.jit
def scaled(
    a,
    b,
    c,
    sa,
    sb,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row, col = tl.program_id(0), tl.program_id(1)
    acc = tl.full((128, BN), 0, tl.float32)
    for tile in tl.range(tl.cdiv(K, BK), num_stages=2):
        x = a.load([row * 128, tile * (BK // 2)])
        w = b.load([col * BN, tile * (BK // 2)])
        xs = sa.load([0, row, tile * (BK // 128), 0, 0])
        ws = sb.load([0, col * (BN // 128), tile * (BK // 128), 0, 0])
        xs = (
            xs.reshape(1, BK // 128, 32, 4, 4)
            .trans(0, 3, 2, 1, 4)
            .reshape(128, BK // 32)
        )
        ws = (
            ws.reshape(BN // 128, BK // 128, 32, 4, 4)
            .trans(0, 3, 2, 1, 4)
            .reshape(BN, BK // 32)
        )
        acc = tl.dot_scaled(x, xs, "e2m1", w.T, ws, "e2m1", acc)
    c.store([row * 128, col * BN], acc.to(tl.bfloat16))


def triton_mxfp4(case, x, output_dir):
    bk = 256
    desc = TensorDescriptor.from_tensor
    a, b = (desc(t, [128, bk // 2]) for t in (x.a, x.b))
    c = desc(x.out, [128, 128])

    def scale_desc(t):
        rows, cols = t.shape[:2]
        return desc(t.reshape(1, rows, cols, 2, 256), [1, 1, 2, 2, 256])

    sa, sb = scale_desc(x.sa), scale_desc(x.sb)
    grid = (triton.cdiv(case["M"], 128), triton.cdiv(case["N"], 128))

    def launch():
        scaled[grid](a, b, c, sa, sb, x.k_storage, 128, bk)
        return x.out

    return launch


def torch_bf16(case, x, output_dir):
    import torch

    def launch():
        return torch.mm(x.a_bf16[:, : case["K"]], x.b_bf16[:, : case["K"]].T, out=x.out)

    return launch


def cublaslt(case, x, output_dir, bits=16, limit=1):
    import torch

    lib = ct.CDLL("/opt/lab/libcublaslt_lab.so")
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
    lib.lt_create.argtypes = [
        integer,
        integer,
        integer,
        integer,
        integer,
        ptr,
        ptr,
        size,
        integer,
    ]
    lib.lt_count.argtypes = [ptr]
    lib.lt_select.argtypes = [ptr, integer, ct.POINTER(size), ct.POINTER(integer)]
    lib.lt_create.restype = ptr
    lib.lt_error.restype = ct.c_char_p
    lib.lt_bind.argtypes = [integer, ptr, ptr]
    lib.lt_bind.restype = ptr
    lib.lt_unbind.argtypes = [ptr]
    lib.lt_unbind.restype = None
    lib.lt_run.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, size, ptr]
    lib.lt_destroy.argtypes = [ptr]
    lib.lt_destroy.restype = None
    workspace = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")

    def operands(x):
        if bits == 4:
            a, b, sa, sb = x.a, x.b, x.sa, x.sb
        elif bits == 8:
            # The decoded E2M1 values are exactly representable as E4M3 with scale 1.
            a = x.a_bf16.to(torch.float8_e4m3fn)
            b = x.b_bf16.to(torch.float8_e4m3fn)
            sa, sb = torch.full_like(x.sa, 127), torch.full_like(x.sb, 127)
        else:
            a, b, sa, sb = x.a_bf16, x.b_bf16, None, None
        return a, b, sa, sb

    first = operands(x)
    _, _, sa, sb = first
    plan = lib.lt_create(
        case["M"],
        case["N"],
        x.k_storage if bits < 16 else case["K"],
        x.k_storage,
        bits,
        sa.data_ptr() if sa is not None else None,
        sb.data_ptr() if sb is not None else None,
        workspace.numel(), limit,
    )
    if plan is None:
        raise Unavailable(lib.lt_error().decode())

    class PlanOwner:
        pass

    owner = PlanOwner()
    weakref.finalize(owner, lib.lt_destroy, plan)

    def bind(x, tensors, desc):
        a, b, sa, sb = tensors

        def launch():
            _ = owner, sa, sb  # Retain scale storage for the descriptor lifetime.
            status = lib.lt_run(
                plan, desc,
                a.data_ptr(),
                b.data_ptr(),
                x.out.data_ptr(),
                workspace.data_ptr(),
                workspace.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
            if status == 15:
                raise Unavailable("cuBLASLt 报告 CUBLAS_STATUS_NOT_SUPPORTED")
            if status:
                raise RuntimeError(f"cuBLASLt 状态码 {status}")
            return x.out

        if desc:
            weakref.finalize(launch, lib.lt_unbind, desc)
        return launch

    def with_inputs(other):
        tensors = operands(other)
        sa, sb = tensors[2:]
        desc = lib.lt_bind(bits, sa.data_ptr(), sb.data_ptr()) if sa is not None else None
        if sa is not None and not desc:
            raise Unavailable(lib.lt_error().decode())
        return bind(other, tensors, desc)

    launch = bind(x, first, None)
    launch.with_inputs = with_inputs
    launch.layout = dict(logical_shape=[case[k] for k in ("M", "N", "K")],
                         physical_shape=[x.m_storage, case["N"], x.k_storage],
                         backend="cuBLASLt", scheduler="library", epilogue="BF16")

    def select(rank):
        required, algo = size(), integer()
        status = lib.lt_select(plan, rank - 1, ct.byref(required), ct.byref(algo))
        if status:
            raise Unavailable(f"heuristic #{rank}: cuBLASLt status {status}")
        launch.layout.update(heuristic_rank=rank, algo_id=algo.value, workspace_bytes=required.value)
        return dict(rank=rank, algo_id=algo.value, workspace_bytes=required.value)

    launch.select = select
    launch.layout.update(requested=limit, returned=lib.lt_count(plan), workspace_limit=workspace.numel(),
                         k_storage=x.k_storage)
    if limit == 1:
        select(1)
    return launch


def cublaslt_nvfp4(case, x, output_dir):
    return cublaslt(case, x, output_dir, bits=4)


def cublaslt_mxfp8(case, x, output_dir):
    return cublaslt(case, x, output_dir, bits=8)


def cutlass_mxfp4(case, x, output_dir, config=0):
    import torch

    lib = ct.CDLL("/opt/lab/libcutlass_mxfp4.so")
    ptr = ct.c_void_p
    lib.cutlass_mx_create.argtypes = [ct.c_int] * 4 + [ptr] * 6
    lib.cutlass_mx_create.restype = ptr
    lib.cutlass_mx_error.restype = ct.c_char_p
    lib.cutlass_mx_run.argtypes = [ptr, ptr]
    lib.cutlass_mx_destroy.argtypes = [ptr]
    lib.cutlass_mx_destroy.restype = None

    def stream():
        return torch.cuda.current_stream().cuda_stream

    # Use the same prepacked tensors as v1 and use logical M in the descriptor.
    operands = x.a, x.b, x.sa, x.sb, x.out
    plan = lib.cutlass_mx_create(
        case["M"],
        case["N"],
        x.k_storage,
        config,
        *(tensor.data_ptr() for tensor in operands),
        stream(),
    )
    if not plan:
        raise Unavailable(lib.cutlass_mx_error().decode())

    def launch():
        status = lib.cutlass_mx_run(plan, stream())
        if status:
            raise RuntimeError(lib.cutlass_mx_error().decode())
        return x.out

    weakref.finalize(launch, lib.cutlass_mx_destroy, plan)
    tiles = ((128, 128, 256), (256, 256, 256), (256, 192, 256), (256, 128, 256), (256, 256, 256))
    tile = tiles[config]
    launch.layout = dict(
        m_storage=case["M"],
        k_storage=x.k_storage,
        input_policy="prepacked" if x.k_storage != case["K"] else "compact",
        tile=list(tile),
        cluster=[1, 1] if config == 0 else [2, 2] if config == 1 else [2, 1],
        cutlass_schedule="2SM MXF4 persistent, C void" if config >= 2 else "auto",
    )
    return launch


def cutlass_mxfp4_prefill(case, x, output_dir):
    return cutlass_mxfp4(case, x, output_dir, config=1)


def cutlass_candidate(config, label):
    from functools import partial

    return ("CUTLASS C++ MXFP4 · " + label, "开源", "mxfp4", partial(cutlass_mxfp4, config=config))


CUTLASS_G5_CANDIDATES = [
    cutlass_candidate(2, "256×192×256 / 2×1"),
    cutlass_candidate(3, "256×128×256 / 2×1"),
    cutlass_candidate(4, "256×256×256 / 2×1"),
]


def grouped_loop(case, inputs, output_dir, build):
    from dataclasses import replace

    launches = []
    start = 0
    for index, (size, expert) in enumerate(zip(case["M_list"], inputs.experts)):
        out = inputs.out[start:start + size]
        launches.append(build(dict(case, M=size), replace(expert, out=out), output_dir / str(index)))
        start += size

    def launch():
        for gemm in launches:
            gemm()
        return inputs.out

    launch.layout = dict(experts=len(launches), kernel_launches=len(launches))
    return launch


def grouped_loop_mxfp4(case, inputs, output_dir):
    return grouped_loop(case, inputs, output_dir, cutlass_mxfp4)


def grouped_loop_nvfp4(case, inputs, output_dir):
    return grouped_loop(case, inputs, output_dir, cublaslt_nvfp4)


BASELINES = [
    ("CUTLASS C++ MXFP4 · 1 CTA", "开源", "mxfp4", cutlass_mxfp4),
    ("Triton MXFP4", "开源", "mxfp4", triton_mxfp4),
    ("cuBLASLt MXFP8", "闭源库", "mxfp8", cublaslt_mxfp8),
    ("cuBLASLt BF16", "闭源库", "bf16", cublaslt),
    ("PyTorch CUDA GEMM", "闭源库", "bf16", torch_bf16),
]


def baselines_for(case):
    if "M_list" in case:
        from baselines.grouped_fp4 import cutlass_grouped, flashinfer_grouped
        dtype = case["dtype"]
        loop = (("cuBLASLt NVFP4 · expert loop", "闭源库", dtype, grouped_loop_nvfp4)
                if dtype == "nvfp4" else ("CUTLASS MXFP4 · expert loop", "开源", dtype, grouped_loop_mxfp4))
        return [
            (f"CUTLASS Grouped {dtype.upper()}", "开源", dtype, cutlass_grouped),
            (f"FlashInfer Grouped {dtype.upper()} · cuDNN", "闭源库", dtype, flashinfer_grouped),
            loop,
        ]
    if case["dtype"] == "nvfp4":
        return [("cuBLASLt NVFP4", "闭源库", "nvfp4", cublaslt_nvfp4)]
    if case["M"] >= 1024:
        g5 = CUTLASS_G5_CANDIDATES if case["id"].startswith("G5_") else []
        return [
            ("CUTLASS C++ MXFP4 · 2 CTA", "开源", "mxfp4", cutlass_mxfp4_prefill),
            *g5,
            *BASELINES,
        ]
    return BASELINES
