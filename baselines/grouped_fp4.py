"""Native grouped FP4 backends. Pack inputs and construct plans before capture."""
import ctypes as ct
from itertools import accumulate
import weakref

from lab.errors import Unavailable


def cutlass_grouped(case, inputs, output_dir):
    import torch

    try:
        lib = ct.CDLL("/opt/lab/libgrouped.so")
    except OSError as exc:
        raise Unavailable(str(exc)) from exc
    p, i = ct.c_void_p, ct.c_int
    lib.grouped_create.argtypes = [i, i, ct.POINTER(i), i, i, ct.POINTER(p), p, p]
    lib.grouped_create.restype = p
    lib.grouped_error.restype = ct.c_char_p
    lib.grouped_run.argtypes = [p, p]
    lib.grouped_run.restype = ct.c_char_p
    lib.grouped_destroy.argtypes = [p]
    lib.grouped_destroy.restype = None

    rows = case["M_list"]
    addresses = [t.data_ptr() for e in inputs.experts for t in (e.a, e.b, e.sa, e.sb)]
    plan = lib.grouped_create(
        case["dtype"] == "nvfp4", len(rows), (i * len(rows))(*rows), case["N"], case["K"],
        (p * len(addresses))(*addresses), inputs.out.data_ptr(), torch.cuda.current_stream().cuda_stream,
    )
    if not plan:
        raise Unavailable(lib.grouped_error().decode())

    def launch():
        error = lib.grouped_run(plan, torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(error.decode())
        return inputs.out

    weakref.finalize(launch, lib.grouped_destroy, plan)
    launch.layout = dict(backend="cutlass_kGrouped", tile=[128, 128, 256], cluster=[1, 1],
                         expert_rows=rows, m_storage=inputs.m_storage, input_policy="pointer_array",
                         expert_storage=[x.m_storage for x in inputs.experts])
    return launch


def flashinfer_grouped(case, inputs, output_dir):
    import torch
    try:
        from flashinfer.grouped_mm import grouped_mm_fp4
    except (ImportError, OSError) as exc:
        raise Unavailable(str(exc)) from exc

    rows, k = case["M_list"], case["K"]
    nv = case["dtype"] == "nvfp4"
    block = 16 if nv else 32
    scale_type = torch.float8_e4m3fn if nv else torch.uint8
    if k % (4 * block) or case["N"] % 128:
        raise Unavailable("Grouped FP4 expects complete 128x4 weight scale tiles")
    columns = k // block
    # Maintain independent 128x4 activation scale tiles at expert boundaries.
    storage = [((m + 127) // 128) * 128 for m in rows]
    starts = list(accumulate(storage, initial=0))
    sa = torch.cat([e.sa for e in inputs.experts]).view(-1, columns).view(scale_type)
    sb = torch.stack([e.sb for e in inputs.experts]).view(len(rows), -1, columns).view(scale_type)
    a = torch.cat([torch.nn.functional.pad(e.a, (0, 0, 0, size - e.m_storage))
                   for e, size in zip(inputs.experts, storage)])
    b = torch.stack([e.b for e in inputs.experts])
    offsets = torch.tensor(starts, device=a.device, dtype=torch.int32)
    padded = starts[-1] != case["M"]
    dst = inputs.out
    if padded:
        dst = inputs.out.new_empty((starts[-1], case["N"]))
        gather = torch.tensor([base + j for base, m in zip(starts, rows) for j in range(m)],
                              device=a.device, dtype=torch.int64)

    def launch():
        grouped_mm_fp4(a, b, sa, sb, offsets, out=dst, out_dtype=torch.bfloat16,
                       block_size=block, backend="cudnn", tactic=-1)
        if padded:
            torch.index_select(dst, 0, gather, out=inputs.out)
        return inputs.out

    launch.layout = dict(backend="flashinfer_cudnn", tactic=-1, expert_rows=rows,
                         m_storage=a.shape[0], expert_storage=storage, input_policy="prepacked",
                         output_compaction="index_select" if padded else "none")
    return launch
