"""Prepare references and time a single batched benchmark on B200."""

import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import shutil
import random
import re
import traceback
import subprocess

from lab import save_json
from modal_runner.image import app, attention_app, attention_image, gpu, volume


def load_kernel(folder):
    spec = importlib.util.spec_from_file_location(
        "kernel_under_test", folder / "kernel.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def prepare(op, case, reference=True, compact=False):
    if op == "gemm":
        from kernels.common.inputs import gemm_inputs

        x = gemm_inputs(case, compact=compact)
        ref = x.a_bf16.float() @ x.b_bf16.float().T if reference else None
        return x, ref
    from kernels.attention.inputs import (
        prepare as prepare_attention,
        reference as reference_attention,
    )

    x = prepare_attention(case)
    return x, reference_attention(case, x) if reference else None


def verify(output, reference, op, *, atol=None, rtol=0.009, relative_l2=None, metrics=None):
    import torch

    if output.shape != reference.shape:
        raise ValueError(f"输出形状 {output.shape} 与参考 {reference.shape} 不一致")
    reference = reference.float()
    error = (output.float() - reference).abs()
    max_error = float(error.max())
    if atol is None:
        atol = 0.025 if op == "gemm" else 0.01
    limit = atol + reference.abs() * rtol
    if not torch.isfinite(error).all() or (error > limit).any():
        raise ValueError(f"精度校验失败，最大绝对误差 {max_error:.6g}")
    if relative_l2 is not None or metrics is not None:
        relative_error = float(error.norm() / reference.norm().clamp_min(1e-12))
        if relative_l2 is not None and relative_error > relative_l2:
            raise ValueError(f"精度校验失败，相对 L2 误差 {relative_error:.6g}")
        if metrics is not None:
            metrics["relative_l2_error"] = relative_error
    return max_error


def initialize(folder, plan, source):
    folder.mkdir(parents=True)
    save_json(folder / "plan.json", plan)
    if source:
        (folder / "kernel.py").write_bytes(source)
    snapshot = folder / "source"
    snapshot.mkdir()
    for name in ("kernels", "baselines", "modal_runner"):
        shutil.copytree(
            Path(__file__).resolve().parents[1] / name,
            snapshot / name,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    (folder / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    packages = {}
    for name in (
        "torch",
        "triton",
        "nvidia-cutlass-dsl",
        "cuda-bindings",
        "flashinfer-python",
        "flash-attn-4",
        "nvidia-cudnn-frontend",
        "nvidia-cudnn-cu12",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    save_json(folder / "environment.json", packages)


def measure(ready, flush, policy):
    import torch

    for _, launch in ready:
        for _ in range(policy["warmup"]):
            launch()
    torch.cuda.synchronize()
    events = [
        [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(policy["samples"])
        ]
        for _ in ready
    ]
    order = list(range(len(ready)))
    rng = random.Random(policy["seed"])
    for sample in range(policy["samples"]):
        rng.shuffle(order)
        for i in order:
            start, end = events[i][sample]
            flush.add_(1)
            start.record()
            ready[i][1]()
            end.record()
    torch.cuda.synchronize()
    for (row, _), pairs in zip(ready, events):
        samples = [start.elapsed_time(end) * 1000 for start, end in pairs]
        if min(samples) <= 0:
            raise ValueError(f"{row['name']} 的 CUDA Events 返回了无效耗时")
        row["samples_us"] = samples


def benchmark(folder, plan):
    import torch

    results = []
    policy = plan["benchmark_policy"]
    flush = torch.zeros(policy["l2_flush_bytes"], device="cuda", dtype=torch.uint8)
    op = plan["op"]
    from baselines.common import Unavailable

    if op == "gemm":
        from baselines.gemm_baselines import baselines_for
    else:
        from baselines.attn_baselines import BASELINES

    build_user = load_kernel(folder) if plan["custom"] else None
    for case in plan["scenarios"]:
        dtype = case["dtype"] if op == "gemm" else "custom"
        print(f"{case['id']} · {dtype}", flush=True)
        compact = op == "gemm" and (
            getattr(build_user, "compact_inputs", False) or plan.get("compare_v2")
        )
        inputs, ref = prepare(op, case, compact=compact)
        padded = inputs
        if compact:
            padded = inputs.padded_k((case["K"] + 255) // 256 * 256)
        baseline = baselines_for(case) if op == "gemm" else BASELINES
        user = [(plan["kernel"], "研发", dtype, build_user)] if build_user else []
        user.extend(
            (name, "对照实现", dtype, build)
            for name, build in getattr(build_user, "comparisons", ())
        )
        if plan.get("compare_v2") and plan["kernel"] != "gemm_v2":
            from kernels.gemm.gemm_v2 import build

            user.append(("gemm_v2", "对照实现", dtype, build))
            if plan["kernel"] == "gemm_v3" and case["id"].startswith(("G3_", "G5_")):
                from kernels.gemm.gemm_v3 import build_prefill_256x128

                user.append(("gemm_v3 · 256×128 / 2×1", "对照实现", dtype, build_prefill_256x128))
        if plan.get("compare_v1"):
            from kernels.gemm.gemm_v1 import build, build_online_pad

            if build_user and plan["kernel"] != "gemm_v1":
                user.append(("gemm_v1", "对照实现", dtype, build))
            if padded.k_storage != case["K"]:
                user.append(
                    ("gemm_v1 · 在线补齐激活", "对照实现", dtype, build_online_pad)
                )
        ready, skipped = [], []
        for name, kind, dtype, build in [*user, *baseline]:
            print(f"  {name}", flush=True)
            try:
                label = re.sub(r"[^a-zA-Z0-9_-]", "-", name)
                operands = inputs if getattr(build, "compact_inputs", False) else padded
                launch = build(
                    case, operands, folder / "binaries" / case["id"] / dtype / label
                )
                if op == "gemm":
                    inputs.out.fill_(float("nan"))
                validation = getattr(launch, "validation", {})
                metrics = {} if op == "attn" else None
                error = verify(launch(), ref, op, metrics=metrics, **validation)
            except Unavailable as exc:
                skipped.append(dict(name=name, reason=str(exc)))
                continue
            row = dict(name=name, kind=kind, dtype=getattr(launch, "dtype", dtype), max_abs_error=error)
            if metrics:
                row.update(metrics)
            if validation:
                row["validation"] = validation
            ready.append((row, launch))
        if not ready:
            raise ValueError(f"{case['id']} 没有可用实现")
        measure(ready, flush, policy)
        rows = []
        for row, launch in ready:
            row["k_storage"] = (
                getattr(padded, "k_storage", None)
                if row["dtype"] in ("mxfp4", "mxfp8", "nvfp4")
                else None
            )
            row["m_storage"] = (
                getattr(inputs, "m_storage", None) if row["kind"] == "研发" else None
            )
            row.update(getattr(launch, "layout", {}))
            rows.append(row)
        results.append(dict(scenario=case, implementations=rows, skipped=skipped))
        save_json(folder / "bench.json", results)
        del ready, rows, inputs, ref


def execute_bench(plan, source):
    folder = Path("/data") / plan["id"]
    try:
        initialize(folder, plan, source)
        benchmark(folder, plan)
        save_json(folder / "status.json", {"state": "passed"})
    except Exception as exc:
        save_json(folder / "status.json", {"state": "failed", "error": str(exc)})
        traceback.print_exc()
        raise RuntimeError(str(exc)) from None
    finally:
        volume.commit()


@app.function(**gpu)
def remote_bench(plan, source):
    execute_bench(plan, source)


@attention_app.function(**{**gpu, "image": attention_image})
def remote_attention_bench(plan, source):
    execute_bench(plan, source)
