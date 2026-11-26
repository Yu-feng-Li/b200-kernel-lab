"""Prepare references and time a single batched benchmark on B200."""

import importlib.util
from importlib.metadata import PackageNotFoundError, version
import ctypes
from pathlib import Path
import shutil
import re
import traceback
import subprocess
from time import monotonic

from lab import save_json
from modal_runner.image import app, attention_app, attention_image, gpu, volume
from modal_runner.timing import distinct_inputs, measure


class ValidationFailure(ValueError):
    pass


def load_kernel(folder):
    spec = importlib.util.spec_from_file_location(
        "kernel_under_test", folder / "kernel.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def prepare(op, case, reference=True, compact=False):
    if op == "gemm":
        from kernels.common.inputs import gemm_inputs, grouped_inputs

        if "M_list" in case:
            import torch

            x = grouped_inputs(case)
            ref = torch.cat([g.a_bf16.float() @ g.b_bf16.float().T for g in x.experts]) if reference else None
            return x, ref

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
        raise ValidationFailure(f"输出形状 {output.shape} 与参考 {reference.shape} 不一致")
    output = output.float()
    reference = reference.float()
    error = (output - reference).abs()
    max_error = float(error.max())
    if atol is None:
        atol = 0.025 if op == "gemm" else 0.01
    limit = atol + reference.abs() * rtol
    if not torch.isfinite(error).all():
        raise ValidationFailure("输出出现 NaN 或 Inf")
    if metrics is not None:
        metrics["max_abs_error"] = max_error
        if op == "attn":
            dot = torch.dot(output.flatten(), reference.flatten())
            cosine = dot / (output.norm() * reference.norm()).clamp_min(1e-12)
            metrics["cosine_similarity"] = float(cosine.clamp(-1, 1))
    if relative_l2 is not None or metrics is not None:
        relative_error = float(error.norm() / reference.norm().clamp_min(1e-12))
        if metrics is not None:
            metrics["relative_l2_error"] = relative_error
        if relative_l2 is not None and relative_error > relative_l2:
            raise ValidationFailure(f"精度校验失败，相对 L2 误差 {relative_error:.6g}")
    if (error > limit).any():
        raise ValidationFailure(f"精度校验失败，最大绝对误差 {max_error:.6g}")
    return max_error


def initialize(folder, plan, source):
    folder.mkdir(parents=True)
    save_json(folder / "plan.json", plan)
    if source:
        (folder / "kernel.py").write_bytes(source)
    snapshot = folder / "source"
    snapshot.mkdir()
    modules = ["kernels", "baselines", "modal_runner"]
    if (Path(__file__).resolve().parents[1] / "integration").is_dir():
        modules.append("integration")
    for name in modules:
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
    cublaslt = Path("/opt/lab/libcublaslt_lab.so")
    if cublaslt.is_file():
        try:
            runtime_version = ctypes.CDLL(str(cublaslt)).cublasLtGetVersion
            runtime_version.restype = ctypes.c_size_t
            runtime_version.argtypes = []
            packages["cublaslt_version"] = runtime_version()
        except (OSError, AttributeError) as error:
            packages["cublaslt_version_error"] = str(error)
    save_json(folder / "environment.json", packages)


def benchmark(folder, plan):
    import torch

    results, empty_cases = [], []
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
        case_dtype = case["dtype"] if op == "gemm" else "custom"
        print(f"{case['id']} · {case_dtype}", flush=True)
        compact = op == "gemm" and (
            getattr(build_user, "compact_inputs", False) or plan.get("compare_v2")
        )
        inputs, ref = prepare(op, case, compact=compact)
        padded = inputs
        if compact and "M_list" not in case:
            padded = inputs.padded_k((case["K"] + 255) // 256 * 256)
        baseline = baselines_for(case) if op == "gemm" else BASELINES
        if case.get("operation") in ("sparse_decode", "decode_layer"):
            baseline = []
        filters = [part.casefold() for part in plan.get("baseline_filters", ())]
        if filters:
            baseline = [entry for entry in baseline if any(part in entry[0].casefold() for part in filters)]
        user = [(plan["kernel"], "研发", case_dtype, build_user)] if build_user else []
        candidate_filters = [pattern.casefold() for pattern in plan.get("candidate_filters", ())]
        user.extend(
            (name, "对照实现", case_dtype, build)
            for name, build in getattr(build_user, "comparisons", ())
            if not candidate_filters or any(pattern in name.casefold() for pattern in candidate_filters)
        )
        if plan.get("compare_v2") and plan["kernel"] != "gemm_v2":
            from kernels.gemm.gemm_v2 import build

            user.append(("gemm_v2", "对照实现", case_dtype, build))
            if plan["kernel"] == "gemm_v3" and case["id"].startswith(("G3_", "G5_")):
                from kernels.gemm.gemm_v3 import build_prefill_256x128

                user.append(("gemm_v3 · 256×128 / 2×1", "对照实现", case_dtype, build_prefill_256x128))
        if plan.get("compare_v1"):
            from kernels.gemm.gemm_v1 import build, build_online_pad

            if build_user and plan["kernel"] != "gemm_v1":
                user.append(("gemm_v1", "对照实现", case_dtype, build))
            if padded.k_storage != case["K"]:
                user.append(
                    ("gemm_v1 · 在线补齐激活", "对照实现", case_dtype, build_online_pad)
                )
        ready, skipped, failed = [], [], []
        slots = {}
        independent = {}
        for name, kind, dtype, build in [*user, *baseline]:
            print(f"  {name}", flush=True)
            metrics = {} if op == "attn" else None
            try:
                label = re.sub(r"[^a-zA-Z0-9_-]", "-", name)
                operands = inputs if getattr(build, "compact_inputs", False) else padded
                binary_dir = folder / "binaries" / case["id"] / dtype / label
                launch = build(case, operands, binary_dir)
                if op == "gemm":
                    inputs.out.fill_(float("nan"))
                validation = getattr(launch, "validation", {})
                output = launch()
                precision_failures = []
                try:
                    error = verify(output, ref, op, metrics=metrics, **validation)
                except ValidationFailure as exc:
                    precision_failures.append(str(exc))
                if hasattr(launch, "independent_reference"):
                    key, create_reference = launch.independent_reference
                    if key not in independent:
                        independent[key] = create_reference()
                    quantized = {}
                    try:
                        verify(output, independent[key], op, atol=0.005, rtol=0.01,
                               relative_l2=0.0002, metrics=quantized)
                    except ValidationFailure as exc:
                        precision_failures.append(f"独立量化参考：{exc}")
                    metrics["independent_quantized"] = quantized
                if precision_failures:
                    raise ValidationFailure(" / ".join(precision_failures))
                if hasattr(launch, "verify_selection"):
                    metrics.update(launch.verify_selection())
            except Unavailable as exc:
                skipped.append(dict(name=name, reason=str(exc)))
                continue
            except ValidationFailure as exc:
                failed.append(dict(name=name, reason=str(exc), validation=metrics))
                continue
            except Exception as exc:
                traceback.print_exc()
                failed.append(dict(name=name, reason=f"{type(exc).__name__}: {exc}", validation=metrics))
                # Stop if a failed launch left the CUDA context unusable.
                torch.cuda.synchronize()
                continue
            row = dict(name=name, kind=kind, dtype=getattr(launch, "dtype", dtype), max_abs_error=error)
            if "M_list" in case:
                row["expert_validation"] = [
                    dict(rows=expert.shape[0], max_abs_error=float((expert.float() - truth).abs().max()))
                    for expert, truth in zip(output.split(case["M_list"]), ref.split(case["M_list"]))
                ]
            if metrics:
                row.update(metrics)
            if validation:
                row["validation"] = validation
            def prepare_slot(index, build=build, operands=operands, directory=binary_dir, launch=launch):
                key = id(operands), index
                if key not in slots:
                    slots[key] = distinct_inputs(operands)
                if hasattr(launch, "with_inputs"):
                    return launch.with_inputs(slots[key])
                return build(case, slots[key], directory / "cold-slots" / str(index))

            ready.append((row, launch, prepare_slot))
        if not ready:
            results.append(dict(scenario=case, implementations=[], skipped=skipped, failed=failed))
            save_json(folder / "bench.json", results)
            empty_cases.append(f"{case['id']} ({case_dtype})")
            continue
        telemetry = measure(ready, flush, policy)
        rows = []
        for row, launch, _ in ready:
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
        results.append(dict(scenario=case, implementations=rows, skipped=skipped, failed=failed,
                            telemetry=telemetry))
        save_json(folder / "bench.json", results)
        del ready, rows, inputs, ref
    if empty_cases:
        raise ValueError("没有可用实现的场景：" + ", ".join(empty_cases))


def execute_bench(plan, source):
    folder = Path("/data") / plan["id"]
    started = monotonic()
    try:
        initialize(folder, plan, source)
        benchmark(folder, plan)
        save_json(folder / "status.json", {"state": "passed"})
    except Exception as exc:
        save_json(folder / "status.json", {"state": "failed", "error": str(exc)})
        traceback.print_exc()
        raise RuntimeError(str(exc)) from None
    finally:
        save_json(folder / "execution.json", dict(worker_seconds=monotonic() - started))
        volume.commit()


@app.function(**gpu)
def remote_bench(plan, source):
    execute_bench(plan, source)


@attention_app.function(**{**gpu, "image": attention_image})
def remote_attention_bench(plan, source):
    execute_bench(plan, source)
