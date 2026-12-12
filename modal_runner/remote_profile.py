"""Capture raw IKET and Nsight Compute reports in separate worker processes."""

import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from lab import ncu_report_path, read_json, save_json
from modal_runner.image import attention_image, gemm_profile_app, gpu, profile_app, profile_image, volume
from modal_runner.worker import (
    initialize,
    load_kernel,
    prepare,
    verify,
)

NCU_METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block",
    "launch__block_size",
    "launch__grid_size",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum.peak_sustained_elapsed.per_second",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
)


def validated_launch(launch, reference, op):
    thresholds = getattr(launch, "validation", {})
    metrics = {}
    output = launch()
    verify(output, reference, op, metrics=metrics, **thresholds)
    if hasattr(launch, "independent_reference"):
        _, oracle = launch.independent_reference
        independent = {}
        verify(output, oracle(), op, atol=0.005, rtol=0.01,
               relative_l2=0.0002, metrics=independent)
        metrics["independent_quantized"] = independent
    return metrics


def profile_launch(folder, tool):
    import torch

    plan = read_json(folder / "plan.json")
    if multiple_subjects(plan) and tool != "iket":
        profile_set(folder, tool, plan)
        return
    case = plan["scenarios"][0]
    build = load_kernel(folder)
    x, ref = prepare(plan["op"], case, compact=getattr(build, "compact_inputs", False))
    launch = build(case, x, folder / "binaries" / tool)
    validation = getattr(launch, "validation", {})
    if plan["op"] == "gemm":
        x.out.fill_(float("nan"))
    if tool == "validate":
        metrics = validated_launch(launch, ref, plan["op"])
        save_json(folder / "kernel_layout.json", getattr(launch, "layout", {}))
        save_json(folder / "validation.json", dict(metrics, thresholds=validation))
        return
    # Outputs and context are synchronized before starting the capture range.
    torch.cuda.synchronize()
    if tool == "ncu":
        verify(launch(), ref, plan["op"], **validation)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    out = launch()
    torch.cuda.synchronize()
    if tool == "ncu":
        torch.cuda.cudart().cudaProfilerStop()
    verify(out, ref, plan["op"], **validation)


def multiple_subjects(plan):
    return bool(plan.get("profile_baselines") or plan.get("profile_candidates"))


def profile_set(folder, tool, plan):
    import torch

    op = plan["op"]
    case = plan["scenarios"][0]
    dtype = case.get("dtype", "custom")
    primary_build = load_kernel(folder)
    subjects = [(case, plan["kernel"], dtype, primary_build)]
    candidates = dict(getattr(primary_build, "comparisons", ()))
    for name in plan.get("profile_candidates", ()):
        if name not in candidates:
            raise ValueError(f"未找到 NCU 候选 {name}")
        subjects.append((case, name, dtype, candidates[name]))
    for baseline in plan.get("profile_baselines", ()):
        if op == "gemm":
            from baselines.gemm_baselines import baselines_for

            other = dict(case, dtype=baseline["dtype"])
            entries = baselines_for(other)
        else:
            from baselines.attn_baselines import BASELINES

            other, entries = case, BASELINES
        lookup = {name: (dtype, build) for name, _, dtype, build in entries}
        if baseline["name"] not in lookup:
            raise ValueError(f"未找到 NCU 对照 {baseline['name']}")
        dtype, build = lookup[baseline["name"]]
        subjects.append((other, baseline["name"], dtype, build))

    ready, metadata = [], []
    attention_inputs = prepare(op, case) if op == "attn" else None
    for index, (variant, label, dtype, build) in enumerate(subjects):
        inputs, ref = attention_inputs if attention_inputs else prepare(
            op, variant, compact=getattr(build, "compact_inputs", False),
        )
        directory = folder / "binaries" / tool / str(index)
        if label == "cuBLASLt NVFP4" and plan.get("selected_lt"):
            from baselines.gemm_baselines import cublaslt
            selected = plan["selected_lt"]
            inputs = inputs.compact_k(selected["k_storage"])
            launch = cublaslt(variant, inputs, directory, bits=4, limit=32)
            launch.select(selected["heuristic_rank"])
            if any(launch.layout[k] != v for k, v in selected.items()):
                raise RuntimeError("cuBLASLt heuristic changed since screening")
        else:
            launch = build(variant, inputs, directory)
        if op == "gemm":
            inputs.out.fill_(float("nan"))
        metrics = validated_launch(launch, ref, op)
        tag = f"b200_lab_subject_{index}"
        ready.append((inputs, launch, tag))
        metadata.append(dict(name=label, dtype=getattr(launch, "dtype", dtype), validation=metrics,
                             layout=getattr(launch, "layout", {}), nvtx=tag))
    save_json(folder / "ncu_subjects.json", metadata)
    if tool == "validate":
        save_json(folder / "kernel_layout.json", metadata[0]["layout"])
        return

    torch.cuda.synchronize()
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    try:
        for _, launch, tag in ready:
            with torch.cuda.nvtx.range(tag):
                launch()
                torch.cuda.synchronize()
    finally:
        cudart.cudaProfilerStop()


def capture(folder, name, plan):
    command = [sys.executable, "-m", "modal_runner.remote_profile", str(folder), name]
    env = None
    if name == "ncu":
        case = plan["scenarios"][0]
        dense_attention = case.get("operation") in ("attention", "decode_layer")
        index_scores = case.get("operation") == "index_scores"
        source_counters = (
            dense_attention or case["id"].startswith(("G3_", "G5_", "G7_"))
            or index_scores
        )
        sections = ["--section", "SpeedOfLight_HierarchicalTensorRooflineChart"]
        if source_counters:
            sections.extend(("--section", "SourceCounters"))
            env = dict(os.environ, CUTE_DSL_LINEINFO="1")
        if dense_attention or index_scores:
            sections.extend(("--section", "ComputeWorkloadAnalysis"))
        if index_scores:
            sections.extend(("--section", "MemoryWorkloadAnalysis_Tables"))
        args = [
            "ncu",
            "--profile-from-start",
            "off",
            *(("--nvtx",) if multiple_subjects(plan) else ()),
            "--replay-mode",
            "kernel",
            "--cache-control",
            "all",
            "--clock-control",
            "none",
            *sections,
            "--metrics",
            ",".join(NCU_METRICS),
            "--export",
            str(folder / "report"),
            *command,
        ]
    else:
        dest = folder / "iket"
        args = [
            "run-iket",
            "--output-dir",
            str(dest),
            "profile",
            "--postprocess",
            "all",
            "--",
            *command,
        ]
        required = [folder / "iket.pftrace", folder / "iket.trace.json"]
    with (folder / f"{name}.log").open("w") as log:
        subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    if name == "ncu":
        required = [ncu_report_path(folder)]
    if name == "iket":
        for pattern, target in zip(("*.pftrace", "*.trace.json"), required):
            next(dest.glob(pattern)).replace(target)
    if any(p is None or not p.is_file() or not p.stat().st_size for p in required):
        raise RuntimeError(f"{name} 缺少有效的原始产物")


def case_profile(folder, plan, source, case):
    target = folder / "profiles" / case["id"]
    target.mkdir(parents=True)
    child = dict(plan, command="profile", scenarios=[case])
    save_json(target / "plan.json", child)
    (target / "kernel.py").write_bytes(source)
    return target, child


def execute_profile(plan, source):
    folder = Path("/data") / plan["id"]
    started = monotonic()
    try:
        initialize(folder, plan, source)
        for case in plan["scenarios"]:
            target, target_plan = folder, plan
            if len(plan["scenarios"]) > 1:
                target, target_plan = case_profile(folder, plan, source, case)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "modal_runner.remote_profile",
                    str(target),
                    "validate",
                ],
                check=True,
            )
            for name in plan["tools"]:
                print(f"采集 {name}", flush=True)
                capture(target, name, target_plan)
        save_json(folder / "status.json", {"state": "passed"})
    except Exception as exc:
        save_json(folder / "status.json", {"state": "failed", "error": str(exc)})
        raise
    finally:
        save_json(folder / "execution.json", dict(worker_seconds=monotonic() - started))
        volume.commit()


@profile_app.function(**{**gpu, "image": profile_image})
def remote_profile(plan, source):
    execute_profile(plan, source)


@profile_app.function(**{**gpu, "image": attention_image})
def remote_attention_profile(plan, source):
    execute_profile(plan, source)


@gemm_profile_app.function(**gpu)
def remote_gemm_profile(plan, source):
    execute_profile(plan, source)


if __name__ == "__main__":
    profile_launch(Path(sys.argv[1]), sys.argv[2])
