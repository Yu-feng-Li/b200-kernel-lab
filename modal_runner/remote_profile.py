"""Capture raw IKET and Nsight Compute reports in separate worker processes."""

import os
from pathlib import Path
import subprocess
import sys

from lab import read_json, save_json
from modal_runner.image import gpu, profile_app, profile_image, volume
from modal_runner.remote_bench import (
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


def profile_launch(folder, tool):
    import torch

    plan = read_json(folder / "plan.json")
    case = plan["scenarios"][0]
    build = load_kernel(folder)
    x, ref = prepare(plan["op"], case, compact=getattr(build, "compact_inputs", False))
    launch = build(case, x, folder / "binaries" / tool)
    validation = getattr(launch, "validation", {})
    if plan["op"] == "gemm":
        x.out.fill_(float("nan"))
    if tool == "validate":
        metrics = {}
        metrics["max_abs_error"] = verify(launch(), ref, plan["op"], metrics=metrics, **validation)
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


def capture(folder, name, plan):
    command = [sys.executable, "-m", "modal_runner.remote_profile", str(folder), name]
    env = None
    if name == "ncu":
        case = plan["scenarios"][0]
        source_counters = (
            case["id"].startswith(("G3_", "A1_", "A2_", "A3_"))
            or case.get("operation") == "index_scores"
        )
        sections = ["--section", "SpeedOfLight_HierarchicalTensorRooflineChart"]
        if source_counters:
            sections.extend(("--section", "SourceCounters"))
            env = dict(os.environ, CUTE_DSL_LINEINFO="1")
        if case["id"].startswith(("A1_", "A2_", "A3_")):
            sections.extend(("--section", "ComputeWorkloadAnalysis"))
        args = [
            "ncu",
            "--profile-from-start",
            "off",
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
        required = [folder / "report.ncu-rep"]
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
    if name == "iket":
        for pattern, target in zip(("*.pftrace", "*.trace.json"), required):
            next(dest.glob(pattern)).replace(target)
    if any(not p.is_file() or not p.stat().st_size for p in required):
        raise RuntimeError(f"{name} 缺少有效的原始产物")


@profile_app.function(**{**gpu, "image": profile_image})
def remote_profile(plan, source):
    folder = Path("/data") / plan["id"]
    try:
        initialize(folder, plan, source)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "modal_runner.remote_profile",
                str(folder),
                "validate",
            ],
            check=True,
        )
        for name in plan["tools"]:
            print(f"采集 {name}", flush=True)
            capture(folder, name, plan)
        save_json(folder / "status.json", {"state": "passed"})
    except Exception as exc:
        save_json(folder / "status.json", {"state": "failed", "error": str(exc)})
        raise
    finally:
        volume.commit()


if __name__ == "__main__":
    profile_launch(Path(sys.argv[1]), sys.argv[2])
