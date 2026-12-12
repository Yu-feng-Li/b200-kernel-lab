"""Local entry points for Modal execution, analysis, and the dashboard."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from uuid import uuid4

from lab import ARTIFACTS, ROOT, ncu_report_path, scenarios


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("bench", "profile"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--op", choices=("gemm", "attn"), required=True)
        cmd.add_argument(
            "--dist", choices=("packed", "gaussian", "outlier", "all"), default="packed",
            help="Attention 输入分布，all 同批测试 packed、Gaussian 和 Outlier",
        )
        cmd.add_argument(
            "--kernel",
            type=Path,
            help="带 build(case, inputs, output_dir) 的 Python 文件",
        )
        cmd.add_argument(
            "--scenario",
            default="all" if name == "bench" else None,
            required=name == "profile",
        )
        cmd.add_argument(
            "--format",
            choices=("mxfp4", "nvfp4", "all"),
            help="GEMM 输入格式。bench 的 all 在同批运行两种格式。",
        )
        if name == "bench":
            cmd.add_argument("--samples", type=int, default=25, help="各计时模式的测量轮数，默认 25")
            cmd.add_argument("--tune-lt", action="store_true",
                             help="NVFP4 dense: 校验并实测前 32 个 cuBLASLt 候选，再独立复测")
            cmd.add_argument("--iket-after", metavar="SCENARIOS", help="同 worker 采集自研 IKET")
            cmd.add_argument("--ncu-after", metavar="SCENARIOS",
                             help="在同一 NVFP4 GEMM worker 内采集指定场景及 cuBLASLt 对照")
            cmd.add_argument(
                "--timing", choices=("single", "auto", "graph"), default="auto",
                help="单次冷缓存、短算子自动轮转，或另测 CUDA Graph 热缓存",
            )
            cmd.add_argument(
                "--baseline", action="append", default=[],
                help="只运行名称包含指定文字的库对照，可重复添加",
            )
            cmd.add_argument(
                "--candidate", action="append", default=[],
                help="只运行名称包含指定文字的版本候选，可重复添加",
            )
        if name == "profile":
            cmd.add_argument("--tool", choices=("ncu", "iket", "all"), default="all")
            cmd.add_argument(
                "--profile-baseline", action="append", default=[], metavar="[FORMAT=]NAME",
                help="在同一 NCU 调用中采集库基线，GEMM 需要指定格式",
            )
            cmd.add_argument(
                "--profile-candidate", action="append", default=[], metavar="NAME",
                help="在同一 NCU 调用中采集 build.comparisons 中指定的实现",
            )
    ui = sub.add_parser("ui")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("folder", type=Path)
    return cli


def retrieve(run_id):
    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as tmp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "modal",
                "volume",
                "get",
                "--force",
                "b200-kernel-lab",
                "/" + run_id,
                tmp,
            ],
            check=True,
        )
        return (Path(tmp) / run_id).rename(ARTIFACTS / run_id)


def analyze(folder):
    if (folder / "calibration" / "bench.json").exists():
        analyze(folder / "calibration")
    for case_folder in sorted((folder / "profiles").glob("*")):
        analyze(case_folder)
    if (folder / "bench.json").exists():
        from local_analysis.calc_metrics import calculate

        calculate(folder)
    if (folder / "iket.pftrace").exists():
        from local_analysis.parse_iket import parse

        parse(folder)
    if ncu_report_path(folder):
        from local_analysis.parse_ncu import parse

        parse(folder)


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "ui":
        import uvicorn

        uvicorn.run("dashboard.server:app", host=args.host, port=args.port)
        return
    if args.command == "analyze":
        analyze(args.folder)
        return
    try:
        cases = scenarios(args.op, args.scenario)
    except ValueError as exc:
        cli.error(str(exc))
    if getattr(args, "samples", 25) < 2:
        cli.error("--samples requires at least 2 rounds")
    if args.op != "gemm" and args.format:
        cli.error("--format 仅适用于 GEMM")
    if args.dist != "packed":
        if args.op != "attn" or (args.command == "profile" and args.dist == "all"):
            cli.error("--dist 仅用于 Attention，profile 每次只采集一种分布")
        distributions = ("packed", "gaussian", "outlier") if args.dist == "all" else (args.dist,)
        cases = [
            dict(case, id=case["id"] if distribution == "packed" else f"{case['id']}__{distribution}",
                 distribution=distribution)
            for case in cases for distribution in distributions
        ]
    if args.command == "profile" and args.format == "all":
        cli.error("profile 每次采集一种 GEMM 格式")
    if args.op == "gemm" and args.format:
        formats = ("mxfp4", "nvfp4") if args.format == "all" else (args.format,)
        cases = [dict(case, dtype=dtype) for case in cases for dtype in formats]
    path = args.kernel
    if path is None and args.op == "gemm":
        path = ROOT / "kernels/gemm/dense.py"
    if path and (not path.is_file() or path.suffix != ".py"):
        cli.error("核函数路径应指向 Python 文件")
    if args.command == "profile" and path is None:
        cli.error("profile 需要一个具体场景及支持所选诊断工具的实现")
    if args.command == "profile" and len(cases) > 1 and (args.op != "gemm" or args.tool != "ncu"):
        cli.error("多场景 profile 使用 --op gemm --tool ncu")
    source = path.read_bytes() if path else b""
    compile(source, str(path), "exec")
    label = path.stem if path else "baselines"
    slug = re.sub("[^a-zA-Z0-9_-]", "-", label)[:45]
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{args.op}_{slug}_{uuid4().hex[:8]}"
    )
    plan = dict(
        id=run_id,
        op=args.op,
        command=args.command,
        kernel=label,
        custom=bool(path),
        scenarios=cases,
        tools=[],
        benchmark_policy=dict(
            seed=41,
            warmup=4,
            samples=getattr(args, "samples", 25),
            l2_flush_bytes=192 * 1024**2,
            order="shuffled_interleaved",
            timing=getattr(args, "timing", "single"),
        ),
    )
    if getattr(args, "tune_lt", False):
        if (args.op != "gemm" or args.format != "nvfp4" or args.timing != "graph"
                or any("M_list" in c for c in cases)
                or (args.baseline and not any(b.lower() in "cublaslt nvfp4" for b in args.baseline))):
            cli.error("--tune-lt requires dense NVFP4 GEMM, --timing graph and cuBLASLt")
        plan["tune_lt"] = True
    if getattr(args, "iket_after", None):
        if args.op != "gemm" or args.format != "nvfp4":
            cli.error("--iket-after requires NVFP4 GEMM")
        try:
            ids = [c["id"] for c in scenarios("gemm", args.iket_after)]
        except ValueError as exc:
            cli.error(str(exc))
        if not set(ids).issubset(c["id"] for c in cases):
            cli.error("--iket-after must be included in --scenario")
        plan["iket_after"] = ids
    if getattr(args, "ncu_after", None):
        if args.op != "gemm" or args.format != "nvfp4":
            cli.error("--ncu-after requires --op gemm --format nvfp4")
        try:
            selected = scenarios(args.op, args.ncu_after)
        except ValueError as exc:
            cli.error(str(exc))
        ids = [case["id"] for case in selected]
        if not set(ids).issubset(case["id"] for case in cases):
            cli.error("--ncu-after scenarios must be included in --scenario")
        plan["ncu_after"] = ids
    if getattr(args, "baseline", []):
        plan["baseline_filters"] = args.baseline
    if getattr(args, "candidate", []):
        plan["candidate_filters"] = args.candidate
    if args.command == "profile":
        multiple = bool(args.profile_baseline or args.profile_candidate)
        if multiple and args.tool == "iket":
            cli.error("多对象剖析需要 --tool ncu 或 all")
        if multiple and args.op == "gemm" and args.tool == "all":
            cli.error("GEMM 的多对象剖析使用 --tool ncu")
        plan["tools"] = ["iket", "ncu"] if args.tool == "all" else [args.tool]
        if args.profile_candidate:
            plan["profile_candidates"] = args.profile_candidate
        if args.profile_baseline:
            subjects = []
            for item in args.profile_baseline:
                if args.op == "gemm":
                    dtype, separator, name = item.partition("=")
                    if not separator or dtype not in ("mxfp4", "nvfp4") or not name:
                        cli.error("GEMM 的 --profile-baseline 需要 FORMAT=NAME")
                    subjects.append(dict(dtype=dtype, name=name))
                else:
                    subjects.append(dict(name=item))
            plan["profile_baselines"] = subjects
        if args.op == "gemm" and multiple:
            from modal_runner.remote_profile import remote_gemm_profile as remote
        elif args.op == "attn" and (args.profile_baseline or cases[0].get("operation") in ("index_scores", "decode_layer")):
            from modal_runner.remote_profile import remote_attention_profile as remote
        else:
            from modal_runner.remote_profile import remote_profile as remote
    else:
        from modal_runner.remote_bench import remote_bench, remote_attention_bench

        remote = remote_bench if args.op == "gemm" else remote_attention_bench
    from modal_runner.image import app, attention_app, gemm_profile_app, profile_app
    import modal

    if args.command == "profile":
        selected_app = gemm_profile_app if args.op == "gemm" and multiple else profile_app
    else:
        selected_app = attention_app if args.op == "attn" else app
        if args.op == "gemm" and any("M_list" in case for case in cases):
            from modal_runner.image import grouped_app
            from modal_runner.remote_bench import remote_grouped_bench
            selected_app, remote = grouped_app, remote_grouped_bench
    print(f"Run {run_id}", flush=True)
    try:
        with modal.enable_output(), selected_app.run():
            remote.remote(plan, source)
    except Exception:
        try:
            folder = retrieve(run_id)
            print(f"失败产物：{folder}")
            analyze(folder)
        except Exception as error:
            print(f"无法读取全部失败产物：{error}", file=sys.stderr)
        raise
    folder = retrieve(run_id)
    print(f"产物：{folder}")
    analyze(folder)


if __name__ == "__main__":
    main()
