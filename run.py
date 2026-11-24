"""Local entry points for Modal execution, analysis, and the dashboard."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from uuid import uuid4

from lab import ARTIFACTS, ROOT, scenarios


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("bench", "profile"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--op", choices=("gemm", "attn"), required=True)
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
            cmd.add_argument(
                "--compare-v1",
                action="store_true",
                help="加入 CuTe v1 和 G2 在线激活补齐对照",
            )
            cmd.add_argument(
                "--compare-v2", action="store_true",
                help="加入 CuTe v2 对照，以及 v3 在 G3/G5 的 256×128 参数对照",
            )
        if name == "profile":
            cmd.add_argument("--tool", choices=("ncu", "iket", "all"), default="all")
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
                "b200-kernel-lab",
                "/" + run_id,
                tmp,
            ],
            check=True,
        )
        return (Path(tmp) / run_id).rename(ARTIFACTS / run_id)


def analyze(folder):
    if (folder / "bench.json").exists():
        from local_analysis.calc_metrics import calculate

        calculate(folder)
    if (folder / "iket.pftrace").exists():
        from local_analysis.parse_iket import parse

        parse(folder)
    if (folder / "report.ncu-rep").exists():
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
    compare_v1 = getattr(args, "compare_v1", False)
    compare_v2 = getattr(args, "compare_v2", False)
    if args.op != "gemm" and (args.format or compare_v1 or compare_v2):
        cli.error("--format、--compare-v1 和 --compare-v2 仅适用于 GEMM")
    if args.command == "profile" and args.format == "all":
        cli.error("profile 每次采集一种 GEMM 格式")
    if args.op == "gemm" and args.format:
        formats = ("mxfp4", "nvfp4") if args.format == "all" else (args.format,)
        cases = [dict(case, dtype=dtype) for case in cases for dtype in formats]
    path = args.kernel
    if path is None and args.op == "gemm":
        path = ROOT / "kernels/gemm/gemm_v1.py"
    if path and (not path.is_file() or path.suffix != ".py"):
        cli.error("核函数路径应指向 Python 文件")
    if args.command == "profile" and (len(cases) != 1 or path is None):
        cli.error("profile 需要一个具体场景及支持所选诊断工具的实现")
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
        compare_v1=compare_v1,
        scenarios=cases,
        tools=[],
        benchmark_policy=dict(
            seed=41,
            warmup=4,
            samples=25,
            l2_flush_bytes=192 * 1024**2,
            order="shuffled_interleaved",
        ),
    )
    if compare_v2:
        plan["compare_v2"] = True
    if args.command == "profile":
        plan["tools"] = ["iket", "ncu"] if args.tool == "all" else [args.tool]
        from modal_runner.remote_profile import remote_profile as remote
    else:
        from modal_runner.remote_bench import remote_bench, remote_attention_bench

        remote = remote_bench if args.op == "gemm" else remote_attention_bench
    from modal_runner.image import app, attention_app, profile_app
    import modal

    if args.command == "profile":
        selected_app = profile_app
    else:
        selected_app = attention_app if args.op == "attn" else app
    print(f"Run {run_id}", flush=True)
    try:
        with modal.enable_output(), selected_app.run():
            remote.remote(plan, source)
    except Exception:
        try:
            print(f"失败产物：{retrieve(run_id)}")
        except subprocess.CalledProcessError:
            pass
        raise
    folder = retrieve(run_id)
    print(f"产物：{folder}")
    analyze(folder)


if __name__ == "__main__":
    main()
