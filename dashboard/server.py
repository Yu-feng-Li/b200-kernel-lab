"""Serve local artifact summaries and stream the original profiler files."""

from pathlib import Path
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dashboard.trace import preview
from lab import ARTIFACTS, NCU_REPORTS, read_json
from local_analysis.calc_metrics import summarize
from local_analysis.parse_ncu import apply_dense_fp4_peak

STATIC = Path(__file__).with_name("static")
RUN_ID = re.compile(r"\d{8}T\d{6}Z_(gemm|attn)_[A-Za-z0-9_-]+_[a-f0-9]{8}")
SUMMARIES = ("bench_metrics", "iket_stats", "ncu_metrics", "ncu_summary", "kernel_layout", "execution")
FILES = {
    "bench.json",
    *NCU_REPORTS,
    "iket.pftrace",
    "iket.trace.json",
    "ncu.log",
    "iket.log",
    "gpu.txt",
    "plan.json",
    "status.json",
    "environment.json",
    *(name + ".json" for name in SUMMARIES),
}
VIEW_FILES = {
    "bench": ("bench_metrics.json", "bench.json"),
    "ncu": ("ncu_metrics.json", *NCU_REPORTS),
    "iket": ("iket_stats.json", "iket.trace.json", "iket.pftrace"),
}
app = FastAPI(title="B200 Kernel Lab")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def directory(run_id):
    if RUN_ID.fullmatch(run_id):
        path = ARTIFACTS / run_id
        if path.is_dir() and path.resolve().is_relative_to(ARTIFACTS.resolve()):
            return path
    raise HTTPException(404, "批次不存在")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/api/runs")
def runs():
    data = []
    for path in sorted(ARTIFACTS.glob("*"), reverse=True):
        if RUN_ID.fullmatch(path.name) and (path / "plan.json").is_file():
            try:
                plan = read_json(path / "plan.json")
                status = path / "status.json"
                views = [view for view, names in VIEW_FILES.items()
                         if any((path / name).is_file() for name in names)]
                state = "archived" if views or (path / "environment.json").is_file() else "running"
                if status.is_file():
                    state = read_json(status)["state"]
                cases = plan["scenarios"]
                op, command, kernel = (plan[key] for key in ("op", "command", "kernel"))
                scenario_ids = [case["id"] for case in cases]
                planned_views = ["bench"] if command == "bench" else plan.get("tools", [])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            data.append(
                dict(
                    id=path.name,
                    state=state,
                    op=op,
                    command=command,
                    kernel=kernel,
                    scenarios=scenario_ids,
                    cases=cases,
                    views=views,
                    planned_views=[] if state == "archived" else planned_views,
                )
            )
    return data


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    path = directory(run_id)
    result = {"plan": read_json(path / "plan.json")}
    unreadable = []
    for name in (*SUMMARIES, "status"):
        file = path / (name + ".json")
        try:
            result[name] = read_json(file) if file.is_file() else None
        except (OSError, ValueError):
            result[name] = None
            unreadable.append(file.name)
    raw = path / "bench.json"
    if result["bench_metrics"] is None and raw.is_file():
        try:
            result["bench_metrics"] = summarize(read_json(raw))
        except (OSError, ValueError, TypeError, KeyError):
            unreadable.append(raw.name)
    if unreadable:
        result["unreadable"] = unreadable
    if result["ncu_metrics"]:
        case = result["plan"]["scenarios"][0]
        for action in result["ncu_metrics"]["actions"]:
            if action.get("roofline"):
                apply_dense_fp4_peak(action["roofline"], case)
    result["files"] = [name for name in sorted(FILES) if (path / name).is_file()]
    return result


@app.get("/api/runs/{run_id}/timeline")
def timeline(run_id: str):
    path = directory(run_id) / "iket.trace.json"
    if not path.is_file() or not path.resolve().is_relative_to(ARTIFACTS.resolve() / run_id):
        raise HTTPException(404, "本批次没有 IKET 轨迹导出")
    try:
        result = preview(path, path.stat().st_mtime_ns)
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise HTTPException(422, "无法读取 IKET 轨迹导出") from error
    if result is None:
        raise HTTPException(404, "轨迹中没有可预览的 CTA")
    return result


@app.get("/api/runs/{run_id}/files/{name}")
def artifact(run_id: str, name: str):
    path = directory(run_id)
    file = path / name
    if (
        name not in FILES
        or not file.is_file()
        or not file.resolve().is_relative_to(path.resolve())
    ):
        raise HTTPException(404, "文件不存在")
    return FileResponse(file, filename=name, media_type="application/octet-stream")
