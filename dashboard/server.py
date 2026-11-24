"""Serve local artifact summaries and stream the original profiler files."""

from pathlib import Path
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lab import ARTIFACTS, read_json
from local_analysis.parse_ncu import apply_dense_fp4_peak

STATIC = Path(__file__).with_name("static")
RUN_ID = re.compile(r"\d{8}T\d{6}Z_(gemm|attn)_[A-Za-z0-9_-]+_[a-f0-9]{8}")
SUMMARIES = ("bench_metrics", "iket_stats", "ncu_metrics", "kernel_layout")
FILES = {
    "bench.json",
    "report.ncu-rep",
    "iket.pftrace",
    "iket.trace.json",
    "ncu.log",
    "iket.log",
    "gpu.txt",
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
            plan = read_json(path / "plan.json")
            status = path / "status.json"
            data.append(
                dict(
                    id=path.name,
                    state=read_json(status)["state"] if status.exists() else "running",
                    op=plan["op"],
                    command=plan["command"],
                    kernel=plan["kernel"],
                    scenarios=[s["id"] for s in plan["scenarios"]],
                )
            )
    return data


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    path = directory(run_id)
    result = {"plan": read_json(path / "plan.json")}
    for name in (*SUMMARIES, "status"):
        file = path / (name + ".json")
        result[name] = read_json(file) if file.is_file() else None
    if result["ncu_metrics"]:
        case = result["plan"]["scenarios"][0]
        for action in result["ncu_metrics"]["actions"]:
            if action.get("roofline"):
                apply_dense_fp4_peak(action["roofline"], case)
    result["files"] = [name for name in sorted(FILES) if (path / name).is_file()]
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
