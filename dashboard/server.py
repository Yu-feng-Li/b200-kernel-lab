"""Serve local artifact summaries and stream the original profiler files."""

from hashlib import sha256
from pathlib import Path
import re
import tomllib

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from dashboard.trace import preview
from lab import ROOT, ARTIFACTS, NCU_REPORTS, read_json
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
    "iket_preview.json",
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
    "ncu": ("ncu_metrics.json", "ncu_summary.json", *NCU_REPORTS),
    "iket": ("iket_preview.json", "iket_stats.json", "iket.trace.json", "iket.pftrace"),
}
app = FastAPI(title="B200 Kernel Lab")
# Relative ES module imports inherit the directory of the entry point.
# Version the whole directory together so a refresh cannot mix two releases.
digest = sha256()
for asset in sorted(STATIC.iterdir()):
    if asset.suffix in {".js", ".css", ".html"}:
        digest.update(asset.name.encode())
        digest.update(sha256(asset.read_bytes()).digest())
ASSET_PATH = "/assets/" + digest.hexdigest()[:16]
app.mount(ASSET_PATH, StaticFiles(directory=STATIC), name="dashboard_assets")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def directory(run_id):
    if RUN_ID.fullmatch(run_id):
        path = ARTIFACTS / run_id
        if path.is_dir() and path.resolve().is_relative_to(ARTIFACTS.resolve()):
            return path
    raise HTTPException(404, "批次不存在")


@app.get("/", include_in_schema=False)
def dashboard():
    html = (STATIC / "index.html").read_text().replace("/static/", ASSET_PATH + "/")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/api/runs")
def runs():
    config = tomllib.loads((ROOT / "configs/attn_scenarios.toml").read_text())
    pins = config["accepted_runs"]
    accepted = {
        **dict.fromkeys(("A4", "A4_long"), pins["indexer"]),
        "A3_fp8": pins["mla"], "A3_long": pins["mla_long"], "A3_layer_fp8": pins["layer"],
        "G7": "20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb",
        **dict.fromkeys(("G1", "G2", "G3", "G4", "G5", "G6", "D1", "D8", "D32", "D64",
                         "H4", "H48", "H96"), "20261202T235033Z_gemm_gemm_v7_38d83f67"),
    }
    # Prefer the tuned runs when present. The public archive also works offline.
    for batch, scenes in (
        ("20261212T035326Z_gemm_grouped_bc72a883", ("G7",)),
        ("20261212T022032Z_gemm_dense_99d1e4fa", ("G1", "G2", "G3", "G4", "G6")),
        ("20261212T025437Z_gemm_g5_compare_24d1587e", ("G5",)),
    ):
        root = ARTIFACTS / batch
        try:
            if (root / "bench_metrics.json").is_file() and (root / "plan.json").is_file() and (
                read_json(root / "status.json").get("state") == "passed"
            ):
                accepted.update(dict.fromkeys(scenes, batch))
        except (OSError, ValueError):
            continue
    data = []
    for path in sorted(ARTIFACTS.glob("*"), reverse=True):
        if RUN_ID.fullmatch(path.name) and (path / "plan.json").is_file():
            try:
                plan = read_json(path / "plan.json")
                status = path / "status.json"
                views = [view for view, names in VIEW_FILES.items()
                         if any((path / name).is_file() for name in names)]
                cases = plan["scenarios"]
                op, command, kernel = (plan[key] for key in ("op", "command", "kernel"))
                scenario_ids = [case["id"] for case in cases]
                case_views = {key: list(views) for key in scenario_ids}
                for metric in (path / "profiles").glob("*/*"):
                    key = metric.parent.name
                    if key not in case_views or not metric.is_file() or not metric.resolve().is_relative_to(path.resolve()):
                        continue
                    for view in ("ncu", "iket"):
                        if metric.name in VIEW_FILES[view] and view not in case_views[key]:
                            case_views[key].append(view)
                views = sorted(set(views).union(*case_views.values()))
                state = "archived" if views or (path / "environment.json").is_file() else "running"
                if status.is_file():
                    state = read_json(status)["state"]
                planned_views = ["bench"] if command == "bench" else plan.get("tools", [])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            data.append(
                dict(
                    id=path.name,
                    state=state,
                    accepted=path.name in accepted.values() and state == "passed",
                    profile_scenes=[key for key, rid in config["profile_runs"].items() if path.name == rid],
                    accepted_scenes=[key for key, rid in accepted.items() if path.name == rid and state == "passed"],
                    op=op,
                    command=command,
                    kernel=kernel,
                    scenarios=scenario_ids,
                    cases=cases,
                    views=views, case_views=case_views,
                    planned_views=[] if state == "archived" else planned_views,
                )
            )
    return data


@app.get("/api/runs/{run_id}")
def run(run_id: str, scenario: str | None = None):
    path = directory(run_id)
    result = {"plan": read_json(path / "plan.json")}
    case = next((s for s in result["plan"]["scenarios"] if s["id"] == scenario), None)
    if scenario is not None and (not case or not re.fullmatch(r"[A-Za-z0-9_-]+", scenario)):
        raise HTTPException(404, "场景不存在")
    profile = path / "profiles" / scenario if case else path
    if not profile.resolve().is_relative_to(path.resolve()):
        raise HTTPException(404, "场景不存在")
    nested = profile != path and profile.is_dir()
    result["scenario"] = scenario
    unreadable = []
    for name in (*SUMMARIES, "status"):
        use_profile = nested and name in ("ncu_metrics", "ncu_summary", "kernel_layout", "iket_stats")
        source = profile if use_profile and (profile / (name + ".json")).is_file() else path
        file = source / (name + ".json")
        try:
            result[name] = read_json(file) if file.is_file() and file.resolve().is_relative_to(path.resolve()) else None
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
        case = case or result["plan"]["scenarios"][0]
        for action in result["ncu_metrics"]["actions"]:
            if action.get("roofline"):
                apply_dense_fp4_peak(action["roofline"], case)
    result["files"] = [name for name in sorted(FILES) if (path / name).is_file()]
    if nested:
        result["files"].extend(f"profiles/{scenario}/{name}" for name in sorted(FILES) if (profile / name).is_file())
    return result


@app.get("/api/runs/{run_id}/timeline")
def timeline(run_id: str, cta: str | None = None, launch: int = 0, scenario: str | None = None):
    folder = directory(run_id)
    if scenario is not None:
        nested = folder / "profiles" / scenario
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", scenario)
                or not nested.resolve().is_relative_to(folder.resolve())
                or not any(c["id"] == scenario for c in read_json(folder / "plan.json")["scenarios"])):
            raise HTTPException(404, "场景不存在")
        folder = nested
    path = folder / "iket.trace.json"
    compact = folder / "iket_preview.json"
    if not path.exists() and compact.is_file() and compact.resolve().is_relative_to(folder.resolve()):
        item = read_json(compact)
        if cta is not None and (cta != ",".join(map(str, item["cta"])) or launch != item["launch"]):
            raise HTTPException(404, "此 CTA 未收录于离线预览")
        return item
    if not path.is_file() or not path.resolve().is_relative_to(ARTIFACTS.resolve() / run_id):
        raise HTTPException(404, "本批次没有 IKET 轨迹导出")
    try:
        coords = [int(x) for x in cta.split(",")] if cta else None
        result = preview(path, path.stat().st_mtime_ns, coords, launch)
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise HTTPException(422, "无法读取 IKET 轨迹导出") from error
    if result is None:
        raise HTTPException(404, "轨迹中没有可预览的 CTA")
    return result


@app.get("/api/runs/{run_id}/files/{name:path}")
def artifact(run_id: str, name: str):
    path = directory(run_id)
    file = path / name
    parts = name.split("/")
    allowed = name in FILES or (len(parts) == 3 and parts[0] == "profiles" and
                                re.fullmatch(r"[A-Za-z0-9_-]+", parts[1]) and parts[2] in FILES)
    if (
        not allowed
        or not file.is_file()
        or not file.resolve().is_relative_to(path.resolve())
    ):
        raise HTTPException(404, "文件不存在")
    return FileResponse(file, filename=file.name, media_type="application/octet-stream")
