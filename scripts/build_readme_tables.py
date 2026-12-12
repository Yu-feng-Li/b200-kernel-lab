"""Generate the historical table in docs/benchmarks.md from archived, matched B200 measurements."""

import argparse
from dataclasses import dataclass
from difflib import unified_diff
from functools import cache
import json
import math
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- benchmark-results:start -->"
END = "<!-- benchmark-results:end -->"
DENSE = "20261125T103444Z_gemm_gemm_v6_c7b01d3e"
FROZEN = "20261202T235033Z_gemm_gemm_v7_38d83f67"
ATTENTION = tomllib.loads((ROOT / "configs/attn_scenarios.toml").read_text())["accepted_runs"]
INDEXER, MLA, LAYER = (ATTENTION[key] for key in ("indexer", "mla", "layer"))

MODES = {"cold_single": "冷单次", "cold_slots": "冷轮转", "warm_graph": "热 Graph",
         "warm_graph_paired": "配对热 Graph"}
FORMATS = {
    "e4m3q_e4m3k_f32_token_scale": "E4M3 Q/K · FP32 逐 token K scale",
    "fp8_index_fp8_mla": "E4M3 Indexer（逐 token K scale）· E4M3 MLA（单位 Q/KV scale）",
    "e4m3q_e4m3p_e4m3kv": "E4M3 Q/P/KV · 单位 Q/KV scale",
    "mxfp4": "MXFP4",
    "nvfp4": "NVFP4",
    "bf16": "BF16",
    "fp8": "FP8",
    "mxfp4_qkv_fp8p": "MXFP4 QKV · FP8 P",
    "fp8q_mxfp4kv_fp8p": "FP8 Q/P · MXFP4 KV",
    "fp8q_mxfp4k": "FP8 Q · MXFP4 K",
    "fp8_index_mxfp4_mla": "FP8 Indexer · MXFP4 MLA",
    "fp8_index_bf16_mla": "FP8 Indexer · BF16 MLA",
}
LIBRARY_KINDS = {"开源", "开源接口", "闭源库"}
LOCAL_KINDS = {"研发", "对照实现"}


@dataclass(frozen=True)
class Evidence:
    scene: str
    case_id: str
    run_id: str
    mode: str = "cold_single"
    dtype: str | None = None
    wrapped_baseline: str | None = None
    custom: str | None = None


# Each row compares the fastest eligible implementations within this one batch,
# logical case, and timing mode. The Dense and Grouped rows pin one input format.
RESULTS = (
    Evidence("G1", "G1_dsv41_moe_down_decode_small", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G2", "G2_dsv41_moe_down_decode_tp4", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G3", "G3_dsv41_moe_gate_up_prefill", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G4", "G4_dsv41_q_b_proj_wide_n", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G4 MX", "G4_dsv41_q_b_proj_wide_n", DENSE, dtype="mxfp4"),
    Evidence("G5", "G5_fp4_peak_stress", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G5 MX", "G5_fp4_peak_stress", "20261125T033432Z_gemm_gemm_v5_a7a270ce", dtype="mxfp4"),
    Evidence("G6", "G6_dsv41_q_a_proj_splitk", FROZEN, "warm_graph", "nvfp4", custom="gemm_v7"),
    Evidence("G7", "G7_moe_grouped_decode", "20261125T104247Z_gemm_grouped_gemm_v2_e315cdfb",
             "warm_graph", "nvfp4"),
    Evidence("A4", "A4_dsv41_indexer_decode_long_ctx", INDEXER, "cold_slots", custom="indexer_fp8"),
    Evidence("A4_long", "A4_long_indexer", INDEXER, "cold_slots", custom="indexer_fp8"),
    Evidence("A3 · Gaussian", "A3_fp8_latent_k512__gaussian", MLA, "warm_graph_paired",
             wrapped_baseline="FlashInfer FP8 latent MLA", custom="mla_fp8"),
    Evidence("A3_long · Gaussian", "A3_long_fp8_latent_k4096__gaussian", ATTENTION["mla_long"], "warm_graph_paired",
             wrapped_baseline="FlashInfer FP8 latent MLA", custom="mla_fp8"),
    Evidence("A3_layer", "A3_layer_fp8_decode", LAYER, "warm_graph_paired",
             wrapped_baseline="FlashInfer FP8 Indexer + FP8 MLA", custom="fp8_layer_frozen"),
)

DISPLAY_NAMES = {
    ("G5 MX", "CLC N sw8"): "gemm_v5 · CLC N sw8",
    ("G7", "Native 128x192 CLC input order"): "Grouped v2 · 输入顺序",
    ("A4", "indexer_fp8"): "E4M3 Indexer",
    ("A4_long", "indexer_fp8"): "E4M3 Indexer",
    ("A3_layer", "fp8_layer_frozen"): "融合缓存写入 + Indexer + 按索引读 MLA",
}


@cache
def read_batch(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_group(groups, evidence):
    matches = [
        group for group in groups
        if group["scenario"]["id"] == evidence.case_id
        and (evidence.dtype is None or group["scenario"].get("dtype") == evidence.dtype)
    ]
    if len(matches) != 1:
        raise ValueError(f"{evidence.run_id}: expected one match for {evidence.case_id}, got {len(matches)}")
    return matches[0]


def matched_pair(group, evidence):
    local, libraries = [], []
    for row in group["implementations"]:
        if evidence.dtype and row["dtype"] != evidence.dtype:
            continue
        timing = row.get("timing_modes", {}).get(evidence.mode)
        if timing is None:
            continue
        latency = timing["median_us"]
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"{evidence.run_id}: invalid {evidence.mode} latency for {row['name']}")
        if row["kind"] in LIBRARY_KINDS or row["name"] == evidence.wrapped_baseline:
            if evidence.wrapped_baseline is None or row["name"] == evidence.wrapped_baseline:
                libraries.append((latency, row))
        elif row["kind"] in LOCAL_KINDS and evidence.custom in (None, row["name"]):
            local.append((latency, row))
    if not local or not libraries:
        raise ValueError(f"{evidence.run_id}: no matched {evidence.mode} pair for {evidence.case_id}")
    return min(local, key=lambda x: x[0]), min(libraries, key=lambda x: x[0])


def shape(case):
    if "M" in case:
        dims = " × ".join(f"{case[key]:,}" for key in ("M", "N", "K"))
        return f"{dims} · {len(case['M_list'])} 专家" if "M_list" in case else dims
    width = f"B{case['B']} · H{case['H_q']}/{case['H_kv']} · D{case['D_qk']}"
    if "top_k" in case:
        indexer = f"I{case['index_heads']}×{case['index_dim']}"
        hidden = f" · hidden {case['hidden']}" if "hidden" in case else ""
        return f"{width} · {case['S_kv']:,}→{case['top_k']:,} · {indexer}{hidden}"
    length = f"{case['S_kv']:,}" if case["S_q"] == 1 else f"{case['S_q']:,} × {case['S_kv']:,}"
    return f"{width} · {length}"


def error_pair(ours, library):
    if all("relative_l2_error" in row for row in (ours, library)):
        errors = [row["relative_l2_error"] for row in (ours, library)]
        values = [f"{v:.2e}" if v and v < 1e-4 else f"{v:.3%}" for v in errors]
        return f"L2 {' / '.join(values)}"
    return f"MaxAbs {ours['max_abs_error']:.3g} / {library['max_abs_error']:.3g}"


def render_row(artifacts, evidence):
    relative_path = Path(evidence.run_id) / "bench_metrics.json"
    if evidence.scene.startswith("A"):
        status = read_batch(artifacts / evidence.run_id / "status.json")
        if status.get("state") != "passed":
            raise ValueError(f"{evidence.run_id}: Attention evidence requires a passed run")
    group = select_group(read_batch(artifacts / relative_path), evidence)
    (our_us, ours), (library_us, library) = matched_pair(group, evidence)
    formats = " / ".join(dict.fromkeys(FORMATS[row["dtype"]] for row in (ours, library)))
    name = DISPLAY_NAMES.get((evidence.scene, ours["name"]), ours["name"])
    library_name = DISPLAY_NAMES.get((evidence.scene, library["name"]), library["name"])
    ratio = f"{library_us / our_us:.3f}×"
    if evidence.scene == "G5 MX":
        if ours.get("timing_medium") != evidence.mode:
            raise ValueError(f"{evidence.run_id}: peak percentage uses a different timing mode")
        ratio += f" · 峰值 {ours['dense_fp4_peak_pct']:.1f}%"
    columns = (
        evidence.scene, shape(group["scenario"]), formats, MODES[evidence.mode],
        f"{name} **{our_us:,.3f}**", f"{library_name} **{library_us:,.3f}**",
        ratio, error_pair(ours, library), f"[数据](../artifacts/{relative_path.as_posix()})",
    )
    return "| " + " | ".join(s.replace("|", r"\|") for s in columns) + " |"


def render_table(artifacts):
    lines = [
        "| 场景 | 逻辑形状 | 格式 · 自研 / 库 | 口径 | 自研 µs | 最快库 µs | 倍率 | 误差 · 自研 / 库 | 批次 |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- |",
        *(render_row(artifacts, evidence) for evidence in RESULTS),
    ]
    return "\n".join(lines)


def replace_table(readme, table):
    if readme.count(START) != 1 or readme.count(END) != 1 or readme.index(START) >= readme.index(END):
        raise ValueError("Benchmark document needs one correctly ordered benchmark marker pair")
    head, _, rest = readme.partition(START)
    _, _, tail = rest.partition(END)
    return f"{head}{START}\n{table}\n{END}{tail}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Fail if the checked-in table differs")
    cli.add_argument("--artifacts", type=Path, default=ROOT / "artifacts", help="Local artifact root")
    args = cli.parse_args()

    path = ROOT / "docs/benchmarks.md"
    try:
        current = path.read_text(encoding="utf-8")
        expected = replace_table(current, render_table(args.artifacts))
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Benchmark table: {error}", file=sys.stderr)
        return 1
    if args.check and current != expected:
        sys.stderr.writelines(unified_diff(current.splitlines(True), expected.splitlines(True),
                                          fromfile="docs/benchmarks.md", tofile="generated"))
        return 1
    if not args.check and current != expected:
        path.write_text(expected, encoding="utf-8")
    print(f"Historical benchmark table: {len(RESULTS)} matched rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
