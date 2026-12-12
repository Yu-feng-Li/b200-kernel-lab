"""Analyze real CUDA Event samples and logical workload sizes."""

import math
import random
from pathlib import Path
from statistics import mean, median, pstdev, quantiles

from lab import read_json, save_json

B200_DENSE_FP4_TFLOPS = 9000


def latency_statistics(samples):
    if not samples or not all(math.isfinite(value) and value > 0 for value in samples):
        raise ValueError("无效的 CUDA Event 样本")
    percentiles = quantiles(samples, n=100, method="inclusive") if len(samples) > 1 else samples * 99
    return dict(
        median_us=median(samples), min_us=min(samples), max_us=max(samples),
        p10_us=percentiles[9], p90_us=percentiles[89], iqr_us=percentiles[74] - percentiles[24],
        cv_pct=100 * pstdev(samples) / mean(samples),
    )


def flops(case):
    if "M" in case:
        return 2 * case["M"] * case["N"] * case["K"]
    if case.get("operation") in ("sparse_decode", "decode_layer"):
        index_and_decode = (
            2 * case["index_heads"] * case["S_kv"] * case["index_dim"]
            + 2 * case["H_q"] * case["top_k"] * (case["D_qk"] + case["D_v"])
        )
        if case["operation"] == "decode_layer":
            q = case["H_q"] * case["D_qk"] + case["index_heads"] * case["index_dim"]
            kv = case["D_qk"] + case["index_dim"]
            index_and_decode += 2 * case["hidden"] * (q + kv + case["H_q"] * case["D_v"])
        return case["B"] * index_and_decode
    q, kv = case["S_q"], case["S_kv"]
    pairs = sum(min(i + 1, kv) for i in range(q)) if case["causal"] else q * kv
    values = 0 if case["operation"] == "index_scores" else case["D_v"]
    return 2 * case["B"] * case["H_q"] * pairs * (case["D_qk"] + values)


def effective_bytes(case, dtype):
    if "M" in case:
        m, n, k = (case[key] for key in ("M", "N", "K"))
        weight_rows = n * len(case["M_list"]) if "M_list" in case else n
        if dtype == "mxfp4":
            inputs = (m + weight_rows) * (k // 2 + k // 32)
        elif dtype == "nvfp4":
            inputs = (m + weight_rows) * (k // 2 + k // 16)
        elif dtype == "mxfp8":
            inputs = (m + weight_rows) * (k + k // 32)
        elif dtype == "bf16":
            inputs = 2 * (m + weight_rows) * k
        else:
            return None
        return inputs + 2 * m * n
    if case.get("kv_layout") == "shared_latent":
        b, h, q, k, d, dv = (
            case[key] for key in ("B", "H_q", "S_q", "S_kv", "D_qk", "D_v")
        )
        if dtype == "fp8q_mxfp4kv_fp8p":
            query_bytes, latent_bytes = d, d // 2 + d // 32
        elif dtype in ("e4m3q_e4m3p_e4m3kv", "fp8") and case.get("kv_dtype") == "fp8":
            query_bytes, latent_bytes = d, d
        elif dtype == "bf16q_nvfp4kv" and d == 512:
            query_bytes, latent_bytes = 2 * d, 384
        elif dtype == "bf16":
            query_bytes, latent_bytes = 2 * d, 2 * d
        else:
            return None
        return b * (h * q * (query_bytes + 2 * dv) + k * latent_bytes)
    b, hq, hk, q, kv, d, dv = (
        case[key] for key in ("B", "H_q", "H_kv", "S_q", "S_kv", "D_qk", "D_v")
    )
    if case["operation"] == "index_scores" and dtype in ("fp8q_mxfp4k", "e4m3q_e4m3k_f32_token_scale", "fp8"):
        key_bytes, weight_bytes = (d // 2 + d // 32, 2) if dtype == "fp8q_mxfp4k" else (d + 4, 4)
        return b * (hq * q * (d + weight_bytes) + hk * kv * key_bytes + 4 * q * kv)
    if dtype != "bf16":
        return None
    qk = 2 * b * (hq * q * d + hk * kv * d)
    if case["operation"] == "index_scores":
        if case.get("score_reduction") == "weighted_relu":
            return qk + 2 * b * hq * q + b * q * kv * 4
        return qk + b * hq * q * kv * 4
    return qk + 2 * b * (hk * kv * dv + hq * q * dv)


def screen_winners(rows):
    """Prefixes use original heuristic ranks, including rejected candidates."""
    valid = [r for r in rows if r.get("samples_us") and not r.get("reason")]
    for row in valid:
        row.update(latency_statistics(row["samples_us"]))
    result = {}
    for limit in (1, 8, 32):
        best = min((r for r in valid if r["rank"] <= limit), key=lambda r: r["median_us"], default=None)
        result[str(limit)] = {k: best[k] for k in ("rank", "median_us")} if best else None
    return result


def paired_interval(custom, library):
    """Resample whole interleaved rounds, retaining the ratio-of-medians estimator."""
    a, b = (row.get("timing_modes", {}).get("warm_graph_paired", {}) for row in (custom, library))
    x, y = a.get("samples_us", []), b.get("samples_us", [])
    if (len(x) < 2 or len(x) != len(y) or a.get("protocol") != "paired_steady_v3"
            or b.get("protocol") != a["protocol"] or not a.get("launches_per_sample")
            or a["launches_per_sample"] != b.get("launches_per_sample")):
        return None
    rng = random.Random(41)
    ratios = []
    for _ in range(4000):
        ix = rng.choices(range(len(x)), k=len(x))
        ratios.append(median(y[i] for i in ix) / median(x[i] for i in ix))
    bounds = quantiles(ratios, n=40, method="inclusive")
    return dict(speedup=median(y) / median(x), ci95=[bounds[0], bounds[-1]], rounds=len(x))


def summarize(groups):
    for group in groups:
        case = group["scenario"]
        rows = group["implementations"]
        for row in rows:
            if "screen" in row:
                row["prefix_winners"] = screen_winners(row["screen"])
                if row["prefix_winners"]["32"]["rank"] != row["heuristic_rank"]:
                    raise ValueError("Selected rank does not match the screen")
            row.update(latency_statistics(row["samples_us"]))
            for mode in row.get("timing_modes", {}).values():
                if "samples_us" in mode:
                    mode.update(latency_statistics(mode["samples_us"]))
            us = row["median_us"]
            size = effective_bytes(case, row["dtype"])
            row.update(
                tflops=flops(case) / us / 1e6,
                effective_gbps=size / us / 1000 if size is not None else None,
            )
            if "M" in case and row["dtype"] in ("mxfp4", "nvfp4"):
                row["dense_fp4_peak_pct"] = 100 * row["tflops"] / B200_DENSE_FP4_TFLOPS
        if "M_list" in case:
            for row in rows:
                if row["kind"] in ("研发", "对照实现") and "warm_graph_paired" in row.get("timing_modes", {}):
                    row["paired_vs_grouped"] = {
                        other["name"]: paired_interval(row, other) for other in rows
                        if other.get("backend") in ("cutlass_kGrouped", "flashinfer_cudnn")
                        and other["dtype"] == row["dtype"]
                    }
        tuned = next((r for r in rows if "screen" in r), None)
        if tuned:
            for row in rows:
                if row["kind"] == "研发":
                    row["paired_vs_tuned"] = paired_interval(row, tuned)
                    row["paired_vs_candidates"] = {
                        other["name"]: paired_interval(row, other) for other in rows
                        if other["kind"] == "对照实现" and other["dtype"] == row["dtype"]
                    }
        baselines = [row for row in rows if row["kind"] != "研发"]
        for row in rows:
            row["speedups"] = {
                baseline["name"]: baseline["median_us"] / row["median_us"]
                for baseline in baselines
            }
    return groups


def calculate(folder):
    import pandas as pd

    folder = Path(folder)
    groups = summarize(read_json(folder / "bench.json"))
    for group in groups:
        case, rows = group["scenario"], group["implementations"]
        cols = [
            "name",
            "dtype",
            "median_us",
            "tflops",
            "effective_gbps",
            "max_abs_error",
        ]
        if "M" not in case:
            cols.append("relative_l2_error")
        print(case["id"] + (f" · {case['dtype']}" if "dtype" in case else ""))
        print(
            pd.DataFrame(rows).reindex(columns=cols).to_string(
                index=False, float_format=lambda x: f"{x:.3f}"
            )
        )
        for row in rows:
            if row["kind"] == "研发":
                print(
                    "  相对基线 "
                    + " · ".join(f"{k} {v:.2f}×" for k, v in row["speedups"].items())
                )
        for skip in group["skipped"]:
            print(f"  跳过 {skip['name']}  {skip['reason']}")
        for failure in group.get("failed", ()):
            print(f"  校验未通过 {failure['name']}  {failure['reason']}")
    save_json(folder / "bench_metrics.json", groups)
    return groups
