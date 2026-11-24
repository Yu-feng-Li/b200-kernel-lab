"""Analyze real CUDA Event samples and logical workload sizes."""

import math
from pathlib import Path
from statistics import median

from lab import read_json, save_json

B200_DENSE_FP4_TFLOPS = 9000


def flops(case):
    if "M" in case:
        return 2 * case["M"] * case["N"] * case["K"]
    q, kv = case["S_q"], case["S_kv"]
    pairs = sum(min(i + 1, kv) for i in range(q)) if case["causal"] else q * kv
    values = 0 if case["operation"] == "index_scores" else case["D_v"]
    return 2 * case["B"] * case["H_q"] * pairs * (case["D_qk"] + values)


def effective_bytes(case, dtype):
    if "M" in case:
        m, n, k = (case[key] for key in ("M", "N", "K"))
        if dtype == "mxfp4":
            inputs = (m + n) * (k // 2 + k // 32)
        elif dtype == "nvfp4":
            inputs = (m + n) * (k // 2 + k // 16)
        elif dtype == "mxfp8":
            inputs = (m + n) * (k + k // 32)
        elif dtype == "bf16":
            inputs = 2 * (m + n) * k
        else:
            return None
        return inputs + 2 * m * n
    if dtype != "bf16":
        return None
    b, hq, hk, q, kv, d, dv = (
        case[key] for key in ("B", "H_q", "H_kv", "S_q", "S_kv", "D_qk", "D_v")
    )
    qk = 2 * b * (hq * q * d + hk * kv * d)
    if case["operation"] == "index_scores":
        if case.get("score_reduction") == "weighted_relu":
            return qk + 2 * b * hq * q + b * q * kv * 4
        return qk + b * hq * q * kv * 4
    return qk + 2 * b * (hk * kv * dv + hq * q * dv)


def calculate(folder):
    import pandas as pd

    folder = Path(folder)
    groups = read_json(folder / "bench.json")
    for group in groups:
        case = group["scenario"]
        rows = group["implementations"]
        for row in rows:
            samples = row["samples_us"]
            if not samples or not all(math.isfinite(v) and v > 0 for v in samples):
                raise ValueError("无效的 CUDA Event 样本")
            us = median(samples)
            size = effective_bytes(case, row["dtype"])
            row.update(
                median_us=us,
                min_us=min(samples),
                max_us=max(samples),
                tflops=flops(case) / us / 1e6,
                effective_gbps=size / us / 1000 if size is not None else None,
            )
            if "M" in case and row["dtype"] in ("mxfp4", "nvfp4"):
                row["dense_fp4_peak_pct"] = 100 * row["tflops"] / B200_DENSE_FP4_TFLOPS
        baselines = [row for row in rows if row["kind"] != "研发"]
        for row in rows:
            row["speedups"] = {
                baseline["name"]: baseline["median_us"] / row["median_us"]
                for baseline in baselines
            }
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
    save_json(folder / "bench_metrics.json", groups)
    return groups
