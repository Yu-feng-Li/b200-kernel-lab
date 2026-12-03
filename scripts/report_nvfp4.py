"""Print matched NVFP4 timings and NCU launches for one archived worker run."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def timings(row):
    modes = (row or {}).get("timing_modes", {})
    # Early paired-protocol runs used warm_graph for the interleaved stream.
    if modes.get("warm_graph", {}).get("protocol") == "paired_primed_v2":
        return dict(modes, warm_graph_paired=modes["warm_graph"], warm_graph=modes.get("warm_graph_serial", {}))
    return modes


def comparison(custom, library, mode):
    left, right = (timings(row).get(mode, {}) for row in (custom, library))
    a, b = left.get("median_us"), right.get("median_us")
    ratio = f"{100 * b / a:.1f}%" if a and b else "—"
    if mode == "cold_slots" and not (left.get("reaches_target") and right.get("reaches_target")):
        ratio = "—"
    return f"{number(a)} / {number(b)} / {ratio}"


def number(value):
    return "—" if value is None else f"{value:.3f}"


def report(folder, warm=False):
    policy = read(folder / "plan.json")
    if (folder / "calibration" / "bench_metrics.json").is_file():
        report(folder / "calibration", warm)
        print()
    elapsed = read(folder / "execution.json")["worker_seconds"]
    print(f'{folder.name} · {elapsed:.2f} worker seconds · {len(policy["scenarios"])} scenarios')
    if (folder / "bench_metrics.json").exists():
        print("\n| Case | Selected custom | Valid custom / failed / skipped | Cold single µs | Cold slots µs | Paired graph µs | Original graph µs | MaxAbs custom / library |")
        print("|---|---|---:|---|---|---|---|---|")
        for group in read(folder / "bench_metrics.json"):
            case = group["scenario"]
            rows = [r for r in group["implementations"] if r["dtype"] == "nvfp4"]
            lib = next((r for r in rows if r["name"] == "cuBLASLt NVFP4"), None)
            custom = [r for r in rows if r["kind"] in ("研发", "对照实现")]
            mode = "warm_graph_paired" if warm else ("cold_slots" if case["M"] <= 128 else "cold_single")
            eligible = [r for r in custom if timings(r).get(mode, {}).get("median_us")
                        and (mode != "cold_slots" or timings(r)[mode].get("reaches_target"))]
            if policy["kernel"] in ("gemm_v7", "dense"):
                eligible = [r for r in eligible if r["name"] == policy["kernel"]]
            best = min(eligible, key=lambda r: timings(r)[mode]["median_us"], default=None)
            counts = f'{len(custom)} / {len(group["failed"])} / {len(group["skipped"])}'
            cells = [case["id"], (best or {}).get("name", "—"), counts]
            cells.extend(comparison(best, lib, m) for m in ("cold_single", "cold_slots", "warm_graph_paired", "warm_graph"))
            cells.append(" / ".join(number((r or {}).get("max_abs_error")) for r in (best, lib)))
            print("| " + " | ".join(cells) + " |")
    for profile in sorted((folder / "profiles").glob("*/ncu_metrics.json")):
        print(f"\n{profile.parent.name} · {read(profile)['source']}")
        print("| Subject | Kernel | ns | CTAs | Threads | Reg/thread | Shared B | Read B | Write B | L2 hit % | Tensor active % | SM active % | Top stall % |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for action in read(profile)["actions"]:
            keys = ("duration_ns", "cta_count", "threads_per_cta", "registers_per_thread",
                    "shared_bytes_per_cta", "read_bytes", "write_bytes", "l2_hit", "tensor_active", "sm_active")
            cells = [action.get("stage", "—"), action["kernel"]]
            cells.extend(number(action["counters"].get(k)) for k in keys)
            cells.append(", ".join(f'{s["name"]} {s["value"]:.1f}' for s in action["stalls"][:2]))
            print("| " + " | ".join(cells) + " |")


def acceptance_errors(folder):
    """Evaluate the six explicit gates using the dispatched kernel only."""
    groups = read(folder / "bench_metrics.json")
    entry = read(folder / "plan.json")["kernel"]
    errors = []
    for key in ("G1", "G2", "G3", "G4", "G5", "G6"):
        mode = "cold_slots" if key in ("G1", "G2", "G6") else "cold_single"
        matches = [g for g in groups if g["scenario"]["id"].split("_")[0] == key and
                   g["scenario"]["dtype"] == "nvfp4"]
        if len(matches) != 1:
            errors.append(f"{key}: missing unique NVFP4 group")
            continue
        rows = {r["name"]: r for r in matches[0]["implementations"] if r["dtype"] == "nvfp4"}
        custom, lib = (timings(rows.get(name)).get(mode, {}) for name in (entry, "cuBLASLt NVFP4"))
        if not all(r.get("median_us", 0) > 0 for r in (custom, lib)) or (
                mode == "cold_slots" and not all(r.get("reaches_target") for r in (custom, lib))):
            errors.append(f"{key}: no qualified pair for {mode}")
            continue
        ratio = lib["median_us"] / custom["median_us"]
        if ratio < 0.98:
            errors.append(f"{key} {mode}: {ratio:.4f} < 0.98")
    return errors


def warm_graph_errors(folder):
    """Check the entire dense NVFP4 regression set against the same-run library."""
    entry = read(folder / "plan.json")["kernel"]
    groups = read(folder / "bench_metrics.json")
    errors = []
    for key in ("G1", "G2", "G3", "G4", "G5", "G6", "D1", "D8", "D32", "D64", "H4", "H48", "H96"):
        matched = [g for g in groups if g["scenario"]["id"].split("_")[0] == key and g["scenario"]["dtype"] == "nvfp4"]
        if len(matched) != 1:
            errors.append(f"{key}: missing unique NVFP4 group")
            continue
        rows = {r["name"]: r for r in matched[0]["implementations"] if r["dtype"] == "nvfp4"}
        custom, lib = [timings(rows.get(name)).get("warm_graph_paired", {}) for name in (entry, "cuBLASLt NVFP4")]
        if (not all((r.get("protocol") == "paired_primed_v2" or
                     (r.get("protocol") == "paired_steady_v3" and r.get("warmup_ms", 0) >= 200))
                    and r.get("median_us", 0) > 0
                    and r.get("launches_per_sample", 0) > 0 for r in (custom, lib))
                or custom["protocol"] != lib["protocol"]
                or custom["launches_per_sample"] != lib["launches_per_sample"]):
            errors.append(f"{key}: missing qualified paired warm graph")
        elif lib["median_us"] / custom["median_us"] < 0.98:
            errors.append(f"{key} warm_graph_paired: {lib['median_us'] / custom['median_us']:.4f} < 0.98")
        serial = [timings(rows.get(name)).get("warm_graph", {}) for name in (entry, "cuBLASLt NVFP4")]
        if not all(r.get("protocol") == "serial_v1" and r.get("median_us", 0) > 0 for r in serial):
            errors.append(f"{key}: missing serial graph control")
        elif serial[1]["median_us"] / serial[0]["median_us"] < 0.98:
            errors.append(f"{key} warm_graph: {serial[1]['median_us'] / serial[0]['median_us']:.4f} < 0.98")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    frozen = Path(__file__).resolve().parents[1] / "artifacts" / "20261202T235033Z_gemm_gemm_v7_38d83f67"
    parser.add_argument("folder", type=Path, nargs="?", default=frozen, help="Archived run (default: frozen NVFP4 acceptance run)")
    parser.add_argument("--check", action="store_true", help="Check the six primary NVFP4 performance gates")
    parser.add_argument("--check-warm", action="store_true", help="Check all 13 warm graphs and the six cold gates")
    parser.add_argument("--warm", action="store_true", help="Select experimental candidates by measured warm graph latency")
    args = parser.parse_args()
    report(args.folder, args.check_warm or args.warm)
    if args.check or args.check_warm:
        errors = acceptance_errors(args.folder)
        if args.check_warm:
            errors.extend(warm_graph_errors(args.folder))
        print("\n" + ("\n".join(errors) if errors else "All requested timing gates passed."))
        raise SystemExit(bool(errors))
