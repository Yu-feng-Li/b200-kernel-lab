"""Prepare references and time a single batched benchmark on B200."""

import re
import subprocess
import sys
import traceback
from pathlib import Path
from time import monotonic

from lab import read_json, save_json
from lab.errors import ValidationFailure
from modal_runner.image import app, attention_app, attention_image, gpu, grouped_app, grouped_image, volume
from modal_runner.timing import distinct_inputs, measure
from modal_runner.worker import initialize, load_kernel, prepare, verify


def screen_lt(launch, x, ref, policy, path):
    """Capture validated algorithms separately. Only replays enter the interleaved screen."""
    from statistics import median
    import torch
    from lab.errors import Unavailable
    from modal_runner.timing import capture_sequence, event_samples, warm_graph_replays

    rows, valid, graphs = [], [], []
    repeats = 32
    for rank in range(1, launch.layout["returned"] + 1):
        row = dict(rank=rank)
        rows.append(row)
        try:
            row.update(launch.select(rank))
            x.out.fill_(float("nan"))
            row["max_abs_error"] = verify(launch(), ref, "gemm")
            graphs.append(capture_sequence(torch, (launch,) * repeats))
            valid.append(row)
        except (Unavailable, ValidationFailure, RuntimeError) as exc:
            row["reason"] = str(exc)
            torch.cuda.synchronize()
    save_json(path, rows)
    if not valid:
        raise Unavailable(f"No validated heuristic, see {path.name}")
    replays = [graph.replay for graph in graphs]
    warm_graph_replays(torch, replays)
    groups = event_samples(torch, [(r,) for r in replays], dict(policy, samples=15, seed=73), prime=replays)
    for row, samples in zip(valid, groups):
        row["samples_us"] = [v / repeats for v in samples]
    winner = min(valid, key=lambda r: median(r["samples_us"]))
    launch.select(winner["rank"])
    launch.layout.update(screen=rows, screen_repeats=repeats)
    save_json(path, rows)


def benchmark(folder, plan):
    import torch

    results, empty_cases = [], []
    policy = plan["benchmark_policy"]
    flush = torch.zeros(policy["l2_flush_bytes"], device="cuda", dtype=torch.uint8)
    op = plan["op"]
    from lab.errors import Unavailable

    if op == "gemm":
        from baselines.gemm_baselines import baselines_for
    else:
        from baselines.attn_baselines import BASELINES

    build_user = load_kernel(folder) if plan["custom"] else None
    for case in plan["scenarios"]:
        case_dtype = case["dtype"] if op == "gemm" else "custom"
        print(f"{case['id']} · {case_dtype}", flush=True)
        compact = op == "gemm" and (
            getattr(build_user, "compact_inputs", False)
        )
        inputs, ref = prepare(op, case, compact=compact)
        padded = inputs
        if compact and "M_list" not in case:
            padded = inputs.padded_k((case["K"] + 255) // 256 * 256)
        baseline = baselines_for(case) if op == "gemm" else BASELINES
        if case.get("operation") == "decode_layer":
            baseline = []
        filters = [part.casefold() for part in plan.get("baseline_filters", ())]
        if filters:
            baseline = [entry for entry in baseline if any(part in entry[0].casefold() for part in filters)]
        user = [(plan["kernel"], "研发", case_dtype, build_user)] if build_user else []
        candidate_filters = [pattern.casefold() for pattern in plan.get("candidate_filters", ())]
        user.extend(
            (name, "对照实现", case_dtype, build)
            for name, build in getattr(build_user, "comparisons", ())
            if not candidate_filters or any(pattern in name.casefold() for pattern in candidate_filters)
        )
        ready, skipped, failed = [], [], []
        slots = {}
        independent = {}
        for name, kind, dtype, build in [*user, *baseline]:
            reason = plan.get("rejected_layouts", {}).get(case["id"], {}).get(name)
            if reason:
                skipped.append(dict(name=name, reason=reason))
                continue
            print(f"  {name}", flush=True)
            metrics = {} if op == "attn" else None
            try:
                label = re.sub(r"[^a-zA-Z0-9_-]", "-", name)
                operands = inputs if getattr(build, "compact_inputs", False) else padded
                binary_dir = folder / "binaries" / case["id"] / dtype / label
                if plan.get("tune_lt") and name == "cuBLASLt NVFP4":
                    from baselines.gemm_baselines import cublaslt
                    operands = inputs
                    try:
                        launch = cublaslt(case, operands, binary_dir, bits=4, limit=32)
                    except Unavailable as exc:
                        if inputs.k_storage == padded.k_storage:
                            raise
                        skipped.append(dict(name=name + " compact", reason=str(exc)))
                        operands = padded
                        launch = cublaslt(case, operands, binary_dir, bits=4, limit=32)
                    screen_lt(launch, operands, ref, policy, folder / (case["id"] + "_screen.json"))
                else:
                    launch = build(case, operands, binary_dir)
                if op == "gemm":
                    inputs.out.fill_(float("nan"))
                validation = getattr(launch, "validation", {})
                output = launch()
                precision_failures = []
                try:
                    error = verify(output, ref, op, metrics=metrics, **validation)
                except ValidationFailure as exc:
                    precision_failures.append(str(exc))
                if hasattr(launch, "independent_reference"):
                    key, create_reference = launch.independent_reference
                    if key not in independent:
                        independent[key] = create_reference()
                    quantized = {}
                    try:
                        verify(output, independent[key], op, atol=0.005, rtol=0.01,
                               relative_l2=0.0002, metrics=quantized)
                    except ValidationFailure as exc:
                        precision_failures.append(f"独立量化参考：{exc}")
                    metrics["independent_quantized"] = quantized
                if precision_failures:
                    raise ValidationFailure(" / ".join(precision_failures))
                if getattr(launch, "layout", {}).get("pdl"):
                    metrics = dict(metrics or {}, pdl_order=verify_pdl_order(launch, operands, ref))
                if hasattr(launch, "verify_selection"):
                    metrics.update(launch.verify_selection())
            except Unavailable as exc:
                skipped.append(dict(name=name, reason=str(exc)))
                continue
            except ValidationFailure as exc:
                failed.append(dict(name=name, reason=str(exc), validation=metrics))
                continue
            except Exception as exc:
                traceback.print_exc()
                failed.append(dict(name=name, reason=f"{type(exc).__name__}: {exc}", validation=metrics))
                # Stop if a failed launch left the CUDA context unusable.
                torch.cuda.synchronize()
                continue
            row = dict(name=name, kind=kind, dtype=getattr(launch, "dtype", dtype), max_abs_error=error)
            if "M_list" in case:
                row["expert_validation"] = [
                    dict(rows=expert.shape[0], max_abs_error=float((expert.float() - truth).abs().max()))
                    for expert, truth in zip(output.split(case["M_list"]), ref.split(case["M_list"]))
                ]
            if metrics:
                row.update(metrics)
            if validation:
                row["validation"] = validation
            def prepare_slot(index, build=build, operands=operands, directory=binary_dir, launch=launch):
                key = id(operands), index
                if key not in slots:
                    slots[key] = distinct_inputs(operands)
                if hasattr(launch, "with_inputs"):
                    return launch.with_inputs(slots[key])
                return build(case, slots[key], directory / "cold-slots" / str(index))

            ready.append((row, launch, prepare_slot))
        if not ready:
            results.append(dict(scenario=case, implementations=[], skipped=skipped, failed=failed))
            save_json(folder / "bench.json", results)
            empty_cases.append(f"{case['id']} ({case_dtype})")
            continue
        paired_graph = (op == "gemm" and (case_dtype == "nvfp4" or "M_list" in case)) or (
            op == "attn" and case.get("kv_dtype") == "fp8"
        )
        telemetry = measure(ready, flush, policy, paired_graph=paired_graph,
                            require_slots=op == "attn" and case.get("kv_dtype") == "fp8"
                            and case["operation"] == "attention")
        rows = []
        for row, launch, _ in ready:
            row["k_storage"] = (
                getattr(padded, "k_storage", None)
                if row["dtype"] in ("mxfp4", "mxfp8", "nvfp4")
                else None
            )
            row["m_storage"] = (
                getattr(inputs, "m_storage", None) if row["kind"] == "研发" else None
            )
            row.update(getattr(launch, "layout", {}))
            rows.append(row)
        results.append(dict(scenario=case, implementations=rows, skipped=skipped, failed=failed,
                            telemetry=telemetry))
        save_json(folder / "bench.json", results)
        del ready, rows, inputs, ref
    if empty_cases:
        raise ValueError("没有可用实现的场景：" + ", ".join(empty_cases))


def verify_pdl_order(launch, operands, reference):
    """Replay opposite writers to one output before accepting an overlapping launch."""
    from dataclasses import replace

    import torch

    from modal_runner.timing import capture_sequence

    zero_launch = launch.with_inputs(replace(operands, a=torch.zeros_like(operands.a)))
    for sequence, expected in (((launch, zero_launch), torch.zeros_like(reference)), ((zero_launch, launch), reference)):
        graph = capture_sequence(torch, sequence)
        for _ in range(4):
            graph.replay()
            verify(operands.out, expected, "gemm")
    return "same output, opposite writers, both graph orders, 4 replays each"


def probe_candidate(folder, index):
    """Probe experimental launch layouts in an independent CUDA context."""
    plan = read_json(folder / "plan.json")
    name, builder = load_kernel(folder).comparisons[index]
    results = {}
    for case in plan["scenarios"]:
        from lab.errors import Unavailable

        try:
            inputs, reference = prepare("gemm", case, compact=True)
            launch = builder(case, inputs, folder / "probes" / str(index) / case["id"])
            inputs.out.fill_(float("nan"))
            verify(launch(), reference, "gemm")
            results[case["id"]] = None
        except Unavailable as exc:
            results[case["id"]] = str(exc)
        except Exception as exc:
            results[case["id"]] = f"{type(exc).__name__}: {exc}"
            save_json(folder / f"probe_{index}.json", results)
            print(f"{name}: {results}", flush=True)
            # Device faults can invalidate all subsequent launches in this process.
            return
        save_json(folder / f"probe_{index}.json", results)


def probe_layouts(folder, plan):
    rejected = {}
    for index, (name, builder) in enumerate(getattr(load_kernel(folder), "comparisons", ())):
        if not getattr(builder, "probe_layout", False):
            continue
        log = folder / f"probe_{index}.log"
        with log.open("w") as output:
            try:
                proc = subprocess.run([sys.executable, "-m", "modal_runner.remote_bench", str(folder), str(index)],
                                      stdout=output, stderr=subprocess.STDOUT, timeout=60)
                termination = f"exit {proc.returncode}"
            except subprocess.TimeoutExpired:
                termination = "60s timeout"
        path = folder / f"probe_{index}.json"
        checked = read_json(path) if path.exists() else {}
        for case in plan["scenarios"]:
            reason = checked.get(case["id"], f"Probe stopped before validation ({termination}, {log.name})")
            if reason:
                rejected.setdefault(case["id"], {})[name] = reason
    return rejected


def capture_after_bench(folder, plan, source):
    from modal_runner.remote_profile import capture, case_profile

    results = {r["scenario"]["id"]: r for r in read_json(folder / "bench.json")}
    errors = []
    for case in plan["scenarios"]:
        key = case["id"]
        tools = [t for t in ("ncu", "iket") if key in plan.get(t + "_after", [])]
        if not tools:
            continue
        rows = {r["name"]: r for r in results[key]["implementations"]}
        if plan["kernel"] not in rows:
            errors.append(key + ": primary failed")
            continue
        config = dict(plan, tools=tools)
        if "ncu" in tools:
            label = "cuBLASLt NVFP4"
            if label in rows:
                config["profile_baselines"] = [dict(dtype="nvfp4", name=label)]
                if plan.get("tune_lt"):
                    config["selected_lt"] = {k: rows[label][k] for k in
                                             ("heuristic_rank", "algo_id", "workspace_bytes", "k_storage")}
            else:
                errors.append(key + ": missing cuBLASLt")
        target, child = case_profile(folder, config, source, case)
        for tool in tools:
            print(f"{key}: {tool}", flush=True)
            try:
                capture(target, tool, child)
            except Exception as exc:
                errors.append(f"{key} {tool}: {exc}")
    if errors:
        raise RuntimeError(" / ".join(errors))


def regression_batch(folder, plan, source):
    """Preserve other cases and profiles if a holdout poisons its CUDA context."""
    if plan.get("tune_lt") or plan.get("iket_after"):
        benchmark(folder, plan)
        volume.commit()
        capture_after_bench(folder, plan, source)
        if plan.get("tune_lt"):
            for group in read_json(folder / "bench.json"):
                measured = {row["name"] for row in group["implementations"]
                            if row.get("timing_modes", {}).get("warm_graph_paired", {}).get("samples_us")}
                if not {plan["kernel"], "cuBLASLt NVFP4"} <= measured:
                    raise RuntimeError(f"{group['scenario']['id']}: incomplete tuned pair, see bench.json")
        return
    if not plan.get("ncu_after"):
        benchmark(folder, plan)
        return
    groups, failures = [], []
    for case in plan["scenarios"]:
        target = folder / "cases" / case["id"]
        target.mkdir(parents=True)
        child = dict(plan, scenarios=[case])
        save_json(target / "plan.json", child)
        (target / "kernel.py").write_bytes(source)
        with (target / "bench.log").open("w") as log:
            proc = subprocess.run([sys.executable, "-m", "modal_runner.remote_bench", str(target), "bench"],
                                  stdout=log, stderr=subprocess.STDOUT)
        result = target / "bench.json"
        if result.exists():
            groups.extend(read_json(result))
        if proc.returncode or not result.exists():
            message = f"Worker process failed; see cases/{case['id']}/bench.log"
            failures.append(message)
            if not result.exists():
                groups.append(dict(scenario=case, implementations=[], skipped=[],
                                   failed=[dict(name=plan["kernel"], reason=message)]))
        save_json(folder / "bench.json", groups)
    capture_after_bench(folder, plan, source)
    if failures:
        raise RuntimeError(" / ".join(failures))


def execute_bench(plan, source):
    folder = Path("/data") / plan["id"]
    started = monotonic()
    try:
        initialize(folder, plan, source)
        if plan["custom"] and plan["op"] == "gemm":
            plan = dict(plan, rejected_layouts=probe_layouts(folder, plan))
        regression_batch(folder, plan, source)
        save_json(folder / "status.json", {"state": "passed"})
    except Exception as exc:
        save_json(folder / "status.json", {"state": "failed", "error": str(exc)})
        traceback.print_exc()
        raise RuntimeError(str(exc)) from None
    finally:
        save_json(folder / "execution.json", dict(worker_seconds=monotonic() - started))
        volume.commit()


@app.function(**gpu)
def remote_bench(plan, source):
    execute_bench(plan, source)



@grouped_app.function(**{**gpu, "image": grouped_image})
def remote_grouped_bench(plan, source):
    execute_bench(plan, source)


@attention_app.function(**{**gpu, "image": attention_image})
def remote_attention_bench(plan, source):
    execute_bench(plan, source)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2] == "bench":
        benchmark(folder, read_json(folder / "plan.json"))
    else:
        probe_candidate(folder, int(sys.argv[2]))
