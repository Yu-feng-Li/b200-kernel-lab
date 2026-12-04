"""CUDA Event sampling policies. CUDA dependencies are loaded on the worker."""

from dataclasses import fields, is_dataclass, replace
from kernels.common.graphs import capture_sequence
from math import ceil
import random
from statistics import median
import subprocess


TARGET_US = 240.0
MIN_GROUP_US = 200.0
MAX_SLOTS = 128


def hardware_sample():
    command = [
        "nvidia-smi",
        "--query-gpu=clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    keys = ("sm_clock_mhz", "mem_clock_mhz", "power_w", "temp_c")
    try:
        output = subprocess.check_output(command, timeout=5, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return dict.fromkeys(keys)
    values = dict.fromkeys(keys)
    for key, value in zip(keys, output.splitlines()[0].split(",")) if output.strip() else ():
        try:
            values[key] = float(value)
        except ValueError:
            pass
    return values


def thermal_warmup(torch, duration_ms=200):
    a = torch.ones((2048, 2048), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(a)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    elapsed = 0.0
    while elapsed < duration_ms:
        for _ in range(128):
            torch.mm(a, a, out=out)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
    return elapsed


def distinct_inputs(inputs):
    """Clone inputs into new addresses and retain the explicitly shared views."""
    import torch

    attributes = (
        {field.name: getattr(inputs, field.name) for field in fields(inputs)}
        if is_dataclass(inputs) else vars(inputs)
    )
    clones = {}
    shared = {}
    for name, value in attributes.items():
        if name == "out" and "native_out" in attributes:
            continue
        if isinstance(value, torch.Tensor):
            identity = id(value)
            if identity not in shared:
                shared[identity] = value.clone(memory_format=torch.preserve_format)
            value = shared[identity]
        elif name == "experts":
            value = tuple(distinct_inputs(expert) for expert in value)
        clones[name] = value
    if "native_out" in clones:
        clones["out"] = clones["native_out"][: attributes["out"].shape[0]]
    return replace(inputs, **clones) if is_dataclass(inputs) else type(inputs)(**clones)


def slot_count(sample_us):
    if sample_us <= 0:
        raise ValueError("Expected a positive CUDA Event sample")
    # A graph can remove host dispatch gaps present in the initial single-launch samples.
    return min(MAX_SLOTS, max(2, ceil(TARGET_US / (sample_us * 0.55))))


def event_samples(torch, timings, policy, flush=None, prime=None):
    """Each timing is an already built ordered sequence of CUDA launches."""
    events = [
        [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
         for _ in range(policy["samples"])]
        for _ in timings
    ]
    order = list(range(len(timings)))
    rng = random.Random(policy["seed"])
    for sample in range(policy["samples"]):
        rng.shuffle(order)
        for index in order:
            if flush is not None:
                flush.add_(1)
            if prime is not None:
                prime[index]()
            start, end = events[index][sample]
            start.record()
            for launch in timings[index]:
                launch()
            end.record()
    torch.cuda.synchronize()
    return [[start.elapsed_time(end) * 1000 for start, end in pairs] for pairs in events]


def measure_serial_graphs(torch, ready, originals, policy):
    for (row, launch, _), samples in zip(ready, originals):
        count = slot_count(median(samples))
        try:
            graph = capture_sequence(torch, (launch,) * count)
            graph.replay()
            totals = event_samples(torch, [(graph.replay,)], policy)[0]
            row["timing_modes"]["warm_graph"] = dict(
                protocol="serial_v1", launches_per_sample=count, group_samples_us=totals,
                samples_us=[us / count for us in totals])
        except RuntimeError as exc:
            row["timing_modes"]["warm_graph"] = {"unavailable": str(exc)}


def warm_graph_replays(torch, replays, duration_ms=200):
    """Warm the measured workload after capture and before collecting paired events."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    elapsed = 0.0
    while elapsed < duration_ms:
        for _ in range(4):
            for replay in replays:
                replay()
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
    return elapsed


def measure_warm_graphs(torch, ready, originals, policy):
    # Equal graph lengths avoid assigning different launch overheads to the pair.
    count = slot_count(median([median(samples) for samples in originals]))
    graphs, rows = [], []
    for row, launch, _ in ready:
        try:
            graphs.append(capture_sequence(torch, (launch,) * count))
            rows.append(row)
        except RuntimeError as exc:
            row["timing_modes"]["warm_graph_paired"] = {"unavailable": str(exc)}
    replays = [graph.replay for graph in graphs]
    if not replays:
        return
    warmup_ms = warm_graph_replays(torch, replays)
    samples = event_samples(torch, [(replay,) for replay in replays], policy, prime=replays)
    for row, group in zip(rows, samples):
        row["timing_modes"]["warm_graph_paired"] = dict(
            protocol="paired_steady_v3", warmup_ms=warmup_ms, launches_per_sample=count, group_samples_us=group,
            samples_us=[value / count for value in group],
        )


def slot_sequence_samples(torch, sequences, policy, flush):
    try:
        captures = [capture_sequence(torch, group) for group in sequences]
    except RuntimeError as exc:
        print(f"轮转 CUDA Graph 未启用，回退到顺序提交：{exc}", flush=True)
        return event_samples(torch, sequences, policy, flush), "eager"
    groups = [(capture.replay,) for capture in captures]
    return event_samples(torch, groups, policy, flush), "cuda_graph"


def measure(ready, flush, policy, *, paired_graph=False, require_slots=False):
    import torch

    warmup_ms = thermal_warmup(torch)
    for _, launch, _ in ready:
        for _ in range(policy["warmup"]):
            launch()
    torch.cuda.synchronize()
    before = hardware_sample()
    originals = event_samples(torch, [(launch,) for _, launch, _ in ready], policy, flush)
    after = hardware_sample()
    fast = []
    for (row, launch, build_slot), samples in zip(ready, originals):
        if min(samples) <= 0:
            raise ValueError(f"{row['name']} 的 CUDA Events 返回了无效耗时")
        row["timing_modes"] = {"cold_single": dict(launches_per_sample=1, samples_us=samples)}
        row["timing_medium"] = "cold_single"
        row["samples_us"] = samples
        if policy.get("timing", "single") != "single" and (require_slots or median(samples) < 50):
            fast.append((row, launch, build_slot, slot_count(median(samples))))
    if fast:
        # Build descriptors and capture distinct addresses before the timed ranges.
        sequences = [[launch, *(build_slot(slot) for slot in range(1, count))]
                     for _, launch, build_slot, count in fast]
        slot_before = hardware_sample()
        totals, submission = slot_sequence_samples(torch, sequences, policy, flush)
        resized = False
        for (_, _, build_slot, _), sequence, group in zip(fast, sequences, totals):
            duration = median(group)
            if 0 < duration < MIN_GROUP_US:
                old_count = len(sequence)
                new_count = min(MAX_SLOTS, ceil(old_count * TARGET_US / duration))
                if new_count > old_count:
                    sequence.extend(build_slot(slot) for slot in range(old_count, new_count))
                    resized = True
        if resized:
            totals, submission = slot_sequence_samples(torch, sequences, policy, flush)
        slot_after = hardware_sample()
        # A speedup table must use the same timing mode for every eligible implementation.
        comparable = len(fast) == len(ready) and all(median(group) >= MIN_GROUP_US for group in totals)
        for (row, _, _, _), sequence, group in zip(fast, sequences, totals):
            count = len(sequence)
            samples = [value / count for value in group]
            row["timing_modes"]["cold_slots"] = dict(
                launches_per_sample=count, group_samples_us=group, samples_us=samples,
                reaches_target=median(group) >= MIN_GROUP_US, submission=submission,
            )
            if comparable:
                row["timing_medium"], row["samples_us"] = "cold_slots", samples
    else:
        slot_before = slot_after = None
    if policy.get("timing") == "graph":
        if ready:
            measure_serial_graphs(torch, ready, originals, policy)
            if paired_graph:
                measure_warm_graphs(torch, ready, originals, policy)
    return dict(thermal_warmup_ms=warmup_ms, before=before, after=after,
                cold_slots_before=slot_before, cold_slots_after=slot_after)
