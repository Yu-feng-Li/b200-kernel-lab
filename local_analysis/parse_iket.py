"""Open the original GPU trace with the official Perfetto Trace Processor."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import math

from lab import read_json, save_json


def covered_ns(intervals):
    total = 0
    end = None
    for start, stop in sorted(intervals):
        total += max(0, stop - (start if end is None else max(start, end)))
        end = stop if end is None else max(end, stop)
    return total


def attention_overlap(tp):
    """Measure simultaneous issue and softmax intervals within each CTA."""
    query = """
        SELECT cta.id AS cta_id, s.name, s.ts, s.dur
        FROM slice s
        JOIN track phase ON phase.id = s.track_id
        JOIN track warp ON warp.id = phase.parent_id
        JOIN track cta ON cta.id = warp.parent_id
        WHERE cta.name GLOB 'CTA(*)' AND s.dur > 0
          AND s.name IN ('softmax_quantize_p', 'qk_mma', 'pv_mma')
    """
    by_cta = defaultdict(lambda: defaultdict(list))
    for row in tp.query(query):
        by_cta[row.cta_id][row.name].append((row.ts, row.ts + row.dur))
    result = {}
    for name in ("qk_mma", "pv_mma"):
        count = overlapping = issue_ns = overlap_ns = 0
        for phases in by_cta.values():
            for start, stop in phases[name]:
                duration = covered_ns(
                    (max(start, left), min(stop, right))
                    for left, right in phases["softmax_quantize_p"]
                    if start < right and left < stop
                )
                count += 1
                overlapping += duration > 0
                issue_ns += stop - start
                overlap_ns += duration
        if count:
            result[name] = dict(
                intervals=count, overlapping_intervals=overlapping,
                issue_ns=issue_ns, overlap_ns=overlap_ns,
                overlap_pct=100 * overlap_ns / issue_ns,
            )
    return result


def parse(folder):
    from perfetto.trace_processor import TraceProcessor

    folder = Path(folder)
    phase_names = set(read_json(folder / "iket.trace.json")["stringTable"])
    phases, waits, tracks = defaultdict(list), defaultdict(list), defaultdict(list)
    with TraceProcessor(trace=str((folder / "iket.pftrace").resolve())) as tp:
        query = "SELECT name, track_id, ts, dur FROM slice WHERE dur > 0 ORDER BY ts"
        for row in tp.query(query):
            if row.name not in phase_names:
                continue
            phases[row.name].append(row.dur)
            interval = (row.ts, row.ts + row.dur)
            tracks[row.track_id].append(interval)
            if row.name.startswith("wait_"):
                waits[row.track_id].append(interval)
        overlap = attention_overlap(tp) if "softmax_quantize_p" in phases else {}
    if not phases:
        raise ValueError("Perfetto 未找到 IKET 阶段，检查轨迹文件与打点名称")
    total = sum(sum(durations) for durations in phases.values())
    rows = []
    for name, durations in phases.items():
        durations.sort()
        rows.append(
            dict(
                name=name,
                count=len(durations),
                median_ns=median(durations),
                p95_ns=durations[math.ceil(0.95 * len(durations)) - 1],
                max_ns=durations[-1],
                sum_ns=sum(durations),
                share_pct=sum(durations) / total * 100,
            )
        )
    observed = sum(covered_ns(v) for v in tracks.values())
    wait_ns = sum(covered_ns(v) for v in waits.values())
    result = dict(
        parser="Perfetto Trace Processor",
        source="iket.pftrace",
        phases=sorted(rows, key=lambda row: -row["sum_ns"]),
        observed_track_ns=observed,
        wait_track_ns=wait_ns,
        wait_share_pct=100 * wait_ns / observed if observed else None,
        denominator="各轨道已记录阶段区间的并集之和。同步等待由 wait_* 阶段定义。",
    )
    if overlap:
        result["mma_issue_softmax_overlap"] = overlap
    save_json(folder / "iket_stats.json", result)
    print(
        f"IKET 解析 {sum(x['count'] for x in rows)} 个区间，等待占已记录轨道时间 {result['wait_share_pct']:.1f}%"
    )
    return result
