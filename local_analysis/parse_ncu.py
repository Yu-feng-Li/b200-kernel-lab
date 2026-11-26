"""Read original .ncu-rep actions with NVIDIA's ncu_report module."""

import math
from collections import Counter
from pathlib import Path

from lab import ncu_report_path, read_json, save_json
from local_analysis.calc_metrics import B200_DENSE_FP4_TFLOPS, flops

COUNTERS = {
    "duration_ns": "gpu__time_duration.sum",
    "read_bytes": "dram__bytes_read.sum",
    "write_bytes": "dram__bytes_write.sum",
    "compute_sol": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "memory_sol": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_sol": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "l2_tex_read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "l2_tex_read_hits": "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "l2_read_sectors": "lts__t_sectors_op_read.sum",
    "l2_write_sectors": "lts__t_sectors_op_write.sum",
    "registers_per_thread": "launch__registers_per_thread",
    "shared_bytes_per_cta": "launch__shared_mem_per_block",
    "threads_per_cta": "launch__block_size",
    "cta_count": "launch__grid_size",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "tensor_active": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "xu_pipe_active": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm_active": "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "shared_wavefronts": "memory_l1_wavefronts_shared",
    "shared_wavefronts_excessive": "derived__memory_l1_wavefronts_shared_excessive",
    "register_spill_loads": "sass__inst_executed_register_spilling_mem_local_op_read",
    "register_spill_stores": "sass__inst_executed_register_spilling_mem_local_op_write",
}


def metric(action, name):
    try:
        value = action[name].value()
    except (KeyError, RuntimeError):
        return None
    return value if isinstance(value, (float, int)) and math.isfinite(value) else None


def long_scoreboard_sites(action):
    samples = action.metric_by_name("smsp__pcsamp_warps_issue_stalled_long_scoreboard")
    if samples is None or not samples.has_correlation_ids():
        return []
    addresses = samples.correlation_ids()
    sites = []
    for i in range(samples.num_instances()):
        count, pc = samples.value(i), addresses.value(i)
        if not count or pc is None:
            continue
        source = action.source_info(pc)
        sites.append(dict(
            pc=hex(pc), samples=count, instruction=action.sass_by_pc(pc),
            file=source.file_name() if source else None,
            line=source.line() if source else None,
        ))
    return sorted(sites, key=lambda item: item["samples"], reverse=True)[:8]


def load_actions(path):
    import ncu_report

    report = ncu_report.load_report(str(path.resolve()))
    for i in range(report.num_ranges()):
        group = report.range_by_idx(i)
        for j in range(group.num_actions()):
            action = group.action_by_idx(j)
            values = {key: metric(action, name) for key, name in COUNTERS.items()}
            stall_prefix = "smsp__warp_issue_stalled_"
            stall_suffix = "_per_warp_active.pct"
            stalls = []
            for name in action.metric_names():
                if name.startswith(stall_prefix) and name.endswith(stall_suffix):
                    value = metric(action, name)
                    if value is not None:
                        stalls.append(
                            dict(
                                name=name.removeprefix(stall_prefix).removesuffix(
                                    stall_suffix
                                ),
                                value=value,
                            )
                        )
            peak_names = (
                "dram__bytes.sum.peak_sustained_elapsed.per_second",
                "sm__ops_path_tensor_src_fp4_dst_fp32.sum.peak_sustained_elapsed.per_second",
                "derived__sm__ops_path_tensor_src_fp4_dst_fp32.sum.peak_sustained_elapsed.per_second",
            )
            peaks = {name: metric(action, name) for name in peak_names}
            state = action.nvtx_state()
            tags = [mark if isinstance(mark, str) else mark.name() for domain in state.domains()
                    for mark in state.domain_by_id(domain).push_pop_ranges()] if state else []
            yield dict(
                kernel=action.name(),
                counters=values,
                stalls=sorted(stalls, key=lambda item: -item["value"]),
                peaks=peaks,
                long_scoreboard_sites=long_scoreboard_sites(action),
                nvtx=tags,
            )


def apply_dense_fp4_peak(roofline, case):
    if "M" in case and case.get("dtype") in ("mxfp4", "nvfp4"):
        roofline.update(
            tensor_peak_tflops=B200_DENSE_FP4_TFLOPS,
            tensor_peak_source="B200 Dense FP4 标称峰值",
            dense_fp4_peak_pct=100 * roofline["tflops"] / B200_DENSE_FP4_TFLOPS,
        )


def parse(folder):
    folder = Path(folder)
    plan = read_json(folder / "plan.json")
    source = ncu_report_path(folder)
    if source is None:
        raise ValueError("没有找到 NCU 原始报告")
    rows = list(load_actions(source))
    if not rows or not any(row["counters"]["duration_ns"] for row in rows):
        raise ValueError("NCU 报告没有带有效执行时间的内核")
    case = plan["scenarios"][0]
    subject_path = folder / "ncu_subjects.json"
    subjects = read_json(subject_path) if subject_path.exists() else []
    if subjects and all(subject.get("nvtx") for subject in subjects):
        by_tag = {subject["nvtx"]: subject for subject in subjects}
        assignments = [[by_tag[tag] for tag in row["nvtx"] if tag in by_tag] for row in rows]
        if all(len(matches) == 1 for matches in assignments):
            participants = [matches[0] for matches in assignments]
            if {subject["nvtx"] for subject in participants} != set(by_tag):
                raise ValueError("部分 NCU 采集对象没有对应的 launch")
        elif all(not matches for matches in assignments) and len(subjects) == len(rows):
            participants = subjects
        else:
            raise ValueError("无法根据 NVTX 将 NCU launch 关联到采集对象")
    else:
        if subjects and len(subjects) != len(rows):
            raise ValueError("NCU launch count differs from participant count; cannot safely attribute metrics.")
        participants = subjects
    for row, subject in zip(rows, participants):
        row["stage"] = subject["name"]
        row["implementation"] = subject
    participant_counts = Counter(subject["name"] for subject in participants)
    split_k = len(rows) == 2 and "reduce_split_k" in rows[1]["kernel"]
    if split_k:
        rows[0]["stage"] = "Split-K 局部 GEMM"
        rows[1]["stage"] = "Split-K FP32 归约"
    for index, row in enumerate(rows):
        c = row["counters"]
        if c["duration_ns"] and c["read_bytes"] is not None and c["write_bytes"] is not None:
            traffic = c["read_bytes"] + c["write_bytes"]
            # Bytes / ns has the same numerical value as decimal GB/s.
            c["dram_gbps"] = traffic / c["duration_ns"]
            implementation = row.get("implementation")
            single_launch = (
                participant_counts[implementation["name"]] == 1 if implementation
                else len(rows) == 1 or (split_k and index == 0)
            )
            if traffic > 0 and single_launch:
                workload = dict(case, dtype=implementation["dtype"]) if implementation else case
                work = flops(workload)
                row["roofline"] = dict(
                    intensity=work / traffic,
                    tflops=work / c["duration_ns"] / 1000,
                    dram_peak_gbps=(
                        row["peaks"][
                            "dram__bytes.sum.peak_sustained_elapsed.per_second"
                        ]
                        or 0
                    )
                    / 1e9
                    or None,
                    tensor_peak_tflops=next(
                        (
                            v / 1e12
                            for k, v in row["peaks"].items()
                            if "tensor" in k and v
                        ),
                        None,
                    ),
                    work="逻辑 FLOP，排除填充",
                    traffic="NCU 实测 DRAM 读写总字节数",
                )
                apply_dense_fp4_peak(row["roofline"], workload)
    result = dict(parser="NVIDIA ncu_report", source=source.name, actions=rows)
    save_json(folder / "ncu_metrics.json", result)
    keys = ("duration_ns", "compute_sol", "dram_sol", "l2_hit", "tensor_active", "occupancy")
    save_json(folder / "ncu_summary.json", dict(source="ncu_metrics.json", launches=[
        dict(name=row.get("stage", row["kernel"]), kernel=row["kernel"],
             **{key: row["counters"][key] for key in keys}, top_stalls=row["stalls"][:5])
        for row in rows
    ]))
    print(f"NCU 解析 {len(rows)} 次内核启动")
    return result
