import { byId, panel, esc, number, pct, errorNumber, dtypeLabel, labels, empty, kpi, card, bars, cell, table, chartBox, plot } from "./ui.js";

const fastest = (rows, mode) => rows.reduce((best, row) => {
  const timing = readTiming(row, mode);
  return timing && (!best || timing.median_us < readTiming(best, mode).median_us) ? row : best;
}, null);
const inputs = {
  pointer_array: "逐专家指针数组", compact: "紧凑 K", prepacked: "计时前补齐", tma_oob: "TMA 越界补零",
  online_activation_pad: "计时内补齐激活", split_k: "Split-K，含 FP32 归约",
};

export function readTiming(row, mode = "primary") {
  if (!row) return null;
  const primary = row.timing_medium || "cold_single";
  const name = mode === "primary" ? primary : mode;
  let key = mode;
  if (row.timing_modes?.warm_graph?.protocol === "paired_primed_v2") {
    if (mode === "warm_graph") key = "warm_graph_serial";
    if (mode === "warm_graph_paired") key = "warm_graph";
  }
  const source = mode === "primary" ? row : row.timing_modes?.[key] || (mode === primary ? row : null);
  return source && Number.isFinite(source.median_us) && source.median_us > 0 ? { ...source, mode: name } : null;
}

export function speedup(row, reference, mode) {
  const current = readTiming(row, mode);
  const baseline = readTiming(reference, mode);
  return current && baseline && current.mode === baseline.mode ? baseline.median_us / current.median_us : null;
}

function baselineCandidates(group) {
  return group.implementations.filter((row) =>
    row.kind !== "研发" && (!group.scenario.dtype || row.dtype === group.scenario.dtype));
}

const isLibrary = (row) => row.kind !== "对照实现" || /^(FlashInfer|Layer · shared)/.test(row.name);

export function benchSelection(groups, options) {
  const formats = [...new Set(groups.map((group) => group.scenario.dtype).filter(Boolean))];
  const format = formats.includes(options.format) ? options.format : formats[0] || "";
  const variants = groups.filter((group) => !format || group.scenario.dtype === format);
  const group = variants.find(({ scenario }) => scenario.id === options.variant) || variants[0];
  if (!group) return { formats, variants, group };
  const rows = group.implementations || [];
  const modes = ["primary", ...["cold_single", "cold_slots", "warm_graph", "warm_graph_paired"].filter((mode) => rows.some((row) => readTiming(row, mode)))];
  const mode = modes.includes(options.timing) ? options.timing : "primary";
  const candidates = baselineCandidates(group);
  const explicit = candidates.find((row) => row.name === options.baseline);
  const primary = group.scenario.M_list ? fastest(rows.filter(row => ["研发","对照实现"].includes(row.kind) && row.dtype===format),mode)
    : rows.find((row) => row.kind === "研发");
  const referencePool = candidates.filter((row) => {
    const timing = readTiming(row, mode);
    const primaryTiming = readTiming(primary, mode);
    return timing && (!primaryTiming || timing.mode === primaryTiming.mode);
  });
  const libraries = referencePool.filter(isLibrary);
  const fp8 = group.scenario.kv_dtype === "fp8";
  const pool = fp8 ? libraries.filter(row => row.dtype.includes("fp8") || row.dtype.includes("e4m3"))
                   : libraries.length ? libraries : referencePool;
  const native = group.scenario.M_list
    ? pool.filter(row => ["cutlass_kGrouped", "flashinfer_cudnn"].includes(row.backend)) : [];
  const reference = explicit || fastest(native.length ? native : pool, mode);
  return { formats, format, variants, group, rows, modes, mode, candidates, baseline: explicit?.name || "", reference, primary };
}

export function variantLabel(scenario) {
  if (scenario.sweep) return `Batch ${scenario.B} · ${number(scenario.S_kv, 0)} 个 KV`;
  return ({ packed: "默认分布", gaussian: "Gaussian", outlier: "Outlier" })[scenario.distribution] || "默认形状";
}

function rate(row, timing, field) {
  return Number.isFinite(row[field]) && Number.isFinite(row.median_us) && timing
    ? row[field] * row.median_us / timing.median_us : null;
}
function ratioLabel(ratio) { return Number.isFinite(ratio) ? `${number(ratio, 3)}×` : "—"; }

function excluded(group) {
  const failed = group.failed || [];
  const skipped = group.skipped || [];
  if (!failed.length && !skipped.length) return "";
  const failureTable = failed.length ? `<details class="block" open><summary>校验或编译失败 · ${failed.length}</summary>
    ${table(["实现", "原因", "最大绝对误差", "相对 L2", "Cosine"], failed.map((row) => [
      cell(row.name, "", "name"), row.reason, errorNumber(row.validation?.max_abs_error),
      pct(Number.isFinite(row.validation?.relative_l2_error) ? row.validation.relative_l2_error * 100 : null, 3),
      number(row.validation?.cosine_similarity, 7),
    ]), { numeric: [2, 3, 4] })}</details>` : "";
  const skipTable = skipped.length ? `<details class="block"><summary>未参与比较 · ${skipped.length}</summary>
    ${table(["实现", "原因"], skipped.map((row) => [cell(row.name, "", "name"), row.reason]))}</details>` : "";
  return card("校验与跳过记录", failed.length && !group.implementations.length ? "本组没有通过门限的计时样本" : "", failureTable + skipTable);
}

function benchmarkDetails(group) {
  const rows = group.implementations;
  const detail = table(["实现", "物理 M / K", "Tile / Cluster", "流水线", "最大绝对误差", "相对 L2", "Cosine"], rows.map((row) => {
    const shape = [row.m_storage, row.k_storage].some(Number.isFinite)
      ? `${number(row.m_storage, 0)} / ${number(row.k_storage, 0)}` : "—";
    const tile = [row.tile?.join("×"), row.cluster?.join("×")].filter(Boolean).join(" / ") || "—";
    const stages = [row.ab_stages && `AB ${row.ab_stages}`, row.acc_stages && `ACC ${row.acc_stages}`,
      row.kv_stages && `KV ${row.kv_stages}`, row.splits > 1 && `Split ${row.splits}`].filter(Boolean).join(" · ") || "—";
    const layout = [inputs[row.input_policy], row.output_compaction === "index_select" && "含输出压紧"]
      .filter(Boolean).join(" · ");
    return [cell(row.name, layout, "name"), shape, tile, stages, errorNumber(row.max_abs_error),
      pct(Number.isFinite(row.relative_l2_error) ? row.relative_l2_error * 100 : null, 3), number(row.cosine_similarity, 7)];
  }), { numeric: [1, 4, 5, 6] });
  const clocks = group.telemetry;
  const telemetryRows = clocks ? [["采样前", clocks.before], ["采样后", clocks.after],
    ["轮转前", clocks.cold_slots_before], ["轮转后", clocks.cold_slots_after]].filter(([, data]) => data) : [];
  const telemetry = telemetryRows.length ? `<details class="block"><summary>GPU 遥测与轮转开销</summary>${table(
    ["阶段", "SM MHz", "显存 MHz", "功耗 W", "温度 °C"], telemetryRows.map(([name, data]) => [
      name, number(data.sm_clock_mhz, 0), number(data.mem_clock_mhz, 0), number(data.power_w), number(data.temp_c),
    ]), { numeric: [1, 2, 3, 4] },
  )}${rows.some((r) => r.timing_modes?.cold_slots) ? table(["实现", "槽位", "组中位数 µs", "提交方式"],
    rows.filter((r) => r.timing_modes?.cold_slots).map((r) => {
      const mode = r.timing_modes.cold_slots;
      return [r.name, mode.launches_per_sample, number(mode.median_us * mode.launches_per_sample), mode.submission || "顺序"];
    }), { numeric: [1, 2] }) : ""}</details>` : "";
  const experts = rows.filter((row) => Array.isArray(row.expert_validation));
  return card("实验细节", "", `<details class="block"><summary>布局与数值校验</summary>${detail}</details>${telemetry}
    ${experts.length ? `<details class="block"><summary>逐专家误差</summary>${table(
      ["实现", "专家", "逻辑 M", "最大绝对误差"], experts.flatMap((row) => row.expert_validation.map((expert, index) =>
        [row.name, index, expert.rows, errorNumber(expert.max_abs_error)])),
      { numeric: [1, 2, 3] },
    )}</details>` : ""}`);
}

function sampleSeries(rows, mode) {
  return rows.flatMap((row) => {
    const timing = readTiming(row, mode);
    return timing?.samples_us?.length ? [{
      name: row.name, type: "line", showSymbol: false, lineStyle: { width: 2 }, data: timing.samples_us,
    }] : [];
  });
}

export function renderBench({ group, rows, mode, reference, primary, variants }) {
  if (!group) {
    panel.innerHTML = empty("本批次没有性能摘要", "可在原始产物中检查 bench.json，或选择其他批次。");
    return;
  }
  const exclusions = excluded(group);
  if (!rows.length) {
    panel.innerHTML = (exclusions || empty("没有可用的计时样本", "本组没有可展示的性能数据。"));
    return;
  }

  const focus = primary || fastest(rows, mode);
  const timing = readTiming(focus, mode);
  const ratio = speedup(focus, reference, mode);
  const pair = mode === "warm_graph_paired" && focus?.paired_vs_grouped?.[reference?.name];
  const baselineHint = reference
    ? Number.isFinite(ratio) ? reference.name + (pair ? " · 95% CI " + pair.ci95.map(v=>number(v,3)).join("–") : "") : "选中实现缺少同口径样本"
    : "当前组没有自动匹配的基线";
  const peak = rate(focus || {}, timing, "dense_fp4_peak_pct");
  const rel = focus?.relative_l2_error;
  const metricCards = [
    kpi(primary ? "自研中位延迟" : "最快已测中位延迟", number(timing?.median_us, 3), "µs",
      [focus?.name, labels[timing?.mode]].filter(Boolean).join(" · ")),
    kpi("相对基线倍率", number(ratio, 3), "×", baselineHint, ratio > 1 ? "positive" : ratio && ratio < 1 ? "negative" : ""),
    kpi("逻辑吞吐", number(rate(focus || {}, timing, "tflops"), 2), "TFLOP/s", `有效带宽 ${number(rate(focus || {}, timing, "effective_gbps"), 2)} GB/s`),
    group.scenario.M
      ? kpi("Dense FP4 峰值占比", number(peak, 1), "%", Number.isFinite(peak) ? "B200 标称 9,000 TFLOP/s" : "当前实现未计算峰值占比")
      : kpi("相对 L2 误差", number(Number.isFinite(rel) ? rel * 100 : null, 3), "%", `Cosine ${number(focus?.cosine_similarity, 7)}`),
  ];
  const sorted = [...rows].sort((left, right) =>
    (readTiming(left, mode)?.median_us ?? Infinity) - (readTiming(right, mode)?.median_us ?? Infinity));
  const tone = (row) => row === primary ? "research" : row === reference ? "baseline" : "";
  const modeNames = new Set(rows.map((row) => readTiming(row, mode)?.mode).filter(Boolean));
  const comparisons = timing ? sorted.filter((row) => readTiming(row, mode)?.mode === timing.mode) : [];
  const visible = comparisons.length <= 8 ? comparisons
    : [...new Set([...comparisons.slice(0, 6), focus, reference])].filter((row) => comparisons.includes(row))
      .sort((a, b) => comparisons.indexOf(a) - comparisons.indexOf(b));
  const latency = !visible.length ? empty("缺少计时样本", "请选择有样本的计时口径。") : bars(visible.map((row) => ({
    name: row.name, value: readTiming(row, mode).median_us, tone: tone(row),
  })));
  const comparableReference = reference && timing && readTiming(reference, mode)?.mode === timing.mode ? reference : null;
  const sampleRows = [...new Set([focus, comparableReference].filter(Boolean))];
  const series = sampleSeries(sampleRows, mode);
  const sampleContent = series.length ? chartBox("samples", "CUDA Events 采样延迟曲线")
    : '<div class="chart-empty">该口径没有可用的原始样本序列</div>';
  const tableRows = sorted.map((row) => {
    const stats = readTiming(row, mode);
    const p10 = stats?.p10_us;
    const p90 = stats?.p90_us;
    const versus = speedup(row, reference, mode);
    return [cell(row.name, `${row.kind || "实现"} · ${dtypeLabel(row.dtype)}`, "name"),
      cell(number(stats?.median_us, 3), labels[stats?.mode] || "无样本"),
      Number.isFinite(p10) && Number.isFinite(p90) ? `${number(p10, 3)}–${number(p90, 3)}` : "—",
      pct(stats?.cv_pct, 2), number(rate(row, stats, "tflops")), ratioLabel(versus)];
  });
  panel.innerHTML = `<div class="kpis">${metricCards.join("")}</div>
    <div class="panel-grid">${card("延迟排名", [labels[timing?.mode], "中位数 µs", "越低越好"].filter(Boolean).join(" · "), `<div class="card-body">${latency}</div>`,
      '<div class="bar-legend"><span class="research"><i></i>自研</span><span class="baseline"><i></i>当前基线</span></div>')}
    ${card("采样波动", timing ? `${labels[timing.mode]} · 每个点为一次记录` : "CUDA Events · µs", sampleContent)}</div>
    ${card("实现对比", modeNames.size > 1 ? "主口径混合。倍率只显示口径一致的实现。" : `${rows.length} 个实现 · 点击下方查看布局与误差`,
      table(["实现 / 精度", "中位数 µs", "P10–P90 µs", "CV", "TFLOP/s", "对照倍率"], tableRows, {
        numeric: [1, 2, 3, 4, 5], classes: sorted.map((row) => row === reference ? "reference" : row === primary ? "research" : ""),
      }))}
    <div id="sweep-card"></div>${exclusions}${benchmarkDetails(group)}`;
  if (series.length) {
    plot("samples", {
      xAxis: { type: "category", boundaryGap: false, data: Array.from({ length: Math.max(...series.map((s) => s.data.length)) }, (_, index) => index + 1) },
      yAxis: { type: "value", name: "µs", scale: true, splitNumber: 4 },
      series,
    });
  }
  if (group.scenario.sweep) renderSweep(variants, group.scenario.B, mode);
}

function renderSweep(groups, batch, mode) {
  const subset = groups.filter(({ scenario }) => scenario.B === batch).sort((a, b) => a.scenario.S_kv - b.scenario.S_kv);
  if (subset.length < 2) return;
  const names = [...new Set(subset.flatMap((g) => g.implementations.map((row) => row.name)))];
  byId("sweep-card").innerHTML = card("KV 长度扫描", `Batch ${batch} · 缺少样本的形状留空`, chartBox("sweep", "已选 KV 数量与延迟"));
  plot("sweep", {
    xAxis: { type: "category", name: "KV", data: subset.map(({ scenario }) => number(scenario.S_kv, 0)) },
    yAxis: { type: "value", name: "µs" },
    series: names.map((name) => ({
      name, type: "line", symbolSize: 7, data: subset.map((g) => readTiming(g.implementations.find((row) => row.name === name), mode)?.median_us ?? null),
    })),
  });
}
