import { byId, panel, esc, number, pct, dtypeLabel, empty, kpi, card, bars, cell, table, chartBox, plot, fileUrl, getJSON } from "./ui.js";

const stallLabels = {
  long_scoreboard: "长延迟数据依赖", short_scoreboard: "短延迟数据依赖", barrier: "Barrier 同步",
  wait: "固定延迟执行等待", mio_throttle: "MIO 队列限流", lg_throttle: "Local / Global 队列限流",
  math_pipe_throttle: "数学管线限流", not_selected: "已就绪但未调度", no_instruction: "指令未就绪",
  dispatch_stall: "调度端口忙", drain: "等待写回完成",
};
const phaseLabels = {
  softmax_quantize_p: "Softmax / P 打包", wait_qk: "等 QK 累加", wait_pv: "等 PV 累加",
  wait_probability: "等 P 就绪", wait_kv_slot: "等 KV 槽释放", wait_acc_ready: "等累加器就绪",
  wait_ab_empty: "等 A/B 槽释放", wait_ab_ready: "等 A/B 就绪", wait_inputs: "等输入就绪",
  wait_score_slot: "等 Score 槽释放", wait_final_pv: "等最后一轮 PV",
  wait_k_slot: "等 K 槽释放", wait_acc_slot: "等累加器槽释放", wait_query: "等 Q 就绪",
  qk_mma: "QK MMA 发射", pv_mma: "PV MMA 发射", mma_issue: "MMA 发射",
  tma_issue: "TMA 发射", tma_issue_q: "Q TMA 发射", tma_issue_kv: "KV TMA 发射",
  tma_issue_latent: "Latent TMA 发射", scale_to_tmem: "Scale 搬到 TMEM", correct_o: "输出重缩放",
  tma_query: "Q TMA 发射", weighted_relu_store: "按头 ReLU、加权归约与写回",
  final_store: "最终写回", writeback: "Epilogue 写回",
};
const size = (value) => Number.isFinite(value)
  ? value >= 1048576 ? `${number(value / 1048576)} MiB` : `${number(value / 1024)} KiB`
  : "—";
const us = (ns) => Number.isFinite(ns) ? ns / 1000 : null;

export function actionName(run, action, index) {
  const name = action.stage || run.ncu_summary?.launches?.[index]?.name;
  const title = name && name !== action.kernel ? name : index === 0 ? run.plan.kernel : `启动 ${index + 1}`;
  const dtype = action.implementation?.dtype;
  return dtype ? `${title} · ${dtypeLabel(dtype)}` : title;
}

function download(run, name, label) {
  return run.files.includes(name) ? `<a class="button" href="${fileUrl(run.plan.id, name)}" download>${esc(label)} <span aria-hidden="true">↓</span></a>` : "";
}

export function renderNcu(run, index) {
  const actions = run.ncu_metrics?.actions || [];
  if (!actions.length) {
    const report = run.files.find((name) => /^report\.ncu-repz?$/.test(name));
    panel.innerHTML = empty("本批次没有 NCU 摘要", "可离线生成摘要，或在 Nsight Compute 中打开报告。",
      report ? download(run, report, "下载 NCU 报告") : "");
    return;
  }
  const action = actions[index] || actions[0];
  const c = action.counters || {};
  const stallRows = (action.stalls || []).slice(0, 6);
  const roof = action.roofline;
  const hasRoof = roof && roof.intensity > 0 && roof.tflops > 0;
  const sourceRows = action.long_scoreboard_sites || [];
  const batchCompare = actions.length > 1 ? card("同次采集对照", "以 profile 启动记录为单位",
    table(["实现", "内核 µs", "Compute SOL", "DRAM SOL", "L2 命中", "实际占用"], actions.map((row, i) => [
      cell(actionName(run, row, i), "", "name"), number(us(row.counters?.duration_ns), 3), pct(row.counters?.compute_sol),
      pct(row.counters?.dram_sol), pct(row.counters?.l2_hit), pct(row.counters?.occupancy),
    ]), { numeric: [1, 2, 3, 4, 5], classes: actions.map((row) => row === action ? "research" : "") })) : "";
  const sol = [["计算 SOL", c.compute_sol], ["访存 SOL", c.memory_sol], ["DRAM SOL", c.dram_sol],
    ["L2 扇区命中", c.l2_hit], ["Tensor Pipe Active", c.tensor_active], ["SM 活跃周期", c.sm_active]];
  const resources = [["寄存器 / 线程", number(c.registers_per_thread, 0)], ["SMEM / CTA", size(c.shared_bytes_per_cta)],
    ["线程 / CTA", number(c.threads_per_cta, 0)], ["CTA 数", number(c.cta_count, 0)],
    ["每 SM 波次", number(c.waves_per_sm, 2)],
    ["额外 Shared Memory Wavefront", number(c.shared_wavefronts_excessive, 0)],
    ["Shared Memory Wavefront 总数", number(c.shared_wavefronts, 0)],
    ["寄存器 Spill 读 / 写", `${number(c.register_spill_loads, 0)} / ${number(c.register_spill_stores, 0)}`]];
  const layout = action.implementation?.layout || run.kernel_layout;
  if (layout?.tile) resources.push(["Tile / Cluster", `${layout.tile.join("×")} / ${layout.cluster?.join("×") || "—"}`]);
  if (layout?.k_storage) resources.push(["逻辑 K / 物理 K", `${number(run.plan.scenarios[0]?.K, 0)} / ${number(layout.k_storage, 0)}`]);
  if (layout?.ab_stages) resources.push(["AB / ACC 流水线", `${number(layout.ab_stages, 0)} / ${number(layout.acc_stages, 0)}`]);
  const stallCard = card("Warp 等待原因", stallRows.length ? "按活跃 Warp 计数，显示最高的六项" : "本次采集缺少 Stall 计数器",
    stallRows.length ? `<div class="card-body">${bars(stallRows.map((row) => ({
      name: `${stallLabels[row.name] || row.name}`, value: row.value, display: pct(row.value, 2), tone: "wait",
    })), 100)}</div><details class="block"><summary>查看原始计数器</summary>${table(
      ["计数器", "占活跃 Warp"], (action.stalls || []).map((row) => [row.name, pct(row.value, 2)]), { numeric: [1] },
    )}</details>` : "");
  panel.innerHTML = `<div class="kpis">${kpi("NCU 内核时间", number(us(c.duration_ns), 3), "µs", "Profiler 采集")}
    ${kpi("Compute SOL", number(c.compute_sol, 2), "%", "计算吞吐相对峰值")}
    ${kpi("DRAM SOL", number(c.dram_sol, 2), "%", `DRAM 带宽 ${number(c.dram_gbps)} GB/s`)}
    ${kpi("实际 Warp 占用", number(c.occupancy, 2), "%", "Achieved Occupancy")}</div>
    <div class="panel-grid">${card("硬件利用率", "保留各计数器原始分母", `<div class="card-body">${bars(sol.map(([name, value]) =>
      ({ name, value, display: pct(value, 2), tone: "research" })), 100)}</div>`)}${stallCard}</div>
    ${batchCompare}
    <div class="panel-grid">${card("DRAM Roofline", hasRoof ? roof.tensor_peak_source || "逻辑 FLOP / 实测 DRAM 字节" : "",
      hasRoof ? chartBox("roofline", "算术强度和实测吞吐") + `<p class="card-note">${number(roof.intensity, 2)} FLOP/B · ${number(roof.tflops, 2)} TFLOP/s</p>`
        : '<p class="card-note">本次采集缺少可用于 Roofline 的有效流量或计算数据。</p>')}
    ${card("资源与访存", "", table(["资源", "实测值"], [...resources, ["DRAM 读取", size(c.read_bytes)], ["DRAM 写入", size(c.write_bytes)],
      ["L2 读 / 写扇区", `${number(c.l2_read_sectors, 0)} / ${number(c.l2_write_sectors, 0)}`],
      ["L2 TEX 读扇区 / 命中", `${number(c.l2_tex_read_sectors, 0)} / ${number(c.l2_tex_read_hits, 0)}`]],
      { numeric: [1] }) + `<details class="block"><summary>内核符号</summary><pre>${esc(action.kernel)}</pre></details>`)}</div>
    ${sourceRows.length ? card("长延迟依赖热点", "按 NCU 源指令采样数排序", table(["源位置", "SASS 指令", "样本"],
      sourceRows.map((row) => [cell(row.file ? `${row.file.replace(/^.*?\/(kernels|baselines)\//, "$1/")}:${row.line || "?"}` : row.pc, row.pc, "name"),
        cell(row.instruction || "—", "", "mono"), number(row.samples, 0)]), { numeric: [2] })) : ""}`;
  if (hasRoof) renderRoof(roof);
}

function renderRoof(roof) {
  const bw = roof.dram_peak_gbps > 0 ? roof.dram_peak_gbps / 1000 : null;
  const ridge = bw && roof.tensor_peak_tflops > 0 ? roof.tensor_peak_tflops / bw : null;
  const xs = [roof.intensity / 10, roof.intensity, roof.intensity * 10];
  if (ridge) xs.push(ridge / 5, ridge, ridge * 5);
  xs.sort((a, b) => a - b);
  const ceilings = bw ? [{
    name: "计算 / 带宽上限", type: "line", showSymbol: false, lineStyle: { type: "dashed" },
    data: xs.map((x) => [x, Math.min(x * bw, roof.tensor_peak_tflops || Infinity)]),
  }] : [];
  plot("roofline", {
    tooltip: { trigger: "item", renderMode: "richText", valueFormatter: (data) => number(data, 3) },
    xAxis: { type: "log", name: "FLOP/B", nameLocation: "middle", nameGap: 23 },
    yAxis: { type: "log", name: "TFLOP/s" },
    grid: { left: 14, right: 24, top: 31, bottom: 52, containLabel: true },
    series: [...ceilings, { name: "实测内核", type: "scatter", symbolSize: 10, data: [[roof.intensity, roof.tflops]] }],
  });
}

function byPhase(row) {
  return row.name.startsWith("wait_") ? "wait" : "research";
}

export function renderIket(run, signal) {
  const stats = run.iket_stats;
  const rows = stats?.phases || [];
  const overlaps = Object.entries(stats?.mma_issue_softmax_overlap || {});
  const trace = run.files.includes("iket.trace.json");
  const full = run.files.includes("iket.pftrace");
  const headerActions = `<div class="top-actions">${full ? '<button id="perfetto-open" type="button" class="button primary">打开 Perfetto</button>' : ""}${download(run, "iket.pftrace", "下载")}</div>`;
  panel.innerHTML = `${rows.length ? `<div class="kpis">
    ${kpi("同步等待占比", number(stats.wait_share_pct, 2), "%", "wait_* / 已观测轨道")}
    ${kpi("轨道覆盖时间", number(us(stats.observed_track_ns), 2), "µs", "各轨道区间并集之和")}
    ${kpi("已记录区间", number(rows.reduce((sum, row) => sum + row.count, 0), 0), "", `${rows.length} 个打点阶段`)}
    ${kpi("QK 与 Softmax 重叠", number(stats.mma_issue_softmax_overlap?.qk_mma?.overlap_pct, 2), "%", "按 QK 发射区间时间")}
  </div>` : empty("本批次没有 IKET 阶段摘要", "存在原始轨迹时仍可查看预览或下载。")}
    ${trace || full ? card("Warp 时间线", "单个 CTA 的本地预览 · 完整轨迹可在 Perfetto 中展开", `<div id="warp-preview" class="timeline">
      <p class="chart-empty">${trace ? "正在读取本地轨迹…" : "本批次只有 Perfetto 轨迹文件。"}</p></div>
      <p class="card-note" id="perfetto-status" aria-live="polite" hidden></p><div id="perfetto-host"></div>`, headerActions) : ""}
    ${rows.length ? `<div class="panel-grid">${card("阶段耗时占比", "各阶段累计打点区间的时长占比",
      `<div class="card-body">${bars(rows.slice(0, 9).map((row) => ({
        name: phaseLabels[row.name] || row.name, value: row.share_pct, display: pct(row.share_pct, 2), tone: byPhase(row),
      })), 100)}</div>`, '<div class="bar-legend"><span class="wait"><i></i>等待</span></div>')}
    ${card("发射与 Softmax 重叠", overlaps.length ? "基于同 CTA 已记录区间" : "",
      overlaps.length ? table(["MMA 阶段", "重叠区间", "发射 µs", "重叠率"], overlaps.map(([key, row]) => [
        cell(phaseLabels[key] || key, key), `${number(row.overlapping_intervals, 0)} / ${number(row.intervals, 0)}`,
        number(us(row.issue_ns), 2), pct(row.overlap_pct, 2),
      ]), { numeric: [1, 2, 3] }) : '<p class="card-note">本次采集没有足够的同 CTA 打点计算重叠。</p>')}</div>
    ${card("阶段明细", "累计轨道时间会包含并行区间", table(["阶段", "区间数", "中位数 µs", "P95 µs", "最大 µs", "累计 µs", "占比"],
      rows.map((row) => [cell(phaseLabels[row.name] || row.name, phaseLabels[row.name] ? row.name : "", "name"), number(row.count, 0),
        number(us(row.median_ns), 3), number(us(row.p95_ns), 3), number(us(row.max_ns), 3),
        number(us(row.sum_ns), 2), pct(row.share_pct, 2)]), { numeric: [1, 2, 3, 4, 5, 6] }))}` : ""}`;
  if (trace) loadWarpPreview(run.plan.id, signal);
  if (full) byId("perfetto-open").onclick = () => openPerfetto(run, signal);
}

async function loadWarpPreview(id, signal) {
  const container = byId("warp-preview");
  try {
    const trace = await getJSON(`/api/runs/${encodeURIComponent(id)}/timeline`, signal);
    if (signal.aborted) return;
    const total = trace.duration_ns;
    const warps = [...new Set(trace.spans.map((span) => span.warp))].sort((a, b) => a - b);
    const ticks = [0, 1, 2, 3, 4].map((i) => `<span>${number(us(total) * i / 4, 2)} µs</span>`).join("");
    container.innerHTML = `<div class="time-ruler"><span>Warp</span><div class="time-ticks">${ticks}</div></div>${warps.map((warp) =>
      `<div class="warp-row"><span>Warp ${warp}</span><div class="warp-lane">${trace.spans.map((span, index) =>
        span.warp === warp ? traceButton(span, index, total) : "").join("")}</div></div>`).join("")}
      <div class="trace-inspector" id="trace-inspector" aria-live="polite">CTA (${trace.cta.join(", ")}) · ${trace.spans.length} 个区间${trace.truncated ? "（已截断）" : ""}</div>`;
    container.onclick = (event) => {
      const button = event.target.closest("[data-span]");
      if (button) byId("trace-inspector").textContent = button.title;
    };
  } catch (error) {
    if (!signal.aborted) container.innerHTML = `<p class="chart-empty">${esc(error.message)}</p>`;
  }
}

function traceButton(span, index, duration) {
  const title = `${span.phase} · ${number(us(span.start_ns), 3)} µs · 时长 ${number(us(span.end_ns - span.start_ns), 3)} µs`;
  const tone = span.phase.startsWith("wait_") ? "wait" : /store|writeback/.test(span.phase) ? "store" : "";
  return `<button type="button" class="trace-segment ${tone}" tabindex="-1" data-span="${index}"
    style="left:${100 * span.start_ns / duration}%;width:${100 * (span.end_ns - span.start_ns) / duration}%"
    title="${esc(title)}" aria-label="${esc(title)}"></button>`;
}

function openPerfetto(run, signal) {
  const origin = "https://ui.perfetto.dev";
  const host = byId("perfetto-host");
  const button = byId("perfetto-open");
  const status = byId("perfetto-status");
  const frame = document.createElement("iframe");
  frame.title = "Perfetto 官方轨迹查看器";
  frame.className = "trace-frame";
  frame.src = origin + "/#!/?mode=embedded";
  host.replaceChildren(frame);
  button.disabled = true;
  status.hidden = false;
  status.textContent = "正在连接 Perfetto…";
  const cleanup = () => {
    clearInterval(ping);
    clearTimeout(deadline);
    window.removeEventListener("message", onMessage);
    signal.removeEventListener("abort", cleanup);
  };
  const sendTrace = async () => {
    const response = await fetch(fileUrl(run.plan.id, "iket.pftrace"), { signal });
    if (!response.ok) throw new Error("本地轨迹读取失败");
    const title = `B200 · ${run.plan.kernel}`;
    if (response.body) {
      try {
        const stream = response.body;
        const bytesTotal = Number(response.headers.get("content-length")) || 0;
        frame.contentWindow.postMessage({ perfetto: { stream, bytesTotal, title } }, origin, [stream]);
        return;
      } catch (error) {
        if (error.name !== "DataCloneError") throw error;
      }
    }
    const buffer = await response.arrayBuffer();
    if (!signal.aborted) frame.contentWindow.postMessage({ perfetto: { buffer, title } }, origin, [buffer]);
  };
  const onMessage = async (event) => {
    if (event.origin !== origin || event.source !== frame.contentWindow || event.data !== "PONG") return;
    cleanup();
    try {
      await sendTrace();
      if (!signal.aborted) status.textContent = "轨迹已交给 Perfetto 读取。";
    } catch (error) {
      if (!signal.aborted) status.textContent = `${error.message}。可下载原文件后在 Perfetto 中打开。`;
    } finally {
      if (!signal.aborted) { button.disabled = false; button.textContent = "重新加载 Perfetto"; }
    }
  };
  const ping = setInterval(() => frame.contentWindow?.postMessage("PING", origin), 200);
  const deadline = setTimeout(() => {
    cleanup();
    host.replaceChildren();
    button.disabled = false;
    status.textContent = "Perfetto 未响应。可重试或下载轨迹，本地预览可继续使用。";
  }, 16000);
  window.addEventListener("message", onMessage);
  signal.addEventListener("abort", cleanup, { once: true });
}
