import {symbolLabel, compareTable, plotComparisons, plotRoof} from "./ncu.js";
import {loadTimeline} from "./timeline.js";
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
    const launches=run.ncu_summary?.launches || [];
    if (launches.length) {
      panel.innerHTML=card("NCU 启动摘要","离线采集",table(["内核","耗时 µs","DRAM SOL","Tensor Active","占用率"],
        launches.map(x=>[x.name || x.kernel,number(us(x.duration_ns),3),pct(x.dram_sol),pct(x.tensor_active),pct(x.occupancy)])));
      return;
    }
    const report = run.files.find((name) => /(?:^|\/)report\.ncu-repz?$/.test(name));
    panel.innerHTML = empty("本批次没有 NCU 摘要", "可离线生成摘要，或在 Nsight Compute 中打开报告。",
      report ? download(run, report, "下载 NCU 报告") : "");
    return;
  }
  const action = actions[index] || actions[0];
  const c = action.counters || {};
  const stallRows = (action.stalls || []).slice(0, 6);
  const names = actions.map((a,i)=>actionName(run,a,i));
  const points = actions.flatMap((a,i)=>a.roofline?.intensity > 0 && a.roofline?.tflops > 0
    ? [{name:names[i],roof:a.roofline}] : []);
  const sourceRows = action.long_scoreboard_sites || [];
  const batchCompare = actions.length > 1 ? compareTable(actions,names,index) : "";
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
  if (layout?.k_storage) resources.push(["逻辑 K / 物理 K", `${number((run.plan.scenarios.find(s=>s.id===run.scenario) || run.plan.scenarios[0])?.K, 0)} / ${number(layout.k_storage, 0)}`]);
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
    ${batchCompare}<div id="history-compare"></div>
    <div class="panel-grid">${card("DRAM Roofline", points.length ? "各采集对象的逻辑 FLOP / 实测 DRAM 字节" : "",
      points.length ? chartBox("roofline", "多实现算术强度与吞吐") + table(["采集对象","FLOP/B","TFLOP/s"],
        points.map(p=>[p.name,number(p.roof.intensity,2),number(p.roof.tflops,2)]))
        : '<p class="card-note">本次采集缺少可用于 Roofline 的有效流量或计算数据。</p>')}
    ${card("资源与访存", "", table(["资源", "实测值"], [...resources, ["DRAM 读取", size(c.read_bytes)], ["DRAM 写入", size(c.write_bytes)],
      ["L2 读 / 写扇区", `${number(c.l2_read_sectors, 0)} / ${number(c.l2_write_sectors, 0)}`],
      ["L2 TEX 读扇区 / 命中", `${number(c.l2_tex_read_sectors, 0)} / ${number(c.l2_tex_read_hits, 0)}`]],
      { numeric: [1] }) + `<details class="block"><summary>内核符号 · ${esc(symbolLabel(action.kernel) || "完整名称")}</summary><pre>${esc(action.kernel)}</pre></details>`)}</div>
    ${sourceRows.length ? card("长延迟依赖热点", "按 NCU 源指令采样数排序", table(["源位置", "SASS 指令", "样本"],
      sourceRows.map((row) => [cell(row.file ? `${row.file.replace(/^.*?\/(kernels|baselines)\//, "$1/")}:${row.line || "?"}` : row.pc, row.pc, "name"),
        cell(row.instruction || "—", "", "mono"), number(row.samples, 0)]), { numeric: [2] })) : ""}`;
  if (points.length) plotRoof(points);
  if (actions.length > 1) plotComparisons(actions,names);
}

function byPhase(row) {
  return row.name.startsWith("wait_") ? "wait" : "research";
}

export function renderIket(run, signal) {
  const stats = run.iket_stats;
  const rows = stats?.phases || [];
  const overlaps = Object.entries(stats?.mma_issue_softmax_overlap || {});
  const prefix = run.scenario && run.files.some(f => f.startsWith(`profiles/${run.scenario}/iket`))
    ? `profiles/${run.scenario}/` : "";
  const trace = ["iket.trace.json", "iket_preview.json"].some(f => run.files.includes(prefix + f));
  const file = prefix + "iket.pftrace";
  const full = run.files.includes(file);
  const headerActions = `<div class="top-actions">${full ? '<button id="perfetto-open" type="button" class="button primary">打开 Perfetto</button>' : ""}${download(run, file, "下载")}</div>`;
  panel.innerHTML = `${rows.length ? `<div class="kpis">
    ${kpi("同步等待占比", number(stats.wait_share_pct, 2), "%", "wait_* / 已观测轨道")}
    ${kpi("轨道覆盖时间", number(us(stats.observed_track_ns), 2), "µs", "各轨道区间并集之和")}
    ${kpi("已记录区间", number(rows.reduce((sum, row) => sum + row.count, 0), 0), "", `${rows.length} 个打点阶段`)}
    ${overlaps.some(([name])=>name==="qk_mma") ? kpi("QK 与 Softmax 重叠", number(stats.mma_issue_softmax_overlap?.qk_mma?.overlap_pct, 2), "%", "按 QK 发射区间时间") : kpi("最热阶段占比", number(rows[0].share_pct,2), "%", rows[0].name)}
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
  if (trace) loadTimeline(run.plan.id, signal, prefix ? run.scenario : null);
  if (full) byId("perfetto-open").onclick = () => openPerfetto(run, signal, file);
}

function openPerfetto(run, signal, file) {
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
    const response = await fetch(fileUrl(run.plan.id, file), { signal });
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


export async function compareHistory(current,id,signal) {
  const target=byId("history-compare");
  const choice=byId("history");
  target.replaceChildren();
  if (!id) return;
  try {
    const prior=await getJSON("/api/runs/"+encodeURIComponent(id)+"?scenario="+encodeURIComponent(current.scenario),signal);
    if (signal.aborted || choice.value!==id) return;
    const primary=run=>run.ncu_metrics?.actions?.find(a=>a.implementation?.name===run.plan.kernel || a.stage===run.plan.kernel) ||
      run.ncu_metrics?.actions?.[0];
    const a=primary(current), b=primary(prior);
    if (!a || !b) {target.textContent="该批次没有可比较的采集对象。";return;}
    const metrics=[["内核时间 (ns)","duration_ns"],["Compute SOL (%)","compute_sol"],["Memory SOL (%)","memory_sol"],
      ["DRAM SOL (%)","dram_sol"],["Tensor Active (%)","tensor_active"],["SM Active (%)","sm_active"],
      ["L2 Hit (%)","l2_hit"],["寄存器 / 线程","registers_per_thread"]];
    target.innerHTML=card("跨批次 NCU 对比",current.plan.id+" / "+id,
      table(["计数器",a.stage || current.plan.kernel,b.stage || prior.plan.kernel,"当前 − 历史"],metrics.map(([name,key])=>{
        const x=a.counters?.[key],y=b.counters?.[key];
        return [name,number(x),number(y),Number.isFinite(x)&&Number.isFinite(y)?number(x-y):"—"];
      })));
  } catch(e){if(!signal.aborted && choice.value===id)target.textContent=e.message;}
}
