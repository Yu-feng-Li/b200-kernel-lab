"use strict";

const byId = (id) => document.getElementById(id);
const panel = byId("panel");
const runControl = byId("runs");
const tabs = [...document.querySelectorAll("[role=tab]")];
const perfettoOrigin = "https://ui.perfetto.dev";
const colors = ["#286aa5", "#168779", "#aa642c", "#7657a8", "#ca5d64"];
let run;
let tab = "bench";
let request = 0;
let closePerfetto = () => {};
let charts = [];
const chartObservers = new Map();

const escape = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (token) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        token
      ],
  );
const fmt = (value, digits = 2) =>
  Number.isFinite(value)
    ? value.toLocaleString("zh-CN", { maximumFractionDigits: digits })
    : "—";
const fmtError = (value) =>
  Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001
    ? value.toExponential(3)
    : fmt(value, 5);
const file = (name) =>
  "/api/runs/" +
  encodeURIComponent(run.plan.id) +
  "/files/" +
  encodeURIComponent(name);
const card = (label, value) =>
  `<div class="kpi"><span>${escape(label)}</span><strong>${escape(value)}</strong></div>`;
const table = (headers, rows) =>
  `<div class="scroll"><table><thead><tr>${headers.map((h) => `<th scope="col">${escape(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((d) => `<td>${escape(d)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const chartSlot = (id, label) =>
  `<div class="chart" id="${id}" role="img" aria-label="${escape(label)}"></div>`;

function drawChart(id, options) {
  if (!window.echarts) {
    byId(id).textContent = "图表资源未加载。实测数值见表格。";
    return;
  }
  const container = byId(id);
  const chart = echarts.init(container);
  chart.setOption({ color: colors, animation: false, ...options });
  const observer = new ResizeObserver(() => chart.resize());
  observer.observe(container);
  chartObservers.set(chart, observer);
  charts.push(chart);
}
function clearCharts() {
  for (const chart of charts) {
    chartObservers.get(chart)?.disconnect();
    chartObservers.delete(chart);
    chart.dispose();
  }
  charts = [];
}

function clearViews() {
  clearCharts();
  closePerfetto();
  closePerfetto = () => {};
}
function empty(label, description) {
  panel.innerHTML = `<div class="card"><h2>${escape(label)}</h2><p>${escape(description)}</p></div>`;
}

function drawBench() {
  const groups = run.bench_metrics;
  if (!groups?.length)
    return empty(
      "本批次没有性能表",
      "在顶部选择 bench 批次查看 CUDA Events 计时。",
    );
  const gemm = run.plan.op === "gemm";
  const formats = gemm ? [...new Set(groups.map((g) => g.scenario.dtype))] : [];
  const defaultBase = "同格式最快基线";
  panel.innerHTML = `<div class="card"><div class="toolbar"><div><h2>场景性能</h2><p class="small">冷缓存样本中位数。有效带宽使用逻辑 I/O 体积。</p></div><div class="bench-controls">${formats.length > 1 ? `<label>输入格式 <select id="bench-format">${formats.map((f) => `<option value="${escape(f)}">${escape(f.toUpperCase())}</option>`).join("")}</select></label>` : ""}<label>对照基线 <select id="baseline"></select></label></div></div><div id="decode-summary"></div><div class="grid">${chartSlot("throughput", "逻辑 TFLOP/s")}${chartSlot("bandwidth", "有效 GB/s")}</div>${chartSlot("speedup", "相对基线加速比")}</div><div id="bench-tables"></div>`;
  const visibleGroups = () => {
    const format = byId("bench-format")?.value;
    return format ? groups.filter((g) => g.scenario.dtype === format) : groups;
  };
  const setBaselines = () => {
    const names = [
      ...new Set(
        visibleGroups().flatMap((g) =>
          g.implementations.filter((x) => x.kind !== "研发").map((x) => x.name),
        ),
      ),
    ];
    byId("baseline").replaceChildren(
      ...[defaultBase, ...names].map((name) => new Option(name)),
    );
  };
  const selectedBaseline = (group) => {
    const selected = byId("baseline").value;
    if (selected !== defaultBase) return selected;
    const baselines = group.implementations.filter(
      (x) => !["研发", "对照实现"].includes(x.kind),
    );
    const native = gemm
      ? baselines.filter((x) => x.dtype === group.scenario.dtype)
      : baselines;
    return (native.length ? native : baselines).reduce(
      (best, x) => (!best || x.median_us < best.median_us ? x : best),
      null,
    )?.name;
  };
  const policy = {
    prepacked: "预补齐 · 计时外",
    compact: "紧凑 K",
    tma_oob: "紧凑 K · TMA 越界补零",
    online_activation_pad: "在线补齐激活 · 计时内",
    split_k: "Split-K · FP32 归约计时内",
  };
  const paint = () => {
    clearCharts();
    const groups = visibleGroups();
    byId("decode-summary").innerHTML = groups
      .filter((g) => /^G[126]_/.test(g.scenario.id))
      .map((g) => {
        const row = g.implementations.find((x) => x.kind === "研发");
        if (!row) return "";
        const name = g.scenario.id.split("_")[0];
        return `<div class="decode-kpi"><b>${name} · ${escape(row.name)}</b><strong>${fmt(row.median_us, 3)} µs</strong><span>${fmt(row.effective_gbps, 1)} GB/s 有效带宽</span></div>`;
      })
      .join("");
    const scenarios = groups.map((g) => g.scenario.id.split("_")[0]);
    const impls = [
      ...new Set(groups.flatMap((g) => g.implementations.map((x) => x.name))),
    ];
    function graph(id, unit, value) {
      drawChart(id, {
        tooltip: {
          trigger: "axis",
          valueFormatter: (v) => fmt(v, 3) + " " + unit,
        },
        legend: { bottom: 0, type: "scroll" },
        grid: { left: 60, right: 18, bottom: 62, top: 30 },
        xAxis: { type: "category", data: scenarios },
        yAxis: { type: "value", name: unit },
        series: impls.map((name) => ({
          name,
          type: "bar",
          data: groups.map(
            (g) =>
              value(
                g.implementations.find((row) => row.name === name),
                g,
              ) ?? null,
          ),
        })),
      });
    }
    graph("throughput", "TFLOP/s", (row) => row?.tflops);
    graph("bandwidth", "GB/s", (row) => row?.effective_gbps);
    graph(
      "speedup",
      "×",
      (row, group) => row?.speedups?.[selectedBaseline(group)],
    );
    byId("bench-tables").innerHTML = groups
      .map((g) => {
        const s = g.scenario;
        const shape = s.M
          ? `M ${s.M} · N ${s.N} · K ${s.K}`
          : `B ${s.B} · Q ${s.S_q} · KV ${s.S_kv} · heads ${s.H_q}/${s.H_kv} · D ${s.D_qk}`;
        const baseline = selectedBaseline(g);
        const decode = /^G[126]_/.test(s.id);
        return `<div class="card ${decode ? "decode-results" : ""}"><h2>${escape(s.id)}</h2><p>${shape}${s.dtype ? " · " + escape(s.dtype.toUpperCase()) : ""}${baseline ? " · 基线 " + escape(baseline) : ""}</p>${table(
          [
            "实现",
            "类型 / 精度",
            "中位数 µs",
            "范围 µs",
            "TFLOP/s",
            ...(gemm ? ["Dense FP4 峰值占比"] : []),
            "有效 GB/s",
            "倍率",
            "最大绝对误差",
            ...(!gemm ? ["相对 L2 误差"] : []),
            "物理 M / K",
            "输入布局 / 计时范围",
          ],
          g.implementations.map((r) => [
            r.name,
            r.kind + " / " + r.dtype,
            fmt(r.median_us, 3),
            fmt(r.min_us, 3) + "–" + fmt(r.max_us, 3),
            fmt(r.tflops),
            ...(gemm ? [Number.isFinite(r.dense_fp4_peak_pct) ? fmt(r.dense_fp4_peak_pct, 1) + "%" : "—"] : []),
            fmt(r.effective_gbps),
            fmt(r.speedups?.[baseline], 3),
            fmtError(r.max_abs_error),
            ...(!gemm ? [fmtError(r.relative_l2_error)] : []),
            fmt(r.m_storage, 0) + " / " + fmt(r.k_storage, 0),
            r.split_k > 1 ? r.split_k + " 路 " + policy.split_k :
              policy[r.input_policy] || (r.k_storage > s.K ? policy.prepacked : "—"),
          ]),
        )}${g.skipped.map((x) => `<p class="small">${escape(x.name)} · ${escape(x.reason)}</p>`).join("")}</div>`;
      })
      .join("");
  };
  byId("baseline").onchange = paint;
  if (byId("bench-format"))
    byId("bench-format").onchange = () => {
      setBaselines();
      paint();
    };
  setBaselines();
  paint();
}

function attachTrace(frame, status) {
  const url = file("iket.pftrace");
  const controller = new AbortController();
  let ended = false;
  let interval, deadline;
  const cleanup = () => {
    clearInterval(interval);
    clearTimeout(deadline);
    window.removeEventListener("message", onMessage);
  };
  const onMessage = async (event) => {
    if (
      event.origin !== perfettoOrigin ||
      event.source !== frame.contentWindow ||
      event.data !== "PONG"
    )
      return;
    cleanup();
    try {
      const response = await fetch(url, { signal: controller.signal });
      if (!response.ok) throw new Error("本地轨迹下载失败");
      const stream = response.body;
      if (!stream) throw new Error("浏览器未提供轨迹文件流");
      if (ended) return;
      const bytesTotal = Number(response.headers.get("content-length")) || 0;
      frame.contentWindow.postMessage(
        { perfetto: { stream, bytesTotal, title: "B200 " + run.plan.id } },
        perfettoOrigin,
        [stream],
      );
      status.textContent = "已将轨迹交给 Perfetto";
    } catch (error) {
      if (!ended) status.textContent = error.message;
    }
  };
  window.addEventListener("message", onMessage);
  interval = setInterval(
    () => frame.contentWindow?.postMessage("PING", perfettoOrigin),
    200,
  );
  deadline = setTimeout(() => {
    cleanup();
    status.textContent = "Perfetto 响应超时，可重试或下载轨迹。";
  }, 45000);
  frame.src = perfettoOrigin + "/#!/?mode=embedded";
  return () => {
    ended = true;
    cleanup();
    controller.abort();
  };
}

function drawIket() {
  const data = run.iket_stats;
  if (!data)
    return empty(
      "本批次没有 IKET 统计",
      "选择 profile 批次，或运行本地 analyze 生成阶段统计。",
    );
  const rows = data.phases;
  panel.innerHTML = `<div class="kpis">${card(
    "记录区间",
    fmt(
      rows.reduce((n, t) => n + t.count, 0),
      0,
    ),
  )}${card("同步等待占比", fmt(data.wait_share_pct) + "%")}${card("轨道覆盖时间", fmt(data.observed_track_ns / 1000, 3) + " µs")}</div><div class="card"><h2>阶段耗时分布</h2><p>${escape(data.denominator)} 阶段占比分母为所有阶段区间的时长之和。</p>${chartSlot("phases", "IKET 各阶段时长分布")}${table(
    ["阶段", "区间数", "中位数 ns", "P95 ns", "最长 ns", "累计 µs", "阶段占比"],
    rows.map((r) => [
      r.name,
      r.count,
      fmt(r.median_ns),
      fmt(r.p95_ns),
      fmt(r.max_ns),
      fmt(r.sum_ns / 1000, 3),
      fmt(r.share_pct) + "%",
    ]),
  )}</div><div class="card"><div class="toolbar"><div><h2>Perfetto 时间线</h2><p id="trace-status">正在连接官方查看器</p></div><div><button id="trace-retry">重新加载</button> <a href="${file("iket.pftrace")}">下载轨迹</a></div></div><iframe id="perfetto" class="trace" title="Perfetto 官方轨迹查看器"></iframe></div>`;
  drawChart("phases", {
    tooltip: { trigger: "axis" },
    legend: { bottom: 0 },
    grid: { left: 130, right: 22, top: 28, bottom: 45 },
    xAxis: { type: "value", name: "ns" },
    yAxis: { type: "category", data: rows.map((r) => r.name), inverse: true },
    series: [
      ["中位数", "median_ns"],
      ["P95", "p95_ns"],
      ["最长", "max_ns"],
    ].map(([name, key]) => ({
      name,
      type: "bar",
      data: rows.map((r) => r[key]),
    })),
  });
  function open() {
    closePerfetto();
    byId("trace-status").textContent = "正在连接官方查看器";
    const old = byId("perfetto");
    const frame = old.cloneNode(false);
    frame.removeAttribute("src");
    old.replaceWith(frame);
    closePerfetto = attachTrace(frame, byId("trace-status"));
  }
  byId("trace-retry").onclick = open;
  open();
}

function drawNcu() {
  const parsed = run.ncu_metrics;
  if (!parsed?.actions.length)
    return empty(
      "本批次没有 NCU 指标",
      "选择已有 ncu_metrics.json 的 profile 批次。",
    );
  const caseInfo = run.plan.scenarios[0];
  const layout = run.kernel_layout;
  const dimensions = layout?.k_storage
    ? `<p class="small">逻辑 K ${fmt(caseInfo.K, 0)} · 物理 K ${fmt(layout.k_storage, 0)}${layout.scale_k_storage ? " · 缩放布局覆盖 K " + fmt(layout.scale_k_storage, 0) : ""}${layout.split_k > 1 ? " · Split-K " + fmt(layout.split_k, 0) + " 路" : ""}${Number.isFinite(layout.acc_stages) ? " · ACC " + fmt(layout.acc_stages, 0) : ""}</p>`
    : "";
  panel.innerHTML = `<div class="card toolbar"><div><h2>启动选择</h2>${dimensions}</div><label>内核 <select id="launch">${parsed.actions.map((action, i) => `<option value="${i}">${escape(action.stage || "启动 " + (i + 1))}</option>`).join("")}</select></label></div><div id="launch-data"></div>`;
  const paint = () => {
    clearCharts();
    const {
      kernel,
      counters: c,
      stalls,
      roofline: r,
    } = parsed.actions[Number(byId("launch").value)];
    const pct = (value) =>
      Number.isFinite(value)
        ? fmt(value) + "%" + (value < 0 || value > 100 ? " · 范围异常" : "")
        : "—";
    const size = (value) =>
      Number.isFinite(value) ? fmt(value / 1024, 2) + " KiB" : "—";
    const time = Number.isFinite(c.duration_ns)
      ? fmt(c.duration_ns / 1000, 3) + " µs"
      : "—";
    byId("launch-data").innerHTML =
      `<div class="kpis">${card("NCU 内核时间", time)}${card("DRAM 读取", size(c.read_bytes))}${card("DRAM 写入", size(c.write_bytes))}${card("实际占用率", pct(c.occupancy))}${card("实测 DRAM 带宽", Number.isFinite(c.dram_gbps) ? fmt(c.dram_gbps, 1) + " GB/s" : "—")}</div><div class="grid"><div class="card"><h2>计算与访存 SOL</h2>${chartSlot("sol", "计算与访存 SOL 百分比")}${table(
        ["指标", "实测值"],
        [
          ["计算 SOL", pct(c.compute_sol)],
          ["访存 SOL", pct(c.memory_sol)],
          ["DRAM SOL", pct(c.dram_sol)],
          ["L2 扇区命中率", pct(c.l2_hit)],
        ],
      )}</div><div class="card"><h2>Warp 等待原因</h2><p class="small">各计数器使用活跃 warp 为分母。显示采集到的最高值。</p>${chartSlot("stalls", "Warp 等待原因百分比")}</div></div><div class="grid"><div class="card"><h2>DRAM Roofline</h2><p class="small">以逻辑计算量、DRAM 读写和 NCU 内核时间换算。${r?.tensor_peak_source ? " 上限采用 " + escape(r.tensor_peak_source) + "。" : ""}</p>${r ? chartSlot("roof", "算术强度及实测算力") : "<p>本次采集缺少可用于计算的流量与时间。</p>"}${r ? table(["FLOP/byte", "TFLOP/s", "DRAM 峰值 GB/s", "Tensor 峰值 TFLOP/s", ...(Number.isFinite(r.dense_fp4_peak_pct) ? ["峰值占比"] : [])], [[fmt(r.intensity, 3), fmt(r.tflops, 3), fmt(r.dram_peak_gbps), fmt(r.tensor_peak_tflops), ...(Number.isFinite(r.dense_fp4_peak_pct) ? [fmt(r.dense_fp4_peak_pct, 1) + "%"] : [])]]) : ""}</div><div class="card"><h2>资源明细</h2>${table(
        ["资源", "实测值"],
        [
          ["寄存器 / 线程", fmt(c.registers_per_thread, 0)],
          ["共享内存 / CTA", size(c.shared_bytes_per_cta)],
          ["线程 / CTA", fmt(c.threads_per_cta, 0)],
          ["CTA 数", fmt(c.cta_count, 0)],
          ["实际 warp 占用率", pct(c.occupancy)],
          ["全卡平均 SM 活跃周期", pct(c.sm_active)],
          ["Tensor 管线活跃度", pct(c.tensor_active)],
        ],
      )}<details><summary>原始内核名称</summary><pre>${escape(kernel)}</pre></details></div></div>`;
    drawChart("sol", {
      tooltip: {},
      grid: { left: 50, right: 18, bottom: 35, top: 28 },
      xAxis: { type: "category", data: ["计算", "访存", "DRAM"] },
      yAxis: { type: "value", name: "%", max: 100 },
      series: [
        {
          type: "bar",
          data: [c.compute_sol, c.memory_sol, c.dram_sol].map((v) =>
            v >= 0 && v <= 100 ? v : null,
          ),
        },
      ],
    });
    const top = stalls.slice(0, 6);
    drawChart("stalls", {
      tooltip: {},
      grid: { left: 138, right: 25, bottom: 32, top: 24 },
      xAxis: { type: "value", name: "%" },
      yAxis: { type: "category", data: top.map((s) => s.name), inverse: true },
      series: [{ type: "bar", data: top.map((s) => s.value) }],
    });
    if (r) {
      const lo = r.intensity / 16,
        hi = r.intensity * 16,
        bw = r.dram_peak_gbps / 1000;
      const ridge = bw && r.tensor_peak_tflops ? r.tensor_peak_tflops / bw : 0;
      const xs = [
        Math.min(lo, ridge || lo),
        r.intensity,
        Math.max(hi, ridge || hi),
      ];
      if (ridge) xs.push(ridge);
      xs.sort((a, b) => a - b);
      const lines = bw
        ? [
            {
              name: r.tensor_peak_tflops ? "DRAM / Tensor 上限" : "DRAM 上限",
              type: "line",
              showSymbol: false,
              data: xs.map((x) => [
                x,
                Math.min(x * bw, r.tensor_peak_tflops || Infinity),
              ]),
            },
          ]
        : [];
      drawChart("roof", {
        tooltip: { trigger: "item" },
        legend: { bottom: 0 },
        grid: { left: 67, right: 55, bottom: 66, top: 32 },
        xAxis: {
          type: "log",
          name: "FLOP/byte",
          nameLocation: "middle",
          nameGap: 29,
        },
        yAxis: { type: "log", name: "TFLOP/s" },
        series: [
          ...lines,
          {
            name: "实测内核",
            type: "scatter",
            symbolSize: 11,
            data: [[r.intensity, r.tflops]],
          },
        ],
      });
    }
  };
  byId("launch").onchange = paint;
  paint();
}

function draw() {
  clearViews();
  tabs.forEach((btn) => {
    btn.setAttribute("aria-selected", String(btn.dataset.tab === tab));
    btn.tabIndex = btn.dataset.tab === tab ? 0 : -1;
  });
  if (!run) return;
  panel.setAttribute("aria-labelledby", tab + "-tab");
  if (run.status?.state === "failed")
    return empty("批次执行失败", run.status.error);
  ({ bench: drawBench, iket: drawIket, ncu: drawNcu })[tab]();
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("读取产物失败 " + response.status);
  return response.json();
}
async function selectRun(id, initialTab) {
  const now = ++request;
  try {
    const next = await fetchJson("/api/runs/" + encodeURIComponent(id));
    if (now !== request) return;
    run = next;
    tab =
      initialTab ||
      (run.plan.command === "bench"
        ? "bench"
        : run.iket_stats
          ? "iket"
          : "ncu");
    byId("title").textContent =
      (run.plan.op === "gemm" ? "GEMM" : "Attention") + " · " + run.plan.kernel;
    byId("context").textContent =
      run.plan.scenarios.map((s) => s.id.split("_")[0]).join(" / ") +
      " · NVIDIA B200 · " +
      run.plan.command;
    byId("files").innerHTML = run.files
      .map((name) => `<a href="${file(name)}">${escape(name)}</a>`)
      .join("");
    draw();
    history.replaceState(null, "", "#" + encodeURIComponent(id));
  } catch (error) {
    if (now === request) empty("无法读取实验", error.message);
  }
}

tabs.forEach((btn, i) => {
  btn.onclick = () => {
    tab = btn.dataset.tab;
    draw();
  };
  btn.onkeydown = (event) => {
    const step =
      event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  };
});
runControl.onchange = () => selectRun(runControl.value);
(async () => {
  try {
    const list = await fetchJson("/api/runs");
    for (const r of list)
      runControl.add(
        new Option(
          `${r.id} · ${r.command}${r.state === "failed" ? " · 失败" : ""}`,
          r.id,
        ),
      );
    const id = decodeURIComponent(location.hash.slice(1));
    const first =
      list.find((r) => r.id === id) ||
      list.find((r) => r.state === "passed") ||
      list[0];
    if (!first) {
      byId("context").textContent = "等待实验产物";
      return empty("尚无本地实验", "运行 bench 或 profile 后即可选择批次。");
    }
    runControl.value = first.id;
    await selectRun(first.id);
  } catch (error) {
    empty("无法读取批次", error.message);
  }
})();
