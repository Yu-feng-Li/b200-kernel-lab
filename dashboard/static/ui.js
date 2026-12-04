export const byId = (id) => document.getElementById(id);
export const panel = byId("panel");
export const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[character]);
export const number = (value, digits = 2) => Number.isFinite(value)
  ? value.toLocaleString("zh-CN", { maximumFractionDigits: digits }) : "—";
export const pct = (value, digits = 1) => Number.isFinite(value) ? `${number(value, digits)}%` : "—";
export const errorNumber = (value) => Number.isFinite(value) && value !== 0 && Math.abs(value) < .001
  ? value.toExponential(3) : number(value, 6);
export const fileUrl = (id, name) => `/api/runs/${encodeURIComponent(id)}/files/${name.split("/").map(encodeURIComponent).join("/")}`;
export const dtypeLabel = (dtype) => ({
  e4m3q_e4m3p_e4m3kv: "E4M3 Q/P/KV", e4m3q_e4m3k_f32_token_scale: "E4M3 Q/K · 逐 token K scale",
  fp8_index_fp8_mla: "E4M3 Indexer + E4M3 MLA",
  fp8q_mxfp4kv_fp8p: "FP8 Q · MXFP4 KV · FP8 P", fp8q_mxfp4k: "FP8 Q · MXFP4 K",
  bf16q_nvfp4kv: "BF16 Q · NVFP4 KV", mxfp4_qkv_fp8p: "MXFP4 QKV · FP8 P",
  mxfp4_qkvp: "MXFP4 QKVP", mx: "MXFP4", custom: "自定义",
})[dtype] || String(dtype || "—").toUpperCase();

export const labels = {
  cold_single: "冷缓存单次", cold_slots: "冷缓存轮转", warm_graph: "热缓存 Graph",
  warm_graph_paired: "交错热 Graph",
  primary: "各实现主口径",
};

export function empty(title, description, actions = "") {
  return `<div class="empty"><h2>${esc(title)}</h2><p>${esc(description)}</p>${actions}</div>`;
}

export function kpi(label, value, unit = "", hint = "", tone = "") {
  return `<div class="kpi ${tone}"><span class="kpi-label">${esc(label)}</span>
    <div class="kpi-value"><strong>${esc(value)}</strong>${value !== "—" && unit ? `<span class="unit">${esc(unit)}</span>` : ""}</div>
    <span class="hint" title="${esc(hint)}">${esc(hint)}</span></div>`;
}

export function card(title, subtitle, content, actions = "") {
  return `<section class="card"><header class="card-head"><div><h2>${esc(title)}</h2>
    ${subtitle ? `<p>${esc(subtitle)}</p>` : ""}</div>${actions}</header>${content}</section>`;
}

export function cell(title, detail, className = "") {
  return { html: `${esc(title)}${detail ? `<span class="cell-sub">${esc(detail)}</span>` : ""}`, className };
}

export function table(headers, rows, { numeric = [], classes = [] } = {}) {
  return `<div class="table-scroll" tabindex="0"><table><thead><tr>${headers.map((header, index) =>
    `<th scope="col"${numeric.includes(index) ? ' class="numeric"' : ""}>${esc(header)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((row, index) => `<tr class="${classes[index] || ""}">${row.map((item, column) => {
      const rich = item && typeof item === "object";
      const style = [numeric.includes(column) ? "number" : "", rich ? item.className : ""].filter(Boolean).join(" ");
      return `<td class="${style}">${rich ? item.html : esc(item)}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>`;
}

export function bars(rows, maxValue) {
  const max = maxValue || Math.max(1, ...rows.map((row) => Number.isFinite(row.value) ? row.value : 0));
  return `<div class="bars">${rows.map(({ name, value, display, tone = "" }) => {
    const width = Number.isFinite(value) ? Math.min(100, Math.max(0, 100 * value / max)) : 0;
    return `<div class="bar"><span class="bar-name" title="${esc(name)}">${esc(name)}</span>
      <span class="bar-track" aria-hidden="true"><i class="bar-fill ${tone}" style="width:${width}%"></i></span>
      <span class="bar-value">${esc(display ?? number(value, 3))}</span></div>`;
  }).join("")}</div>`;
}

export const chartBox = (id, label) => `<div class="chart" id="${id}" role="img" aria-label="${esc(label)}"></div>`;
export const colors = ["#63ddc1", "#9caef7", "#f2be80", "#e49bd6", "#76baf2", "#a5d493"];
const charts = [];
export function clearCharts() {
  for (const [chart, observer] of charts.splice(0)) {
    observer.disconnect();
    chart.dispose();
  }
}

export function plot(id, options) {
  const target = byId(id);
  if (!target) return;
  if (!window.echarts) {
    target.classList.add("chart-empty");
    target.textContent = "图表资源无法读取，实测值仍可在表格查阅。";
    return;
  }
  const previous = charts.findIndex(([chart])=>chart.getDom()===target);
  if (previous>=0) {
    const [[old,observer]]=charts.splice(previous,1);
    observer.disconnect();
    old.dispose();
  }
  const chart = window.echarts.init(target, "dark");
  chart.setOption({
    animation: false,
    backgroundColor: "transparent",
    color: colors,
    textStyle: { fontFamily: "system-ui, sans-serif", fontSize: 11 },
    grid: { left: 10, top: 19, right: 18, bottom: 38, containLabel: true },
    tooltip: { trigger: "axis", renderMode: "richText", backgroundColor: "#172232", borderColor: "#40506a", textStyle: { color: "#eaf1fa" } },
    legend: { bottom: 3, type: "scroll", textStyle: { color: "#a7b6cb" } },
    ...options,
  });
  const observer = new ResizeObserver(() => chart.resize());
  observer.observe(target);
  charts.push([chart, observer]);
  return chart;
}

export async function getJSON(path, signal) {
  const response = await fetch(path, { signal, cache: "no-cache" });
  if (!response.ok) {
    const message = await response.json().catch(() => null);
    throw new Error(message?.detail || `读取失败（HTTP ${response.status}）`);
  }
  return response.json();
}
