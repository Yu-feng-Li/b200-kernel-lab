import {renderOverview} from "./overview.js";
import { byId, panel, esc, number, dtypeLabel, labels, fileUrl, empty, clearCharts, getJSON } from "./ui.js";
import { benchSelection, renderBench, variantLabel } from "./bench.js";
import { actionName, renderNcu, renderIket, compareHistory } from "./profiles.js";

const families = [
  ["GEMM", {
    G1: "小 M MoE Decode", G2: "TP4 MoE Down", G3: "MoE Gate / Up Prefill", G4: "Q 上投影",
    G5: "大矩阵压力测试", G6: "Q 下投影", G7: "8 专家 MoE",
  }],
  ["GEMM Decode 泛化", Object.fromEntries(["D1","D8","D32","D64","H4","H48","H96"].map(key=>[key,"解码泛化 · M="+key.slice(1)]))],
  ["Attention FP8", {
    A4: "16K Indexer", A4_long: "64K Indexer", A3_fp8: "512-token MLA",
    A3_long: "4096-token MLA", A3_layer_fp8: "单层稀疏解码",
  }],
  ["Attention 历史", {
    A1: "D128 因果 GQA", A2: "D512 因果 Prefill", A1_long: "长序列因果 GQA",
    A3: "MXFP4 MLA", A3_sweep: "MLA 形状扫描", A3_layer: "MXFP4 单层 Decode",
    A4_mxfp4: "16K MXFP4 Indexer", A4_long_mxfp4: "64K MXFP4 Indexer", A4_to_A3: "Indexer → Top-K → MLA",
  }],
];
const sceneNames = Object.assign({}, ...families.map(([, scenes]) => scenes));
const viewNames = { bench: "性能对比", ncu: "NCU 硬件诊断", iket: "IKET 时间线" };
const phases = { passed: "通过", failed: "有失败", running: "进行中", archived: "已归档" };
const localDate = new Intl.DateTimeFormat("zh-CN", {
  year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  second: "2-digit", hourCycle: "h23",
});

const tabs = Array.from(document.querySelectorAll("[data-tab]"));
const filters = byId("filters");
const batchDialog = byId("batch-dialog");
const batchSearch = byId("batch-search");
const filesDialog = byId("files-dialog");
const sceneSelect = byId("scene-select");
const backToBench = '<button class="button" type="button" data-view="bench">返回性能对比</button>';
let records = [];
let cases = new Map();
let state = fromLocation();
let selected = null;
const viewedBatches = new Map();
let recordRequest;
let viewRequest;
let listRequest;

function fromLocation() {
  const params = new URLSearchParams(location.search);
  const legacy = /^#(\d{8}T\d{6}Z_\w+)$/.exec(location.hash)?.[1];
  const view = params.get("view");
  return {
    run: params.get("run") || legacy || "", scene: params.get("scene") || "",
    view: view==="overview" || (!view && !params.has("scene") && !params.has("run") && !legacy) ? "overview" : Object.hasOwn(viewNames, view) ? view : "",
    format: params.get("format") || "", variant: params.get("variant") || "",
    timing: params.get("timing") || "", baseline: params.get("baseline") || "",
    action: Math.max(0, Math.trunc(Number(params.get("action"))) || 0),
  };
}

function saveLocation(method) {
  const url = new URL(location.href);
  url.search = "";
  if (/^#\d{8}T\d{6}Z_/.test(url.hash)) url.hash = "";
  for (const [key, value] of Object.entries(state)) if (value) url.searchParams.set(key, value);
  history[method](null, "", url);
}

function sceneKey(scenario) {
  if (scenario.kv_dtype === "mxfp4" && scenario.operation === "index_scores") {
    return scenario.id.startsWith("A4_long_") ? "A4_long_mxfp4" : "A4_mxfp4";
  }
  return scenario.sweep || scenario.selector ||
    /^(A1_long|A3_sweep|A4_long|A4_to_A3|A3_layer)(?:_|$)/.exec(scenario.id)?.[1] ||
    scenario.id.split("_", 1)[0];
}

function caseShape(s) {
  if (!s) return "";
  const n = (value) => number(value, 0);
  if (s.M) return [
    s.M_list ? `M 合计 ${n(s.M)}（${s.M_list.length} 专家）` : `M ${n(s.M)}`,
    `N ${n(s.N)}`, `K ${n(s.K)}`,
    s.acc_dtype || s.accumulator ? `${dtypeLabel(s.acc_dtype || s.accumulator)} 累加` : "",
    s.out_dtype || s.output ? `${dtypeLabel(s.out_dtype || s.output)} 输出` : "",
  ].filter(Boolean).join(" · ");
  if (!s.B) return "";
  const dimensions = s.D_qk === s.D_v ? n(s.D_qk) : `${n(s.D_qk)} / ${n(s.D_v)}`;
  return [`Batch ${n(s.B)}`, `Q ${n(s.S_q)}`, `KV ${n(s.S_kv)}`, `头 ${n(s.H_q)} / ${n(s.H_kv)}`,
    s.D_qk ? `D ${dimensions}` : "", s.causal ? "因果" : "", s.top_k ? `Top-K ${n(s.top_k)}` : ""].filter(Boolean).join(" · ");
}

function family() { return families.find(([,entries])=>Object.hasOwn(entries,state.scene))?.[0] || "其他场景"; }
function sceneName() { return sceneNames[state.scene] || state.scene; }
function runName(record) { return record.kernel.replace(/^.*\//, "").replace(/\.py$/, ""); }
function runDate(id) {
  const [, y, m, d, h, min, sec] = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/.exec(id) || [];
  return y ? localDate.format(new Date(`${y}-${m}-${d}T${h}:${min}:${sec}Z`)) : id;
}

function hasView(record, scene, view) {
  return record.cases.some(s=>sceneKey(s)===scene && (record.case_views?.[s.id] || record.views).includes(view));
}

function scenePool() {
  return records.filter((record) => record.keys.has(state.scene) &&
    (hasView(record,state.scene,state.view) || record.planned_views.includes(state.view)));
}

function pickBatch(pool) {
  const actual = pool.filter((record) => hasView(record,state.scene,state.view));
  return actual.find(record => state.view !== "bench" && record.profile_scenes?.includes(state.scene)) || actual.find(record => record.accepted_scenes.includes(state.scene)) || actual.find((record) => record.state === "passed") || actual[0] || pool[0];
}

function resolveState() {
  const previous = records.find(({ id }) => id === state.run);
  if (!cases.has(state.scene)) {
    state.scene = previous?.keys.values().next().value || (cases.has("G5") ? "G5" : cases.keys().next().value) || "";
  }
  if (!state.view) state.view = previous?.views[0] || previous?.planned_views[0] || "bench";
  if (!Object.hasOwn(viewNames, state.view)) state.view = "bench";
  const pool = scenePool();
  const saved = viewedBatches.get(`${state.scene}/${state.view}`);
  const record = pool.find(({ id }) => id === state.run) ||
    pool.find(({ id }) => id === saved) || pickBatch(pool);
  if (state.run !== record?.id) state.action = 0;
  state.run = record?.id || "";
  if (record) viewedBatches.set(`${state.scene}/${state.view}`, record.id);
  return record;
}

function renderNavigation() {
  const extra = [...cases.keys()].filter((key) => !Object.hasOwn(sceneNames, key));
  const groups = [...families.map(([name, entries]) => [name, Object.keys(entries)]), ["其他场景", extra]]
    .map(([name, keys]) => [name, keys.filter((key) => cases.has(key))]).filter(([, keys]) => keys.length);
  byId("scenes").innerHTML = groups.map(([name, keys]) => {
    const holdout = name === "GEMM Decode 泛化";
    const folded = holdout || ["Attention 历史","其他场景"].includes(name);
    const buttons = keys.map(key => {
      const shape = cases.get(key);
      const dims = holdout ? `<small class="holdout-shape">N ${number(shape.N,0)} · K ${number(shape.K,0)}</small>` : "";
      return `<button class="scene-button" type="button" data-scene="${esc(key)}"
        title="${esc(caseShape(shape) || sceneNames[key] || key)}"><span class="scene-tag">${esc(key)}</span>
        <span class="scene-label">${esc(sceneNames[key] || key)}${dims}</span></button>`;
    }).join("");
    const list = `<div class="nav-list">${buttons}</div>`;
    return folded
      ? `<details><summary>${holdout ? "Decode 泛化" : esc(name)} · ${keys.length}</summary>${list}</details>`
      : `<div class="nav-group"><h2 class="nav-heading">${esc(name)}</h2>${list}</div>`;
  }).join("");
  sceneSelect.innerHTML = '<option value="" disabled>选择场景</option>' + groups.map(([name, keys]) => `<optgroup label="${name}">${keys.map((key) =>
    `<option value="${esc(key)}">${esc(key)} · ${esc(sceneNames[key] || key)}</option>`).join("")}</optgroup>`).join("");
  byId("inventory").textContent = `${records.length} 个本地批次`;
  sceneSelect.disabled = !cases.size;
}

function renderHeader(scenario = cases.get(state.scene)) {
  byId("scene-code").textContent = state.scene;
  byId("scene-family").textContent = state.scene ? family() : "";
  byId("breadcrumb").textContent = state.scene ? family() : "本地产物";
  byId("title").textContent = sceneName() || "实验工作台";
  byId("context").textContent = caseShape(scenario);
  document.title = [state.scene, sceneName(), "Kernel Lab"].filter(Boolean).join(" · ");
  sceneSelect.value = state.scene;
  for (const button of byId("scenes").querySelectorAll("[data-scene]")) {
    if (button.dataset.scene === state.scene) {
      button.setAttribute("aria-current", "page");
      const group = button.closest("details");
      if (group) group.open = true;
    }
    else button.removeAttribute("aria-current");
  }
  for (const tab of tabs) {
    const active = tab.dataset.tab === state.view;
    tab.setAttribute("aria-selected", active);
    tab.tabIndex = active ? 0 : -1;
  }
  panel.setAttribute("aria-labelledby", `${state.view}-tab`);
}

function selectControl(id, label, choices, value) {
  return `<div class="filter"><label for="${id}">${label}</label><select id="${id}" data-option="${id}">${choices.map(([key, name]) =>
    `<option value="${esc(key)}"${String(key) === String(value) ? " selected" : ""}>${esc(name)}</option>`).join("")}</select></div>`;
}

function renderFilters(record, run, config) {
  const choice = record ? `<div class="filter filter-batch"><span>实验批次</span>
    <button type="button" id="batch-open" class="button" aria-haspopup="dialog" title="${esc(record.id)}">
      <span>${esc(runName(record))} · ${esc(runDate(record.id))}</span><span aria-hidden="true">⌄</span>
    </button></div>` : "";
  const controls = [];
  if (config?.formats.length) controls.push(selectControl("format", "输入格式", config.formats.map((value) => [value, dtypeLabel(value)]), config.format));
  if (config?.variants.length > 1) controls.push(selectControl("variant", config.group?.scenario.sweep ? "形状" : "输入分布",
    config.variants.map(({ scenario }) => [scenario.id, variantLabel(scenario)]), state.variant));
  if (config?.modes?.length > 1) controls.push(selectControl("timing", "计时口径", config.modes.map((mode) => [mode, labels[mode]]), config.mode));
  if (config?.candidates.length) controls.push(selectControl("baseline", "对照基线",
    [["", "自动匹配"], ...config.candidates.map((row) => [row.name, row.name])], config.baseline));
  const actions = run?.ncu_metrics?.actions || [];
  if (state.view === "ncu" && run) {
    const available = record.cases.filter(s=>sceneKey(s)===state.scene && record.case_views?.[s.id]?.includes("ncu"));
    if (available.length>1) controls.push(selectControl("variant","采集场景",available.map(s=>[s.id,variantLabel(s)]),run.scenario));
  }
  if (state.view === "ncu" && actions.length > 1) controls.push(selectControl("action", "采集对象",
    actions.map((action, index) => [index, actionName(run, action, index)]), state.action));
  filters.innerHTML = choice + controls.join("");
}

function runDetails(run) {
  const failed = run.status?.state === "failed";
  const reason = run.status?.error || run.status?.message;
  const unavailable = run.unreadable || [];
  byId("run-status").innerHTML = [
    failed ? `<details class="notice"><summary>批次有失败记录 · 已取得的结果仍可查看</summary><p>${esc(reason || "失败原因见状态文件或候选记录。")}</p></details>` : "",
    unavailable.length ? `<p class="notice">以下文件解析失败 · ${esc(unavailable.join("、"))}</p>` : "",
  ].join("");
  const footer = byId("run-footer");
  const display = [];
  const execution = run.execution;
  if (Number.isFinite(execution?.worker_seconds)) display.push(`Worker ${number(execution.worker_seconds, 2)} s`);
  footer.innerHTML = `<code>${esc(run.plan.id)}</code>${display.map((value) => `<span>${esc(value)}</span>`).join("")}`;
  footer.hidden = false;
  byId("files-open").disabled = !run.files.length;
}

function renderRun(record, run, focusOption) {
  viewRequest?.abort();
  viewRequest = new AbortController();
  clearCharts();
  const groups = state.view === "bench"
    ? (run.bench_metrics || []).filter(({ scenario }) => sceneKey(scenario) === state.scene) : [];
  const accepted = record.accepted_scenes.includes(state.scene);
  const timing = state.timing || (accepted ? state.scene.startsWith("A4") ? "cold_slots" :
    (run.plan.tune_lt || state.scene.startsWith("A")) ? "warm_graph_paired" : "warm_graph" : "");
  const config = groups.length ? benchSelection(groups, {...state,timing}) : null;
  if (config) {
    Object.assign(state, {
      format: config.format, variant: config.group?.scenario.id || "", timing: config.mode || "", baseline: config.baseline || "",
    });
  }
  const endpointCase = run.plan.scenarios.find(s=>s.id===run.scenario) || run.plan.scenarios.find(s=>sceneKey(s)===state.scene);
  renderHeader(config?.group?.scenario || endpointCase);
  if (state.view === "ncu" && !(run.ncu_metrics?.actions || [])[state.action]) state.action = 0;
  renderFilters(record, run, config);
  runDetails(run);
  saveLocation("replaceState");
  if (state.view === "ncu") {
    renderNcu(run, state.action);
    const alternatives=records.filter(r=>r.id!==record.id && r.case_views?.[run.scenario]?.includes("ncu") &&
      r.cases.some(s=>s.id===run.scenario && s.dtype===endpointCase?.dtype));
    if (alternatives.length && run.ncu_metrics?.actions?.length) {
      filters.insertAdjacentHTML("beforeend",selectControl("history","历史 NCU 批次",
        [["","选择同场景批次"],...alternatives.map(r=>[r.id,runName(r)+" · "+runDate(r.id)])],""));
      byId("history").removeAttribute("data-option");
      byId("history").onchange=e=>compareHistory(run,e.target.value,viewRequest.signal);
    }
  }
  else if (state.view === "iket") renderIket(run, viewRequest.signal);
  else renderBench(config || {});
  if (focusOption) byId(focusOption)?.focus();
}

async function navigate(patch = {}, method = "pushState", reload = false, focusOption) {
  Object.assign(state, patch);
  const overview = state.view==="overview";
  document.body.classList.toggle("overview",overview);
  byId("view-tabs").hidden=overview;
  if (overview) {
    state.scene=""; state.run="";
    saveLocation(method);
    recordRequest?.abort(); viewRequest?.abort(); clearCharts(); selected=null;
    recordRequest=new AbortController();
    const {signal}=recordRequest;
    renderHeader();
    byId("title").textContent="低精度算子性能";
    byId("breadcrumb").textContent="性能总览";
    document.title="性能总览 · B200 Kernel Lab";
    panel.setAttribute("aria-labelledby","title");
    filters.replaceChildren(); byId("run-status").replaceChildren();
    byId("run-footer").hidden=true; byId("files-open").disabled=true;
    panel.innerHTML='<p class="empty">正在读取场景指标…</p>';
    try {await renderOverview({records,cases,sceneKey,sceneNames,hasView,signal,families});}
    catch(e){if(!signal.aborted) panel.innerHTML=empty("无法读取总览",e.message);}
    return;
  }
  const record = resolveState();
  saveLocation(method);
  recordRequest?.abort();
  const request = new AbortController();
  recordRequest = request;
  renderHeader();
  const available = record?.cases.filter(s=>sceneKey(s)===state.scene && (record.case_views?.[s.id] || record.views).includes(state.view)) || [];
  const requested = (available.find(s=>s.id===state.variant) || available[0])?.id || "";
  if (record && !reload && selected?.plan.id === record.id && selected?.scenario === requested) {
    renderRun(record, selected, focusOption);
    return;
  }
  viewRequest?.abort();
  clearCharts();
  selected = null;
  byId("run-status").replaceChildren();
  byId("run-footer").hidden = true;
  byId("files-open").disabled = true;
  renderFilters(record);
  if (!record) {
    panel.innerHTML = !cases.size ? empty("还没有本地实验批次", "用 run.py bench 或 run.py profile 生成批次后刷新。")
      : empty(`本场景没有${viewNames[state.view]}产物`, "查看同一场景的其他视图，或在实验完成后刷新。", state.view === "bench" ? "" : backToBench);
    return;
  }
  panel.innerHTML = '<p class="empty" role="status">正在读取实验批次…</p>';
  try {
    const run = await getJSON(`/api/runs/${encodeURIComponent(record.id)}${requested ? "?scenario="+encodeURIComponent(requested) : ""}`, request.signal);
    if (request.signal.aborted) return;
    selected = run;
    renderRun(record, run);
  } catch (error) {
    if (!request.signal.aborted) panel.innerHTML = empty("无法读取实验批次", error.message);
  }
}

async function refresh() {
  listRequest?.abort();
  const request = new AbortController();
  listRequest = request;
  byId("refresh").disabled = true;
  try {
    records = (await getJSON("/api/runs", request.signal)).map((record) => ({
      ...record, keys: new Set(record.cases.map(sceneKey)),
    }));
    cases = new Map();
    for (const record of records) for (const scenario of record.cases) {
      const key = sceneKey(scenario);
      if (!cases.has(key)) cases.set(key, scenario);
    }
    renderNavigation();
    await navigate({}, "replaceState", true);
  } catch (error) {
    if (!request.signal.aborted) panel.innerHTML = empty("无法索引本地产物", error.message);
  } finally {
    if (!request.signal.aborted) byId("refresh").disabled = false;
  }
}

function renderBatchList() {
  const query = batchSearch.value.trim().toLowerCase();
  const options = scenePool().filter((record) =>
    `${record.id} ${runName(record)} ${runDate(record.id)}`.toLowerCase().includes(query));
  byId("batch-list").innerHTML = options.length ? options.map((record) =>
    `<button type="button" class="batch-item" data-run="${esc(record.id)}" aria-current="${record.id === state.run}">
      <span><strong>${esc(runName(record))} · ${esc(runDate(record.id))}</strong><small>${esc(record.id)}</small></span>
      <span class="batch-state ${esc(record.state)}">${phases[record.state] || "未知"}</span>
    </button>`).join("") : empty("没有匹配的批次", "可按算子名、日期或批次 ID 搜索。");
}

const resetComparison = { format: "", variant: "", timing: "", baseline: "", action: 0 };
function changeScene(scene) {
  if (scene !== state.scene) navigate({ scene, view:state.view==="overview"?"bench":state.view, run: "", ...resetComparison });
}
function changeView(view) {
  if (view !== state.view) navigate({ view, run: "", action: 0 });
}
byId("scenes").onclick = (event) => {
  const button = event.target.closest("[data-scene]");
  if (button) changeScene(button.dataset.scene);
};
sceneSelect.onchange = () => changeScene(sceneSelect.value);
for (const [index, tab] of tabs.entries()) {
  tab.onclick = () => changeView(tab.dataset.tab);
  tab.onkeydown = (event) => {
    const indexes = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: tabs.length - 1 };
    if (!Object.hasOwn(indexes, event.key)) return;
    event.preventDefault();
    const next = tabs[(indexes[event.key] + tabs.length) % tabs.length];
    next.focus();
    changeView(next.dataset.tab);
  };
}
panel.addEventListener("click", (event) => {
  const button = event.target.closest("[data-view]");
  if (button) changeView(button.dataset.view);
});
filters.onclick = (event) => {
  if (!event.target.closest("#batch-open")) return;
  byId("batch-scope").textContent = `${state.scene} · ${sceneName()} · ${viewNames[state.view]}`;
  batchSearch.value = "";
  renderBatchList();
  batchDialog.showModal();
  batchSearch.focus();
};
filters.onchange = ({ target }) => {
  const key = target.dataset.option;
  if (key) navigate({ [key]: key === "action" ? Number(target.value) : target.value }, "replaceState", false, key);
};
batchSearch.oninput = renderBatchList;
byId("batch-list").onclick = (event) => {
  const item = event.target.closest("[data-run]");
  if (!item) return;
  batchDialog.close();
  if (item.dataset.run !== state.run) navigate({ run: item.dataset.run, action: 0 });
  byId("batch-open")?.focus();
};
byId("files-open").onclick = () => {
  if (!selected) return;
  const id = selected.plan.id;
  byId("files-run").textContent = id;
  byId("files").innerHTML = selected.files.map((name) =>
    `<a class="file-item" download href="${fileUrl(id, name)}"><code>${esc(name)}</code><span>下载 ↓</span></a>`).join("");
  filesDialog.showModal();
};
byId("overview-open").onclick=()=>navigate({view:"overview",...resetComparison});
byId("refresh").onclick = refresh;
window.addEventListener("popstate", () => {
  state = fromLocation();
  navigate({}, "replaceState");
});
refresh();
