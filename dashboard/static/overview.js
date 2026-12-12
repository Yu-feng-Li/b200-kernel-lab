import {benchSelection, readTiming, speedup} from "./bench.js";
import {panel,esc,labels,getJSON} from "./ui.js";

const showcases = [
  ["G6", "Dense GEMM", "Q 下投影", "cuBLASLt"],
  ["G7", "Grouped GEMM", "8 专家", "逐专家 cuBLASLt"],
  ["A3_fp8", "Sparse MLA", "K = 512", "FlashInfer"],
];

// Decorative tile patterns, distinct from the quantitative bars below.
function tiles(kind) {
  let cells = "";
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const on = [x >= 3 && y <= 4, Math.floor(x/2) === Math.floor(y/2),
        x <= y && (x*5+y*3)%7 < 3][kind];
      const opacity = on ? 0.95 - 0.035*(x+y) : 0.09 + (x+y)%3*0.035;
      cells += `<rect x="${x*10}" y="${y*10}" width="8" height="8" rx="1.6" opacity="${opacity}"/>`;
    }
  }
  return `<svg aria-hidden="true" viewBox="0 0 78 78" fill="currentColor">${cells}</svg>`;
}

export async function renderOverview({records,cases,sceneKey,sceneNames,hasView,signal,families}) {
  const loads=new Map();
  const groups = families.slice(0,3);
  const scenes = groups.flatMap(([,entries]) => Object.keys(entries));
  const history = [...cases.keys()].filter(scene => !scenes.includes(scene));
  const rows=await Promise.all(scenes.map(async scene=>{
    const eligible=records.filter(r=>["passed","archived"].includes(r.state) && hasView(r,scene,"bench"));
    const record=eligible.find(r=>r.accepted_scenes.includes(scene));
    const row={scene,record};
    if(!record) return row;
    if(!loads.has(record.id)) loads.set(record.id,getJSON("/api/runs/"+encodeURIComponent(record.id),signal));
    try {
      const run=await loads.get(record.id);
      const groups=(run.bench_metrics||[]).filter(g=>sceneKey(g.scenario)===scene);
      const g=groups.find(({scenario:s})=>scene.startsWith("A")
        ? s.kv_dtype==="fp8" && (s.distribution || "packed")===(["A3_fp8","A3_long"].includes(scene)?"gaussian":"packed")
        : s.dtype==="nvfp4");
      if(!g) return row;
      const mode = scene.startsWith("A4") ? "cold_slots"
        : (run.plan.tune_lt || scene.startsWith("A") ||
           (scene === "G7" && g.implementations.some(r=>readTiming(r,"warm_graph_paired")))) ? "warm_graph_paired" : "warm_graph";
      const {primary, reference} = benchSelection([g],{timing:mode});
      if (!primary || !reference) return row;
      const ratio = speedup(primary,reference,mode);
      if (ratio > 0) Object.assign(row,{ratio,mode,group:g,primary,reference});
    } catch(e){if(signal.aborted) throw e;row.error=true;}
    return row;
  }));
  if(signal.aborted) return;
  const links=(r,v)=>{
    const record = r.record && hasView(r.record,r.scene,v) ? r.record : null;
    if(!record) return "";
    const q=new URLSearchParams({scene:r.scene,run:record.id,view:v});
    if (r.group) q.set("variant",r.group.scenario.id);
    if(v==="bench" && r.group) for(const [k,value] of Object.entries({
      format:r.group.scenario.dtype,timing:r.mode,baseline:r.reference.name})) if(value) q.set(k,value);
    return "?"+esc(q.toString());
  };
  const sections = [
    ["Dense GEMM", rows.filter(r => /^G[1-6]$/.test(r.scene))],
    ["Grouped GEMM", rows.filter(r => r.scene === "G7")],
    ["FP8 Attention", rows.filter(r => r.scene.startsWith("A"))],
    ["Decode 泛化", rows.filter(r => /^[DH]/.test(r.scene))],
    ["全部", rows],
  ];
  const cards = showcases.map(([key, name, detail, library], i) => {
    const row = rows.find(r => r.scene === key);
    const url = links(row,"bench");
    const rival = key === "G7" && row.reference?.backend
      ? row.reference.name.split(" ")[0] : library;
    return `<a class="highlight" ${url ? `href="${url}"` : ""}>
      ${tiles(i)}<span>${name} <small>${i === 2 ? "FP8" : "NVFP4"}</small></span>
      <strong>${row.ratio ? row.ratio.toFixed(3)+"×" : "—"}</strong>
      <span>${detail} · 对比 ${esc(rival)}</span></a>`;
  }).join("");
  const valid = rows.filter(r => r.ratio);
  document.getElementById("context").textContent =
    `NVIDIA B200   /   SM100     ·     ${valid.length} 个可比场景     ·     单卡合成输入`;
  panel.innerHTML = `<div class="highlights">${cards}</div>
    <section class="matrix card">
      <div class="matrix-heading"><h2>场景对比</h2>
      <div role="group" aria-label="筛选算子">${sections.map(([name], i) =>
        `<button type="button" data-section="${i}">${name}</button>`).join("")}</div></div>
      <div id="results" aria-live="polite"></div>
    </section>`;
  const buttons = panel.querySelectorAll("[data-section]");
  const results = panel.querySelector("#results");
  function show(index) {
    buttons.forEach((b,i) => b.setAttribute("aria-pressed", i === index));
    const items = sections[index][1];
    const maxGain = Math.max(0.25, ...items.filter(r => r.ratio).map(r => r.ratio - 1));
    const span = Math.ceil(maxGain * 4) / 4;
    const left = Math.ceil(20 * Math.max(0.05, ...items.filter(r => r.ratio).map(r => 1 - r.ratio))) / 20;
    const origin = 100*left/(left+span);
    const body = items.map(r => {
      const url = links(r,"bench");
      const s = r.group?.scenario;
      const dims = s?.M ? [s.M,s.N,s.K].join(" × ") : s ? `B${s.B} · H${s.H_q} · KV ${s.S_kv}` : "";
      const label = `<span class="case-code">${esc(r.scene)}</span><span>${esc(sceneNames[r.scene])}<small>${esc(dims)}</small></span>`;
      const title = url ? `<a class="op-name" href="${url}">${label}</a>` : `<span class="op-name">${label}</span>`;
      if (!r.ratio) return `<div class="matrix-row">${title}<span class="missing">${r.error ? "读取失败" : r.record ? "缺少同口径对照" : "暂无数据"}</span></div>`;
      const delta = 100*(r.ratio-1)/(span+left);
      const latency = row => readTiming(row,r.mode).median_us.toFixed(3);
      const views = ["ncu","iket"].map(v => {
        const href = links(r,v);
        return href ? `<a href="${href}" aria-label="${esc(r.scene)} ${v}">${v.toUpperCase()}</a>` : "";
      }).join("");
      const lib = r.reference.name;
      return `<div class="matrix-row ${r.ratio < 1 ? "slower" : ""}">
        ${title}
        <span class="protocol" title="${esc(r.primary.name+" / "+lib)}">${esc(labels[r.mode])}<small>${esc(lib)}</small></span>
        <span class="time self">${latency(r.primary)}</span><span class="time ref">${latency(r.reference)}</span>
        <a class="gain" href="${url}" aria-label="${esc(r.scene)} 倍率 ${r.ratio.toFixed(3)}">
          <span class="track"><i style="left:${Math.max(0,origin+Math.min(0,delta))}%;width:${Math.abs(delta)}%"></i></span>
          <b>${r.ratio.toFixed(3)}×</b></a>
        <span class="tools">${views}</span></div>`;
    }).join("");
    results.style.setProperty("--origin",origin+"%");
    results.innerHTML = `<div class="matrix-row matrix-head"><span>算子 / 形状</span><span>计时 / 对照</span>
        <span>自研 µs</span><span>对照 µs</span><span>相对倍率</span><span>分析</span></div>
      ${body}<div class="matrix-note">倍率 = 对照延迟 ÷ 自研延迟。竖线为 1×，向右更快，向左更慢。<span>当前横轴 ${(1-left).toFixed(2)}× – ${(1+span).toFixed(2)}×</span></div>`;
  }
  buttons.forEach((b,i) => b.onclick = () => show(i));
  const initial = sections.findIndex(([,items]) => items.some(r => r.ratio));
  show(initial < 0 ? sections.length - 1 : initial);
  if (history.length) panel.insertAdjacentHTML("beforeend",
    `<details class="card archive"><summary>历史实验 · ${history.length} 个场景</summary><div class="card-body">${history.map(s =>
      `<a class="button" href="?view=bench&amp;scene=${encodeURIComponent(s)}">${esc(s)}</a>`).join(" ")}</div></details>`);
}
