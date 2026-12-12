import {benchSelection, readTiming, speedup} from "./bench.js";
import {panel,esc,number,labels,dtypeLabel,table,cell,card,chartBox,plot,getJSON,kpi} from "./ui.js";

const colors = ["#64c9b1", "#73a7db", "#ac98d0"];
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
      for(const mode of [scene.startsWith("A4") ? "cold_slots" : (run.plan.tune_lt || scene.startsWith("A")) ? "warm_graph_paired" : "warm_graph"]){
        const config=benchSelection([g],{timing:mode});
        if (config.mode!==mode || !config.reference || !config.primary) continue;
        const ratio=speedup(config.primary,config.reference,mode);
        if(!(ratio>0)) continue;
        Object.assign(row,{ratio,mode,group:g,primary:config.primary,reference:config.reference,
          medium:readTiming(config.primary,mode).mode});
        break;
      }
    } catch(e){if(signal.aborted) throw e;row.error=true;}
    return row;
  }));
  if(signal.aborted) return;
  const links=(r,v)=>{
    const record=v==="bench"?r.record:records.find(b=>b.profile_scenes?.includes(r.scene) && hasView(b,r.scene,v)) ||
      records.find(b=>b.id===r.record?.id && hasView(b,r.scene,v)) ||
      records.find(b=>hasView(b,r.scene,v));
    if(!record) return "";
    const q=new URLSearchParams({scene:r.scene,run:record.id,view:v});
    if(v==="bench" && r.group) for(const [k,value] of Object.entries({variant:r.group.scenario.id,
      format:r.group.scenario.dtype,timing:r.mode,baseline:r.reference.name})) if(value) q.set(k,value);
    return "?"+esc(q.toString());
  };
  const valid=rows.filter(r=>r.ratio);
  const fp4=valid.filter(r=>r.scene.startsWith("G"));
  const peak=Math.max(...fp4.map(r=>r.primary.tflops*r.primary.median_us/readTiming(r.primary,r.mode).median_us));
  const mla=["A3_fp8","A3_long","A3_layer_fp8"].map(scene=>number(rows.find(r=>r.scene===scene)?.ratio,3)+"×");
  panel.innerHTML='<div class="kpis">'+[
    kpi("冻结通过场景",String(valid.length)," / "+scenes.length,"同批次、同精度对照"),
    kpi("FP4 最高倍率",number(Math.max(...fp4.map(r=>r.ratio)),3),"×","Dense 与 Grouped"),
    kpi("FP4 峰值吞吐",number(peak,0),"TFLOP/s","NVFP4 · 各场景所示口径"),
    '<div class="kpi"><span class="kpi-label">FP8 MLA · 配对热 Graph</span><div class="mla-ratios">'+mla.map((value,i)=>'<div><strong>'+esc(value)+'</strong><small>'+["短序列","长序列","单层"][i]+'</small></div>').join("")+'</div></div>',
  ].join("")+'</div>'+card("相对基线倍率","库或对照延迟 ÷ 主实现延迟 · 1× 为持平",chartBox("overview-chart","场景相对基线倍率"))+
    card("场景状态","冻结验收批次 · Indexer 冷轮转，MLA 配对热 Graph，选优 GEMM 配对热 Graph，历史 GEMM 热 Graph。",table(
      ["分组","场景","状态","主实现 / 对照","计时口径","自研 / 库（µs）","倍率","视图"],rows.map(r=>{
        const jump=links(r,"bench");
        return [groups.find(([,entries])=>Object.hasOwn(entries,r.scene))[0],{html:jump?'<a href="'+jump+'">'+esc(r.scene)+'</a>':esc(r.scene)},r.error?"读取失败":!r.record?"无实测":!r.ratio?"缺少同口径对照":r.record.state==="passed"?"通过":"已归档",
          r.primary?cell(r.primary.name+" / "+r.reference.name,dtypeLabel(r.primary.dtype)+" / "+dtypeLabel(r.reference.dtype)):cell(sceneNames[r.scene]||r.scene),
          labels[r.medium]||"—",r.ratio ? [r.primary,r.reference].map(x=>number(readTiming(x,r.mode).median_us,3)).join(" / ") : "—",r.ratio?number(r.ratio,3)+"×":"—",{html:["bench","ncu","iket"].map(v=>{
            const url=links(r,v);return url?'<a href="'+url+'">'+v.toUpperCase()+'</a>':"";
          }).filter(Boolean).join(" · ")}];
      })));
  const summary=panel.querySelector("tbody");
  summary.onclick=e=>{
    if (e.target.closest("a")) return;
    const link=e.target.closest("tr")?.querySelector("a");
    if(link) location.assign(link.href);
  };
  if(history.length) panel.insertAdjacentHTML("beforeend",'<details class="card block"><summary>历史实验归档（可选查看）</summary><div class="card-body">'+history.map(s=>'<a class="button" href="?view=bench&amp;scene='+encodeURIComponent(s)+'">'+esc(s)+'</a>').join(" ")+'</div></details>');
  const chart=plot("overview-chart",{xAxis:{type:"category",data:valid.map(r=>r.scene),axisLabel:{interval:0,rotate:37}},
    yAxis:{type:"value",name:"倍率 ×"},series:[{type:"bar",name:"相对基线",data:valid.map(r=>({value:r.ratio,itemStyle:{color:colors[groups.findIndex(([,entries])=>Object.hasOwn(entries,r.scene))]}})),
      markLine:{symbol:"none",data:[{yAxis:1}]}}]});
  chart?.on("click",p=>{if(valid[p.dataIndex]) location.search=links(valid[p.dataIndex],"bench").replaceAll("&amp;","&");});
}
