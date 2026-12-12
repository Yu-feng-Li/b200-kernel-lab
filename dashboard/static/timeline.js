import {byId,esc,getJSON,plot,number,chartBox} from "./ui.js";

const palette = {"MMA":"#71dec1","TMA":"#6bb8f0","Scale / Softmax":"#c89ae2",
  "Epilogue":"#99aaf2","同步等待":"#dbab70","其他":"#8894a4"};
function category(name) {
  if (name.startsWith("wait_")) return "同步等待";
  if (/mma/i.test(name)) return "MMA";
  if (/tma/.test(name)) return "TMA";
  if (/store|writeback/.test(name)) return "Epilogue";
  if (/scale|softmax|quantize|correct/.test(name)) return "Scale / Softmax";
  return "其他";
}

function cycleAnchor(spans) {
  for (const phase of ["softmax_quantize_p", "weighted_relu_store", "mma_issue"]) {
    const warps = new Map();
    for (const span of spans) {
      if (span.phase !== phase) continue;
      if (!warps.has(span.warp)) warps.set(span.warp, []);
      warps.get(span.warp).push(span.start_ns);
    }
    for (const warp of [...warps.keys()].sort((a,b)=>a-b)) {
      const marks = warps.get(warp);
      if (marks.length >= 4) return {warp, phase, marks:marks.sort((a,b)=>a-b)};
    }
  }
}

function draw(trace) {
  const warps=[...new Set(trace.spans.map(s=>s.warp))].sort((a,b)=>a-b);
  const phases=new Map(warps.map(w=>[w,new Set()]));
  const groups=new Map();
  const waits=[];
  for (const s of trace.spans) {
    const kind=category(s.phase);
    phases.get(s.warp).add(kind);
    if (!groups.has(kind)) groups.set(kind,[]);
    groups.get(kind).push([warps.indexOf(s.warp),s.start_ns,s.end_ns,s.phase]);
    if (kind==="同步等待") waits.push(s.end_ns-s.start_ns);
  }
  waits.sort((a,b)=>a-b);
  const p95=waits[Math.ceil(waits.length*.95)-1];
  byId("trace-summary").textContent=trace.spans.length+" 个区间 · 已观测跨度 "+number(trace.duration_ns/1000,3)+" µs"+
    (waits.length?" · 红边标记长等待 · 本 CTA P95 为 "+number(p95)+" ns":"");
  const labels=warps.map(w=>{
    const observed=phases.get(w);
    const role=["MMA","TMA","Epilogue","Scale / Softmax"].find(k=>observed.has(k));
    return "Warp "+w+(role?" · "+role:"");
  });
  return plot("warp-chart",{legend:{top:0,type:"scroll"},toolbox:{right:8,top:24,feature:{dataZoom:{yAxisIndex:"none"},restore:{}}},
    grid:{left:10,right:24,top:63,bottom:58,containLabel:true},
    xAxis:{type:"value",min:0,max:trace.duration_ns,axisLabel:{formatter:v=>number(v/1000,2)+" µs"}},
    yAxis:{type:"category",inverse:true,data:labels},
    dataZoom:[{type:"inside",xAxisIndex:0,filterMode:"weakFilter",moveOnMouseMove:true},{type:"slider",xAxisIndex:0,filterMode:"weakFilter",bottom:5}],
    tooltip:{trigger:"item",renderMode:"richText",formatter:p=>{
      const [w,s,e,phase]=p.value;
      return labels[w]+" · "+phase+"\n"+s+" → "+e+" ns\n"+(e-s)+" ns · "+number((e-s)/1000,3)+" µs\nCTA 已观测跨度的 "+number((e-s)/trace.duration_ns*100,2)+"%";
    }},
    series:[...groups].map(([name,data])=>({name,type:"custom",itemStyle:{color:palette[name]},encode:{x:[1,2],y:0},
      data,renderItem(params,api){
        const w=api.value(0), left=api.coord([api.value(1),w]), right=api.coord([api.value(2),w]);
        const h=Math.min(22,api.size([0,1])[1]*.62);
        const shape=window.echarts.graphic.clipRectByRect({x:left[0],y:left[1]-h/2,width:Math.max(.8,right[0]-left[0]),height:h},params.coordSys);
        if (shape) return {type:"rect",shape,style:{fill:palette[name],stroke:name==="同步等待" && api.value(2)-api.value(1)>=p95?"#ff795e":undefined}};
      }}))});
}

export async function loadTimeline(id,signal,scenario) {
  const host=byId("warp-preview");
  let version=0;
  async function show(row) {
    const seq=++version;
    try {
      const params=new URLSearchParams(row ? {cta:row.cta.join(","),launch:row.launch} : {});
      if(scenario) params.set("scenario",scenario);
      const query=params.size ? "?"+params : "";
      const trace=await getJSON("/api/runs/"+encodeURIComponent(id)+"/timeline"+query,signal);
      if(signal.aborted || seq!==version) return;
      if (!row) {
        const key=r=>r.launch+":"+r.cta.join(",");
        const badges=Object.entries(trace.landmarks);
        host.innerHTML='<label>CTA <select id="trace-cta">'+trace.ctas.map((r,i)=>{
          const marks=badges.filter(([,v])=>key(r)===key(v)).map(([k])=>({earliest:"最早",median:"中位跨度",tail:"最晚结束"})[k]);
          return '<option value="'+i+'">Launch '+r.launch+' · ('+r.cta.join(", ")+') · '+number(r.duration_ns/1000,3)+' µs '+marks.join(" / ")+'</option>';
        }).join("")+'</select></label> <button class="button" id="cycle-focus" hidden>聚焦稳态单循环节</button><span id="cycle-period"></span><p id="trace-summary"></p>'+chartBox("warp-chart","可缩放的多 Warp 时间线");
        byId("trace-cta").onchange=e=>show(trace.ctas[Number(e.target.value)]);
      }
      const chart=draw(trace);
      const anchor=cycleAnchor(trace.spans);
      const button=byId("cycle-focus"), period=byId("cycle-period");
      button.hidden=!chart || !anchor;
      period.textContent="";
      if (!button.hidden) {
        const {marks,warp,phase}=anchor;
        const i=Math.floor(marks.length/2)-1;
        const gaps=marks.slice(1).map((v,j)=>v-marks[j]).sort((a,b)=>a-b);
        const median=(gaps[Math.floor((gaps.length-1)/2)]+gaps[Math.floor(gaps.length/2)])/2;
        period.textContent=" · CTA 中位周期 "+number(median,1)+" ns · Warp "+warp+" / "+phase;
        button.onclick=()=>chart.dispatchAction({type:"dataZoom",startValue:marks[i],endValue:marks[i+2]});
        button.title="循环 "+i+"–"+(i+1)+"（从 0 计数）";
      }
    } catch(e) {if(!signal.aborted && seq===version) host.innerHTML='<p>'+esc(e.message)+'</p>';}
  }
  await show();
}
