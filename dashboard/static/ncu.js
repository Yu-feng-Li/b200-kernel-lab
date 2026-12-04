import {plot, number, pct, cell, table, chartBox, card} from "./ui.js";

export function symbolLabel(symbol = "") {
  const library = String(symbol || "").match(/nvjet_sm100_.*?_(\d+x\d+)_/i);
  if (library) return "cuBLASLt " + library[1].replace("x", "×");
  const mma = String(symbol || "").match(/MMAAtom_ThrID(10|21)_ShapeMNK(128|256)(\d+)64_/);
  return mma ? mma[1][0] + "-CTA · " + mma[2] + "×" + mma[3] + "×64" : "";
}

const counters = [["compute_sol","Compute SOL"], ["memory_sol","Memory SOL"], ["dram_sol","DRAM SOL"],
  ["tensor_active","Tensor Active"], ["sm_active","SM Active"], ["l2_hit","L2 Hit"]];
const ratio = (a,b) => Number.isFinite(a) && b > 0 ? a/b : null;
const change = (a,b) => ratio(a,b) === null ? "—" : pct(100*(a/b-1),1);
const traffic = c => Number.isFinite(c.read_bytes) && Number.isFinite(c.write_bytes) ? c.read_bytes+c.write_bytes : null;

export function compareTable(actions, names, selected) {
  const ref = actions[selected].counters || {};
  return card("同批采集对照", "倍率与变化量相对当前选中的采集对象", table(
    ["采集对象", "内核 µs", "延迟加速比", "寄存器 / 线程", "寄存器变化", "DRAM 流量变化"], actions.map((a,i)=>{
      const c=a.counters || {}, speed=ratio(ref.duration_ns,c.duration_ns);
      return [cell(names[i],symbolLabel(a.kernel)),number(c.duration_ns/1000,3), speed===null?"—":number(speed,3)+"×",
        number(c.registers_per_thread,0),change(c.registers_per_thread,ref.registers_per_thread),change(traffic(c),traffic(ref))];
    }))) + '<div class="panel-grid">'+card("利用率对比","各指标使用各自计数器的分母",chartBox("compare-sol","各实现硬件利用率"))
    +card("Top Stall 对比","各对象前六项的并集；缺失值留空",chartBox("compare-stalls","各实现 Warp 等待原因"))+'</div>';
}

export function plotComparisons(actions,names) {
  const stalls=[...new Set(actions.flatMap(a=>(a.stalls||[]).slice(0,6).map(s=>s.name)))];
  function grouped(id,labels,values) {
    plot(id,{xAxis:{type:"category",data:labels,axisLabel:{rotate:30,interval:0}},yAxis:{type:"value",name:"%"},
      grid:{left:12,right:12,top:28,bottom:40,containLabel:true},
      series:actions.map((a,i)=>({name:names[i],type:"bar",data:values(a)}))});
  }
  grouped("compare-sol",counters.map(c=>c[1]),a=>counters.map(([k])=>a.counters?.[k]??null));
  grouped("compare-stalls",stalls,a=>stalls.map(k=>a.stalls?.find(s=>s.name===k)?.value??null));
}

export function plotRoof(points) {
  const roofs=points.map(p=>p.roof);
  const lo=Math.min(...roofs.map(r=>r.intensity))/3, hi=Math.max(...roofs.map(r=>r.intensity))*3;
  const ceilings=[];
  for (const {name,roof:r} of points) {
    const bw=r.dram_peak_gbps/1000;
    if (!(bw>0)) continue;
    const xs=[lo,hi], ridge=r.tensor_peak_tflops/bw;
    if (ridge>lo && ridge<hi) xs.push(ridge);
    ceilings.push({name:name+" 上限",type:"line",silent:true,showSymbol:false,lineStyle:{type:"dashed",opacity:0.55},
      data:xs.sort((a,b)=>a-b).map(x=>[x,Math.min(x*bw,r.tensor_peak_tflops||Infinity)])});
  }
  plot("roofline",{tooltip:{trigger:"item",renderMode:"richText",formatter:p=>p.seriesName+"\n"+number(p.value[0])+" FLOP/B · "+number(p.value[1])+" TFLOP/s"},
    xAxis:{type:"log",name:"FLOP/B",nameLocation:"middle",nameGap:24},yAxis:{type:"log",name:"TFLOP/s"},
    grid:{left:12,right:28,top:30,bottom:62,containLabel:true},
    series:[...ceilings,...points.map(({name,roof})=>({name,type:"scatter",symbolSize:13,data:[[roof.intensity,roof.tflops]]}))]});
}
