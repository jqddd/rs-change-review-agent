// Evaluate all local interactions without loading outside resources.
import {JSDOM,VirtualConsole} from "../RSPi/node_modules/.pnpm/jsdom@31.0.1/node_modules/jsdom/lib/api.js";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import assert from "node:assert/strict";
const test=process.argv[2]==="--test-template";
const html=readFileSync(test?0:join(import.meta.dirname,"独立复验.html"),"utf8");
assert.ok(!/https?:\/\/|\/Users\/|\{\{VERIFIED\}\}|<iframe|fetch\(/i.test(html));
const errors=[],vc=new VirtualConsole();
vc.on("jsdomError",e=>errors.push(e));vc.on("error",e=>errors.push(e));
const dom=new JSDOM(html,{runScripts:"dangerously",virtualConsole:vc}),w=dom.window,d=w.document;
const $=t=>d.getElementById(t),all=s=>Array.from(d.querySelectorAll(s));
const source=JSON.parse($("verified").textContent).panels;
const pick=(id,k)=>{$(id).value=k;$(id).dispatchEvent(new w.Event("change"))};
const pc=n=>n==null?"—":(n*100).toFixed(2)+"%";
function safe(){
 assert.deepEqual(errors,[]);
 assert.equal(all("[id]").length,new Set(all("[id]").map(v=>v.id)).size);
 assert.doesNotMatch(d.querySelector("main").textContent,/NaN|Infinity|undefined|\[object Object\]/);
 assert.equal(all("main em,main script,#words i,#words iframe").length,0);
}
let tests=0;
for(const [phase,k] of [["fresh",22],["development",6],["fresh",22]]){
 $(phase).click();
 const p=source[phase];
 assert.equal($(phase).getAttribute("aria-pressed"),"true");
 assert.equal($("compare").options.length,k);
 assert.equal($("compare").value,"0");
 assert.equal($("sensorBlock").hidden,phase!=="development");
 assert.equal(all("#services tbody tr").length,3);
 if(!test){
  assert.equal($("factorPanel").hidden,phase!=="fresh");
  assert.equal($("jointPanel").hidden,phase!=="development");
  assert.equal(all("#factorTable tbody tr").length,4);
  assert.equal(all("#effects tbody tr").length,6);
  assert.equal(all("#jointTable tbody tr").length,3);
  assert.equal(p.total,phase==="fresh"?966:1087);
  assert.equal(p.questions.length,phase==="fresh"?50:41);
  assert.equal(p.switches,phase==="fresh"?713:882);
  assert.equal(p.questions.reduce((n,z)=>n+z.n,0),p.total);
  assert.equal(Object.keys(p.coverage.agent.tasks).length,phase==="fresh"?5:9);
  assert.equal(p.selection.agent.multi+p.selection.agent.single+p.selection.agent.none,p.total);
 }
 for(let i=0;i<p.comparison.length;i++){
  pick("compare",String(i));const r=p.comparison[i];
  assert.equal($("a").textContent,pc(r.agent));assert.equal($("b").textContent,pc(r.fixed));
  assert.equal($("details").hidden,!!r.missing);
  assert.equal(all("#graph .track").length,r.missing?0:5);
  if(!r.missing){
   assert.equal(r.breakdown.reduce((s,v)=>s+v.n,0),r.samples);
   assert.ok(Math.abs(r.gap-(r.agent-r.fixed))<1e-12);
   assert.ok(Math.abs(r.breakdown.reduce((s,v)=>s+v.a,0)/5-r.agent)<1e-12);
  }
  tests++;safe();
 }
 for(const a of ["original","rules"])for(const metric of ["correct_delivery","automatic"]){
  pick("peer",a);pick("rate",metric);
  const rec=p.wins[a][metric];
  assert.ok($("movement").textContent.includes("增加 "+rec.gain+" 条"));
  assert.equal(all("#bytask tbody tr").length,Object.keys(p.coverage.agent.tasks).length+1);
  for(const opt of $("filter").options){
   pick("filter",opt.value);
   const group=p.questions.filter(r=>!opt.value||r.task===opt.value);
   const rows=all("#words tbody tr");
   assert.equal(rows.length,group.length);
   for(let j=0;j<rows.length;j++){
    assert.ok(rows[j].textContent.includes(group[j].q));
    const r=group[j];
    assert.equal(rows[j].cells[1].textContent,r.agent[metric==="automatic"?"auto":"hit"]+"/"+r.n);
   }
   tests++;safe();
  }
 }
}
console.log(test?"Isolated fixture":"Verified evidence",tests,"interactions, two cohorts, no runtime errors");
dom.window.close();
