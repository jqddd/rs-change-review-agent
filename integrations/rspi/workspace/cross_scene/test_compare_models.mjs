import {JSDOM,VirtualConsole} from "../RSPi/node_modules/.pnpm/jsdom@31.0.1/node_modules/jsdom/lib/api.js";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import assert from "node:assert/strict";
const html=readFileSync(join(import.meta.dirname,"固定流程对照.html"),"utf8");
assert.doesNotMatch(html,/http[s]?:|fetch\(|<iframe|\.codex|\/Users\/|\{\{PANEL\}\}/);
const errors=[],vc=new VirtualConsole();vc.on("jsdomError",e=>errors.push(e));vc.on("error",e=>errors.push(e));
const dom=new JSDOM(html,{runScripts:"dangerously",virtualConsole:vc}),w=dom.window,d=w.document;
const $=n=>d.getElementById(n),all=s=>[...d.querySelectorAll(s)],pc=v=>(v*100).toFixed(2)+"%";
const panels=JSON.parse($("dataset").textContent);
assert.equal($("panel").options.length,panels.length);
if(process.argv.includes("--final"))assert.equal(panels.length,9);
let n=0;
for(const [i,r] of panels.entries()){
 $("panel").value=i;$("panel").dispatchEvent(new w.Event("change"));
 assert.equal($("agent").textContent,pc(r.agent.f));
 assert.equal($("baseline").textContent,pc(r.fixed[r.best].f));
 assert.equal($("tiny").hidden,!r.tiny);
 const buttons=all("#matrix button");assert.equal(buttons.length,12);
 for(const [j,v] of buttons.entries()){
  v.click();assert.equal($("baseline").textContent,pc(r.fixed[j].f));
  assert.equal(all("#matrix button[aria-pressed='true']").length,1);
  assert.equal(v.getAttribute("aria-pressed"),"true");
  assert.equal(all("#tasks tr").length,5);
  assert.equal(all("#detail tr").length,r.source.length);
  assert.equal(all("#detail tr").reduce((n,v)=>n+parseInt(v.children[1].textContent),0),r.n);
  assert.doesNotMatch(d.querySelector("main").textContent,/\[object|undefined|NaN|Infinity/);
  assert.equal($("delta").textContent.split(" ")[0].replace("+",""),((r.agent.f-r.fixed[j].f)*100).toFixed(2).replace("-0.00","0.00"));
  n++;
 }
 $("best").click();assert.equal($("baseline").textContent,pc(Math.max(...r.fixed.map(x=>x.f))));
}
assert.deepEqual(errors,[]);console.log(panels.length,"cohorts",n,"fixed combination checks OK");
dom.window.close();
