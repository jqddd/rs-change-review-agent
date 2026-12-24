// Offline DOM tests of the evidence report. No external resources are enabled.
import {JSDOM,VirtualConsole} from "../RSPi/node_modules/.pnpm/jsdom@31.0.1/node_modules/jsdom/lib/api.js";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import assert from "node:assert/strict";
const path=join(import.meta.dirname,"变化监测实测.html");
const preview=process.argv[2]==="--test-template";
let html;
if(preview){
 const ci={included:1,low:0,high:0},goals=["甲","乙","丙","丁","戊"];
 const v={title:"test",score:0,micro:0,fp:0,fn:0,iou:0,tasks:Object.fromEntries(goals.map(k=>[k,0]))};
 const arm={agent:v,fixed_01:v,table_cf:v,strict_vote:v};
 const rates={n:0,by_request:0,by_question:0,by_task:0};
 const rows=Array.from({length:14},(_,i)=>({p:"rgb",id:"example"+i,t:i?"T06":"T02",g:"T02",d:"sample",
   m:"example",r:"other",ok:false,n:0,s:i?"无产物":"完成",state:"test",q:"Test "+i+" <b>hi</b>",h:"sample",rh:"sample",scores:[0,null,null,0]}));
 const data={baseline:"fixed_01",manual:"table_cf",order:Object.keys(arm),arm,goals,items:rows,primary_ci:ci,ci:{table_cf:ci,strict_vote:ci},rates:{agent:rates,rules:rates},tasks:{T02:"道路",T06:"耕地"},n:1,by_goal:[],small:[],sensor:[],facts:{one:1,none:2,multi:5},generic:{n:1,specific:0,generic:null},runs:{},lower:0};
 html=readFileSync(join(import.meta.dirname,"viewer.template.html"),"utf8").replace("{{OBSERVATIONS}}",JSON.stringify(data).replaceAll("<","\\u003c"));
}else html=readFileSync(path,"utf8");
assert.ok(!html.includes("{{OBSERVATIONS}}")&&!html.includes("/Users/")&&!html.includes("https://"));
const errors=[],warnings=[];
const vc=new VirtualConsole();
vc.on("jsdomError",e=>errors.push(e));vc.on("error",e=>errors.push(e));vc.on("warn",e=>warnings.push(e));
const dom=new JSDOM(html,{runScripts:"dangerously",virtualConsole:vc});
const w=dom.window,d=w.document,$=id=>d.getElementById(id);
const data=JSON.parse($("observations").textContent);
const all=s=>Array.from(d.querySelectorAll(s));
assert.deepEqual(errors,[]);
assert.equal(all("[id]").length,new Set(all("[id]").map(el=>el.id)).size);
assert.equal(all("#compare option").length,data.order.length-1);
assert.equal($("compare").value,data.baseline);
for(const entry of Array.from($("compare").options)){
 $("compare").value=entry.value;$("compare").dispatchEvent(new w.Event("change"));
 assert.equal(all("#bars .bar").length,10);assert.equal(all("#scores b").length,3);
 assert.equal(all("#scores b")[1].textContent,(data.arm[entry.value].score*100).toFixed(2)+"%");
 assert.ok(all("#bars .bar").every(v=>parseFloat(v.style.width)>=0 && parseFloat(v.style.width)<=100));
 assert.ok(!/NaN|undefined/.test($("effect").textContent));
}
$("compare").value=data.baseline;$("compare").dispatchEvent(new w.Event("change"));
for(const btn of all("nav button")){
 btn.click();assert.equal(all("main>section:not([hidden])").length,1);
 assert.equal($("records").hidden,btn.dataset.show!=="records");
}
d.querySelector("button[data-show=records]").click();assert.equal(all("#items tbody tr").length,12);
$("next").click();assert.match(d.querySelector("#items tbody button").textContent,/^13 /);
$("prev").click();assert.match(d.querySelector("#items tbody button").textContent,/^1 /);
d.querySelector("#items tbody button").click();assert.equal($("detail").hidden,false);
assert.ok($("detail").textContent.includes(data.items[0].q));assert.equal(all("#detail b").length,0);
$("query").value="###NoResults###";$("query").dispatchEvent(new w.Event("input"));
assert.ok($("items").hidden);assert.equal($("pagecount").textContent,"0 / 0");
$("clear").click();await Promise.resolve();assert.equal($("query").value,"");
for(const t of Array.from($("target").options)){
 $("target").value=t.value;$("target").dispatchEvent(new w.Event("change"));
 const count=data.items.filter(v=>!t.value||v.t===t.value).length;
 assert.equal(all("#items tbody tr").length,Math.min(12,count));
}
$("target").value="";$("target").dispatchEvent(new w.Event("change"));
for(const t of Array.from($("outcome").options)){
 $("outcome").value=t.value;$("outcome").dispatchEvent(new w.Event("change"));
 const count=data.items.filter(v=>!t.value||v.s===t.value).length;
 assert.equal(all("#items tbody tr").length,Math.min(12,count));
}
if(!preview){
 assert.equal(data.items.length,1087);assert.equal(data.order.length,17);assert.equal(all("#many tbody tr").length,18);
 assert.equal(all("#sensors tbody tr").length,4);assert.equal(all("#delivery tbody tr").length,9);
 assert.equal(all("#receipts tbody tr").length,7);assert.ok(!/undefined|NaN/.test(d.querySelector("main").textContent));
 assert.equal(data.items.filter(v=>["完成","待复核"].includes(v.s)).length,data.rates.agent.n);
}
assert.deepEqual(errors,[]);assert.deepEqual(warnings,[]);
console.log(preview?"Template verified":"Local evidence verified",data.items.length,"records",data.order.length-1,"comparators, filtering, pager, details and readback");
dom.window.close();
