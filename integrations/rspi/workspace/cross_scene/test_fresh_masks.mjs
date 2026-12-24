// Offline regression checks for the original-image index, without loading any outside resource.
import {JSDOM,VirtualConsole} from "../RSPi/node_modules/.pnpm/jsdom@31.0.1/node_modules/jsdom/lib/api.js";
import {readFileSync,existsSync,realpathSync} from "node:fs";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import assert from "node:assert/strict";
const here=import.meta.dirname,file=join(here,"复验逐图核验.html"),preview=process.argv.includes("--test-template");
let html;
if(preview){
 const status=(n)=>({tool:"A",match:n<2,auto:n<1,status:n===1?"needs_review":n===3?"needs_input":"completed",detected:"T03",
    mask:n===3?null:["a.png",[n,1,n,0]],reason:"no_eligible_tool"});
 const rows=Array.from({length:4},(_,i)=>({id:"Ksample"+i,i:i+1,q:"<a> Example "+i,task:"T03",goal:"g",side:256,
   src:"sample"+(i%2),candidates:i?["A"]:["A","B"],a:status(i),b:status((i+2)%4),r:status((i+1)%4),pair:["p.png","q.png"],label:"label.png",
   positive:5,fixed:{A:["b.png",[30,4,1,5]]},best:"A",shared:i!==3}));
 html=readFileSync(join(here,"fresh_masks.template.html"),"utf8").replace("{{MASK_INDEX}}",JSON.stringify({rows,compared:3,reports:{agent:"x",rules:"y",original:"z"}}).replaceAll("<","\\u003c"));
}else html=readFileSync(file,"utf8");
assert.ok(!/https?:\/\/|\/Users\/|{{MASK_INDEX}}/.test(html));
const vc=new VirtualConsole(),errors=[];
vc.on("jsdomError",e=>errors.push(e));vc.on("error",e=>errors.push(e));
const dom=new JSDOM(html,{runScripts:"dangerously",url:pathToFileURL(file).href,virtualConsole:vc});
const w=dom.window,d=w.document,$=k=>d.getElementById(k);
const {rows,compared}=JSON.parse($("records").textContent);
assert.deepEqual(errors,[]);
assert.equal(rows.length,preview?4:966);
assert.equal($("source").options.length,preview?3:8);
assert.ok($("prev").disabled);
const seen=new Set(),paths=new Set();
for(const [j,r] of rows.entries()){
 assert.equal(r.i,j+1);assert.ok(!seen.has(r.id));seen.add(r.id);
 assert.ok($("count").textContent.includes(r.id));
 assert.equal($("question").textContent,r.q);
 assert.equal($("question").children.length,0);
 assert.equal(d.querySelectorAll("figure").length,6);
 const frames=[...d.querySelectorAll("figure img")].map(img=>img.getAttribute("src"));
 const expected=[...r.pair,r.label,r.a.mask?.[0],r.fixed[r.best][0],r.b.mask?.[0]].filter(Boolean);
 assert.deepEqual(frames,expected);
 apply("third","r");
 assert.deepEqual([...d.querySelectorAll("figure img")].map(img=>img.getAttribute("src")),[...r.pair,r.label,r.a.mask?.[0],r.fixed[r.best][0],r.r.mask?.[0]].filter(Boolean));
 apply("third","b");
 if(!preview)for(const rel of [...expected,...(r.r.mask?[r.r.mask[0]]:[]),...Object.values(r.fixed).map(pair=>pair[0])]){
   const p=join(here,rel);
   assert.ok(p.startsWith(here+"/")&&/\.png$/.test(rel));
   assert.ok(existsSync(p)&&realpathSync(p)===p);
   paths.add(rel);
 }
 if(!r.a.mask)assert.ok(!$("images").querySelectorAll("figure")[3].querySelector("img"));
 assert.ok(!/undefined|NaN|Infinity/.test($("case").textContent));
 $("next").click();
}
assert.ok($("next").disabled);
$("prev").click();
assert.ok($("count").textContent.includes(rows.at(-2).id));
function apply(id,value){$(id).value=value;$(id).dispatchEvent(new w.Event(id==="search"?"input":"change"))}
for(const [id,predicate] of [["none",x=>!x.a.mask],["review",x=>x.a.status==="needs_review"],["bad",x=>x.a.mask&&!x.a.match],["ok",x=>x.a.match],["multi",x=>x.candidates.length>1]]){
 apply("state",id);
 const selected=rows.filter(predicate);
 if(selected.length){assert.ok($("count").textContent.includes(" / "+selected.length+"　"));assert.ok($("count").textContent.includes(selected[0].id))}
 else assert.ok($("case").hidden);
}
$("reset").click();
for(const name of new Set(rows.map(r=>r.src))){
 apply("source",name);
 const hub=rows.filter(r=>r.src===name);
 assert.ok($("count").textContent.includes(" / "+hub.length+"　"));
}
$("reset").click();
apply("search",rows.at(-1).id.toLowerCase());
assert.ok($("count").textContent.includes(rows.at(-1).id));
assert.ok($("prev").disabled&&$("next").disabled);
apply("search","_____no_match_____");
assert.ok($("case").hidden&&!$("empty").hidden);
$("reset").click();
assert.ok($("count").textContent.includes(rows[0].id));
assert.equal(rows.filter(x=>x.shared).length,compared);
assert.deepEqual(errors,[]);
if(!preview)assert.equal(paths.size,JSON.parse(readFileSync(join(here,"confirmation/gallery-proof.json"),"utf8")).verified_pngs);
console.log(preview?"test template":"local gallery",seen.size,"records",paths.size,"unique original PNGs, navigation and all filters verified");
dom.window.close();
