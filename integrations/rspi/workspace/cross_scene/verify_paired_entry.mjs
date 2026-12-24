// Exercise the actual loopback RSPi web session. No cloud provider, arbitrary prompt, files or trust changes.

import WebSocket from "../RSPi/packages/server/node_modules/ws/wrapper.mjs";
import {once} from "node:events";
import {join,dirname} from "node:path";
import {readFileSync,writeFileSync,existsSync} from "node:fs";

import assert from "node:assert/strict";
const d=import.meta.dirname,root=dirname(d),mode=process.argv[2]||"status";
assert.ok(["guideonly","memoryonly","joinedbase","joinedrule"].includes(mode));
const origin="http://127.0.0.1:8766";
const get=async(path,payload)=>{
  const resp=await fetch(origin+path,{method:payload?"POST":"GET",redirect:"error",
    headers:{"content-type":"application/json",Origin:origin},body:payload?JSON.stringify(payload):undefined});
  if(!resp.ok)throw Error("RSPi local HTTP "+resp.status);
  return await resp.json();
};
const project=(await get("/api/projects")).find(p=>p.rootPath===join(root,"workbench/project"));
assert.ok(project,"wrong local server");
const state=join(d,"web-"+mode+"-session.json");
const name="变化监测补充 · "+({guideonly:"新图只加产物说明",memoryonly:"新图只加历史成绩",joinedbase:"九类同序原版",joinedrule:"九类同序关键词"})[mode];
let s;
if(existsSync(state)){
  const id=JSON.parse(readFileSync(state)).session;
  s=await get("/api/sessions/"+encodeURIComponent(id));
  assert.equal(s.name,name);
}else{
  s=await get("/api/projects/"+encodeURIComponent(project.id)+"/sessions",{name});
  assert.equal(s.projectId,project.id);
  writeFileSync(state,JSON.stringify({project:project.id,session:s.id,name})+"\n",{flag:"wx"});
}
assert.equal(s.projectId,project.id);
const url="/api/sessions/"+encodeURIComponent(s.id);
// Check discovery of the additional commands only. Never send a prompt.
const ws=new WebSocket("ws://127.0.0.1:8766/ws/sessions/"+encodeURIComponent(s.id),{origin});
try{
 await once(ws,"open");
 const list=(await get(url+"/commands")).commands;
 console.log("registered",list.map(z=>z.name).filter(t=>t.startsWith("rs-")||t.includes("scene")));
for(const name of ["rs-agent","rs-compare"])assert.ok(list.some(v=>v.name===name),"command not present "+name);
console.log("verified both local RSPi commands in the same project, mode",mode);
}finally{ws.close()}
