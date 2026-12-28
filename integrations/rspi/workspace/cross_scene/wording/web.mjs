// Exercise the actual loopback RSPi web session. No cloud provider, arbitrary prompt, files or trust changes.
import WebSocket from "../../RSPi/packages/server/node_modules/ws/wrapper.mjs";
import {join,dirname} from "node:path";
import {readFileSync,writeFileSync,existsSync} from "node:fs";
import {once} from "node:events";
import assert from "node:assert/strict";
const d=dirname(import.meta.dirname),root=dirname(d),mode=process.argv[2]||"status";
assert.match(mode,/^rules-(plain|informal|context)$/);
const origin="http://127.0.0.1:8766";
const get=async(path,payload)=>{
  const resp=await fetch(origin+path,{method:payload?"POST":"GET",redirect:"error",
    headers:{"content-type":"application/json",Origin:origin},body:payload?JSON.stringify(payload):undefined});
  if(!resp.ok)throw Error("RSPi local HTTP "+resp.status);
  return await resp.json();
};
const project=(await get("/api/projects")).find(p=>p.rootPath===join(root,"workbench/project"));
assert.ok(project,"wrong local server");
const state=join(import.meta.dirname,"evidence","web-"+mode+"-session.json");
const observer=process.argv[3]==="--observe";
const retry=process.argv[3]==="--retry";
if(observer)assert.ok(existsSync(state));
if(retry)assert.ok(!observer&&!existsSync(join(import.meta.dirname,"evidence","receipt-"+mode+".json")));
const [arm,block]=mode.split("-");
const name="18 类换问法 · "+"关键词"+" · "+({plain:"技术要求",informal:"业务口语",context:"带背景的需求"})[block];
let s;
if(existsSync(state)&&!retry){
  assert.ok(observer,"This experiment already has a session.");
  const id=JSON.parse(readFileSync(state)).session;
  s=await get("/api/sessions/"+encodeURIComponent(id));
  assert.equal(s.name,name);
}else{
  s=await get("/api/projects/"+encodeURIComponent(project.id)+"/sessions",{name});
  assert.equal(s.projectId,project.id);
  if(retry&&existsSync(state))writeFileSync(state+"."+Date.now(),readFileSync(state),{flag:"wx"});
  writeFileSync(state,JSON.stringify({project:project.id,session:s.id,name})+"\n",{flag:retry?"w":"wx",mode:0o600});
}
assert.equal(s.projectId,project.id);
const url="/api/sessions/"+encodeURIComponent(s.id);
const ws=new WebSocket("ws://127.0.0.1:8766/ws/sessions/"+encodeURIComponent(s.id),{origin});
let timer;
try {
  let notify,fail,sequence=-1;
  const frames=[];
  const done=new Promise((yes,no)=>{notify=yes;fail=no});
  let sent=observer;
  ws.on("message",b=>{
    const msg=JSON.parse(String(b));
    if(typeof msg.seq==="number" && msg.seq<=sequence)return;
    if(typeof msg.seq==="number")sequence=msg.seq;
    if(msg.type==="command_error")return fail(Error(msg.message));
    if(msg.type==="event"&&msg.payload.type==="entry_appended"&&msg.payload.entry.type==="custom"){
      const e=msg.payload.entry;
      if(!sent)return;
      frames.push({id:e.id,type:e.customType});
      if(e.customType==="rs-phrasing-outcome"&&e.data.mode===mode)notify(e.data);
    }
  });
  await once(ws,"open");
  const list=(await get(url+"/commands")).commands;
  assert.ok(list.some(c=>c.name==="rs-phrasing"),"offline command not registered, no prompt sent");
  const session=await get(url);
  if(!observer)assert.ok(!["running","streaming"].includes(session.state.status),"busy session");
  sent=true;
  console.log("RSPi Web 已识别本机实验命令",mode);
  if(!observer)ws.send(JSON.stringify({type:"prompt",text:"/rs-phrasing "+mode}));
  const outcome=await Promise.race([done,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error("No completion from local RSPi")),mode==="status"?30000:43200000);
  })]);
  assert.equal(outcome.level,"info",outcome.text);
  if(observer)assert.equal(outcome.batch,process.argv[4]);
  const data=await get("/api/projects/"+project.id+"/tasks/"+outcome.task);
  assert.equal(data.manifest.status,"done");
  assert.equal(join(project.rootPath,data.manifest.report.path),outcome.report);
  if(mode!=="status")assert.ok(frames.some(f=>f.type==="rspi-report"));
  const proof={utc:new Date().toISOString(),method:"RSPi WebSocket",project:project.id,
     session:s.id,mode,command:"rs-phrasing",reattached:observer,batch:outcome.batch,task:outcome.task,frames,report:outcome.report};
  writeFileSync(join(import.meta.dirname,"evidence","receipt-"+mode+".json"),JSON.stringify(proof,null,2)+"\n",{flag:"wx",mode:0o600});
  console.log(outcome.task,outcome.text);
} finally {clearTimeout(timer);ws.close();}
