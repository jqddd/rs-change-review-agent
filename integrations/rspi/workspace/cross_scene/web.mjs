// Exercise the actual loopback RSPi web session. No cloud provider, arbitrary prompt, files or trust changes.
import WebSocket from "../RSPi/packages/server/node_modules/ws/wrapper.mjs";
import {join,dirname} from "node:path";
import {readFileSync,writeFileSync,existsSync} from "node:fs";
import {once} from "node:events";
import assert from "node:assert/strict";
const d=import.meta.dirname,root=dirname(d),mode=process.argv[2]||"status";
assert.ok(["status","check","sample","primary","all","overview","control","mixed","generic","sensors","sensorcheck"].includes(mode));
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
const name="遥感多任务 · "+({status:"本机验收",check:"离线联调",sample:"抽检",primary:"十八类",all:"多任务验证",overview:"效果与证据",control:"混合请求固定对照",mixed:"混合变化监测对照",generic:"同一问题对照",sensors:"跨传感器验证",sensorcheck:"跨传感器关键词对照"})[mode];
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
const ws=new WebSocket("ws://127.0.0.1:8766/ws/sessions/"+encodeURIComponent(s.id),{origin});
let timer;
try {
  let notify,fail,sequence=-1;
  const frames=[];
  const done=new Promise((yes,no)=>{notify=yes;fail=no});
  let sent=false;
  ws.on("message",b=>{
    const msg=JSON.parse(String(b));
    if(typeof msg.seq==="number" && msg.seq<=sequence)return;
    if(typeof msg.seq==="number")sequence=msg.seq;
    if(msg.type==="command_error")return fail(Error(msg.message));
    if(msg.type==="event"&&msg.payload.type==="entry_appended"&&msg.payload.entry.type==="custom"){
      const e=msg.payload.entry;
      if(!sent)return;
      frames.push({id:e.id,type:e.customType});
      if(e.customType==="rs-agent-outcome"&&e.data.mode===mode)notify(e.data);
    }
  });
  await once(ws,"open");
  const list=(await get(url+"/commands")).commands;
  assert.ok(list.some(c=>c.name==="rs-agent"),"offline command not registered, no prompt sent");
  const session=await get(url);
  assert.ok(!["running","streaming"].includes(session.state.status),"busy session");
  sent=true;
  console.log("RSPi Web 已识别本机实验命令",mode);
  ws.send(JSON.stringify({type:"prompt",text:"/rs-agent "+mode}));
  const outcome=await Promise.race([done,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error("No completion from local RSPi")),mode==="status"?30000:43200000);
  })]);
  assert.equal(outcome.level,"info",outcome.text);
  const data=await get("/api/projects/"+project.id+"/tasks/"+outcome.task);
  assert.equal(data.manifest.status,"done");
  assert.equal(join(project.rootPath,data.manifest.report.path),outcome.report);
  if(mode!=="status")assert.ok(frames.some(f=>f.type==="rspi-report"));
  const proof={utc:new Date().toISOString(),method:"RSPi WebSocket",project:project.id,
     session:s.id,mode,batch:outcome.batch,task:outcome.task,frames,report:outcome.report};
  writeFileSync(join(d,"logs","web-"+mode+".json"),JSON.stringify(proof,null,2)+"\n");
  console.log(outcome.task,outcome.text);
} finally {clearTimeout(timer);ws.close();}
