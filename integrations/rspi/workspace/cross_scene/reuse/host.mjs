// Local RSPi command handler. Publication uses RSPi's real task, asset and report APIs.
import * as core from "../../RSPi/packages/core/dist/index.js";
import {ensureTask,readTask,saveTask,activeTaskId} from "../../RSPi/packages/core/dist/task-store.js";
import registerReport from "../../RSPi/packages/extensions/report/dist/index.js";
import {join,relative,dirname} from "node:path";
import {readFileSync,writeFileSync,realpathSync,existsSync,openSync,closeSync,renameSync} from "node:fs";
import {spawn} from "node:child_process";
import {randomBytes,createHash} from "node:crypto";
import assert from "node:assert/strict";
const dir=dirname(import.meta.dirname),root=dirname(dir),project=join(root,"workbench/project");
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const py=join(root,"../../Change-Agent-Mac/work/mac-arm64/envs/prithvi_burn/bin/python");
export function canStart(ctx){
  return realpathSync(ctx.cwd)===project && !activeTaskId(ctx) && core.sessionCollaborationMode(ctx.sessionManager)!=="plan";
}
function execute(command,argv,log,ctx){
  const env={HOME:join(root,"workbench/home"),PI_CODING_AGENT_DIR:join(root,"workbench/agent"),PI_OFFLINE:"1",
     PYTHONDONTWRITEBYTECODE:"1",OPENBLAS_NUM_THREADS:"1",VECLIB_MAXIMUM_THREADS:"1",OMP_NUM_THREADS:"1",
     HF_HUB_OFFLINE:"1",TRANSFORMERS_OFFLINE:"1",PYTHONNOUSERSITE:"1",
     PATH:dirname(process.execPath)+":/usr/bin:/bin:/usr/sbin:/sbin",LANG:"en_US.UTF-8"};
  return new Promise((resolve,reject)=>{
    const fd=openSync(log,"a",0o600);
    const child=spawn(command,argv,{cwd:dir,env,stdio:["ignore",fd,fd]});
    closeSync(fd);
    const cancel=()=>child.kill("SIGTERM");
    ctx.signal?.addEventListener("abort",cancel,{once:true});
    child.on("error",reject);
    child.once("exit",code=>{
      ctx.signal?.removeEventListener("abort",cancel);
      if(code!==0)return reject(Error("执行中断。记录在 "+log+"\n"+readFileSync(log,"utf8").slice(-300)));
      resolve();
    });
  });
}
async function register(pi,ctx,folder,task){
  const publication=json(join(folder,"publication.json"));
  const batch=publication.batch;
  assert.match(batch,/^[0-9a-f]{16}$/);
  const id="agent-"+batch;
  const assets=[];
  for(const key of publication.artifacts){
    assert.ok(/^(summary\.csv|audit\.json|evidence\.json|report-detail\.md|comparison\.png|timings\.csv|tasks\.csv|quality\.csv|coverage\.csv|selection\.csv)$/.test(key));
    const source=join(folder,key);assert.equal(source,realpathSync(source));
    assert.equal(hash(source),publication.digests[key]);
    const localPath=join(relative(ctx.cwd,core.getTaskDir(ctx.cwd,task.taskId)),"agent",key);
    core.writeProjectFile(ctx.cwd,localPath,readFileSync(source));
    const visual=key.endsWith(".png");
    const asset=await core.upsertAssetAsync(ctx.cwd,{taskId:task.taskId,localPath,
       kind:visual?"image":"other",dataRole:visual?"display_only":"metadata",
       producedBy:{tool:"rs-reuse",toolCallId:id}});
    pi.appendEntry("rspi-asset",asset);
    assets.push(asset);
  }
  const payload=publication.report;payload.taskId=task.taskId;
  const byName=new Map(assets.map(a=>[a.localPath.split("/").pop(),a.assetId]));
  for(const finding of payload.findings)finding.assets=finding.assets.map(k=>{assert.ok(byName.has(k));return byName.get(k)});
  payload.views=assets.filter(a=>a.dataRole==="display_only").map(a=>a.assetId);
  let writer;
  registerReport({registerTool(t){if(t.name==="report_write")writer=t},on(){},
       appendEntry(type,data){pi.appendEntry(type,data)}});
  const result=(await writer.execute(id,payload,undefined,undefined,ctx)).details;
  const report=join(ctx.cwd,result.path);
  assert.equal(realpathSync(report),report);
  const manifest=json(join(dirname(report),"manifest.json"));
  assert.equal(readTask(ctx.cwd,task.taskId).status,"done");
  assert.equal(manifest.report.path,result.path);
  assert.equal(manifest.status,"done");
  for(const asset of assets){
    assert.ok(manifest.assets.some(a=>a.assetId===asset.assetId));
    assert.equal(hash(join(ctx.cwd,asset.localPath)),publication.digests[asset.localPath.split("/").pop()]);
  }
  const receipt={report,files:assets.map(a=>join(ctx.cwd,a.localPath)),reportHash:hash(report),
       task:task.taskId,mode:"rspi-rs-reuse",study:hash(join(dir,"reuse/release.json")),batch,message:publication.message};
  const data=JSON.stringify(receipt,null,2)+"\n";
  writeFileSync(join(folder,"published.json"),data,{flag:"wx",mode:0o600});
  return receipt;
}
export async function run(mode,pi,ctx){
  const here=join(dir,"reuse");
  const lock=json(join(here,"release.json"));
  assert.ok(Object.hasOwn(lock.jobs,mode),"该补充对照未登记。");
  const target=join(here,"evidence",mode+".json");
  if(existsSync(target)){
    const existing=json(target);assert.equal(hash(existing.report),existing.reportHash);
    return {...existing,message:"已有同一登记和同一问法的工作台结果，查看归档。"};
  }
  for(const [p,h] of Object.entries(lock.files))assert.equal(hash(p),h);
  const {source,count}=lock.jobs[mode];
  assert.ok((mode==="reuse-fresh"&&source==="dsfresh")||(mode==="reuse-mixed"&&source==="dsmix"));
  const batch=randomBytes(8).toString("hex");
  const log=join(here,"evidence",batch+".log");
  const folder=join(here,"runs",batch,"report");
  const name=(count===966?"五类新图":"九类混排");
  const task=ensureTask(pi,ctx,"相同需求复用 · "+name+" · "+batch.slice(-6));
  try{
    await execute(py,["-I","-B","-u","reuse/gate.py",process.execPath,batch,mode],log,ctx);
    const controls=readFileSync(join(here,"evidence",batch+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
    assert.ok(controls.at(-1).exit===0 && controls.every(r=>!r.stop));
    await execute(py,["-I","-B","reuse/audit.py",batch,mode],log,ctx);
    assert.equal(json(join(folder,"publication.json")).batch,batch);
    const doc=await register(pi,ctx,folder,task);
    const tmp=join(here,"evidence",batch+".next");
    writeFileSync(tmp,JSON.stringify(doc,null,2)+"\n",{flag:"wx",mode:0o600});
    assert.ok(!existsSync(target));renameSync(tmp,target);
    return doc;
  }catch(err){
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw err;
  }
}
