// Local RSPi command handler. Publication uses RSPi's real task, asset and report APIs.
import * as core from "../RSPi/packages/core/dist/index.js";
import {ensureTask,readTask,saveTask,activeTaskId} from "../RSPi/packages/core/dist/task-store.js";
import registerReport from "../RSPi/packages/extensions/report/dist/index.js";
import {join,relative,dirname} from "node:path";
import {readFileSync,writeFileSync,realpathSync,existsSync,openSync,closeSync,renameSync} from "node:fs";
import {spawn} from "node:child_process";
import {randomBytes,createHash} from "node:crypto";
import assert from "node:assert/strict";
const dir=import.meta.dirname,root=dirname(dir),project=join(root,"workbench/project");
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
       producedBy:{tool:"rs-deepseek-run",toolCallId:id}});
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
       task:task.taskId,mode:"rspi-study-rs-deepseek-run",batch,message:publication.message};
  const data=JSON.stringify(receipt,null,2)+"\n";
  writeFileSync(join(folder,"published.json"),data,{flag:"wx",mode:0o600});
  const tmp=join(dir,"release/"+batch+".tmp");
  writeFileSync(tmp,data,{flag:"wx",mode:0o600});
  renameSync(tmp,join(dir,"deepseek/latest.json"));
  return receipt;
}
const names={dsprobe:"九类接口验证",dsfresh:"新图与历史参考",dsmix:"九类混排与历史参考",dsbase:"新图原调度"};
export async function run(mode,pi,ctx){
  assert.ok(Object.hasOwn(names,mode),"未知复验类型");
  const release=json(join(dir,"deepseek/release.json"));
  assert.ok(!existsSync(join(dir,"deepseek",mode+".json")),"该组已完成，不重复计费");
  for(const [p,h] of Object.entries(json(join(dir,"deepseek/readback.json")).files))assert.equal(hash(join(dir,p)),h);
  assert.ok(release.monitoring[mode],"尚未登记相应复验");
  const batch=mode==="dsprobe"?"0cf0e31e7541331f":randomBytes(8).toString("hex");
  const log=join(dir,"logs",(mode==="dsprobe"?"readback-":"batch-")+batch+".log");
  const folder=join(dir,"panels",batch,"report");
  const task=ensureTask(pi,ctx,"DeepSeek 对照 · "+names[mode]+" · "+batch.slice(-6));
  try{
    if(mode==="dsprobe")assert.ok(existsSync(join(dir,"panels",batch,"transport.json")));
    else await execute(process.execPath,["ds_driver.mjs",batch,mode],log,ctx);
    await execute(py,["-B","ds_readback.py",batch],log,ctx);
    assert.equal(json(join(folder,"publication.json")).batch,batch);
    const doc=await register(pi,ctx,folder,task);
    const tmp=join(dir,"deepseek",batch+".next");
    writeFileSync(tmp,JSON.stringify(doc,null,2)+"\n",{flag:"wx",mode:0o600});
    renameSync(tmp,join(dir,"deepseek",mode+".json"));
    return doc;
  }catch(error){
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw error;
  }
}
