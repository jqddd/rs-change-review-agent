// Direct entry from the Scene C command in the isolated offline RSPi host.
import * as core from "../RSPi/packages/core/dist/index.js";
import {ensureTask,readTask,saveTask,activeTaskId} from "../RSPi/packages/core/dist/task-store.js";
import registerReport from "../RSPi/packages/extensions/report/dist/index.js";
import {join,relative,dirname} from "node:path";
import {readFileSync,writeFileSync,realpathSync,existsSync,openSync,closeSync} from "node:fs";
import {spawn} from "node:child_process";
import {randomBytes,createHash} from "node:crypto";
import assert from "node:assert/strict";

const dir=import.meta.dirname;
const root=dirname(dir),project=join(root,"workbench/project");
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const py=join(root,"../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python");
export function canStart(ctx){
  return realpathSync(ctx.cwd)===project && !activeTaskId(ctx) && core.sessionCollaborationMode(ctx.sessionManager)!=="plan";
}
function execute(command,argv,log,ctx){
  const env={HOME:join(root,"workbench/home"),PI_CODING_AGENT_DIR:join(root,"workbench/agent"),PI_OFFLINE:"1",
     PYTHONDONTWRITEBYTECODE:"1",OPENBLAS_NUM_THREADS:"1",VECLIB_MAXIMUM_THREADS:"1",OMP_NUM_THREADS:"1",
     PATH:dirname(process.execPath)+":/usr/bin:/bin:/usr/sbin:/sbin",LANG:"en_US.UTF-8"};
  return new Promise((resolve,reject)=>{
    const fd=openSync(log,"a",0o600);
    const child=spawn(command,argv,{cwd:root,env,stdio:["ignore",fd,fd]});
    closeSync(fd);
    const cancel=()=>child.kill("SIGTERM");
    ctx.signal?.addEventListener("abort",cancel,{once:true});
    child.on("error",reject);
    child.once("exit",code=>{
      ctx.signal?.removeEventListener("abort",cancel);
      if(code!==0)return reject(Error("实验中断，请检查 "+log+"\n"+readFileSync(log,"utf8").slice(-300)));
      resolve();
    });
  });
}
async function writeReport(pi,ctx,folder,summary,task) {
  const assets=[];
  const id="review-"+summary.batch;
  for(const key of summary.artifacts){
    assert.ok(["timings.csv","audit.json","summary.csv","evidence.json","policies.csv","report-detail.md","comparison.png"].includes(key));
    const file=join(folder,key);
    assert.equal(realpathSync(file),file);
    assert.equal(hash(file),summary.digests[key]);
    const localPath=join(relative(ctx.cwd,core.getTaskDir(ctx.cwd,task.taskId)),"comparison",key);
    core.writeProjectFile(ctx.cwd,localPath,readFileSync(file));
    const isChart=key==="comparison.png";
    const asset=await core.upsertAssetAsync(ctx.cwd,{taskId:task.taskId,localPath,
       kind:isChart?"image":"other",dataRole:isChart?"display_only":"metadata",
       producedBy:{tool:"scene-review",toolCallId:id}});
    pi.appendEntry("rspi-asset",asset);
    assets.push(asset);
  }
  const payload=summary.report;
  payload.taskId=task.taskId;
  const byName=new Map(assets.map(a=>[a.localPath.split("/").pop(),a.assetId]));
  for(const finding of payload.findings) finding.assets=finding.assets.map(k=>{assert.ok(byName.has(k));return byName.get(k);});
  payload.views=assets.filter(a=>a.dataRole==="display_only").map(a=>a.assetId);
  // Use RSPi's packaged report_write implementation with the current real Pi task/session context.
  let writer;
  registerReport({registerTool(t){if(t.name==="report_write")writer=t;},on(){},
       appendEntry(type,data){pi.appendEntry(type,data);}});
  const result=(await writer.execute(id,payload,undefined,undefined,ctx)).details;
  const report=join(ctx.cwd,result.path);
  assert.equal(realpathSync(report),report);
  const manifest=json(join(dirname(report),"manifest.json"));
  assert.equal(readTask(ctx.cwd,task.taskId).status,"done");
  assert.equal(manifest.report.path,result.path);
  assert.equal(manifest.status,"done");
  for(const asset of assets)assert.ok(manifest.assets.some(a=>a.assetId===asset.assetId));
  return {report,files:assets.map(a=>join(ctx.cwd,a.localPath)),reportHash:hash(report),
       task:task.taskId,mode:"rspi-offline-command",batch:summary.batch,message:summary.message};
}
async function publishOverview(pi,ctx){
  const folder=join(dir,"overview");
  assert.equal(realpathSync(folder),folder);
  const info=json(join(folder,"publication.json"));
  assert.ok(/^[a-f0-9]{16}$/.test(info.batch)&&info.count===128);
  if(existsSync(join(folder,"published.json")))throw Error("结果汇总已归档。");
  const task=ensureTask(pi,ctx,"Scene C 结果汇总 · 复核预算如何分配");
  try {
    const doc=await writeReport(pi,ctx,folder,info,task);
    writeFileSync(join(folder,"published.json"),JSON.stringify(doc,null,2)+"\n",{flag:"wx"});
    return doc;
  }catch(error){
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw error;
  }
}
export async function run(mode,pi,ctx){
  assert.ok(canStart(ctx));
  if(mode==="overview")return await publishOverview(pi,ctx);
  assert.ok(["sample","full","publish","pool","memory","area","balanced","half"].includes(mode));
  const batch=mode==="publish"?"1223abed64128002":randomBytes(8).toString("hex");
  const count=mode==="sample"?4:128;
  const shared=({pool:"uncertain",memory:"knn",area:"area",balanced:"balanced",half:"half"})[mode];
  const folder=join(dir,shared?"shared":"live",batch);
  if(mode==="publish"&&existsSync(join(dir,"published.json")))throw Error("该批已归档，请使用 report 查看。");
  const log=join(dir,"logs","fresh-"+batch+".log");
  // The first comparison is distributed between two local workers. Subsequent runs start from one.
  const start=mode==="publish"?91:1;
  const title=({pool:"整批低置信",memory:"整批经验库",area:"整批面积",balanced:"逐图保留一次",half:"半量与全量复核"})[mode]||(count===128?"全量对照":"小样本复跑");
  const task=ensureTask(pi,ctx,"Scene C "+title+" · "+count+" 幅 · "+batch.slice(-6));
  try {
    if(shared){
      await execute(process.execPath,["comparison/workbench.mjs","shared",batch,shared],log,ctx);
      await execute(py,["-B","comparison/check_shared.py",batch],log,ctx);
    }else{
      await execute(process.execPath,["comparison/workbench.mjs","live",batch,String(start),String(count),"both","2"],log,ctx);
      await execute(py,["-B","comparison/audit.py",batch,String(count)],log,ctx);
      await execute(py,["-B","comparison/describe.py",batch],log,ctx);
    }
    const summary=json(join(folder,"publication.json"));
    assert.equal(summary.batch,batch);
    assert.equal(summary.count,count);
    const doc=await writeReport(pi,ctx,folder,summary,task);
    const body=JSON.stringify(doc,null,2)+"\n";
    writeFileSync(join(folder,"published.json"),body,{flag:"wx"});
    if(mode==="publish")writeFileSync(join(dir,"published.json"),body,{flag:"wx"});
    return doc;
  } catch(err) {
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw err;
  }
}
