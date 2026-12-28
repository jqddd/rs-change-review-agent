// Local RSPi command handler. Publication uses RSPi's real task, asset and report APIs.
import * as core from "../../RSPi/packages/core/dist/index.js";
import {ensureTask,readTask,saveTask,activeTaskId} from "../../RSPi/packages/core/dist/task-store.js";
import registerReport from "../../RSPi/packages/extensions/report/dist/index.js";
import {join,relative,dirname} from "node:path";
import {readFileSync,writeFileSync,realpathSync,existsSync} from "node:fs";

import {randomBytes,createHash} from "node:crypto";
import assert from "node:assert/strict";
const dir=dirname(import.meta.dirname),root=dirname(dir),project=join(root,"workbench/project");
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");

export function canStart(ctx){
  return realpathSync(ctx.cwd)===project && !activeTaskId(ctx) && core.sessionCollaborationMode(ctx.sessionManager)!=="plan";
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
       producedBy:{tool:"rs-study",toolCallId:id}});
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
       task:task.taskId,mode:"rspi-rs-study",study:hash(join(dir,"active_comparison/seal.json")),batch,message:publication.message};
  const data=JSON.stringify(receipt,null,2)+"\n";
  writeFileSync(join(folder,"published.json"),data,{flag:"wx",mode:0o600});
  return receipt;
}
export async function run(mode,pi,ctx){
  const here=join(dir,"active_comparison"),folder=join(here,"report");
  assert.equal(mode,"study","本机汇总命令只接受 study。");
  const lock=json(join(here,"seal.json"));
  for (const [key,h] of Object.entries(lock.files)){
    assert.match(key,/^[a-zA-Z0-9._-]+$/);
    assert.equal(realpathSync(join(folder,key)),join(folder,key));
    assert.equal(hash(join(folder,key)),h);
  }
  const publication=json(join(folder,"publication.json"));
  assert.equal(lock.batch,publication.batch);
  assert.deepEqual(new Set(Object.keys(lock.files)),new Set([...publication.artifacts,"publication.json"]));
  const record=join(folder,"published.json");
  if(existsSync(record)){
    const result=json(record);
    assert.equal(hash(result.report),result.reportHash);
    assert.equal(result.batch,lock.batch);
    return result;
  }
  const task=ensureTask(pi,ctx,"变化监测 · 混合需求、固定流程与经验库 · "+lock.batch.slice(-6));
  try {
    return await register(pi,ctx,folder,task);
  }catch(e){
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw e;
  }
}
