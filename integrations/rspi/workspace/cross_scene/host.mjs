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
       producedBy:{tool:"rs-agent",toolCallId:id}});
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
       task:task.taskId,mode:"rspi-offline-rs-agent",batch,message:publication.message};
  const data=JSON.stringify(receipt,null,2)+"\n";
  writeFileSync(join(folder,"published.json"),data,{flag:"wx",mode:0o600});
  const tmp=join(dir,"release/"+batch+".tmp");
  writeFileSync(tmp,data,{flag:"wx",mode:0o600});
  renameSync(tmp,join(dir,"release/latest.json"));
  return receipt;
}
export function status(mode){
 const cfg=json(join(dir,"release/workbench.json"));
 const samples=json(join(dir,"protocol",cfg.catalog,"requests.json"));
 if(mode==="list")return {message:Object.entries(samples).filter(([,q])=>q.group==="primary").map(([k,q])=>k+"　"+q.question).join("\n")};
 const latest=join(dir,"release/latest.json");
 if(existsSync(latest)){
   const doc=json(latest);assert.equal(hash(doc.report),doc.reportHash);return doc
 }
 return {message:"已载入 "+Object.keys(samples).length+" 条本机请求。暂未发布多任务报告。"};
}
export async function run(mode,pi,ctx){
  assert.ok(canStart(ctx));
  const ask=mode.match(/^ask (P[0-9a-f]{9}) (.{1,260})$/u);
  const existing=mode==="diagnostic",overview=mode==="overview",monitor=["control","mixed","generic","sensors","sensorcheck"].includes(mode);
  const kind=mode==="check"||existing?"rules":"local";
  const group=ask?ask[1]:mode==="sample"?"sample":mode==="primary"?"primary":"all";
  if(!ask&&!monitor&&!["check","diagnostic","sample","primary","all","overview"].includes(mode))throw Error("未知的工作台命令");
  if(ask){
    const cfg=json(join(dir,"release/workbench.json"));
    assert.ok(Object.hasOwn(json(join(dir,"protocol",cfg.catalog,"requests.json")),ask[1]));
  }
  const batch=overview?json(join(dir,"metrics/report/publication.json")).batch:existing?"b31a98ade073d263":randomBytes(8).toString("hex");
  const folder=overview?join(dir,"metrics/report"):join(dir,monitor?"panels":"runs",batch,"report");
  if(existsSync(join(folder,"published.json")))return json(join(folder,"published.json"));
  const log=join(dir,"logs","batch-"+batch+".log");
  const title=monitor?({control:"混排固定对照与规则核验",mixed:"变化监测混合任务比较",generic:"同一通用需求对照",sensors:"多传感器变化监测验证",sensorcheck:"多传感器关键词对照"})[mode]:overview?"跨场景效果与验证结论":kind==="rules"?"多任务接口检查":ask?"自然语言单例":mode==="sample"?"多任务小样本":"18 类工作台验证";
  const task=ensureTask(pi,ctx,"遥感 Agent · "+title+" · "+batch.slice(-6));
  try{
    if(monitor){
      const control=mode==="control";
      const job=({control:"mixedrule",mixed:"mixedlocal",generic:"generic",sensors:"geoall",sensorcheck:"georule"})[mode];
      const descriptor=json(join(dir,"release/workbench.json"));
      assert.ok(descriptor.monitoring[job],"本机尚未登记该组混排实验");
      const parent=({mixed:"control",generic:"mixed"})[mode];
      const locked=parent?json(join(dir,"release",parent+".json")).batch:"";
      if(parent)assert.match(locked,/^[0-9a-f]{16}$/);
      await execute(process.execPath,["monitor_driver.mjs",batch,job],log,ctx);
      const script=control||mode==="mixed"?"monitor_publish.py":"extra_publish.py";
      await execute(py,["-B",script,batch,locked],log,ctx);
    }else{
      if(!existing&&!overview)await execute(process.execPath,["driver.mjs",batch,kind,group,ask?ask[2]:""],log,ctx);
      if(!overview)await execute(py,["-B","report.py",batch],log,ctx);
    }
    assert.equal(json(join(folder,"publication.json")).batch,batch);
    const doc=await register(pi,ctx,folder,task);
    if(monitor) {
      const tmp=join(dir,"release",batch+".next");
      writeFileSync(tmp,JSON.stringify(doc,null,2)+"\n",{flag:"wx",mode:0o600});
      renameSync(tmp,join(dir,"release",mode+".json"));
    }
    return doc
  }catch(error){
    if(readTask(ctx.cwd,task.taskId)?.status==="running")saveTask(pi,ctx,{...task,status:"failed"});
    throw error;
  }
}
