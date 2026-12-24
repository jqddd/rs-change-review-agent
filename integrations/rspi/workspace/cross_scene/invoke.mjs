import {RpcClient} from "../RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/dist/index.js";
import {dirname,join} from "node:path";
import {readFileSync,existsSync,writeFileSync} from "node:fs";
import assert from "node:assert/strict";
const root=dirname(import.meta.dirname),mode=process.argv.slice(2).join(" ")||"status";
if(!/^(?:status|list|check|sample|primary|all|control|mixed|generic|sensors|sensorcheck|nextprobe|nextmix|nextcontrol|nextbase|nextagent|guideonly|memoryonly|joinedbase|joinedrule|diagnostic|overview|report|ask P[a-f0-9]{9} .{1,260})$/u.test(mode))throw Error("Unknown local command");
const command=["guideonly","memoryonly","joinedbase","joinedrule"].includes(mode)?"rs-compare":"rs-agent";
const cli=new RpcClient({cliPath:join(root,"RSPi/packages/cli/dist/bin.js"),cwd:join(root,"workbench/project"),
  args:["--offline","--no-session","--no-approve"]});
let timer,finished;
const complete=new Promise(resolve=>{finished=resolve});
cli.onEvent(ev=>{
  if(ev.type==="entry_appended" && ev.entry.type==="custom" && ev.entry.customType===command+"-outcome" && ev.entry.data?.mode===mode)
    finished(ev.entry.data);
  if(ev.type==="extension_ui_request" && ev.method==="notify" && ev.message.startsWith("正在本机")) console.log(ev.message);
});
try {
  await cli.start();
  if(!(await cli.getCommands()).some(c=>c.name===command))throw Error("RSPi extension not loaded");
  await cli.prompt("/"+command+" "+mode);
  const result=await Promise.race([complete,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error("Timed out waiting for RSPi")),["status","list","report"].includes(mode)?60000:12*3600000);
  })]);
  if(result.level!=="info")throw Error(result.text);
  if(!["status","list","report"].includes(mode)){
    const {entries}=await cli.getEntries();
    const events=entries.filter(e=>e.type==="custom"&&e.data?.taskId===result.task);
    assert.ok(events.some(e=>e.customType==="rspi-task"&&e.data.status==="done"),"RSPi task did not close");
    assert.ok(events.some(e=>e.customType==="rspi-report"),"RSPi report event missing");
    writeFileSync(join(import.meta.dirname,"logs",result.batch+"-rpc.json"),JSON.stringify({mode,task:result.task,
        events:events.map(e=>({type:e.customType,id:e.id})),report:result.report},null,2)+"\n",{flag:"wx"});
  }
  console.log(mode==="list" ? result.text : "工作台已确认 "+result.text);
  if(result.report){
    assert.ok(existsSync(result.report)&&readFileSync(result.report,"utf8").includes("遥感"));
    console.log("工作台报告",result.report);
  }
} finally {clearTimeout(timer);await cli.stop();}
