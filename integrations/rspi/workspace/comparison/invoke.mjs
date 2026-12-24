// Execute the actual RSPi extension through its offline RPC host, no conversation model.
import {RpcClient} from "../RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/dist/index.js";
import {dirname,join} from "node:path";
import {readFileSync,existsSync} from "node:fs";
const root=dirname(import.meta.dirname),mode=process.argv[2]??"status";
if(!["status","sample","full","publish","report","pool","memory","area","balanced","half","overview"].includes(mode))throw Error("Unknown local command");
const cli=new RpcClient({cliPath:join(root,"RSPi/packages/cli/dist/bin.js"),cwd:join(root,"workbench/project"),
  args:["--offline","--no-session","--no-approve"]});
let timer,finished;
const complete=new Promise(resolve=>{finished=resolve});
cli.onEvent(ev=>{
  if(ev.type==="entry_appended" && ev.entry.type==="custom" && ev.entry.customType==="scene-review-outcome")
    finished(ev.entry.data);
  if(ev.type==="extension_ui_request" && ev.method==="notify") console.log(ev.message);
});
try {
  await cli.start();
  if(!(await cli.getCommands()).some(c=>c.name==="scene-review"))throw Error("RSPi extension not loaded");
  await cli.prompt("/scene-review "+mode);
  const result=await Promise.race([complete,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(Error("Timed out waiting for Scene C")),["status","report"].includes(mode)?60000:4*3600000);
  })]);
  if(result.level!=="info")throw Error(result.text);
  if(["publish","sample","full","pool","memory","area","balanced","half","overview"].includes(mode)){
    const {entries}=await cli.getEntries();
    if(!entries.some(e=>e.type==="custom"&&e.customType==="rspi-task"&&e.data.taskId===result.task&&e.data.status==="done"))
        throw Error("RSPi task did not close");
    if(!entries.some(e=>e.type==="custom"&&e.customType==="rspi-report"&&e.data.taskId===result.task))
        throw Error("RSPi report event missing");
  }
  console.log("工作台已确认",result.text);
  if(result.report){
    if(!existsSync(result.report)||!readFileSync(result.report,"utf8").includes("TinyCD"))throw Error("Report missing");
    console.log("工作台报告",result.report);
  }
} finally {clearTimeout(timer);await cli.stop();}
