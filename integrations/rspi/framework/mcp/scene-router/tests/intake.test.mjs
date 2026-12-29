import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, mkdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { observation, routerEntry } from "../intake.mjs";
import sceneWeb, { parsePrompt } from "../web.mjs";

test("multiple dates and auxiliary files preserve order and never set a model or service", () => {
  const parsed = parsePrompt('对比两期灾前和一期灾后雷达数据\n观测日期：2024-01-01、2024-01-12、2024-01-23\n"inputs/a.tif" "inputs/b.tif" "inputs/c.tif"');
  assert.equal(parsed.files.length, 3);
  assert.deepEqual(observation(parsed.question, 3).dates, {f1:"2024-01-01", f2:"2024-01-12", f3:"2024-01-23"});
  assert.throws(() => observation(parsed.question, 2));
  for (const key of ["profile","operation","service","proposed_task_id","config","monitor_state","building_registration","__proto__"])
    assert.throws(() => observation("变化\n观测信息：" + JSON.stringify({[key]:"x"}), 1));
});

test("promote matching spectral facts, preserve differences and reject contradictions", () => {
  const facts = {before:{modality:"optical", band_ids:["B02"], date:"2020-01-01"},
    after:{modality:"optical", band_ids:["B02"], date:"2020-02-01"}};
  const parse = () => observation("检查变化\n观测信息：" + JSON.stringify({facts}), 2).facts;
  assert.deepEqual(parse().common, {modality:"optical",band_ids:["B02"]});
  assert.equal(parse().before.date,"2020-01-01");
  facts.after.band_ids = ["B08"];
  assert.equal(parse().common.band_ids,undefined);
  facts.common = {modality:"sar"};
  assert.throws(parse);
});

test("use the pinned module only, reject changed server config", async t => {
  const dir = await mkdtemp(join(tmpdir(),"scene-pin-"));
  t.after(() => rm(dir,{recursive:true,force:true}));
  const path = join(dir,"mcp.json");
  const config = {command:process.execPath,cwd:dir,args:["-B","-m","mcp_services.scene_router.server","--question-file","example"]};
  const raw = JSON.stringify({mcpServers:{scene_router:config}});
  const pin = {mcp_config:path,mcp_sha256:createHash("sha256").update(raw).digest("hex")};
  await writeFile(path,raw);
  const host = {python:process.execPath,router:dir,source:dir};
  const entry = await routerEntry(host,pin);
  assert.equal(entry.args.at(-1),"example");
  assert.equal(entry.env.SCENE_WEB_PROCESS,"1");
  await writeFile(path,raw+" ");
  await assert.rejects(routerEntry(host,pin),/摘要/);
});

test("Pi envelope, lifecycle, missing receipt, expired job and refusal", async t => {
  const dir = await realpath(await mkdtemp(join(tmpdir(),"scene-hooks-")));
  const old = process.env.RSPI_SCENE_HOST;
  t.after(async()=>{
    if (old === undefined) delete process.env.RSPI_SCENE_HOST;
    else process.env.RSPI_SCENE_HOST=old;
    await rm(dir,{recursive:true,force:true});
  });
  await mkdir(join(dir,"inputs"));
  process.env.RSPI_SCENE_HOST=join(dir,"host.json");
  await writeFile(join(dir,"intake.mjs"), `export async function intake(c,p,r,ctx) {
    if (!await ctx.ui.confirm()) throw Error("未授权");
    if (r.question==="待澄清") return {issue:{message:"请明确一个检测目标"}};
    if (r.question==="建筑") return {standard:true,check: async files => files?.[0]==="inputs/a.png"};
    return {entry:{},priority:"recall",task:"T05",finish:async receipt=>{
      if (!ctx.closed || receipt?.status !== "delivered") throw Error();
      return {summary:{status:"verified",files:[]}};
    }};
  }`);
  const hooks={};
  let name;
  const ctx={mode:"rpc",cwd:dir,sessionManager:{getSessionId:()=>"abc"},ui:{notify:()=>{},confirm:async()=>true}};
  sceneWeb({on:(key,f)=>{hooks[key]=f;},getActiveTools:()=>["mcp__scene_c__start","mcp__"+name+"__route"],
    registerMcpServer:n=>{name=n;ctx.closed=false;},unregisterMcpServer:()=>{name=undefined;ctx.closed=true;}});
  async function begin(text) {
    hooks.input({source:"rpc",text});
    await hooks.before_agent_start({messageType:"user",prompt:text,systemPrompt:""},ctx);
    return "mcp__"+name+"__run_legacy";
  }
  const start = {toolName:"mcp__scene_c__start",input:{attachments:["inputs/a.png"]}};
  await begin('建筑\n"inputs/a.png"');
  assert.ok(hooks.tool_call(start).block);
  await writeFile(process.env.RSPI_SCENE_HOST,JSON.stringify({project:dir,router:dir,deployment:"host-only"}));
  await begin('待澄清\n"inputs/a.png"');
  for (const toolName of ["geo_inspect","bash",start.toolName]) assert.ok(hooks.tool_call({toolName}).block);
  hooks.agent_end();
  await begin("普通消息");
  assert.equal(hooks.tool_call({toolName:"geo_inspect"}),undefined);
  assert.ok(hooks.tool_call(start).block);
  await begin('建筑\n"inputs/a.png"');
  assert.equal(await hooks.tool_call(start),undefined);
  assert.ok((await hooks.tool_call({...start,input:{attachments:["inputs/b.png"]}})).block);
  const inspect = {toolName:"mcp__scene_c__inspect",input:{job_id:"new"}};
  assert.ok(hooks.tool_call(inspect).block);
  await hooks.tool_result({...start,structuredContent:{structuredContent:{job_id:"new"}}});
  assert.equal(hooks.tool_call(inspect),undefined);
  const prompt='森林变化，少漏报\n"inputs/a.png" "inputs/b.png"';
  const first=await begin(prompt);
  assert.ok(hooks.tool_call(start).block);
  assert.ok(hooks.tool_call({toolName:first,input:{}}).block);
  assert.equal(hooks.tool_call({toolName:first,input:{priority:"recall"}}),undefined);
  const bad=await hooks.tool_result({toolName:first,content:[{type:"text",text:'{"status":"delivered"}'}]});
  assert.equal(bad.details.status,"withheld");
  const second=await begin(prompt);
  assert.notEqual(second,first);
  assert.ok(hooks.tool_call({toolName:first}).block);
  const event={toolName:second,structuredContent:{structuredContent:{status:"delivered"}}};
  const result=await hooks.tool_result(event);
  assert.equal(result.details.status,"verified");
  assert.equal(await hooks.tool_result(event),undefined);
  ctx.ui.confirm=async()=>false;
  await begin(prompt);
  assert.equal(name,undefined);
  assert.ok(hooks.tool_call(start).block);
});
