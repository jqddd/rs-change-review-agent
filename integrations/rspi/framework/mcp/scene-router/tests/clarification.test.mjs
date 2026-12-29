import test from "node:test";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { mkdtemp, mkdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { prepareConversation, explainResult, withRequestedRegions } from "../intake.mjs";

test("spectral delivery preserves convergence warnings only from the matching run", async t => {
  const root = await realpath(await mkdtemp(join(tmpdir(),"scene-convergence-")));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const dir = join(root,"legacy-test");
  await mkdir(dir);
  const prepared = {task_id:"T15", mcp_config:join(root,"mcp.json")};
  const tool = "rs_irmad_detect_spectral_changes";
  const summary = {status:"verified", task_id:"T15", profile:"spectral", message:"分析完成。",
    steps:[{tool}], metrics:{candidate_pixels:27,valid_pixels:100}};
  const check = () => explainResult(prepared,summary);
  assert.match((await check()).message,/无法核实.*收敛/);
  const hash = s=>createHash("sha256").update(s).digest("hex");
  const intent = {task:"T15"};
  await writeFile(join(root,"question.txt"),"question");
  await writeFile(join(root,"request.json"),"{}");
  await writeFile(join(dir,"handoff.json"),JSON.stringify({intent,config_sha256:hash("{}"),question_sha256:hash("question")}));
  const mask = join(dir,"artifacts","run","mask.tif");
  await writeFile(join(dir,"adaptive_result.json"),JSON.stringify({intent,status:"completed",deliveries:[{tool,artifacts:{mask_label:mask}}]}));
  const diagnostics = {...summary.metrics,converged:false,iterations:50};
  const call = {tool,ok:true,result:{diagnostics,artifacts:[{kind:"mask_label",path:mask}]}};
  const save = () => writeFile(join(dir,"invocations.json"),JSON.stringify([call]));
  await save();
  const result = await check();
  assert.equal(result.status,"verified");
  assert.match(result.message,/50.*未收敛/);
  assert.equal(result.metrics.converged,false);
  assert.equal(summary.metrics.converged,undefined);
  assert.ok(!result.message.includes(dir));
  diagnostics.converged = true;
  await save();
  assert.equal((await check()).metrics.converged,true);
  assert.doesNotMatch((await check()).message,/未收敛/);
  assert.match((await check()).message,/辅助筛查/);
  assert.match((await check()).message,/27\.00%/);
  diagnostics.candidate_pixels = summary.metrics.candidate_pixels = 54503;
  diagnostics.valid_pixels = summary.metrics.valid_pixels = 65536;
  await save();
  const wide = await check();
  assert.match(wide.message,/83\.16%/);
  assert.match(wide.message,/不能.*实际变化/);
  assert.equal(wide.metrics.candidate_pixels,54503);
  call.result.artifacts[0].path += "-other";
  await save();
  assert.match((await check()).message,/无法核实.*收敛/);
  assert.deepEqual(await explainResult(prepared,{...summary,profile:"rgb"}),{...summary,profile:"rgb"});
});

test("a history plus an update must not reuse an old monitor without clarification", async () => {
  const original = "使用历史建立在线监测状态，再用新观测更新。";
  for (const agree of [true, false]) {
    const request = {question:original, roles:{series:"f1", update_series:"f2"}};
    const deployment = {};
    let calls = 0;
    const prepare = async () => {
      calls++;
      return {public:request.question.includes("初始化并更新")
        ? {task_id:"T07",status:"ready",operation:"chain"}
        : {task_id:"T07",status:"unavailable",reason_code:"monitor_state_required"}};
    };
    const result = await prepareConversation({request, deployment, prepare, files:["a.npz","b.npz"], monitor:{old:true}, ui:{confirm:async()=>agree}});
    assert.equal(result.public.status, agree ? "ready" : "unavailable");
    assert.equal(calls, agree ? 2 : 1);
    assert.ok(request.question.startsWith(original));
    assert.equal(deployment.monitor_state,undefined);
  }
});

test("a single continuation still uses the verified state", async () => {
  const deployment = {}, monitor = {pin:"host"};
  const prepare = async () => ({public:deployment.monitor_state === monitor
    ? {status:"ready"} : {task_id:"T07", reason_code:"monitor_state_required"}});
  const result = await prepareConversation({request:{question:"更新监测"},deployment,prepare,monitor,files:["x.npz"],ui:{}});
  assert.equal(result.public.status,"ready");
});

test("ask once per missing phase; cancellation and contradictions cannot create dates", async () => {
  const request = {question:"查询指定位置",roles:{before:"f1",after:"f3"}};
  const issue = role => ({public:{task_id:"T18",status:"needs_input",reason_code:"iso_date_required",fields:[role+".date"]}});
  const prepare = async () => !request.facts?.before?.date ? issue("before")
    : !request.facts?.after?.date ? issue("after") : {public:{status:"ready"}};
  const args = {request, deployment:{}, prepare};
  const dates = ["2018-03-01","2019-03-01"];
  assert.equal((await prepareConversation({...args,ui:{input:async()=>undefined}})).public.status,"needs_input");
  assert.equal(request.facts,undefined);
  assert.equal((await prepareConversation({...args,ui:{input:async()=>dates.shift()}})).public.status,"ready");
  assert.deepEqual(request.facts,{before:{date:"2018-03-01"},after:{date:"2019-03-01"}});
  let prompted = false;
  await prepareConversation({...args,prepare:async()=>issue("before"),ui:{input:async()=>{prompted=true;}}});
  assert.equal(prompted,false);
});

test("explain only the exact failed IR-MAD stage from this request, without private paths", async t => {
  const work = await realpath(await mkdtemp(join(tmpdir(),"scene-evidence-")));
  t.after(()=>rm(work,{recursive:true,force:true}));
  const dir=join(work,"legacy-example");
  const summary={status:"failed",task_id:"T15",profile:"spectral",reason_code:"legacy_execution_failed",message:"原提示"};
  const prepared={mcp_config:join(work,"mcp.json"),task_id:"T15"};
  const check=()=>explainResult(prepared,summary);
  assert.deepEqual(await check(),summary);
  await mkdir(dir);
  const stage={tool:"rs_irmad_detect_spectral_changes",ok:false,error:"private/path: Too few effective unchanged samples for stable weighted CCA"};
  const trace={status:"failed",intent:{task:"T15"},deliveries:[],stages:[stage]};
  const save=()=>writeFile(join(dir,"adaptive_result.json"),JSON.stringify(trace));
  await save();
  assert.deepEqual(await check(),summary);
  const digest=s=>createHash("sha256").update(s).digest("hex");
  const handoff={intent:trace.intent,config_sha256:digest("{}"),question_sha256:digest("问题")};
  await writeFile(join(dir,"handoff.json"),JSON.stringify(handoff));
  await writeFile(join(work,"request.json"),"{}");
  await writeFile(join(work,"question.txt"),"其他问题");
  assert.deepEqual(await check(),summary);
  await writeFile(join(work,"question.txt"),"问题");
  for (const name of ["handoff-stop.json","handoff-error.log"]) {
    await writeFile(join(dir,name),"");
    assert.deepEqual(await check(),summary);
    await rm(join(dir,name));
  }
  const result=await check();
  assert.equal(result.status,"failed");
  assert.match(result.message,/不变样本不足/);
  assert.doesNotMatch(result.message,/private|6 波段|已切换/);
  assert.equal(summary.message,"原提示");
  stage.tool="unrelated";
  await save();
  assert.deepEqual(await check(),summary);
  stage.tool="rs_irmad_detect_spectral_changes";
  await save();
  await mkdir(join(work,"legacy-second"));
  assert.deepEqual(await check(),summary);
});

test("a verified zero mask does not assert that the ground was unchanged", async () => {
  for (const operation of ["point", "automatic"]) {
    const r=await explainResult({task_id:"T18"},{task_id:"T18",operation,status:"verified",message:"已核验",metrics:{candidate_count:0}});
    assert.match(r.message,/不能据此/);
    assert.equal(r.message.includes("点选位置"), operation === "point");
    assert.equal(r.status,"verified");
  }
});

test("open-category detection distinguishes a failed point from returned candidates", async () => {
  const prepared = {task_id:"T18"};
  const point = {task_id:"T18",status:"needs_input",reason_code:"point_not_resolved",message:"请重新点选。"};
  const pending = await explainResult(prepared,point);
  assert.equal(pending.status,"needs_input");
  assert.match(pending.message,/重新点选.*不能据此/);
  const result = {task_id:"T18",status:"verified",metrics:{candidate_count:3},message:"已核验。"};
  const found = await explainResult(prepared,result);
  assert.match(found.message,/漏检/);
  assert.match(found.message,/重叠.*实际目标数/);
  assert.deepEqual(found.metrics,result.metrics);
  assert.deepEqual(await explainResult({task_id:"T03"},result),result);
  assert.deepEqual(await explainResult(prepared,{...point,reason_code:"metadata_required"}),{...point,reason_code:"metadata_required"});
});
test("unlabelled and partially labelled series cannot be interpreted as continuation", async () => {
  for (const implicitPair of [true,false]) {
    const request={question:"建立再更新",roles:implicitPair ? {before:"f1",after:"f2"} : {update_series:"f1"}};
    const prepare=async () => ({public:request.roles.series ? {status:"ready"} :
      {task_id:"T07",reason_code:implicitPair ? "monitor_state_required" : "attachment_roles_required"}});
    const deployment={};
    const result=await prepareConversation({request,prepare,files:["a.csv","b.csv"],implicitPair,
      deployment,monitor:{old:true},ui:{confirm:async()=>true}});
    assert.equal(result.public.status,"ready");
    assert.deepEqual(request.roles,implicitPair ? {series:"f1",update_series:"f2"} : {series:"f2",update_series:"f1"});
    assert.equal(deployment.monitor_state,undefined);
  }
});

test("ask for a missing event or cutoff, preserving supplied inputs", async () => {
  for (const key of ["event_date","as_of","update_as_of"]) {
    const request={question:"分析",facts:{identity:{pixel_id:"sample"}}};
    const prepare=async()=>({public:request.facts[key] ? {status:"ready"} :
      {status:"needs_input",reason_code:key==="as_of"?"metadata_required":"iso_date_required",fields:[key]}});
    const result=await prepareConversation({request,prepare,ui:{input:async()=>"2022-09-21"}});
    assert.equal(result.public.status,"ready");
    assert.equal(request.facts[key],"2022-09-21");
    assert.equal(request.facts.identity.pixel_id,"sample");
  }
});

test("two implicit CSV files need their series roles even when the chain is explicit", async () => {
  for (const missingDate of [false,true]) {
    const request={question:"初始化并更新",roles:{before:"f1",after:"f2"}};
    const prepare=async()=>({public:{task_id:"T07",status:"needs_input",...(
      missingDate && !request.facts?.as_of ? {reason_code:"metadata_required",fields:["as_of"]} :
      !request.roles.series ? {reason_code:"missing_uploaded_files",fields:["series"]} : {status:"ready"}
    )}});
    const result=await prepareConversation({request,prepare,files:["a.csv","b.csv"],implicitPair:true,
      deployment:{},ui:{confirm:async()=>true,input:async()=>"2022-02-03"}});
    assert.equal(result.public.status,"ready");
    assert.deepEqual(request.roles,{series:"f1",update_series:"f2"});
  }
});

test("request each SAR observation date once", async () => {
  const roles=["pre_event_1","pre_event_2","post_event"];
  const request={question:"三期洪水",roles:{pre_event_1:"f2",pre_event_2:"f1",post_event:"f3"}};
  const prepare=async()=>{
    const role=roles.find(k=>!request.facts?.[k]?.date);
    return {public:role ? {status:"needs_input",reason_code:"iso_date_required",fields:[role+".date"]} : {status:"ready"}};
  };
  const days=["2020-02-01","2020-01-01","2020-03-01"];
  const prompts=[];
  const result=await prepareConversation({request,prepare,files:["early.tif","late.tif","post.tif"],
    ui:{input:async text=>{prompts.push(text);return days.shift();}}});
  assert.match(prompts[0],/较晚.*late\.tif/);
  assert.match(prompts[1],/较早.*early\.tif/);
  assert.equal(result.public.status,"ready");
  assert.equal(request.facts.post_event.date,"2020-03-01");
});

test("supplementary region counts never replace a receipt or run on an unrequested product", async () => {
  const raw = { task_id:"T03", profile:"rgb", status:"verified", metrics:{ valid_pixels:65536, candidate_pixels:12 } };
  const pins = [{files:{mask_label:{path:"untrusted.png"}}}];
  for (const prompt of ["请统计变化像素。","不用统计斑块数量。","请输出掩膜。"])
    assert.equal(await withRequestedRegions({},prompt,raw,pins),raw);
  for (const variant of [{status:"withheld"}, {profile:"spectral"}, {task_id:"T01"},
    {metrics:{...raw.metrics,region_count:0}}]) {
    const summary = {...raw,...variant};
    assert.equal(await withRequestedRegions({},"统计变化区域数量",summary,pins),summary);
  }
  const result = await withRequestedRegions({},"统计变化区域数量",{...raw,message:"已核验像素。"},pins);
  assert.match(result.message,/区域数量未能核验/);
  assert.equal(result.metrics,raw.metrics);
});

test("explain the direction of a verified optical water comparison only for the matching products", async () => {
  const step = { tool:"rs_worldfloods_compare_optical_water",
    products:["mask_label","water_mask_before","water_mask_after","valid_mask"] };
  const water = { task_id:"T08", profile:"optical_water", status:"verified", operation:"detect",
    message:"已核验。", steps:[step], metrics:{candidate_pixels:17,valid_pixels:100} };
  const prepared = {task_id:"T08"};
  const next = await explainResult(prepared,water);
  assert.match(next.message,/前期非水、后期为水/);
  assert.match(next.message,/不能据此确认洪灾/);
  assert.deepEqual({...next,message:water.message},water);
  assert.equal(water.message,"已核验。");
  for (const patch of [{profile:"sar_triplet"},{status:"needs_review"},{steps:[]},
    {steps:[{ ...step, tool:"rs_floodvit_detect_sar_floods" }]},{steps:[{ ...step, products:["mask_label"] }]}]) {
    const input = {...water,...patch};
    assert.equal(await explainResult(prepared,input),input);
  }
  assert.equal(await explainResult({task_id:"T12"},water),water);
});

test("flag uniform verified building estimates without changing status or pixel counts", async () => {
  const task = {task_id:"T01"};
  const receipt = { ...task, profile:"rgb", operation:"detect", message:"已核验。", status:"verified" };
  for (const [n,label] of [[0,"全空"],[20,"全满"]]) {
    const raw = {...receipt,metrics:{changed_pixels:n,valid_pixels:20,total_pixels:36}};
    const result = await explainResult(task,raw);
    assert.ok(result.message.includes(label));
    assert.match(result.message,/人工复核/);
    assert.deepEqual({...result,message:raw.message},raw);
  }
  for (const metrics of [{changed_pixels:0,valid_pixels:0},{changed_pixels:1,valid_pixels:20},
    {changed_pixels:0},{valid_pixels:20}]) {
    const input = {...receipt,metrics};
    assert.equal(await explainResult(task,input),input);
  }
  const held={...receipt,status:"needs_review",metrics:{valid_pixels:20,changed_pixels:0}};
  assert.equal(await explainResult(task,held),held);
});
