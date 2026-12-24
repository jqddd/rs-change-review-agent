// Offline integration check. Replay only this run's real local MCP receipts.
// Use the local Scene C publisher and the native RSPi report writer.
import assert from "node:assert/strict";
import { existsSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { registerSceneCPublisher } from "./source/extensions/scene-c/publish-evidence.mjs";
import registerReport from "./RSPi/packages/extensions/report/dist/index.js";
import { closeLedgers } from "./RSPi/packages/core/dist/index.js";

const root = realpathSync(process.argv[2]);
assert.ok(dirname(root) === join(import.meta.dirname, "runs") || root === join(import.meta.dirname, "workbench"));
const summary = JSON.parse(readFileSync(join(root, "result.json"), "utf8"));
const cwd = summary.workbench ? join(import.meta.dirname, "workbench/project") : join(root,"project");
assert.equal(realpathSync(cwd), cwd);
assert.equal(summary.decision.public_delivery, true);
assert.match(summary.job_id, /^[0-9a-f]{32}$/);
assert.equal(existsSync(join(root, "published.json")), false);
const entries = [], tools = new Map(), handlers = new Map();
const ctx = { cwd, sessionManager: { getBranch: () => entries }, isProjectTrusted: () => true,
  abort() { throw Error("Scene C publication was stopped"); } };
const pi = {
  appendEntry(customType, data) { entries.push({type:"custom", customType, data}); },
  registerTool(tool) { tools.set(tool.name, tool); },
  on(name, fn) { handlers.set(name, [...(handlers.get(name) ?? []), fn]); }
};
async function emit(type, event) {
  for (const cb of handlers.get(type) ?? []) {
    const change = await cb(event, ctx);
    if (change?.block) throw Error(change.reason);
    if (change) Object.assign(event, change);
  }
}
async function exec(name, input) {
  const event = { toolName:name, input };
  await emit("tool_call", event);
  Object.assign(event, await tools.get(name).execute("local-" + name, event.input, undefined, undefined, ctx));
  await emit("tool_result", event);
  return event.details;
}
try {
  registerReport(pi);
  await registerSceneCPublisher(pi, join(import.meta.dirname, "RSPi/packages/core"));
  entries.push({type:"message", message:{role:"user"}});
  const question = summary.mode === "strict" ? "请严格检测两期影像的建筑变化。禁止估计。" : "请检测两期影像的建筑变化。我接受估计结果。";
  await emit("before_agent_start", {messageType:"user", prompt:question + '\n"inputs/T1.png" "inputs/T2.png"'});
  assert.deepEqual(summary.actions.map(s => s.tool), ["start","inspect","detect","review","statistics"]);
  for (const step of summary.actions) {
    assert.equal(step.isError, false);
    const event = {toolName:"mcp__scene_c__" + step.tool, input:structuredClone(step.args)};
    await emit("tool_call", event);
    assert.deepEqual(event.input, step.args);
    await emit("tool_result", {...event, content:[{type:"text",text:JSON.stringify(step.response)}], isError:false});
  }
  const published = await exec("asset_publish_scene_c_evidence", {job_id:summary.job_id});
  const result = await exec("report_write", published.reportArgs);
  await emit("agent_end", {});
  await emit("agent_settled", {});
  assert.equal(entries.findLast(e=>e.customType==="rspi-task").data.status, "done");
  assert.equal(result.path, published.reportPath);
  const report = join(cwd, result.path);
  const text = readFileSync(report, "utf8");
  const overlay = join(dirname(report),"scene-c",summary.job_id,"overlay.png");
  assert.deepEqual(readFileSync(overlay),readFileSync(join(dirname(summary.report),"overlay.png")));
  const manifest = JSON.parse(readFileSync(join(dirname(report),"manifest.json"),"utf8"));
  assert.equal(manifest.report.path,result.path);
  assert.equal(manifest.assets.find(a=>a.assetId===published.previewAssetId).dataRole,"display_only");
  assert.ok(text.includes((summary.decision.changed_pixels/summary.decision.valid_pixels*100).toFixed(2)+"%"));
  if (summary.decision.outcome.includes("estimate")) assert.ok(text.includes("当前结果为估计"));
  writeFileSync(join(root,"published.json"),JSON.stringify({run:basename(root),jobId:summary.job_id,
    task:published.taskId,report,overlay,mode:"offline-real-receipts"},null,2)+"\n",{flag:"wx"});
  console.log("RSPi 归档报告",report);
} finally {
  closeLedgers();
}
