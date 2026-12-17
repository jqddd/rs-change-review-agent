import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { registerSceneCPublisher } from "./publish-evidence.mjs";

const coreDir = process.env.SCENE_C_RSPI_CORE_DIR;
const fixtureDir = process.env.SCENE_C_TEST_1596_DELIVERY;
const job = "1".repeat(32);
const attachments = ["inputs/T1.png", "inputs/T2.png"];

test("用户明确要求严格时覆盖默认模式，否定严格时保留快速模式", { skip: !coreDir }, async (t) => {
  const h = await harness(temporaryProject(t));
  for (const [text, mode] of [["", "quick"], ["严格检测", "strict"], ["不能估计", "strict"],
    ["不接受估算", "strict"], ["要精确结果", "strict"], ["不用严格测量，做估计", "quick"]]) {
    await h.emit("before_agent_start", { messageType: "user",
      prompt: "建筑变化" + text + "\n" + attachments.map(p => JSON.stringify(p)).join(" ") });
    const input = text ? { attachments, mode: "quick" } : { attachments };
    assert.equal(await h.emit("tool_call", { toolName: "mcp__scene_c__start", input }), undefined);
    assert.equal(input.mode, mode);
    await h.emit("agent_end", {});
    await h.emit("agent_settled", {});
  }
});

function temporaryProject(t) {
  const cwd = mkdtempSync(join(tmpdir(), "scene-c-publish-"));
  t.after(async () => {
    const { closeLedgers } = await import(pathToFileURL(join(coreDir, "dist/index.js")).href);
    closeLedgers();
    rmSync(cwd, { recursive: true, force: true });
  });
  return cwd;
}

async function harness(cwd) {
  const entries = [], tools = new Map(), hooks = new Map();
  const pi = {
    appendEntry: (customType, data) => entries.push({ type: "custom", customType, data }),
    registerTool: (tool) => tools.set(tool.name, tool),
    on: (name, cb) => hooks.set(name, [...(hooks.get(name) ?? []), cb]),
  };
  const ctx = { cwd, sessionManager: { getBranch: () => entries }, isProjectTrusted: () => true,
    abort() { this.aborted = true; } };
  const native = await import(pathToFileURL(join(dirname(coreDir), "extensions/report/dist/index.js")).href);
  native.default(pi);
  await registerSceneCPublisher(pi, coreDir);

  async function emit(name, event) {
    for (const handler of hooks.get(name) ?? []) {
      const change = await handler(event, ctx);
      if (change?.block) return change;
      if (change) Object.assign(event, change);
    }
  }
  return {
    entries,
    ctx,
    emit,
    async turn(paths) {
      entries.push({ type: "message", message: { role: "user" } });
      await emit("before_agent_start", { messageType: "user", prompt: `识别建筑变化\n${paths.map((p) => JSON.stringify(p)).join(" ")}` });
    },
    async execute(name, args) {
      const event = { toolName: name, input: args };
      assert.equal(await emit("tool_call", event), undefined);
      const result = await tools.get(name).execute("test-call", args, undefined, undefined, ctx);
      Object.assign(event, result);
      await emit("tool_result", event);
      return event.details;
    },
  };
}

test("其他场景上传图片时不创建建筑任务或拦截报告", { skip: !coreDir }, async (t) => {
  const h = await harness(temporaryProject(t));
  await h.emit("before_agent_start", { messageType: "user", prompt: '检查足球场\n"inputs/building.png"' });
  assert.equal(h.entries.some((entry) => entry.customType === "rspi-task"), false);
  assert.equal(await h.emit("tool_call", { toolName: "report_write", input: {} }), undefined);
});

test("单图和错序不能开启作业，也不能运行或发布上一轮作业", { skip: !coreDir }, async (t) => {
  const cwd = temporaryProject(t);
  const h = await harness(cwd);
  const start = (paths) => h.emit("tool_call", { toolName: "mcp__scene_c__start", input: { attachments: paths } });
  await h.turn(attachments);
  assert.equal((await start([...attachments].reverse())).block, true);
  assert.equal(await start(attachments), undefined);
  const early = h.entries.find(e => e.customType === "rspi-task").data;
  assert.equal(early.status, "running");
  await h.emit("tool_result", { toolName: "mcp__scene_c__start", structuredContent: { job_id: job } });
  await h.emit("agent_settled", {});
  const firstTask = h.entries.findLast((entry) => entry.customType === "rspi-task").data.taskId;
  assert.equal(firstTask, early.taskId);
  await h.turn(attachments.slice(0, 1));
  assert.equal((await start(attachments)).block, true);
  assert.equal((await h.emit("tool_call", { toolName: "mcp__scene_c__detect", input: { job_id: job } })).block, true);
  await assert.rejects(h.execute("asset_publish_scene_c_evidence", { job_id: job }), /待归档/);
  const newTask = h.entries.findLast((entry) => entry.customType === "rspi-task").data.taskId;
  assert.notEqual(firstTask, newTask);
  await h.turn(attachments.slice(0, 1));
  assert.equal(h.entries.findLast(e => e.customType === "rspi-task").data.taskId, newTask);
  assert.equal(new Set(h.entries.filter(e => e.customType === "rspi-task").map(e => e.data.taskId)).size, 2);
  assert.match(h.entries.findLast(e => e.customType === "rspi-task" && e.data.taskId === firstTask).data.goal, /11111111 · T1 → T2/);
  assert.equal((await h.emit("tool_call", {toolName:"report_write", input:{}})).block, true);
  assert.equal(existsSync(join(cwd, "outputs", newTask, "report.md")), false);
  assert.equal(existsSync(join(cwd, "outputs", "scene-c")), false);
});

test("拒绝的双图结束早建任务，统计语义错误与工具失败合并计数，新轮次恢复", { skip: !coreDir }, async t => {
  const h = await harness(temporaryProject(t));
  const start = { toolName: "mcp__scene_c__start", input: { attachments } };
  const stats = { toolName: "mcp__scene_c__statistics", input: { job_id: job } };
  await h.turn(attachments);
  const early = h.entries.at(-1).data;
  assert.equal(early.status, "running");
  await h.emit("tool_call", start);
  await h.emit("tool_result", { ...start, structuredContent: { outcome: "diagnosis", reason: "source_registration_missing" } });
  await h.emit("agent_end", {});
  await h.emit("agent_settled", {});
  assert.equal(h.entries.at(-1).data.status, "failed");
  assert.equal(h.entries.at(-1).data.taskId, early.taskId);
  await h.turn(attachments);
  assert.notEqual(h.entries.at(-1).data.taskId, early.taskId);
  await h.emit("tool_result", { ...start, structuredContent: { job_id: job } });
  const first = { ...stats, content: [{type:"text", text:'{"reason":"unsupported_statistics_questions"}'}] };
  await h.emit("tool_result", first);
  assert.match(first.content.at(-1).text, /只传本轮 job_id/);
  assert.equal(await h.emit("tool_call", stats), undefined);
  await h.emit("tool_result", { ...stats, isError: true });
  assert.equal((await h.emit("tool_call", stats)).block, true);
  assert.equal(h.ctx.aborted, true);
  assert.equal(await h.emit("tool_call", {toolName:"tool_search"}), undefined);
  await h.turn(attachments);
  assert.equal(await h.emit("tool_call", start), undefined);
});

test("1596 经真实 RSPi 资产和原生报告登记，首段图片，刷新清单有效", { skip: !coreDir || !fixtureDir }, async (t) => {
  const cwd = temporaryProject(t);
  const run = `outputs/scene-c/${job}/run`;
  const delivery = `${run}/job/customer-delivery`;
  mkdirSync(join(cwd, delivery), { recursive: true });
  const hashes = {};
  for (const name of ["report.json", "mask.png", "support.png", "overlay.png"]) {
    const bytes = readFileSync(join(fixtureDir, name));
    writeFileSync(join(cwd, delivery, name), bytes);
    hashes[name] = createHash("sha256").update(bytes).digest("hex");
  }
  const receipt = { job_id: job, outcome: "estimate", public_delivery: true, delivery_dir: delivery, result_path: `${run}/result.json` };
  writeFileSync(join(cwd, receipt.result_path), JSON.stringify({ ...receipt, reason: "delivered", changed_pixels: 3184, valid_pixels: 65536, region_count: 1, publication: { verified: true, sha256: hashes } }));
  const h = await harness(cwd);
  await h.turn(attachments);
  await h.emit("tool_result", { toolName: "mcp__scene_c__start", structuredContent: {}, content: [{ type: "text", text: JSON.stringify({ job_id: job }) }] });
  await h.emit("tool_result", { toolName: "mcp__scene_c__statistics", content: [{ type: "text", text: JSON.stringify(receipt) }] });
  writeFileSync(join(cwd, delivery, "overlay.png"), "wrong overlay");
  await assert.rejects(h.execute("asset_publish_scene_c_evidence", { job_id: job }), /指纹/);
  writeFileSync(join(cwd, delivery, "overlay.png"), readFileSync(join(fixtureDir, "overlay.png")));
  const published = await h.execute("asset_publish_scene_c_evidence", { job_id: job });
  const render = await h.execute("report_write", published.reportArgs);
  await h.emit("agent_end", {});
  await h.emit("agent_settled", {});
  assert.equal(h.entries.findLast(e => e.customType === "rspi-task").data.status, "done");

  const text = readFileSync(join(cwd, render.path), "utf8");
  assert.match(text, /^# 建筑变化检测 · 11111111\n\n!\[T2 建筑变化叠加图\]/);
  assert.equal(published.reportPath, render.path);
  for (const expected of ["4.86%", "**1** 个区域", "3,184 / 65,536", "当前结果为估计"]) {
    assert.ok(text.includes(expected), expected);
  }
  assert.equal(render.path, `outputs/${published.taskId}/report.md`);
  assert.equal(render.artifacts.every((path) => !path.includes("\\")), true);
  const resolvedImage = join(cwd, dirname(render.path), new RegExp(`scene-c/${job}/overlay.png`).exec(text)[0]);
  assert.deepEqual(readFileSync(resolvedImage), readFileSync(join(fixtureDir, "overlay.png")));
  const manifest = JSON.parse(readFileSync(join(cwd, dirname(render.path), "manifest.json")));
  assert.equal(manifest.report.path, render.path);
  assert.deepEqual(manifest.report.artifacts, render.artifacts);
  assert.equal(manifest.assets.find((asset) => asset.assetId === published.previewAssetId)?.dataRole, "display_only");
});
