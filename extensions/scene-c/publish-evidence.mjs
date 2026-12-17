// Uses the task and asset APIs demonstrated by RSPi examples/local-inspection at 22e347e.
import { createHash } from "node:crypto";
import { closeSync, fstatSync, readFileSync, realpathSync } from "node:fs";
import { createRequire } from "node:module";
import { join, relative } from "node:path";
import { pathToFileURL } from "node:url";

const publishTool = "asset_publish_scene_c_evidence";
const mcpPrefix = "mcp__scene_c__";
const jobPattern = "^[0-9a-f]{32}$";
const delivered = new Set(["strict_full", "strict_partial", "estimate", "authorized_estimate"]);
const pngSignature = Buffer.from("89504e470d0a1a0a", "hex");

const webPath = (path) => path.replaceAll("\\", "/");
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const whole = (value) => Number.isSafeInteger(value) && value >= 0;

function messageRefs(prompt) {
  // RSPi appends the current web composer's JSON-quoted attachments on its own line.
  const line = prompt?.trimEnd().split(/\r?\n/).at(-1) ?? "";
  const quoted = /"(?:[^"\\]|\\.)*"/g;
  if (line.replace(quoted, "").trim()) return [];
  try {
    return [...line.matchAll(quoted)].map(([ref]) => JSON.parse(ref))
      .filter((path) => /^inputs\/.+\.(png|jpe?g|tiff?)$/i.test(path));
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    return [];
  }
}

function mcpReceipt(event) {
  if (event.structuredContent?.job_id) return event.structuredContent;
  for (const item of event.content ?? []) {
    if (item.type !== "text") continue;
    try {
      const data = JSON.parse(item.text);
      if (data?.job_id || data?.reason || data?.outcome) return data;
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
  }
  return event.structuredContent;
}

function taskTitle(refs, id) {
  const names = refs.map(path => path.split("/").at(-1).replace(/\.[^.]+$/, "")
    .replace(/[^\p{L}\p{N}_.-]/gu, "_").slice(0, 20));
  const time = new Date().toTimeString().slice(0, 5);
  return `建筑变化 · ${time} · ${id.slice(0, 8)} · ${names.join(" → ")}`;
}

const rejected = new Set(["unsupported_statistics_questions", "statistics_questions_required",
  "step_out_of_order", "backend_unavailable", "invalid_action_parameters", "statistics_requires_job_id_only",
  "step_failed", "web_job_inactive", "attempt_finished"]);

function boundedFile(core, cwd, path) {
  if (core.projectTarget(cwd, path) !== path) throw new Error("Scene C 产物路径包含链接");
  const fd = core.openAssetFd(cwd, path, []);
  try {
    if (fstatSync(fd).size > 64 * 1024 * 1024) throw new Error("Scene C 产物超过大小限制");
    return readFileSync(fd);
  } finally {
    closeSync(fd);
  }
}

function readDelivery(core, cwd, receipt) {
  const run = `outputs/scene-c/${receipt.job_id}/run`;
  const delivery = `${run}/job/customer-delivery`;
  if (receipt.result_path !== `${run}/result.json` || receipt.delivery_dir !== delivery) {
    throw new Error("Scene C 终态回执的路径与任务不匹配");
  }

  const root = realpathSync(cwd);
  const result = JSON.parse(boundedFile(core, root, join(root, receipt.result_path)));
  if (!delivered.has(result.outcome) || result.outcome !== receipt.outcome ||
      result.public_delivery !== true || result.reason !== "delivered" || result.publication?.verified !== true) {
    throw new Error("Scene C 当前任务尚未完成验证交付");
  }

  const files = new Map();
  for (const name of ["report.json", "mask.png", "support.png", "overlay.png"]) {
    const bytes = boundedFile(core, root, join(root, delivery, name));
    if (sha256(bytes) !== result.publication.sha256?.[name]) {
      throw new Error(`Scene C 产物指纹与终态回执不一致：${name}`);
    }
    files.set(name, bytes);
  }

  const report = JSON.parse(files.get("report.json"));
  const { changed_pixels: changed, valid_pixels: valid, region_count: regions, target_pixels: total } = report;
  if (report.outcome !== result.outcome || ![changed, valid, regions, total].every(whole) ||
      !valid || changed > valid || valid > total || regions > changed ||
      changed !== result.changed_pixels || valid !== result.valid_pixels || regions !== result.region_count ||
      report.change_ratio !== changed / valid) {
    throw new Error("Scene C 报告统计与终态回执不一致");
  }

  const overlay = files.get("overlay.png");
  if (report.overlay?.display_only !== true || overlay.length < 33 ||
      !overlay.subarray(0, 8).equals(pngSignature) || overlay.toString("ascii", 12, 16) !== "IHDR") {
    throw new Error("Scene C 缺少有效的 T2 叠加图");
  }
  const width = overlay.readUInt32BE(16), height = overlay.readUInt32BE(20);
  if (!width || !height || width * height !== total) throw new Error("Scene C 叠加图尺寸与报告不一致");
  for (const name of ["overlay", "mask", "support"]) {
    if (report[name]?.path !== `${name}.png` || report[name].sha256 !== result.publication.sha256[`${name}.png`]) {
      throw new Error(`Scene C 报告的产物引用不一致：${name}`);
    }
  }
  return { files, report, width, height };
}

export async function registerSceneCPublisher(pi, coreDir) {
  if (process.env.RSPI_SUBAGENT === "1") return;
  const core = await import(pathToFileURL(join(coreDir, "dist/index.js")).href);
  const { ensureTask, readTask, saveTask, activeTaskId } = await import(pathToFileURL(join(coreDir, "dist/task-store.js")).href);
  const { Type } = createRequire(join(coreDir, "package.json"))("typebox");
  let refs = [], jobId, receipt, reportArgs, taskId, pendingReport, sceneRequest, stopped, strictRequested, earlyTask;
  const failures = new Map();

  pi.on("before_agent_start", (event, ctx) => {
    refs = event.messageType === "user" ? messageRefs(event.prompt) : [];
    jobId = receipt = reportArgs = taskId = pendingReport = earlyTask = undefined;
    const request = event.prompt?.trimEnd().split(/\r?\n/).slice(0, -1).join("\n") ?? "";
    const modeText = request.replace(/(?:不用|无需|不必|不需要|不要)(?:做|使用|开启)?(?:严格|精确|准确)/g, "");
    strictRequested = /严格|精确|准确结果|(?:禁止|不要|不允许|不接受|不能|拒绝|不准|别).{0,5}估[计算]|\bstrict\b|\bexact results?\b|\bno estimates?\b/i.test(modeText);
    sceneRequest = refs.length > 0 && /建筑|房屋|房子|楼宇|\b(?:buildings?|houses?)\b|\bscene[_ -]?c\b/i.test(request);
    failures.clear();
    stopped = false;
    // The project-wide report selector otherwise leaves a previous pair's overlay visible.
    if (!sceneRequest || !ctx.isProjectTrusted() ||
        core.sessionCollaborationMode(ctx.sessionManager) === "plan" || activeTaskId(ctx)) return;
    if (refs.length === 2) {
      earlyTask = ensureTask(pi, ctx, taskTitle(refs, "待检查"));
      taskId = earlyTask.taskId;
    } else if (refs.length === 1) {
      const slot = { taskId: "t-scene-c-missing-pair", goal: "建筑变化 · 待补双期影像" };
      const prior = readTask(ctx.cwd, slot.taskId);
      if (!prior || (!prior.legacy && prior.goal === slot.goal)) {
        saveTask(pi, ctx, { ...slot, status: "running" });
        saveTask(pi, ctx, { ...slot, status: "failed" });
      }
    }
  });

  pi.on("agent_end", (_event, ctx) => {
    if (earlyTask && activeTaskId(ctx) === earlyTask.taskId) {
      saveTask(pi, ctx, { ...earlyTask, goal: taskTitle(refs, jobId ?? "未出报告"), status: "failed" });
    }
  });

  pi.on("tool_call", (event, ctx) => {
    if (stopped && (event.toolName.startsWith(mcpPrefix) || event.toolName === publishTool ||
        event.toolName === "report_write")) {
      ctx.abort();
      return { block: true, reason: "本轮建筑检测连续失败两次，已停止。请检查错误后重新提交。" };
    }
    if (event.toolName === `${mcpPrefix}start`) {
      if (jobId) return { block: true, reason: `本轮已有 Scene C 任务 ${jobId}，请继续该任务。` };
      const attachments = event.input.attachments;
      if (strictRequested) event.input.mode = "strict";
      else event.input.mode ??= "quick";
      if (!ctx.isProjectTrusted() || core.sessionCollaborationMode(ctx.sessionManager) === "plan" ||
          refs.length !== 2 || !Array.isArray(attachments) || attachments.length !== 2 ||
          attachments.some((path, index) => refs[index] !== path)) {
        return { block: true, reason: "请在本轮依次上传 T1、T2 两张影像。" };
      }
      sceneRequest = true;
    } else if (event.toolName.startsWith(mcpPrefix) && (!jobId || event.input.job_id !== jobId)) {
      return { block: true, reason: "请先以本轮上传的双期影像开始 Scene C 作业。" };
    } else if (event.toolName === "report_write" && sceneRequest) {
      if (!reportArgs) return { block: true, reason: "当前任务没有可发布的 Scene C 变化结果，请在聊天中说明原因。" };
      Object.assign(event.input, reportArgs);
    }
  });

  pi.on("tool_result", (event, ctx) => {
    if (stopped) return;
    const data = event.toolName.startsWith(mcpPrefix) ? mcpReceipt(event) : undefined;
    if (event.toolName.startsWith(mcpPrefix) || event.toolName === publishTool ||
        (event.toolName === "report_write" && sceneRequest)) {
      if (event.isError || rejected.has(data?.reason) || data?.outcome === "technical_failure") {
        const attempts = (failures.get(event.toolName) ?? 0) + 1;
        failures.set(event.toolName, attempts);
        stopped = attempts >= 2;
        const hint = stopped ? "本步骤连续失败两次，停止本轮工具调用，向用户说明原因。" :
          event.toolName === mcpPrefix + "statistics" ? "统计只传本轮 job_id，不传 questions。只可再试一次。" :
          "请根据错误纠正参数，只可再试一次。";
        return { content: [...(event.content ?? []), { type: "text", text: hint }] };
      }
      failures.delete(event.toolName);
    }
    if (event.toolName.startsWith(mcpPrefix)) {
      if (event.toolName === `${mcpPrefix}start` && refs.length === 2 && new RegExp(jobPattern).test(data?.job_id ?? "")) {
        jobId = data.job_id;
        const goal = taskTitle(refs, jobId);
        if (earlyTask) saveTask(pi, ctx, { ...earlyTask, goal });
        else taskId = ensureTask(pi, ctx, goal).taskId;
        sceneRequest = true;
        receipt = reportArgs = undefined;
      } else if (jobId && data?.job_id === jobId && data?.public_delivery === true && delivered.has(data.outcome)) {
        receipt = data;
      }
    } else if (event.toolName === "report_write" && reportArgs && event.details?.taskId === taskId) {
      const report = event.details;
      const path = webPath(report.path);
      const artifacts = report.artifacts.map(webPath);
      if (path === report.path && artifacts.every((item, index) => item === report.artifacts[index])) return;
      // Native report_write emits Windows separators, while the Web file endpoint accepts only "/".
      pendingReport = { ...report, path, artifacts };
      pi.appendEntry("rspi-report", pendingReport);
      normalizeManifest(core, ctx.cwd, pendingReport);
      return { details: pendingReport };
    }
  });

  pi.on("agent_settled", (_event, ctx) => {
    if (pendingReport) normalizeManifest(core, ctx.cwd, pendingReport);
  });

  pi.registerTool({
    name: publishTool,
    label: "归档建筑变化证据",
    description: "Publish the current turn's successfully delivered Scene C job. Then pass returned reportArgs unchanged to report_write.",
    executionMode: "sequential",
    parameters: Type.Object({ job_id: Type.String({ pattern: jobPattern }) }),
    async execute(toolCallId, { job_id: requestedJob }, _signal, _update, ctx) {
      if (!ctx.isProjectTrusted() || core.sessionCollaborationMode(ctx.sessionManager) === "plan") {
        throw new Error("归档需要受信任的项目和执行模式");
      }
      if (!receipt || requestedJob !== jobId || reportArgs) throw new Error("当前会话轮次没有待归档的 Scene C 交付");
      const { files, report, width, height } = readDelivery(core, ctx.cwd, receipt);
      const dir = join(relative(ctx.cwd, core.getTaskDir(ctx.cwd, taskId)), "scene-c", jobId);
      const assets = {};
      for (const [name, bytes] of files) {
        const localPath = join(dir, name);
        core.writeProjectFile(ctx.cwd, localPath, bytes);
        const overlay = name === "overlay.png";
        const record = await core.upsertAssetAsync(ctx.cwd, {
          taskId, localPath, kind: name === "report.json" ? "other" : "image",
          dataRole: overlay ? "display_only" : name === "report.json" ? "metadata" : "categorical",
          producedBy: { tool: publishTool, toolCallId },
          ...(overlay ? { spatial: { frame: "pixel", crs: null, width, height } } : {}),
        });
        pi.appendEntry("rspi-asset", record);
        assets[name] = record.assetId;
      }

      const estimate = report.outcome.endsWith("estimate");
      const ratio = (report.change_ratio * 100).toFixed(2);
      const statistics = `变化比例 **${ratio}%** · **${report.region_count}** 个区域 · **${report.changed_pixels.toLocaleString("en-US")} / ${report.valid_pixels.toLocaleString("en-US")}** 个有效像素中的变化像素`;
      reportArgs = {
        taskId,
        title: `建筑变化检测 · ${jobId.slice(0, 8)}`,
        summary: `![T2 建筑变化叠加图](scene-c/${jobId}/overlay.png)\n\n${statistics}\n\n红色表示有效区内的变化像素。灰色表示未覆盖区域。${estimate ? "当前结果为估计。" : ""}`,
        findings: [{ text: `变化比例 ${ratio}%，符合统计条件的变化区域 ${report.region_count} 个`, status: estimate ? "inferred" : "observed", assets: Object.values(assets) }],
        methods: ["Scene C 双期影像检查、几何检查、变化检测、掩膜复核和统计。"],
        verification: "本轮交付的原始掩膜、有效支持罩、叠加图及统计均已核对交付指纹。",
        limitations: [estimate && !report.geometry_verified ? "目标区内容几何尚未独立核验，结果仅供估计。" : "比例与区域数仅针对有效支持范围。",
          ...(report.quality_warning ? ["清晰度或纹理存在风险，可能误报或漏报。"] : []),
          ...(report.unregistered ? ["数据来源和拍摄时间未登记，无法确认该来源上的检测精度。"] : [])],
      };
      const details = { taskId, jobId, previewAssetId: assets["overlay.png"], reportArgs,
        reportPath: webPath(relative(ctx.cwd, join(core.getTaskDir(ctx.cwd, taskId), "report.md"))) };
      return { content: [{ type: "text", text: JSON.stringify(details) }], details };
    },
  });
}

function normalizeManifest(core, cwd, report) {
  const path = relative(cwd, join(core.getTaskDir(cwd, report.taskId), "manifest.json"));
  const manifest = JSON.parse(readFileSync(core.projectTarget(cwd, path)));
  if (manifest.taskId === report.taskId && manifest.report?.updatedAt === report.updatedAt &&
      (manifest.report.path !== report.path || manifest.report.artifacts?.some(p => p.includes("\\")))) {
    core.writeProjectFile(cwd, path, `${JSON.stringify({ ...manifest, report }, null, 2)}\n`);
  }
}
