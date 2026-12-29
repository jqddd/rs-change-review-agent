// Runs only in the trusted, single-project Web worker. Never merge client data into deployment.
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { open, readFile, readdir, realpath, stat } from "node:fs/promises";
import { isAbsolute, join, dirname, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { pathToFileURL } from "node:url";

const sha = bytes => createHash("sha256").update(bytes).digest("hex");

export function observation(question, count) {
  const lines = question.trim().split(/\r?\n/);
  const last = lines.at(-1);
  let data = {};
  if (/^观测日期[：:]/u.test(last)) {
    const days = lines.pop().slice(5).trim().split(/[\s,，、]+/);
    if (days.length !== count) throw Error("请按附件顺序逐一提供观测日期");
    data.dates = Object.fromEntries(days.map((day, i) => ["f" + (i + 1), day]));
  } else if (/^观测信息[：:]/u.test(last)) {
    try { data = JSON.parse(lines.pop().slice(5)); }
    catch { throw Error("请检查观测信息格式"); }
    if (!data || typeof data !== "object" || Array.isArray(data) ||
        Object.keys(data).some(k => !["dates","roles","valid_for","facts","products"].includes(k)))
      throw Error("只接受观测日期、附件关系、观测属性和产品要求");
  }
  // The upstream spectral selector reads these two shared fields from common.
  // Promote only facts that both observations explicitly report identically.
  const facts = data.facts;
  if (facts?.before?.modality === "optical" && facts.after?.modality === "optical" && (facts.common === undefined ||
      (facts.common && typeof facts.common === "object" && !Array.isArray(facts.common)))) {
    for (const key of ["modality","band_ids"]) {
      const a = facts.before[key], b = facts.after[key];
      if (a === undefined || JSON.stringify(a) !== JSON.stringify(b)) continue;
      facts.common ??= {};
      if (Object.hasOwn(facts.common, key) && JSON.stringify(facts.common[key]) !== JSON.stringify(a))
        throw Error("两期共同属性与各期观测信息不一致");
      facts.common[key] = a;
      delete facts.before[key];
      delete facts.after[key];
    }
  }
  return { question: lines.join("\n").trim(), ...data };
}

async function smallPng(file) {
  const fd = await open(file, "r");
  try {
    const buf = Buffer.alloc(24);
    const { bytesRead } = await fd.read(buf, 0, buf.length, 0);
    return bytesRead === 24 && buf.toString("hex", 0, 8) === "89504e470d0a1a0a" &&
      buf.readUInt32BE(16) === 256 && buf.readUInt32BE(20) === 256;
  } finally { await fd.close(); }
}

export async function routerEntry(c, prepared) {
  const raw = await readFile(prepared.mcp_config);
  if (sha(raw) !== prepared.mcp_sha256) throw Error("本次连接配置摘要不符");
  const entry = JSON.parse(raw).mcpServers.scene_router;
  if (await realpath(entry.command) !== await realpath(c.python) ||
      await realpath(entry.cwd) !== await realpath(c.source) ||
      entry.args.slice(0,3).join(" ") !== "-B -m mcp_services.scene_router.server")
    throw Error("本次连接与部署版本不符");
  entry.args = ["-I","-B","-X","utf8",join(c.router,"windows_router.py"), ...entry.args.slice(3)];
  entry.env = { ...entry.env, SCENE_SOURCE_ROOT: entry.cwd, SCENE_WEB_PROCESS:"1" };
  return entry;
}

export async function waitForClose(config) {
  const pid = Number(await readFile(join(dirname(config), "router.pid"), "ascii"));
  if (!Number.isSafeInteger(pid) || pid <= 0) throw Error("未获得本次连接的进程标识");
  for (let i = 0; i < 200; i++) {
    try { process.kill(pid, 0); }
    catch (error) { if (error.code === "ESRCH") return; throw error; }
    await delay(100);
  }
  throw Error("连接未关闭，暂不发布结果");
}

// Reuse exactly the same pinned files. Confirm changes of intent, including partial series mappings.
export async function prepareConversation({ request, deployment, prepare, monitor, ui, files, implicitPair }) {
  let session = await prepare();
  const issue = session.public;
  if (issue.task_id === "T07" && issue.status !== "ready") {
    const roles = implicitPair ? {} : request.roles ?? {};
    const twoSeries = files.length === 2 && files.every(f => /\.(npz|csv)$/i.test(f)) &&
      Object.keys(roles).every(k => ["series","update_series"].includes(k)) &&
      Object.values(roles).every(v => v === "f1" || v === "f2");
    const mappingMissing = (!roles.series || !roles.update_series) && (
      (issue.reason_code === "missing_uploaded_files" && issue.fields?.some(f => ["series","update_series"].includes(f))) ||
      (["metadata_required","iso_date_required"].includes(issue.reason_code) && issue.fields?.includes("as_of"))
    );
    if (twoSeries && (mappingMissing || ["operation_required","monitor_state_required","attachment_roles_required"].includes(issue.reason_code))) {
      const history = roles.series ?? (roles.update_series === "f1" ? "f2" : "f1");
      const update = roles.update_series ?? (history === "f1" ? "f2" : "f1");
      const filename = id => files[id === "f1" ? 0 : 1];
      if (history === update || !await ui.confirm("确认在线监测步骤",
        "是否用 " + filename(history) + " 初始化监测，再用 " + filename(update) + " 更新？本轮不使用先前状态。"))
        return session;
      request.roles = {series:history, update_series:update};
      request.question += "\n用户确认本次初始化并更新。";
      session = await prepare();
    } else if (issue.reason_code === "monitor_state_required" && monitor && files.length === 1) {
      deployment.monitor_state = monitor;
      session = await prepare();
    }
  }

  const labels = {
    "before.date":"前期采集日期", "after.date":"后期采集日期", "observation.date":"采集日期",
    "pre_event_1.date":"灾前较晚一期采集日期", "pre_event_2.date":"灾前较早一期采集日期", "post_event.date":"灾后采集日期",
    event_date:"事件日期", as_of:"监测截止日期", update_as_of:"新增观测截止日期",
  };
  while (typeof ui.input === "function" && session.public.status === "needs_input" &&
         ["iso_date_required","metadata_required"].includes(session.public.reason_code)) {
    const fields = session.public.fields;
    if (fields?.length !== 1 || !Object.hasOwn(labels,fields[0])) break;
    const field = fields[0];
    const [role, key] = field.split(".");
    const target = key ? request.facts?.[role] : request.facts;
    if (target?.[key ?? role] != null) break;
    const id = key && request.roles?.[role];
    const file = /^f[1-9]\d*$/.test(id ?? "") ? files?.[Number(id.slice(1)) - 1] : undefined;
    const prompt = "请填写真实" + labels[field] + (file ? " [" + file + "]" : "");
    const day = (await ui.input(prompt + "（不清楚请取消）","YYYY-MM-DD"))?.trim();
    if (!day || !/^\d{4}-\d{2}-\d{2}$/.test(day)) break;
    request.facts ??= {};
    request.facts[role] = key ? { ...target, [key]:day } : day;
    session = await prepare();
  }
  return session;
}

export async function explainResult(prepared, summary) {
  if (summary.task_id !== prepared.task_id) return summary;
  if (summary.status === "verified" && summary.operation === "detect") {
    const m = summary.metrics;
    if (summary.task_id === "T08" && summary.profile === "optical_water" &&
        summary.steps?.some(s => s.tool === "rs_worldfloods_compare_optical_water" &&
          ["mask_label","water_mask_before","water_mask_after","valid_mask"].every(k => s.products?.includes(k)))) {
      return { ...summary, message:summary.message +
        " 变化候选只统计两期共同有效范围内前期非水、后期为水的疑似新增水面。" +
        " 两期水体掩膜可供对照。未统计退水或常年水体，不能据此确认洪灾。" };
    }
    if (summary.task_id === "T01" && summary.profile === "rgb" &&
        Number.isSafeInteger(m?.valid_pixels) && m.valid_pixels > 0 &&
        (m.changed_pixels === 0 || m.changed_pixels === m.valid_pixels)) {
      const mode = m.changed_pixels === 0 ? "全空" : "全满";
      return { ...summary, message:summary.message +
        " 有效区建筑预测" + mode + "，请人工复核双期影像和掩膜。不能据此确认整个有效区均无变化或均有变化。" };
    }
  }
  if (summary.task_id === "T18") {
    if (summary.status === "needs_input" && summary.reason_code === "point_not_resolved")
      return { ...summary, message:summary.message + " 不能据此断定该位置没有变化。" };
    const count = summary.metrics?.candidate_count;
    if (summary.status !== "verified" || !Number.isSafeInteger(count) || count < 0) return summary;
    if (count > 0)
      return { ...summary, message:summary.message + " 候选掩膜可能重叠，数量不代表实际目标数。AnyChange 可能漏检，请结合双期原图复核候选及未标出区域。" };
    const hint = summary.operation === "point" ? "请核对点选位置和时相。" : "请核对观测时相和分析范围。";
    return { ...summary, message:summary.message + " 本次未找到候选目标，不能据此断定没有变化。" + hint };
  }
  if (summary.profile !== "spectral") return summary;
  const tool = "rs_irmad_detect_spectral_changes";
  const delivered = summary.status === "verified" && summary.steps?.some(step => step.tool === tool);
  if (!delivered && !(summary.status === "failed" && summary.reason_code === "legacy_execution_failed")) return summary;
  let message = summary.message;
  if (delivered) {
    const {candidate_pixels:count, valid_pixels:valid} = summary.metrics ?? {};
    if (Number.isSafeInteger(count) && Number.isSafeInteger(valid) && valid > 0 && count >= 0 && count <= valid)
      message += " 光谱变化候选占有效像素的 " + (100 * count / valid).toFixed(2) + "%。";
    message += " IR-MAD 仅用于辅助筛查，不能将候选范围当作已确认的实际变化。请复核配准、云影和反射率可比性。";
  }
  const fallback = delivered ? { ...summary, message:message + " 无法核实 IR-MAD 是否收敛。" } : summary;

  // The public receipt omits the detector error. Never forward private diagnostics.
  try {
    const root = dirname(prepared.mcp_config);
    const runs = (await readdir(root,{withFileTypes:true})).filter(d => d.name.startsWith("legacy-"));
    if (runs.length !== 1 || !runs[0].isDirectory()) return fallback;
    const dir = join(root,runs[0].name);
    if ((await readdir(dir)).some(name => ["handoff-error.log","handoff-stop.json"].includes(name))) return fallback;
    async function readEvidence(file) {
      if (await realpath(file) !== file || (await stat(file)).size > 2_000_000) throw Error("回执不可核实");
      return readFile(file);
    }
    const handoff = JSON.parse(await readEvidence(join(dir,"handoff.json")));
    if (handoff.intent?.task !== summary.task_id ||
        handoff.config_sha256 !== sha(await readEvidence(join(root,"request.json"))) ||
        handoff.question_sha256 !== sha(await readEvidence(join(root,"question.txt")))) return fallback;
    const trace = JSON.parse(await readEvidence(join(dir,"adaptive_result.json")));
    if (trace.intent?.task !== summary.task_id) return fallback;
    if (delivered) {
      if (trace.status !== "completed" || trace.deliveries?.length !== 1 || trace.deliveries[0].tool !== tool)
        return fallback;
      const mask = trace.deliveries[0].artifacts?.mask_label;
      const calls = JSON.parse(await readEvidence(join(dir,"invocations.json")));
      const matches = calls.filter(c => c.ok === true && c.tool === tool &&
        c.result?.artifacts?.some(a => a.kind === "mask_label" && a.path === mask));
      if (!mask || matches.length !== 1) return fallback;
      const d = matches[0].result.diagnostics;
      if (typeof d?.converged !== "boolean" || !Number.isSafeInteger(d.iterations) || d.iterations < 1 ||
          d.valid_pixels !== summary.metrics.valid_pixels || d.candidate_pixels !== summary.metrics.candidate_pixels)
        return fallback;
      const metrics = { ...summary.metrics, converged:d.converged, iterations:d.iterations };
      const warning = d.converged ? "" : " IR-MAD 迭代 " + d.iterations + " 次后仍未收敛。";
      return { ...summary, metrics, message:message + warning };
    }
    const failed = trace.stages?.at(-1);
    if (trace.status === "failed" &&
        trace.deliveries?.length === 0 && failed?.ok === false &&
        failed.tool === tool &&
        failed.error?.endsWith("Too few effective unchanged samples for stable weighted CCA")) {
      return { ...summary, message:"IR-MAD 的有效不变样本不足，未生成变化结果。请核对两期影像的重叠范围和有效区掩膜，或指定可比的波段子集后重试。系统未更换波段或模型。" };
    }
  } catch {
    // A missing or unreadable trace cannot justify a more specific explanation.
  }
  return fallback;
}

// Single-tile PNG/JPEG requests normally return only a binary label and pixel
// counts. Reuse the pinned statistics module only after the host verified both.
export async function withRequestedRegions(c, question, summary, deliveries) {
  const m = summary.metrics;
  if (summary.status !== "verified" || summary.profile !== "rgb" || summary.task_id === "T01" ||
      m?.region_count != null || !Number.isSafeInteger(m?.valid_pixels) || !Number.isSafeInteger(m?.candidate_pixels) ||
      !/(?:区域|图斑|斑块|连通域)(?:的)?(?:数|个数|有多少)|(?:统计|多少|几个|几处)[^。！？\n]{0,18}(?:区域|图斑|斑块|连通域)|\b(?:count|number of)\s+(?:change\s+)?(?:regions|components)\b/iu.test(question) ||
      /(?:不用|无需|不要|不必|不统计|不需要)[^。！？\n]{0,16}(?:区域|图斑|斑块|连通域)/u.test(question)) return summary;
  const pin = deliveries?.length === 1 && deliveries[0].files?.mask_label;
  if (!pin || !/\.png$/i.test(pin.path)) return summary;
  try {
    const { stdout } = await promisify(execFile)(c.python, [
      "-I", "-B", "-X", "utf8", join(c.router, "rgb_regions.py"), c.source,
      pin.path, pin.sha256, String(m.valid_pixels), String(m.candidate_pixels),
    ], { timeout:60000, windowsHide:true, maxBuffer:65536 });
    const count = Number(stdout.trim());
    if (!/^\d+$/.test(stdout.trim()) || !Number.isSafeInteger(count) || count * 6 > m.candidate_pixels)
      throw Error("Invalid region count");
    return { ...summary, metrics:{ ...m, region_count:count, region_min_pixels:6 },
      message:summary.message + " 宿主按已核验掩膜统计出 " + count + " 个变化区域（八邻域，至少 6 像素）。区域数不等于目标个数。" };
  } catch {
    return { ...summary, message:summary.message + " 区域数量未能核验，仅报告已有像素统计。" };
  }
}

export async function intake(c, projectRoot, parsed, ctx, monitor) {
  if (![c.deployment,c.router,c.source,c.python].every(v => typeof v === "string" && isAbsolute(v)))
    throw Error("请核对宿主绝对路径");
  const { python, ...deployment } = JSON.parse(await readFile(c.deployment, "utf8"));
  if (await realpath(python) !== await realpath(c.python) ||
      ["proposed_task_id","monitor_state","building_registration","building_priority"].some(k => Object.hasOwn(deployment,k)) ||
      Object.hasOwn(deployment.policy_by_profile ?? {}, "new_flood") ||
      (c.productKinds !== undefined && !Array.isArray(c.productKinds)))
    throw Error("请核对项目的独立部署配置");
  const serviceConfig = JSON.parse(await readFile(resolve(c.source, deployment.config), "utf8"));
  const services = serviceConfig.mcpServers ?? (serviceConfig.schema_version === "0.1" && serviceConfig.services);
  if (Object.hasOwn(services ?? {}, "sar_flood"))
    throw Error("部署配置引用了未发布的洪水处理服务");
  const bridge = await import(pathToFileURL(join(c.source,"integrations","rspi","attachments.mjs")).href);
  const request = observation(parsed.question, parsed.files.length);
  const uploads = {};
  for (const [i, path] of parsed.files.entries()) uploads["f" + (i + 1)] = await bridge.pinUpload(projectRoot, path);
  const pair = parsed.files.length === 2 && !request.roles && !request.valid_for && !request.dates &&
    parsed.files.every(p => /\.(png|jpe?g|csv)$/i.test(p));
  if (pair) request.roles = { before:"f1", after:"f2" };
  const listing = parsed.files.map((f, i) => "f" + (i + 1) + "  " + f + "  " +
    uploads["f" + (i + 1)].sha256.slice(0, 12)).join("\n");
  const consent = (pair ? "确认顺序为前期 → 后期。" : "按影像元数据或所提供的观测信息确定时相。") +
    "仅授权下列文件。如为多期比较，请确认同地、已对齐并允许按原网格估计。";
  if (!await ctx.ui.confirm("授权本次变化分析", listing + "\n" + consent))
    throw Error("未确认输入授权或对齐");
  deployment.confirm_alignment = true;
  const prepare = () => bridge.runSceneC({ projectRoot, python, deployment, uploads, request, prepareOnly:true });
  let session = await prepareConversation({ request, deployment, prepare, monitor, ui:ctx.ui, files:parsed.files, implicitPair:pair });
  if (session.public.profile === "new_flood") {
    return { issue: { task_id:"T08", status:"unavailable", reason_code:"profile_not_released",
      message:"本版不提供双期雷达洪水检测。洪水分析支持同轨灾前两景加灾后一景雷达，或双期光学水体影像。" } };
  }
  if (session.public.task_id === "T01" && session.public.reason_code === "building_registration_required") {
    // This separate WebJobs service already verifies its own project pins and authorizations.
    if (c.standardBuilding === true &&
        pair && !request.facts && !request.products && parsed.files.every(p => /\.png$/i.test(p)) &&
        (await Promise.all(Object.values(uploads).map(f => smallPng(f.path)))).every(Boolean))
      return { standard:true, async check(files) {
        if (JSON.stringify(files) !== JSON.stringify(parsed.files)) return false;
        for (const [i, f] of files.entries()) {
          const now = await bridge.pinUpload(projectRoot, f).catch(() => null);
          if (now?.sha256 !== uploads["f" + (i + 1)].sha256) return false;
        }
        return true;
      } };
    if (deployment.building_backends?.length && await ctx.ui.confirm("核实建筑影像",
      "请核对本次前后两期数据同源、覆盖同一区域、网格可比且来源没有冲突。允许在未知参考域上估计建筑变化？")) {
      deployment.building_registration = { source:"user_upload", same_parent:true, temporal_pair:true,
        source_conflict:false, published_grid_comparable:true, allow_cross_domain_estimate:true };
      session = await prepare();
    }
  }
  if (session.public.status !== "ready") {
    const issue = { ...session.public };
    if (issue.reason_code === "monitor_state_required")
      issue.message += " 如需同时建档并更新，请在原问题中明确写出“初始化并更新”。";
    return { issue };
  }
  const prepared = session.private.prepared;
  const entry = await routerEntry(c, prepared);
  async function finish(receipt) {
    await waitForClose(prepared.mcp_config);
    const result = await bridge.finishSceneC({ projectRoot, session, receipt });
    const explained = await explainResult(prepared, result.public);
    const summary = await withRequestedRegions(c, request.question, explained, result.private?.deliveries);
    if (summary.status !== "verified") return { summary };
    const kinds = [...new Set(summary.steps.flatMap(s => s.products))];
    // The T01 Markdown report is private. publishProducts accepts its JSON statistics only.
    const allowed = kinds.filter(k => k !== "report" && (c.productKinds === undefined || c.productKinds.includes(k)));
    const files = allowed.length ? await bridge.publishProducts(projectRoot, result, allowed) : [];
    const state = result.private.deliveries.at(-1).host_state;
    const steps = summary.steps.map(s => ({ ...s, products:s.products.filter(k => allowed.includes(k)) }));
    return { summary:{ ...summary, steps, files }, state:state?.monitor_state ? state : undefined };
  }
  return { entry, finish, priority:prepared.priority, task:prepared.task_id };
}
