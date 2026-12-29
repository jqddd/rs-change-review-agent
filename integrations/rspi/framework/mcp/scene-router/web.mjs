// Loaded by Pi in the Web RPC worker. Host configuration lives outside the workspace.
import { execFile } from "node:child_process";
import { pathToFileURL } from "node:url";
import { createHash, randomUUID } from "node:crypto";
import { createWriteStream } from "node:fs";
import { pipeline } from "node:stream/promises";
import { lstat, open, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { extname, join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";

export function parsePrompt(text) {
  const i = text.lastIndexOf("\n");
  if (i <= 0) return;
  const refs = text.slice(i + 1).match(/"(?:[^"\\]|\\.)*"/g);
  if (!refs || refs.join(" ") !== text.slice(i + 1)) return;
  let files;
  try { files = refs.map(s => JSON.parse(s)); } catch { return; }
  if (files.length > 256 || new Set(files).size !== files.length || !files.every(f => /^inputs\/[^\\/:<>"|?*\x00-\x1f]+$/u.test(f))) return;
  return { question: text.slice(0, i), files };
}

const sha = data => createHash("sha256").update(data).digest("hex");

async function prepare(c, project, request, ctx) {
  const rgb = request.files.length === 2 && request.files.every(p => /\.(png|jpe?g)$/i.test(p));
  if (!rgb && !c.approved?.length) return;
  const root = await realpath(c.privateRoot);
  const dir = await mkdtemp(join(root, "request-"));
  try {
    return await bindRequest(c, project, request, ctx, dir, rgb);
  } catch (error) {
    if (await realpath(dir) === dir) await rm(dir, { recursive: true, force: true });
    throw error;
  }
}

async function bindRequest(c, project, request, ctx, dir, rgb) {
  const paths = [];
  const hashes = [];
  for (const f of request.files) {
    const path = join(project, f);
    const stat = await lstat(path);
    if (!stat.isFile() || stat.nlink !== 1 || await realpath(path) !== path) throw Error("附件不在授权目录");
    const handle = await open(path, "r");
    try {
      const current = await handle.stat();
      if (current.dev !== stat.dev || current.ino !== stat.ino)
        throw Error("附件已更换");
      const dest = join(dir, "input-" + paths.length + (rgb ? extname(path) : ".bin"));
      const hash = createHash("sha256");
      const stream = handle.createReadStream();
      stream.on("data", chunk => hash.update(chunk));
      await pipeline(stream, createWriteStream(dest, { flags: "wx", mode: 0o600 }));
      hashes.push(hash.digest("hex"));
      paths.push(dest);
    } finally { await handle.close(); }
  }
  if (new Set(hashes).size !== hashes.length) throw Error("不能重复使用同一附件");
  const consent = rgb ? "确认两期原图同地、已对齐，允许按原始像素网格估计？" : "允许使用此项目已核准的专用数据配置？";
  if (!await ctx.ui.confirm("授权本次变化分析", request.files.join(" → ") + "\n" + consent)) {
    throw Error("未确认输入授权或对齐");
  }
  const question = join(dir, "question.txt");
  await writeFile(question, request.question, { flag: "wx", mode: 0o600 });
  const env = { SCENE_SOURCE_ROOT: c.source, RSPI_MCP_WEIGHTS_DIR: c.weights };
  let entry;
  if (rgb) {
    const args = ["-E", "-s", "-B", "-X", "utf8", join(c.router, "bind.py"), "--question-file", question,
      "--before", paths[0], "--after", paths[1], "--work-root", dir, "--confirm-alignment",
      "--detector-python", c.detector || c.python];
    for (const [name, python] of Object.entries(c.detectors ?? {})) args.push("--detector-python-for", name + "=" + python);
    for (const [name, script] of Object.entries(c.overlays ?? {})) args.push("--detector-overlay-for", name + "=" + script);
    const { stdout, stderr } = await promisify(execFile)(c.python, args, {
      cwd: c.router, env: { ...process.env, ...env, PYTHONIOENCODING: "utf-8" }, windowsHide: true, timeout: 120000,
    });
    if (stderr.includes("Excluded unavailable checkpoint")) ctx.ui.notify("部分模型权重不可用，已排除对应候选。", "warning");
    entry = JSON.parse(await readFile(stdout.trim(), "utf8")).mcpServers["scene-router"];
  } else {
    // Match the complete ordered manifest set, never execute a user-provided config.
    const roles = ["before", "after", "manifest", "update", "state"];
    for (const pin of c.approved) {
      const raw = await readFile(pin.path);
      if (sha(raw) !== pin.sha256) throw Error("专用配置摘要不符");
      const approved = JSON.parse(raw);
      const targets = approved.targets.filter(t => Object.keys(t.inputs).length === paths.length);
      if (!targets.length) continue;
      approved.targets = targets.filter(t => {
        const ordered = roles.filter(key => Object.hasOwn(t.inputs, key));
        return ordered.length === paths.length && ordered.every((key, i) => t.inputs[key].sha256 === hashes[i]);
      });
      approved.targets = approved.targets.filter(t => t.requirement !== "new_flood" &&
        t.candidate_products?.profile !== "new_flood" && !t.services?.includes("sar_flood"));
      if (!approved.targets.length) continue;
      if (entry) throw Error("多个授权配置匹配同组附件");
      approved.question_sha256 = sha(request.question);
      approved.work_root = dir;
      const config = join(dir, "approved.json");
      const data = JSON.stringify(approved);
      await writeFile(config, data, { flag: "wx", mode: 0o600 });
      entry = { command: c.python, cwd: c.router, env, args: ["-I","-B","-X","utf8",join(c.router,"server.py"),
        "--question-file",question,"--question-sha256",approved.question_sha256,"--legacy-config",config,"--legacy-sha256",sha(data)] };
    }
    if (!entry) throw Error("没有匹配的专用输入授权");
  }
  entry.env.SCENE_WEB_PROJECT = project;
  entry.exposure = "direct";
  entry.timeout = 900;
  return entry;
}

function excludedRequest(question) {
  const text = question.normalize("NFKC").trim().replace(/\s+/g, " ")
    .split(/\s*(?:[,;:.!?。！？]|但|而是|\bbut\b)\s*/i)
    .filter(part => !/^(?:请|please\s+)?(?:不要|不需要|不用|不做|不检测|不分析|不考虑|无需|勿|而非|忽略|排除|跳过|禁止|别|do not\b|without\b|exclude\b|ignore\b)/i.test(part))
    .join(" ");
  return /(?<![a-z0-9_])(?:t13|irg[-_ ]?mcs)(?![a-z0-9_])|异构.{0,8}(?:影像|变化|图像)|异源.{0,6}(?:影像|图像)变化|heterogeneous\s+(?:images?|change)|(?:sar|雷达).{0,28}(?:光学|optical)|(?:光学|optical).{0,28}(?:sar|雷达)/i.test(text);
}

export default function sceneWeb(pi) {
  const file = process.env.RSPI_SCENE_HOST;
  if (!file) return;
  let pending, active, scoped = false, denied = false, bound, standard, monitor, strict = false;
  let clarification, attachmentTurn = false;
  function disconnect() {
    const name = active;
    active = bound = standard = clarification = undefined;
    if (name) return pi.unregisterMcpServer(name);
  }
  function settle() {
    attachmentTurn = false;
    return disconnect();
  }
  // Pi can retry an interrupted provider stream after agent_end. Keep the same
  // authorization until settlement, never reopen a completed connection.
  pi.on("agent_end", () => attachmentTurn ? undefined : disconnect());
  pi.on("agent_settled", settle);
  pi.on("session_shutdown", () => { monitor = undefined; return settle(); });

  // Chat Completions clients may keep the original tool list on a retry. Only
  // advertise this upload's tools. Execution is independently checked below.
  pi.on("before_provider_request", ({ payload }) => {
    if (!attachmentTurn || standard || !Array.isArray(payload?.tools) ||
        !payload.tools.every(t => t?.type === "function" && typeof t.function?.name === "string")) return;
    const tools = active ? payload.tools.filter(t => t.function.name.startsWith("mcp__" + active + "__")) : [];
    if (tools.length) return { ...payload, tools };
    const final = { ...payload };
    delete final.tools;
    delete final.tool_choice;
    delete final.parallel_tool_calls;
    return final;
  });
  pi.on("tool_call", e => {
    if (clarification) return { block:true, reason:clarification };
    if (!scoped && !denied) return;
    if (attachmentTurn && !standard && (!active || !e.toolName.startsWith("mcp__" + active + "__")))
      return { block:true, reason:active ? "本轮只允许使用已授权的变化分析连接" : "本轮没有可执行的连接，请依据已有回执作答" };
    if ((denied || bound || (strict && !standard)) && e.toolName.startsWith("mcp__scene_c__"))
      return { block:true, reason:"本轮未授权单独的建筑服务" };
    if (standard && e.toolName === "mcp__scene_c__start")
      return standard.check(e.input?.attachments).then(ok => ok ? undefined : { block:true, reason:"附件与本轮授权不符，请重新上传" });
    if (standard && e.toolName.startsWith("mcp__scene_c__") &&
        (!standard.job || e.input?.job_id !== standard.job))
      return { block:true, reason:"仅允许操作本轮附件产生的建筑任务" };
    if (/^mcp__scene_router(?:_[a-f0-9]+)?__/.test(e.toolName) &&
        (!active || !e.toolName.startsWith("mcp__" + active + "__")))
      return { block:true, reason:"本轮未授权此连接" };
    if (bound && e.toolName === "mcp__" + active + "__run_legacy" &&
        (e.input?.priority ?? "balanced") !== bound.priority)
      return { block:true, reason:"请按本轮原始问题的优先级执行 " + bound.priority };
    if (bound && e.toolName === "mcp__" + active + "__route" && e.input?.task_id === "T13")
      return { block:true, reason:"当前版本暂不支持异构影像变化检测" };
  });
  pi.on("tool_result", async e => {
    if (standard && e.toolName === "mcp__scene_c__start") {
      const wire = e.structuredContent;
      standard.job = !e.isError && !wire?.isError ? wire?.structuredContent?.job_id : undefined;
      return;
    }
    if (!bound || !active) return;
    const action = bound.task === "T01" ? "statistics" : "run_legacy";
    if (e.toolName !== "mcp__" + active + "__" + action) return;
    const current = bound;
    denied = true;
    let summary;
    try {
      // Pi wraps the original MCP CallToolResult in the tool event's structuredContent.
      const wire = e.structuredContent;
      await disconnect();
      if (e.isError || wire?.isError || !wire?.structuredContent)
        throw Error("missing structured MCP receipt");
      const result = await current.finish(wire.structuredContent);
      if (result.state) monitor = { key:current.key, state:result.state };
      summary = result.summary;
    } catch {
      summary = { status:"withheld", message:"未能核验回执或发布文件，本次不能报告成功。请检查服务及输出目录。" };
    }
    return { content:[{ type:"text", text:JSON.stringify(summary) }], details:summary,
      structuredContent:summary, isError:summary.status !== "verified" };
  });
  pi.on("input", e => {
    if (e.source === "rpc" && !e.streamingBehavior && !e.images?.length) pending = e.text;
    else pending = undefined;
    return { action: "continue" };
  });
  pi.on("before_agent_start", async (e, ctx) => {
    const raw = pending;
    pending = undefined;
    await settle();
    if (e.messageType !== "user" || !e.prompt || ctx.mode !== "rpc") return;
    // Inline images cannot bind file paths, but the request still needs the scope check.
    const parsed = parsePrompt(e.prompt);
    const request = raw === e.prompt ? parsed : undefined;
    const unsupported = excludedRequest(parsed?.question ?? e.prompt);
    try {
      const c = JSON.parse(await readFile(file, "utf8"));
      strict = !!c.deployment;
      const project = await realpath(ctx.cwd);
      scoped = project === await realpath(resolve(c.project));
      if (!scoped) {
        denied = false;
        return;
      }
      if (!request && !unsupported) {
        denied = strict;
        return;
      }
      attachmentTurn = strict && !!(request || unsupported);
      if (unsupported) {
        denied = true;
        const message = "当前版本暂不支持异构影像变化检测，请勿改用其他任务或模型。";
        ctx.ui.notify(message, "warning");
        return { systemPrompt: e.systemPrompt + "\n停止分析，直接告知用户：" + message };
      }
      denied = false;
      const id = ctx.sessionManager.getSessionId();
      let entry;
      if (c.deployment && !(c.approved?.length && request.files.every(f => /\.json$/i.test(f)))) {
        const { intake } = await import(pathToFileURL(join(c.router,"intake.mjs")).href);
        const key = sha(JSON.stringify([project, id, c.deployment]));
        const result = await intake(c, project, request, ctx, monitor?.key === key ? monitor.state : undefined);
        if (result.issue) {
          denied = true;
          clarification = "本轮未执行。不要调用任何工具。只按检查结果说明原因和所缺信息，请用户连同原附件重新提交。";
          ctx.ui.notify(result.issue.message, "warning");
          return { systemPrompt:e.systemPrompt + "\n" + clarification + "\n" + JSON.stringify(result.issue) };
        }
        if (result.standard) {
          if (!pi.getActiveTools().includes("mcp__scene_c__start")) throw Error("请先部署标准建筑服务");
          standard = result;
          return { systemPrompt:e.systemPrompt + "\n使用 mcp__scene_c__start，严格按本轮附件顺序。仅在 inspect 通过后按候选及输入信息选模，依次检测、复核与统计。根据最终交付回执报告结果。" };
        }
        bound = { ...result, key };
        entry = result.entry;
      } else {
        entry = await prepare(c, project, request, ctx);
        if (!entry) return;
      }
      const name = "scene_router_" + sha(bound ? id + ":" + randomUUID() : id).slice(0, 12);
      const prefix = "mcp__" + name + "__";
      if (pi.getActiveTools().some(t => t.startsWith(prefix))) throw Error("路由名称已占用");
      active = name;
      pi.registerMcpServer(name, entry);
      for (let i = 0; i < 300; i++) {
        if (pi.getActiveTools().includes(prefix + "route")) {
          if (bound) {
            return { systemPrompt:e.systemPrompt + "\n附件已由宿主核对，仅用本轮 " + prefix +
              " 工具。请读完 route 的补充任务说明，按原问题中的观测类型和目标产物自主选任务。" +
              "普通多波段反射率的光谱筛查按监测对象选任务。专门查耕地或农田变化用 T06，混合地物的变化候选用 T03。" +
              "筛查依据是光谱差异，要求候选占比、迭代或收敛信息也不改变监测对象。" +
              "有独立的光谱向量变化目标或明确高光谱观测时才考虑 T15。普通多光谱不能称为高光谱。" +
              "T14 需要多光谱城市变化目标，不能仅凭卫星名称或波段数选它。任务不清或冲突时请澄清。" +
              "开放类别指全图目标提取或指定位置的目标查询。" +
              "先调用 route，仅在 routed 时继续。legacy 调用 run_legacy，priority 取 " +
              bound.priority + "。scene_c 依次 inspect、从获准候选中按输入证据选后端 detect、review、statistics（building 包含 pixels、regions）。" +
              "每步等待回执，不得调用其他服务或脚本替代。run_legacy 或建筑 statistics 返回后连接即关闭，停止工具调用并直接答复。" +
              "仅在最终 verified 时报告统计、局限和 files 中实际发布的相对路径，否则说明缺项或失败原因。" +
              "回执没有区域数时请说明未提供，不要从变化像素数推算区域数量，也不要补调工具。" +
              "按回执说明候选方向和人工复核提示。verified 仅表示交付核验通过，不保证检测准确。" +
              "如提示未收敛或无法核实收敛情况，必须在结论中说明该限制。" +
              "若本次使用 IR-MAD，应说明仅作光谱辅助筛查，报告回执中的候选占比，不得当作实际变化比例。" +
              "若本次使用 AnyChange，需说明可能漏检，不能从无候选推断无变化，候选数量不代表实际目标数。" };
          }
          return { systemPrompt: e.systemPrompt + "\n当前附件已绑定。建筑变化使用 scene_c。其他变化分析先调用 " + prefix + "route 自主判断任务，仅当 routed 且 legacy 时调用 " + prefix + "run_legacy。按回执返回结果、文件及限制，未交付时说明原因。不要用建筑结果替代其他任务，不用临时脚本重复分析。" };
        }
        await delay(100);
      }
      throw Error("路由服务未就绪");
    } catch (error) {
      disconnect();
      denied = true;
      const reason = error.code || error.cmd || error instanceof SyntaxError || !/^[\u4e00-\u9fff]/u.test(error.message)
        ? "请检查部署、输入格式和权重" : error.message;
      ctx.ui.notify("跨场景绑定失败：" + reason, "warning");
      return { systemPrompt: e.systemPrompt + "\n本次附件未获有效绑定，停止变化分析并说明原因。" + reason };
    }
  });
}
