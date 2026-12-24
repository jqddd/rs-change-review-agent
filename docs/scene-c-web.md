# Scene C 网页安装、更新与验收

在本机安装 RSPi 和独立的场景仓库。验证环境为 Windows、Node 24、RSPi 22e347e、Python 3.11。下列路径是示例，替换为本机绝对路径。按 RSPi 自身说明构建工作台并配置模型，在网页选择受信任的项目。框架目录只需读取。

## 1. 准备运行环境

在场景仓库根目录执行以下 PowerShell 命令。

```powershell
uv sync --frozen --no-build --project mcp_services/scene_review --python 3.11
$python = uv run --no-sync --project mcp_services/scene_review python -c "import sys; print(sys.executable)"
& $python -B -m mcp_services.scene_c.server --help
```

按[作业准备说明](scene-c-job.md)单独安装实际检测服务、权重，核对来源登记、解释器和文件摘要。门面环境不包含推理权重。使用经过独立核准的双期 Job 作模板，原始 Job 不会重跑。请将部署文件放在网页项目外，禁止放入上传目录或提交密钥。不要根据陌生输入自行补登记。

## 2. 绑定项目和服务

创建 UTF-8 无 BOM 的 web.json。project_root 必须与网页项目实际根目录一致。每个有序双图摘要只登记一次。

```json
{
  "project_root": "D:/projects/scene-demo",
  "approved_jobs": [
    {"path": "D:/approved/pair1/job.json", "sha256": "<独立核准的 Job SHA-256>"},
    {"path": "D:/approved/pair2/job.json", "sha256": "<另一份 Job SHA-256>"}
  ]
}
```

核对配置后用 `(Get-FileHash D:/approved/web.json -Algorithm SHA256).Hash.ToLowerInvariant()` 计算配置摘要。将下面的 scene_c 条目合并到当前工作台的 mcp.json 的 mcpServers 中，先备份，保留其他连接器。command 用上一步的 $python，cwd 用场景仓库根目录。工作台使用 PI_CODING_AGENT_DIR 时检查实际配置目录。不要向算法服务传递模型密钥。

```json
{
  "scene_c": {
    "command": "D:/scene/mcp_services/scene_review/.venv/Scripts/python.exe",
    "cwd": "D:/scene",
    "args": ["-B", "-m", "mcp_services.scene_c.server", "--web-config", "D:/approved/web.json", "--sha256", "<已核准的配置摘要>"],
    "env": {"PYTHONUTF8":"1", "DEEPSEEK_API_KEY":""},
    "timeout": 300,
    "exposure": "deferred"
  }
}
```

在网页项目的 .pi/extensions/scene-c.ts 中注册一次。指向已构建的框架 packages/core 和本分支发布扩展。

```ts
import { registerSceneCPublisher } from "D:/scene/extensions/scene-c/publish-evidence.mjs";
export default async (pi) => registerSceneCPublisher(pi, "D:/RSPi/packages/core");
```

将以下场景指引追加到项目 .pi/APPEND_SYSTEM.md，保留其他场景内容。

> 建筑变化检测只用本轮依次上传的 T1、T2。缺图请补齐，已启用 references 时默认快速初筛，用户要求严格检测或禁止估计时 start 传 mode=strict。未登记图按 inspect 返回的候选先选模，调用 detect 时附 backend 和 selection_reason。通过 tool_search 找到 scene_c，按顺序调用 start、inspect、detect、review、statistics，每步等待回执。start 的 attachments 使用本轮原样路径数组，后续只用本轮 job_id，detect 只选 inspect 允许的 backend，statistics 仅需 job_id。诊断时停止。仅当 public_delivery 为 true 才用 asset_publish_scene_c_evidence 归档，随后将 reportArgs 原样交给 report_write。成功后说明估计限制和报告编号，不猜测面积。

## 3. 运行与更新

从已构建的 RSPi 根目录执行 `node packages/cli/dist/bin.js web --host 127.0.0.1 --port 8766 --no-open`，使用同一个配置目录。已有服务运行时无需重复启动。核对本机扩展后信任对应项目，开新对话。

更新 Python 源码或扩展后，用新对话确认加载新服务。压缩上下文不会更新已启动的工具。若仍看到旧版 statistics 的 questions 参数，等作业结束后重启自己启动的本地工作台，再开新对话。配置内容改变后重新核准摘要。回退时恢复备份与旧扩展，已消费的固定 Job 不能再运行。

## 4. 验收

1. 先只传一张图，应提示补图，不启动检测。工作台复用项目内唯一的“建筑变化 · 待补双期影像”状态项，避免上一份报告继续显示。重复缺图不会逐次新建检测任务。随后在同一会话重新附上两张图再发送请求。
2. 依次上传已登记的两张图片，发送“请检测建筑变化，允许原网格估计，在右侧报告展示变化比例、区域数和叠加图”。确认仅调用一次统计，图像和数值同屏。换图后任务编号应不同。
3. 同一轮内，扩展对每个 Scene C 步骤分别计数，成功会重置对应计数。收到第二次失败时提示停止，继续发起场景调用会被拦截并中止。保护针对经过扩展的调用，不覆盖绕过扩展的独立客户端。
4. 任务名称含本地时间、作业编号前八位及两张图片名。重新打开历史对话后，若右侧仍选中其他任务，在报告下拉框按短编号选择。也可用归档回执的 reportPath 定位已写入的报告。场景扩展不更改工作台的历史选择状态。
5. 运行定向测试时将 SCENE_C_RSPI_CORE_DIR 指向 packages/core，将 SCENE_C_TEST_1596_DELIVERY 指向包含 overlay.png 的已验证 1596 交付目录。运行 `node --test extensions/scene-c/publish-evidence.test.mjs`，检查没有跳过。另用上述 Python 运行 `-B -m unittest tests.agent.test_scene_web_jobs tests.agent.test_scene_mcp tests.agent.test_scene_session`。

已在上述 Windows 环境用 DeepSeek Flash 验证 LEVIR test_7_1 双图。单图提示后在同一会话补齐两图，TinyCD 生成掩膜，统计一次完成，结果为原网格估计，9,106 / 65,536 个变化像素、13.89%、10 个区域。刷新后重新选择报告，图像解码为 256×256。切回待补图状态时无交付图。上述数字仅用于该样例的回归核验，不应提供给模型作为提示。

更新旧部署时，移除 `quality_registration` 服务和 `scene_review` 中的 `rs_check_image_alignment`、`rs_correct_image_registration`。重新生成并核准作业及其索引摘要。检测结果仅为原网格估计，未验证几何对齐。
