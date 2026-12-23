# Scene C 网页选模参考

仅在本地批准的网页配置中启用。保持原有场景选择、已登记任务的候选权限和各模式的质量及几何裁决。固定 CLI 及未配置 references 的网页沿用原路径。模型权重和参考图均无需放进 RSPi 仓库。

## 配置

在已有 web.json 的 project_root、approved_jobs 旁增加以下字段。示例路径和摘要请替换为本机批准值。

```json
{
  "references": {
    "root": "D:/scene-references",
    "python": "D:/environment/python.exe",
    "feature_manifest_sha256": "<features/manifest.json 的 SHA256>",
    "screening_template_sha256": "<approved_jobs 中含候选后端的 Job SHA256>"
  }
}
```

服务端部署目录须位于上传目录之外，仅由部署方写入。将服务参数 --web-config 和 --sha256 一起更新，在新会话中加载。回退时同时去掉 references 和 screening_deployment，重新核对配置摘要并重启服务。筛查模板只提供检查服务及候选后端资料。未登记请求生成独立 ID，原模板的登记、图像与授权不会转给新图。

- root/fingerprints.sqlite 保存有序 T1、T2 文件哈希及数据域提示。运行 `python -m scripts.build_fingerprints <inventory.csv> <root>/fingerprints.sqlite` 建库或增量更新。未核原件、冲突或查不到时仍检索图像特征。
- root/features 保存 manifest.json、stats.npz、dino.npz。按[参考库迁移说明](../examples/scene_c/references/README.md)选择 v1 八域或 v2 九域，每域各十对。原始八域清单的重建仍用 `scripts.build_domain_features`。扩展版保留旧 80 行，核对父模板、增量顺序、分域计数、特征源码和两份矩阵的摘要。机器或部署目录变动后重新绑定并批准本地清单。检索时两个进程各自检查清单，单项失败保留另一项。
- 模型历史包含注册表中的合格参考和原有固定子集成绩。v2 还从受信任的清单读取 ValaisCD 验证成绩，仅投影给本次已部署、工具和权重及训练域一致的后端。登记来源或唯一已核命中确定查询域，其他情形用 stats 和 dino 各自前两名的并集。固定子集仍单列在 historical_benchmarks。空列表表示没有合格证据。分数是局部样本变化类 F1，不能外推到新图，完整训练重叠情况未知。
- 精确匹配使用原件字节。TIFF 无损转 PNG 也会改变文件摘要。图像特征只看解码后按时序排列的双期 RGB。版本变更会改变统计归一化尺度，请在同版本同方法内比较距离。指纹、相似度及历史成绩均不授予执行权限，也不能绕过 geometry。

## Agent 使用规则

建筑变化请求中读取 inspect.model_advice。登记任务优先原登记，以 geometry 实际返回的候选为准，自主选择一个后端，selection_reason 用于提交选模依据，宿主不持久保存这段自由文本。相似度只在各自方法内按距离从小到大比较，不能换算成置信概率。两法不一致要说明分歧。没有可核验信息时不声称最优。

未登记请求仅支持原生 256×256 双期输入。M1 核对像素网格，M2 检查质量。两期目标 RGB 完全相同则拒绝。inspect 返回 model_advice.registered=false 时，从本次 backends 中自主选一项，调用 geometry 时提交 job_id、backend 和简短 selection_reason。只有通过后才能按原选择调用 detect。

可在网页配置的顶层添加 screening_deployment，含部署 JSON 的绝对 path 和 sha256。部署文件只含 services 和 backends，按 Job 的相同规范填写，且仅供陌生请求使用。保留 references 指向原模板及已登记任务。接入示例采用以下七套权重。

| 后端 | 训练域 |
|---|---|
| tinycd | LEVIR-CD |
| schanger | S2Looking |
| schanger_plus | LEVIR-CD+ |
| fotbcd_hybridsiam | FOTBCD |
| mci | LEVIR-MCI，仅建筑类别 |
| bandon_tinycd | BANDON |
| gz_dminet | GZ-CD，标签与纯建筑任务的等价性待核 |

四个新增服务使用各自后端名拼接 _detect_building_change，服务参数包含 -X scene_expert=后端名，SCENE_EXPERT_WEIGHTS 指向固定权重。宿主按作业注入 SCENE_EXPERT_OUTPUT。服务、权重和实际推理依赖均由部署方另行提供。

Agent 比较两套独立的相似度排序、训练域、匹配来源的 references 和 historical_benchmarks。后者是排除开发面板同图后的 WHU 30 窗与 EGY 26 窗变化类微 F1，按各自来源分别统计。禁止将其解释成当前输入精度。相似度不改变来源资格。实际调用后端与几何裁决分开核验。

网页启用 references 时，start 默认 mode=quick。需要严格检测或禁止估计时传 mode=strict。严格模式保留原质量限制并拒绝几何未知。几何确认仅限像素位置，不能证明两期拍摄日期。原任务只批准严格检测时不能扩权。登记任务在 geometry 后选模。geometry 返回 target_eligible 后执行 detect、review、statistics。

快速初筛只在完整有效的原生 256 网格放宽清晰度与纹理提示。近乎常量图仍拒绝。未登记图的时相关系保持未知。M3 明确错位、局部冲突或证据无效均不放行。仅独立地标不足且无反证时，用 16 个同坐标分块比较两期灰度带通结构。每块两期标准差均至少 2、相关系数至少 0.40 才计入，至少两个象限各有一块即可，不再限制行列。通过后只能给原图初筛估计。阈值属于开发试验，不能作为真实配对或几何合格的证明。

## 交接入口

[参考库迁移](../examples/scene_c/references/README.md) · [七模型部署模板](../examples/scene_c/experts/README.md)

网页需启用 extensions/scene-c/publish-evidence.mjs 来核对本轮附件。直接 stdio 仅供受控客户端，调用方须独立绑定本次输入，服务端的项目目录检查无法证明文件属于当前消息。

[十二对离线实验结果和网页链路图](scene-c-reports/m5-panel12/README.md)
