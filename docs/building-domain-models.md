# 建筑变化多数据域接入（第一批，2026-12-05）

这批新增两个独立候选：TinyCD-WHU 和 ChangerEx-R18-S2Looking；原 TinyCD-LEVIR 保持原调用入口。它们属于同一个T01任务的不同权重/模型配置，没有新增任务类别。

## 工具与输入

- `rs_tinycd_detect_buildings`：原 TinyCD-LEVIR，已对齐原生256×256 RGB PNG/JPEG。
- `rs_tinycd_whu_detect_buildings`：TinyCD-WHU，已对齐原生256×256 RGB PNG/JPEG。
- `rs_changer_s2looking_detect_buildings`：ChangerEx-R18-S2Looking，已对齐原生1024×1024 RGB PNG/JPEG。

参数仍为 `image_before`、`image_after`、`output_dir`，要求绝对路径；模型选择、设备和权重由服务配置管理。输出为单通道0/1建筑变化Mask、红色预览、像素统计和result.json。不区分新建/拆除、不自动换算平方米，不检查/校正配准，不提供校准置信度。

Changer作者训练crop是512，但该公开权重元数据中的测试是1024整图。因此当前服务只接受原生1024输入，不把用户256图放大后冒充原生数据。此实现未新增切块/回填流程。

## 权重与来源

权重没有提交Git。放置位置：

- `RS-Weight/tinycd_whu/whu_best.pth`，1,276,627 bytes，SHA256 `13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4`。
- `RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt`，45,664,801 bytes，SHA256 `cd61dfdec9c5511bb21de781325ccf2522b26ab5da69f1b72dd17c89e37d8022`。

TinyCD原文件：[作者WHU权重](https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/pretrained_models/whu_best.pth)。代码README限制非商业及研究用途；数据与权重许可须分别核对后再分发。

Changer原文件：[作者公开文件](https://drive.google.com/file/d/1yR-ORxgj7Hjm-J83Htv0rQiNc6w8x1Gs/view)。完整训练检查点136,857,335 bytes，SHA256 `7bf62cda4bb3cd3292dc1329b07947dcad42cb3ca85b70f30818459fdba19815`。从该精确源文件提取全部173个模型张量，不保留优化器，不执行其中config。另一台电脑下载后可执行（CMD单行）：

```bat
D:\AIProjects\Change-Agent\mcp_services\tinycd\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\prepare_changer_checkpoint.py --source "你的原始检查点完整路径"
```

来源、SHA与适配记录在 `algorithms/tinycd_whu/checkpoint.json` 和 `algorithms/changer_s2looking/checkpoint.json`。Changer参考源码与Apache2.0许可在 `algorithms/changer_s2looking/reference`；模型权重及S2Looking影像许可不由代码许可自动覆盖。

### WHU适配边界

公开WHU文件的最后一层有三个 `_mixing_mask.2._mixing._convmix.*` 键；当前作者/项目网络使用 `_mixing_mask.2._convmix.*`。新适配器只做这三个键的一一重命名，279个张量全部严格加载，不用strict=False、不丢张量、不随机补层。每次结果的load_report记录映射。原训练网络的准确版本未独立恢复，因此这属于明确披露的兼容性适配，不能据此声称复现作者WHU论文指标。

### Changer适配边界

纯PyTorch推理移植采用作者旧版类体为参考，固定R18深stem、stage1空间交换、stage2/3通道交换、FDAF、MixFFN。eval SyncBN改为等价BN；所有173个张量严格加载。`scripts/validate_changer_reference.py` 使用项目工作目录内的实际mmcv1.5.0/mmseg0.24.1参考依赖，与作者类体比较；避开与本网络无关的训练CUDA算子包导入，未使用虚假推理层。64/128随机输入比较误差为0，不等于原论文精度复现。

源检查点元数据显示作者使用test同时做validation；后续独立评测应排查训练、选择和测试重叠。

## 安装与发现

新服务有各自 `pyproject.toml`、`uv.lock` 与 `.venv`，复用已缓存依赖，不升级原环境。在PowerShell中分别运行：

```powershell
.\scripts\setup_mcp_services.ps1 -Service tinycd_whu
.\scripts\setup_mcp_services.ps1 -Service changer_s2looking
```

在CMD用一行检查Agent发现，无需API Key：

```bat
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\run_mcp_agent.py --services tinycd,tinycd_whu,changer_s2looking --list-tools
```

新候选已加入 `configs/agent/services.json`。默认配置现在有20个服务/22个工具，任务能力仍为T01–T18；服务数量不等于任务类别数量。本批只重验三个建筑工具的发现，不能把配置数量写成全库本轮重新验收数量。

MCP客户端示例已补充到 `configs/mcp/servers.example.json` 与 `configs/mcp/codex.example.toml`，未更改用户正在使用的Codex连接配置。

## Agent调用与选择

256演示图可测试WHU候选（CMD单行）：

```bat
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\run_mcp_agent.py --services tinycd,tinycd_whu,changer_s2looking --image-before D:\AIProjects\Change-Agent\Multi_change\demo_images\A.png --image-after D:\AIProjects\Change-Agent\Multi_change\demo_images\B.png --require-tool --question "请使用WHU-CD训练域的建筑变化候选实际检测，返回像素数、Mask路径及限制。这是演示图，不要声称验证了WHU精度。"
```

服务通过能力资源提供training_dataset、trained_on、原生尺寸和checkpoint_id。LLM可以按照明确的领域指令选择不同工具；这不等于已经能从任意原始影像判断最优模型。当前缺少统一域外效果证据，不能自动把WHU模型提升为所有航空图的最优模型，也不能盲目把多个Mask投票当可靠复核。

## 首批验收状态（2026-12-05 历史记录）

本批已有：严格权重加载、9项新契约单元检查、共享契约及Agent回归、两个服务真实stdio调用/重复输出隔离、原Lagent链路，以及DeepSeek在两个明确训练域指令下的真实选工具调用。

TinyCD-WHU用已有真实RGB演示对检查调用；不是WHU独立测试集。Changer用明确标注的合成1024图检查调用；不是S2Looking真实遥感图。完整记录在 `reports/building-domain-integration-20261205`。

尚未完成：WHU/S2Looking独立真实测试集精度、来源重叠审计、跨域互测、误报/漏报分组、性能成本统一比较、效果驱动的自适应最优模型选择。后续这些验收通过后才能扩大发布能力声明。

## 跨数据集迁移筛查（2026-12-08）

在原数据域健康核对之后，本轮将原七套建筑权重与 Changer-S2Looking、AnyChange
进行迁移筛查。共九个配置，AnyChange 为类无关候选方法，不能直接视为建筑语义
检测器。没有新增权重、训练或拟合测试阈值，不通过筛查成绩修改 Agent 默认路由。

`scripts/evaluate_building_generalization.py` 在任何新预测之前冻结四域各 64 个
RGB256 裁片。LEVIR-CD 从 32 个原始测试场景各取两个无损窗口；WHU 使用已核验
镜像测试划分的 64 个裁片；S2Looking 沿用 32 个场景的 64 个窗口；ValaisCD 沿用
Sion 的 64 个窗口。按 ID 哈希采样，不根据变化正类挑图。该组样本已在此前研究中
查看过，属于探索性筛查，不能再称为新盲测或完整数据集成绩。

七套建筑配置使用相同的 256 输入窗口和像素计分；已经验收过的对应预测经哈希
核对后复用，缺项才进行新推理。此处统一 LEVIR 前景为原标签 >=128，另三域前景
为 1，Valais 的 255 为忽略。原域核对仍保留各作者标签规则，两套报告不混用。
MCI 与 LEVIR-CD 的来源重叠尚未排除，不将 MCI 的 LEVIR 分数计作独立外部域成绩。

Changer 保留其原生 1024 整图输入，从真实 LEVIR/S2Looking 父图预测后裁取对应
256 窗口；绝不把原始 256 图放大冒充原生观测。因此只测这两个可取得完整父图的
数据域，WHU 和 Sion 此协议明确不支持。Changer 与其余模型的上下文大小不同，
不能据此单独判断模型结构优劣。

AnyChange 使用已安装的官方 SAM ViT-B，在后端 RGB 数组接口上评估候选并集。
预先固定原源码的 grid32、变化角度阈值 155，points_per_batch=8 控制显存，其他
设置保留固定配置。此结果不等于此前 grid8/角度145 的部署策略，也不宣称复现
论文所有评估设置。**当前 MCP 的提示网格上限仍为 16**，且要求真实地理信息与
QA；本次离线 grid32 结果不能冒充现有 MCP 工具已支持该策略。没有为 PNG
测试数据编造地理坐标，也不把类无关候选强行标成建筑。

每模型分别报告各域 F1、IoU、精确率和召回率，保留最差域成绩，不只挑最高分
或用平均分掩盖失败。声明的任务训练集不同仅是外部域判断的第一步，不保证与
所有基础模型预训练图像和地区绝对无交叉。一个外部域表现较好只支持该数据域
和当前协议的适用性，不能据此宣称通用泛化。

```bat
mcp_services\domain_review\.venv\Scripts\python.exe scripts\evaluate_building_generalization.py
mcp_services\domain_review\.venv\Scripts\python.exe scripts\validate_building_generalization.py
```

结果和输入冻结清单位于 [迁移筛查目录](../reports/building-generalization-20261208/frozen-v1)，
各配置逐图保存 Mask、混淆计数、权重与实现指纹，并区分复用预测与新推理。

### 专用建筑配置的筛查观察

以下均指上述每域 64 裁片，不是完整数据集成绩。MCI 在 WHU 的 F1 为 **71.33%**，
TinyCD-LEVIR 为 **67.40%**，说明一些冻结权重在另一个数据域仍能检出相当一部分
建筑变化。但二者在 S2Looking 分别为 **4.75%/1.76%**，在 Sion 分别为
**14.46%/17.35%**，不能据 WHU 单域结果称为通用模型。

反向迁移并不对称：TinyCD-WHU 在本批 WHU 为 **88.82%**，换到 LEVIR 为
**34.02%**。Changer-S2Looking 在本批 S2Looking 为 **62.65%**，换到 LEVIR 为
**29.16%**。这些观察受具体架构、权重、场景分布与窗口上下文共同影响，不能将
差异单独归因为训练数据集。

ChangeFormer 在 Sion 为 **40.27%**，比部分候选高，但在 S2Looking 为 **0%**。
已测的七套原生 256 专用配置，每套最差外部域的 F1 均不超过 **10.5%**；仅有
一个外部域结果的 Changer 也没有显示稳定迁移。当前证据支持按已验证场景限定
使用，尚不支持从中选一套作为所有建筑变化场景的通用默认。

这里的外部属性按每个检查点分别判断：S2Looking 对 Changer 是训练数据域，WHU
对 TinyCD-WHU 是训练数据域，LEVIR 与 MCI 的来源关系仍待排除。因此这是一张
**模型级迁移矩阵**，不等于整个候选池共同未见过的数据，也不是 Agent 独立验收。
未来评价 Agent 的调度收益，仍需单独冻结开发参考，并准备相对整个候选池及本轮
策略开发均有清楚独立性说明的新验收数据。

### AnyChange 与本轮结论

AnyChange 自动候选并集在 LEVIR、WHU、S2Looking、Sion 的 F1 分别为
**20.18%、20.69%、19.74%、1.25%**。对应像素召回率约为 57.7%、67.9%、63.6%、
72.5%，精确率约为 12.2%、12.2%、11.7%、0.63%。前几个域的分数接近，不表示
检测精度已经可用；单看高召回也不成立。该方法有补充变化候选覆盖的潜在价值，
但本次没有建筑语义筛选，不能直接替代专用建筑检测器。

本轮尚未发现能在这四域稳定保持较高 F1 的配置。这个结论限于所测固定权重、
输入上下文和参数，不否定模型的其他版本或经过独立验证的适配方案。普通模型的
原数据域健康核对已通过，跨域低分仍然存在；仅增加模型数量、扩大 MCP 工具目录
或调整 LLM 提示词，不能据此保证未知地区的检测质量。

完整实验包含八套专用建筑配置和一个类无关候选基线，形成 34 个模型—数据域
结果，共 2,176 份裁片预测记录。已核验的历史预测明确标记为复用；Changer 的
同一整图推理产生两个待评分窗口，不能把窗口记录数当作独立整图调用数。
结果仅用于探索性筛查，登记为 `transfer_screening`，不提升默认路由资格。

[全部 F1 对照图](../reports/building-generalization-20261208/frozen-v1/transfer-f1.png)
[完整分数](../reports/building-generalization-20261208/frozen-v1/summary.json)
[样本构成](../reports/building-generalization-20261208/frozen-v1/cohort-diagnostics.json)
[逐像素与来源核验](../reports/building-generalization-20261208/frozen-v1/validation.json)
