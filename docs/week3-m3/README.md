# 第三周 M3 复盘与代码导航

这里保留第三周最后一次 RoMa 门槛复验的本地实现，供排查配准问题。只提交这一版代码。早期结果沿用各自当时的实现和样本，不能把几轮请求相加，也不建议把整条分支合回当前开发线。

**最值得先看的结论**　先看失败发生在哪一步。匹配器找到的点用来提出位移，独立地标用来检查位移是否适用于要交付的区域。两组点来自不同算法。即使匹配器找到几百个点，验证器仍可能从零开始找点。

## 一、从请求到交付

```mermaid
flowchart TD
  A["T1、T2 与目标框"] --> B{"M1 登记、配对与网格可用？"}
  B -->|否| N["诊断并标明范围和原因"]
  B -->|是| C["本地 M3 检查原图并提出位移"]
  C --> D{"目标区是否有真实像素支持和独立几何证据？"}
  D -->|是| Q["M2 检查实际送检图质量"]
  D -->|缺边且有母图| E["在母图内寻找完整邻窗并单独复核"]
  E -->|通过且原目标无反证| Q
  E -->|未通过| N
  D -->|证据不足或冲突| N
  Q -->|未通过| N
  Q -->|通过| M["登记的同域 M5 预测"]
  M --> R["M6 复核并回填到原目标坐标"]
  R --> S["M7 只统计可信覆盖范围"]
```

图示为第三周离线入口的主要路径，省略技术故障。单独调用 M3 不经过上游登记。几何子进程不在 MCP 次数里，分析时要同时看 geometry.json 和业务回执。

## 二、M3 内部怎么判断

```mermaid
flowchart TD
  A["原目标相位检查和局部检查"] --> B{"需要后备匹配？"}
  B -->|否| V["独立核验目标区"]
  B -->|是| C{"正方形 512 或 1024 母图？"}
  C -->|是| H["HAI 分块匹配，再尝试 MINIMA"]
  C -->|否| M["MINIMA，再尝试 RoMa"]
  H --> P{"有合规的平移提议？"}
  M --> P
  M -.-> X["RoMa 扩展范围需目标外独立拟合及一致性检查"]
  X -.-> P
  P -->|否| F["停止，区分工具故障和无候选"]
  P -->|是| T["按 T1 到 T2 采样，生成一次校正和支持罩"]
  T --> V
  V -->|一致且支持充分| Y["几何 ready，交给上层继续检查"]
  V -->|缺边| W["上层判断能否使用母图真实邻窗"]
  V -->|地标不足或局部反证| F
```

| 先读哪个文件 | 重点看什么 |
|---|---|
| [target_geometry.py](../../agent_framework/target_geometry.py) | M3 入口、候选顺序、校正方向、复核与停因 |
| [target_matcher.py](../../agent_framework/target_matcher.py) | 外部工具、代码指纹、16 至 24 像素的 RoMa 扩展条件 |
| [target_landmarks.py](../../agent_framework/target_landmarks.py) 与 [rigid_evidence.py](../../algorithms/quality_registration_mcp/rigid_evidence.py) | 两种地标证据、双向唯一性、覆盖和残差 |
| [offline_auto.py](../../agent_framework/offline_auto.py) | 母图邻窗、支持罩、送检输入绑定与客户诊断 |
| [run_mcp_agent.py](../../scripts/run_mcp_agent.py) | 公开入口 --offline-auto 和部署要求 |

## 三、哪些值得保留，哪些没有解决问题

| 实测 | 结果 | 对下一轮的建议 |
|---|---|---|
| [首轮三类输入](01-initial.md) 与 [第二轮逐例表](02-edge.md) | 已知偏移 (+1,−1) 的逆移正确。第二轮母图内窗交付 65,536 像素，外缘交付 65,025，孤立小窗没有完整上下文。9 个自然目标的 18 次请求交付 0。 | 保留坐标、方向和有效罩测试。控制图成功不能代表真实跨期影像能通过。 |
| [逐点原因](04-landmarks.md) · [原始计数明细](landmarks.csv) | test_101 的 32 个角点中 7 个纹理弱，25 个正向相关不足。FOTBCD 347 只剩 1 个进入反查，因次峰太接近被拒。 | 这两例在四象限检查之前已经没有点，单改象限数无效。先记录各阶段流失，再针对性换验证器。 |
| [自然双路径对照](03-natural.md) | test_101 更换预处理后匹配从 70 增至 253，独立复核仍为 0。MegaDepth 445 的外部参考最大误差从 1.148 降至 0.485 像素。 | 分别评价提议、独立几何和变化检测。照片配准的成功单列。 |
| [RoMa 1419](05-roma.md) · [最终业务复验](06-business.md) | 原 16 像素上限挡住约 18 像素的提议，调整后 1419 几何通过。9 条自然请求中只有 2 条调用 RoMa，0 条进入扩展分支，新增正式交付 0。 | 改上限只影响真正触发条件的请求。先统计工具调用和分支命中。 |
| [邻窗冲突反例](07-review.md) | 原目标有反证时，邻窗的好结果曾掩盖局部异常，修复后该例停止。 | 保留原目标反证，另统计缺证据，避免二者混为一谈。 |

第二轮有真变化且能同范围比较的 10 次离线请求中，校正后 F1 五降五平。S2Looking 1596 小窗从 90.21% 降至 89.15%。正式链路没有生成掩膜时 F1 无定义。离线对照不计入交付。

## 四、复验与边界

运行真实匹配前，请先看 [M3 上游仓库、权重下载与校验清单](weights.md)。

从仓库根目录执行。下方两个 Python 环境分别用于几何和编排测试，可替换成本机等效环境。几何需要 NumPy、Pillow、OpenCV，编排依赖见 [环境文件](../../agent_runtime/pyproject.toml)。检查输出是否有 skipped。

```powershell
$env:RS_M3_STUDY_ROOT = (Get-Location).Path
$env:RS_M3_PYTHON = (Resolve-Path '.\work\scene-c-quickstart\quality_registration\Scripts\python.exe').Path
$agent = '.\work\scene-c-quickstart\agent_runtime\Scripts\python.exe'
& $env:RS_M3_PYTHON -B -X utf8 -m unittest discover -s tests/agent -p 'test_target*.py' -v
& $agent -B -X utf8 -m unittest discover -s tests/agent -p 'test_offline_auto.py' -v
& $env:RS_M3_PYTHON -B -m agent_framework.target_geometry --t1 T1.png --t2 T2.png --target 0 0 256 256 --output-dir out-m3
```

[几何测试 8 项](target-tests.txt) · [编排测试 12 项](auto-tests.txt) · [源码 SHA256](SHA256SUMS.txt)

最后一条是自备双期图片的调用示例，目标框按左上角 x、y、宽、高。分支包含五个锁定的研究适配脚本，未附外部仓库、模型权重、影像、运行环境和部署方登记。稠密工具依赖须按 target_matcher.py 及 week3 下对应脚本准备。完整链路还需要本地 MCP 服务、同域权重和 RS_BUILDING_DATASET_CATALOG 有序双期登记。不要用更改登记或伪造支持罩来让样例通过。

1419 证据包括 [提议](1419-proposal.json)、[几何回执](1419-geometry.redacted.json) 和 [回执校验对照](1419-recheck.json)。几何回执已隐去本机路径，校验对照中原件为 true，十个篡改样例均为 false。发布前仅重跑轻量回归，历史模型实验没有重跑。
