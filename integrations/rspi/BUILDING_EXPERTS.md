# T01 建筑变化的可选模型与参考信息

沿用现有部署时无需改配置。统一上传入口继续执行宿主批准的模型顺序。下列模型需要逐项部署和授权。参考库只为 Pi 的 `inspect` 提供本地依据，不改变普通调用的模型优先级。

## 模型如何进入候选集

1. 继续按[上传说明](UPLOADS.md#建筑模型怎么启用)提供时相、共同覆盖、网格和来源证据。保留原来的 `scene_review`、原检测服务与权重。
2. 部署方核实外部代码、权重许可和本地解释器，将下面的服务条目加入受信配置的 `mcpServers`，再将相应名称加入 `deployment.building_backends`。上传请求不能提供这些配置。
3. 已核实来源的任务只使用同域、同规格的候选。普通上传保持 `source="user_upload"`，需显式批准跨域估计。多候选时指定 `deployment.building_priority` 或使用已有 Pi 会话。未提供明确选择时继续返回 `planner_required`。
4. 如需停用，移除相应授权并保留原优先级。缺少可选服务、入口摘要不符或权重不符时，该模型在准备阶段被排除。没有合规候选时要求补件。推理异常、质量不达标或校验失败时不发布未核实的掩膜。

| 部署名 | 来源与原生边长 | 部署方提供的文件 |
| --- | --- | --- |
| `schanger` | S2Looking，256 | [SChanger 源码](https://github.com/zhouziyu-cn/SChanger/tree/8ba2784c8570ddd4f1cebc1cfd9bb1bc2ed7acc8) 与 [SChanger-small 权重](https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_s2looking.pth) |
| `fotbcd_hybridsiam` | FOTBCD，256 | [作者的 model.py](https://github.com/abdelpy/FOTBCD-datasets/tree/26daefbaec07b5bdd49ee65a84f4113c1913b108) 与 [FOTBCD 预训练权重](https://drive.google.com/file/d/1xa6P2Dk6Cp3DJZ6wLnF7JTg2lmYS2dOo/view) |

DMINet-GZ 继续使用[原建筑服务](../../examples/scene_c/experts/README.md)及匹配的 `DMINet-GZ/best_ckpt.pt`。它未进入统一上传的模型候选集。

同一来源同时授权 `changer_s2looking` 和 `schanger` 时，足够大的影像继续默认使用 1024 窗口。要使用 256 窗口需明确设置 `products.tile_size`。新接的前两种模型可以使用原网格分窗，每个窗口单独验证输出。只有全部窗口通过复核和统计后才交付整图。

## 部署两种可选模型

用隔离的本机 CPU 环境安装 MCP SDK、Pillow、NumPy、PyTorch、torchvision 和支持 DINOv3 的 timm。可采用 torch 2.6、torchvision 0.21 和 timm 1.0.22。无需在线推理、付费接口或另行获取骨干网络权重。

`SCHANGER_HOME` 下放置 `schanger_small_s2looking.pth`、`upstream/cd/SChanger.py`、`upstream/evaluation/normalization/s2looking.json`。将 `FOTBCD_SOURCE` 指向含原始 `model.py` 的目录，`FOTBCD_WEIGHTS` 指向对应的完整 checkpoint。保留作者文件原始字节。部署端对照[登记权重摘要](../../agent_framework/scene_history.py)和[适配器源码摘要](../../mcp_services/cross_scene/building_expert.py)复核，禁止用其他同名文件代替。

以下函数可在受信部署阶段生成单个服务条目。先独立检查程序来源和解释器，再固定部署摘要。保留虚拟环境解释器的绝对路径。模型、真实部署配置及私有工作目录均置于上传区和 Git 仓库之外。

```python
from hashlib import file_digest
from pathlib import Path

def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def building_service(repo, python, name, env):
    repo = Path(repo).resolve(strict=True)
    python = Path(python).absolute()
    entry = repo / "mcp_services/cross_scene/building_expert.py"
    return {
        "command": str(python), "cwd": str(repo),
        "args": ["-I", "-B", "-X", "utf8", "-X", f"building_expert={name}", str(entry)],
        "command_sha256": digest(python), "entry_sha256": digest(entry),
        "env": {**env, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    }
```

例如 `services["schanger"] = building_service(repo, python, "schanger", {"SCHANGER_HOME": home})`，其中 `services` 指向受信配置中的 `mcpServers`，`home` 是受信目录的绝对路径字符串。只为已部署的模型生成条目。

## 在 Pi 中查看参考信息

按[八域参考库说明](../../examples/scene_c/references/README.md)准备离线数据和解释器。由宿主在需要展示模型依据的 Pi 会话中设置以下部署参数。普通一次性调用会跳过参考计算。不要将本机路径交给对话模型或浏览器。

```python
deployment["building_references"] = {
    "root": str(library), "python": str(encoder_python),
    "python_sha256": digest(encoder_python),
    "fingerprints_sha256": digest(library / "fingerprints.sqlite"),
    "feature_manifest_sha256": digest(library / "features/manifest.json"),
}
```

在单个 256 × 256 的常规任务中，`inspect.model_advice` 可提供按前后顺序核对的文件 SHA-256 命中情况。未登记来源且未唯一命中已核实文件时，按需计算颜色纹理和 DINOv2-S 距离。原始文件和真值标签不会发送到外部。索引、解释器或特征不可用时，相关信息缺省或标为不可用，检测仍遵守原授权。相似度不能证明数据来源、完成几何配准或保证精度。

沿用[附件接入流程](ATTACHMENTS.md)检查 `route → inspect → detect → review → statistics` 以及最终下载校验。模型权重、程序或解释器版本变更后重新核验并更新受信配置。
