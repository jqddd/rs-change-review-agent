# 第三周 M3 配准源码与权重清单

对应本分支实验提交 `83e0cb3`。只跑[轻量测试](README.md#四复验与边界)可跳过权重下载。用自备双期影像运行 M3 时，[几何入口](../../agent_framework/target_geometry.py)按条件调用匹配器。小窗路径可能调用 MINIMA 和 RoMa，母图路径可能调用 HAI 和 MINIMA。要覆盖两条路径，请备齐下表。

## 1. 源码

从本仓库根目录执行 `$env:RS_M3_STUDY_ROOT = (Get-Location).Path`（PowerShell）。下表路径均相对于这个目录。先用 Git 克隆，再在对应目录执行 `git checkout --detach <提交号>`。保留上游的 Git 元数据和干净工作区，直接解压 ZIP 无法通过版本核验。

| 上游源码与固定版本 | 本地目录 |
|---|---|
| [RoMa](https://github.com/Parskatt/RoMa/tree/77f8d68803526dcddfd9b7a46bc76125bdc25f15) · `77f8d68803526dcddfd9b7a46bc76125bdc25f15` | `week2/交付复验/匿名图像对应/RoMa` |
| [MINIMA](https://github.com/LSXI7/MINIMA/tree/796e7721174f9f829b79b3702bf8c2ae9a3d447a) · `796e7721174f9f829b79b3702bf8c2ae9a3d447a` | `week3/多数据集配准评测/稠密匹配/upstream/minima` |
| [LightGlue](https://github.com/cvg/LightGlue/tree/edb2b838efb2ecfe3f88097c5fad9887d95aedad) · `edb2b838efb2ecfe3f88097c5fad9887d95aedad` | 在上述 MINIMA 目录执行 `git submodule update --init third_party/LightGlue` |
| [HAI-SFM](https://github.com/tudipffmgt/HAI-SFM/tree/657ef40d571f4ad607de0b0a8688f0cd9b39f7bb) · `657ef40d571f4ad607de0b0a8688f0cd9b39f7bb` | `week3/近期配准实测/HAI/upstream-hai` |
| [SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork/tree/ddcf11f42e7e0732a0c4607648f9448ea8d73590) · `ddcf11f42e7e0732a0c4607648f9448ea8d73590` | `week3/近期配准实测/HAI/upstream-superglue` |

## 2. 权重下载与放置

点击文件名获取上游权重，保留原文件名。SuperGlue 仓库已包含最后两项，可直接用克隆所得文件。**SuperPoint 还要复制一份到 MINIMA 的缓存目录**，两份哈希相同。

| 文件 | 用途 | 存放目录 |
|---|---|---|
| [roma_outdoor.pth](https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth) | RoMa 室外模型 | `week3/近期配准实测/RoMa/upstream/` |
| [dinov2_vitl14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) | RoMa 特征提取 | `week3/近期配准实测/RoMa/upstream/` |
| [minima_lightglue.pth](https://github.com/LSXI7/storage/releases/download/MINIMA/minima_lightglue.pth) | MINIMA 的 LightGlue 匹配器 | `week3/多数据集配准评测/稠密匹配/upstream/` |
| [superpoint_v1.pth](https://raw.githubusercontent.com/magicleap/SuperGluePretrainedNetwork/ddcf11f42e7e0732a0c4607648f9448ea8d73590/models/weights/superpoint_v1.pth) | HAI 和 MINIMA 的特征点 | `week3/近期配准实测/HAI/upstream-superglue/models/weights/` 和 `week3/多数据集配准评测/稠密匹配/upstream/torch_hub/checkpoints/` |
| [superglue_outdoor.pth](https://raw.githubusercontent.com/magicleap/SuperGluePretrainedNetwork/ddcf11f42e7e0732a0c4607648f9448ea8d73590/models/weights/superglue_outdoor.pth) | HAI 室外匹配 | `week3/近期配准实测/HAI/upstream-superglue/models/weights/` |

## 3. 校验与运行

在 PowerShell 中用 `Get-FileHash -Algorithm SHA256 -LiteralPath '文件路径'` 对照以下值，忽略大小写。若不一致，先核对版本、下载是否完整及是否误存为网页。保留代码中的哈希检查。

```text
c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba  roma_outdoor.pth
d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428  dinov2_vitl14_pretrain.pth
bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126  minima_lightglue.pth
52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e  superpoint_v1.pth
2f5f5e9bb3febf07b69df633c4c3ff7a17f8af26a023aae2b9303d22339195bd  superglue_outdoor.pth
```

回到[复验说明](README.md#四复验与边界)配置 Python 环境和输入影像。稠密匹配还需要 PyTorch 和上游依赖，具体加载路径见 [target_matcher.py](../../agent_framework/target_matcher.py)。该清单仅覆盖 M3 配准，完整 Agent 链路另需服务、数据登记和检测权重。第三方源码和权重请按各上游许可使用，保留在本地。
