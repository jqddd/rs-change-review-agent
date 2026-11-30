# T11 ChangeOS-r18 建筑定位与损毁分级

本工具采用作者官方 `v0.2` 的完整 TorchScript 模型，检测建筑位置并输出损毁等级。它与建筑新增/拆除的普通变化检测不同；没有接入光学-SAR的 MMBDA/BRIGHT 备用路线。

来源：[官方仓库](https://github.com/Z-Zheng/ChangeOS)、[官方r18任务权重](https://github.com/Z-Zheng/ChangeOS/releases/download/v0.2/changeos_r18.pt)。代码依据固定在提交 `7936b84aceb9c4b89e959690f3da28749b38d10c`。源码树没有 LICENSE 文件，`setup.py` 分类器写 Apache Software License、license字段为空；这里记录原证据，不把未声明的权重许可推定为已授权再分发。本目录独立实现归一化和等价对象投票，保留来源，未复制整个官方模块或在Git中加入权重。

## 文件与运行

- 权重：`RS-Weight/changeos/changeos_r18.pt`，101,533,784字节，SHA256 `bc7154bc630b18a1995a28a5c4778279cb4e0088195ae403cab6285047a85752`。这是本机对官方下载文件的hash；作者Release没有提供digest。
- 独立环境：`mcp_services/changeos/.venv`，Python3.11、Torch2.1.2+cu121、torchvision0.16.2、NumPy1.26.4、scikit-image0.22.0、rasterio1.4.4、MCP1.30.0，版本由 `uv.lock` 固定。
- 离线 `torch.jit.load`，模型25,247,350参数。只接受固定任务文件，hash不符或缺失会报错；不会通过作者 `from_name` 自动联网下载。
- `RS_DEVICE=cpu/cuda/auto`，显式请求不可用CUDA会报错。`RS_WEIGHT_PATH` 可指向同一固定文件的其他绝对路径，不能换成其他骨干、数据集或随机权重。

MCP工具 `rs_changeos_assess_building_damage(analysis_manifest, output_dir)`；只读能力资源 `rs://capabilities/changeos`。两个顶层参数都必须是绝对本机路径，清单内文件允许相对清单目录。

## 清单与输入

默认样例 `RS-Dataset/mcp-smoke/t11/analysis_manifest.json` 是明确标记的合成栅格：

```json
{
  "schema_version": "0.1",
  "task": "building_damage_changeos",
  "event_date": "2023-08-01",
  "before": {
    "path": "before.tif",
    "date": "2023-07-01",
    "band_order": ["R", "G", "B"],
    "unit": "digital_number_0_255",
    "valid_mask": "before_valid.tif"
  },
  "after": {
    "path": "after.tif",
    "date": "2023-08-10",
    "band_order": ["R", "G", "B"],
    "unit": "digital_number_0_255",
    "valid_mask": "after_valid.tif"
  },
  "policy_path": "policy.json"
}
```

两期RGB必须为1024×1024、3通道uint8 GeoTIFF，已经空间对齐，同CRS/仿射变换。每期质量图为同网格单通道0/1，可声明NoData。日期满足 `before < event_date <= after`。不接受浮点0—1影像、普通PNG、自动通道复制或缩放；原官方PNG演示数据需在上游准备好地理参考后再用本接口，不能伪造真实地理坐标。

策略 `policy_path` 指向命名的固定作者策略：定位logit阈值0、8连通、损毁投票权重[8,38,25,11]、本地场景未校准。本服务不允许静默改变作者阈值或权重。模板在 `algorithms/changeos/policy.json`。

模型输入保持0—255，按每期均值[123.675,116.28,103.53]与标准差[58.395,57.12,57.375]归一化。定位为`loc_logit>0`；损毁先argmax，再对建筑8连通分量做权重投票。class0不参与投票；无1—4票时以及并列时按作者argmax规则处理。加速的bincount实现与作者函数12组随机输入逐值一致。

## 输出与有效区

返回公共 `InferenceResult`，每次创建独立run目录：

- `building_mask.tif`：0背景、1建筑、255无效。
- `damage_class.tif`：0背景、1未损、2轻度、3重度、4毁坏、255无效。
- `valid_mask.tif`：0无效、1有效。
- `result.json`：来源、输入hash、权重hash、设备、策略、像素统计与限制。

输出保留输入CRS和仿射变换。联合有效区取两期RGB的NoData及两期QA交集。无效像素在模型前填0，并在连通域、对象投票前排除，防止跨缺测区把对象连起来；CNN感受野仍可能让临近有效像素受到缺测影响。该QA扩展被明确记录，不声称它与无QA官方demo的所有缺测结果完全相同。

建筑像素数不等于建筑栋数，损毁图是类别结果，不是校准概率。没有在线获取、配准、质量检查、切块拼接或目标计数功能。

## 验证与边界

22项专用契约检查已通过；官方权重在CPU和RTX4060上各实际运行两次，且推理期间禁止网络。当前合成样例没有建筑/损毁GT，输出数值不能当IoU、F1或泛化证据。真实灾害事件精度和各损毁级别漏报仍待独立数据验证。

专用检查命令（项目根目录PowerShell）：

```powershell
.\mcp_services\changeos\.venv\Scripts\python.exe -B -m unittest discover -s .\tests\mcp -p test_changeos.py -v
```

合成样例生成：

```powershell
.\mcp_services\changeos\.venv\Scripts\python.exe -B .\scripts\make_changeos_fixture.py
```

运行证据：`reports/mcp-t11-t14-20261129/t11`。统一MCP配置和协议验收由公共整合流程登记，不由模型代码自动修改。
