# 第三周 M3 独立运行指南

适用分支 `archive/week3-m3`，Windows x64、PowerShell、CPython 3.12 和 Git。以下步骤使用 CPU，不需要 CUDA、API 密钥、M5 或 MCP 服务。先用合成图验证安装，再准备[上游源码和权重](weights.md)。已有仓库可直接从本分支根目录开始第 1 步的环境创建。

## 1. 获取分支并创建环境

```powershell
git clone --branch archive/week3-m3 --single-branch https://github.com/jqddd/rs-change-review-agent.git m3-week3
Set-Location m3-week3
```

推荐使用较短的本地路径。在仓库根目录执行以下命令。若没有 Windows 的 `py` 启动器，可将 `py -3.12` 换成指向 Python 3.12 的 `python`。

```powershell
py -3.12 -m venv .venv-m3
$py = (Resolve-Path '.\.venv-m3\Scripts\python.exe').Path
$env:RS_M3_PYTHON = $py
$env:RS_M3_STUDY_ROOT = (Get-Location).Path
& $py -m pip install --only-binary=:all: -r requirements.txt
& $py -m pip check
```

重新打开终端后，回到仓库根目录，重新执行上面设置 `$py` 和两个环境变量的三行即可。第一个变量指定几何子进程的解释器，第二个变量让匹配器在本仓库定位 `week2`、`week3`。无需激活虚拟环境。若使用 uv，可将安装命令替换为 `uv pip install --python $py --only-binary :all: -r requirements.txt`。

[requirements.txt](../../requirements.txt) 固定独立 M3 的主要依赖版本，不包含完整 Agent 环境。请勿把 [Agent 的 Python 3.11 依赖](../../agent_runtime/pyproject.toml) 混入此环境。

## 2. 不下载权重，先验证几何入口

```powershell
& $py -B -X utf8 -m unittest discover -s tests/agent -p 'test_target*.py' -v
if ((Test-Path parent.png) -or (Test-Path tile.png)) { throw '请先保留好已有的同名图片，避免覆盖' }
& $py -B -X utf8 -c "import numpy as np; from PIL import Image; r=np.random.default_rng(42); a=np.kron(r.integers(0,256,(64,64,3),dtype=np.uint8),np.ones((8,8,1),dtype=np.uint8)); Image.fromarray(a).save('parent.png'); Image.fromarray(a[:256,:256]).save('tile.png')"
& $py -B -X utf8 -m agent_framework.target_geometry --t1 tile.png --t2 tile.png --target 0 0 256 256 --output-dir out-m3 | ConvertFrom-Json | Select-Object status,reason
```

预期 8 项测试全部通过，无跳过。示例在当前目录生成 `parent.png` 和 `tile.png` 两张固定种子的彩色方格图。将同一张小图用作两期输入，预期得到 `ready / verified_target_identity`。此例走原位核验，不能证明深度模型已加载。

## 3. 逐个验证真实匹配器

按[权重清单](weights.md)准备上游 Git 仓库、LightGlue 子模块及 5 个权重文件。SuperPoint 有两个读取位置。回到本仓库根目录，保留第 2 步的合成图。在没有旧输出的目录中执行一次以下命令。

```powershell
foreach($method in 'minima','roma','hai'){
 $im=if($method -eq 'hai'){'parent.png'}else{'tile.png'}
 $out="check-$method"
 if (Test-Path $out) { throw "已有输出目录 $out，请先换一个输出目录" }
 New-Item -ItemType Directory -Path $out | Out-Null
 & $py -B -X utf8 -m agent_framework.target_matcher $method $im $im 0 0 256 256 $out
 if ($LASTEXITCODE -ne 0) { throw "$method 进程失败" }
 Get-Content "$out/proposal.json" -Raw -Encoding UTF8 | ConvertFrom-Json | Select-Object tool,status,reason | Format-List
}
```

在 Windows x64、Python 3.12.4 的新虚拟环境中用 uv 安装依赖，复用本地已核对的上游仓库和权重进行 CPU 实测。上述方格图的三个匹配器均返回 `accepted`。HAI 成功时 `reason` 可为空。RoMa 在 Windows 上提示关闭自定义局部相关算子，仍可完成推理。合成图用于排查环境问题，不衡量真实影像精度。

分别检查 `check-minima`、`check-roma`、`check-hai` 下的 `proposal.json`。必须查看 JSON 中的 `status` 和 `reason`，匹配器捕获异常后仍可能以退出码 0 结束。上述命令单独检查各匹配器，最终几何判定由下一步执行。

## 4. 换成自己的双期影像

准备两幅同尺寸、单帧、8 位三通道 RGB PNG 或 JPEG，避免透明通道和 EXIF 旋转。目标框顺序为左上角 x、y、宽、高，坐标从 0 开始。小窗用 256×256，母图用 512×512 或 1024×1024，目标固定为 256×256 且须在图内。

```powershell
& $py -B -X utf8 -m agent_framework.target_geometry --t1 T1.png --t2 T2.png --target 0 0 256 256 --output-dir out-m3
```

例如在 512×512 母图上取中心窗，将参数改为 `--target 128 128 256 256`。查看终端 JSON 中的 `receipt_path`，或打开 `out-m3/m3-*/geometry.json` 对应本次运行的回执。退出码 0 表示 `ready`，退出码 1 时先看 `reason` 和 `attempts`。缺少独立地标也会停止，不能据此断定安装失败。若出现 `frozen adapter differs`，检查脚本内容和换行符。若出现 `ModuleNotFoundError`，检查解释器、上游目录与子模块。

以上步骤用于复现 M3 的调用过程。复现历史实验数值还需要当时的影像、目标框和冻结输入。完整业务流程另见[复验与边界](README.md#四复验与边界)。
