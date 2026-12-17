# 八域参考库迁移

从仓库根目录执行。选择全新、仅部署方可写且在上传区之外的目录。保留此 checkout 中两份特征源码。生产配置需信任本地源码和解释器。参考集每域十对，缺少作者训练集与本次样本的完整地理隔离证据。inventory.csv 只收录已核原件的 393 条有序文件摘要，不能作为客户身份、时相或几何证明。没有原始图片、标签、API 密钥或模型权重。

先在统计环境安装 numpy、Pillow、OpenCV、scikit-image。在主环境准备 numpy、Pillow、torch、transformers、safetensors，以及 [DINOv2-S 固定版本](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) 的 config.json 和 model.safetensors，运行时校验官方摘要。以下 PowerShell 示例请替换前三项路径。

```powershell
$dest = 'D:/scene-references'
$stats = 'D:/stats-env/Scripts/python.exe'
$model = 'D:/models/dinov2-small'
@'
from pathlib import Path
import json, hashlib, shutil, sys
src = Path("examples/scene_c/references").resolve()
dest, stats_python, model = (Path(v).resolve() for v in sys.argv[1:])
lib = dest / "features"
manifest = json.loads((src / "manifest.template.json").read_bytes())
for spec in manifest["sources"].values():
    path = src / spec["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(path)
    spec["path"] = str(path)
manifest.update(stats_python=str(stats_python), weights=str(model / "model.safetensors"),
                model_config=str(model / "config.json"))
lib.mkdir(parents=True, exist_ok=False)
for name, digest in manifest["files"].items():
    if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    shutil.copyfile(src / name, lib / name)
output = lib / "manifest.json"
output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(hashlib.sha256(output.read_bytes()).hexdigest())
'@ | python -B -X utf8 - $dest $stats $model
if ($LASTEXITCODE -ne 0) { throw 'Feature initialization failed' }
python -B -X utf8 -m scripts.build_fingerprints examples/scene_c/references/inventory.csv "$dest/fingerprints.sqlite"
python -B -X utf8 -m agent_framework.domain_similarity --root "$dest/features" --before T1.png --after T2.png
```

保留首步输出的清单 SHA-256。用本机两张原生 256×256 RGB 图片检查 stats 和 dino 各有八条记录。网页 references.root 指向 $dest，references.python 指向主环境。机器或 checkout 变动后重新生成绑定。scripts.build_domain_features 用于有冻结原始清单的重建环境，迁移预计算库无需原始清单。
