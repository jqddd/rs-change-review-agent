# Scene C 参考库迁移

v1 保留原 393 条已核指纹和八域 80 对向量。v2 追加 1,715 条 ValaisCD 原始 TIFF 有序指纹与 10 对向量，共 2,108 条、九域 90 对。新增成绩只供 inspect 查询。原路由注册表、固定历史成绩、M3 和候选授权保持原样。[验收报告](../../../docs/scene-c-reports/reference-v2.md)列出了来源、评测边界、实测成绩及缺项。

## 补充 111 对训练影像指纹

先按下节部署 v2，再向同一部署目录的 fingerprints.sqlite 导入以下增量。已有 v2 部署可直接执行。该文件独立于签封的 v2 模板，重新部署时需再次导入。

```sh
"$STATS_PY" -B -m scripts.build_fingerprints examples/scene_c/references/inventory.train-111.csv "$DEST/fingerprints.sqlite"
```

增量 CSV 的 SHA-256 为 `c1e09751015996784318758d4f11340034eaf941ec89910c284adffcd0b8a87d`。在原 2,108 条上重复导入两次，实测共 2,219 条，全部正序唯一命中、反序无命中。九域参考向量仍为 90 对。

数据来自作者训练集原文件，含 LEVIR-CD+ 63 对、S2Looking 10 对（均为 1024×1024）、BANDON 38 对（2048×2048）。已按清单核对双图及标签文件摘要、解码尺寸和标签取值。排除三组已知重叠的 LEVIR-CD+ 母景。部分历史索引将其中 8 对归为未核验 LEVIR-CD，混用时按多来源冲突处理。指纹匹配依赖上传文件字节及顺序，裁窗或重编码需另行核验。原图命中只提供来源提示，陌生输入的 256×256 限制仍适用。

## 使用已打包的 v2

从仓库根目录运行。无需下载遥感数据或找回旧 80 对原图。使用 Python 3.11。统计环境需 NumPy、Pillow、OpenCV 和 scikit-image。DINO 环境需 NumPy、Pillow、torch、transformers 和 safetensors。两个环境都从当前仓库读取已固定的特征源码。请将 [DINOv2-S 官方固定版本](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) 的 config.json 和 model.safetensors 放在同一目录。部署命令会逐个核验。

下面用环境变量指向部署方管理的本地资源。DINO_PY 和 STATS_PY 是两个解释器文件，DINO_DIR 是模型目录，DEST 是尚不存在的部署目录。请将 DEST 放在上传区之外，限制为仅部署方可写。模板摘要来自受信任的发行记录。不要用待核文件现场计算出的值代替它。

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
V2_SHA=e17adbdc9dd3c0b1245f7bba4f401d75b34b4fefdd72ba914e38d6c52362a023
"$DINO_PY" -B -m scripts.scene_reference_release deploy \
  --template examples/scene_c/references/v2/manifest.template.json \
  --template-sha256 "$V2_SHA" --root "$DEST" \
  --model "$DINO_DIR" --stats-python "$STATS_PY"
```

输出应含 `imported_rows=2108` 和 `feature_pairs=90`。将输出的 **本地** feature_manifest_sha256、DEST 和 DINO_PY 分别填入 [web.json 的 references](../../../docs/scene-c-model-advice.md)。保留已批准的筛查模板和作业摘要，重算 web.json 的 SHA-256，重启 MCP 服务并使用新会话。可先用两张原生 256×256 RGB PNG 检查两路是否各返回九域。

```sh
"$DINO_PY" -B -m agent_framework.domain_similarity --root "$DEST/features" \
  --manifest-sha256 "$LOCAL_MANIFEST_SHA" --before "$T1" --after "$T2"
```

回退时将 references 恢复为原目录、原解释器和原本地摘要，重新核对整个网页配置并重启。若需从头部署 v1，同一 deploy 命令可传入 `examples/scene_c/references/manifest.template.json`、摘要 `d38e756e0edf1695d75b529913df097675e1eebf5f041a5747439cd46c3ae379` 和另一个新目录。不要将 v2 的 SQLite 直接留给 v1。

## 从原始验证包重建

只在需要复算时执行。所有中间文件和输入均留在仓库、网页项目和上传区之外。工作目录 WORK 和发行输出目录 OUT 必须是新目录。使用[固定版本 ValaisCD](https://huggingface.co/datasets/EPFL-ECEO/ValaisCD/tree/dbf58176968d17c964cfda960a314b243f73ca8b) 的完整 val.zip。原始 TIFF 核验后仅在本地无损转为 PNG 供服务读取。每一套模型都使用自己的部署环境、上游代码和已批准的 checkpoint。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RS_NUM_THREADS=1
"$STATS_PY" -B -m scripts.scene_valais --work "$WORK" prepare "$VAL_ZIP"
"$STATS_PY" -B -m scripts.scene_reference_release encode stats --work "$WORK"
"$DINO_PY" -B -m scripts.scene_reference_release encode dino --work "$WORK" --model "$DINO_DIR"
"$TINYCD_PY" -B -m scripts.scene_valais --work "$WORK" measure tinycd "$LEVIR_WEIGHT"
"$WHU_PY" -B -m scripts.scene_valais --work "$WORK" measure tinycd_whu "$WHU_WEIGHT"
"$MCI_PY" -B -m scripts.scene_valais --work "$WORK" measure mci "$MCI_WEIGHT"
"$STATS_PY" -B -m scripts.scene_reference_release build --work "$WORK" --output "$OUT"
```

prepare 检查 ZIP 的长度和 SHA-256，再按同一编号匹配 2017、2023 和 labels，逐项检查 CRC、布局和标签。它只读取规定的 TIFF，忽略 pickle。audit.json 和 pairs.json 仅用于本地核对。追加时冻结父模板、旧清单、特征代码和旧矩阵。版本 2 清单列出每域数量和有序增量摘要。每种方法分别核对矩阵结构与前 80 行，再生成脱敏模板。若缺某套模型，可跳过相应 measure，生成的本地模板不含该套新成绩，摘要也会变化。已有权重却核验失败时先定位原因。不能把别的权重成绩复制过来。

独立评测在定版后执行。用完整 test.zip 和已冻结的打包模板跑下面两条命令。EVAL 是单独的本地审计目录。评测程序只读取参考库，不将测试数据写入 WORK 或发布目录。

```sh
"$STATS_PY" -B -m scripts.scene_reference_audit stats --work "$WORK" --test "$TEST_ZIP" \
  --template-sha256 "$V2_SHA" --output "$EVAL/stats.json"
"$DINO_PY" -B -m scripts.scene_reference_audit dino --work "$WORK" --test "$TEST_ZIP" \
  --template-sha256 "$V2_SHA" --model "$DINO_DIR" --output "$EVAL/dino.json"
```

可在同一冻结版本上单独重放检测器。按上面 measure 所用的环境、模型名和权重设置 DETECTOR_PY、BACKEND 和 CHECKPOINT，各运行一次。先排除历史测试对，再保留前 32 对用于检索和网页检查，其余样本只用于独立评测。这条命令使用原始检测器，未经过 M3，不能把离线输出作为网页交付。

```sh
"$DETECTOR_PY" -B -m scripts.scene_reference_audit "$BACKEND" --work "$WORK" --test "$TEST_ZIP" \
  --template-sha256 "$V2_SHA" --checkpoint "$CHECKPOINT" --output "$EVAL/$BACKEND.json"
```

## 只更新指纹

部署脚本会将原表与增量按顺序导入同一个全新 SQLite。手动复核时可以单独运行以下命令，使用空的审计目录，不改动在线数据库。

```sh
"$STATS_PY" -B -m scripts.build_fingerprints examples/scene_c/references/inventory.csv "$EVAL/fingerprints.sqlite"
"$STATS_PY" -B -m scripts.build_fingerprints examples/scene_c/references/v2/inventory.delta.csv "$EVAL/fingerprints.sqlite"
```

重复导入按 T1、T2、数据集、台账来源四列去重。脚本报告读取行数，实际数据库行数请用 COUNT(*) 核对。同来源只会从“未核”提升为“是”，纠正误标应从修正后的清单重建。同对不同域保留原来源并返回 ambiguous。增量仅登记原始 TIFF，重新编码的 PNG 应走相似度分支。已核只说明文件与标签核对过，不能证明客户身份、时相或几何，也不能代替来源登记。

## v1 旧版 PowerShell 步骤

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
