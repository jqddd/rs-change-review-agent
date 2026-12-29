# Apple 芯片 Mac 部署补充

本页适用于 ARM64、CPython 3.11 和 CPU 推理。沿用[部署文档](DEPLOYMENT.md)的 RSPi 构建、固定算法源码、22 份权重及策略审核要求。准备一个新的本地根目录，将框架、只读算法源码、已逐一核验的权重分别放入其 `RSPi`、`source`、`weights` 子目录。以下命令从根目录开始。在私有目录以外保管凭据，不要把它们写进脚本或提交到仓库。

## 1. 创建独立解释器

在终端确认 `uv`、`python3.11`、Node 和 pnpm 已可用。框架依赖仍依照锁文件安装。

```bash
set -eu
umask 077
root="$(pwd -P)"
router="$root/RSPi/mcp/scene-router"
export SCENE_SOURCE_ROOT="$root/source"
test "$(git -C "$SCENE_SOURCE_ROOT" rev-parse HEAD)" = 06ef4b05eec1023a373424852a7c8086d009af0c
python3.11 -I -c 'import platform, sys
assert sys.version_info[:2] == (3, 11) and platform.machine() == "arm64"'
mkdir -p "$root/private" "$root/work" "$root/project" "$root/agent/extensions" "$root/envs"
uv venv --python python3.11 "$root/host"
py="$root/host/bin/python"
uv pip install --python "$py" -r "$router/requirements.txt"
uv pip check --python "$py"
"$py" -IB "$router/macos_locks.py" --source "$SCENE_SOURCE_ROOT" --out "$root/mac-locks"
for req in "$root"/mac-locks/*.txt
do
  name="$(basename "$req" .txt)"
  dst="$root/envs/$name"
  uv venv --python python3.11 "$dst"
  uv pip install --no-config --index-url https://pypi.org/simple --require-hashes --python "$dst/bin/python" -r "$req"
done
```

脚本从 19 个服务的原始 `uv.lock` 冻结导出，目标目录必须尚未创建。CUDA 和 Windows/Linux CPU 专用的 PyTorch 构建不能安装到 macOS ARM64。脚本仅为四个已登记的构建选择 PyPI 同版本的原生轮子，核对对应 ARM64 文件哈希，保留其他依赖的锁定版本、环境标记及摘要。未登记的 PyTorch 构建需要重新核对。可在 PyPI 的 [torch 2.1.2](https://pypi.org/project/torch/2.1.2/#files)、[torchvision 0.16.2](https://pypi.org/project/torchvision/0.16.2/#files)、[torch 2.6.0](https://pypi.org/project/torch/2.6.0/#files) 和 [torchvision 0.21.0](https://pypi.org/project/torchvision/0.21.0/#files) 查看发布文件。若缺少依赖缓存，安装步骤需要网络。

## 2. 核对原生库和映射

逐个执行 `uv pip check --python "$root/envs/服务目录/bin/python"`。PyPI 的 torch 2.1.2 CPython 3.11 ARM64 包可能在内部 WHEEL 标签中写有 x86_64，导致 uv 提示平台不一致。保留告警，先核对下载哈希和解释器架构，再检查实际扩展、CPU 运算和对应服务推理。不要改动 WHEEL 文件。遇到其他依赖问题、非原生扩展或运行失败时暂停使用相应服务。

```bash
for req in "$root"/mac-locks/*.txt
do
  if grep -q '^torch==' "$req"
  then
    exe="$root/envs/$(basename "$req" .txt)/bin/python"
    "$exe" -IB -c 'import platform, subprocess, torch
info = subprocess.check_output(["/usr/bin/file", "-b", torch._C.__file__], text=True)
assert platform.machine() == "arm64" and "arm64" in info
assert torch.arange(5).sum().item() == 10
print(torch.__version__, info.strip())'
  fi
done
```

以下命令只在新目录生成私有模板，不批准任何研究策略。按[服务说明](SERVICES.md)核对本次使用的策略。保留 `standardBuilding: false`，不要添加 `new_flood`、`sar_flood` 或 T13。

```bash
"$py" -IB - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
router = root / "RSPi/mcp/scene-router"
def load(file):
    return json.loads(file.read_bytes())

def save(name, value):
    with (root / "private" / name).open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)

host = load(router / "host.example.json")
settings = load(router / "settings.example.json")
names = load(root / "mac-locks/interpreters.json")
py = str(root / "host/bin/python")
paths = {k: py if name == "host" else str(root / "envs" / name / "bin/python")
         for k, name in names.items()}
assert len(paths) == 25 and all(Path(p).is_file() for p in paths.values())
settings.pop("cloudcompare", None)
settings.update(source=str(root / "source"), checkpoint_root=str(root / "weights"),
                work_root=str(root / "work"), python=py, python_by_service=paths,
                detector=paths["changeformer_dsifn"])
host.update(source=settings["source"], router=str(router), project=str(root / "project"),
            python=py, deployment=str(root / "private/deployment.json"), standardBuilding=False)
save("settings.json", settings)
save("host.json", host)
PY
```

M3C2 另需本机原生 CloudCompare、匹配插件及该机器的核验记录。只有经部署方实际验证并批准后，才在私有 settings.json 同时填入 `cloudcompare` 可执行文件与 `m3c2_mac_verification` 记录的绝对路径。固定运行时将检查平台、原生测试状态、可执行文件和插件的 SHA-256。仅有应用目录或缺记录时不要宣称 M3C2 可用。Mac 验证不能替代交付目标 Windows 2.13.2 x64 及插件的复验。

## 3. 回归、注册和新会话

```bash
cd "$router"
export SCENE_SOURCE_ROOT="$root/source"
"$py" -I -B -X utf8 deployment.py --settings "$root/private/settings.json" --out "$root/private"
"$py" -B -X utf8 -m unittest discover -s tests -v
node --test tests/*.test.mjs
export PI_CODING_AGENT_DIR="$root/agent"
export RSPI_SCENE_HOST="$root/private/host.json"
cp "$router/web.mjs" "$PI_CODING_AGENT_DIR/extensions/scene-router.ts"
cd "$root/RSPi"
pnpm rspi --list-models
pnpm rspi web --host 127.0.0.1 --no-open
```

先为独立的 Agent 目录配置获准的语言模型，确认模型列表能找到它。在 Web 中登记 `project` 目录并新建对话。只加载上述统一扩展。内部服务由宿主按附件动态注册，请勿把 services.json 挂到 Pi 静态配置。用真实影像核对授权、回执、下载文件及有效区。外部语言模型超时或提前结束时以实际业务回执为准，不能根据简短答复推断推理成功。
