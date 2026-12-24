#!/bin/zsh
set -eu
cd "${0:A:h}"
umask 077
BASE="$PWD"
PY="$BASE/../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python"
NODE="$(command -v node || true)"
if [[ ! -x "$PY" || ! -x "$NODE" ]]; then
  echo '本机演示依赖的 Python 或 Node 路径已改变，请检查本目录内的 README.md。' >&2
  exit 1
fi
if [[ "${1:-}" == "--code" ]]; then
  cd "$BASE/source"
  echo '正在跑 Scene C、路由、指纹和相似度相关的 Python 测试…'
  /usr/bin/env -i HOME="$BASE/node-home" PATH="$PATH" LANG=en_US.UTF-8 PYTHONPATH="$BASE/deps" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    "$PY" -B -s -m unittest tests/agent/test_scene*.py tests/agent/test_fingerprint_lookup.py tests/agent/test_domain_similarity.py
  echo '正在跑 RSPi 报告扩展测试…'
  /usr/bin/env -i HOME="$BASE/node-home" PATH="$PATH" LANG=en_US.UTF-8 PI_OFFLINE=1 \
    SCENE_C_RSPI_CORE_DIR="$BASE/RSPi/packages/core" "$NODE" --test extensions/scene-c/publish-evidence.test.mjs
  echo '代码测试结束。请查看上方通过和跳过的数量。'
  exit 0
fi
if (( $# > 0 )); then
  echo '直接运行测试公开样本。加 --code 只运行代码测试。' >&2
  exit 2
fi
exec "$PY" -B -E -s -u - <<'PY'
import asyncio, json, tempfile
from pathlib import Path
from demo import HERE, run

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def require(flag, message):
    if not flag:
        raise RuntimeError(message)

runs = HERE/"runs"
runs.mkdir(exist_ok=True)
results = {}
for i, mode in enumerate(("quick", "strict"), 1):
    label = "快速检测" if mode == "quick" else "严格检查"
    root = Path(tempfile.mkdtemp(prefix=mode+"-", dir=runs))
    print(f"\n[{i}/2] {label} · LEVIR-CD 公开双图")
    print("本次记录", root)
    asyncio.run(run(root, mode, 7, 0, 256, workbench=True))
    result = read(root/"result.json")
    reply = result["decision"]
    jid = result["job_id"]
    results[mode] = jid
    work = HERE/"workbench/project/outputs/scene-c"/jid/"run"
    tools = [read(path)["tool"] for path in sorted((work/"mcp-calls").glob("*.json"))]
    require(not any("alignment" in t or "registration" in t for t in tools), "不应调用配准服务。")
    detected = "rs_tinycd_detect_buildings" in tools
    if mode == "quick":
        require(detected and reply.get("public_delivery") is True and reply.get("outcome") == "estimate",
                "快速检测未按预期生成估计报告。")
        require((reply["changed_pixels"],reply["valid_pixels"],reply["region_count"]) == (9106,65536,10),
                "公开测试样本的统计结果与基准不一致，请核查输入、模型和回执。")
        pub = read(root/"published.json")
        require(pub["jobId"] == jid and Path(pub["report"]).is_file() and Path(pub["overlay"]).is_file(),
                "本次 RSPi 报告或叠加图缺失。")
    else:
        require(not detected and reply.get("reason") == "strict_measurement_unavailable" and reply.get("public_delivery") is False
                and not (work/"job/customer-delivery").exists() and not (root/"published.json").exists(),
                "严格检查结果与公开样本的预期门控行为不符。")
require(results["quick"] != results["strict"], "两次作业编号重复。")
print("\n两项测试通过。")
print("快速模式", results["quick"][:8], "生成估计报告，变化比例 13.89%，共 10 个连通区域。")
print("严格模式", results["strict"][:8], "本版本不提供严格测量，未生成估计。")
print("打开「启动本地工作台.command」，在「报告」里选择", results["quick"][:8])
print("报告文件", pub["report"])
PY
