#!/bin/zsh
set -eu
umask 077
cd "${0:A:h}"
ROOT="$PWD"
NODE_DIR="$(dirname "$(command -v node || true)")"
case "${1:-}" in
  ""|--sample) mode=sample; echo '实跑公开测试集前 4 对图。小样本仅用于检查流程。' ;;
  --full) mode=full; echo '实跑公开测试集全部 128 对图。请保持窗口开启，直到两组完成且报告已归档。' ;;
  --pool) mode=pool; echo '128 幅共享 256 次复核，按低置信像素数分配。' ;;
  --memory) mode=memory; echo '128 幅共享 256 次复核，用验证集近邻估计复核收益。' ;;
  --area) mode=area; echo '128 幅共享 256 次复核，按初检面积分配。' ;;
  --balanced) mode=balanced; echo '128 幅共享 256 次复核，每幅先保留一次复核。' ;;
  --half) mode=half; echo '128 幅共享 1024 次复核，比较半量与全量复核。' ;;
  --report) mode=report ;;
  --status) mode=status ;;
  *) echo '可选参数为 --sample、--full、--pool、--memory、--area、--balanced、--half、--report、--status' >&2; exit 2 ;;
esac
if [[ ! -x "$NODE_DIR/node" ]]; then
  echo "找不到本机 Node，请检查 $NODE_DIR" >&2
  exit 1
fi
echo '通过 RSPi 离线会话执行。无需登录或调用语言模型。'
exec /usr/bin/env -i HOME="$ROOT/workbench/home" PI_CODING_AGENT_DIR="$ROOT/workbench/agent" \
 PATH="$NODE_DIR:/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" PI_OFFLINE=1 \
 "$NODE_DIR/node" "$ROOT/comparison/launch.mjs" "$mode"
