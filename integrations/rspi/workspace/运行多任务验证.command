#!/bin/zsh
set -eu
umask 077
cd "${0:A:h}"
ROOT="$PWD"
NODE_DIR="$(dirname "$(command -v node || true)")"
case "${1:-}" in
  ""|--status|--report) mode=status ;;
  --m3)
    /usr/bin/env -i HOME="$ROOT/workbench/home" PATH="/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" \
      "$ROOT/../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python" -I -B -S "$ROOT/cross_scene/audit_no_m3.py" --available
    cat "$ROOT/cross_scene/M3移除核验.md"
    exit 0 ;;
  --progress)
    exec /usr/bin/env -i HOME="$ROOT/workbench/home" PATH="/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" \
      "$ROOT/../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python" -I -B -S "$ROOT/cross_scene/experiment_status.py" ;;
  --sample100)
    echo "仅复算已有工作台的前 100 条。完整表格见 $ROOT/cross_scene/deepseek/sample100/小样本实测.md"
    echo "逐图核验见 $ROOT/cross_scene/小样本逐图核验.html"
    exec /usr/bin/env -i HOME="$ROOT/workbench/home" PATH="/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" \
      "$ROOT/../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python" -I -B -S "$ROOT/cross_scene/desktop_recount.py" --sample100 ;;
  --recount)
    exec /usr/bin/env -i HOME="$ROOT/workbench/home" PATH="/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" \
     "$ROOT/../../Change-Agent-Mac/work/mac-arm64/envs/prithvi_burn/bin/python" -I -B "$ROOT/cross_scene/desktop_recount.py" ;;
  --list) mode=list ;;
  --check) mode=check ;;
  --primary) mode=primary ;;
  --all) mode=all ;;
  --sample) mode=sample ;;
  --control) mode=control ;;
  --sensors) mode=sensors ;;
  --sensorcheck) mode=sensorcheck ;;
  --nextprobe|--nextcontrol|--nextbase|--nextagent|--nextmix)
    if [[ ! -f cross_scene/confirmation/locked.json ]]; then
      echo '独立复验尚未登记。' >&2
      exit 2
    fi
    mode="${1#--}" ;;
  --guideonly|--memoryonly|--joinedbase|--joinedrule)
    if [[ ! -f cross_scene/paired/lock.json ]]; then
      echo '同序对照未登记。' >&2
      exit 2
    fi
    mode="${1#--}" ;;
  --generic)
    if [[ ! -f cross_scene/release/mixed.json ]]; then
      echo '通用问题对照使用已经归档的混排报告，请待其完成。' >&2
      exit 2
    fi
    mode=generic ;;
  --mixed)
    if [[ ! -f cross_scene/release/control.json ]]; then
      echo '对照尚未归档。请在固定对照通过核验后再运行混排比较。' >&2
      exit 2
    fi
    mode=mixed ;;
  --ask)
    if (( $# < 3 )); then echo '用法为 --ask 样本编号 "中文需求"。可通过 --list 查看编号。' >&2; exit 2; fi
    shift; mode="ask $*" ;;
  *) echo '可用 --status、--progress、--m3、--recount、--list、--ask、--sample100、--sample、--check、--primary、--all、--control、--mixed、--generic、--sensors、--sensorcheck、--nextprobe、--nextcontrol、--nextbase、--nextagent、--nextmix、--guideonly、--memoryonly、--joinedbase 或 --joinedrule' >&2; exit 2 ;;
esac
if [[ ! -x "$NODE_DIR/node" ]]; then
  echo "找不到本机 Node，请检查 $NODE_DIR" >&2
  exit 1
fi
echo '调用本机 RSPi 离线工作台。通用聊天模型未登录是预期状态，遥感命令可直接离线使用。'
exec /usr/bin/env -i HOME="$ROOT/workbench/home" PI_CODING_AGENT_DIR="$ROOT/workbench/agent" \
 PATH="$NODE_DIR:/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" PI_OFFLINE=1 \
 "$NODE_DIR/node" "$ROOT/cross_scene/invoke.mjs" "$mode"
