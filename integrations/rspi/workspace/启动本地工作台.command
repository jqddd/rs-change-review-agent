#!/bin/zsh
set -e
cd "${0:A:h}"
umask 077
ROOT="$PWD"
NODE_DIR="$(dirname "$(command -v node || true)")"
NODE="$NODE_DIR/node"
if [[ ! -x "$NODE" ]]; then
  echo "找不到本机 Node 24，请检查 $NODE_DIR"
  exit 1
fi
open_args=()
port=8766
if [[ "${1:-}" == "--no-open" ]]; then
  open_args=(--no-open)
  if [[ "${2:-}" == "--temporary-port" ]]; then port=0; fi
fi
echo 'RSPi 本地演示只读入本目录的配置，没有接入云端对话模型。'
echo "项目目录 $ROOT/workbench/project"
echo '选择「Scene C 变化监测工作台」，打开「报告」查看变化监测的混合任务对照。旧项目记录仍在同一位置。'
echo '在项目的新会话输入 /rs-agent status 查看最近报告。输入 /rs-agent list 查看 18 类样例。'
echo '多任务命令使用本地模型，不需登录对话服务。'
if [[ "$port" == 8766 ]]; then
  running_project=$(/usr/bin/env -i HOME="$ROOT/workbench/home" PATH="$NODE_DIR:/usr/bin:/bin" \
    "$NODE" --input-type=module -e '
      try {
        const res=await fetch("http://127.0.0.1:8766/api/projects",{redirect:"error",signal:AbortSignal.timeout(1800)});
        if(res.ok){
          const id=(await res.json()).find(p=>p.rootPath===process.argv[1])?.id;
          if(typeof id==="string" && /^[0-9a-f-]{36}$/.test(id))console.log(id);
        }
      } catch {}
    ' "$ROOT/workbench/project")
  if [[ -n "$running_project" ]]; then
    echo "工作台已在运行，继续使用 http://127.0.0.1:8766/#/projects/$running_project"
    if [[ "$#" == 0 ]]; then /usr/bin/open "http://127.0.0.1:8766/#/projects/$running_project"; fi
    exit 0
  fi
fi
echo '按 Ctrl+C 关闭本地工作台。'
exec /usr/bin/env -i HOME="$ROOT/workbench/home" PI_CODING_AGENT_DIR="$ROOT/workbench/agent" \
  PATH="$NODE_DIR:/usr/bin:/bin:/usr/sbin:/sbin" LANG="en_US.UTF-8" PI_OFFLINE=1 \
  "$NODE" "$ROOT/RSPi/packages/cli/dist/bin.js" web --host 127.0.0.1 --port "$port" "${open_args[@]}"
