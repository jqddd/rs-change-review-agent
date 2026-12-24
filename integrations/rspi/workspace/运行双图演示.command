#!/bin/zsh
set -e
cd "${0:A:h}"
umask 077
echo "使用本机 LEVIR-CD 公开测试图和 TinyCD 权重。快速模式只给出带限制的估计。"
exec "../../Change-Agent-Mac/work/mac-arm64/envs/scene_review/bin/python" -B -s -E -u ./demo.py --workbench "$@"
