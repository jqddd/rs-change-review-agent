#!/bin/zsh
set -e
cd "${0:A:h}"
echo "当前工作台只提供原网格估计，要求严格测量时应停止，不能将该结果解释为零变化。"
exec "./运行双图演示.command" --mode strict
