"""Set, check or remove only this Agent's Windows credential; never print the Key."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.credentials import read_saved_key, save_key, delete_saved_key, prompt_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--set", action="store_true", help="Hidden input; save or replace the Windows credential")
    options.add_argument("--status", action="store_true", help="Show availability, never the secret")
    options.add_argument("--delete", action="store_true", help="Delete only the Agent's saved credential")
    args = parser.parse_args()
    if args.set:
        save_key(prompt_key())
        print("已保存，后续 Agent 和选路测试会自动读取。")
    elif args.delete:
        print("已删除。" if delete_saved_key() else "本机尚未保存该凭据。")
    else:
        print("本机凭据：" + ("已保存" if read_saved_key() else "未保存"))
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        print("当前进程另有 DEEPSEEK_API_KEY，运行时优先使用它；本命令不更改环境变量。")


if __name__ == "__main__":
    main()
