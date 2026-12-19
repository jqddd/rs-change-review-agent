"""Install an isolated macOS arm64 client and run local smoke tests. No stored credentials."""
from __future__ import annotations
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
WORK=ROOT/"work"/"mac-arm64"
ENV=WORK/"envs"
CONFIG=WORK/"services.json"
M3=ROOT/"work"/"m3-loretta-20261218"
REG=json.loads((ROOT/"configs/agent/services.json").read_bytes())["services"]
BASE=("tinycd","tinycd_whu","scene_review","domain_review")
EXT=("snunet","mci_road","changer_s2looking","changeformer_dsifn","changeformer_levir","ddpm_cd","bit",
     "forest_change","dynamicworld_transition","burn_change","sar_flood","sar_change","hyperspectral_cva",
     "fc_siam_diff","anychange","changeos","mambascd_second","sccd_monitor","cold_monitor",
     "bbunet","multidomain","prithvi_burn")
EXTRA=("agent_runtime","loretta")
UV=shutil.which("uv")
def require(ok,reason):
    if not ok:raise SystemExit(reason)

def runtime(s):
    return REG[s].get("runtime_service",s)

def packages(name):
    if name=="loretta":
        return ["torch==2.6.0","torchvision==0.21.0","numpy==2.2.6","pillow==11.3.0",
                "opencv-python-headless==4.12.0.88","einops==0.8.1","huggingface-hub==0.36.0","PyYAML>=6.0.2,<7"]
    d=ROOT/"agent_runtime" if name=="agent_runtime" else ROOT/"mcp_services"/name
    deps=tomllib.loads((d/"pyproject.toml").read_text("utf-8-sig"))["project"]["dependencies"]
    return [v.replace("+cu121","").replace("+cu124","").replace("+cpu","")
            for v in deps if not v.lower().startswith("pywin32")]

def executable(folder):
    return folder/("Scripts/python.exe" if os.name=="nt" else "bin/python")

def spec(name,interpreter):
    # The standard MCP bridge already supports an explicit local interpreter.
    # No hard-coded Windows drive, access tokens or installation commands are inherited.
    cfg=dict(command=str(interpreter),args=["-B","-u",str(ROOT/"mcp_services"/name/"server.py")],
             cwd=str(ROOT),result_contract="rs_inference",env=dict(RS_DEVICE="cpu",RS_NUM_THREADS="4",PYTHONIOENCODING="utf-8",
             PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",RS_WEIGHTS_ROOT=str(ROOT/"RS-Weight")))
    if "expected_tools" in REG[name]:cfg["expected_tools"]=REG[name]["expected_tools"]
    return cfg

def setup(items):
    require(platform.system()=="Darwin" and platform.machine()=="arm64","请在 Apple 芯片的 Mac 原生终端运行安装命令。")
    require(sys.version_info[:2]==(3,11) and UV,"请用 uv run --no-project --python 3.11 scripts/mac_port/mac.py setup")
    want=list(BASE)
    with_matcher="loretta" in items
    for arg in items:
        if arg=="loretta":continue
        require(arg in EXT or arg in BASE,"额外服务可选 "+", ".join(EXT))
        if arg not in want:want.append(arg)
    if CONFIG.exists():
        for k in json.loads(CONFIG.read_bytes())["mcpServers"]:
            if k not in want and k in EXT:want.append(k)
    WORK.mkdir(parents=True,exist_ok=True)
    ENV.mkdir(exist_ok=True)
    if with_matcher:
        perform(Path(sys.executable),[HERE/"assets.py","fetch","core","loretta"])
    else:
        perform(Path(sys.executable),[HERE/"assets.py","fetch","core"])
    needed=EXTRA if with_matcher else ("agent_runtime",)
    names=list(dict.fromkeys([*needed,*map(runtime,want)]))
    for n in names:
        folder=ENV/n
        python=executable(folder)
        if not python.exists():
            require(not folder.exists(),"请检查已有的不完整目录 "+str(folder))
            subprocess.run([UV,"venv","--python",sys.executable,str(folder)],check=True,cwd=WORK)
        require((folder/"pyvenv.cfg").is_file(),"环境异常 "+str(folder))
        manifest=HERE/"locks"/(n+".txt")
        req=["-r",str(manifest)] if manifest.exists() else packages(n)
        print("配置",n,flush=True)
        safe="torch,torchvision,numpy,opencv-python-headless,rasterio,scipy,scikit-image,pydantic-core,cryptography,pillow,h5py,pyxccd"
        subprocess.run([UV,"pip","install","--no-config","--only-binary",safe,"--python",str(python),*req],cwd=WORK,check=True)
    services={s:spec(s,executable(ENV/runtime(s))) for s in want}
    CONFIG.write_text(json.dumps(dict(mcpServers=services),ensure_ascii=False,indent=2),encoding="utf8")
    print("完成依赖安装，开始离线检查。",flush=True)
    check(with_matcher)

def perform(py,params):
    require(py.is_file(),"当前环境还没准备好，请先运行 setup。")
    cmd=[str(py),"-B","-X","utf8",*map(str,params)]
    subprocess.run(cmd,cwd=ROOT,check=True)

def weights(items):
    # No server or agent can invoke this local CLI as an MCP tool.
    require(items,"请指定所需权重，例如 mac.py weights snunet")
    perform(Path(sys.executable),[HERE/"assets.py","fetch",*items])
    sn=ROOT/"algorithms/snunet"
    dest=ROOT/"RS-Weight"
    converters={
        "snunet":("tinycd",sn/"checkpoints/snunet_levir_c16.pth",
            [sn/"convert_opencd_checkpoint.py","--source",sn/"checkpoints/snunet_c16_256x256_40k_levircd.pth",
             "--output",sn/"checkpoints/snunet_levir_c16.pth"]),
        "bbunet":("bbunet",dest/"bbunet/bbunet_r18_state_dict.pt",
            [ROOT/"scripts/prepare_bbunet_checkpoint.py"]),
        "floodvit":("multidomain",dest/"floodvit/floodvit_state_dict.pt",
            [ROOT/"scripts/prepare_floodvit_checkpoint.py"]),
    }
    for name,(env,target,args) in converters.items():
        if name not in items and not (name=="floodvit" and "multidomain" in items):continue
        if target.exists():
            print("已有部署文件，保留原件。请用对应 MCP 工具复核",target)
        else:
            perform(executable(ENV/env),args)
    if "changer_s2looking" in items:
        print("Changer 的原始文件使用旧序列化格式。请核对来源，再按 GITHUB_MAC.md 单独运行转换。")

def check(with_matcher=False):
    perform(executable(ENV/"agent_runtime"),[HERE/"check_mcp.py",CONFIG])
    if with_matcher:
        pair=ROOT/"Multi_change"/"demo_images"
        perform(executable(ENV/"loretta"),[HERE/"review_pair.py","--match-only","--threads","4",
                                         "--before",pair/"A.png","--after",pair/"B.png"])
        print("LoRetta CPU 双向匹配已完成。运行选择器还需要个人训练的 CARGO 参数。")
    print("基础 MCP 检查已通过。")

def main():
    if len(sys.argv)<2:raise SystemExit("用法 mac.py setup [loretta] | weights | check [loretta] | list | demo | replay | agent | verify | inventory")
    op,*args=sys.argv[1:]
    if op=="setup":return setup(args)
    if op=="weights":return weights(args)
    if op=="check":return check("loretta" in args)
    if op=="verify":
        report=ROOT/"reports/m3-loretta-20261218/verify_offline.py"
        require(report.is_file(),"缺少个人实验报告。仅从 GitHub 安装时请使用 check。")
        return perform(Path(sys.executable),[report])
    if op=="demo":
        if "--match-only" not in args:
            require((M3/"sealed.json").is_file(),"请先恢复个人选择器，或执行 check loretta 只核验匹配。")
        if not any(v=="--before" or v.startswith("--before=") for v in args):
            require((M3/"portable_examples/examples.json").is_file(),"示例未迁移。执行 check loretta 可使用仓库内的图像。")
        return perform(executable(ENV/"loretta"),[HERE/"review_pair.py",*args])
    if op=="replay":
        require((M3/"detector/index.json").is_file() and (ROOT/"reports/m3-loretta-20261218/SHA256SUMS").is_file(),
                "缺少个人实验特征与评分记录。只从 GitHub 安装可以运行 check。")
        return perform(executable(ENV/"loretta"),[HERE/"replay_choices.py",*args])
    if op in ("agent","list"):
        require(CONFIG.is_file(),"请先运行 setup。")
        return perform(executable(ENV/"agent_runtime"),[ROOT/"scripts/run_mcp_agent.py","--config",CONFIG,
                        "--device","cpu",*(["--list-tools"] if op=="list" else args)])
    if op=="inventory":
        for name in dict.fromkeys([*EXTRA,*map(runtime,(*BASE,*EXT))]):
            print(name," ".join(packages(name)))
        return
    raise SystemExit("不支持的操作 "+op)
if __name__=="__main__":main()
