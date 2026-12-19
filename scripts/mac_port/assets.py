"""Fetch public model files on demand. No Git pushes, API keys or automatic unpickling."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.m3_eval import cargo_source
from scripts.download_multidomain_weights import ASSETS

# This bootstrap runs before any scientific Python packages are installed.
# Keep the published experiment pins independent of its NumPy-based input worker.
LREV = "9815734d6c4e191ba1f9ca0a4eb7889771e2787f"
LWEIGHT = "9aca8bc46f1e1f653ae7ab31354d45461a462b8142af90fcc07dc6f1f1572589"
BASE = ROOT / "work/m3-loretta-20261218"
VENDOR = BASE / "vendor" / ("LoRetta-" + LREV)

@dataclass(frozen=True)
class Asset:
    target: str
    url: str
    digest: str
    size: int = 0
    how: str = "raw"

def relative(path):
    return path.relative_to(ROOT).as_posix()

def catalog():
    models = json.loads((ROOT / "configs/registry/models.json").read_bytes())
    def record(k, url=None, pos=0, how="raw", dst=None):
        r = models[k]
        f = r["checkpoint_files"][pos]
        return Asset(dst or f["path"], url or r["checkpoint"]["url"], f["sha256"], f["size_bytes"], how)
    ddpm = "https://github.com/wgcban/ddpm-cd/releases/download/initial_release/"
    def drive(file_id):
        return "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + file_id
    def profile(k):
        return json.loads((ROOT/"algorithms"/k/"checkpoint.json").read_bytes())
    bb = profile("bbunet")["upstream"]
    ch = profile("changer_s2looking")
    sn = models["R009"]["checkpoint"]
    def tiny(k):
        link = models[k]["checkpoint"]["url"]
        return record(k, link.replace("github.com/","raw.githubusercontent.com/").replace("/blob/","/"))
    out = {
        "tinycd": tiny("R001"), "tinycd_whu": tiny("R002"),
        "mci_road": record("R031","https://huggingface.co/lcybuaa/Change-Agent/resolve/main/MCI_model.pth",
                           dst="RS-Weight/mci/MCI_model.pth"),
        "bit": record("R003",drive("1IVdF5a3e1_7DiSndtMkhpZuCSgDLLFcg")),
        "changeformer_levir": record("R006",how="zip_member"),
        "changeformer_dsifn": record("R007",how="zip_member"),
        "ddpm_diffusion": record("R012",ddpm+"diffusion-model-I190000_E97_gen.pth"),
        "ddpm_head": record("R012",ddpm+"cd-levir-50-100-400-best_cd_model_gen.pth",pos=1),
        "snunet": Asset("algorithms/snunet/checkpoints/"+sn["file"],sn["url"],sn["sha256"],40792765),
        "changer_s2looking": Asset("RS-Weight/changer_s2looking/source.pth",
            drive("1yR-ORxgj7Hjm-J83Htv0rQiNc6w8x1Gs"),ch["source_sha256"],ch["source_size_bytes"]),
        "bbunet": Asset("RS-Weight/bbunet/"+bb["original_filename"],drive(bb["file_id"]),
                        bb["original_sha256"],bb["original_size_bytes"]),
        "mambascd_second": record("R032"),
        "forest_change": record("R040","https://huggingface.co/JimmyBrocko/Forest-Change/resolve/"
                                    "073e430c5a39482c0e92cefff7023ee286820d2b/Forest-Change_model.pth"),
        "changeos": record("R065"), "fc_siam_diff": record("R076"), "anychange": record("R090"),
        "xfeat": Asset("RS-Weight/scene_m3/xfeat.pt",
            "https://raw.githubusercontent.com/verlab/accelerated_features/main/weights/xfeat.pt",
            "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"),
        "loftr": Asset("RS-Weight/scene_m3/loftr_outdoor.ckpt",
            "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
            "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec"),
        "loretta_code": Asset(relative(BASE/"vendor/loretta.zip"),
            "https://codeload.github.com/yusiwei77-star/LoRetta/zip/"+LREV,
            "4ebfde5ddd36bb190edab6262ed9b9e98b221a262ec547546e694803664d14c0"),
        "cargo_code": Asset(relative(cargo_source.HOME/"upstream.zip"),
            "https://codeload.github.com/baowei10492/CARGO/zip/"+cargo_source.REV,
            "9bc87842843686419127bbbfdd7c9de07492a06aac183e8daa67fe34b376739e"),
        "loretta_weight": Asset(relative(BASE/"vendor/verified.pth"),
            "https://huggingface.co/BRoss123/LoRetta/resolve/3d1e01f829294ec48810b724b2116cf066e535d1/loretta.pth",
            LWEIGHT,1294961241),
    }
    for n,(target,url,digest) in ASSETS.items():
        if n!="bright":out[n]=Asset("RS-Weight/"+target,url,digest)
    return out

GROUPS = {
    "core": ("tinycd","tinycd_whu"),
    "loretta": ("tinycd","cargo_code","loretta_code","loretta_weight"),
    "ddpm_cd": ("ddpm_diffusion","ddpm_head"),
    "multidomain": ("bifa_sysu","bifa_dsifn","bifa_clcd","worldfloods","floodvit"),
    "m3_features": ("xfeat","loftr"),
}

def resolve(names, assets):
    result=[]
    for n in names:
        for k in GROUPS.get(n,(n,)):
            if k not in assets:raise ValueError("不支持的名称 "+k+"。运行 assets.py list 查看选项。")
            if k not in result:result.append(k)
    return result

def path_for(a):
    p=ROOT/a.target
    if not p.resolve().is_relative_to(ROOT) or p.is_symlink() or p.resolve()!=p:
        raise ValueError("目标不是项目内的常规路径 "+a.target)
    return p

def matches(p,a):
    if not p.is_file() or p.is_symlink() or (a.size and p.stat().st_size!=a.size):return False
    return cargo_source.sha(p)==a.digest

def extract_model(z,target,a):
    with ZipFile(z) as arc:
        files=[v for v in arc.infolist() if PurePosixPath(v.filename).name==target.name
               and v.file_size==a.size and not stat.S_ISLNK(v.external_attr>>16)]
        if len(files)!=1:raise ValueError("发布包没有唯一匹配的模型文件")
        with arc.open(files[0]) as f,target.open("xb") as out:
            shutil.copyfileobj(f,out,1024**2)

def extract_source(name,path):
    if name=="cargo_code":
        cargo_source.main()
    elif name=="loretta_code":
        with ZipFile(path) as z:
            items=[e for e in z.infolist() if e.filename.endswith((".py",".md","LICENSE",".txt",".yaml"))]
            if not items or len(items)>2000 or sum(e.file_size for e in items)>32*2**20:
                raise ValueError("LoRetta 归档结构异常")
            for item in items:
                rel=PurePosixPath(item.filename)
                if (not rel.parts or rel.parts[0]!=VENDOR.name or ".." in rel.parts or "\\" in item.filename
                        or ":" in item.filename or stat.S_ISLNK(item.external_attr>>16)):
                    raise ValueError("非法归档成员")
                f=VENDOR.parent/rel
                if f.resolve()!=f or not f.resolve().is_relative_to(VENDOR):raise ValueError("成员越界")
                data=z.read(item)
                if f.exists():
                    if f.read_bytes()!=data:raise ValueError("已修改的上游代码不会被覆盖 "+f.name)
                else:
                    f.parent.mkdir(exist_ok=True,parents=True)
                    with f.open("xb") as h:h.write(data)
        if not (VENDOR/"src/loretta/model.py").is_file():raise ValueError("缺少 LoRetta 模型源码")

def fetch(name,a):
    path=path_for(a)
    if path.exists():
        if not matches(path,a):raise ValueError("现有文件与固定 SHA-256 不符，已保留原件 "+a.target)
        print(name,"已校验",a.target,flush=True)
    else:
        binary=shutil.which("curl.exe" if sys.platform=="win32" else "curl")
        if not binary:raise RuntimeError("未安装 curl")
        path.parent.mkdir(parents=True,exist_ok=True)
        if not a.url.startswith("https://"):raise ValueError("下载只允许 HTTPS")
        print(name,"从发布方下载到",a.target,flush=True)
        with tempfile.TemporaryDirectory(prefix="asset-",dir=path.parent) as tmp:
            tmp=Path(tmp)
            download=tmp/"source"
            limit=2**31 if not a.size or a.how=="zip_member" else a.size
            cmd=[binary,"--disable","--proto","=https","--proto-redir","=https","--location","--fail",
                 "--silent","--show-error","--retry","2","--connect-timeout","25","--max-time","3600",
                 "--max-filesize",str(limit),"--output",str(download),a.url]
            if subprocess.run(cmd).returncode:raise RuntimeError("未能访问发布地址，请检查网络或按官方说明手动下载")
            if a.how=="zip_member":
                extracted=tmp/path.name
                extract_model(download,extracted,a)
                download=extracted
            if not matches(download,a):raise ValueError("校验失败，未安装。可能是登录页、下载中断或发布版本不同")
            if path.exists():raise FileExistsError(path)
            download.rename(path)
        print(name,"下载并校验成功",flush=True)
    extract_source(name,path)

def process(action,names):
    assets=catalog()
    if action=="list":
        for k,v in GROUPS.items():print(k,"=>",", ".join(v))
        for k,a in assets.items():print(k,a.target,"%.1f MiB"%(a.size/2**20) if a.size else "SHA256")
        return
    if not names:raise ValueError("请指定 core 或所需模型名，不会默认下载模型库")
    failed=[]
    for name in resolve(names,assets):
        a=assets[name]
        try:
            if action=="check":
                if not matches(path_for(a),a):raise ValueError("缺失或校验不符 "+a.target)
                print(name,"OK")
            else:fetch(name,a)
        except (ValueError,RuntimeError,OSError,KeyError,BadZipFile) as e:
            failed.append(name)
            print(name,str(e),file=sys.stderr,flush=True)
    if failed:raise SystemExit("未就绪 "+", ".join(failed))
    converted=set(names).intersection({"snunet","changer_s2looking","bbunet","floodvit","multidomain"})
    if converted:print("原始文件与部署权重有区别。请按 GITHUB_MAC.md 完成转换。")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("list","check","fetch"))
    parser.add_argument("names",nargs="*")
    args=parser.parse_args()
    process(args.action,args.names)
