"""Optional, explicit offline transfer of the owner's selectors. Never sends data over a network."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
RUN = "work/m3-loretta-20261218"
REPORT = "reports/m3-loretta-20261218"
PRIVATE = ("configs/agent/building-reference-v1.json", "reports/building-balanced-20261213/v1/policy/lock.json")
SEALED = RUN+"/sealed.json"
ALLOWED = re.compile(
    re.escape(RUN)+r"/(?:models/(?:global|dense|hybrid)_(?:pooled|levir|s2looking)_(?:full|geo)_34(?:0[7-9]|1[01])\.pth"
    r"|portable_examples/(?:examples\.json|(?:native|shift10)_[AB]\.png)|detector/[A-Za-z0-9_.-]+\.json)"
    r"|"+re.escape(REPORT)+r"/(?:windows\.csv|SHA256SUMS)"
)
LIMIT = 160*1024**2

def check(ok, message):
    if not ok:raise ValueError(message)

def local(name):
    check(name in PRIVATE+(SEALED,) or ALLOWED.fullmatch(name), "超出允许清单 "+name)
    check("\\" not in name and ".." not in PurePosixPath(name).parts, "非法路径")
    path=ROOT/name
    check(path.resolve()==path and path.is_relative_to(ROOT), "不允许符号链接")
    return path

def inventory(replay):
    files=[SEALED]
    info=json.loads(local(SEALED).read_bytes())
    for meta in info["models"]:
        name=RUN+"/models/"+meta["name"]+".pth"
        check(hashlib.sha256(local(name).read_bytes()).hexdigest()==meta["sha256"],"选择器与封存信息不符 "+name)
        files.append(name)
    files+=[RUN+"/portable_examples/"+x for x in ("examples.json","native_A.png","native_B.png","shift10_A.png","shift10_B.png")]
    if all(local(x).is_file() for x in PRIVATE):files+=list(PRIVATE)
    if replay:
        files+=[f.relative_to(ROOT).as_posix() for f in sorted((ROOT/RUN/"detector").glob("*.json"))]
        files+=[REPORT+"/windows.csv",REPORT+"/SHA256SUMS"]
        check(RUN+"/detector/index.json" in files,"缺少特征索引")
    check(len(files)==len(set(files)) and len(info["models"])==34,"选择器清单不完整")
    total=sum(local(n).stat().st_size for n in files)
    check(total<LIMIT,"个人文件超过大小上限")
    print("文件",len(files),"原始字节数",total)
    return files

def export(out,replay):
    check(not out.is_relative_to(ROOT),"请将个人文件放到仓库以外的私人存储设备")
    names=inventory(replay)
    check(out.parent.is_dir() and not out.exists(),"只能写入新文件")
    entries={}
    with ZipFile(out,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for name in names:
            data=local(name).read_bytes()
            entries[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        z.writestr("hashes.json",json.dumps(entries,sort_keys=True))
    with ZipFile(out) as z:check(z.testzip() is None,"归档损坏")
    print("个人存档",out,"请勿上传到公开仓库")
    with out.open("rb") as f:print("SHA-256",hashlib.file_digest(f,"sha256").hexdigest())

def restore(src,digest):
    check(digest and re.fullmatch(r"[0-9a-fA-F]{64}",digest),"请提供本人导出时的 SHA-256")
    with src.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==digest.lower(),"整个归档校验失败")
    with ZipFile(src) as z:
        check(len(z.infolist())<=300 and sum(e.file_size for e in z.infolist())<LIMIT,"文件数量或体积不符")
        entries=json.loads(z.read("hashes.json"))
        check(set(z.namelist())==set(entries)|{"hashes.json"} and len(z.infolist())==len(entries)+1
              and SEALED in entries, "文件列表不符")
        missing=[]
        for name,h in entries.items():
            dst=local(name)
            check(hashlib.sha256(z.read(name)).hexdigest()==h,"文件损坏 "+name)
            if dst.exists():
                check(dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest()==h,"不覆盖现有文件 "+name)
            else:missing.append(name)
        for name in missing:
            dst=local(name)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as f,dst.open("xb") as w:shutil.copyfileobj(f,w)
            check(hashlib.sha256(dst.read_bytes()).hexdigest()==entries[name],"恢复后内容不同 "+name)
        print("个人文件核对通过",len(entries),"本次新增",len(missing))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preview","export","restore"))
    p.add_argument("path",nargs="?",type=Path)
    p.add_argument("--with-replay",action="store_true")
    p.add_argument("--sha256")
    a=p.parse_args()
    if a.action=="preview":inventory(a.with_replay)
    elif not a.path:p.error("请提供个人存档的绝对路径")
    elif a.action=="export":export(a.path.expanduser().resolve(),a.with_replay)
    else:restore(a.path.expanduser().resolve(),a.sha256)
