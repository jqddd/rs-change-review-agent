"""Install the nonsecret source tree next to a checkout named source. No network or model calls."""
from pathlib import Path
import argparse,hashlib,json,stat,sys,zipfile,os,subprocess

HOME=Path(__file__).resolve().parent
SRC=HOME.parents[1]
ROOT=SRC.parent
SOURCE=HOME/"workspace"
PORTABLE=HOME/"files.json"
PREFIX_SHA="5546b3c49778ebbb2a8746a4cc34d363d7003d7dd5c957f82930fe7c35dabaec"
def digest(data):return hashlib.sha256(data).hexdigest()
def checked(ok,msg):
    if not ok:raise ValueError(msg)
def entries(sample=None):
    items=json.loads(PORTABLE.read_text(encoding="utf8"))
    result={}
    for rel,pin in items.items():
        origin=SOURCE/rel
        checked(origin.is_file() and origin.resolve().is_relative_to(SOURCE) and not origin.is_symlink(),"Invalid source "+rel)
        blob=origin.read_bytes()
        checked(digest(blob)==pin,"Changed template "+rel)
        if rel.endswith(".ts"):
            marker=b'"__RS_WORKBENCH_ROOT__"'
            checked(blob.count(marker)==1,"Extension marker missing")
            blob=blob.replace(marker,json.dumps(str(ROOT),ensure_ascii=False).encode("utf8"))
        result[rel]=blob
    if sample is not None:
        checked(digest(sample.read_bytes())==PREFIX_SHA,"This is not the verified sample export")
        with zipfile.ZipFile(sample) as archive:
            names={"verify_quick.py","decisions.csv","counts.csv","results.json","小样本实测.md"}
            checked(len(archive.namelist())==len(names) and set(archive.namelist())==names,"Unexpected file")
            for name in names:
                checked(archive.getinfo(name).file_size<2_000_000,"Sample too large")
                result["cross_scene/deepseek/sample100/"+name]=archive.read(name)
    return result
def prepare(items,write):
    checked(SRC.name=="source","Clone under a dedicated directory named source")
    pending={}
    for rel,blob in items.items():
        path=ROOT/rel
        checked(path.resolve()==path and path.is_relative_to(ROOT) and not path.is_relative_to(SRC),"Unsafe destination")
        if path.exists():
            checked(path.is_file() and path.read_bytes()==blob,"Refusing to overwrite "+str(path))
        else:pending[path]=blob
    folders=["cross_scene/logs","comparison/logs","workbench/agent/extensions","workbench/project","workbench/home","runs","node-home"]
    for name in folders:
        p=ROOT/name
        checked(p.resolve()==p and (not p.exists() or p.is_dir()),"Unsafe runtime location")
    print("本地目录",ROOT)
    print("已校验文件",len(items),"待创建",len(pending))
    if not write:
        print("只做检查。加 --install 将源码放入同级目录，遇到不同文件即停止。")
        return
    for name in folders:(ROOT/name).mkdir(parents=True,exist_ok=True)
    for path,blob in pending.items():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as fp:fp.write(blob)
        if path.name.endswith(".command"):path.chmod(0o700)
    print("源码已就位。运行环境、数据、校验清单和 MCP 注册仍需在目标机建立。")
def smoke():
    script="import unittest,sys;sys.path.insert(0,sys.argv.pop(1));unittest.main(module=None,argv=['check','test_provider_math'])"
    subprocess.run([sys.executable,"-I","-B","-S","-c",script,str(SOURCE/"cross_scene")],check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--install",action="store_true",help="Write missing files to a separate workspace")
    p.add_argument("--sample-zip",type=Path,help="Optional separately obtained, SHA-256-verified 100-case packet")
    p.add_argument("--smoke",action="store_true",help="Run standard-library tests on exported code")
    args=p.parse_args()
    os.umask(0o077)
    items=entries(args.sample_zip)
    if args.smoke:smoke()
    if args.install or not args.smoke:prepare(items,args.install)
    if args.install and args.sample_zip:
        subprocess.run([sys.executable,"-I","-B","-S",str(ROOT/"cross_scene/desktop_recount.py"),"--sample100"],check=True)
if __name__=="__main__":main()
