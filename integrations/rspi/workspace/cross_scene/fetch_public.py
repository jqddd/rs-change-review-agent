"""Download only explicitly listed public files. No credentials, cookies or private input."""
import os,time,hashlib,subprocess,concurrent.futures,sys,json,threading,re,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
os.umask(0o077)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
def transfer(url,dest,size=None,lo=0,end=None,retries=5):
    if not url.startswith("https://"):raise ValueError(url)
    dest.parent.mkdir(exist_ok=True,parents=True)
    ranged=end is not None
    n=end+1-lo if ranged else size
    if dest.is_file() and (n is None or dest.stat().st_size==n):return dest
    base=["/usr/bin/curl","-q","-fsSL","--proto","=https","--proto-redir","=https","--connect-timeout","24","--max-time","540","--speed-limit","2100","--speed-time","90"]
    if n:base+=["--max-filesize",str(max(n,32768))]  # allow redirect response headers, still verify the exact final size
    if ranged:base+=["--range",f"{lo}-{end}"]
    for i in range(retries):
        part=dest.with_name(dest.name+'.tmp')
        h=dest.with_name(dest.name+'.hdr')
        try:
            u=url+("?download=true" if "?" not in url and i%2 else "")
            p=subprocess.run(base+["-D",str(h),"-o",str(part),u],env={"PATH":"/usr/bin:/bin","HOME":str(D/"planner/home")},capture_output=True)
            heads=h.read_text(errors="ignore").lower() if h.exists() else ""
            ok= (not ranged or f"content-range: bytes {lo}-{end}/{size}" in heads)
            if p.returncode==0 and ok and part.is_file() and (n is None or part.stat().st_size==n):
                part.replace(dest)
                return dest
            print("retry",dest.name,i,p.returncode,p.stderr.decode()[:95],flush=True)
        finally:
            h.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
        if i+1<retries:time.sleep(min(1.8**i,20))
    raise RuntimeError(f"Could not fetch {dest.name} {lo} {end}")
def collect(name, jobs,fn,parallel):
    errors=[]
    begin=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        fs={pool.submit(fn,v):v for v in jobs}
        for n,f in enumerate(concurrent.futures.as_completed(fs),1):
            try:f.result()
            except Exception as e:errors.append(str(e));print("error",str(e)[:170],flush=True)
            if n%10==0 or n==len(jobs) or n==1:print(name,n,len(jobs),len(errors),"errors",round(time.monotonic()-begin),flush=True)
    if errors:raise RuntimeError(errors[:3])
def whole(url,path,size,checksum,workers=4,step=2097152):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file() and sha(path)==checksum:return
    pp=path.parent/(path.name+".parts");pp.mkdir(exist_ok=True)
    def pull(offset):
        return transfer(url,pp/f"{offset:012d}",size,offset,min(size-1,offset+step-1))
    starts=list(range(0,size,step))
    collect(path.name,starts,pull,workers)
    tmp=pp/"aggregate"
    with tmp.open('wb') as o:
        for offset in starts:
            with (pp/f"{offset:012d}").open("rb") as inp:shutil.copyfileobj(inp,o)
    if tmp.stat().st_size!=size or sha(tmp)!=checksum:raise ValueError("Invalid hash "+path.name)
    tmp.replace(path)
    print("verified",path.name,size,checksum,flush=True)
    for offset in starts:(pp/f"{offset:012d}").unlink()
    pp.rmdir()
def planner():
    version="50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
    info=json.loads((D/"planner/index.json").read_text())
    if info["sha"]!=version:raise ValueError("wrong version")
    url=f"https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/{version}/"
    for row in sorted(info["siblings"],key=lambda r:r["size"]):
        filename=row["rfilename"]
        if not re.fullmatch(r"[\w.-]+\.(json|jinja|txt|safetensors)",filename):continue
        dest=D/"planner/weights"/filename
        if 'lfs' in row:
            whole(url+filename,dest,row['size'],row['lfs']['sha256'],workers=5,step=4194304)
        else:
            transfer(url+filename,dest,row["size"])
            if hashlib.sha1(f"blob {row['size']}\0".encode()+dest.read_bytes()).hexdigest()!=row["blobId"]:raise ValueError(filename)
        print(filename,sha(dest),flush=True)
def egypt():
    version="ce58dd895f01c0f341d357c58c83fb6c3f04f2c0"
    for split in ("test","val"):
        row=next(r for r in json.loads((D/"data/egy_files.json").read_text()) if r['path'].startswith("data/"+split+"-"))
        url=f"https://huggingface.co/datasets/ericyu/EGY_BCD/resolve/{version}/"+row["path"]
        whole(url,D/f"data/egy_{split}.parquet",row["size"],row["lfs"]["oid"],workers=3)
if __name__=="__main__":{"planner":planner,"egy":egypt}[sys.argv[1]]()
