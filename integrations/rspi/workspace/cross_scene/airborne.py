"""Retrieve matched public AVIRIS-C Level 2 reflectance scenes from the JPL data portal's own index."""
from geo_sources import *
import csv,tarfile
DAYS=['f180625t01p00r04','f180904t01p00r04']
def info(key):
    r=next(x for x in csv.DictReader((G/'av_files.txt').open()) if x['Name']==key)
    u=re.search(r"""href=['"](https:[^'"]+)""",r["HTML Link Reflectance"])[1]
    assert re.fullmatch(r"https://popo\.jpl\.nasa\.gov/avcl/y\d{2}_data/f\d{6}t\d+p\d+r\d+_refl.tar.gz",u)
    root=DATA/"aviris"/key;root.mkdir(exist_ok=True,parents=True)
    meta=root/"header"
    if not meta.exists():
        # Small bounded probe for range support; never download unrelated flight lines.
        part=subprocess.run(["/usr/bin/curl","-q","--proto","=https","--proto-redir","=https","--range","0-1023",
            "--max-filesize","65536","-fsSL","--connect-timeout","25","--max-time","90","-D","-","-o",str(root/"prefix"),u],
             capture_output=True,env={"PATH":"/usr/bin:/bin","HOME":str(D/"planner/home")})
        headers=part.stdout.decode(errors='ignore')
        resp=re.search("content-range: bytes 0-1023/([0-9]+)",headers,re.I)
        if part.returncode or not resp:
            print(key,part.returncode,part.stderr[:95],re.findall(r'HTTP/.*',headers)[:3],flush=True);raise ValueError("range not confirmed")
        assert (root/"prefix").read_bytes()[:2]==bytes.fromhex("1f8b")
        size=int(resp[1]);assert size<420_000_000
        meta.write_text(json.dumps(dict(size=size,url=u)))
    q=json.loads(meta.read_text());print(key,q['size'],flush=True)
    return root,q['size'],u
def fetch(key):
    root,size,u=info(key)
    out=root/(key+".tar.gz")
    if not out.exists():
        ranges=list(range(0,size,2**20))
        def getblock(off):
            return transfer(u,root/f"blk{off}",size,off,min(size-1,off+2**20-1))
        collect(key,ranges,getblock,3)
        with (root/"new").open("wb") as o:
            for off in ranges:
                with getblock(off).open("rb") as src:shutil.copyfileobj(src,o)
        assert (root/"new").stat().st_size==size
        (root/"new").replace(out)
    import gzip
    with gzip.open(out) as f:
        while f.read(2**20):pass
    with tarfile.open(out) as f:
        files={m.name:m.size for m in f}
    print("validated gzip",sha(out),list(files.items())[:3],flush=True)
    (root/"info.json").write_text(json.dumps(files))
if __name__=="__main__":
    if sys.argv[1]=="probe":collect("AVIRIS",DAYS,info,2)
    else:
        for key in DAYS:fetch(key)
