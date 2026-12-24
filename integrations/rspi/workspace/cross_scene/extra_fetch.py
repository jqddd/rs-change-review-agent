from geo_sources import *
def archive(key):
    k,fn={"ice":('snow_bundle',"module3.zip"),"tree":("crowns","67ec871c49cf472c8e1ae70b185addb1.zip")}[key]
    return next(r for r in json.loads((G/(k+".txt")).read_text())["files"] if r["key"]==fn)
def directory(key):
    r=archive(key);size=r['size'];s=r["links"]["self"]
    assert s.startswith("https://zenodo.org/")
    p=DATA/key/"dir"
    for step in (2**19,2**20,2**21,2**22):
        if p.exists() and p.stat().st_size>step:continue
        transfer(s,p,size,size-step,size-1)
        try:
            with zipfile.ZipFile(p) as z:
                print(key,len(z.namelist()),z.namelist()[:3],flush=True)
            return Remote(s,size,p.parent,p)
        except zipfile.BadZipFile:continue
    raise RuntimeError(key)
def snow():
    z=directory("ice")
    names=sorted(k for k in z.index if re.fullmatch(r"[^.]*schneeferner_\d+_\d+.laz",k,re.I) and "__MACOSX" not in k)
    print(len(names),names[:1],names[-1:])
    if not names:print([k[:120] for k in z.index if k.endswith('.laz')][:7]);return
    for p in [names[0],names[-1]]:z.read(p,DATA/"ice"/Path(p).name)
def tree():
    z=directory("tree")
    print([v for v in z.index if v.endswith(".csv")][:6])
    sizes=sorted([v for v in z.index if v.endswith(".tif")])[:2]
    print("HSI examples",sizes)
    for p in sizes:z.read(p,DATA/"tree"/Path(p).name)
def enmap():
    info=json.loads((G/"en_rome.txt").read_text())
    r=info['features'][0]["assets"]["metadata"]["href"]
    assert r.startswith("https://download.geoservice.dlr.de/ENMAP/files/")
    p=transfer(r,G/"en_xml.txt",retries=1)
    head=p.read_text()[:200].lower()
    print("product XML",p.stat().st_size,"xml" in head and "html" not in head)
if __name__=="__main__":
    errors=[]
    for k in sys.argv[1:]:
        try:{"ice":snow,"tree":tree,"enmap":enmap}[k]()
        except Exception as e:print(k,str(e)[:115],flush=True);errors.append(k)
    if errors:sys.exit(str(errors))
