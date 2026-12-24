from geo_sources import *
def coords():
    root=DATA/"oscd"
    arc=Remote("https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download",512716711,root,root/"directory")
    jobs={}
    for k in arc.index:
        r=re.fullmatch(r".+/(brasilia|saclay_w|norcia)/(?:(imgs_[12])/.*_B04.tif|\1.geojson)",k)
        if r:jobs[k]=root/r[1]/((r[2]+"_red.tif") if r[2] else "bounds.geojson")
    collect("OSCD metadata",jobs,lambda k:arc.read(k,jobs[k]),3)

def rar():
    url="https://ndownloader.figshare.com/files/62819608"
    f=transfer(url,DATA/"point/first",505969416,0,65535)
    print(f.read_bytes()[:128],flush=True)
def neon():
    jobs={}
    meta=json.loads((G/"hsi.txt").read_text())["data"]
    for row in meta["siteCodes"]:
        if row["siteCode"] in ("ABBY","HARV"):
            for m in row["availableMonths"][-3:]:
                jobs["neon_"+row["siteCode"]+"_"+m]="https://data.neonscience.org/api/v0/data/DP3.30006.001/"+row["siteCode"]+"/"+m
    collect("HSI metadata",jobs,lambda k:transfer(jobs[k],G/(k+".json"),retries=2),2)
if __name__=="__main__":
    errors=[]
    for k in sys.argv[1:]:
        try:{"coords":coords,"point":rar,"neon":neon}[k]()
        except Exception:
            import traceback
            traceback.print_exc()
            errors.append(k)
    if errors:sys.exit(str(errors))
