"""Map the public GBMT inventory to the registered request and run original event preparation."""
from native_cases import *
from scripts import evaluate_bbunet_events as ref
from urllib.parse import urlparse
import shutil
G=D/"data/geo";area=G/"GBMT";cache=area/"cache";mask=D/"data/inventory/Emilia.tif"
def single():
    row=load(D/"protocol/slides.json")[0]
    assert sha(mask)=="000fd032c883713c4add600ef29186bd1db18c1f630fbf0573e326c93474d2b6"
    with rio.open(G/"slides/pre.tif") as g,rio.open(mask) as src:
        truth=np.full(g.shape,255,dtype="uint8")
        image=src.read(1,masked=True)
        assert np.isin(image.compressed(),(0.,255.)).all()
        a=np.where(np.ma.getmaskarray(image),255,image.filled(0)==255).astype("u1")
        reproject(a,truth,src_crs=src.crs,src_transform=src.transform,dst_crs=g.crs,dst_transform=g.transform,
                  src_nodata=255,dst_nodata=255,resampling=Resampling.nearest)
    assert (truth!=255).any()
    dest=D/"answers"/(row["id"]+"-gbmt.png")
    Image.fromarray(truth).save(dest)
    row["paths"]["target"]=str(dest);row["hashes"]["target"]=sha(dest)
    save(D/"protocol/slides_labelled.json",[row])
    print("Emilia registered",int((truth!=255).sum()),"observable inventory pixels",flush=True)
def regional():
    cache.mkdir(exist_ok=True,parents=True)
    ref.DATA=area
    (area/"Masks").mkdir(exist_ok=True)
    if not (area/"Masks/Emilia.tif").is_file():shutil.copyfile(mask,area/"Masks/Emilia.tif")
    assert sha(area/"Masks/Emilia.tif")==sha(mask)
    scenes=load(G/"slides/observations.json")
    for phase in ("pre","post"):
        items=load(G/f"slides_{phase}.txt")
        assert sum(s["id"]==scenes[phase]["id"] for s in items["features"])==1
        save(area/f"Emilia-{phase}-stac.json",items)
    save(area/"Emilia-dem-stac.json",dict(features=[load(G/"dem.txt")]))
    original=ref.read_asset
    def cached(asset,grid,mode):
        url=asset["href"]
        assert urlparse(url).hostname in ("sentinel-cogs.s3.us-west-2.amazonaws.com","copernicus-dem-30m")
        code=hashlib.sha256(str((url,dict(grid),mode.name)).encode()).hexdigest()
        p=cache/(code+".npy");s=cache/(code+".json")
        if p.exists() and s.exists():
            assert sha(p)==load(s)["sha256"]
            return np.load(p,allow_pickle=False)
        a=original(asset,grid,mode)
        np.save(p,a,allow_pickle=False)
        save(s,dict(url=url,sha256=sha(p),resampling=mode.name))
        return a
    ref.read_asset=cached
    ref.prepare("Emilia",[scenes[x]["id"] for x in ("pre","post")])
    table=load(area/"bbunet-emilia/evaluation.json");rows=[]
    for r in table["tiles"]:
        assert sha(r["input"])==r["input_sha256"] and sha(r["label"])==r["label_sha256"]
        with rio.open(r["label"]) as f:truth=f.read(1)
        m=load(r["input"])
        assert not any(s in json.dumps(m) for s in ("label.tif","Emilia.tif"))
        rows.append(archive("emilia","{}-{}".format(*r["tile"]),m,truth))
    save(D/"protocol/emilia.json",rows);print("GBMT registered",len(rows))
if __name__=="__main__":
    single()
    if "region" in sys.argv:regional()
