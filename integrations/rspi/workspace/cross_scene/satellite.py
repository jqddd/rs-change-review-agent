"""Read public STAC assets through the project's existing BBUNet window reader."""
from setup_tools import *
from fetch_public import transfer
from scripts.evaluate_bbunet_events import read_asset, save_tiff, ASSETS, Resampling
import re, numpy as np, rasterio as rio
from rasterio.warp import transform
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from contextlib import suppress
G=D/"data/geo"
def layer(item,name,grid,root):
    doc=item["assets"][name]
    assert urlparse(doc["href"]).hostname in {"sentinel-cogs.s3.us-west-2.amazonaws.com","copernicus-dem-30m"}
    n=item["id"]
    assert re.fullmatch(r"[\w.-]+",n)
    dest=root/f"{n}-{name}.npy"
    if dest.is_file():return np.load(dest,allow_pickle=False)
    raw=read_asset(doc,grid,Resampling.nearest if name=="scl" else Resampling.bilinear)
    if name not in ("scl","data"):
        props=doc["raster:bands"][0]
        raw=raw*props["scale"]+props["offset"]
    if not np.any(np.isfinite(raw)):raise ValueError("empty "+n)
    with dest.with_suffix(".tmp").open("wb") as f:np.save(f,raw,allow_pickle=False)
    dest.with_suffix(".tmp").replace(dest)
    print(n,name,flush=True)
    return raw
def gather(topic):
    lon,lat,epsg=((-120.42,39.96,32611) if topic=="burn" else (11.745,44.205,32632))
    x,y=transform(4326,epsg,[lon],[lat])
    g=dict(width=256,height=256,crs=f"EPSG:{epsg}",transform=rio.transform.from_origin(round(x[0]/10)*10-1280,round(y[0]/10)*10+1280,10,10))
    root=G/topic;root.mkdir(parents=True,exist_ok=True)
    selected={}
    for phase in ("pre","post"):
        spectra=load(G/(topic+"_"+phase+".txt"))["features"]
        for item in sorted(spectra,key=lambda v:v["properties"]["eo:cloud_cover"]):
            if item["properties"].get("proj:epsg")!=epsg:continue
            date=item['properties']['datetime'][:10]
            if topic=="slides" and phase=="pre" and date>="2023-05-01":continue
            if topic=="burn" and phase=="post" and date<="2021-10-25":continue
            try:qa=np.isin(layer(item,"scl",g,root),[4,5,6])
            except Exception as e:print(str(e)[:155],flush=True);continue
            print(topic,phase,date,round(qa.mean(),4),flush=True)
            if qa.mean()>=.5:
                selected[phase]=item,qa
                if qa.mean()>.95:break
        if phase not in selected:raise ValueError("no observable inputs "+topic+" "+phase)
    joint=selected["pre"][1]&selected["post"][1]
    if joint.mean()<.5:raise ValueError("insufficient visibility")
    names=list(ASSETS) if topic=="slides" else ["B08","B12","B04","B03","B02"]
    if topic=="slides":
        dem=layer(load(G/"dem.txt"),"data",g,root)
        south,east=np.gradient(dem,10.,10.)
        slope=np.degrees(np.arctan(np.hypot(east,south)))
        aspect=np.degrees(np.arctan2(-east,south))%360
        terrain=np.asarray([dem,slope,aspect],np.float32)
        terrain_ok=np.isfinite(terrain).all(axis=0)&(slope>0)
        save_tiff(root/"terrain.tif",np.where(terrain_ok,terrain,-9999),g,-9999)
        save_tiff(root/"terrain-valid.tif",terrain_ok.astype("u1"),g)
        joint&=terrain_ok
    info={}
    for phase,(item,quality) in selected.items():
        with ThreadPoolExecutor(max_workers=3) as pool:
            vals=np.stack(list(pool.map(lambda key:layer(item,ASSETS[key],g,root),names)))
        valid=quality&np.isfinite(vals).all(axis=0)
        joint&=valid
        save_tiff(root/f"{phase}.tif",np.where(valid,vals,-9999),g,-9999,names)
        save_tiff(root/f"{phase}-valid.tif",valid.astype("u1"),g)
        if topic=="burn":save_tiff(root/f"{phase}-rgb.tif",np.clip(np.nan_to_num(vals[2:])*850.,0,255).round().astype("u1"),g,None,names[2:])
        info[phase]=dict(id=item["id"],date=item["properties"]["datetime"][:10],qa=float(valid.mean()))
    if joint.mean()<.5:raise ValueError("joint coverage")
    save(root/"observations.json",dict(coverage=float(joint.mean()),lon=lon,lat=lat,names=names,**info))
    print(topic,info,"valid",float(joint.mean()),flush=True)

if __name__=="__main__":
    import traceback
    errors=[]
    for arg in sys.argv[1:]:
        try:
            if arg=="labels":
                import zipfile
                target=transfer("https://partage.imt.fr/index.php/s/gpStKn4Mpgfnr63/download",D/"data/oscd/labels.zip",retries=3)
                with zipfile.ZipFile(target) as z:assert z.testzip() is None;print(z.namelist()[:4],sha(target))
            elif arg=="kuro":
                transfer("https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo/main/configs/grd_preprocessing.xml",G/"grd.xml")
            elif arg in ("burn","slides"):gather(arg)
        except Exception:
            traceback.print_exc();errors.append(arg)
    if errors:sys.exit(str(errors))
