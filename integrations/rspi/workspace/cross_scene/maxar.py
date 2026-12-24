"""Public Maxar Open Data WV02 visual assets. Native same-grid crop with NoData and declared cloud checks."""
from native_cases import *
from scripts.evaluate_bbunet_events import RangeAsset,RangeHandle
import csv
from uuid import uuid4
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
g=D/"data/geo"
rows={r["catalog_id"]:r for r in csv.DictReader((g/"turkey.tsv").open(),delimiter="\t") if r["grid:code"]=="MXRA-Z37-031131233233" and float(r["tile:clouds_percent"])==0}
ids=["10300100D797E100","10300100E19A4400"]
key="-".join(ids)
tag=code("damage","test",key);out=pack(tag)
def prepare(pair):
    k,id=pair
    rec=rows[id]
    url=rec["visual"]
    assert url.startswith("https://maxar-opendata.s3.amazonaws.com/events/Kahramanmaras-turkey-earthquake-23/") and url.endswith(id+"-visual.tif")
    asset=RangeAsset(url)
    src=uuid4().hex+".tif"
    def opener(path,mode="rb"):
        if Path(path).name!=src:raise FileNotFoundError(path)
        return RangeHandle(asset)
    try:
        with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rio.open(src,opener=opener) as r:
                print(k,r.shape,r.crs,r.colorinterp,r.dtypes,r.res,flush=True)
                assert r.crs.to_epsg()==32637 and r.count>=3 and r.dtypes[:3]==('uint8',)*3
                assert [v.name for v in r.colorinterp[:3]]==["red","green","blue"]
                x,y=transform(4326,32637,[36.925],[37.578])
                row,col=r.index(x[0],y[0])
                assert row>512 and col>512 and r.height>=row+512 and r.width>=col+512
                win=rio.windows.Window(col-512,row-512,1024,1024)
                rgb=r.read([1,2,3],window=win,masked=True)
                valid=~np.ma.getmaskarray(rgb).any(0)&(rgb.data!=0).any(0)
                assert valid.mean()>=.9
                grid=dict(width=1024,height=1024,crs="EPSG:32637",transform=r.window_transform(win))
                dest=out/(k+".tif");save_tiff(dest,rgb.filled(0),grid,None,["R","G","B"])
                qa=validfile(out/(k+"-qa.tif"),valid,grid)
                print(k,valid.mean(),flush=True)
                return k,grid,dict(date=rec["datetime"][:10],path=str(dest),valid_mask=qa),dict(url=url,original_gsd=rec["gsd"],platform=rec["platform"],etag=asset.etag)
    finally:asset.close()
m=fixture(11);m["event_date"]="2023-02-06"
m["source"]=dict(kind="public_satellite_pair",credit="Maxar Open Data Program, Türkiye earthquake 2023. Internal research, no redistribution.",note="Native common ARD visual grid. Tile metadata reports zero cloud. No independent ground truth or geometric verification.")
with ThreadPoolExecutor(2) as pool:
    allrows=list(pool.map(prepare,zip(["before","after"],ids)))
if allrows[0][1]!=allrows[1][1]:raise ValueError("inconsistent ARD grids")
for k,grid,o,info in allrows:
    m[k].update(o);m["source"][k]=info
save(D/"protocol/damage.json",[archive("damage",key,m)])
