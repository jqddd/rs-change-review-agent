"""Build a verifiable SAR/optical pair before probing the unavailable MATLAB engine."""
from native_cases import *
from satellite import layer,G
from fetch_public import transfer
from urllib.parse import urlencode
from rasterio.warp import transform_bounds
from algorithms.irg_mcs.inference import prepare_inputs

def build():
    pair=load(load(D/"protocol/kuro.json")[0]["paths"]["manifest"])["post_event"]
    with rio.open(pair['path']) as ds:
        grid=dict(height=ds.height,width=ds.width,crs=ds.crs,transform=ds.transform)
        box=",".join(map(str,transform_bounds(ds.crs,"EPSG:4326",*ds.bounds)))
    with rio.open(pair['valid_mask']) as ds:assert (ds.read(1)==1).all()
    d=G/"sar_optical_224";d.mkdir(exist_ok=True)
    url="https://earth-search.aws.element84.com/v1/search?"+urlencode(dict(
            collections="sentinel-2-l2a",bbox=box,datetime="2019-02-01T00:00:00Z/2019-03-15T23:59:59Z",limit=50))
    p=transfer(url,d/"stac.json");features=load(p)["features"]
    for item in sorted(features,key=lambda v:v["properties"]["eo:cloud_cover"])[:10]:
        try:valid=np.isin(layer(item,"scl",grid,d),[4,5,6])
        except ValueError:continue
        print(item["id"],valid.mean(),flush=True)
        if valid.all():break
    else:raise ValueError("No full target coverage")
    rgb=np.stack([layer(item,v,grid,d) for v in ("red","green","blue")])
    assert np.isfinite(rgb).all()
    dest=d/"rgb.tif"
    save_tiff(dest,rgb,grid,None,["B04","B03","B02"])
    def obs(mode,sensor,date,path,qa,n,unit):
        return dict(date=date,sensor=sensor,modality=mode,valid_mask=qa,
                    bands=[dict(path=str(path),scale=1.,offset=0.,band=b+1,unit=unit) for b in range(n)])
    m=fixture(13)
    m['before']=obs("sar","Sentinel-1",pair["date"],pair["path"],pair["valid_mask"],2,"linear_power")
    m['after']=obs("optical","Sentinel-2",item["properties"]["datetime"][:10],dest,
                   validfile(d/"qa.tif",valid,grid),3,"reflectance")
    m['source']=dict(kind="paired_public_inputs",earlier=pair["geometry_id"],later=item["id"],
            note="Public inputs on same projected 224 grid. No assumption of a specific event or independent matching accuracy.")
    row=archive("hetero",item["id"],m)
    prepare_inputs(row["paths"]["manifest"])
    save(D/"protocol/hetero.json",[row])
    print("native input accepted, MATLAB not launched")
if __name__=="__main__":build()
