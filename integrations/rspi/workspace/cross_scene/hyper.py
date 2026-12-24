"""Registered public NASA AVIRIS Classic L2 observations. Use only published band metadata."""
from native_cases import *
from airborne import DAYS
import tarfile,shutil
from pathlib import PurePosixPath
def extract(key):
    assert key in DAYS
    src=D/"data/aviris"/key
    packfile=src/(key+".tar.gz")
    meta=load(src/"header")
    assert packfile.stat().st_size==meta["size"] and meta["url"].endswith(key+"_refl.tar.gz")
    assert load(src/"info.json")
    prefix=key+"_rfl_v1k1/"
    raw=key+"_corr_v1k1_img"
    entries={prefix+raw:src/raw,prefix+raw+".hdr":src/(raw+".hdr"),prefix+key+"_README_v1k1.txt":src/"README.txt"}
    if not all(out.is_file() for out in entries.values()):
        with tarfile.open(packfile,mode="r|gz") as archive:
            seen=set()
            for member in archive:
                if member.name not in entries:continue
                assert member.isfile() and 0<member.size<500_000_000 and member.name not in seen
                seen.add(member.name)
                p=entries[member.name];tmp=p.with_name(p.name+".tmp")
                assert p.parent==src
                with archive.extractfile(member) as f,tmp.open("wb") as dest:shutil.copyfileobj(f,dest)
                assert tmp.stat().st_size==member.size
                tmp.replace(p)
            assert len(seen)==3
    return src/raw
def header(path):
    txt=Path(str(path)+".hdr").read_text()
    attr=lambda name:np.fromstring(re.search(r"\n"+name+r" = \{([^}]+)",txt)[1],sep=",")
    assert "wavelength units = Nanometers" in txt and "map info = { UTM" in txt and "interleave = bil" in txt
    w,f,ok=[attr(s) for s in ["wavelength","fwhm","bbl"]]
    assert all(len(a)==224 for a in (w,f,ok)) and np.isin(ok,[0,1]).all() and np.all(f>0)
    return w,f,ok
def examine(key):
    path=extract(key)
    w,f,ok=header(path)
    print(key,sha(path),len(w),int(ok.sum()),flush=True)
    with rio.open(path) as r:
        print(r.shape,r.crs,r.transform,r.bounds,r.nodata,flush=True)
        for j in (15,25,37,55):
            a=r.read(j)
            print(j,round(w[j-1],2),np.percentile(a[np.isfinite(a)&(a!=-9999)],[0,1,25,50,90,99,100]).round(5))
def prepare():
    import csv
    from shapely.geometry import Polygon
    from algorithms.hyperspectral_cva.inference import prepare_inputs
    scenes=[extract(key) for key in DAYS]
    source_rows=list(csv.DictReader((D/"data/geo/av_files.txt").open()))
    tag="pair2018"
    directory=pack(code("hyper","test",tag))
    m=fixture(15);m["band_policy"]["exclude_band_ids"]=[]
    m["source"]=dict(kind="public_airborne_L2",real_scene=True,product="AVIRIS Classic corrected reflectance v1k1",ground_truth=None,
       note="Float32 reflectance, no DN conversion, ENVI BBL, channels 10–30 before detector overlap. No external cloud or registration QA. Exclude non-physical and nodata samples. Resample both on the same 8 m UTM grid.")
    coverage=[];spectra=[];meta=[]
    bands=list(range(10,31))
    for key,path in zip(DAYS,scenes):
        record=next(r for r in source_rows if r["Name"]==key)
        with rio.open(path) as r:
            assert r.crs.to_epsg()==32611 and r.count==224 and set(r.dtypes)=={"float32"}
            footprint=Polygon([r.transform*(x,y) for x,y in [(0,0),(r.width,0),(r.width,r.height),(0,r.height)]])
            x,y=transform(4326,32611,[float(record["Lon"+str(i)]) for i in range(1,5)],[float(record["Lat"+str(i)]) for i in range(1,5)])
            published=Polygon(zip(x,y))
            assert footprint.intersection(published).area/footprint.union(published).area>.94
            coverage.append(footprint)
            meta.append(dict(key=key,date=datetime.datetime.strptime(key[1:7],"%y%m%d").date().isoformat(),url=load(path.parent/"header")["url"],
               source=sha(path.parent/(key+".tar.gz")),envi=sha(path),hdr=sha(str(path)+".hdr"),crs=r.crs.to_string(),transform=list(r.transform)))
        w,f,ok=header(path)
        spectra.append(np.column_stack([w,f,ok])[np.array(bands)-1])
    assert np.allclose(spectra[0],spectra[1],atol=1.e-7,rtol=0) and np.all(np.diff(spectra[0][:,0])>0)
    assert spectra[0][:,2].all()
    common=coverage[0].intersection(coverage[1])
    center=common.centroid
    transform0=rio.transform.from_origin(round(center.x/8)*8-384,round(center.y/8)*8+384,8,8)
    grid=dict(width=96,height=96,crs="EPSG:32611",transform=transform0)
    window=Polygon([transform0*(x,y) for x,y in [(0,0),(96,0),(96,96),(0,96)]])
    assert common.contains(window)
    valid=[]
    for pos,(phase,path) in enumerate(zip(("before","after"),scenes)):
        tif=directory/(phase+".tif")
        specs=[];outs=[]
        with rio.open(path) as r:
            for j,(band,(w,f,ok)) in enumerate(zip(bands,spectra[pos]),1):
                a=r.read(band)
                v=np.isfinite(a)&(a>=-.1)&(a<=1.5)
                assert .001<np.median(a[v])<1 and v.mean()>.15
                b=np.full((96,96),-9999,np.float32)
                reproject(np.where(v,a,-9999).astype("f"),b,src_crs=r.crs,src_transform=r.transform,
                        src_nodata=-9999,dst_crs=grid["crs"],dst_transform=transform0,dst_nodata=-9999,resampling=Resampling.bilinear)
                outs.append(b)
                specs.append(dict(path=str(tif),band=j,band_id=f"AV{band:03d}",wavelength_nm=float(w),fwhm_nm=float(f),
                                  scale=1.,offset=0.,unit="surface_reflectance",good_band=bool(ok)))
        cube=np.stack(outs);qa=(np.isfinite(cube)&(cube>=-.1)&(cube<=1.5)).all(0)
        valid.append(qa)
        save_tiff(tif,cube,grid,-9999,["HS_"+s["band_id"] for s in specs])
        m[phase]=dict(date=meta[pos]["date"],sensor="AVIRIS Classic",sensor_type="hyperspectral",processing_level="surface_reflectance",
                radiometric_harmonization_id="AVIRIS-Classic-corr-v1k1-f32",bands=specs,valid_mask=validfile(directory/(phase+"-valid.tif"),qa,grid))
    assert (valid[0]&valid[1]).mean()>.5
    row=archive("hyper",tag,m)
    live=prepare_inputs(row["paths"]["manifest"])
    assert len(live["retained_bands"])==len(bands) and np.array_equal(live["valid"],valid[0]&valid[1])
    save(D/"protocol/hyper-sampling.json",dict(sources=meta,window=list(transform0),valid=int(live["valid"].sum()),bands=bands))
    save(D/"protocol/hyper.json",[row])
    print("real AVIRIS",len(bands),int(live["valid"].sum()),"joint, originally co-gridded from ENVI map info")
if __name__=="__main__":
    if len(sys.argv)>1:
        for k in sys.argv[1:]:examine(DAYS[int(k)])
    else:prepare()
