"""Prepare only real, documented metadata. Source masks and reference labels stay disjoint."""
from setup_tools import *
from pairs import code,read
from scripts.evaluate_bbunet_events import save_tiff
import rasterio as rio,numpy as np,datetime,re,zipfile,io,warnings,copy
from rasterio.warp import transform,calculate_default_transform,reproject,Resampling
from PIL import Image
BASE=MAC/"RS-Dataset/mcp-smoke"
def fixture(t):
    d=BASE/f"t{t:02d}"
    m=load(d/"analysis_manifest.json")
    m["policy_path"]=str((d/m["policy_path"]).resolve())
    assert Path(m["policy_path"]).is_file()
    return m
def pack(id):
    root=D/"pool"/id
    root.mkdir(exist_ok=True,parents=True)
    return root
def archive(domain,key,m,truth=None):
    id=code(domain,"test",key)
    root=pack(id);path=root/"request.json"
    save(path,m)
    row=dict(id=id,domain=domain,key=key,paths={"manifest":str(path)},hashes={"manifest":sha(path)})
    if truth is not None:
        target=D/"answers"/(id+".png")
        target.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(truth.astype("u1")).save(target)
        row['paths']['target']=str(target);row["hashes"]["target"]=sha(target)
    return row
def validfile(path,valid,g):
    save_tiff(path,valid.astype("u1"),g)
    return str(path)
def inside(x,y,ring):
    return sum((a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0] for a,b in zip(ring,ring[1:]))%2==1
def kuro():
    from scripts.evaluate_kuro_siwo_coverage import prefix_examples
    src=D/"data/kuro/prefix.tar"
    assert sha(src)=="dd24140de51e5f2ec95ca8f091df8533459e13f62ec3fef6c4f0b009202f56ff"
    gdoc=(D/"data/geo/grd.xml").read_text()
    assert all(t in gdoc for t in ("3857","<outputImageScaleInDb>false","<outputSigmaBand>true","<operator>Terrain-Correction"))
    records=[]
    for i in range(3):
        items=load(D/f"data/geo/s1_{i}.txt")['features'];assert len(items)==1
        records.append(items[0])
    groups={"kuro":[],"radar":[]}
    for key,fields in prefix_examples(src):
        info=fields["info.json"]
        ring=np.array([float(x) for x in re.findall(r"-?\d+\.?\d*",info["geom"])]).reshape(-1,2)
        x,y=ring.min(0);u,v=ring.max(0)
        assert u-x==2240 and v-y==2240
        lon,lat=transform(3857,4326,ring[:,0],ring[:,1])
        g=dict(width=224,height=224,transform=rio.transform.from_origin(x,v,10,10),crs="EPSG:3857")
        status=fields["valid_mask.npy"][0]==1
        assert status.shape==(224,224) and status.any()
        track={r['properties']['pathNumber'] for r in records}
        assert len(track)==1 and len({r['properties']['flightDirection'] for r in records})==1
        for r in records:
            assert r["geometry"]["type"]=="Polygon" and all(inside(t,h,r["geometry"]["coordinates"][0]) for t,h in zip(lon,lat))
        prep=dict(kind="public_test_subset",version="Kuro Siwo GRD",radar_source="single ASF GRD_HD match by date, track and complete footprint; not checked by UUID",grid_id=info['grid_id'])
        m=dict(schema_version="0.1",task="floodvit_sar",source=prep,aligned=True)
        t=fixture(12);t["source"]=prep
        roots={k:pack(code(k,"test",key)) for k in groups}
        for i,(dest,field,rank,order) in enumerate([("pre_event_1","sec1","SL1",1),("pre_event_2","sec2","SL2",0),("post_event","flood","MS1",2)]):
            props=records[order]["properties"];date=info["sources"][rank]["source_date"]
            assert props["startTime"][:10]==date and props["sceneName"].startswith("S1A_IW_GRDH_1SDV_") and info["sources"][rank]["coverage"]==100.
            bands=np.concatenate([fields[field+"_"+b+".npy"] for b in ("vv","vh")])
            mask=status&np.isfinite(bands).all(0)&(bands>0).all(0)
            a=dict(orbit_direction=props["flightDirection"],relative_orbit=props["pathNumber"],geometry_id=info["grid_id"],date=date,sensor="Sentinel-1")
            p=roots["kuro"]/(str(i)+".tif")
            save_tiff(p,bands,g,None,["VV","VH"])
            m[dest]=dict(**a,path=str(p),bands=[1,2],valid_mask=validfile(p.with_name(str(i)+"-valid.tif"),mask,g),
                    product="GRD",unit="sigma0_linear_power",preprocessing_profile="kuro_siwo_grd",band_ids=["VV","VH"])
            if i!=1:
                k="before" if i==0 else "after";q=roots["radar"]/(k+".tif")
                save_tiff(q,bands[0],g,None,["VV"])
                t[k].update(**a,path=str(q),valid_mask=validfile(q.with_name(k+"-valid.tif"),mask,g),
                       units="linear_power",source_id=props["sceneName"])
        label=fields['mask.npy'][0]
        assert np.isin(label,[0,1,2,3]).all()
        groups["kuro"].append(archive("kuro",key,m,np.where(status&(label!=3),label==2,255)))
        groups["radar"].append(archive("radar",key,t))
    for group,rows in groups.items():
        save(D/"protocol"/(group+".json"),rows)
        print(group,len(rows),flush=True)
def oscd():
    root=D/"data/oscd"
    assert sha(root/"labels.zip")=="2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d"
    rows=[]
    for k in ["brasilia","saclay_w","norcia"]:
        d=root/k
        tag=code("oscd","test",k);out=pack(tag)
        dates=[datetime.datetime.strptime(v,"%Y%m%d").date().isoformat() for v in re.findall(r"(\d{8})",(d/"dates.txt").read_text())]
        assert len(dates)==2 and dates[0]<dates[1]
        m=fixture(14)
        m["source"]=dict(kind="public_test",provider="OSCD",note="Original paired rectified context on the first date's B04 extent, reprojected together to a common 10 m UTM grid. Nonzero DN validity, no separate cloud mask.")
        m["normalization_context"]["scene_id"]=tag
        with rio.open(d/"imgs_1_red.tif") as r:
            left,bottom,right,top=r.bounds;before=r.read(1)
            src=dict(src_crs=r.crs,src_transform=r.transform)
            zone=int(((left+right)/2+180)//6)+1
            epsg=(32600 if top>0 else 32700)+zone
            tr,w,h=calculate_default_transform(r.crs,epsg,r.width,r.height,*r.bounds,resolution=10.)
            grid=dict(width=w,height=h,crs=f"EPSG:{epsg}",transform=tr)
        assert w*h<1048576 and min(w,h)>=96
        row=(h-96)//2;col=(w-96)//2
        m["window"]=dict(row_off=row,col_off=col,width=96,height=96)
        def project(a,label=False):
            result=np.full((h,w),255 if label else 0,a.dtype)
            assert a.shape==before.shape
            reproject(a,result,**src,dst_crs=grid['crs'],dst_transform=tr,src_nodata=255 if label else 0,
                      dst_nodata=255 if label else 0,resampling=Resampling.nearest if label else Resampling.bilinear)
            return result
        for i,phase in enumerate(["before","after"],1):
            path=out/(phase+".tif")
            a=m[phase]
            stack=[]
            for band in a["bands"]:
                b=band["band_name"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",category=rio.errors.NotGeoreferencedWarning)
                    with rio.open(d/f"imgs_{i}_rect"/(b+".tif")) as r:val=r.read(1)
                if i==1 and b=="B04":assert np.array_equal(before,val)
                stack.append(project(val))
                band.update(path=str(path),scale=.0001,offset=0)
            cube=np.stack(stack)
            save_tiff(path,cube,grid,0,[b["band_name"] for b in a['bands']])
            a.update(valid_mask=validfile(out/(phase+"-valid.tif"),(cube>0).all(0),grid),date=dates[i-1])
        with zipfile.ZipFile(root/"labels.zip") as z:
            member=next(q for q in z.namelist() if q.endswith("/"+k+"-cm.tif"))
            labels=read(z.read(member))
        if np.isin(labels,[1,2]).all():l=np.uint8(labels==2)
        elif np.isin(labels,[0,1,255]).all():l=np.uint8(labels!=0)
        else:raise ValueError(np.unique(labels))
        target=project(l,True)[row:row+96,col:col+96]
        rows.append(archive("oscd",k,m,target))
        print(k,dates,grid["crs"],h,w,flush=True)
    save(D/"protocol/oscd.json",rows)
def optical():
    root=D/"data/geo"
    for k,name,t in [("burn","burn",9),("burn","open",18),("slides","slides",10)]:
        d=root/k
        if not (d/'observations.json').exists():continue
        info=load(d/"observations.json")
        m=fixture(t);m["source"]=dict(kind="public_satellite_pair",info=info,valid_rule="SCL 4/5/6 and finite reflectance",authoritative_labels=False)
        if t==18:m['source']['display_conversion']="RGB = round(clip(L2A_reflectance * 255 / 0.30,0,255))"
        if t==10:
            m['event_date']="2023-05-01"
            m['terrain']['valid_mask']=str(d/"terrain-valid.tif")
            for band in ("elevation","slope","aspect"):m['terrain'][band]['path']=str(d/"terrain.tif")
        for phase,p in [("before","pre"),("after","post")]:
            o=m[phase];o.update(date=info[p]['date'],valid_mask=str(d/(p+"-valid.tif")))
            if t==18:o["path"]=str(d/(p+"-rgb.tif"))
            else:
                for band in (o["bands"] if t==10 else [o["nir"],o["swir2"]]):
                    b={"B8":"B08"}.get(band["band_name"],band["band_name"])
                    band.update(path=str(d/(p+".tif")),band=info["names"].index(b)+1,scale=1.,offset=0.)
        row=archive(name,k,m);save(D/"protocol"/(name+".json"),[row])
        print(name,info["coverage"],flush=True)
if __name__=="__main__":
    import traceback
    errors=[]
    for func in sys.argv[1:]:
        try:{"kuro":kuro,"oscd":oscd,"optical":optical}[func]()
        except Exception:traceback.print_exc();errors.append(func)
    if errors:sys.exit(str(errors))
