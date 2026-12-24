"""Extra public checks. All labels remain outside the workbench input tree."""
from native_cases import *
from pairs import store_pair,binary
from more_sources import cities
from collections import Counter
from rasterio.windows import Window
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
def resize_forest():
    import cv2
    raw=D/"data/forest/images/test"
    source=load(D/"protocol/forest-256-test-332.json")
    names=list(dict.fromkeys(r["parent"] for r in source))
    assert len(names)==83
    rows=[]
    for k in names:
        arrays=[]
        for i,folder in enumerate(("A","B","label")):
            with Image.open(raw/folder/k) as f:values=np.asarray(f)
            if i==2:
                if values.ndim==3:
                    assert np.all(values==values[...,:1])
                    values=values[...,0]
                values=(values!=0).astype("u1")
            assert values.shape[:2]==(512,512)
            arrays.append(cv2.resize(values,(256,256),interpolation=cv2.INTER_LINEAR))
        rows.append(store_pair("forest_scaled","test",(k,*arrays)))
    save(D/"protocol/forest_scaled.json",rows);print("forest_scaled",len(rows))
def urban_city(k):
    source=D/"data/oscd";d=source/k
    m=fixture(14)
    dates=[datetime.datetime.strptime(v,"%Y%m%d").date().isoformat() for v in re.findall(r"(\d{8})",(d/"dates.txt").read_text())]
    assert len(dates)==2 and dates[0]<dates[1]
    scene=code("urban_context","test",k);out=pack(scene)
    m["normalization_context"]["scene_id"]=scene
    m["source"]=dict(kind="public_test",provider="OSCD",context="Paired rectified images, first-date B04 extent, reprojected on a common UTM 10m grid. Nonzero observations, no cloud correction.")
    with rio.open(d/"imgs_1_red.tif") as r:
        image=r.read(1)
        left,bottom,right,top=transform_bounds(r.crs,4326,*r.bounds)
        zone=int(((left+right)*.5+180)//6)+1
        epsg=(32600 if top+bottom>0 else 32700)+zone
        tr,w,h=calculate_default_transform(r.crs,epsg,r.width,r.height,*r.bounds,resolution=10.)
        src=dict(src_crs=r.crs,src_transform=r.transform)
    assert h*w<=1048576 and min(h,w)>=96
    grid=dict(width=w,height=h,crs=f"EPSG:{epsg}",transform=tr)
    def project(a,label=False):
        assert a.shape==image.shape
        nodata=255 if label else 0
        u=np.full((h,w),nodata,dtype=a.dtype)
        reproject(a,u,**src,dst_crs=grid["crs"],dst_transform=tr,src_nodata=nodata,dst_nodata=nodata,
           resampling=Resampling.nearest if label else Resampling.bilinear)
        return u
    valid=np.ones((h,w),bool)
    for phase,i in (("before",1),("after",2)):
        path=out/(phase+".tif")
        bands=m[phase]["bands"]
        stack=[]
        for band in bands:
            n=band["band_name"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",category=rio.errors.NotGeoreferencedWarning)
                with rio.open(d/f"imgs_{i}_rect"/(n+".tif")) as f:a=f.read(1)
            if i==1 and n=="B04":assert np.array_equal(image,a)
            stack.append(project(a));band.update(path=str(path),scale=.0001,offset=0.)
        data=np.stack(stack);qa=(data>0).all(axis=0)
        save_tiff(path,data,grid,0,[v["band_name"] for v in bands])
        m[phase].update(date=dates[i-1],valid_mask=validfile(out/(phase+"-valid.tif"),qa,grid))
        valid&=qa
    with zipfile.ZipFile(source/"labels.zip") as z:
        member=next(q for q in z.namelist() if q.endswith("/"+k+"-cm.tif"))
        labels=read(z.read(member))
    if np.isin(labels,[1,2]).all():a=np.uint8(labels==2)
    elif np.isin(labels,[0,1,255]).all():a=np.uint8(labels!=0)
    else:raise ValueError("unexpected labels")
    truth=project(a,True)
    rows=[];skipped=0
    for top in range((h%96)//2,h-95,96):
        for left in range((w%96)//2,w-95,96):
            y=slice(top,top+96);x=slice(left,left+96)
            if not valid[y,x].any():skipped+=1;continue
            key=f"{k}#{top}_{left}"
            m["window"]=dict(row_off=top,col_off=left,width=96,height=96)
            rows.append(archive("urban",key,m,truth[y,x]))
    print(k,w,h,len(rows),skipped,flush=True)
    return rows,dict(city=k,source_pixels=h*w,unusable=skipped,windows=len(rows),valid_pixels=int(valid.sum()))
def urban():
    verified=load(D/"data/oscd/checks.json");assert len(verified)==280
    for n,x in verified.items():assert sha(D/"data/oscd"/n)==x["sha256"]
    result=[];info=[]
    for k in cities():
        try:
            rows,stats=urban_city(k)
            result+=rows;info.append(stats)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            info.append(dict(city=k,error=type(exc).__name__+": "+str(exc)[:170]))
    save(D/"protocol/urban.json",result);save(D/"protocol/urban-sampling.json",info)
    print("urban",len(result),flush=True)
def floods():
    from scripts.evaluate_kuro_siwo_coverage import prefix_examples
    root=D/"data/kuro";src=root/"prefix128.tar"
    assert src.stat().st_size==128*2**20
    with src.open("rb") as stream:assert hashlib.sha256(stream.read(2**24)).hexdigest()=="dd24140de51e5f2ec95ca8f091df8533459e13f62ec3fef6c4f0b009202f56ff"
    first=load(D/"protocol/kuro.json")
    scenes=[load(D/f"data/geo/s1_{i}.txt")['features'][0] for i in range(3)]
    assert len({r["properties"]["pathNumber"] for r in scenes})==len({r["properties"]["flightDirection"] for r in scenes})==1
    phases=[("pre_event_1","sec1","SL1",1),("pre_event_2","sec2","SL2",0),("post_event","flood","MS1",2)]
    rows=[];rejects=[]
    for key,fields in prefix_examples(src):
        info=fields["info.json"]
        ring=np.array([float(x) for x in re.findall(r"-?\d+\.?\d*",info["geom"])]).reshape(-1,2)
        x,y=ring.min(0);u,v=ring.max(0)
        lon,lat=transform(3857,4326,ring[:,0],ring[:,1])
        if any(info['sources'][name]["source_date"]!=scenes[i]['properties']['startTime'][:10]
             or info['sources'][name]["coverage"]!=100. for _,_,name,i in phases):
            rejects.append([key,"time_or_coverage"]);continue
        if not all(inside(t,h,r["geometry"]["coordinates"][0]) for t,h in zip(lon,lat) for r in scenes):
            rejects.append([key,"outside_checked_footprint"]);continue
        status=fields["valid_mask.npy"][0]==1
        if not status.any():rejects.append([key,"no_valid_observations"]);continue
        assert u-x==2240 and v-y==2240 and status.shape==(224,224)
        g=dict(width=224,height=224,transform=from_origin(x,v,10,10),crs="EPSG:3857")
        m=load(first[0]["paths"]["manifest"]);m["source"]["grid_id"]=info["grid_id"]
        out=pack(code("flood","test",key))
        common=status.copy()
        for dest,field,name,i in phases:
            bands=np.concatenate([fields[field+"_"+b+".npy"] for b in ("vv","vh")])
            qa=status&np.isfinite(bands).all(0)&(bands>0).all(0)
            path=out/(dest+".tif")
            save_tiff(path,bands,g,None,["VV","VH"])
            m[dest].update(path=str(path),geometry_id=info["grid_id"],valid_mask=validfile(out/(dest+"-valid.tif"),qa,g))
            assert m[dest]["date"]==scenes[i]['properties']['startTime'][:10]
            common&=qa
        if not common.any():rejects.append([key,"no_joint_data"]);continue
        label=fields["mask.npy"][0];assert np.isin(label,[0,1,2,3]).all()
        rows.append(archive("flood",key,m,np.where(status&(label!=3),label==2,255)))
    save(D/"protocol/flood.json",rows)
    save(D/"protocol/flood-sampling.json",dict(prefix_sha256=sha(src),selected=len(rows),excluded=rejects))
    print("flood",len(rows),Counter(k for _,k in rejects))
if __name__=="__main__":
    for job in sys.argv[1:]:{"forest":resize_forest,"urban":urban,"flood":floods}[job]()
