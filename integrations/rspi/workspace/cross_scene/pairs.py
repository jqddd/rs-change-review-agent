"""Reconstruct native pairs without interpolating RGB images. Targets are kept outside execution inputs."""
from setup_tools import *
from geo_sources import PUB,choose,pair_index,DATA
from PIL import Image
import io,zipfile,zlib,re,numpy as np
from functools import lru_cache
VALAIS=D.parents[1]/"scene-c-reference-20261223/local/valais"
def read(blob,rgb=False):
    with Image.open(io.BytesIO(blob)) as im:
        if im.width>2048 or im.height>2048 or min(im.size)<48:raise ValueError(im.size)
        a=np.asarray(im.convert('RGB') if rgb else im).copy()
        if rgb and im.mode not in ('RGB','RGBA'):raise ValueError(im.mode)
        return a
def binary(a):
    if a.ndim==3:a=a[:,:,:3].max(axis=-1)
    if not np.isin(a,(0,1,255)).all():raise ValueError("unexpected binary labels "+str(np.unique(a)[:12]))
    return np.uint8(a!=0)
def ref_order(keys,dataset):
    return sorted(keys,key=lambda k:hashlib.sha256(json.dumps(['labelled-test-v1',dataset,k],ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
def stream(domain,split,n,whole=False):
    assert split in ("test","val")
    if domain in ("whu","s2"):
        _,_,groups=pair_index(domain);idx=groups[split]
        if split=="test":
            names=ref_order(idx,"s2looking" if domain=="s2" else domain)
            if domain=="s2":names=names[:48]
            files={k:[PUB/domain/f"{i:05d}-{r}.raw" for r in ("before","after","label")] for i,k in enumerate(names)}
            names=choose(names,domain+"-evaluation",n)
        else:
            names=choose(idx,domain+"-reference",n)
            files={k:[DATA/(domain+"_ref")/f"{k}-{i}.raw" for i in range(3)] for k in names}
        for k in names:
            blobs=[f.read_bytes() for f in files[k]]
            if not all(zlib.crc32(blob)==info.CRC for blob,info in zip(blobs,idx[k])):raise ValueError("test CRC")
            yield k,read(blobs[0],True),read(blobs[1],True),binary(read(blobs[2]))
    elif domain in ("levir","valais"):
        fl=(PUB/"levir_test.zip" if split=="test" else D.parents[1]/"review-gain-20261222/data/levir_val.zip") if domain=="levir" else VALAIS/(split+".zip")
        with zipfile.ZipFile(fl) as z:
            roots=("A/","B/","label/") if domain=="levir" else tuple(f"{split}/{k}/" for k in ("2017","2023","labels"))
            names=[k[len(roots[0]):] for k in z.namelist() if k.startswith(roots[0]) and k.endswith((".png",".tif"))]
            if not names:raise ValueError(str(fl))
            if domain=="levir" and not whole:
                order=choose(names,domain+"-"+split,(n+15)//16)
            else:order=choose(names,domain+"-"+split,n)
            for k in order:
                a,b,l=(read(z.read(q+k),i<2) for i,q in enumerate(roots))
                if domain=="valais":
                    if l.ndim!=2 or not np.isin(l,[0,1,255]).all():raise ValueError("valais label format")
                    yield k,a,b,l.astype("u1")
                elif whole:yield k,a,b,np.uint8(l>=128)
                else:
                    l=np.uint8(l>=128)
                    for i in range(16):
                        y,x=divmod(i,4);sl=np.s_[256*y:256*y+256,256*x:256*x+256]
                        yield k+"#"+str(i),a[sl],b[sl],binary(l[sl])
    elif domain in ("road","second","forest"):
        root,roles,ext={"road":("road/dataset_samples",("T1","T2","Label"),".tif"),
                        "second":("second",("T1","T2","GT_CD"),".png"),
                        "forest":("forest/images/test",("A","B","label"),".png")}[domain]
        assert split=="test"
        if domain=="second":
            ids={Path(x).stem for x in (DATA/root/"test.txt").read_text().split()}
            names=[k+ext for k in choose(ids,"SECOND",n)]
        elif domain=="forest":
            from sources import get
            names=choose({Path(r["path"]).name for r in get("forest") if r["path"].startswith("images/test/A/") and r["path"].endswith(ext)},"forest",(n+3)//4)
        else:names=choose([p.name for p in (DATA/root/roles[0]).glob("*"+ext)],domain,n)
        for k in names:
            a,b,l=(read((DATA/root/r/k).read_bytes(),i<2) for i,r in enumerate(roles))
            if domain=="forest":
                assert a.shape==b.shape==(512,512,3)
                l=binary(l)
                for j in range(4):
                    y,x=divmod(j,2);sl=np.s_[y*256:y*256+256,x*256:x*256+256]
                    yield k+"#"+str(j),a[sl],b[sl],l[sl]
                continue
            if domain=="road":l=np.uint8(l[:,:,:3].max(axis=-1)>0)
            else:l=binary(l)
            yield k,a,b,l
    elif domain in ("dsifn","clcd","sysu","egy"):
        import pyarrow.parquet as pq
        if domain=="egy":path=DATA/f"egy_{split}.parquet"
        else:
            assert split=="test"
            path=next((DATA/domain).glob("*.parquet"))
        if domain=="clcd":
            from scripts.prepare_clcd_cropped_pairs import read_rows,assemble,ROLES
            rows=read_rows(path,120)
            for k in choose(range(120),"clcd",n):
                a,b,l=[assemble([read(rows[4*k+i][r]['bytes'],j<2) for i in range(4)]) for j,r in enumerate(ROLES)]
                yield str(k),a,b,binary(l)
        else:
            t=pq.ParquetFile(path)
            names=t.schema_arrow.names
            roles=next((v for v in (("imageA","imageB","label"),("t1_image","t2_image","change_mask"),("image1","image2","label"),("before","after","label"),("A","B","label")) if set(v)<=set(names)),None)
            if not roles:raise ValueError(str(names))
            ids=choose(range(t.metadata.num_rows),domain+"-"+split,n)
            ix=0;selected={}
            for batch in t.iter_batches(batch_size=16,columns=roles):
                for r in batch.to_pylist():
                    if ix in ids:
                        a,b,l=(read(r[key]["bytes"],j<2) for j,key in enumerate(roles))
                        selected[ix]=(str(ix),a,b,binary(l))
                    ix+=1
                if len(selected)==len(ids):break
            for ix in ids:yield selected[ix]
    else:raise KeyError(domain)
def code(domain,split,key):
    return "K"+hashlib.sha256(("workbench-routes/1/"+domain+"/"+split+"/"+key).encode()).hexdigest()[:12]
def store_pair(domain,split,rec,size=256):
    key,a,b,l=rec
    if a.shape!=b.shape or a.shape[:2]!=l.shape or a.shape!=(size,size,3) or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        raise ValueError((domain,a.shape,b.shape,l.shape))
    id=code(domain,split,key)
    dest=D/"pool"/id
    dest.mkdir(parents=True,exist_ok=True)
    paths={};hashes={}
    for k,v in (("before",a),("after",b),("target",l)):
        f=(D/"answers"/(id+".png")) if k=="target" else dest/(k+".png")
        f.parent.mkdir(exist_ok=True)
        buf=io.BytesIO();Image.fromarray(v).save(buf,format="PNG",compress_level=2)
        if f.exists():
            if f.read_bytes()!=buf.getvalue():raise ValueError("input drift "+id)
        else:f.write_bytes(buf.getvalue())
        paths[k]=str(f)
        hashes[k]=sha(f)
    return dict(id=id,domain=domain,key=key,parent=key.split("#")[0],size=size,split=split,paths=paths,hashes=hashes)
def materialize(domain,split,n,whole=False):
    size=1024 if domain=="s2" or whole else 512 if domain in ("dsifn","clcd","second") else 256
    rows=[]
    for row in stream(domain,split,n,whole=whole):
        rows.append(store_pair(domain,split,row,size))
        if len(rows)>=n:break
    if len(rows)!=n:raise ValueError((domain,split,n,len(rows)))
    path=D/"protocol"/f"{domain}-{size}-{split}-{n}.json"
    save(path,rows)
    print(path.name,sha(path)[:14],flush=True)
    return rows
if __name__=="__main__":
    import traceback
    errors=[]
    for spec in sys.argv[1:]:
        domain,split,n,*more=spec.split(",")
        try:materialize(domain,split,int(n),bool(more))
        except Exception:traceback.print_exc();errors.append(spec)
    if errors:sys.exit(str(errors))
