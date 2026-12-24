"""Find a fully observed 256 window on real optical inputs. Do not synthesize valid pixels."""
from native_cases import *
def build():
    item=load(D/"protocol/damage.json")[0]
    m=load(item['paths']['manifest'])
    phases=["before","after"]
    usable=[]
    for phase in phases:
        with rio.open(m[phase]['valid_mask']) as mask:usable.append(mask.read(1)==1)
    joint=np.logical_and(*usable)
    # Fixed nearest-to-centre order, no label or prediction inspection.
    options=sorted([(i,j) for i in range(0,769,64) for j in range(0,769,64)],key=lambda z:((z[0]-384)**2+(z[1]-384)**2,z))
    i,j=next((i,j) for i,j in options if joint[i:i+256,j:j+256].all())
    key=item['key']+f":{i}.{j}"
    window=rio.windows.Window(j,i,256,256)
    result=fixture(18)
    out=pack(code("open_clear","test",key))
    result["source"]=dict(m['source'],row=i,col=j,shape=[256,256],policy="first complete joint observation by centre distance")
    for role in phases:
        with rio.open(m[role]['path']) as r:
            grid=dict(width=256,height=256,transform=r.window_transform(window),crs=r.crs)
            rgb=r.read(window=window)
        dest=out/(role+".tif");save_tiff(dest,rgb,grid,None,["R","G","B"])
        v=validfile(out/(role+"-valid.tif"),joint[i:i+256,j:j+256],grid)
        result[role].update(date=m[role]['date'],path=str(dest),valid_mask=v)
    save(D/"protocol/open_clear.json",[archive("open_clear",key,result)])
    local=load(BASE/"t18/point_manifest.json")
    print("Fully observed native 256",i,j,local["point"])
    result['point']=local['point']
    save(D/"protocol/open_point.json",[archive("open_point",key,result)])
if __name__=="__main__":build()
