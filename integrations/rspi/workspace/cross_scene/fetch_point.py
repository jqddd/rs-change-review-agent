"""Retrieve only the first two authenticated HKSCD point clouds. No archive paths are extracted."""
from fetch_public import *
root=D/"data/point"
size=505969416
url="https://ndownloader.figshare.com/files/62819608"
def var(buf,i):
    total=0
    for k in range(10):
        b=buf[i];i+=1
        total|=(b&127)<<(7*k)
        if not (b&128):return total,i
    raise ValueError("bad RAR5 variable")
def file_length(offset,n):
    data=transfer(url,root/str(offset),size,offset,offset+2047).read_bytes()
    if not offset:assert data[:8]==b"Rar!\x1a\x07\x01\x00"
    k=8 if offset==0 else 0
    for j in range(2):
        count,pos=var(data,k+4)
        end=pos+count
        kind,pos=var(data,pos)
        if kind==1:k=end;continue
        flags,pos=var(data,pos)
        assert kind==2 and flags&2
        if flags&1:_,pos=var(data,pos)
        compressed,pos=var(data,pos)
        assert f"Test/11-NE-12B/pointCloud{n}.ply".encode() in data[k:end] and 1_000_000<compressed<160_000_000
        return offset+end+compressed
    raise ValueError("no entry")
def prepare():
    end=file_length(file_length(0,0),1)
    print("selected bytes",end,flush=True)
    ranges=list(range(0,end,1048576))
    def getblock(i):
        return transfer(url,root/f"part-{i}",size,i,min(i+1048576,end)-1)
    collect("point",ranges,getblock,3)
    arc=root/"two.rar"
    with arc.open("wb") as target:
        for a in ranges:shutil.copyfileobj(getblock(a).open("rb"),target)
        # libarchive needs the next block's header to flush the tail of the last member.
        extra=transfer(url,root/"next_header",size,end,end+65535)
        target.write(extra.read_bytes())
    for i,key in enumerate(["93bc5a1944f731bd3bbfa4651377608ef8d85e8036daa1b599f76b81bb62692d","db758e95a56268a29d42aec0634af28f126f6dbb0c3fe887c6bb98fae2cb4727"]):
        out=root/f"pointCloud{i}.ply"
        with out.open("wb") as stream:
            p=subprocess.run(["/usr/bin/tar","-xOf",str(arc),f"Test/11-NE-12B/pointCloud{i}.ply"],stdout=stream,stderr=subprocess.PIPE)
        print(out.name,out.stat().st_size,sha(out),p.stderr[:110],flush=True)
        if sha(out)!=key:raise ValueError("unexpected point data")
if __name__=="__main__":prepare()
