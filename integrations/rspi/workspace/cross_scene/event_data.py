"""Only obtain the public split metadata and event inventory for labelled checks."""
from sources import *
burn="ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars"
rev="a3f2c410e45b8ac7417976614528a872f024d831"
def landslides():
    root=DATA/"inventory"
    meta=get("slide")
    for f in meta["files"]:
        name=f["key"]
        if name not in ("Masks.rar","Readme1.txt"):continue
        url=f["links"]["self"]
        assert url=="https://zenodo.org/api/records/17853584/files/"+name+"/content"
        dest=root/name
        try:transfer(url,dest,f['size'],retries=2)
        except Exception:transfer(url.replace("/api/","/").removesuffix("/content")+"?download=1",dest,f["size"])
        assert f["checksum"]=="md5:"+hashlib.md5(dest.read_bytes()).hexdigest()
        print(name,sha(dest))
    with (root/"emilia.tmp").open("wb") as f:
        p=subprocess.run(["/usr/bin/tar","-xOf",str(root/"Masks.rar"),"Masks/Emilia.tif"],stderr=subprocess.PIPE,stdout=f)
    if p.returncode or not 1000<(root/"emilia.tmp").stat().st_size<100000000:raise ValueError(p.stderr[:200])
    (root/"emilia.tmp").replace(root/"Emilia.tif")
    print("Emilia.tif",sha(root/"Emilia.tif"))
def lookup():
    p=transfer("https://huggingface.co/api/models/"+burn+"/tree/"+rev+"/splits",DATA/"burn/index.json")
    print([(v["path"],v["size"])for v in json.loads(p.read_text())][:15])
def splits():
    hashes=dict(train="f1dca5c488c7a7451f3aa82f20677c18b3b22a2d96b59d68215494e3dba6f393",
          val="50a98be7974a2fec73af62b5f54063d938bcfe93cd9802b90eb33eb78f4d7f3e",
          test="c61ddcb5a434da3f5e63edd7c87549af104c6cc69345876a8ed770844bab1788")
    info=json.loads((DATA/"burn/index.json").read_text());sets=[]
    for role,h in hashes.items():
        e=next(v for v in info if v["path"].endswith("/"+role+".txt"))
        p=transfer("https://huggingface.co/"+burn+"/resolve/"+rev+"/"+e["path"],DATA/"burn"/("model-"+role+".txt"),e["size"])
        assert sha(p)==h
        ids=set(p.read_text().splitlines());assert all(not ids&k for k in sets)
        print(role,len(ids),flush=True);sets.append(ids)
    linked("burn","hls_burn_scars.tar.gz","4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6",step=4*2**20)
if __name__=="__main__":
    import subprocess
    {"inventory":landslides,"lookup":lookup,"burn":splits}[sys.argv[1]]()
