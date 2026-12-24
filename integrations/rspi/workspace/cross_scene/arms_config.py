"""Seal input-only manifests for RSPi's validation and comparative arms."""
from setup_tools import *
from mcp_services.cross_scene.arms import native,qsha
from PIL import Image
from mcp_services.cross_scene.pipeline import check,safe_name
def protocol(domain,split):
    n=192 if split=="val" else 512
    return load(D/"protocol"/f"{domain}-256-{split}-{n}.json")
def signature(row):
    digest=hashlib.sha256()
    for role in ["before","after"]:
        p=Path(row["paths"][role])
        assert sha(p)==row["hashes"][role]
        with Image.open(p) as im:
            assert im.size==(256,256) and im.mode=="RGB"
            digest.update(im.tobytes())
    return digest.hexdigest()
def seal(name,phase,domains):
    safe_name(name)
    assert phase in ("validation","test")
    split="val" if phase=="validation" else "test"
    target=D/f"protocol/{name}.arm.json"
    if target.exists():raise ValueError("frozen name in use")
    tests={};val={};drop=[]
    signatures={};stats={}
    for domain in domains:
        for item in protocol(domain,"test"):
            sig=signature(item)
            tests[item["id"]]=item;signatures[sig]=signatures.get(sig,0)+1
    for domain in domains:
        for item in protocol(domain,"val"):
            if signature(item) in signatures:drop.append(item["id"]);continue
            val[item["id"]]=item
    assert not set(tests)&set(val)
    rows=val if split=="val" else tests
    items=[]
    for k,r in sorted(rows.items(),key=lambda t:qsha([t[0],"order"])):
        assert r["split"]==split and r["size"]==256
        items.append(dict(id=k,hashes={j:r["hashes"][j] for j in ("before","after")}))
    code=[S/"mcp_services/cross_scene"/(n+".py") for n in ("router","pipeline","arms")]
    code.extend([D/"protocol/BUILDINGS.md",D/"PROTOCOL.md",D/"arms_config.py",ROOT/"workbench/deployment.json"])
    doc=dict(phase=phase,code={str(p):sha(p) for p in code},services=qsha(native()),items=items)
    if split=="test":doc.update(memory=sha(D/"reference/main.json"),locked=sha(D/"reference/choices.json"))
    save(D/f"protocol/{name}.keys.json",dict(domains=domains,repeated_test_inputs=sum(c-1 for c in signatures.values()),excluded_validation=drop,labels=rows))
    save(target,doc)
    print(name,sha(target),len(items),"excluded",len(drop),"repeated test pairs",len(tests)-len(signatures))
if __name__=="__main__":seal(sys.argv[1],sys.argv[2],sys.argv[3:])
