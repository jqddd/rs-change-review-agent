"""A second real workbench pass on the same heterogeneous observations."""
from seal_tasks import *
def seal_rule():
    p=D/"protocol"
    cfg=load(p/"geoall.job.json")
    check(not cfg["fixed"] and cfg["mode"]=="local" and cfg["count"]==494,"wrong sensor input")
    for ext,f in (("entries","entries"),("answers","evidence_key")):
        src=p/("geoall."+ext+".json")
        check(sha(src)==cfg[f],"sensor origin mismatch")
        dest=p/("georule."+ext+".json");save_new(dest,load(src))
        check(sha(dest)==cfg[f],"input divergence")
    cfg["mode"]="rules"
    for code in (Path(__file__).resolve(),p/"SENSORS.md"):cfg["code"][str(code)]=sha(code)
    doc=p/"georule.job.json";save_new(doc,cfg)
    print("georule",cfg["count"],sha(doc))
if __name__=="__main__":seal_rule()
