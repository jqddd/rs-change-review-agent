"""Add the final HLS split without resampling any of the 374 previously sealed cases."""
from seal_tasks import *
from mcp_services.cross_scene.live_bridge import field_names
def main():
    p=D/"protocol";g=("flood","burn","slide","urban")
    seal("geoall","local",g)
    a=load(p/"extended.entries.json");b=load(p/"geoall.entries.json");q=load(p/"geoall.answers.json")
    old=load(p/"extended.answers.json")
    check(len(a)==374 and len(b)==len(q)==494 and all(v==b[k] and old[k]==q[k] for k,v in a.items()),"original samples drift")
    check(all(q[k]["domain"]=="burn" for k in set(b)-set(a)),"new rows other than author split")
    order=sorted(b,key=mixed_key)
    changes=sum(q[i]["task"]!=q[j]["task"] for i,j in zip(order,order[1:]))
    targets={t["target"] for t in q.values()}
    for k,row in b.items():
        check(not targets.intersection(row["pins"]) and set(row["inputs"])=={"manifest"},"held-out files in published inputs")
        check(not any(x in json.dumps(field_names(row["inputs"])) for x in ("target","ground_truth","label","/Users/")),"evaluation fields")
    check(changes>170 and all(not row["controls"] for row in b.values()),"sensor mix")
    print("Sensor inputs identical for previous entries",len(a),"total",len(b),"switches",changes)
if __name__=="__main__":main()
