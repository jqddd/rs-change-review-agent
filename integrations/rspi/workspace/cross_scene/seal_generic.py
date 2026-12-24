"""Seal a single-question ablation with the same images and order as the primary job."""
from seal_tasks import *
Q="请比较这两期图像，用一张二值掩膜标出所有地表变化的范围，不需要地物类别。"
def freeze():
    p=D/"protocol"
    cfg=load(p/"mixedlocal.job.json")
    for key,source in (("entries","entries"),("answers","evidence_key")):
        f=p/f"mixedlocal.{key}.json"
        check(sha(f)==cfg[source],"primary job changed")
        data=load(f)
        if key=="entries":
            for entry in data.values():
                entry["question"]=Q
                validate(entry)
        dest=p/f"generic.{key}.json"
        save_new(dest,data)
        cfg[source]=sha(dest)
    for f in (Path(__file__),p/"ROBUSTNESS.md"):
        cfg["code"][str(f.resolve())]=sha(f)
    out=p/"generic.job.json"
    save_new(out,cfg)
    print(cfg["count"],sha(out))
if __name__=="__main__":freeze()
