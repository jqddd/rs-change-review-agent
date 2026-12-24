"""Independent inventory of the sealed batches, without running a predictor or opening any new label."""
from setup_tools import *
from PIL import Image
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json
from mcp_services.cross_scene.tasks import mixed_key,field_names,COMPETITORS,validate,check,pinned
from confirm_questions import PROMPTS
from mcp_services.cross_scene.followup import context,GUIDE
C=D/"confirmation"
def audit():
    release=load(pinned(C/"release.json",load(C/"locked.json")["release"]))
    check(set(release["monitoring"])=={"nextmix","nextprobe","nextagent","nextbase","nextcontrol"},"wrong workflows")
    filepaths=[Path(p) for p in release["files"]]
    for p,h in release["files"].items():pinned(Path(p),h)
    jobs={}
    for name,h in release["monitoring"].items():
        jobs[name]=load(pinned(D/f"protocol/{name}.job.json",h))
    ref=jobs["nextcontrol"]
    for n in ("nextbase","nextagent"):
        check(not jobs[n]["fixed"] and jobs[n]["mode"]=="local","route assignment")
        for k in ("entries","evidence_key","code","order","count","reset_after"):
            check(jobs[n][k]==ref[k],"changed "+k)
    check(ref["fixed"] and ref["mode"]=="rules","wrong control")
    check(jobs["nextbase"]["variant"]=="original" and jobs["nextagent"]["variant"]=="assisted","wrong research arms")
    for n in ("nextbase","nextagent","nextcontrol"):
        pinned(D/f"protocol/{n}.entries.json",ref["entries"])
        pinned(D/f"protocol/{n}.answers.json",ref["evidence_key"])
    first=load(D/"protocol/mixedlocal.entries.json");second=load(D/"protocol/geoall.entries.json")
    merged=load(pinned(D/"protocol/nextmix.entries.json",jobs["nextmix"]["entries"]))
    new=load(D/"protocol/nextagent.entries.json")
    check(merged==first|second and len(merged)==1087 and not set(merged)&set(new),"previous samples reused")
    check(ref["order"]==sorted(new,key=mixed_key) and jobs["nextmix"]["order"]==sorted(merged,key=mixed_key),"mixed order")
    earlier={v["question"] for v in merged.values()}
    novel={v["question"] for v in new.values()}
    check(len(novel)==50 and not novel&earlier and novel==set().union(*map(set,PROMPTS.values())),"wording mismatch")
    history=load(pinned(C/"history.json",jobs["nextagent"]["history"]))
    check(set(history["ids"])<=set(first),"mixed reference")
    frames=set()
    seen=Counter()
    for arm,bundle in (("first",first),("fresh",new)):
        for k,item in bundle.items():
            validate(item)
            check(field_names(item["inputs"])=={"provided":["image_after","image_before"]},"identifying field leaked")
            side=None
            for path in item["inputs"].values():
                src=Path(path)
                check(src.parent==D/"pool"/k and src.name in ("before.png","after.png"),"unguarded input")
                with Image.open(path) as im:
                    check(im.mode=="RGB" and im.width==im.height and im.width in COMPETITORS,"image shape")
                    need=im.width
                    check(side in (None,need),"different pair size")
                    side=need
                    h=hashlib.sha256(im.tobytes()).hexdigest()
                    check(h not in frames,"a frame was duplicated")
                    frames.add(h)
            check(item["controls"]==list(COMPETITORS[side]),"different models available")
            if arm=="fresh":seen[str(side)]+=1
    check(len(frames)==2*(len(first)+len(new)),"frame count")
    extra=("confirm_eval.py","confirm_math.py","test_confirm.py","confirm_lock.py","monitor_score.py","monitor_audit.py",
           "confirm_seal.py","confirm_publish.py","confirm_questions.py","protocol/FOLLOWUP.md","confirmation/history.json",
           "confirmation/gallery.json","confirmation/sources.json","confirmation/locked.json","confirmation/release.json")
    filehashes={s:sha(D/s) for s in extra}
    facts=dict(release=sha(C/"release.json"),jobs=release["monitoring"],inputs=ref["entries"],answers=ref["evidence_key"],
              files=filehashes,n=len(new),wordings=len(novel),frames=2*len(new),prior_frames=2*len(first),
              duplicate_frames=0,prior_requests=1087,overlap_requests=0,sizes=dict(seen),history_size=len(history["ids"]),
              order=hashlib.sha256("\n".join(ref["order"]).encode()).hexdigest())
    output=C/"analysis-lock.json"
    if output.exists():
        saved=load(output);saved.pop("utc")
        check(saved==facts,"frozen comparison drift")
    else:
        check(not any((D/f"logs/web-{m}.json").exists() for m in ("nextcontrol","nextmix","nextagent","nextbase")),"too late to seal")
        save(output,dict(utc=datetime.now(timezone.utc).isoformat(),**facts))
    print(facts["n"],facts["sizes"],"new wordings",facts["wordings"],"no repeated frames",len(frames),sha(output))
if __name__=="__main__":audit()
