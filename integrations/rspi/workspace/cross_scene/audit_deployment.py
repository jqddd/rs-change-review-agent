"""Read-only comparison of the two local trees and active Mac tools used by the RSPi project."""
from monitor_audit import *
import subprocess
import platform
def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
def tree(repo):
    data=git(repo,"ls-tree","-rz","HEAD","--","algorithms","mcp_services").strip("\0")
    return {r.split("\t",1)[1]:r.split("\t",1)[0].split()[2] for r in data.split("\0")}
def original_files():
    left=tree(S);right=tree(MAC)
    common=set(left)&set(right)
    changed=sorted(k for k in common if left[k]!=right[k])
    check(changed==["algorithms/domain_review.py","mcp_services/scene_review/server.py"],"detector revision changed")
    check(not git(S,"diff","--name-only","HEAD","--","algorithms"),"dirty model code in integration")
    check(not git(MAC,"diff","--name-only","HEAD","--","algorithms"),"dirty model code in deployment")
    hashes={}
    for k in sorted(common-set(changed)):
        x=sha(S/k);check(x==sha(MAC/k),"local service implementation changed "+k);hashes[k]=x
    check(not git(S,"diff","--name-only","HEAD","--","agent_framework/adaptive.py","agent_framework/tool_selection.py","agent_framework/mcp_bridge.py"),"principal planner change")
    return dict(common=len(common),identical=len(hashes),different=changed,
             sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
             mac_only=sorted(set(right)-set(left)),integration_only=sorted(set(left)-set(right)))
def verify_deploy():
    base=git(S,"rev-parse","HEAD");native=git(MAC,"rev-parse","HEAD")
    host=git(ROOT/"RSPi","rev-parse","HEAD")
    check(base.startswith("abe86ee") and native.startswith("413f8c5") and host.startswith("22e347e"),"different integration")
    check(not git(ROOT/"RSPi","status","--porcelain"),"RSPi host changes")
    for root in (S,MAC,ROOT/"RSPi"):git(root,"diff","--check")
    cross=original_files()
    audit=load(D/"discovery/audit.json")
    services1=load(pinned(D/"discovery/services.json",audit["config"]))
    tools1=load(pinned(D/"discovery/tools.json",audit["tools"]))
    check(not audit["errors"] and audit["count"]==len(tools1) and len(services1)==audit["services"],"discovery drift")
    branches=Counter()
    for s,v in services1.items():
        entry=pinned(Path(v["args"][-1]),audit["pins"][s]["entry"])
        # Command is an interpreter symlink. Check its content, not its destination name.
        check(sha(v["command"])==audit["pins"][s]["command"],"interpreter changed")
        if entry.is_relative_to(MAC):
            check(sha(S/entry.relative_to(MAC))==sha(entry),"cross-checkout entry changed")
            branches["mac_shared"]+=1
        elif s=="anychange" and entry==MAC.parent/".mac-local/anychange_mac.py":
            from pathlib import PureWindowsPath
            source=MAC/"algorithms/anychange"
            for item in load(source/"UPSTREAM.json")["files"]:
                name=PureWindowsPath(item["local"])
                check(not name.drive and not name.root and ".." not in name.parts,"unexpected AnyChange source")
                pinned(source.joinpath(*name.parts),item["local_sha256"])
            check(sha(S/"mcp_services/anychange/server.py")==sha(MAC/"mcp_services/anychange/server.py"),"AnyChange service drift")
            branches["anychange_path_adapter"]+=1
        else:
            check(entry.is_relative_to(S),"unapproved service entry")
            branches["integrated"]+=1
        check(v["env"]["HF_HUB_OFFLINE"]=="1" and v["env"]["TRANSFORMERS_OFFLINE"]=="1" and v["env"]["RS_DEVICE"]=="cpu","service runtime")
    check(Path(services1["domain_review"]["args"][-1])==S/"mcp_services/cross_scene/selector.py" and "scene_review" not in services1,"old selector service")
    # Registry pins plus the bytes loaded by the seven distinct fixed detectors.
    references=approved_weights()
    planned=load(D/"planner/index.json")
    hashes={}
    for item in planned["siblings"]:
        k=item["rfilename"]
        if not re.fullmatch(r"[\w.-]+\.(json|jinja|txt|safetensors)",k):continue
        p=D/"planner/weights"/k
        h=sha(p);check(p.stat().st_size==item["size"],"model asset size")
        if "lfs" in item:check(h==item["lfs"]["sha256"],"invalid LFS weight")
        else:check(hashlib.sha1(f"blob {item['size']}\0".encode()+p.read_bytes()).hexdigest()==item["blobId"],"model file drift")
        hashes[k]=h
    check(hashes["model.safetensors"]=="2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f","planner pin")
    entry=load(ROOT/"workbench/agent/mcp.json")["mcpServers"]
    main=entry.pop("rs_tasks")
    check(entry==load(D/"release/mcp.before.json")["mcpServers"],"previous services changed")
    check(main==load(D/"release/endpoint.json") and main["args"][-1]==sha(D/"release/workbench.json"),"catalog release")
    cfg=load(D/"release/workbench.json")
    for name,h in cfg["files"].items():pinned(Path(name),h)
    for name,h in cfg["monitoring"].items():
        v=load(pinned(D/f"protocol/{name}.job.json",h))
        for k,digest in v["code"].items():pinned(Path(k),digest)
    summary=dict(base=base,mac=native,host=host,checkout=git(S,"branch","--show-current"),platform=platform.machine(),os=platform.mac_ver()[0],
       tree=cross,services=len(services1),endpoints=dict(branches),tools=len(tools1),blocked=audit["blocked"],release=main["args"][-1],
       planners=dict(revision=planned["sha"],hashes=hashes),detectors={NAMES[t]:dict(tool=t,server=tools1[t]["server"],sha256=sorted(references[t])) for t in GENERIC})
    save(D/"metrics/deployment.json",summary)
    print("pass",summary["checkout"],len(services1),"services",len(tools1),"tools",dict(branches))
    print("same code",cross["identical"],"of",cross["common"],"different",cross["different"])
    print("verified",len(summary["detectors"]),"detectors",len(hashes),"planner files")
    return summary
if __name__=="__main__":verify_deploy()
