"""Export the local Scene C delta without staging, pushing or bundling private inputs."""
from evidence import *
from tempfile import TemporaryDirectory
import subprocess

def git(repo,*args,success=(0,)):
    proc=subprocess.run(["git","-C",str(repo),*args],capture_output=True)
    if proc.returncode not in success:raise RuntimeError(proc.stderr.decode())
    return proc.stdout

def main():
    original=load(D/"analysis-plan-sha256.json")
    h=git(S,"rev-parse","HEAD").decode().strip()
    check(h==original["source"]==git(S,"rev-parse","feat/scene-c-rspi").decode().strip(),"wrong base")
    paths=git(S,"diff","--name-only","HEAD").decode().splitlines()
    new=["docs/scene-c-rspi-experiment.md","mcp_services/scene_c/coverage_policy.py",
          "mcp_services/scene_c/review_policy.py","mcp_services/scene_c/shared.py",
          "mcp_services/scene_c/study.py","mcp_services/scene_c/study_detector.py",
          "tests/agent/test_scene_shared.py","tests/agent/test_scene_study.py"]
    allowed={"agent_framework/scene_candidates.py","agent_framework/scene_session.py",
        "agent_framework/scene_transport.py","extensions/scene-c/publish-evidence.mjs",
        "mcp_services/scene_c/server.py","mcp_services/scene_c/web_jobs.py","scripts/scene_c_diagnosis.py"}
    allowed.update(f"tests/agent/test_scene_{k}.py" for k in ("advice","diagnosis","mcp","prepare","router",
             "screening","session"))
    check(set(paths)==allowed,"review unexpected source edits before exporting")
    patch=git(S,"diff","--no-ext-diff","--binary","HEAD","--",*paths)
    for p in new:patch+=git(S,"diff","--no-index","--binary","--","/dev/null",p,success=(1,))
    check(b"/Users/" not in patch and b"/private/" not in patch,"unexpected local paths")
    dest=D/"scene-c-rspi.patch"
    dest.write_bytes(patch)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in paths:
            p=root/name
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(git(S,"show",h+":"+name))
        git(root,"apply","--check",str(dest))
        git(root,"apply",str(dest))
        for name in paths+new:
            check((root/name).read_bytes()==(S/name).read_bytes(),"patch drift "+name)
    info=dict(base=h,branch=git(S,"branch","--show-current").decode().strip(),
         sha256=digest(dest),files={name:digest(S/name) for name in paths+new})
    save(D/"patch-verified.json",info)
    print("Applied on a clean base and matched",len(info["files"]),"source files",info["sha256"])
if __name__=="__main__":main()
