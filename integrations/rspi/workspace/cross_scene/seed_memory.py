"""Provisional appearance-only baseline, no reference labels or test observations."""
from setup_tools import *
from mcp_services.cross_scene.router import LE,WH,describe
m=dict(features=[],classes=[],profiles=["prototype-A","prototype-B"],utility={LE:[1.,0.],WH:[0.,1.]},
       strategy="15-neighbour training-domain matching on validation RGB, no labels")
for i,source in enumerate(("levir-256-val-192","whu-256-val-96")):
    rows=load(D/"protocol"/(source+".json"))[:96]
    assert len(rows)==96
    for r in rows:
        assert r["split"]=="val"
        paths=r["paths"]
        assert all(sha(paths[k])==r["hashes"][k] for k in ("before","after"))
        m["classes"].append(i)
        m["features"].append(describe(paths["before"],paths["after"]))
save(D/"reference/seed.json",m)
print(sha(D/"reference/seed.json"))
