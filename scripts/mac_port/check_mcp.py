"""No LLM requests. Launch the configured servers and verify real artifacts from an RGB pair."""
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from agent_framework.mcp_bridge import MCPBridge,load_services

def check(cfg):
    work=ROOT/"outputs"/"mac-check"/(datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:8])
    work.mkdir(parents=True,exist_ok=False)
    bridge=MCPBridge(load_services(cfg),work,device="cpu")
    catalog=bridge.discover()
    print(len(catalog),"tools",len(bridge.discovery_errors),"discovery errors",flush=True)
    if bridge.discovery_errors:raise RuntimeError(bridge.discovery_errors)
    pair=ROOT/"Multi_change"/"demo_images"
    jobs=("rs_check_image_quality","rs_check_image_alignment","rs_tinycd_detect_buildings","rs_tinycd_whu_detect_buildings")
    args=dict(image_before=str(pair/"A.png"),image_after=str(pair/"B.png"),output_dir=str(work/"artifacts"))
    for tool in jobs:
        if tool not in catalog:raise RuntimeError(tool+" missing")
        record=bridge.invoke(tool,args)
        if not record.get("ok"):raise RuntimeError(record.get("error"))
        if not record.get("verified_artifacts"):raise RuntimeError(tool+" did not produce files")
        print(tool,"OK",len(record["verified_artifacts"]),"verified artifacts",flush=True)
    print("Offline checks completed. Samples are diagnostic only.",work)
if __name__=="__main__":
    check(Path(sys.argv[1]))
