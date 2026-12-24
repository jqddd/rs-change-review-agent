"""Offline RSPi companion. Only approved catalog IDs and bounded Chinese task text are accepted."""
from .pipeline import *
from mcp.server.fastmcp import FastMCP
from contextlib import asynccontextmanager
import argparse

def build(config):
    panel=None
    lock=asyncio.Lock()
    @asynccontextmanager
    async def life(app):
        try:yield {}
        finally:
            if panel:await asyncio.to_thread(panel.close)
    app=FastMCP("rs_cross_scene_workbench",lifespan=life)
    @app.tool()
    async def analyze_request(batch:str,key:str,mode:str="local",question:str="")->dict:
        """Run one approved public input through intent, native selection, inference and verification offline."""
        nonlocal panel
        if mode not in ("local","rules") or len(question)>260 or any(ord(c)<32 for c in question):
            raise ValueError("unsupported command or question")
        async with lock:
            if panel is None:
                panel=await asyncio.to_thread(Panel,config["catalog"],mode,config["memory"],batch)
            check(panel.spec["batch"]==batch and panel.mode==mode,"already bound to another workbench task")
            return await asyncio.to_thread(panel.run,key,question.strip() or None)
    @app.tool()
    async def run_monitoring_panel(batch:str,experiment:str)->dict:
        """Run a frozen, shuffled change-monitoring comparison. No paths, classes or ground truth accepted."""
        from .tasks import run
        async with lock:
            check(panel is None and experiment in config.get("monitoring",{}),"unapproved study")
            return await run(experiment,batch,config["monitoring"][experiment])
    return app
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sha256",required=True)
    args=parser.parse_args()
    p=pinned(D/"release/workbench.json",args.sha256)
    config=load(p)
    for name,h in config["files"].items():pinned(Path(name),h)
    build(config).run(transport="stdio")
if __name__=="__main__":main()
