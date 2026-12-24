"""Offline component check only. No results from this script are scored or published."""
from seal_chain import *
from mcp_services.cross_scene.chain import run
import asyncio
if __name__=="__main__":
    name=safe_name(sys.argv[1])
    print(asyncio.run(run(name,sys.argv[2],seal(name,16,'rules',True))))
