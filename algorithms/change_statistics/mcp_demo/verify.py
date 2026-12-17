"""Protocol-level comparison against direct Python on an aligned TinyCD sample."""
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import os
from PIL import Image
from client import connect

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


async def test(a,b,mask,folder):
    async with connect() as s:
        listed=(await s.list_tools()).tools
        assert all(t.inputSchema and t.outputSchema for t in listed)
        async def call(tool, **kwargs):
            reply=await s.call_tool(tool,kwargs)
            assert not reply.isError, reply.content
            return reply.structuredContent

        from report import analyze
        metrics=["pixels","regions","area_m2"]
        src=dict(mask=str(mask),scheme="tinycd",fully_valid=True)
        req=dict(questions=dict(building=metrics),inputs=dict(building=src))
        expected=analyze(req,folder)
        assert await call("stats_measure",scene="building",metrics=metrics,**src)==expected
        path=folder/"request.json"
        path.write_text(json.dumps(req))
        out=await call("stats_report",request_file=str(path))
        assert json.loads(Path(out["json"]).read_text(encoding="utf-8"))==expected
        assert str(expected["building"]["pixels"]["changed"]) in Path(out["markdown"]).read_text(encoding="utf-8")
        src.update(comparison=dict(before=str(a),after=str(b),region_id=1),
                   roi=dict(bbox=[0,0,256,256]))
        metrics.extend(["comparison","roi","vectors"])
        if os.environ.get("MCI_PYTHON"):
            src["mci"]=dict(before=str(a),after=str(b))
            metrics.append("description")
        path.write_text(json.dumps(req))
        advanced=await call("stats_report",request_file=str(path))
        record=json.loads(Path(advanced["json"]).read_text(encoding="utf-8"))["building"]
        assert record["roi"]["changed"]==expected["building"]["pixels"]["changed"]
        assert Path(record["vectors"]["path"]).is_file() and Path(record["comparison"]["path"]).is_file()
        if "description" in metrics:
            assert record["description"]["status"]=="ok", record["description"]
        metrics[:]=["pixels","regions","area_m2"]
        invalid=await call("stats_measure",scene="building",metrics=metrics,mask=str(mask),
                           scheme="tinycd",fully_valid=False)
        assert invalid["building"]["status"]=="error"

        print("PASS:", ", ".join(t.name for t in listed))


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("verify.py before.png after.png direct_tinycd_label.png")
    with TemporaryDirectory() as tmp:
        asyncio.run(test(*(Path(p).resolve() for p in sys.argv[1:]),Path(tmp)))
