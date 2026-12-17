"""Protocol-level comparison against direct Python on an aligned TinyCD sample."""
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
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

        from review import run
        evidence=await call("review_flip_evidence",before=str(a),after=str(b),out=str(folder/"flip"))
        np.testing.assert_array_equal(np.array(Image.open(evidence["mask"])),np.array(Image.open(mask)))
        args=dict(mask=dict(path=str(mask),foreground=1),fully_valid=True,
                  probability=evidence["probability"],peer=dict(path=evidence["peer"],foreground=1),
                  methods=["sieve","remove_specks","fill_holes"],size=16,connectivity=8)
        actual=await call("review_candidates",**args,output_dir=str(folder/"mcp"))
        direct=run(args,folder,folder/"direct")
        r=json.loads((direct/"report.json").read_text())
        assert json.loads(Path(actual["report"]).read_text())==r
        for record in r["candidates"].values():
            name=record["mask"]
            np.testing.assert_array_equal(np.array(Image.open(direct/name)),np.array(Image.open(Path(actual["folder"])/name)))
        assert (await s.call_tool("review_candidates",dict(args,fully_valid=False,output_dir=str(folder/"bad")))).isError

        print("PASS:", ", ".join(t.name for t in listed))


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("verify.py before.png after.png direct_tinycd_label.png")
    with TemporaryDirectory() as tmp:
        asyncio.run(test(*(Path(p).resolve() for p in sys.argv[1:]),Path(tmp)))
