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

        from inference import denoise, deblur, histogram_match
        aa,bb=[np.array(Image.open(p)) for p in (a,b)]
        out=dict(output_dir=str(folder))
        checks=[(await call("repair_match",reference=str(a),source=str(b),**out),histogram_match(aa,bb)),
                (await call("repair_sharpen",image=str(b),**out),deblur(bb))]
        for method in ("nlmeans","bilateral","median","gaussian"):
            checks.append((await call("repair_denoise",image=str(b),method=method,**out),denoise(bb,method)))
        for result,expected in checks:
            np.testing.assert_array_equal(np.array(Image.open(result["image"])),expected)
        assert (await s.call_tool("repair_sharpen",dict(image=str(mask),**out))).isError

        print("PASS:", ", ".join(t.name for t in listed))


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("verify.py before.png after.png direct_tinycd_label.png")
    with TemporaryDirectory() as tmp:
        asyncio.run(test(*(Path(p).resolve() for p in sys.argv[1:]),Path(tmp)))
