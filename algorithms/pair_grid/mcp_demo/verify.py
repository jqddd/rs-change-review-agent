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

        import rasterio
        from pair_grid import inspect_pair
        inputs=dict(before=str(a),after=str(b))
        assert await call("grid_inspect",**inputs)==inspect_pair(a,b)
        bad=await s.call_tool("grid_tile",dict(**inputs,out=str(folder/"bad")))
        assert bad.isError
        tiles=await call("grid_tile",**inputs,out=str(folder/"tiles"),pixel_aligned=True)
        pred=await call("grid_predict_tiles",manifest=tiles["manifest"],out=str(folder/"pred"))
        restored=await call("grid_restore",manifest=tiles["manifest"],predictions=pred["predictions"],out=str(folder/"out.tif"))
        with rasterio.open(restored["mask"]) as ds:
            np.testing.assert_array_equal(ds.read(1),np.array(Image.open(mask)))

        print("PASS:", ", ".join(t.name for t in listed))


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("verify.py before.png after.png direct_tinycd_label.png")
    with TemporaryDirectory() as tmp:
        asyncio.run(test(*(Path(p).resolve() for p in sys.argv[1:]),Path(tmp)))
