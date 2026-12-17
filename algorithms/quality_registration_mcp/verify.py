import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from client import connect
from rigid_evidence import inspect_local_motion
from server import AlignmentInspector, ImageQualityInspector, PairRegistrar


async def verify(a,b,root):
    async with connect() as session:
        tools=(await session.list_tools()).tools
        assert {"quality_inspect","alignment_inspect","alignment_register","alignment_verify_rigid","alignment_inspect_with_local_motion"} <= {t.name for t in tools}
        assert all(t.outputSchema for t in tools)
        async def call(name, first, second, **kwargs):
            r=await session.call_tool(name,dict(before=str(first),after=str(second),**kwargs))
            assert not r.isError,r.content
            return r.structuredContent
        quality=await call("quality_inspect",a,b)
        assert quality==ImageQualityInspector().inspect(str(a),str(b))
        observed=await call("alignment_inspect",a,b)
        assert observed==AlignmentInspector().inspect(a,b)
        shifted=root/"shift.png"
        Image.fromarray(np.roll(np.asarray(Image.open(a)),3,axis=1)).save(shifted)
        for other, status in ((a, "aligned"), (shifted, "misaligned")):
            support = await call("alignment_verify_rigid", a, other)
            assert support["status"] == status, support
            assert len(support["anchors"]) >= 6 and support["quadrants"] == 4
        localized = root / "localized.png"
        with Image.open(a) as original:
            moved = np.array(original)
        moved[112:144,112:144] = moved[112:144,108:140].copy()
        Image.fromarray(moved).save(localized)
        for sample in (b, a, shifted, localized):
            parent = await call("alignment_inspect", a, sample)
            assert parent == AlignmentInspector().inspect(a, sample)
            expected = dict(parent)
            if parent["status"] in {"aligned", "unknown"}:
                expected["local_motion_check"] = inspect_local_motion(a, sample)
            assert await call("alignment_inspect_with_local_motion", a, sample) == expected
        measured = await call("alignment_inspect_with_local_motion",a,localized)
        assert measured["local_motion_check"]["status"] == "conflict"
        assert (await call("alignment_verify_rigid",a,localized))["status"] != "aligned"
        for other,status in ((a,"noop"),(shifted,"registered")):
            ref=PairRegistrar().register(a,other)
            out=await call("alignment_register",a,other,output_dir=str(root))
            assert ref["status"]==out["status"]==status
            for key in ("valid_mask","aligned_image"):
                np.testing.assert_array_equal(np.asarray(Image.open(out[key])),ref[key])
        plain=root/"plain.png"
        Image.new("RGB",(256,256)).save(plain)
        assert (await call("alignment_verify_rigid", plain, plain))["status"] == "unknown"
        out=await call("alignment_register",plain,plain,output_dir=str(root))
        assert out["status"] in ("refused","unknown") and out["aligned_image"] is None
        bad=await session.call_tool("quality_inspect",dict(before="relative.png",after=str(b)))
        assert bad.isError
        print("PASS: quality, alignment, registration, noop, uncertain and invalid input")


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(tmp)))
