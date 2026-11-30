"""Local stdio tools. All paths are on the server host."""
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
from typing import Annotated, Any
from pydantic import AfterValidator


def absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("Supply an absolute path on the server host")
    return path


AbsolutePath = Annotated[Path, AfterValidator(absolute)]

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))

import json
import os
import subprocess
from typing import Literal
from pydantic import BaseModel
from review import run
from decision import record_decision

mcp = FastMCP("change_review")


class Mask(BaseModel):
    path: AbsolutePath
    foreground: Literal[1,255]


@mcp.tool()
def review_candidates(mask: Mask, output_dir: AbsolutePath,
                      methods: list[Literal["sieve","remove_specks","fill_holes"]],
                      fully_valid: bool=False, valid: Mask|None=None,
                      peer: Mask|None=None, reference: Mask|None=None,
                      probability: AbsolutePath|None=None, size: int=16,
                      connectivity: Literal[4,8]=8,
                      disposition: Literal["retain","adopt","pending"]="retain",
                      reason: str="保留本次复核的输入掩膜",
                      parent_decision: AbsolutePath|None=None) -> dict[str, Any]:
    """Inspect aligned binary PNGs; generate independent candidates in a new run folder.
    Supply valid coverage or confirm fully_valid. Optional float NPY probability, peer and
    ground truth yield entropy, disagreement and offline quality. Original mask is preserved."""
    req=dict(methods=methods, fully_valid=fully_valid, size=size, connectivity=connectivity)
    for key, value in (("mask",mask),("valid",valid),("peer",peer),("reference",reference)):
        if value is not None:
            req[key]=value.model_dump(mode="json")
    if probability is not None:
        req["probability"]=str(probability)
    folder=run(req, MODULE, output_dir)
    report=json.loads((folder/"report.json").read_text(encoding="utf-8"))
    decision = record_decision(folder, report, disposition, reason, parent_decision)
    return dict(report=str(folder/"report.json"),decision=decision,folder=str(folder),valid_pixels=report["valid_pixels"],
                region_count=len(report["regions"]),candidates=report["candidates"],applied=report["applied"])


@mcp.tool()
def review_flip_evidence(before: AbsolutePath, after: AbsolutePath, out: AbsolutePath) -> dict[str, Any]:
    """Export TinyCD probability, mask and flipped peer for aligned fully valid 256x256 RGB; new out."""
    if not all(os.environ.get(k) for k in ("TINYCD_PYTHON","TINYCD_DIR")):
        raise ValueError("Configure TINYCD_PYTHON and TINYCD_DIR on the server")
    subprocess.run([os.environ["TINYCD_PYTHON"],MODULE/"tinycd_evidence.py",
                    os.environ["TINYCD_DIR"],before,after,out],check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    return {k:str(out/name) for k,name in (("probability","probability.npy"),("mask","mask.png"),
                                           ("peer","flipped_peer.png"))}


if __name__ == "__main__":
    mcp.run(transport="stdio")
