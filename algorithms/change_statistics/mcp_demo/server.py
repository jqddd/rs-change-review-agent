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
from typing import Literal
from uuid import uuid4
from jinja2 import Environment, StrictUndefined
from report import analyze

mcp = FastMCP("change_statistics")


@mcp.tool()
def stats_measure(scene: str, scheme: Literal["tinycd","mci"], mask: AbsolutePath,
                  metrics: list[Literal["pixels","regions","area_m2"]],
                  fully_valid: bool=False, valid_mask: AbsolutePath|None=None,
                  pixel_area_m2: float|None=None) -> dict[str, Any]:
    """Measure selected class on accepted PNG/GeoTIFF. PNG needs explicit validity.
    Shares use valid pixels. Missing scale returns missing_scale. Region size threshold is 6."""
    source=dict(mask=str(mask),scheme=scheme,fully_valid=fully_valid)
    if valid_mask is not None:
        source["valid_mask"]=str(valid_mask)
    if pixel_area_m2 is not None:
        source["pixel_area_m2"]=pixel_area_m2
    return analyze({"questions":{scene:metrics},"inputs":{scene:source}},MODULE)


@mcp.tool()
def stats_report(request_file: AbsolutePath) -> dict[str, Any]:
    """Run module 7 request JSON (questions and inputs keyed by scene); writes UTF-8 Markdown
    and JSON alongside request. Supports roi, comparison, vectors, zones and optional MCI description.
    Relative source paths resolve from request directory; results preserve per-scene statuses."""
    req=json.loads(request_file.read_text(encoding="utf-8-sig"))
    results=analyze(req,request_file.parent)
    template=Environment(undefined=StrictUndefined).from_string((MODULE/"report.md.j2").read_text(encoding="utf-8"))
    stem=request_file.parent / uuid4().hex
    md, data=stem.with_suffix(".md"),stem.with_suffix(".json")
    md.write_text(template.render(results=results),encoding="utf-8")
    data.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return {"markdown":str(md),"json":str(data),"statuses":{k:v["status"] for k,v in results.items()}}


if __name__ == "__main__":
    mcp.run(transport="stdio")
