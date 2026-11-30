"""Local stdio tools. All paths are on the server host."""
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
from typing import Annotated, Any
from pydantic import AfterValidator, Field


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
sys.path.insert(0, str(MODULE.parent))

mcp = FastMCP("change_statistics")


@mcp.tool()
def stats_measure(scene: Annotated[str, Field(description="Target class: building or road. Use building for TinyCD. This is not an image ID.")],
                  scheme: Literal["tinycd","mci"], mask: AbsolutePath,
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
def stats_report(request_file: AbsolutePath | None = None, request: dict[str, Any] | None = None,
                 output_dir: AbsolutePath | None = None) -> dict[str, Any]:
    """Write Markdown and JSON. Pass either an existing request_file or an inline request
    with questions and inputs keyed by scene. Inline requests require output_dir and should
    use absolute input paths. Example request: {"questions":{"building":["pixels","regions"]},
    "inputs":{"building":{"mask":"<actual mask path>","scheme":"tinycd","fully_valid":true}}}.
    Use fully_valid only with independent evidence. JSON and Markdown include the statistics."""
    if (request_file is None) == (request is None):
        raise ValueError("Supply exactly one of request_file and request")
    if request_file is not None:
        request = json.loads(request_file.read_text(encoding="utf-8-sig"))
        root = request_file.parent
    elif output_dir is not None:
        root = output_dir
    else:
        raise ValueError("Inline requests require output_dir")
    destination = output_dir or root
    destination.mkdir(parents=True, exist_ok=True)
    decisions = {}
    for scene, source in request["inputs"].items():
        if "decision" in source:
            from change_review.decision import checked_decision
            decisions[scene] = checked_decision(source["decision"], source, root)
    results=analyze(request,root)
    for scene, decision in decisions.items():
        if scene in results:
            results[scene]["review_decision"] = decision
            if (scene == "building" and results[scene].get("scheme") == "tinycd"
                    and results[scene].get("pixels", {}).get("changed") == 0):
                results[scene]["interpretation"] = (
                    "本次所选的建筑变化预测掩膜在有效区内为零。判断是否漏检，需要核对双期原图或独立标注。")
            if decision["disposition"] == "pending" and results[scene]["status"] == "ok":
                results[scene]["status"] = "needs_review"
    template=Environment(undefined=StrictUndefined).from_string((MODULE/"report.md.j2").read_text(encoding="utf-8"))
    stem=destination / uuid4().hex
    md, data=stem.with_suffix(".md"),stem.with_suffix(".json")
    md.write_text(template.render(results=results),encoding="utf-8")
    data.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return {"markdown":str(md),"json":str(data),"statuses":{k:v["status"] for k,v in results.items()}}


if __name__ == "__main__":
    mcp.run(transport="stdio")
