"""Constrained full-coverage TinyCD orchestration on the original grid."""
import json
from pathlib import Path
import re
from uuid import uuid4

from .evidence_gates import corroborate_quality, resolve_alignment

def requested(question):
    return "建筑" in question and bool(re.search(r"切块|分块", question))


GRID_INTENT = """
本轮可能是整景任务。请额外返回 grid 对象，其中 tile、inspect、detect、restore 四个字符串分别逐字引用
用户授权分块、要求每块先检查质量及对齐、通过后才检测、按原位还原的原文。一个字段可引用完整短句。
缺少肯定授权时对应字段留空。grid.supported 是布尔值，仅当用户全部要求可由 256 像素规则切块、
逐块检查、TinyCD 原始预测、整图拼接和像素覆盖统计满足时为 true。用户未指定尺寸或后端可接受默认值。
额外要求或限制无法满足、禁止或有歧义时为 false。按全文处理否定和条件。仅对通过检查的块做检测属于条件授权。
保留原预测可由默认 retain 策略表达。数据提供方“已经配准”等明确陈述可作为 alignment_quote。
"""


def supported(question, data):
    intent = data.get("grid")
    if not isinstance(intent, dict) or intent.get("supported") is not True:
        return False
    prohibited = r"(?:别|不要|不得|禁止|不允许|不能|不准|严禁|无需|不用|不做|不进行)\s*(?:再|进行|做|自动|直接|做自动|做变化|建筑变化|变化)*(?:分块|切块|检测|推理|拼接|回填)"
    if re.search(prohibited, question):
        return False
    anchors = {"tile": r"切块|分块", "inspect": r"质量|质检|品质",
               "detect": r"检测|推理", "restore": r"拼|还原|回填|复原"}
    for key, pattern in anchors.items():
        quote = intent.get(key)
        if not isinstance(quote, str) or quote not in question or not re.search(pattern, quote):
            return False
    sizes = re.findall(r"\d+(?:\.\d+)?", intent["tile"])
    return all(value == "256" for value in sizes) and bool(re.search(r"对齐|配准", intent["inspect"]))


def run(review, grid, pair):
    width, height = (grid["before"][k] for k in ("width", "height"))
    total = width * height
    facts = review.facts
    facts.update(grid_pixels=total, inferred_pixels=0, checks=[], inputs=pair)
    contract = review.contract
    if contract.get("manual_only"):
        review.stop("本轮仅授权人工判读或质量检查。原图超过质检工具的 256 像素窗口，未启动分块检测。")
        return
    if (not contract["grid_supported"] or contract["backend"] != "tinycd" or contract["mask_policy"] != "retain"
            or contract.get("compare") or contract.get("area_requested")):
        review.stop("整景流程仅支持明确授权的逐块检查、原始 TinyCD 预测和原位拼接。")
        return
    if (not grid["same_grid_metadata"] or width % 256 or height % 256 or
            any(grid[k]["bands"] != 3 or grid[k]["dtype"] != ["uint8"] * 3 for k in pair)):
        review.stop("需要同网格、无填充的 256 像素整数倍 RGB uint8 影像。")
        return
    if not grid["before"]["crs"] and not contract["alignment_quote"]:
        review.stop("像素坐标影像需要提供方确认原始网格已对齐，再做逐块内容检查。")
        return
    count = total // 65536
    needed = 6 + 2 * count
    if needed > contract["grid_budget"]:
        review.stop(f"{count} 块需要 {needed} 次工具调用，本轮可用 {contract['grid_budget']} 次。")
        return
    directory = review.directory / uuid4().hex
    tile = yield "grid_tile", dict(**pair, out=str(directory), size=256, pixel_aligned=True)
    manifest = Path(tile["manifest"])
    data = json.loads(manifest.read_text(encoding="utf-8"))
    windows = data["tiles"]
    expected = [(x, y) for y in range(0, height, 256) for x in range(0, width, 256)]
    if (manifest != directory / "manifest.json" or data["sources"] != [str(Path(pair[k]).resolve()) for k in ("before", "after")]
            or [(t["x"], t["y"]) for t in windows] != expected or data["size"] != 256
            or any(t["id"] != f"y{t['y']}_x{t['x']}" or (t["w"], t["h"]) != (256, 256)
                   or t["padded"] or t["valid_pixels"] != 65536 for t in windows)):
        review.stop("切块清单未证实全部位置有效且无填充。")
        return
    facts["grid_manifest"] = str(manifest)
    def within_budget(resolver, key):
        nonlocal needed
        reply = None
        while True:
            try:
                extra_check = resolver.send(reply)
            except StopIteration as finished:
                return finished.value
            if needed >= contract["grid_budget"]:
                resolver.close()
                review.stop(f"{key} 需要独立复核，当前预算不足以完成复核、整景推理和报告。")
                return None
            needed += 1
            reply = yield extra_check

    for tile in windows:
        key = tile["id"]
        paths = dict(before=str(directory / f"{key}_A.png"), after=str(directory / f"{key}_B.png"))
        quality = yield "quality_inspect", paths
        check = dict(tile=key, quality_flags=quality["heuristic_flags"])
        facts["checks"].append(check)
        if check["quality_flags"]:
            check["gradient_evidence"] = yield from within_budget(corroborate_quality(paths, quality, contract, check), key)
            if getattr(review, "outcome", None) == "needs_review":
                return
            if not check["gradient_evidence"]:
                review.stop(f"{key} 质量检查告警：{check['quality_flags']}。")
                return
        alignment = yield contract.get("alignment_tool", "alignment_inspect"), paths
        evidence = yield from within_budget(resolve_alignment(paths, alignment, contract), key)
        if evidence is None:
            return
        check["alignment_evidence"] = evidence
        check["alignment"] = evidence["status"]
        if check["alignment"] != "aligned":
            review.stop(f"{key} 对齐检查为 {check['alignment']}。")
            return
    out = directory / "predictions"
    batch = yield "grid_predict_tiles", dict(manifest=str(manifest), out=str(out))
    coverage = json.loads(Path(batch["coverage"]).read_text(encoding="utf-8"))
    if (Path(batch["predictions"]) != out or coverage["batch"] != data["batch"] or
            [(r["tile_id"], r["status"]) for r in coverage["tiles"]] != [(t["id"], "detected") for t in windows]):
        review.stop("预测覆盖清单未证实所有窗口。")
        return
    facts.update(coverage=batch["coverage"], inferred_pixels=total, backend="tinycd")
    restored = yield "grid_restore", dict(manifest=str(manifest), predictions=str(out), out=str(directory / "restored.tif"))
    mask = restored["mask"]
    import numpy as np
    import rasterio
    with rasterio.open(mask) as ds, rasterio.open(pair["before"]) as src:
        values = ds.read(1)
        if (ds.count != 1 or ds.shape != src.shape or ds.transform != src.transform or ds.crs != src.crs
                or ds.nodata != 255 or not ds.read_masks(1).all() or not np.isin(values, [0, 1]).all()):
            review.stop("拼接掩膜未通过原网格、0/1 标签或 NoData=255 检查。")
            return
    yield from review.finish_prediction(mask, "tinycd", pair, grid, None, pair["before"], {"status": "逐块 aligned"})
    review.summary += f"\n实际检测覆盖 {count}/{count} 块，{total}/{total} 像素。"
