"""Package observed mask versions, coverage and module-six region evidence."""
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4


def copy_artifact(folder, name, source):
    if not source:
        return None
    path = Path(source)
    if not path.is_file():
        return dict(source=str(path), status="unavailable")
    dest = folder / (name + path.suffix)
    if dest.resolve() != path.resolve():
        shutil.copyfile(path, dest)
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(path=dest.name, sha256=digest, source=str(path))


def region_evidence(folder, calls):
    reviews = []
    for call in calls:
        if call["tool"] != "review_candidates" or not call["ok"]:
            continue
        source = call["result"].get("report")
        if not source or not Path(source).is_file():
            continue
        data = json.loads(Path(source).read_text(encoding="utf8"))
        prefix = f"review_{len(reviews)+1}"
        regions = []
        for region in data["regions"]:
            reasons = []
            if region.get("below_size"):
                reasons.append(f"连通域面积小于 {data['size']} 像素")
            if region.get("mean_disagreement",0) > 0:
                reasons.append("预测前景与同窗复核掩膜在该连通域内有分歧")
            regions.append(dict(region, reasons=reasons))
        regions.sort(key=lambda r:(bool(r["reasons"]),r.get("mean_disagreement",0)), reverse=True)
        layer = dict(mask=data["request"]["mask"]["path"], regions=regions,
                     report=copy_artifact(folder,prefix,source),
                     decision=copy_artifact(folder,prefix+"_decision",call["result"].get("decision")))
        for name in ("disagreement.png","entropy_bits.npy"):
            asset = Path(source).parent/name
            if asset.is_file():
                layer[asset.stem] = copy_artifact(folder,prefix+"_"+asset.stem,asset)
        reviews.append(layer)
    return dict(status="measured" if reviews else "not_assessed",
                scope="M6 预测前景连通域；框为 [左,上,右,下)，坐标从本次掩膜左上角起算。"
                      if reviews else "未取得模块六区域测量。",
                reviews=reviews)


def observed_coverage(facts, calls, folder):
    registration = facts.get("registration",{})
    reg = registration.get("coverage",{})
    if "valid_pixels" in reg:
        return dict(source="registration",valid_pixels=reg["valid_pixels"],total_pixels=reg["total_pixels"],
                    fully_valid=reg["fully_valid"],mask=copy_artifact(folder,"valid",registration.get("valid_mask")))
    grid = next((c["result"] for c in calls if c["tool"]=="grid_inspect" and c["ok"]),{})
    before = grid.get("before",{})
    total = before["width"]*before["height"] if "width" in before and "height" in before else None
    if "common_valid_pixels" in facts:
        return dict(source="input_validity_intersection",valid_pixels=facts["common_valid_pixels"],total_pixels=total)
    for c in reversed(calls):
        if c["tool"]=="review_candidates" and c["ok"] and c["arguments"].get("fully_valid") is True:
            valid = c["result"].get("valid_pixels")
            if valid is not None:
                return dict(source="reviewed_full_extent",valid_pixels=valid,total_pixels=total,fully_valid=True)
    return dict(source="not_confirmed",valid_pixels=None,total_pixels=total)


def finalize(review, calls, run_dir):
    facts = review.facts
    existing = facts.get("handoff")
    path = Path(existing) if existing else review.directory/uuid4().hex/"manual_handoff.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    data = json.loads(path.read_text(encoding="utf8")) if existing else {}
    steps = [dict(tool=c["tool"],ok=c["ok"],**({"error":c["error"]} if not c["ok"] else {})) for c in calls]
    coverage = observed_coverage(facts,calls,path.parent)
    regions = region_evidence(path.parent,calls)
    versions = dict(v0=copy_artifact(path.parent,"v0",facts.get("initial_mask")),
                    final=dict(path=data["mask"],sha256=data["mask_sha256"]) if "mask" in data else None)
    if versions["final"]:
        versions["final"]["status"] = "delivered" if review.outcome=="delivered" else "pending_review"
    for name,item in data.get("reports",{}).items():
        local = copy_artifact(path.parent,"statistics_"+name,item["path"])
        if local and local.get("sha256") == item["sha256"]:
            item["local_path"] = local["path"]
    measured = regions["reviews"]
    flagged = [r for r in measured[-1]["regions"] if r["reasons"]] if measured else []
    reason = facts.get("stop_reason")
    next_step = None
    if review.outcome != "delivered":
        if flagged:
            first = flagged[0]
            next_step = f"对照两期原图先核查像素框 {first['bbox']}，{'、'.join(first['reasons'])}。"
        elif measured and measured[-1].get("disagreement"):
            next_step = "叠加全窗分歧图与两期原影像，检查初始预测前景之外的分歧像素。"
        elif facts.get("checks"):
            next_step = f"先核查原位置图块 {facts['checks'][-1]['tile']} 的两期影像与检查记录，再决定是否重跑。"
        else:
            next_step = "先对照两期原图检查整个输入范围与停止原因，再决定是否重跑。"
    data.update(outcome=review.outcome, stop_reason=reason, versions=versions, coverage=coverage,
                inputs=facts.get("inputs"), fixed_backend=review.contract.get("backend"),
                steps=steps, region_evidence=regions, next_step=next_step,
                run_record=str(run_dir/"agent_result.json"))
    if facts.get("checks"):
        data["tile_checks"] = facts["checks"]
    if facts.get("comparison"):
        data["comparison"] = facts["comparison"]
    if facts.get("view_review"):
        comparison = facts["view_review"]
        data["fixed_model_view_review"] = {**comparison,
            "candidate_artifact":copy_artifact(path.parent,"multiview_candidate",comparison["candidate"]),
            "disagreement_artifact":copy_artifact(path.parent,"multiview_disagreement",comparison["disagreement_mask"]),
            "view_artifacts":[copy_artifact(path.parent,"view_"+v["view"],v["mask_path"]) for v in comparison["views"]]}
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    if not existing:
        facts["manual_handoff"] = str(path)
    extra = ""
    if next_step:
        completed = "、".join(c["tool"] for c in steps if c["ok"]) or "尚无成功工具观测"
        extra = (f"\n已有证据：{completed}。"
                 + ("尚未取得模块六区域测量。" if not measured else "区域测量及触发原因见清单。")
                 + f"\n下一步：{next_step}\n复核清单：{path}")
    return extra
