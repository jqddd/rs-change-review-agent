"""Package observed mask versions, coverage and module-six region evidence."""
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review_hashes(call):
    files = call["result"]
    paths = {name: Path(files[name]) for name in ("report", "decision")}
    for argument, name in (("peer","disagreement.png"),("probability","entropy_bits.npy")):
        if call["arguments"].get(argument):
            paths[name] = paths["report"].parent / name
    return {name:digest(path) for name,path in paths.items()}


def copy_artifact(folder, name, source, expected=None):
    if not source:
        if expected:
            raise ValueError(f"{name} 缺少已核验文件的路径")
        return None
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"{name} 缺少文件：{path}")
    dest = folder / (name + path.suffix)
    if dest.resolve() == path.resolve():
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"{name} 文件与已核验指纹不一致：{path}")
    else:
        staged = folder / (uuid4().hex + ".tmp")
        try:
            shutil.copyfile(path, staged)
            actual = digest(staged)
            if expected is not None and actual != expected:
                raise ValueError(f"{name} 文件与已核验指纹不一致：{path}")
            staged.replace(dest)
        finally:
            staged.unlink(missing_ok=True)
    return dict(path=dest.name, sha256=actual, source=str(path))


def region_evidence(folder, calls):
    reviews = []
    for call in calls:
        if call["tool"] != "review_candidates" or not call["ok"]:
            continue
        source = call["result"].get("report")
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"已执行的模块六缺少复核报告：{source}")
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
        hashes = call["review_hashes"]
        layer = dict(mask=data["request"]["mask"]["path"], regions=regions,
                     report=copy_artifact(folder,prefix,source,hashes["report"]),
                     decision=copy_artifact(folder,prefix+"_decision",call["result"]["decision"],hashes["decision"]))
        for argument, name in (("peer","disagreement.png"),("probability","entropy_bits.npy")):
            if call["arguments"].get(argument):
                asset = Path(source).parent/name
                layer[asset.stem] = copy_artifact(folder,prefix+"_"+asset.stem,asset,hashes[name])
        reviews.append(layer)
    return dict(status="measured" if reviews else "not_assessed",
                scope="M6 预测前景连通域；框为 [左,上,右,下)，坐标从本次掩膜左上角起算。"
                      if reviews else "未取得模块六区域测量。",
                reviews=reviews)


def observed_coverage(facts, calls, folder, require_verified=False):
    registration = facts.get("registration",{})
    reg = registration.get("coverage",{})
    if registration.get("status") in ("registered","noop") or "valid_pixels" in reg:
        try:
            expected = registration.get("valid_mask_sha256")
            if not expected:
                raise ValueError("配准返回时未取得有效区原件指纹")
            mask = copy_artifact(folder,"valid",registration.get("valid_mask"),expected)
        except (ValueError, OSError) as exc:
            message = f"配准有效区未通过核验：{exc}。请从原始双期影像重新配准，并核对返回的有效区文件。"
            if require_verified:
                raise ValueError(message) from exc
            return dict(source="unverified_registration",valid_pixels=None,total_pixels=reg.get("total_pixels"),
                        fully_valid=None,mask=None,error=message)
        return dict(source="registration",valid_pixels=reg["valid_pixels"],total_pixels=reg["total_pixels"],
                    fully_valid=reg["fully_valid"],mask=mask)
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


def finalize(review, calls, run_record):
    facts = review.facts
    draft = facts.pop("handoff_draft", None)
    if review.outcome == "delivered" and not draft:
        raise ValueError("交付结果缺少掩膜与报告清单")
    path = Path(draft["path"]) if draft else review.directory/uuid4().hex/"manual_handoff.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    data = draft["manifest"] if draft else {}
    steps = [dict(tool=c["tool"],ok=c["ok"],**({"error":c["error"]} if not c["ok"] else {})) for c in calls]
    coverage = observed_coverage(facts,calls,path.parent,require_verified=bool(draft))
    regions = region_evidence(path.parent,calls)
    versions = dict(v0=None, final=None)
    if facts.get("initial_mask"):
        versions["v0"] = copy_artifact(path.parent,"v0",facts["initial_mask"],facts["initial_mask_sha256"])
    if draft:
        if versions["v0"] is None:
            raise ValueError("交付清单缺少初始掩膜")
        final = path.parent / data["mask"]
        if digest(final) != data["mask_sha256"]:
            raise ValueError("最终掩膜归档与模块六核验指纹不一致")
        versions["final"] = dict(path=data["mask"],sha256=data["mask_sha256"],
                                 status="delivered" if review.outcome=="delivered" else "pending_review")
        for name in ("json","markdown"):
            item = data["reports"][name]
            local = copy_artifact(path.parent,"statistics_"+name,item["path"],item["sha256"])
            item["local_path"] = local["path"]
        for name, item in data.get("module7_reports", {}).items():
            local = copy_artifact(path.parent, "module7_" + name, item["path"], item["sha256"])
            item["local_path"] = local["path"]
    measured = regions["reviews"]
    flagged = [r for r in measured[-1]["regions"] if r["reasons"]] if measured else []
    reason = facts.get("stop_reason")
    next_step = None
    if review.outcome != "delivered":
        if coverage.get("error"):
            next_step = coverage["error"]
        elif facts.get("position_review", {}).get("uncertainty"):
            next_step = "请对照双期原图叠加 uncertainty.png，优先核查诊断前景内标为位置不确定的像素。"
        elif flagged:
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
                run_record=str(run_record))
    if facts.get("checks"):
        data["tile_checks"] = facts["checks"]
    if facts.get("comparison"):
        data["comparison"] = facts["comparison"]
    if "native_grid_verification" in facts:
        data["native_grid_verification"] = facts["native_grid_verification"]
        data["geometry_assessment"] = facts.get("alignment", {"status": "not_assessed"})
    if "native_grid_estimate" in facts:
        data["native_grid_estimate"] = facts["native_grid_estimate"]
    if facts.get("position_review"):
        position = facts["position_review"]
        data["position_review"] = dict(position)
        if "uncertainty" in position:
            initial = position["initial"]
            data["position_review"].update(
                uncertainty_artifact=copy_artifact(path.parent, "uncertainty", position["uncertainty"], position["sha256"]),
                diagnostic_initial={**initial, "artifact": copy_artifact(path.parent, "position_initial", initial["mask"], initial["sha256"])},
                views=[{**view, "artifact": copy_artifact(path.parent, f"position_view_{i:02d}", view["mask"], view["sha256"])}
                       for i, view in enumerate(position["views"])])
    if facts.get("view_review"):
        comparison = facts["view_review"]
        data["fixed_model_view_review"] = {**comparison,
            "candidate_artifact":copy_artifact(path.parent,"multiview_candidate",comparison["candidate"],comparison["candidate_sha256"]),
            "disagreement_artifact":copy_artifact(path.parent,"multiview_disagreement",comparison["disagreement_mask"],comparison["disagreement_sha256"]),
            "view_artifacts":[copy_artifact(path.parent,"view_"+v["view"],v["mask_path"],v["sha256"]) for v in comparison["views"]]}
    if facts.get("overlap_review"):
        overlap = facts["overlap_review"]
        evidence = data["fixed_model_overlap_review"] = dict(overlap)
        if overlap.get("status") == "checked":
            def archive(name, item):
                return copy_artifact(path.parent, name, item["path"], item["sha256"])
            evidence["candidate_artifact"] = archive("overlap_candidate", overlap["candidate"])
            evidence["ownership_artifact"] = archive("overlap_ownership", overlap["ownership"])
            evidence["window_artifacts"] = [
                dict(prediction=archive(f"overlap_{i}_prediction", window["prediction"]),
                     inputs={role: archive(f"overlap_{i}_{role}", item) for role, item in window["inputs"].items()})
                for i, window in enumerate(overlap["windows"])
            ]
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    staging.replace(path)
    facts["handoff" if draft else "manual_handoff"] = str(path)
    extra = ""
    if next_step:
        completed = "、".join(c["tool"] for c in steps if c["ok"]) or "尚无成功工具观测"
        extra = (f"\n已有证据：{completed}。"
                 + ("尚未取得模块六区域测量。" if not measured else "区域测量及触发原因见清单。")
                 + f"\n下一步：{next_step}\n复核清单：{path}")
    return extra
