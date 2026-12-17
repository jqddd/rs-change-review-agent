"""Package observed mask versions, coverage and module-six region evidence."""
import hashlib
from html import escape
import json
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4
import warnings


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
    partial = facts.get("partial_coverage")
    if partial and require_verified:
        coverage = dict(partial)
        for key, name in (("mask", "valid"), ("pending", "pending"),
                          ("trusted", "trusted"), ("estimated", "estimated")):
            if key not in partial:
                continue
            item = partial[key]
            coverage[key] = dict(item, **copy_artifact(folder, name, item["path"], item["sha256"]))
        return coverage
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
    if review.outcome in ("delivered", "partially_delivered") and not draft:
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
        delivery = review.outcome if review.outcome in ("delivered", "partially_delivered") else "pending_review"
        versions["final"] = dict(path=data["mask"],sha256=data["mask_sha256"],status=delivery)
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
        if review.outcome == "partially_delivered":
            next_step = "对照两期原图核查 pending.png 标记的区域。"
        elif coverage.get("error"):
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
                workflow_mode=review.contract.get("workflow_mode", "legacy"),
                steps=steps, region_evidence=regions, next_step=next_step,
                run_record=str(run_record))
    if snapshots := facts.get("offline_input_snapshots"):
        data["offline_input_snapshots"] = snapshots
        if draft:
            from .building_backends import BACKENDS

            detection = facts["offline_detection_inputs"]
            tool = BACKENDS[review.contract["backend"]]
            actual = next((call["arguments"] for call in calls if call["ok"] and call["tool"] == tool), {})
            if any(actual.get("image_" + side) != item["path"] or item["path"] != snapshots[side]["path"]
                   or digest(item["path"]) != item["sha256"] or item["sha256"] != snapshots[side]["sha256"]
                   for side, item in detection.items()):
                raise ValueError("M5 调用参数或输入指纹与离线检测回执不一致")
            data["offline_detection_inputs"] = detection
    assessment = facts.get("quality_assessment") or {}
    if (assessment.get("repair") or {}).get("derived"):
        data["quality_assessment"] = assessment
        data["quality_t2_inputs"] = _quality_t2_inputs(assessment, calls)
    if draft and data.get("quality_assessment", {}).get("repair"):
        data["detection_t2"] = _detect_t2(data, calls)
    if facts.get("model_selection"):
        data["model_selection"] = facts["model_selection"]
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


def _delivery_file(folder, name, expected):
    path = folder / name
    if name != path.name or path.resolve().parent != folder or not expected or digest(path) != expected:
        raise ValueError(f"交付归档文件指纹或位置无效：{path.name}")
    return path


def _detect_t2(handoff, calls):
    from .building_backends import BACKENDS

    detector = BACKENDS.get(handoff["detector"])
    path = next((call["arguments"].get("image_after") for call in calls
                 if call["ok"] and call["tool"] == detector and call["arguments"].get("image_after")), None)
    if path is None:
        return None
    repair = handoff["quality_assessment"]["repair"]
    for kind, item in (("original", repair["original"]["after"]), ("exposure_repaired", repair["derived"])):
        if Path(path) == Path(item["path"]):
            return dict(path=path, sha256=item["sha256"], kind=kind)
    try:
        return dict(path=path, sha256=digest(path), kind="further_processed")
    except OSError:
        return dict(path=path, sha256=None, kind="further_processed")


def _quality_t2_inputs(assessment, calls):
    repair = assessment["repair"]
    receipts = {"original": repair["original"]["after"], "exposure_repaired": repair["derived"]}
    rows = []
    for call in calls:
        tool = call["tool"]
        if not call["ok"] or (tool != "quality_inspect" and not tool.startswith(("alignment_inspect", "alignment_verify"))):
            continue
        actual = call["arguments"].get("after")
        for kind, item in receipts.items():
            if actual and Path(actual) == Path(item["path"]):
                rows.append(dict(tool=tool, kind=kind, filename=PureWindowsPath(actual).name, sha256=item["sha256"],
                                 status=call["result"].get("status")))
                break
    return rows


def _public_provenance(handoff):
    inputs = handoff.get("inputs") or {}
    assessment = handoff.get("quality_assessment") or {}
    repair = assessment.get("repair")
    snapshots = handoff.get("offline_input_snapshots", {})
    detection = handoff.get("offline_detection_inputs", {})
    provenance = {}
    for side, phase in (("before", "T1"), ("after", "T2")):
        original = repair["original"][side]["path"] if repair else inputs.get(side)
        if original:
            provenance[phase] = {"filename": PureWindowsPath(original).name}
        if side in snapshots:
            provenance[phase]["sha256"] = snapshots[side]["sha256"]
        if side in detection:
            item = detection[side]
            provenance["M5_" + phase] = dict(filename=PureWindowsPath(item["path"]).name,
                                             sha256=item["sha256"], kind="run_snapshot")
    quality = {}
    for stage in ("initial", "recheck"):
        if observation := assessment.get(stage):
            quality[stage] = dict(status=observation["status"], warnings=[
                {key: warning[key] for key in ("code", "phases", "label")} for warning in observation["warnings"]])
    if repair:
        derived = repair["derived"]
        quality["exposure_repair"] = dict(filename=PureWindowsPath(derived["path"]).name, sha256=derived["sha256"])
        if detected := handoff.get("detection_t2"):
            provenance["M5_T2"] = dict(filename=PureWindowsPath(detected["path"]).name, sha256=detected["sha256"],
                                       kind=detected["kind"])
        else:
            provenance["M5_T2"] = {"kind": "unconfirmed"}
    return provenance, quality


def _markdown_filename(name):
    return "<code>" + escape(name).replace("[", "&#91;").replace("]", "&#93;") + "</code>"


def export_customer_review(handoff_path, destination):
    """Expose the inputs actually checked before a repaired request stopped."""
    from .building_backends import BACKENDS

    handoff = json.loads(Path(handoff_path).read_text(encoding="utf8"))
    inputs, quality = _public_provenance(handoff)
    used = handoff.get("quality_t2_inputs") or []
    completed = {row["tool"] for row in handoff["steps"] if row["ok"]}
    if (handoff["outcome"] != "needs_review" or not used or "exposure_repair" not in quality
            or completed.intersection((*BACKENDS.values(), "stats_report"))):
        return None
    repair = handoff["quality_assessment"]["repair"]
    original_hash = repair["original"]["after"]["sha256"]
    derived = quality["exposure_repair"]
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    geometry = handoff["quality_assessment"].get("geometry_status")
    report = dict(schema_version=1, outcome="needs_review", geometry_status=geometry, input_provenance={"T1": inputs["T1"],
                  "T2": dict(inputs["T2"], sha256=original_hash)}, quality=quality, quality_t2_inputs=used,
                  change_mask_generated=False, change_report_generated=False,
                  files={"markdown": "manual-handoff.md", "json": "manual-handoff.json"})
    lines = ["# 双期建筑变化人工交接", "", "状态为待人工复核。未生成变化掩膜和统计报告。", "",
             f"T1（前期）{_markdown_filename(inputs['T1']['filename'])}。",
             f"T2（后期原图）{_markdown_filename(inputs['T2']['filename'])}，SHA-256 为 `{original_hash}`。",
             f"T2（亮度匹配派生图）{_markdown_filename(derived['filename'])}，SHA-256 为 `{derived['sha256']}`。",
             "", "## 实际检查的 T2", ""]
    for row in used:
        phase = "M2 质量检查" if row["tool"] == "quality_inspect" else "M3 几何检查"
        kind = "原图" if row["kind"] == "original" else "亮度匹配派生图"
        status = f"结果为 `{row['status']}`。" if row["status"] else ""
        lines.append(f"- {phase}（`{row['tool']}`）使用{kind} {_markdown_filename(row['filename'])}。{status}")
    if geometry == "unknown":
        lines += ["", "几何状态仍无法确认，流程停在人工复核。"]
    lines += ["", "请对照本机原图和派生图的指纹，复核亮度修复与几何结果后再决定是否重新提交。",
              "", "[结构化交接](manual-handoff.json)"]
    with TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "review"
        folder.mkdir()
        (folder / "manual-handoff.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        (folder / "manual-handoff.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        folder.rename(destination)
    return destination


def _normalize_nodata(selected, valid_mask, pending_mask, pixels):
    """Encode unavailable pixels in the customer TIFF while preserving its dataset mask."""
    import numpy as np
    import rasterio

    def coverage(path, grid):
        with rasterio.open(path) as layer:
            values = layer.read(1)
            if (layer.count != 1 or values.shape != grid[2] or not np.isin(values, (0, 1)).all()
                    or (layer.crs is not None and (layer.crs, layer.transform) != grid[:2])):
                raise ValueError("范围掩膜与所选网格不一致")
        return values == 1

    with rasterio.open(selected) as raster:
        if raster.driver != "GTiff" or raster.count != 1 or raster.dtypes != ("uint8",) or raster.nodata != 255:
            raise ValueError("不完整交付的所选掩膜必须为单波段 uint8 GeoTIFF，声明 NoData 为 255")
        grid = (raster.crs, raster.transform, raster.shape)
        flags = raster.mask_flag_enums
        internal = raster.read_masks(1)
        values = raster.read(1)
    valid = coverage(valid_mask, grid)
    if (not np.array_equal(valid, internal > 0) or int(valid.sum()) != pixels["valid"]
            or not np.isin(values[valid], (0, 1)).all() or int((values[valid] == 1).sum()) != pixels["changed"]
            or (pending_mask is not None and not np.array_equal(coverage(pending_mask, grid), ~valid))):
        raise ValueError("所选掩膜、已核验有效区或报告统计不一致")
    if (values[~valid] == 255).all():
        return False
    values[~valid] = 255
    with rasterio.open(selected, "r+") as raster:
        raster.write(values, 1)
    with rasterio.open(selected) as raster:
        if ((raster.crs, raster.transform, raster.shape) != grid or raster.nodata != 255
                or raster.mask_flag_enums != flags or not np.array_equal(raster.read_masks(1), internal)
                or not np.array_equal(raster.read(1), values)):
            raise ValueError("客户 GeoTIFF 无法保留原坐标、掩膜及有效区像素")
    return True


def export_customer_delivery(handoff_path, destination):
    """Build a self-contained view of an already finalized building delivery."""
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    handoff_path = Path(handoff_path).resolve()
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    source = handoff_path.parent
    handoff = json.loads(handoff_path.read_text(encoding="utf8"))
    outcome = handoff["outcome"]
    if outcome not in ("delivered", "partially_delivered"):
        raise ValueError("仅已核验交付可生成客户目录")
    for item in handoff["reports"].values():
        _delivery_file(source, item["local_path"], item["sha256"])
    row = json.loads((source / handoff["reports"]["json"]["local_path"]).read_text(encoding="utf8"))["building"]
    selected = row["review_decision"]["selected"]["sha256"]
    if row["status"] != "ok" or selected != handoff["mask_sha256"]:
        raise ValueError("统计与已核验所选掩膜指纹不一致")

    coverage = handoff["coverage"]
    role_names = {"selected": "所选变化预测掩膜", "valid": "有效范围", "trusted": "独立核实范围",
                  "estimated": "刊发网格估计范围", "pending": "待复核范围"}
    assets = {"selected": {"path": handoff["mask"], "sha256": selected}}
    for key, role in (("mask", "valid"), ("trusted", "trusted"), ("estimated", "estimated"), ("pending", "pending")):
        if coverage.get(key):
            assets[role] = coverage[key]

    with TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "delivery"
        folder.mkdir()
        files = {}
        dimensions = {}
        spatial = None
        for role, item in assets.items():
            asset = _delivery_file(source, item["path"], item["sha256"])
            name = "mask" if role == "selected" else role
            local = copy_artifact(folder, name, asset, item["sha256"])
            files[role] = {key: value for key, value in local.items() if key != "source"}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NotGeoreferencedWarning)
                with rasterio.open(folder / local["path"]) as raster:
                    dimensions[role] = (raster.width, raster.height)
                    if role == "selected":
                        if raster.nodata is not None:
                            files[role]["nodata"] = raster.nodata
                        if raster.crs is not None:
                            units = "degree" if raster.crs.is_geographic else raster.crs.linear_units
                            spatial = dict(crs=raster.crs.to_string(), coordinate_unit=units,
                                           bounds_xy=list(raster.bounds), affine=list(raster.transform)[:6])
            for key in ("pixels", "changed_pixels"):
                if key in item:
                    files[role][key] = item[key]

        width, height = dimensions["selected"]
        if any(size != (width, height) for size in dimensions.values()):
            raise ValueError("范围掩膜尺寸与所选网格不一致")
        total = width * height
        pixels = {key: row["pixels"][key] for key in ("changed", "valid", "share")}
        valid = pixels["valid"]
        if (coverage.get("total_pixels") not in (None, total) or coverage.get("valid_pixels") not in (None, valid)
                or not 0 <= pixels["changed"] <= valid <= total or (outcome == "partially_delivered" and "pending" not in assets)):
            raise ValueError("交付网格范围与统计证据不一致")
        selected_file = files["selected"]
        selected_file["source_sha256"] = selected_file["sha256"]
        if valid < total:
            if "valid" not in files:
                raise ValueError("不完整交付缺少已核验有效区掩膜")
            pending_file = files.get("pending")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NotGeoreferencedWarning)
                selected_path = folder / selected_file["path"]
                if _normalize_nodata(selected_path, folder / files["valid"]["path"],
                                     folder / pending_file["path"] if pending_file else None, pixels):
                    selected_file["sha256"] = digest(selected_path)
        regions = row["regions"]
        region_items = [{key: item[key] for key in ("id", "area_pixels", "bbox", "centroid_xy")}
                        for item in regions["items"]]
        region_summary = dict(count=regions["count"], min_pixels=regions["min_pixels"],
                              connectivity=regions["connectivity"], items=region_items)
        whole_valid_estimated = bool(handoff.get("native_grid_estimate"))
        estimated = whole_valid_estimated or "estimated" in files
        scope = dict(valid_pixels=valid, total_pixels=total, pending_pixels=total - valid,
                     estimate_scope="valid_extent" if whole_valid_estimated else "estimate_mask" if estimated else None)
        report = dict(schema_version=1, outcome=outcome, reports={"markdown": "report.md", "json": "report.json"},
                      grid=dict(width=width, height=height, coordinate_unit="pixel", origin="top_left",
                                pixel_bounds=[0, 0, width, height], right_bottom_exclusive=True,
                                spatial_reference=spatial),
                      scope=scope, pixels=pixels, regions=region_summary, masks=files)
        inputs, quality = _public_provenance(handoff)
        if inputs:
            report["input_provenance"] = inputs
        if quality:
            report["quality"] = quality
        area = row.get("area_m2")
        if area:
            report["area_m2"] = {key: area[key] for key in ("status", "value", "pixel_area") if key in area}

        heading = "部分交付" if outcome == "partially_delivered" else "交付"
        lines = ["# 双期建筑变化检测", "", f"状态为{heading}。", "",
                 f"有效范围为 {valid:,} / {total:,} 像素。待复核 {total - valid:,} 像素。",
                 f"有效范围内预测变化 {pixels['changed']:,} 像素，占 {pixels['share']:.2%}，共 {regions['count']:,} 片。",
                 "变化值来自本次模型预测。零变化时仍可结合双期原图或独立标注核查深阴影和疑似变化。",
                 "", "## 网格与范围", "",
                 f"网格为 {width} 列 × {height} 行。列、行从左上角的 (0, 0) 起算，"
                 f"范围与区域框按 [左, 上, 右, 下) 表示，完整范围为 [0, 0, {width}, {height})。",
                 "各掩膜按同一网格逐像素叠加。范围掩膜以 1 标记该范围。",
                 "范围外或待复核像素的变化状态未判定。"]
        if spatial:
            lines.append(f"所选掩膜保存坐标系 {spatial['crs']}。空间坐标单位为 {spatial['coordinate_unit']}。")
        else:
            lines.append("交付网格用原像素行列定位。")
        if valid < total:
            lines.append("所选 GeoTIFF 以物理像素值 255 表示未交付区域，并保留内部有效掩膜。")
        if area and area["status"] == "ok":
            lines.append(f"核验统计报告给出的预测变化面积为 {area['value']:g} 平方米。")
        if whole_valid_estimated:
            lines.append("有效范围采用刊发原生网格估计，独立几何核验尚未达到交付条件。")
        elif estimated:
            lines.append("估计范围采用刊发原生网格，独立几何核实范围见对应掩膜。")
        elif coverage["source"] == "independently_verified_tiles":
            lines.append("有效范围对应通过独立几何检查的窗口。")
        if inputs:
            lines += ["", "## 输入时序", ""]
            for phase, label in (("T1", "前期"), ("T2", "后期")):
                if phase in inputs:
                    source_input = inputs[phase]
                    fingerprint = f"，SHA-256 为 `{source_input['sha256']}`" if "sha256" in source_input else ""
                    lines.append(f"- {phase}（{label}）{_markdown_filename(source_input['filename'])}{fingerprint}。")
                if handoff.get("offline_detection_inputs"):
                    lines.append(f"- M5 的 {phase} 使用同指纹的运行快照。")
        if quality:
            lines += ["", "## 质量记录", ""]
            if initial := quality.get("initial"):
                warnings_text = "、".join("/".join(item["phases"]) + " " + item["label"] for item in initial["warnings"])
                lines.append("首次质检告警为 " + warnings_text + "。" if warnings_text else "首次质检无告警。")
            if repair := quality.get("exposure_repair"):
                lines.append(f"T2 亮度匹配派生文件为 {_markdown_filename(repair['filename'])}，SHA-256 为 `{repair['sha256']}`。")
                m5 = inputs["M5_T2"]
                if m5["kind"] == "unconfirmed":
                    lines.append("现有归档缺少 M5 实际使用的 T2 回执。")
                else:
                    kind = {"original": "原图", "exposure_repaired": "亮度匹配派生图",
                            "further_processed": "进一步处理的派生图"}[m5["kind"]]
                    lines.append(f"M5 实际使用的 T2 为{kind} {_markdown_filename(m5['filename'])}，SHA-256 为 `{m5['sha256']}`。")
                if recheck := quality.get("recheck"):
                    warnings_text = "、".join(item["label"] for item in recheck["warnings"])
                    lines.append("派生 T2 重检告警为 " + warnings_text + "。" if warnings_text else "派生 T2 重检无告警。")
        lines += ["", "## 文件", "", "- [结构化报告](report.json)"]
        lines.extend(f"- [{role_names[role]}]({item['path']})" for role, item in files.items())
        (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        folder.rename(destination)
    return destination
