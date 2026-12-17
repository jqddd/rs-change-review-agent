"""Bounded, offline Scene C orchestration on the original T1 pixel grid."""
import json
from hashlib import file_digest
from math import hypot, isfinite
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image
import rasterio

from .building_backends import BACKENDS, DATASET_BACKENDS, catalog_match, prediction_path
from .evidence_gates import corroborate_quality
from .target_geometry import EDGE, MAX_EDGE, check_source, hard_conflict, inspect_target, read_source, target_identity
from .target_landmarks import METHOD as ADAPTIVE_LANDMARKS

FIXED_LANDMARKS = "opencv_reciprocal_template_v1"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def snapshot(path, directory):
    original = Path(path).resolve(strict=True)
    data = read_source(original)
    with rasterio.open(original) as ds:
        if any(Path(item).resolve() != original for item in ds.files):
            raise ValueError("输入依赖外部栅格文件，无法仅用已登记的原图指纹验证。")
    directory.mkdir()
    copy = directory / original.name
    try:
        copy.write_bytes(data)
    except OSError:
        copy.unlink(missing_ok=True)
        raise
    return {"path": str(copy), "original": str(original), "sha256": digest(copy)}


def target_windows(width, height, target):
    if target is not None:
        x, y, w, h = target
        if min(x, y) < 0 or (w, h) != (256, 256) or x + w > width or y + h > height:
            raise ValueError("指定目标须为母图范围内完整的 256×256 像素框。")
        return [list(target)]
    return [[x, y, min(256, width - x), min(256, height - y)]
            for y in range(0, height, 256) for x in range(0, width, 256)]


def grid_scope(paths):
    descriptions = {}
    for role, path in paths.items():
        with rasterio.open(path) as ds:
            descriptions[role] = dict(width=ds.width, height=ds.height, crs=str(ds.crs) if ds.crs else None,
                                      bounds=list(ds.bounds), transform=list(ds.transform)[:6])
    a, b = descriptions.values()
    relation = "unknown"
    if a["crs"] and a["crs"] == b["crs"]:
        a0, b0 = a["bounds"], b["bounds"]
        relation = ("disjoint" if max(a0[0], b0[0]) >= min(a0[2], b0[2])
                    or max(a0[1], b0[1]) >= min(a0[3], b0[3]) else "bounding_boxes_overlap")
    return dict(images=descriptions, geographic_relation=relation)


def require_rgb(path):
    with Image.open(path) as im:
        if (im.format not in ("PNG", "JPEG") or im.mode != "RGB" or getattr(im, "n_frames", 1) != 1
                or "transparency" in im.info or any("nodata" in key.lower().replace("_", "") for key in im.info)):
            raise ValueError("自动目标窗入口仅接收自包含、全有效的 RGB PNG/JPEG。")
    with rasterio.open(path) as ds:
        if (ds.count != 3 or set(ds.dtypes) != {"uint8"}
                or any(any(flag.name != "all_valid" for flag in flags) for flags in ds.mask_flag_enums)):
            raise ValueError("自动目标窗入口未能确认三波段、八位全有效源像素。")


def check_tiles(receipt, sources, box, folder):
    if list(receipt["target_xywh"]) != box:
        raise ValueError("几何回执的母图目标框不一致。")
    if receipt["source_sha256"] != {"t1": sources["before"]["sha256"], "t2": sources["after"]["sha256"]}:
        raise ValueError("几何回执绑定的母图指纹不一致。")
    pair = {}
    for phase, key in (("before", "t1"), ("after", "t2")):
        path = Path(receipt[key + "_path"]).resolve(strict=True)
        if not path.is_relative_to(folder) or digest(path) != receipt[key + "_sha256"]:
            raise ValueError("实际目标窗与几何回执的指纹不符。")
        pair[phase] = dict(path=str(path), sha256=receipt[key + "_sha256"])
    x, y, w, h = box
    with Image.open(sources["before"]["path"]) as parent, Image.open(pair["before"]["path"]) as tile:
        if tile.mode != "RGB" or tile.size != (w, h) or tile.tobytes() != parent.crop((x, y, x+w, y+h)).tobytes():
            raise ValueError("独立地标核验的 T1 像素不属于请求的母图目标坐标。")
    with Image.open(pair["after"]["path"]) as tile:
        if tile.mode != "RGB" or tile.size != (w, h):
            raise ValueError("校正后的 T2 与目标窗尺寸或通道不一致。")
    valid = Path(receipt["valid_mask_path"]).resolve(strict=True)
    if not valid.is_relative_to(folder) or digest(valid) != receipt["valid_mask_sha256"]:
        raise ValueError("实际支持罩与几何回执的指纹不符。")
    with Image.open(valid) as mask:
        pixels = np.asarray(mask)
        if (mask.mode != "L" or mask.size != (EDGE, EDGE) or not np.isin(pixels, [0, 255]).all()
                or np.count_nonzero(pixels) != receipt["valid_pixels"] or receipt["total_pixels"] != EDGE**2):
            raise ValueError("实际支持罩与回执的范围不符。")
    return pair, pixels != 0


def save_geometry_receipt(facts, role, box, path, receipt, sources):
    write_json(path, receipt)
    scope = receipt.get("target_xywh")
    source_sha = receipt.get("source_sha256")
    expected_source = {key: sources[side]["sha256"] for key, side in (("t1", "before"), ("t2", "after"))}
    evidence = dict(target_xywh=list(box), receipt_target_xywh=scope, path=str(path),
                    sha256=digest(path), source_sha256=source_sha,
                    scope_bound=scope == list(box) and source_sha == expected_source,
                    status=receipt["status"], reason=receipt.get("reason"))
    if evidence["scope_bound"]:
        evidence["landmarks"] = {
            key: {"method": proof.get("method"), "count": len(proof["anchors"])}
            for key in ("strict_before", "independent_before", "strict_after", "independent")
            if (proof := receipt.get(key)) and isinstance(proof.get("anchors"), list)
        }
    facts.setdefault("geometry_receipts", {})[role] = evidence


def check_geometry(receipt, sources, box, folder, role="target"):
    if receipt["status"] != "ready":
        raise GeometryStopped(receipt, role)
    pair, valid = check_tiles(receipt, sources, box, folder)
    if not valid.all():
        raise ValueError("实际支持罩未覆盖整个目标。")
    if not target_identity(receipt, pair, {key: sources[side]["path"]
                                          for key, side in (("t1", "before"), ("t2", "after"))}):
        raise ValueError("实际目标未取得绑定双期指纹的独立刚性地标通过回执。")
    return pair


class GeometryStopped(ValueError):
    def __init__(self, receipt, role):
        super().__init__(receipt["reason"])
        self.receipt = receipt
        self.role = role


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def remaining_landmark_diagnosis(proof):
    if proof.get("status") == "aligned":
        return ""
    if proof.get("method") in (FIXED_LANDMARKS, ADAPTIVE_LANDMARKS):
        # These limits describe identity for the two current landmark methods.
        corners = proof.get("corner_displacements")
        if isinstance(corners, list) and len(corners) == 4 and all(
                finite_number(v) and v >= 0 for v in corners):
            if (corner := max(corners)) > 1:
                return f"，四角估计的最大位移为 {corner:.4g} 像素，超过 1 像素上限"
        anchors = proof["anchors"]
        points = [hypot(a["dx"], a["dy"]) for a in anchors if isinstance(a, dict)
                  and all(finite_number(a.get(k)) for k in ("dx", "dy"))]
        if len(points) == len(anchors) and (point := max(points, default=0)) > 1.5:
            return f"，实测地标的最大位移为 {point:.4g} 像素，超过 1.5 像素上限"
        motion = proof.get("local_motion_check")
        if isinstance(motion, dict) and motion.get("method") == "reciprocal_local_motion_v1":
            if motion.get("status") == "conflict":
                return "，局部运动复核发现与整体拟合不一致的位移"
            if motion.get("status") == "unknown":
                return "，局部运动复核未能确定该窗的位移"
    return "，但未达到独立几何复核要求"


def fallback_diagnosis(receipt):
    names = {"minima": "MINIMA", "roma": "RoMa", "hai": "HAI"}
    detail = []
    range_rejections = False
    execution_failure = False
    for row in receipt.get("attempts") or []:
        if not isinstance(row, dict) or not isinstance(row.get("tool"), str):
            continue
        tool = row["tool"]
        if tool not in names:
            continue
        name, status, reason = names[tool], row.get("status"), row.get("reason")
        count = row.get("usable_matches")
        matches = f"，有 {count} 个可用匹配" if type(count) is int and count >= 0 else ""
        if status == "error":
            detail.append(f"{name} 运行失败。")
            execution_failure = True
        elif status == "timeout":
            detail.append(f"{name} 运行超时。")
            execution_failure = True
        elif status == "rejected" and tool in ("minima", "roma") and row.get("name", tool) == tool:
            if reason == "insufficient_support":
                detail.append(f"{name} 的匹配证据不足{matches}。")
            elif reason == "translation_exceeds_16px":
                dx, dy = row.get("estimated_dx"), row.get("estimated_dy")
                if finite_number(dx) and finite_number(dy) and max(abs(dx), abs(dy)) > 16:
                    detail.append(f"{name} 估计 T2 到 T1 的位移为 ({dx:+.8g}, {dy:+.8g}) 像素{matches}，"
                                  "超过适配器每轴 16 像素上限，候选被拒绝。")
                    range_rejections = True
            elif tool == "roma":
                context_failures = {
                    "translation_exceeds_24px": "RoMa 在目标窗估计的平移超出每轴 24 像素的试验范围。",
                    "roma_context_unavailable": "母图没有符合间距要求的完整拟合窗，RoMa 未取得窗外拟合证据。",
                    "roma_context_insufficient_support": "RoMa 的窗外匹配数量或空间分布未达到拟合要求。",
                    "roma_context_inconsistent_translation": "RoMa 的窗外匹配无法用同一个平移解释。",
                    "roma_context_disagrees_with_target": "RoMa 的窗外估计超出允许范围，或与目标窗估计不一致。",
                }
                if reason in context_failures:
                    detail.append(context_failures[reason])
    if range_rejections:
        detail.append("入口的每轴 24 像素上限用于后续检查已被适配器接受的提议。本次停在校正之前。")
    if detail:
        if receipt["reason"] == "fallback_tool_execution_incomplete":
            if not execution_failure:
                detail.append("还有备用配准工具运行失败或超时。")
            detail.append("请联系部署方检查运行环境和工具日志后重试。")
        else:
            detail.append("请核对两期原图的目标位置，或提供覆盖该目标的母图。")
    return "".join(detail)


def geometry_diagnosis(receipt):
    reason = receipt["reason"]
    if reason in ("bounded_tools_exhausted_without_supported_translation", "fallback_tool_execution_incomplete"):
        if detail := fallback_diagnosis(receipt):
            return detail
    if reason == "independent_target_geometry_unverified":
        detail = []
        if receipt.get("proposal_tool") and "forward_t2_to_t1_xy" in receipt:
            dx, dy = [f"{v:+g}" if v else "0" for v in receipt["forward_t2_to_t1_xy"]]
            tool = receipt["proposal_tool"]
            name = "相位配准" if tool == "alignment_inspect" else tool.upper()
            detail.append(f"{name} 提出了 T2 到 T1 的校正候选，几何复核使用的位移为 ({dx}, {dy}) 像素。")
        detail.append("独立地标复核未能确认该窗对齐。")
        strict = receipt.get("strict_after")
        for name, proof in (("固定模板", strict), ("自适应角点", receipt.get("independent"))):
            if not proof or (name == "自适应角点" and proof == strict) or not isinstance(proof.get("anchors"), list):
                continue
            count = len(proof["anchors"])
            sentence = f"{name}找到 {count} 个双向匹配地标"
            residuals = proof.get("residuals")
            residual = (max(residuals, default=0) if isinstance(residuals, list)
                        and all(finite_number(v) for v in residuals) else 0)
            quadrants, fraction = proof.get("quadrants"), proof.get("hull_fraction")
            inliers = proof.get("inliers")
            if count < 6:
                sentence += "，少于最低要求的 6 个"
            elif residual > 1:
                sentence += f"，最大拟合残差 {residual:.4g} 像素，超过 1 像素上限"
            elif type(quadrants) is int and 0 <= quadrants < 4:
                sentence += f"，地标分布只覆盖 {quadrants} 个象限，要求覆盖全部 4 个"
            elif finite_number(fraction) and 0 <= fraction < .25:
                sentence += f"，地标包围范围占目标窗的 {fraction:.1%}，低于 25% 最低要求"
            elif proof.get("method") == FIXED_LANDMARKS and type(inliers) is int and 0 <= inliers < count:
                sentence += f"，仅 {inliers} 个地标与固定模板拟合一致，要求所有地标一致"
            else:
                sentence += remaining_landmark_diagnosis(proof)
            detail.append(sentence + "。")
        detail.append("请提供覆盖目标的原始双期母图，或请部署方核对该目标的独立对应地标。")
        return "".join(detail)
    diagnoses = {
        "bounded_tools_exhausted_without_supported_translation":
            "备用配准工具均完成了检查，未提出符合要求的平移。请核对是否为同一区域的双期原图，或补充覆盖目标的母图。",
        "fallback_tool_execution_incomplete":
            "有备用配准工具运行失败或超时，本次未取得可用平移。请联系部署方检查环境和工具日志后重试。",
        "invalid_proposed_translation":
            "配准工具返回了无效的位移数值，无法继续核验。请联系部署方检查工具回执。",
        "proposed_translation_outside_supported_bounds":
            "配准工具提出的位移超出本入口每轴 24 像素的处理范围。请联系部署方核对两期图的对应区域。",
        "partial_target_support":
            "校正后目标窗缺少母图中的真实源像素。请提供覆盖完整目标窗及其外围的双期母图。",
        "original_control_points_conflict_with_proposed_translation":
            "原目标控制点未能支持建议的平移。请补充目标区域的原始双期母图或独立对应地标。",
        "conflicting_target_motion": "目标内不同位置的位移证据相互冲突，请核对原始双期图。",
        "displacement_exceeds_limit": "相位配准测得的位移超出处理范围，请核对两期图的对应区域。",
        "insufficient_overlap": "相位配准估计的重合范围不足，请核对两期图的目标位置。",
        "unexpected_nontranslation_transform": "配准发现无法用平移处理的变换，请联系部署方检查。",
        "geometry_runtime_failed_see_worker_log": "目标几何检查运行失败。请联系部署方检查环境和运行日志。",
    }
    return diagnoses.get(reason, "目标几何检查未通过。请联系部署方查看逐窗回执，核对输入或运行环境。")


def edge_context(receipt, sources, box, geom_dir, facts):
    """Move the model window into real parent pixels, preserving target coordinates."""
    pair, valid = check_tiles(receipt, sources, box, geom_dir.resolve())
    x, y, w, h = box
    width, height = receipt["parent_wh"]
    with Image.open(sources["after"]["path"]) as parent:
        if parent.size != (width, height):
            raise ValueError("母图尺寸与缺边回执不符。")
    dx, dy = receipt["sampling_t1_to_t2_xy"]
    yy, xx = np.indices((h, w))
    expected = ((0 <= x+xx+dx) & (x+xx+dx <= width-1)
                & (0 <= y+yy+dy) & (y+yy+dy <= height-1))
    if not np.array_equal(valid, expected) or not valid.any() or valid.all():
        raise ValueError("目标支持罩与母图坐标及采样方向不符。")
    with Image.open(pair["after"]["path"]) as image:
        drawn = image.convert("RGBA")
        drawn.putalpha(Image.fromarray(valid.astype(np.uint8) * 255))
        preview = geom_dir / "supported-t2.png"
        drawn.save(preview)
    facts["geometry_support"] = dict(valid_pixels=int(valid.sum()), total_pixels=w*h,
                                      mask=receipt["valid_mask_path"], mask_sha256=receipt["valid_mask_sha256"],
                                      corrected_rgba=str(preview), sha256=digest(preview), nodata_alpha=0)
    # A full supported model window may exist one strip inwards, even when the target itself clips.
    bx = max(x, int(np.ceil(-dx)), 0)
    bx = min(bx, int(np.floor(width-w-dx)), width-w)
    by = max(y, int(np.ceil(-dy)), 0)
    by = min(by, int(np.floor(height-h-dy)), height-h)
    if (bx < 0 or by < 0 or bx+dx < 0 or by+dy < 0 or (bx, by) == (x, y)
            or abs(bx-x) >= w or abs(by-y) >= h):
        raise ValueError("已保存缺边几何有效区；母图无法提供完整的真实上下文窗。")
    prior_motion = (receipt.get("independent_before") or {}).get("local_motion_check") or {}
    if prior_motion.get("status") == "conflict":
        raise ValueError("原目标存在局部运动冲突。")
    original = Path(pair["before"]["path"]).with_name("target-t2-original.png").resolve(strict=True)
    if not original.is_relative_to(geom_dir.resolve()):
        raise ValueError("原目标 T2 的文件不在本次几何目录内。")
    inputs = {"before": pair["before"], "after": {"path": str(original), "sha256": digest(original)}}
    strict = receipt.get("strict_before")
    if (not isinstance(strict, dict) or strict.get("method") != "opencv_reciprocal_template_v1"
            or strict.get("inputs") != inputs or hard_conflict(strict, [dx, dy])):
        raise ValueError("原目标严格几何回执缺失、输入错绑或与实际采样位移冲突。")
    with Image.open(sources["after"]["path"]) as parent, Image.open(original) as tile:
        if (tile.mode != "RGB" or tile.size != (w, h)
                or tile.tobytes() != parent.crop((x, y, x+w, y+h)).tobytes()):
            raise ValueError("原目标严格几何回执的 T2 像素不属于本次母图目标框。")
    context = [bx, by, w, h]
    facts["context_xywh"] = context
    context_dir = geom_dir.parent / "context"
    second = inspect_target(sources["before"]["path"], sources["after"]["path"], context, context_dir)
    context_receipt = context_dir / "geometry.json"
    save_geometry_receipt(facts, "neighbor", context, context_receipt, second, sources)
    facts["context_geometry"] = str(context_receipt)
    full = check_geometry(second, sources, context, context_dir.resolve(), role="neighbor")
    if second["sampling_t1_to_t2_xy"] != [dx, dy]:
        raise ValueError("完整邻窗与原目标的实际校正位移不同。")
    left, top = max(x, bx), max(y, by)
    right, bottom = min(x+w, bx+w), min(y+h, by+h)
    overlap = (left-x, top-y, right-x, bottom-y)
    crop = (left-bx, top-by, right-bx, bottom-by)
    clipped = valid[top-y:bottom-y, left-x:right-x]
    if not clipped.all() or clipped.size != int(valid.sum()):
        raise ValueError("邻窗重合位置与原目标有效罩不一致。")
    proof = second["independent"]
    # Require every supporting patch, including its reciprocal match, in the delivered rectangle.
    radius = proof.get("patch_size", 48) // 2 + 2
    for anchor in proof["anchors"]:
        ax, ay = anchor["x"], anchor["y"]
        for cx, cy in ((ax, ay), (ax + anchor["dx"], ay + anchor["dy"])):
            if not (crop[0]+radius <= cx <= crop[2]-radius and crop[1]+radius <= cy <= crop[3]-radius):
                raise ValueError("邻窗独立地标的取样范围落在拟交付子范围之外。")
    facts["context_landmarks_in_overlap"] = len(proof["anchors"])
    for side in ("before", "after"):
        with Image.open(pair[side]["path"]) as target, Image.open(full[side]["path"]) as neighbor:
            if target.crop(overlap).tobytes() != neighbor.crop(crop).tobytes():
                raise ValueError("目标与完整邻窗在重合区的实际双期像素不一致。")
    return full, [left, top, right-left, bottom-top], crop


def review_quality(call, pair, facts, tools):
    quality = call("quality_inspect", pair)
    flags = quality["heuristic_flags"]
    if (not isinstance(flags, list) or any(quality["images"][side]["validation"]["valid"] is not True
                                           for side in ("before", "after"))):
        raise ValueError("质量检查未确认双期输入有效。")
    facts["quality_flags"] = flags
    if flags:
        steps = corroborate_quality(pair, quality, {"clarity_available": "clarity_inspect" in tools}, facts)
        request = None
        while True:
            try:
                name, arguments = steps.send(request)
            except StopIteration as done:
                if done.value is None:
                    raise ValueError("质量告警未取得佐证：" + "、".join(flags))
                break
            request = call(name, arguments)


def predict(call, backend, bound, facts, folder):
    pair = {side: f["path"] for side, f in bound.items()}
    def check_inputs():
        if any(digest(item["path"]) != item["sha256"] for item in bound.values()):
            raise ValueError("检测输入在独立核验后发生变化。")
    check_inputs()
    response = call(BACKENDS[backend], dict(image_before=pair["before"], image_after=pair["after"]))
    check_inputs()
    selected = prediction_path(response)
    if not selected:
        raise ValueError("检测器未返回可读取的标签掩膜。")
    mask = folder / "m5-label.png"
    copyfile(selected, mask)
    with Image.open(mask) as im:
        labels = np.array(im)
    if labels.shape != (256, 256) or labels.dtype != np.uint8 or not np.isin(labels, [0, 1]).all():
        raise ValueError("检测掩膜须为 256×256 的 0/1 标签。")
    facts.update(m5_inputs=bound, m5_mask=dict(path=str(mask), service_path=selected, sha256=digest(mask)))
    return labels


def assemble(call, result, labels, valid, directory):
    mask, support = directory / "review-label.png", directory / "review-valid.png"
    Image.fromarray(labels).save(mask)
    Image.fromarray(valid).save(support)
    valid_count, changed = int(valid.sum()), int(labels.sum())
    args = dict(mask={"path": str(mask), "foreground": 1}, valid={"path": str(support), "foreground": 1},
                fully_valid=False, methods=[], output_dir=str(directory))
    review = call("review_candidates", args)
    decision = json.loads(Path(review["decision"]).read_text(encoding="utf8"))
    if (decision["selected"] != {"path": str(mask), "sha256": digest(mask)}
            or decision["valid"] != {"path": str(support), "sha256": digest(support)}
            or decision["valid_pixels"] != valid_count or decision["disposition"] != "retain"):
        raise ValueError("M6 选择或支持罩与实际拼接结果不符。")
    source = dict(mask=str(mask), scheme="tinycd", valid_mask=str(support), decision=review["decision"])
    report = call("stats_report", dict(output_dir=str(directory), request={
        "questions": {"building": ["pixels", "regions"]}, "inputs": {"building": source}}))
    row = json.loads(Path(report["json"]).read_text(encoding="utf8"))["building"]
    if (row["status"] != "ok" or row["review_decision"] != decision or row["mask"] != str(mask)
            or row["pixels"]["valid"] != valid_count or row["pixels"]["changed"] != changed
            or not Path(report["markdown"]).is_file()):
        raise ValueError("M7 统计、有效区或掩膜指纹与 M6 不一致。")
    public = directory / "change-mask.png"
    Image.fromarray(np.where(valid != 0, labels, np.uint8(255))).save(public)
    result.update(delivered_pixels=valid_count, changed_pixels=changed, m6=review, m7=report,
                  mask={"file": public.name, "sha256": digest(public), "nodata": 255})


def run(bridge, before, after, target=None, max_calls=None):
    directory = bridge.run_dir
    result = dict(operation="offline_auto", outcome="diagnostic", reason="", windows=[], delivered_pixels=0)
    def call(name, arguments):
        if name not in bridge.tools:
            raise ValueError(f"所需工具未安装或未连接：{name}")
        if max_calls is not None and len(bridge.invocations) >= max_calls:
            raise ValueError("已达到本次 MCP 调用预算。")
        record = bridge.invoke(name, arguments)
        if not record["ok"]:
            raise ValueError(f"{name} 调用失败：{record['error']}")
        payload = record["result"]
        if isinstance(payload, dict) and set(payload) == {"text"}:
            payload = json.loads(payload["text"])
        return payload
    try:
        for path in (before, after):
            check_source(Path(path))
        sources = result["sources"] = {role: snapshot(path, directory / role)
                                       for role, path in (("before", before), ("after", after))}
        paths = {role: item["path"] for role, item in sources.items()}
        scope = result["scope"] = grid_scope(paths)
        width, height = (scope["images"]["before"][k] for k in ("width", "height"))
        scope.update(target_xywh=list(target or (0, 0, width, height)), grid="T1 pixel xywh")
        grid = call("grid_inspect", paths)
        if scope["geographic_relation"] == "disjoint":
            raise ValueError("同一坐标系下双期地理包围框无交集。")
        catalog = result["registration"] = catalog_match(sources)
        if catalog is None:
            raise ValueError("缺少部署方登记的双期有序文件指纹，无法确认同一来源配对。")
        if not grid["same_grid_metadata"]:
            raise ValueError("双期网格元数据不同，无法在本入口建立目标对应关系。")
        for path in paths.values():
            require_rgb(path)
        backend = result["backend"] = DATASET_BACKENDS[catalog["dataset"]]
        if any(name not in bridge.tools for name in (BACKENDS[backend], "quality_inspect", "review_candidates", "stats_report")):
            raise ValueError(f"同域后端 {backend} 或所需质检、复核和统计服务未就绪。")
        if min(width, height) < EDGE or max(width, height) > MAX_EDGE:
            raise ValueError("目标窗几何工具支持每边 256–2048 像素、每期至多 16 MiB 的自包含母图。")
        boxes = target_windows(width, height, target)
        labels = np.zeros((height, width), np.uint8)
        valid = np.zeros_like(labels)
        for box in boxes:
            x, y, w, h = box
            facts = {"target_xywh": box, "status": "stopped", "m5_status": "not_called"}
            result["windows"].append(facts)
            if (w, h) != (256, 256):
                facts["reason"] = "图像边缘不足一个模型输入窗。"
                continue
            folder = directory / f"target-{x}-{y}"
            folder.mkdir()
            first_call = len(bridge.invocations)
            try:
                geom_dir = folder / "geometry"
                receipt = inspect_target(paths["before"], paths["after"], box, geom_dir)
                target_receipt = folder / "geometry.json"
                save_geometry_receipt(facts, "target", box, target_receipt, receipt, sources)
                facts["geometry"] = str(target_receipt)
                if (receipt.get("reason") == "partial_target_support" and receipt["status"] == "stopped"
                        and not receipt.get("roma_disjoint_context")):
                    bound, covered, crop = edge_context(receipt, sources, box, geom_dir, facts)
                else:
                    bound = check_geometry(receipt, sources, box, geom_dir.resolve())
                    covered, crop = box, (0, 0, w, h)
                pair = {side: f["path"] for side, f in bound.items()}
                review_quality(call, pair, facts, bridge.tools)
                patch = predict(call, backend, bound, facts, folder)
                left, top, cw, ch = covered
                l, t, r, b = crop
                if "geometry_support" in facts:
                    clipped = np.full((h, w), 255, dtype=np.uint8)
                    clipped[top-y:top-y+ch, left-x:left-x+cw] = patch[t:b, l:r]
                    path = folder / "edge-target-label.png"
                    Image.fromarray(clipped).save(path)
                    facts["intersection_mask"] = dict(path=str(path), sha256=digest(path), nodata=255)
                labels[top:top+ch, left:left+cw] = patch[t:b, l:r]
                valid[top:top+ch, left:left+cw] = 1
                facts.update(inferred_xywh=covered, model_crop_xyxy=list(crop))
                facts["status"] = "inferred"
            except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                facts["reason"] = str(exc)
                if isinstance(exc, GeometryStopped):
                    facts["diagnosis_geometry"] = exc.role
                    evidence = facts["geometry_receipts"][exc.role]
                    if evidence["scope_bound"]:
                        facts["diagnosis"] = geometry_diagnosis(exc.receipt)
                    elif evidence["source_sha256"] is None and not any(
                            exc.receipt.get(key) for key in ("attempts", "proposal_tool", "strict_before",
                                                             "strict_after", "independent_before", "independent")):
                        facts["diagnosis"] = "几何检查未能完成，未取得几何证据。请联系部署方检查运行回执。"
                    else:
                        facts["diagnosis"] = "几何回执未能绑定到本次双期母图及核验框。请联系部署方核对回执。"
            finally:
                for record in bridge.invocations[first_call:]:
                    if record["tool"] == BACKENDS[backend]:
                        facts["m5_status"] = "response_ok" if record["ok"] else "invocation_failed"
        if not valid.any():
            raise ValueError("没有可交付的目标范围，本次未给出变化结论。各目标窗的处理情况见报告。")
        assemble(call, result, labels, valid, directory)
        for entry in result["windows"]:
            if entry["status"] == "inferred":
                covered = entry["inferred_xywh"]
                entry.update(delivered_xywh=covered, delivered_pixels=covered[2]*covered[3])
        requested = sum(w * h for _, _, w, h in boxes)
        result.update(outcome="delivered" if result["delivered_pixels"] == requested else "partially_delivered",
                      reason=f"目标范围内已核验并交付 {result['delivered_pixels']}/{requested} 像素。")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        result["reason"] = str(exc)
    result["calls"] = [r["tool"] for r in bridge.invocations]
    write_json(directory / "result.json", result)
    lines = ["# 场景 C 自动处理结果", "", result["reason"], "",
             f"业务状态 `{result['outcome']}`。已交付 {result['delivered_pixels']} 像素。"]
    if "mask" in result:
        lines.extend(["", f"[变化掩膜](change-mask.png) 中 0 表示无变化，1 表示变化，255 表示未交付。变化像素共 {result['changed_pixels']}。"])
    if "scope" in result:
        lines.extend(["", f"T1 目标框 (x, y, 宽, 高) 为 {result['scope']['target_xywh']}。"])
    if result["windows"]:
        lines.append("")
    elif result["outcome"] == "diagnostic":
        lines.extend(["", "未调用变化检测（M5），未对目标作出变化判断。"])
    for entry in result["windows"]:
        scope = entry.get("diagnosis", entry.get("reason", "已检测，统计交付未完成。"))
        receipts = entry.get("geometry_receipts", {})
        if entry.get("diagnosis_geometry") == "neighbor":
            scope = "原目标窗存在缺边，已尝试在母图上复核相邻完整窗口。"
        if "delivered_xywh" in entry:
            scope = f"已交付 T1 范围 {entry['delivered_xywh']}，共 {entry['delivered_pixels']} 像素"
        lines.append(f"- {entry['target_xywh']} · {scope}")
        if "neighbor" in receipts:
            for role, label in (("target", "原目标窗"), ("neighbor", "复核邻窗")):
                evidence = receipts[role]
                link = Path(evidence["path"]).relative_to(directory).as_posix()
                detail = ""
                if role == "target":
                    proof = evidence.get("landmarks", {}).get("independent_before")
                    if proof and proof["method"] == "opencv_target_corners_reciprocal_v1":
                        detail = f"修复前自适应角点找到 {proof['count']} 个双向匹配地标。"
                elif entry.get("diagnosis_geometry") == "neighbor":
                    detail = entry["diagnosis"]
                lines.append(f"  {label} {evidence['target_xywh']} · [{label}几何回执]({link}) {detail}".rstrip())
        m5 = {"not_called": "未调用变化检测（M5）。",
              "invocation_failed": "已调用变化检测（M5），调用未取得成功回执。",
              "response_ok": "已收到变化检测（M5）的成功回执。"}[entry["m5_status"]]
        if "delivered_xywh" not in entry:
            m5 += "该窗未给出可交付的变化结论。"
        lines.append("  " + m5)
        if "geometry_support" in entry:
            geometry = entry["geometry_support"]
            preview = Path(geometry["corrected_rgba"]).relative_to(directory).as_posix()
            missing = geometry["total_pixels"] - geometry["valid_pixels"]
            lines.append(f"  [校正后 T2 几何支持预览]({preview}) 共 {geometry['valid_pixels']} 像素，缺 {missing} 像素，透明区无源像素。")
            if "delivered_xywh" in entry:
                lines.append(f"  检测读取母图完整邻窗 {entry['context_xywh']}，窗口位置会影响边缘附近的预测。")
                for label, key in (("邻窗 T1", "before"), ("邻窗 T2", "after")):
                    lines.append(f"  {label} SHA-256 `{entry['m5_inputs'][key]['sha256']}`。")
                mask = entry["intersection_mask"]
                link = Path(mask["path"]).relative_to(directory).as_posix()
                lines.append(f"  原目标支持罩 SHA-256 `{geometry['mask_sha256']}`。"
                             f"[目标有效区预测]({link}) SHA-256 `{mask['sha256']}`。")
    lines.extend(["", "[逐窗回执和工具调用索引](result.json)"])
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return result
