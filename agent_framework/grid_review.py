"""Orchestrate dataset-matched window inference and restore the original grid."""
import json
from pathlib import Path
from math import isclose, hypot
import re
from shutil import copyfile
from uuid import uuid4

from .evidence_gates import RECHECK_REASONS, corroborate_quality, resolve_alignment, rigid_identity
from . import native_grid_review
from .native_grid_review import authorization_withdrawn, fingerprints
from .review_handoff import digest

ESTIMATE_MODES = ("fixed_plus", "adaptive_plus")
CUT_TERMS = r"切窗|切块|分块"
STRICT_GEOMETRY = re.compile(
    r"(?:对齐|配准|定位|几何|位置)[^。；;！？!?\n]{0,16}(?:误差|残差|偏差|精度)"
    r"|(?:实测|量测|实量|测量)[^。；;！？!?\n]{0,12}(?:对齐|配准|残差|误差|偏移|位移|错位)"
    r"|(?:误差|残差|偏差)[^。；;！？!?\n]{0,12}(?:实测|量测|实量|测量)"
    r"|亚像(?:素|元)(?:级)?(?:配准|对齐|定位)"
    r"|(?:只|仅)(?:接受|采用|交付|允许)(?:有|基于)?实测|(?:alignment|registration)\s+(?:error|residual|tolerance)", re.I)
PIXEL_COUNT = r"(\d+(?:\.\d+)?|\.\d+|[一二两三四五六七八九十半])\s*(?:像素|像元|px\b|pixels?\b)"
ONE_PIXEL = re.compile(
    r"(?:[≤≦]|<=|不超过|至多|最多|within|at most)\s*(?:1(?:\.0+)?|一)\s*(?:像素|像元|px\b|pixels?\b)"
    r"|(?<![.\d])(?:1(?:\.0+)?|一)\s*(?:像素|像元|px\b|pixels?\b)\s*(?:以内|以下)", re.I)

def requested(question):
    return "建筑" in question and bool(re.search(CUT_TERMS, question))


GRID_INTENT = """
本轮可能是整景任务。请额外返回 grid 对象，其中 tile、inspect、detect、restore 四个字符串分别逐字引用
用户授权分块、要求每块先检查质量及对齐、通过后才检测、按原位还原的原文。一个字段可引用完整短句。
缺少肯定授权时对应字段留空。grid.supported 是布尔值，仅当用户全部要求可由 256 像素规则切块、
逐块检查、已匹配检测器的原始预测、整图拼接和像素覆盖统计满足时为 true。用户未指定尺寸或后端可接受默认值。
额外要求或限制无法满足、禁止或有歧义时为 false。按全文处理否定和条件。仅对通过检查的块做检测属于条件授权。
保留原预测可由默认 retain 策略表达。数据提供方“已经配准”等明确陈述可作为 alignment_quote。
单窗多视图复核与重叠窗纠错不适用于整景处理。
明确要求按原始像素行列切窗及允许刊发原生网格估计时，可保留原位拼接授权。
"""


def supported(question, data):
    intent = data.get("grid")
    if not isinstance(intent, dict) or intent.get("supported") is not True:
        return False
    if data.get("view_correction") or (affirmed(question, {"允许按原始像素行列切窗"})
                                       and authorization_withdrawn(question, CUT_TERMS)):
        return False
    no_review = r"\s*(?:请\s*)?(?:别|不要|不得|禁止|无需|不用|不需要|不允许|不使用|不做|不进行|跳过)(?!\s*(?:只|仅))"
    for clause in re.split(r"[，,。；;！？!?\n]", question):
        if re.search(r"多视图|多视角|重叠(?:裁窗|窗口?)", clause) and not re.match(no_review, clause):
            return False
    prohibited = r"(?:别|不要|不得|禁止|不允许|不能|不准|严禁|无需|不用|不做|不进行)\s*(?:再|进行|做|自动|直接|做自动|做变化|建筑变化|变化)*(?:分块|切块|检测|推理|拼接|回填)"
    if re.search(prohibited, question):
        return False
    anchors = {"tile": r"切块|分块|切窗", "inspect": r"质量|质检|品质",
               "detect": r"检测|推理", "restore": r"拼|还原|回填|复原"}
    for key, pattern in anchors.items():
        quote = intent.get(key)
        if not isinstance(quote, str) or quote not in question or not re.search(pattern, quote):
            return False
    sizes = re.findall(r"\d+(?:\.\d+)?", intent["tile"])
    return all(value == "256" for value in sizes) and bool(re.search(r"对齐|配准", intent["inspect"]))


def partial_allowed(question):
    """Require a positive standalone instruction for partial delivery."""
    full = r"(?:完整|全景|全图|整景|整图|全量|全部)"
    if (authorization_withdrawn(question, r"(?:部分|局部)交付")
            or re.search(r"(?:不|禁止|勿|严禁|拒绝).{0,5}(?:部分|局部)交付"
                         r"|(?:全部|全景|全图).{0,8}(?:才|后).{0,4}交付"
                         r"|(?:仅|必须|务必).{0,6}交付(?:完整|全景|全图)"
                         rf"|(?:(?:只|仅)(?:能|准|可|允许|接受)?|(?:必须|务必)(?:确保|保证)?)"
                         rf"\s*(?:{full}\s*交付|交付\s*{full})", question)):
        return False
    return affirmed(question, {"允许部分交付", "可以部分交付", "请部分交付"})


def affirmed(question, phrases):
    clauses = re.findall(r"([^。；;！？!?\n]+)([。；;！？!?\n]*)", question)
    return any(clause.strip() in phrases and not re.search(r"[？?]", ending) for clause, ending in clauses)


def geometry_scope(question, *, measured_only=False):
    independent = native_grid_review.requires_independent_geometry(question)
    if measured_only and not independent and not STRICT_GEOMETRY.search(question):
        return None
    strict = [part for part in re.split(r"[，,。；;！？!?\n]", question)
              if STRICT_GEOMETRY.search(part) or native_grid_review.STRICT_SCOPE.search(part)]
    if not strict:
        return "independent" if independent else None
    requirements = "。".join(strict)
    bounds = re.findall(PIXEL_COUNT, requirements, re.I)
    if (ONE_PIXEL.search(requirements) and bounds
            and all(value == "一" or re.fullmatch(r"1(?:\.0+)?", value) for value in bounds)
            and not re.search(r"亚像(?:素|元)|逐(?:像素|像元)(?:精确|一一|一致)|(?<![<≤≦])<(?![=])|小于|不足", requirements)):
        return "one_pixel"
    return "unsupported"


def estimate_allowed(question):
    return (affirmed(question, {"允许按刊发原生网格估计"})
            and geometry_scope(question) is None
            and native_grid_review.scope_allows_estimate(question)
            and not re.search(r"残差|误差|刊发原生网格估计[^。；;！？!?\n]{0,12}(?:须|需|待确认|仅供参考)", question))


def pixel_cut_allowed(question):
    return (affirmed(question, {"允许按原始像素行列切窗"})
            and not authorization_withdrawn(question, CUT_TERMS)
            and not re.search(r"原始像素行列切窗[^。；;！？!?\n]{0,12}(?:须|需|待确认)", question))


def restricted_batch(directory, data, accepted):
    """Bind the original batch only to windows permitted to enter prediction."""
    import numpy as np
    from algorithms.pair_grid.handoff import write_tile

    stage = directory / "checked"
    stage.mkdir()
    for tile in data["tiles"]:
        key = tile["id"]
        for role in ("A", "B", "valid"):
            name = f"{key}_{role}.png"
            if role == "valid" and key not in accepted:
                write_tile(stage / name, np.zeros((256, 256), dtype="uint8"), data["batch"], key, role)
            else:
                copyfile(directory / name, stage / name)
    windows = [dict(tile, valid_pixels=tile["valid_pixels"] if tile["id"] in accepted else 0)
               for tile in data["tiles"]]
    manifest = stage / "manifest.json"
    manifest.write_text(json.dumps(dict(data, tiles=windows, valid_pixels=len(accepted) * 65536)),
                        encoding="utf-8")
    return manifest


def partial_coverage(directory, mask, valid, values, *, mask_name="trusted"):
    """Keep NoData semantics in GeoTIFF and supply M6 with binary values and explicit coverage."""
    import numpy as np
    from PIL import Image
    import rasterio

    selected = directory / "reviewed_extent.tif"
    with rasterio.open(mask) as src, rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(selected, "w", **src.profile) as dst:
            dst.write(np.where(valid, values, 0).astype("uint8"), 1)
            dst.write_mask(valid)
    coverage = {}
    for key, pixels in (("mask", valid), ("pending", ~valid)):
        path = directory / ((mask_name if key == "mask" else key) + ".png")
        Image.fromarray(pixels.astype("uint8")).save(path)
        coverage[key] = dict(path=str(path), sha256=digest(path))
    return str(selected), dict(coverage, source="independently_verified_tiles",
                               valid_pixels=int(valid.sum()), total_pixels=int(valid.size),
                               changed_pixels=int((valid & (values == 1)).sum()), fully_valid=False)


def verify_partial_statistics(coverage, row, decision, review):
    valid = coverage["valid_pixels"]
    changed = coverage["changed_pixels"]
    pixels = row["pixels"]
    valid_mask = coverage["mask"]
    if (decision["valid"] != {"path":str(Path(valid_mask["path"]).resolve()), "sha256":valid_mask["sha256"]}
            or decision["valid_pixels"] != valid or review["valid_pixels"] != valid
            or pixels["valid"] != valid or pixels["changed"] != changed
            or not isclose(pixels["share"], changed / valid) or digest(valid_mask["path"]) != valid_mask["sha256"]):
        raise ValueError("模块六、七统计与交付范围掩膜不一致")
    if "estimated" in coverage:
        layers = [coverage[k] for k in ("trusted", "estimated", "pending")]
        if (sum(layer["pixels"] for layer in layers) != coverage["total_pixels"]
                or sum(layer["pixels"] for layer in layers[:2]) != valid
                or sum(layer["changed_pixels"] for layer in layers[:2]) != changed
                or any(digest(layer["path"]) != layer["sha256"] for layer in layers)):
            raise ValueError("三类交付范围与模块六、七统计不一致")


def estimate_coverage(directory, trusted, estimated, delivered, values):
    import numpy as np
    from PIL import Image

    if np.any(trusted & estimated) or not np.array_equal(trusted | estimated, delivered):
        raise ValueError("可信、估计与实际交付范围不一致")
    regions = {}
    for key, pixels in (("trusted", trusted), ("estimated", estimated), ("pending", ~delivered)):
        path = directory / (key + ".png")
        Image.fromarray(pixels.astype("uint8")).save(path)
        regions[key] = dict(path=str(path), sha256=digest(path), pixels=int(pixels.sum()),
                            changed_pixels=int((pixels & (values == 1)).sum()) if key != "pending" else None)
    return regions


def partial_description(coverage):
    valid, total = coverage["valid_pixels"], coverage["total_pixels"]
    if "estimated" in coverage:
        return (f"实际交付 {valid}/{total} 像素。独立几何可信区 {coverage['trusted']['pixels']} 像素，"
                f"刊发原生网格估计区 {coverage['estimated']['pixels']} 像素，待复核区 {total - valid} 像素。"
                "三类范围分别见 trusted.png、estimated.png、pending.png。"
                + (native_grid_review.LIMIT if coverage["estimated"]["pixels"] else ""))
    return (f"局部交付。变化数字仅覆盖已复核区域 {valid}/{total} 像素。"
            f"其余 {total - valid} 像素待复核，位置见 pending.png。")


def label_partial_reports(directory, files, results, coverage):
    report_json, report_md = directory / "partial.json", directory / "partial.md"
    building = results["building"]
    building["coverage"] = dict(valid=coverage["valid_pixels"], total=coverage["total_pixels"],
                                pending=coverage["total_pixels"] - coverage["valid_pixels"],
                                valid_mask="valid.png", pending_mask="pending.png")
    if "estimated" in coverage:
        building["coverage"]["ranges"] = {
            key: dict(mask=key + ".png", **{k: coverage[key][k] for k in ("pixels", "changed_pixels", "sha256")})
            for key in ("trusted", "estimated", "pending")
        }
        building["coverage"]["estimate_basis"] = native_grid_review.MODE
    report_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    original = Path(files["markdown"]).read_text(encoding="utf-8")
    report_md.write_text(partial_description(coverage) + "\n\n" + original, encoding="utf-8")
    return dict(json=str(report_json), markdown=str(report_md))


def verify_window(review, paths, bound, coordinates, pixel_hashes, alignment, check, slots):
    unresolved = native_grid_review.inconclusive_geometry(alignment, check["alignment_evidence"])
    allowed = ["VERIFY_LOCAL"]
    if slots >= 2 and unresolved and check["estimate_quality"] and check["estimate_authorized"]:
        allowed.append("VERIFY_NATIVE")
    decisions = check["routing_decisions"] = []
    review.facts.setdefault("routing_decisions", {})[check["tile"]] = decisions
    rigid_inconclusive = native_verified = False
    while allowed and slots > 0:
        decision = review.choose_grid_check(tuple(allowed))
        decisions.append(decision)
        action = decision["action"]
        allowed.remove(action)
        slots -= 1
        if action == "VERIFY_LOCAL":
            proof = yield "alignment_verify_rigid", paths
            check["partial_geometry_evidence"] = proof
            if (not isinstance(proof, dict) or proof.get("method") != "opencv_reciprocal_template_v1"
                    or proof.get("inputs") != bound):
                return "conflict"
            motion = proof.get("local_motion_check") or {}
            anchors = proof.get("anchors")
            if proof.get("status") == "aligned":
                return "verified" if rigid_identity(proof, bound) else "conflict"
            if (proof.get("status") != "unknown" or motion.get("status") == "conflict"
                    or proof.get("reason") not in {"fewer_than_six_reciprocal_landmarks", "rigid_fit_failed"}):
                return "conflict"
            # A sparse set of matches can still contain a measured displacement.
            if not isinstance(anchors, list) or any(not isinstance(anchor, dict)
                    or not all(type(anchor.get(axis)) in (int, float) for axis in ("dx", "dy"))
                    or not hypot(anchor["dx"], anchor["dy"]) <= 1 for anchor in anchors):
                return "conflict"
            rigid_inconclusive = True
        else:
            selection = review.facts["model_selection"]
            source = selection["deployment_catalog"]["native_grid"]
            proof = yield native_grid_review.TOOL, paths
            check["native_grid_verification"] = proof
            if not isinstance(proof, dict) or proof.get("index_sha256") != source["index_sha256"]:
                return "conflict"
            if proof.get("status") == "not_found":
                continue
            if not native_grid_review.verified_source(proof, bound):
                return "conflict"
            published, shape = proof["source"], proof.get("parent_shape")
            if (published["dataset"] != selection["dataset"] or type(published["row"]) is not type(source["row"])
                    or any(published[key] != source[key] for key in ("row", "revision"))
                    or proof["window"] != coordinates or proof["pixel_sha256"] != pixel_hashes
                    or not isinstance(shape, list) or len(shape) != 2
                    or any(type(v) is not int for v in shape) or shape[0] < coordinates[3] or shape[1] < coordinates[2]):
                return "conflict"
            parent = dict(inputs=dict(proof["parent_sha256"]), shape=list(shape),
                          artifact_sha256=published["artifact_sha256"])
            if review.facts.setdefault("native_parent_binding", parent) != parent:
                return "conflict"
            native_verified = True
        if rigid_inconclusive and native_verified:
            return "estimated"
    return "pending_review"


def original_preflight_requested(question):
    return question.strip().rstrip("。") in {"请预检原图格式", "请做原图适配预检"}


def needs_original_adapter(contract, grid, pair):
    return (contract.get("workflow_mode") == "fixed" and contract.get("grid_supported")
            and not contract.get("manual_only")
            and all(Path(path).suffix.lower() in {".tif", ".tiff"} for path in pair.values())
            and any(g["bands"] == 4 or g["width"] % 256 or g["height"] % 256
                    for g in (grid["before"], grid["after"])))


def run_original(review, grid, pair):
    contract = review.contract
    if not contract.get("original_adapt_available"):
        review.stop("当前缺少 M1 原图适配工具，请部署相应能力后重试。")
        return
    directory = review.directory / uuid4().hex
    inputs = fingerprints(pair)
    tile = yield "grid_adapt_original", dict(**pair, out=str(directory))
    try:
        receipt = directory / "adaptation.json"
        if Path(tile["receipt"]) != receipt or digest(receipt) != tile["sha256"]:
            raise ValueError("适配回执路径或指纹不符")
        evidence = json.loads(receipt.read_text(encoding="utf-8"))
        if (evidence["grid"] != grid["before"] or fingerprints(pair) != inputs or any(
                {key: evidence["periods"][epoch][key] for key in ("path", "sha256")} != inputs[side]
                for epoch, side in (("T1", "before"), ("T2", "after")))):
            raise ValueError("适配回执与原图或网格不符")
        common = directory / "common_valid.tif"
        if evidence["common_valid"]["path"] != common.name or digest(common) != evidence["common_valid"]["sha256"]:
            raise ValueError("共同有效区指纹不符")
    except (OSError, TypeError, KeyError, ValueError) as exc:
        review.stop(f"原图适配回执未通过核验。{exc}")
        return
    current = review.facts["original_adaptation"] = dict(
        receipt=str(receipt), receipt_sha256=tile["sha256"], common_valid=str(common),
        common_valid_sha256=evidence["common_valid"]["sha256"], common_valid_pixels=evidence["common_valid_pixels"],
        eligible_windows=evidence["eligible_windows"], pending_valid_pixels=evidence["pending_valid_pixels"])
    review.facts["inputs"] = pair
    note = (f"原图适配保留共同有效 {current['common_valid_pixels']} 像素，"
            f"{len(current['eligible_windows'])} 个完整候选窗，"
            f"{current['pending_valid_pixels']} 个原图有效像素待核查。"
            f"共同有效区文件：{common}。")
    if contract["original_preflight_only"]:
        review.stop("原图预检已完成。本请求仅授权格式和覆盖诊断。" + note)
        return
    minimum = evidence["minimum_review_calls"]
    if minimum > contract["grid_budget"]:
        review.stop(f"候选窗的质量和对齐检查至少需要 {minimum} 次调用，超过本轮 {contract['grid_budget']} 次预算。"
                    "继续检测还需已核实的同域后端。请提供有匹配后端的已登记小窗。" + note)
        return
    if (len(evidence["windows"]) != 1 or evidence["eligible_windows"] != ["y0_x0"]
            or not contract["original_restore_available"]):
        review.stop("当前原图适配交付需要配套回填工具和一幅已登记、全有效的 256×256 窗。请核对诊断范围后提交。" + note)
        return
    if (yield from review.select_dataset_backend(pair, whole_grid=True)):
        yield from run(review, grid, pair, adaptation=(receipt, tile["sha256"], evidence))
    review.summary += "\n" + note
    if review.facts.get("stop_reason"):
        review.facts["stop_reason"] += "\n" + note
    if review.facts.get("handoff_draft"):
        review.facts["handoff_draft"]["manifest"]["original_adaptation"] = current


def run(review, grid, pair, *, adaptation=None):
    width, height = (grid["before"][k] for k in ("width", "height"))
    total = width * height
    facts = review.facts
    facts.update(grid_pixels=total, inferred_pixels=0, checks=[], inputs=pair)
    contract = review.contract
    if contract.get("manual_only"):
        review.stop("本轮仅授权人工判读或质量检查。原图超过质检工具的 256 像素窗口，未启动分块检测。")
        return
    backend = contract["backend"]
    selection = facts.get("model_selection", {})
    matched = selection.get("backend") == backend
    if (not contract["grid_supported"] or contract.get("view_correction")
            or (backend != "tinycd" and not matched) or contract["mask_policy"] != "retain"
            or contract.get("compare") or contract.get("area_requested")):
        review.stop("整景流程需要明确授权逐块检查、使用已匹配检测器的原始预测和原位拼接。"
                    "多视图复核与重叠窗纠错仅支持符合条件的单窗。")
        return
    if (not grid["same_grid_metadata"] or width % 256 or height % 256 or
            (not adaptation and any(grid[k]["bands"] != 3 or grid[k]["dtype"] != ["uint8"] * 3 for k in pair))):
        review.stop("需要同网格、无填充的 256 像素整数倍 RGB uint8 影像。")
        return
    strict = contract.get("grid_geometry_scope")
    if strict and (strict != "one_pixel" or not contract.get("rigid_verifier_available")):
        review.stop("整景的实测几何门槛无法由当前独立核验工具确认，请转人工。")
        return
    source = (selection.get("deployment_catalog") or {}).get("native_grid")
    estimate_authorized = not strict and contract.get("grid_estimate_allowed") and contract.get("dataset_native_available")
    expanded = (contract.get("workflow_mode") in ESTIMATE_MODES
                and (estimate_authorized or contract.get("grid_pixel_cut_allowed")) and contract.get("rigid_verifier_available")
                and source and all(Path(path).suffix.lower() == ".png" for path in pair.values()))
    independent = bool(strict or expanded)
    if not grid["before"]["crs"] and not contract["alignment_quote"] and not (
            independent and contract.get("grid_pixel_cut_allowed")):
        review.stop("像素坐标影像需要提供方确认原始网格已对齐，再做逐块内容检查。")
        return
    count = total // 65536
    needed = 6 + 2 * count + (count - 1 if backend != "tinycd" else 0)
    if needed > contract["grid_budget"]:
        review.stop(f"{count} 块需要 {needed} 次工具调用，本轮可用 {contract['grid_budget']} 次。")
        return
    partial = ((strict or contract.get("workflow_mode") in {"fixed", "adaptive", *ESTIMATE_MODES})
               and contract.get("grid_partial_allowed")
               and contract.get("rigid_verifier_available"))
    model_inputs = selection.get("inputs") or (fingerprints(pair) if independent else None)
    if adaptation:
        receipt, receipt_pin, original = adaptation
        directory = receipt.parent / "tiles"
        manifest = directory / "manifest.json"
        if original["manifest"]["path"] != "tiles/manifest.json" or digest(manifest) != original["manifest"]["sha256"]:
            review.stop("适配窗清单指纹不符。")
            return
        sources = [str(receipt.parent / name) for name in ("T1_RGB.tif", "T2_RGB.tif")]
    else:
        directory = review.directory / uuid4().hex
        tile = yield "grid_tile", dict(**pair, out=str(directory), size=256, pixel_aligned=True)
        manifest = Path(tile["manifest"])
        sources = [str(Path(pair[k]).resolve()) for k in ("before", "after")]
    if model_inputs and fingerprints(pair) != model_inputs:
        review.stop("已核实数据集的原始双期文件在分块时发生变化，请重新核验。")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    windows = data["tiles"]
    expected = [(x, y) for y in range(0, height, 256) for x in range(0, width, 256)]
    if (manifest != directory / "manifest.json" or data["sources"] != sources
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
                review.stop(f"{key} 需要核验，当前预算不足以完成核验、整景推理和报告。")
                return None
            needed += 1
            reply = yield extra_check

    receipts = {}
    aligned = {}
    estimated = set()
    trusted = set()
    if independent:
        import hashlib
        from PIL import Image
        import rasterio
        from rasterio.windows import Window

    geometry_contract = dict(contract, rigid_verifier_available=False) if independent else contract
    for tile in windows:
        key = tile["id"]
        paths = dict(before=str(directory / f"{key}_A.png"), after=str(directory / f"{key}_B.png"))
        if partial or independent or adaptation:
            receipts[key] = fingerprints(paths)
        if adaptation and any(item["sha256"] != original["window_files_sha256"].get(
                "tiles/" + Path(item["path"]).name) for item in receipts[key].values()):
            review.stop("适配图块与已经核验的回执不符。")
            return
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
        evidence = yield from within_budget(resolve_alignment(paths, alignment, geometry_contract), key)
        if evidence is None:
            return
        check["alignment_evidence"] = evidence
        check["alignment"] = evidence["status"]
        if independent:
            if check["alignment"] != "aligned" and not native_grid_review.inconclusive_geometry(alignment, evidence):
                review.stop(f"{key} 对齐存在冲突或缺少有效的局部位移证据。")
                return
            check["estimate_quality"] = native_grid_review.usable_quality(quality, check.get("gradient_evidence"))
            check["estimate_authorized"] = bool(expanded and estimate_authorized)
            if check["estimate_quality"] is None:
                review.stop(f"{key} 缺少完整的图块质量证据。")
                return
            x, y = tile["x"], tile["y"]
            pixel_hashes = {}
            for side, path in paths.items():
                with rasterio.open(pair[side]) as original:
                    if expanded and (original.driver != "PNG" or original.shape != (height, width)):
                        review.stop("刊发网格核验需要原始 RGB PNG 和已核查的整景尺寸。")
                        return
                    original_pixels = original.read((1, 2, 3) if adaptation else None,
                                                   window=Window(x, y, 256, 256))
                expected_pixels = original_pixels.transpose(1, 2, 0).tobytes()
                with Image.open(path) as tile_image:
                    if tile_image.mode != "RGB" or tile_image.size != (256, 256) or tile_image.tobytes() != expected_pixels:
                        review.stop(f"{key} 图块像素与原始整景对应位置不一致。")
                        return
                pixel_hashes[side] = hashlib.sha256(expected_pixels).hexdigest()
            ox, oy = source["origin"] if expanded else (0, 0)
            coordinates = [ox + x, oy + y, ox + x + 256, oy + y + 256]
            delivery = yield from within_budget(
                verify_window(review, paths, receipts[key], coordinates, pixel_hashes, alignment, check,
                              contract["grid_budget"] - needed), key)
            check["delivery"] = delivery
            if delivery == "conflict" or (delivery == "pending_review" and not partial):
                review.stop(f"{key} 的位置核验证据冲突、未通过或预算不足。")
                return
            if delivery == "verified":
                trusted.add(key)
            elif delivery == "estimated":
                estimated.add(key)
            continue
        if check["alignment"] != "aligned":
            if (partial and evidence["status"] == "unknown" and evidence.get("reason") in RECHECK_REASONS
                    and (evidence.get("local_motion_check") or {}).get("status") == "no_verified_displacement"):
                check["delivery"] = "pending_review"
                continue
            review.stop(f"{key} 对齐检查为 {check['alignment']}。")
            return
        aligned[key] = check
    accepted = set(aligned)
    if independent:
        accepted = trusted | estimated
        if not accepted:
            review.stop("没有完成独立几何核验或刊发档案核验的图块。")
            return
    elif partial:
        if len(accepted) != count:
            if not accepted or not review.choose_local_check("mixed_tile_evidence"):
                review.stop("有图块尚未核实几何，本轮未完成局部复核。")
                return
            accepted.clear()
            for key, check in aligned.items():
                proof = check["alignment_evidence"].get("independent_evidence")
                if not proof:
                    proof = yield from within_budget(
                        iter_rigid(receipts[key]), key)
                    if proof is None:
                        return
                check["partial_geometry_evidence"] = proof
                if (proof.get("method") != "opencv_reciprocal_template_v1" or proof.get("inputs") != receipts[key]
                        or proof.get("status") not in {"aligned", "unknown"}
                        or proof.get("reason") == "conflicting_local_displacement"):
                    review.stop(f"{key} 的独立局部几何核验失败或检测到错位。")
                    return
                if (proof["status"] == "aligned" and proof.get("reason") == "distributed_identity_within_one_pixel"
                        and (proof.get("local_motion_check") or {}).get("status") == "no_verified_displacement"):
                    accepted.add(key)
                check["delivery"] = "verified" if key in accepted else "pending_review"
            if not accepted:
                review.stop("没有通过独立几何核验的图块。")
                return
    if partial or independent or adaptation:
        if (any(digest(item["path"]) != item["sha256"] for sides in receipts.values() for item in sides.values())
                or ((independent or adaptation) and fingerprints(pair) != model_inputs)):
            review.stop("图块内容在检查后已改变。")
            return
        if len(accepted) != count:
            manifest = restricted_batch(directory, data, accepted)
            facts["prediction_grid_manifest"] = str(manifest)
    out = directory / "predictions"
    if backend == "tinycd":
        batch = yield "grid_predict_tiles", dict(manifest=str(manifest), out=str(out))
    else:
        from . import backend_grid
        batch = yield from backend_grid.predict(manifest, out, backend)
    coverage = json.loads(Path(batch["coverage"]).read_text(encoding="utf-8"))
    if (Path(batch["predictions"]) != out or coverage["batch"] != data["batch"] or
            [(r["tile_id"], r["status"]) for r in coverage["tiles"]] != [
                (t["id"], "detected" if t["id"] in accepted else "skipped") for t in windows]):
        review.stop("预测覆盖清单与核验过的窗口不符。")
        return
    restored_path = str(directory / "restored.tif")
    if adaptation:
        restored = yield "grid_restore_original", dict(receipt=str(receipt), receipt_sha256=receipt_pin,
            predictions=str(out), verified_windows=sorted(accepted), out=restored_path)
        if restored["mask"] != restored_path or digest(restored_path) != restored["sha256"]:
            review.stop("原图回填掩膜指纹不符。")
            return
    else:
        restored = yield "grid_restore", dict(manifest=str(manifest), predictions=str(out), out=restored_path)
    mask = restored["mask"]
    import numpy as np
    import rasterio
    with rasterio.open(mask) as ds, rasterio.open(pair["before"]) as src:
        values = ds.read(1)
        valid = ds.read_masks(1) != 0
        expected = np.zeros(valid.shape, dtype=bool)
        for t in windows:
            if t["id"] in accepted:
                expected[t["y"]:t["y"]+256, t["x"]:t["x"]+256] = True
        if (ds.count != 1 or ds.shape != src.shape or ds.transform != src.transform or ds.crs != src.crs
                or ds.nodata != 255 or not np.array_equal(valid, expected)
                or not np.isin(values[valid], [0, 1]).all() or not (values[~valid] == 255).all()):
            review.stop("拼接掩膜未通过原网格、0/1 标签或未核验区检查。")
            return
    facts.update(coverage=batch["coverage"], inferred_pixels=int(valid.sum()), backend=backend)
    if expanded:
        footprint = np.zeros(valid.shape, dtype=bool)
        for t in windows:
            if t["id"] in estimated:
                footprint[t["y"]:t["y"]+256, t["x"]:t["x"]+256] = True
        mask, coverage = partial_coverage(directory, mask, valid, values, mask_name="delivered")
        coverage.update(estimate_coverage(directory, valid & ~footprint, footprint, valid, values),
                        source="separate_geometry_and_native_grid", fully_valid=bool(valid.all()))
        facts["partial_coverage"] = coverage
    elif len(accepted) != count:
        mask, facts["partial_coverage"] = partial_coverage(directory, mask, valid, values)
    geometry = ({"status": "独立几何、刊发估计及待复核范围分别记录"} if expanded and not strict else
                {"status": "交付图块通过一像素独立几何核验", "method": "opencv_reciprocal_template_v1"} if strict else
                {"status": "核验通过的图块 aligned", "method": "opencv_reciprocal_template_v1"}
                if len(accepted) != count else {"status": "逐块 aligned"})
    yield from review.finish_prediction(mask, backend, pair, grid, None, pair["before"], geometry)
    review.summary += f"\n实际检测覆盖 {len(accepted)}/{count} 块，{facts['inferred_pixels']}/{total} 像素。"


def iter_rigid(receipt):
    return (yield "alignment_verify_rigid", {side: item["path"] for side, item in receipt.items()})
