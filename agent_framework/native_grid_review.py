"""Route an estimate on a verified published grid when geometric similarity is inconclusive."""
import json
from pathlib import Path
import re

from agent_framework.evidence_gates import RECHECK_REASONS, gradient_warning_sides
from agent_framework.position_review import description
from agent_framework.review_handoff import digest


TOOL = "native_grid_verify"
MODE = "native_product_reference_grid"
TITLE = "刊发原生网格建筑变化估计"
LIMIT = "本次已核验双期影像的刊发配对和原生窗口。地物残余位置误差尚未独立量测，不能确认达到 1 像素以内。边界及细小斑块需结合双期原图判读。"
SOURCE_ONLY_REASONS = {"insufficient_texture", "ambiguous_repeated_texture"}
STRICT_SCOPE = re.compile(
    r"精(?:确|准|细|度)配准|高精度|严格(?:像素|配准|几何|对齐)|亚像(?:元|素)|逐(?:像素|像元)(?:精确|一致|一一|对齐|对应|验证)|"
    r"先(?:执行|做|完成|进行)?(?:图像|影像|几何)?配准(?!检查|核验|复核|筛查)|配准后(?:才|再)|"
    r"(配准|对齐|定位|几何|位置).{0,8}(精度|误差|误差界|验收|合格证)|"
    r"(?:[≤≦<]|不超过|小于|至多|最多|within|at most)\s*=?\s*(?:0(?:\.\d+)?|1(?:\.0+)?|[一半])\s*(?:像素|像元|px|pixels?)|"
    r"(?:0(?:\.\d+)?|1(?:\.0+)?|[一半])\s*(?:像素|像元|px|pixels?)\s*(?:以内|以下)|"
    r"sub[- ]?pixel|(?:precis\w+|high[- ]accuracy)\s+(?:co[- ]?)?registration|"
    r"地物定位|法定|权属|独立核验真值|ground truth|\bTRE\b",
    re.I,
)
CLAUSE = r"[^。；;！？!?\n]"
ESTIMATE_TERMS = r"(?:刊发|发布|出版)(?:原生)?(?:网格|格网)(?:估计)?|刊发估计|估计(?:的)?(?:许可|授权|权限)"
WITHDRAWAL = (
    r"撤回|撤销|收回|取消|作废|失效|无效|不再|不(?:接受|同意|授权|许可|允许|采用|可以|批准|要|使用|得|能|用|许)"
    r"|禁止|禁用|拒绝|暂缓|暂停|待确认|暂不|勿"
)
INDEPENDENT_PROOF = (
    rf"独立{CLAUSE}{{0,6}}(?:配准|对齐|几何){CLAUSE}{{0,10}}(?:证据|证明|核验|复核|结果|结论|验证|回执|量测|测量)"
    rf"|独立(?:核验|验证|复核|实测){CLAUSE}{{0,10}}(?:配准|对齐|几何)"
)
MISSING_PROOF = (
    r"缺少|缺乏|未(?:能)?(?:取得|获取|获得|得到|提供|确认|通过|完成)|没有|拿不到|找不到|"
    r"无法(?:取得|获得|获取|确认)|无(?=可靠|有效|充分|独立)|不足|不充分|不可靠|不通过"
)
HANDOFF = (
    r"(?:转(?:交|给)?|交(?:由|给)?|移交|改由|提交)人工|人工(?:审核|审查|审阅|复审|复核|核验|处理|确认|判读)"
    r"|(?:不得|禁止|不(?:要|能|可|允许)|勿|暂停|停止)(?:自动|继续|直接)?(?:检测|推理|交付|处理|出(?:具)?报告)"
)
INDEPENDENT_REQUIRED = re.compile(
    rf"(?:{MISSING_PROOF}){CLAUSE}{{0,14}}(?:{INDEPENDENT_PROOF}){CLAUSE}{{0,20}}(?:{HANDOFF})"
    rf"|(?:{INDEPENDENT_PROOF}){CLAUSE}{{0,8}}(?:{MISSING_PROOF}){CLAUSE}{{0,18}}(?:{HANDOFF})"
    rf"|(?:必须|务必|要求|仅当|只有|须|需|(?:只|仅)(?:接受|认可|以)){CLAUSE}{{0,14}}(?:{INDEPENDENT_PROOF})"
)


def authorization_withdrawn(question, target):
    return bool(re.search(rf"(?:{WITHDRAWAL}){CLAUSE}{{0,28}}(?:{target})"
                          rf"|(?:{target}){CLAUSE}{{0,23}}(?:{WITHDRAWAL})"
                          rf"|(?:只有|仅在|须经|需经|先经){CLAUSE}{{0,18}}(?:确认|批准){CLAUSE}{{0,18}}(?:{target})"
                          rf"|(?:撤回|撤销|收回|取消)(?:了)?(?:上句|上文|上述|先前|刚才|前面)"
                          rf"{CLAUSE}{{0,10}}(?:许可|授权|同意)", question))


def requires_independent_geometry(question):
    return INDEPENDENT_REQUIRED.search(question) is not None


def scope_allows_estimate(question):
    return (STRICT_SCOPE.search(question) is None
            and not requires_independent_geometry(question)
            and not authorization_withdrawn(question, ESTIMATE_TERMS))


def fingerprints(pair):
    return {role: dict(path=path, sha256=digest(path)) for role, path in pair.items()}


def usable_quality(quality, support):
    """Require observed validity and measurable texture in both inputs."""
    try:
        flags = quality["heuristic_flags"]
        if flags and (not support or support.get("flags") != flags or support.get("accepted") is False
                      or not gradient_warning_sides(flags)):
            return None
        images = quality["images"]
        if any(images[role]["validation"]["valid"] is not True or images[role]["texture_assessment"] != "measurable"
               or any(f"{role}.{flag}" not in flags for flag in images[role]["heuristic_flags"])
               for role in ("before", "after")):
            return None
        return dict(config=quality["config_version"], flags=flags, corroboration=support, images={role: {
            key: images[role][key] for key in ("validation", "texture_assessment", "heuristic_flags")}
            for role in ("before", "after")})
    except (KeyError, TypeError):
        return None


def inconclusive_geometry(inspected, resolved):
    if (inspected.get("status") != "unknown" or inspected.get("reason") not in (RECHECK_REASONS | SOURCE_ONLY_REASONS)
            or resolved.get("status") != "unknown" or resolved.get("reason") != inspected["reason"]):
        return False
    local = inspected.get("local_motion_check", {})
    if (local.get("method") != "reciprocal_local_motion_v1"
            or local.get("status") != "no_verified_displacement"
            or type(local.get("searched_patches")) is not int or local["searched_patches"] <= 0):
        return False
    rigid = resolved.get("independent_evidence")
    if rigid is not None and (rigid.get("method") != "opencv_reciprocal_template_v1" or rigid.get("status") != "unknown"
                              or rigid.get("reason") not in {"fewer_than_six_reciprocal_landmarks", "rigid_fit_failed"}):
        return False
    # For these unknown reasons the earlier tool did not establish its candidate as measured displacement.
    return True


def verified_source(evidence, encoded_inputs):
    def sha256(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

    try:
        source = evidence["source"]
        product = evidence["native_product"]
        window = evidence["window"]
        parents = evidence["parents"]
        return (evidence["status"] == "verified" and evidence["mode"] == MODE
                and evidence["basis"] == "ordered_native_product_window"
                and evidence["certifies_pixel_alignment"] is False and evidence["inputs"] == encoded_inputs
                and sha256(evidence["index_sha256"]) and sha256(source["artifact_sha256"])
                and bool(source["dataset"]) and bool(source["revision"]) and source["row"] is not None
                and bool(product["reference_grid"]) and bool(product["registration_evidence"])
                and bool(product["source_url"]) and "registration_bound_px" in product
                and len(window) == 4 and all(type(value) is int and value >= 0 for value in window)
                and window[2] - window[0] == window[3] - window[1] == 256
                and set(parents) == {"before", "after"} and all(Path(path).is_absolute() for path in parents.values())
                and all(set(evidence[field]) == set(parents) and all(sha256(value) for value in evidence[field].values())
                        for field in ("pixel_sha256", "parent_sha256"))
                and evidence["pixel_sha256"]["before"] != evidence["pixel_sha256"]["after"])
    except (KeyError, TypeError, ValueError):
        return False


def label_reports(directory, files, results, estimate):
    """Carry the M7 values and source caveat together in the Agent's delivered copies."""
    row = results["building"]
    row["estimate_basis"] = estimate
    limitations = estimate["limitations"]
    row["interpretation"] = "\n".join(filter(None, (TITLE + "。" + limitations, row.get("interpretation"))))
    json_path = directory / "statistics_json.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    md_path = directory / "statistics_markdown.md"
    source = estimate["source_verification"]["source"]
    window = estimate["source_verification"]["window"]
    context = f"刊发来源 {source['dataset']}，版次 {source['revision']}，原景记录 {source['row']}，窗口 {window}。"
    context += f" 实际检测后端 {estimate['detector']}。"
    if "position_uncertainty" in estimate:
        position = estimate["position_uncertainty"]
        context += (f"\n\n{description(position)}\n\n[位置不确定区域掩膜]({position['mask']})"
                    "。区域同初始预测原生坐标，像素值 1 表示位置不确定。")
    flags = estimate["quality_evidence"]["flags"]
    if flags:
        context += "\n\n保留原始质量告警 " + "、".join(flags) + "。继续处理所依据的实测证据随 JSON 交付。"
    module7 = Path(files["markdown"]).read_text(encoding="utf-8")
    md_path.write_text(f"# {TITLE}\n\n{limitations}\n\n{context}\n\n{module7}", encoding="utf-8")
    return dict(files, markdown=str(md_path), json=str(json_path))
