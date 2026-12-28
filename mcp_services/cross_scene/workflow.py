"""Trusted host bridge for attachments. Only the 'public' object may be shown in a conversation."""
import argparse
import asyncio
from datetime import timedelta
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_framework.mcp_bridge import ROOT
from .attachments import prepare_attachments
from .assets import local_file
from .delivery import collect_delivery


_MESSAGES = {
    "missing_uploaded_files": "请补齐所需文件。双期比较需要分别提供前期和后期数据。",
    "duplicate_attachment": "请为各次观测分别提供独立文件，同一附件不能同时代表两个时相。",
    "unknown_attachment": "请从本次授权上传的附件中选择对应文件。",
    "attachment_roles_required": "请标明各个文件的用途，将辅助数据和有效区掩膜与相应观测关联。",
    "probability_dates_required": "请核对概率图的日期和观测时段。每个日期只保留一份已拼接的观测，且只能属于一个时段。",
    "conflicting_observation_metadata": "填写的信息与数据产品记录存在冲突，请按对应时相核对。",
    "priority_conflict": "选模偏好不一致。请确认更看重减少误报、减少漏检、运行速度还是综合表现。",
    "product_conflict": "问题、所选产品或附件信息指向不同结果，请明确希望获得哪一种。",
    "operation_required": "请明确操作方式，例如初始化或更新监测，整图分析或点选查询。",
    "product_required": "同一任务支持多种产品，请补充数据类型和所需的分析结果。",
    "unsupported_rgb_format": "请上传支持的三通道 PNG、JPEG 或 GeoTIFF 影像。",
    "geotiff_required": "专业栅格需要带地理信息的 GeoTIFF 文件。",
    "invalid_series_columns": "时序 CSV 首行请依次填写 date,blue,green,red,nir,swir1,swir2,qa。",
    "split_band_metadata_required": "请先标明掩膜与辅助文件。单独波段需要真实采集日期和唯一的波段名称。",
    "duplicate_spectral_band": "同一天出现了重复波段，请检查所选影像和日期。",
    "metadata_required": "请按所列字段补充原产品的观测信息，避免根据影像外观猜测。",
    "file_extension_required": "请保留原数据格式和相应的扩展名。",
    "band_order_mismatch": "波段信息与文件中的顺序不一致，请核对波段名和编号。",
    "band_calibration_conflict": "缩放系数或偏移量与文件记录冲突，请核对产品说明。",
    "building_registration_required": "请由平台核实建筑影像的来源、前后期关系和共同覆盖范围。",
    "approved_policy_required": "当前产品缺少部署方核准的处理策略，请联系平台配置。",
    "estimate_permission_conflict": "当前流程只能提供估计结果，无法满足严格量测要求。",
    "specialist_spatial_output_not_bound": "当前专业产品不支持请求的附加统计，请先确认所需的原生产物。",
    "observation_order_required": "请标明哪份是前期、哪份是后期，或给各份影像补充真实采集日期。上传顺序不能证明拍摄时间。",
    "event_or_roles_required": "请提供洪水事件日期，或明确标出两份灾前影像和一份灾后影像。",
    "invalid_temporal_order": "请核对各期采集日期，前期应早于后期。",
    "conflicting_acquisition_dates": "填写的采集日期与文件记录不符，请核对原始观测信息。",
    "event_date_out_of_range": "请核对事件日期与前后期观测日期。",
    "iso_date_required": "请按年、月、日补充真实日期，例如 2025-06-01。",
    "per_observation_facts_required": "请按时相分别填写观测日期，不能将同一天套用到全部影像。",
    "valid_support_required": "请提供同网格的有效区掩膜，或根据数据质量记录确认有效范围。",
    "invalid_mask_association": "请确认有效区掩膜对应的影像与采集日期。",
    "joint_valid_mask_required": "分波段文件需要一份覆盖这些波段的联合有效区掩膜。",
    "invalid_support_mask": "请检查有效区文件。1 表示有效，0 表示无效，不能将缺测像素标为有效。",
    "physical_band_required": "请明确指定近红外与短波红外 2 波段。同一光谱范围有多个可选波段时请指定一个。",
    "band_calibration_required": "请依据数据产品说明提供波段的缩放系数和偏移量。",
    "band_order_required": "请按原文件顺序提供波段名称。",
    "explicit_band_ids_required": "请提供对应各通道的物理波段名及序号。",
    "grid_metadata_disagree": "影像或有效区网格存在差异，请提供已经对齐且坐标系和网格一致的数据。",
    "embedded_geographic_grid_required": "请提供正确记录坐标系和定位参数的原始 GeoTIFF。",
    "alignment_confirmation_required": "需要先确认观测数据已对齐，并授权在原始网格上估计。",
    "alignment_confirmation_conflict": "数据对齐信息存在冲突，请先核实。",
    "scale_required_for_area": "计算平方米面积需要可信的投影尺度或每像素实际面积。",
    "point_not_resolved": "该点没有得到可用候选，请核对时相后重新点选。",
    "point_phase_conflict": "提问与点击的影像时相不同，请在所需时相的原图上重新选点。",
    "task_not_released": "本次交付暂不支持异构影像变化检测。",
    "planner_required": "有多个可用候选，需要由已配置的选模流程继续决策。",
    "uniform_prediction": "本次预测全空或全满，需要复核，暂不作为变化结论。",
    "input_digest_mismatch": "本次文件与已授权的版本不一致，请重新确认附件。",
    "monitor_state_required": "在线续算需要宿主提供该监测点的上一次已核验状态。",
}
_DEFAULTS = {
    "ready": "附件已准备好，等待本次会话执行。",
    "verified": "结果已通过文件核验。请结合数据质量和适用范围解读。",
    "needs_input": "请核对或补充所列材料后重试。",
    "needs_clarification": "请明确一个检测目标、产品和操作。",
    "unsupported": "当前流程无法交付这类结果。",
    "unavailable": "请由部署方检查配置、授权和运行环境。",
    "needs_review": "本次结果需要复核，暂不自动发布。",
    "withheld": "未能核验本次交付文件，已停止发布。",
    "failed": "本次分析未完成，不能据此判定没有变化。",
}


def _summary(prepared, status, code, fields=()):
    visible = {k: prepared[k] for k in ("task_id", "profile", "operation") if prepared.get(k)}
    if prepared.get("priority") and prepared.get("task_id") != "T01":
        visible["priority"] = prepared["priority"]
    if status not in _DEFAULTS:
        status = "failed"
    if not isinstance(code, str) or not re.fullmatch("[a-z0-9_]{1,90}", code):
        code = "analysis_stopped"
    safe = [k for k in fields if isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9_.\[\]]{1,100}", k)]
    message = _MESSAGES.get(code, _DEFAULTS[status])
    if status == "needs_input" and any(k.startswith("point.") for k in safe):
        message = "请在指定时相的原图上点选查询位置。"
    if status == "needs_input" and "event_date" in safe and code == "iso_date_required":
        message = "请提供事件发生日期，例如 2025-06-01。"
    return dict(visible, status=status, reason_code=code, fields=safe, message=message)


# Names are for display only. Selection always happens in the router and selector.
_DISPLAY = {
    "schanger": "SChanger-small", "fotbcd_hybridsiam": "HybridSiam-CD",
    "tinycd": "TinyCD", "tinycd_whu": "TinyCD-WHU", "bit": "BIT", "snunet": "SNUNet-CD C16",
    "changeformer_levir": "ChangeFormer-LEVIR", "ddpm_cd": "DDPM-CD", "changer_s2looking": "ChangerEx-R18",
    "rs_mci_detect_roads": "MCI-Road", "rs_forestchat_detect_forest_changes": "ForestChat",
    "rs_mambascd_detect_semantic_changes": "MambaSCD-Tiny", "rs_bifa_clcd_detect_changes": "BiFA-CLCD",
    "rs_bifa_sysu_detect_changes": "BiFA-SYSU", "rs_bifa_dsifn_detect_changes": "BiFA-DSIFN",
    "rs_changeformer_detect_mixed_changes": "ChangeFormer-DSIFN",
    "rs_irmad_detect_spectral_changes": "IR-MAD", "rs_dynamicworld_detect_crop_conversions": "Dynamic World",
    "rs_sccd_initialize_monitor": "S-CCD", "rs_sccd_update_monitor": "S-CCD",
    "rs_floodvit_detect_sar_floods": "FloodViT", "rs_sentinel1_detect_new_flood": "Sentinel-1 功率比",
    "rs_worldfloods_compare_optical_water": "WorldFloods", "rs_dnbr_detect_burn_changes": "dNBR",
    "rs_prithvi_segment_burn_scars": "Prithvi BurnScars", "rs_bbunet_detect_new_landslides": "BBUnet",
    "rs_changeos_assess_building_damage": "ChangeOS", "rs_sar_detect_general_changes": "SAR 散射差异",
    "rs_fc_siam_diff_detect_urban_changes": "FC-Siam-diff", "rs_cva_detect_hyperspectral_changes": "CVA",
    "rs_cold_detect_historical_breaks": "COLD", "rs_c2c_compare_pointclouds": "C2C",
    "rs_m3c2_detect_geometric_changes": "M3C2", "rs_anychange_detect_candidates": "AnyChange",
    "rs_anychange_query_point": "AnyChange",
}
_COUNTS = set("""
    changed_pixels valid_pixels total_pixels region_count region_min_pixels tile_count covered_tiles
    roi_changed_pixels roi_valid_pixels zone_count comparison_region_id small_region_count small_region_pixels
    before_observations after_observations candidate_pixels new_observations new_clear_observations
    consecutive_anomaly_observations flood_pixels permanent_water_pixels new_flood_candidate_pixels
    increase_pixels decrease_pixels observations break_count segment_count after_points candidate_points
    valid_points significant_points candidate_count
""".split())


def _metrics(receipt, building):
    metrics = {}
    for key, val in receipt.items():
        if key in _COUNTS and type(val) is int and 0 <= val < 10**15:
            metrics[key] = val
        if (key in {"pixel_area_m2", "area_m2", "roi_area_m2", "change_ratio", "candidate_ratio"}
                and type(val) in (int, float) and isfinite(val) and val >= 0):
            metrics[key] = val
        if (key in {"monitoring_ready", "same_domain", "estimate_only", "geometry_verified", "candidate_only"}
                and type(val) is bool):
            metrics[key] = val
    levels = ("no_damage", "minor_damage", "major_damage", "destroyed")
    damage = receipt.get("damage_pixels")
    if isinstance(damage, dict) and all(type(damage.get(k)) is int and 0 <= damage[k] < 10**15 for k in levels):
        metrics["damage_pixels"] = {k: damage[k] for k in levels}
    if building:
        metrics.update(estimate_only=True, geometry_verified=False)
    return metrics


def _check_counts(prepared, deliveries, receipt):
    """Reject an otherwise valid receipt accidentally taken from another Pi session."""
    from agent_framework.scene_legacy import _public_result
    from agent_framework.scene_spatial import visible_metrics

    work = Path(prepared["mcp_config"]).parent
    building = prepared["task_id"] == "T01"
    claimed = _metrics(receipt, building)

    def read(path):
        return json.loads(local_file(path).read_bytes())

    if building:
        report = read(deliveries[0]["files"]["statistics"]["path"])
        expected = _metrics({**report, **read(work / "run/result.json")}, True)
        return (all(expected.get(k) == v for k, v in claimed.items())
                and expected.get("same_domain") == claimed.get("same_domain"))
    run, = work.glob("legacy-*")
    trace = read(run / "adaptive_result.json")
    if "spatial" in trace:
        expected = visible_metrics(trace["spatial"])
    else:
        expected = {"task_id": prepared["task_id"]}
        if (run / "candidate-products.json").is_file():
            product = read(run / "candidate-products.json")
            expected.update(visible_metrics(product["summary"]), candidate_only=True)
        _public_result(expected, trace, (), read(run / "invocations.json"))
    return _metrics(expected, False) == claimed


def _describe(public):
    m = public["metrics"]
    model = public["steps"][-1]["model"]
    if "damage_pixels" in m:
        d = m["damage_pixels"]
        text = (f"未损、轻损、重损、毁坏分别为 {d['no_damage']:,}、{d['minor_damage']:,}、"
                f"{d['major_damage']:,}、{d['destroyed']:,} 个像素。不能据此推算建筑栋数。")
    elif "new_observations" in m:
        text = f"最后一步新增 {m['new_observations']:,} 条观测。"
        if "consecutive_anomaly_observations" in m:
            text += f"连续异常观测 {m['consecutive_anomaly_observations']:,} 条。"
    elif "break_count" in m:
        text = f"识别出 {m['break_count']:,} 个时序断点。"
    elif "significant_points" in m:
        text = f"达到显著变化条件的点有 {m['significant_points']:,} 个。"
    elif "candidate_points" in m:
        text = f"检出 {m['candidate_points']:,} 个距离变化候选点。"
    else:
        label = {"new_flood_candidate_pixels": "新增淹没候选", "flood_pixels": "洪水候选",
                 "candidate_pixels": "变化候选", "changed_pixels": "变化候选"}
        key = next((k for k in label if k in m), None)
        text = f"{label[key]}共 {m[key]:,} 个像素。" if key else "已核验本次分析产物。"
        if "candidate_count" in m:
            text += f"候选目标 {m['candidate_count']:,} 个。"
        if "valid_pixels" in m:
            text += f"有效范围为 {m['valid_pixels']:,} 个像素。"
        if "area_m2" in m:
            text += f"候选面积约 {m['area_m2']:,.2f} 平方米。"
    if "roi_changed_pixels" in m:
        text += f"指定范围内有 {m['roi_changed_pixels']:,} 个候选像素。"
    if m.get("same_domain") is False:
        text += "本次为跨域估计。"
    if m.get("estimate_only"):
        text += "按原网格估算，未做严格几何量测。"
    return f"{model} 分析完成。{text}"


async def _run(prepared, building_priority):
    config = local_file(prepared["mcp_config"])
    raw = config.read_bytes()
    if sha256(raw).hexdigest() != prepared["mcp_sha256"]:
        raise ValueError("Configuration changed")
    entry = json.loads(raw)["mcpServers"]["scene_router"]
    if (entry["command"] != sys.executable or Path(entry["cwd"]) != ROOT
            or entry["args"][:3] != ["-B", "-m", "mcp_services.scene_router.server"]):
        raise ValueError("Unexpected MCP deployment")
    params = StdioServerParameters(**{k: entry[k] for k in ("command", "args", "env", "cwd")})
    task = prepared["task_id"]
    with (config.parent / "router.stderr.log").open("x", encoding="utf-8") as log:
        async with stdio_client(params, errlog=log) as streams:
            async with ClientSession(*streams, read_timeout_seconds=timedelta(seconds=entry["timeout"])) as client:
                await client.initialize()
                names = {t.name for t in (await client.list_tools()).tools}
                if not {"route", *entry["toolExposure"]}.issubset(names):
                    raise ValueError("Missing router action")

                async def invoke(name, **kwargs):
                    result = await client.call_tool(name, kwargs)
                    if result.isError or not isinstance(result.structuredContent, dict):
                        raise ValueError("Invalid action reply")
                    return result.structuredContent

                route = await invoke("route", task_id=task)
                if route.get("status") != "routed" or route.get("task_id") != task:
                    return route
                if task != "T01" and route["route"] == "legacy":
                    return await invoke("run_legacy", priority=prepared["priority"])
                if task != "T01" or route["route"] != "scene_c":
                    raise ValueError("Incompatible route")
                check = await invoke("inspect")
                if check.get("reason") != "inputs_inspected":
                    return check
                allowed = check["backends"]
                if len(allowed) == 1:
                    backend = allowed[0]
                else:
                    # The operator may explicitly approve a preference. Order in a
                    # service list or a filename must never break an ambiguous tie.
                    backend = next((n for n in building_priority if n in allowed), None)
                    if not backend:
                        return dict(status="needs_review", reason_code="planner_required")
                detected = await invoke("detect", backend=backend)
                if detected.get("reason") != "candidate_detected":
                    return detected
                reviewed = await invoke("review")
                if reviewed.get("reason") != "mask_reviewed":
                    return reviewed
                return await invoke("statistics")


async def analyze_attachments(request, uploads, *, prepare_only=False, building_priority=(), **deployment):
    """Prepare only for a Pi-managed conversation, or run the same MCP router once."""
    if (type(prepare_only) is not bool or not isinstance(building_priority, (list, tuple))
            or any(not isinstance(name, str) or not name for name in building_priority)
            or len(set(building_priority)) != len(building_priority)):
        return {"public": _summary({}, "unavailable", "invalid_host_request")}
    if not prepare_only:
        # Direct runs use the approved priority. Avoid computing evidence that
        # only a live Pi session will inspect.
        deployment.pop("building_references", None)
    prepared = await asyncio.to_thread(prepare_attachments, request, uploads, **deployment)
    public = _summary(prepared, prepared["status"], prepared["reason_code"], prepared.get("fields", []))
    if prepared["status"] != "ready":
        return {"public": public}
    private = {"prepared": prepared}
    if prepare_only:
        return dict(public=public, private=private)
    try:
        receipt = await _run(prepared, building_priority)
    except Exception:
        return dict(public=_summary(prepared, "failed", "router_execution_failed"), private=private)
    return await asyncio.to_thread(finish_attachments, prepared, receipt)


def finish_attachments(prepared, receipt):
    """After closing the same Pi/MCP session, verify its actual final structured response."""
    private = {"prepared": prepared, "receipt": receipt}
    building = prepared["task_id"] == "T01"
    if (prepared.get("status") != "ready" or not isinstance(receipt, dict)
            or (not building and receipt.get("status") == "delivered"
                and receipt.get("priority") != prepared["priority"])):
        return {"public": _summary(prepared, "withheld", "receipt_mismatch")}
    done = (receipt.get("public_delivery") is True if building else receipt.get("status") == "delivered")
    if not done:
        status = receipt.get("status") or ("needs_review" if receipt.get("outcome") == "diagnosis" else "failed")
        code = receipt.get("reason_code", receipt.get("reason"))
        if status in {"verified", "ready"}:
            status = "withheld"
        return dict(public=_summary(prepared, status, code, receipt.get("fields", [])), private=private)
    package = collect_delivery(prepared, receipt)
    if package["status"] != "verified":
        return dict(public=_summary(prepared, "withheld", package["reason_code"]), private=private)
    try:
        matches = _check_counts(prepared, package["deliveries"], receipt)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, IndexError, OverflowError):
        matches = False
    if not matches:
        return dict(public=_summary(prepared, "withheld", "receipt_mismatch"), private=private)
    private["deliveries"] = package["deliveries"]
    public = _summary(prepared, "verified", "verified_delivery")
    public["steps"] = []
    for step in package["deliveries"]:
        tool = step.get("tool", step.get("backend"))
        if not isinstance(tool, str) or not re.fullmatch(r"[a-zA-Z0-9_]{1,90}", tool):
            return dict(public=_summary(prepared, "withheld", "unrecognized_delivery_tool"), private=private)
        public["steps"].append({"tool": tool, "model": _DISPLAY.get(tool, tool), "products": sorted(step["files"])})
    public["metrics"] = _metrics(receipt, building)
    public["message"] = _describe(public)
    return dict(public=public, private=private)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Hand off to Pi instead of executing the tools")
    mode.add_argument("--collect", action="store_true", help="Check the private Pi preparation and final receipt")
    args = parser.parse_args()
    try:
        data = sys.stdin.buffer.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError("Request too large")
        obj = json.loads(data)
        if args.collect and set(obj) == {"prepared", "receipt"}:
            result = finish_attachments(obj["prepared"], obj["receipt"])
        elif not args.collect and set(obj) == {"request", "uploads", "deployment"}:
            result = asyncio.run(analyze_attachments(obj["request"], obj["uploads"],
                                 prepare_only=args.prepare_only, **obj["deployment"]))
        else:
            raise ValueError("Expected a host envelope")
    except (KeyError, OSError, AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        result = {"public": _summary({}, "unavailable", "invalid_host_request")}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["public"]["status"] in {"ready", "verified"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
