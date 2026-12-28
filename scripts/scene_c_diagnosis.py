"""Render the first verified Scene C diagnosis for a client without a model."""

from collections.abc import Sequence


_MESSAGES = {
    "requested_products_incomplete": "选区没有有效像素或找不到对应变化区域，未完整交付。请核对选区、分区边界或变化区域编号。",
    "strict_measurement_unavailable": "当前只支持原网格估计，本次严格请求未执行检测。",
    "layout_unconfirmed": "两期图像在相同位置缺少足够的共同结构，无法确认适合初筛。请核对拍摄区域或提供对齐图像。",
    "source_pair_mismatch": "两张影像来自不同母景，请提供同一地点的先后两张原图。",
    "not_temporal_pair": "这两张影像并非真实的前后两期图对，请提供实际拍摄的先后两张原图。",
    "diagnosis_requested": "本次尝试已主动提前结束，请用新尝试继续检查目标窗。",
    "geometry_unknown": "目标窗内两期影像的几何对应关系尚未核实，请补充可独立核对两期位置的地标。",
    "geometry_misaligned": "目标窗内两期影像有错位，请提供经独立核实的已对齐图对。",
    "geometry_conflict": "目标窗内的几何证据相互冲突，请补充独立地标供复核。",
    "grid_unverified": "两期影像的坐标网格是否可比尚未核实，请补充坐标或网格依据。",
    "grid_metadata_disagree": "两期原图的物理网格不一致，请核对网格信息。",
    "geometry_mismatch": "现有几何证据显示两期影像未能对应，请核对目标窗在两张原图中的位置。",
    "source_registration_missing": "本次双期图对缺少来源登记，请联系部署方登记按先后顺序提交的两张原图。",
    "source_registration_mismatch": "提交的图对与登记信息不一致，请部署方核对原图顺序、目标窗、来源和授权。",
    "source_not_verified": "当前影像来源尚未核实，请部署方补充可核对的来源资料。",
    "source_conflict": "声明来源与已登记来源冲突，请核对登记信息和来源声明。",
    "unregistered_raster_sidecar": "原图存在未登记的附属文件，请提供已登记的双期原图，并将有效区和网格信息写入原图。",
    "incomplete_target_support": "已核实的支持范围未覆盖整个目标窗，请补充覆盖该目标窗的两期原图。",
    "explicit_support_unverified": "请核对原图的有效区信息后新建尝试。",
    "no_supported_target_pixels": "当前输入没有可用于交付的目标窗覆盖，请提供两期均覆盖目标窗的原图。",
    "quality_unusable_or_unknown": "当前影像质量不足以确认可用范围，请补充两期清晰原图及有效区信息。",
    "insufficient_texture": "目标窗内可辨认的纹理不足，请补充含清晰地物的双期原图。",
    "suspected_sharpness_loss": "至少一张影像可能不够清晰，请补充同一地点更清晰的双期原图。",
    "ambiguous_source_frames": "无法确定要处理的帧，请为每个时相各提供一张明确的单帧原图。",
    "ambiguous_source_orientation": "原图方向不明确，请提供方向明确的两期原图。",
    "unsupported_source_format": "当前影像格式无法处理，请向部署方确认支持的格式后重新提交。",
    "invalid_target": "目标窗的坐标或尺寸不合法，请核对后新建尝试。",
    "target_out_of_bounds": "目标窗超出双期原图范围，请选择两张原图都覆盖的区域。",
    "requires_rgb256_target": "当前目标窗尺寸不受支持，请选用 256×256 像素的目标窗。",
    "requires_rgb8_source": "当前原图的通道或位深不受支持，请提供每通道 8 位的 RGB 图像，可保留透明通道。",
    "no_same_domain_backend": "当前来源没有启用适用的检测模型，请联系部署方核对模型和权重配置。",
    "no_adaptive_backend": "本次授权范围内没有可用的建筑变化检测模型，请部署方核对候选清单、权重和输入要求。",
    "no_unique_fixed_backend": "当前来源没有唯一可用的固定检测模型，请联系部署方核对模型配置。",
    "mask_review_rejected": "候选掩膜未通过复核，请检查候选掩膜和有效范围后再试。",
}
_UNCHECKED_INPUT = {
    "source_pair_mismatch", "not_temporal_pair", "source_registration_missing", "source_registration_mismatch",
    "source_not_verified", "source_conflict", "unregistered_raster_sidecar",
    "ambiguous_source_frames", "ambiguous_source_orientation", "unsupported_source_format",
    "invalid_target", "target_out_of_bounds", "requires_rgb256_target", "requires_rgb8_source",
    "grid_metadata_disagree", "no_same_domain_backend", "explicit_support_unverified",
}


def render_diagnosis(responses: Sequence[dict]) -> str | None:
    """Return fixed text from the first terminal reply of one verified job, if supported."""
    inputs_checked = False
    for response in responses:
        if not isinstance(response, dict) or ("public_delivery" in response and response["public_delivery"] is not False):
            return None
        outcome, reason = response.get("outcome"), response.get("reason")
        if outcome == "incomplete" and reason != "attempt_finished":
            inputs_checked = inputs_checked or reason == "inputs_inspected"
            continue
        if outcome != "diagnosis" or not isinstance(reason, str) or reason not in _MESSAGES:
            return None
        message = _MESSAGES[reason]
        target = response.get("target_pixels")
        valid = response.get("input_valid_pixels")
        coverage = response.get("report_covered_pixels")
        known_target = type(target) is int and 0 < target < 10**15
        if type(coverage) is int and coverage > 0:
            return None
        if type(valid) is int and valid >= 0:
            if reason == "no_supported_target_pixels" and valid != 0:
                return None
            if reason == "incomplete_target_support":
                if valid == 0 or known_target and valid > target:
                    return None
                if known_target and valid == target:
                    message = "输入像素完整，但已核实的支持范围未覆盖整个目标窗，请核对目标区对齐证据。"
        if reason in _UNCHECKED_INPUT or (reason in {"diagnosis_requested", "no_adaptive_backend"} and not inputs_checked):
            valid = None
        sentences = ["本次未交付。", message]
        if known_target:
            if type(valid) is int and 0 <= valid <= target:
                support = f"已核实的输入有效范围为 {valid:,} 像素"
            else:
                support = "输入有效范围尚未核实"
            sentences.append(f"整个目标窗共 {target:,} 像素，{support}。")
        else:
            sentences.append("当前回执没有提供已核实的输入有效范围。")
        if response.get("public_delivery") is False and type(coverage) is int and coverage == 0:
            sentences.append("报告覆盖范围为 0 像素。")
        sentences.append("本次未发布变化统计，不能据此认定没有变化。")
        return "".join(sentences)
    return None
