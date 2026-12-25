"""Shared RSPi intent guidance and a scoped, checkpoint-bound selection prior."""

from hashlib import sha256
import json
from pathlib import Path


# The host routes a task ID only. The two-message planner also returns operation,
# requirement and priority. Keep the common definitions in one place.
TASK_GUIDE = """
补充任务说明。按用户实际要收到的产物选择，不猜测数据来源。
请先判断结果表示哪种对象，再选任务编号。只要路网的范围用 T02，只要森林或林木覆盖的范围用 T05。
所有地物合并为一个变与不变的范围时用 T03。提到某类作为举例或明确不需要分类，不改变这一点。
需要变化前和变化后的类别、两期分类、语义或地物类别间的转移关系，属于 T04，operation=detect，requirement=standard。
只有专门监测农田、耕地、农业田块或者专门的土地覆盖概率转换产品才用 T06。仅要耕地发生变化的范围，哪怕有“变化”“转换”或“转变”，仍是 standard。明确要求用逐类概率数据做转换时，才用 crop_transition。不能只见到“土地”或“转换”就选 T06。
指定城市区域的多光谱变化（包括常规 13 波段卫星数据）用 T14。明确涉及高光谱、连续光谱立方的用 T15。
开放类别全图自动提取是 T18 的 automatic。用户指定点击位置时是 point。
"""
GUIDE = TASK_GUIDE + """上述说明不改变其他任务定义。除明确要求特定附加产品外，requirement 一律为 standard。不能为适应输入而简化需求，缺失产品或工具时交给现有检查处理。保持原有 JSON 结构。
"""
REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "agent" / "t03-reference.json"
REFERENCE_SHA256 = "034f55dd78ced3c773c6bf0c5e90177c699e458bddf8dc91506b220ac6b6c5ca"


def reference_scores(plan, candidates, selection):
    """Use a pooled prior only for the same RGB size, priority, tools and weights."""
    if (plan["task"] != "T03" or plan["operation"] != "detect"
            or plan["requirement"] != "standard" or plan.get("priority", "balanced") != "balanced"
            or selection.get("rgb_pair_size") != [256, 256] or selection.get("declared_dataset_id")
            or len(candidates) != 2):
        return None
    # Normalize checkout line endings, then verify the deployment policy before use.
    raw = REFERENCE.read_text(encoding="utf-8")
    if sha256(raw.encode("utf-8")).hexdigest() != REFERENCE_SHA256:
        raise ValueError("T03 reference configuration changed")
    ref = json.loads(raw)
    table = ref["candidates"]
    if (set(candidates) != set(table) or selection["task_id"] != ref["task"]
            or selection["rgb_pair_size"] != ref["native_size"]):
        return None
    passed = [row for row in selection["candidates"]
              if row["status"] == "precheck_passed" and row["tool"] in candidates]
    expected = {tool: item["checkpoint_id"] for tool, item in table.items()}
    if len(passed) != len(expected) or {row["tool"]: row.get("checkpoint_id") for row in passed} != expected:
        return None
    return {tool: item["f1"] for tool, item in table.items()}


def history_prompt(scores):
    """Append this only when the host has verified the matching selection."""
    return ("\n历史参考。两者在相同的 12 对已标注、同任务、同尺寸历史图像上，合并像素统计的变化类 F1 如下。\n"
            + json.dumps(scores, ensure_ascii=False, sort_keys=True)
            + "\n综合优先级下应优先选择历史 F1 更高的合法候选。这些成绩不保证当前图片有同样精度。只输出原格式的 JSON。")
