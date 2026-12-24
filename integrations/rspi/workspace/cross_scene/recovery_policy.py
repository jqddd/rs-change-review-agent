"""Supplementary dispatch replay. This file reads no labels, image paths, scores, or detector outputs."""
import re

def retry(question,inputs,first,status,reason,has_delivery,started,rule):
    if started or has_delivery or status not in ("needs_input","needs_review"):return None
    if not first or first.get("task")!=rule.get("task") or rule.get("requirement")!="standard":return None
    t=first["task"]
    if t=="T06" and set(inputs)=={"before","after"} and reason=="no_eligible_tool":
        if first.get("operation")!=rule.get("operation") or first.get("requirement")!="crop_transition":return None
        if not re.search(r"耕地|农田",question):return None
        if re.search(r"概率|置信|逐类|作物类型|阈值|转入|转出|新增|减少|方向|转移图|动态世界|产品|dynamic\s*world",question,re.I):return None
        return "paired_extent"
    if t=="T18" and reason=="invalid_operation" and first.get("operation")=="detect":
        if first.get("requirement")!="standard" or rule.get("operation")!="automatic":return None
        if "自动" not in question or not re.search("全图|整幅",question):return None
        if re.search("点击|查询点|这个点|坐标|指定位置",question):return None
        return "open_automatic"
    return None
