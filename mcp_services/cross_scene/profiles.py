"""Product contracts for host-bound uploads. Never expose file or service choices to an LLM."""
import re

from agent_framework.scene_intent import positive_clauses, requires_crop_probabilities
from agent_framework.scene_spatial import InputNeeded


# The catalog controls which implementations are deployed. A profile describes
# a user-requested data product, not an alternative set of benchmark scores.
MODELS = {
    "spectral": "A_IRMAD", "crop_probabilities": "R045", "online": "R048",
    "sar_triplet": "R052", "optical_water": "R056", "new_flood": "R057",
    "dnbr": "R058", "hls_burn": "R061", "landslide": "R063", "damage": "R065",
    "sar_pair": "A_SAR_GENERAL", "urban": "R076", "hyperspectral": "R078",
    "historical": "R084", "significance": "R087", "distance": "R088", "open": "R090",
}
PROFILES = {
    "T01": ("rgb",), "T02": ("rgb",), "T03": ("rgb", "spectral"), "T04": ("rgb",),
    "T05": ("rgb",), "T06": ("rgb", "crop_probabilities", "spectral"),
    "T07": ("online",), "T08": ("new_flood", "sar_triplet", "optical_water"),
    "T09": ("dnbr", "hls_burn"), "T10": ("landslide",), "T11": ("damage",),
    "T12": ("sar_pair",), "T14": ("urban",), "T15": ("hyperspectral", "spectral"),
    "T16": ("historical",), "T17": ("significance", "distance"), "T18": ("open",),
}
OPERATIONS = {"T07": {"initialize", "update", "chain"}, "T18": {"automatic", "point"}}
REQUIREMENTS = {"crop_probabilities": "crop_transition", "new_flood": "new_flood",
                "dnbr": "dnbr", "hyperspectral": "cva", "significance": "significance"}


def choose(task, text, roles, facts, profile=None, operation=None):
    """Resolve only supported products. Incompatible goals do not fall back to a different detector."""
    choices = PROFILES[task]
    explicit = set()
    hint = choices[0] if len(choices) == 1 else None
    clauses = positive_clauses(text)

    def match(pattern):
        return any(re.search(pattern, part, re.I) for part in clauses)

    if task in ("T03", "T06", "T15"):
        if match(r"ir[- ]?mad|迭代重加权|多元变化探测"):
            explicit.add("spectral")
        if task == "T06" and requires_crop_probabilities(text):
            explicit.add("crop_probabilities")
        if task == "T15" and match(r"\bcva\b|变化向量|向量幅度|矢量幅度"):
            explicit.add("hyperspectral")
        if "observations" in facts or any(k.startswith("obs_") for k in roles):
            hint = "crop_probabilities"
        elif facts.get("common", {}).get("modality") == "optical" and "band_ids" in facts["common"]:
            hint = "spectral"
        else:
            hint = choices[0]
    elif task == "T08":
        if match(r"新增.{0,5}(洪水|淹没)|同轨.{0,5}(功率比|淹没)|new flood"):
            explicit.add("new_flood")
        if match(r"光学.{0,12}(水体|淹没)|水体变化|worldfloods"):
            explicit.add("optical_water")
        if match(r"三期|双灾前|floodvit"):
            explicit.add("sar_triplet")
        if roles & {"pre_event_1", "pre_event_2", "post_event"}:
            hint = "sar_triplet"
        elif roles & {"permanent_water", "pre_event_water", "slope"}:
            hint = "new_flood"
        elif facts.get("common", {}).get("sensor", facts.get("before", {}).get("sensor")) == "Sentinel-2":
            hint = "optical_water"
    elif task == "T09":
        if match(r"dnbr|燃烧指数差|双期|两期"):
            explicit.add("dnbr")
        if match(r"单期|prithvi|burnscars"):
            explicit.add("hls_burn")
        hint = "hls_burn" if "observation" in roles else "dnbr" if "before" in roles else None
    elif task == "T17":
        if match(r"显著|不确定性|m3c2|有符号|置信|significan|\bsigned distance"):
            explicit.add("significance")
        if match(r"无符号|最近邻|c2c|unsigned distance"):
            explicit.add("distance")
        hint = "significance" if "registration" in facts else "distance"
    if profile:
        explicit.add(profile)
    if len(explicit) > 1 or (explicit and not explicit.issubset(choices)):
        raise InputNeeded("product_conflict", "profile")
    profile = next(iter(explicit), hint)
    if profile not in choices:
        raise InputNeeded("product_required", "profile")
    requested = None
    if task == "T18":
        point = match(r"点选|点击|点提示|提示点|查询.{0,5}位置|指定点|指定位置|\bpoint\b|click")
        auto = match(r"全图|整图|整幅图|全幅|automatic|whole image")
        if point and auto:
            raise InputNeeded("open_mode_conflict", "operation")
        requested = "point" if point else "automatic" if auto else None
        if requested is None and operation is None:
            requested = "point" if "point" in facts else "automatic" if match("自动") else None
        if "point" in facts and (requested or operation) == "automatic":
            raise InputNeeded("point_not_allowed_in_automatic", "operation")
        if "point" in facts:
            phase = facts["point"].get("temporal")
            if (match("前期|前时相") and phase != "before") or (match("后期|后时相") and phase != "after"):
                raise InputNeeded("point_phase_conflict", "point.temporal")
    elif task == "T07":
        initial, update = match(r"初始化|初建|initiali[sz]e"), match(r"更新|续算|update")
        requested = "chain" if initial and update else "initialize" if initial else "update" if update else None
    if requested and operation and requested != operation:
        raise InputNeeded("operation_conflict", "operation")
    operation = requested or operation or ("detect" if task not in OPERATIONS else None)
    if operation not in OPERATIONS.get(task, {"detect"}):
        raise InputNeeded("operation_required", "operation")
    return profile, operation, REQUIREMENTS.get(profile, "standard")
