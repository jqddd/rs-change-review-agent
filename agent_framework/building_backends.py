"""Names and result formats of the fixed building detectors exposed by MCP."""
import json
import re


BACKENDS = {"tinycd": "detect_building_change", "bit": "bit_detect_building_change",
            "snunet": "snunet_detect_building_change", "changeformer": "changeformer_detect_building_change",
            "ddpm_cd": "ddpm_cd_detect_building_change", "schanger": "schanger_detect_building_change",
            "fotbcd": "fotbcd_detect_building_change",
            "schanger_levirplus": "schanger_levirplus_detect_building_change"}
NAMES = "|".join(BACKENDS)
MODEL = rf"(?<![a-z0-9_])({NAMES})(?![a-z0-9_])"
DISPLAY = ("TinyCD", "BIT", "SNUNet", "ChangeFormer", "DDPM_CD", "SChanger", "FOTBCD", "schanger_levirplus")


def model_text(question):
    text = re.sub(r"(?<![a-z0-9_])schanger[ _-]+levir[ _-]?cd\s*(?:\+|plus)(?![a-z0-9_])",
                  "schanger_levirplus", question, flags=re.I)
    text = re.sub(r"(?<![a-z0-9])ddpm[ _-]?cd(?![a-z0-9])", "ddpm_cd", text, flags=re.I)
    text = re.sub(r"(?:来自|来源(?:为|是)?|属于|出自)\s*(?:法国\s*)?FOTBCD|FOTBCD\s*(?:数据集|正射航片|影像集)", "数据来源", text, flags=re.I)
    return re.sub(r"(?<![a-z0-9])HybridSiam[ _-]?CD(?![a-z0-9])", "fotbcd", text, flags=re.I)


def prediction_path(result):
    # FastMCP with a bare dict return type can send a JSON text block only.
    if isinstance(result, dict) and set(result) == {"text"}:
        try:
            result = json.loads(result["text"])
        except (ValueError, TypeError):
            return None
    if isinstance(result, dict) and set(result) == {"result"}:
        result = result["result"]
    path = result.get("mask_path") if isinstance(result, dict) else None
    return path if isinstance(path, str) and path.strip() else None


def allows_view_correction(question):
    if re.search(r"(?:不要|禁止|不得|无需|不许|不允许|不授权|不同意|不可|未授权|无权|先别|暂不|不能).{0,12}(?:改|修正|纠正|采纳|采用|替换|翻转|多视图)|(?:仅|只)(?:观察|查看|出示|补证|供人工|供参考)|(?:仅|只)(?:能|准)?(?:保留|使用|用|统计|报告).{0,8}(?:原始|初始|原预测)|(?:原始|初始)(?:掩膜|结果).{0,6}(?:不变|不动)|(?:人工|我).{0,5}(?:确认|批准|同意).{0,8}(?:再|才)|(?:修正|更改|采用).{0,8}(?:须|需|先)(?:经|由)?(?:人工|我)|(?:统计|报告|最终结果|最终掩膜).{0,6}(?:按|用|保留).{0,4}(?:原始|初始|原预测)|(?:能否|是否可以|可否).{0,8}(?:修正|修改|采用)", question):
        return False
    same_model = re.search(r"同(?:一|一个|个)?(?:个)?(?:检测器|模型|权重)|固定(?:的)?(?:模型|权重)|原(?:有)?模型",question)
    review = re.search(r"复核|复验|核验|复查|翻转|多视图",question)
    modify = re.search(r"(?:可(?:以)?|允许|同意|授权|请|准许|直接|据此|就|应当|必要时|有证据时)"
                       r"(?:对(?:候选|结果|掩膜))?\s*(?:修正|纠正|更正|改正|调整|修订|采用|采纳|替换|更改)", question)
    return bool(same_model and review and modify)
