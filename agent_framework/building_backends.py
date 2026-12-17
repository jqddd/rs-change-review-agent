"""Names, dataset matches, and result formats of building detectors exposed by MCP."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re


BACKENDS = {"tinycd": "detect_building_change", "bit": "bit_detect_building_change",
            "snunet": "snunet_detect_building_change", "changeformer": "changeformer_detect_building_change",
            "ddpm_cd": "ddpm_cd_detect_building_change", "schanger": "schanger_detect_building_change",
            "fotbcd": "fotbcd_detect_building_change",
            "schanger_levirplus": "schanger_levirplus_detect_building_change"}
NAMES = "|".join(BACKENDS)
MODEL = rf"(?<![a-z0-9_])({NAMES})(?![a-z0-9_])"
DISPLAY = ("TinyCD", "BIT", "SNUNet", "ChangeFormer", "DDPM_CD", "SChanger", "FOTBCD", "schanger_levirplus")
DATASET_BACKENDS = {"levir_cd": "tinycd", "levir_cd_plus": "schanger_levirplus",
                    "s2looking": "schanger", "fotbcd": "fotbcd"}


def catalog_match(inputs):
    """Bind the deployment's dataset assertion to an exact, ordered input pair."""
    configured = os.environ.get("RS_BUILDING_DATASET_CATALOG")
    if not configured:
        return None
    catalog = Path(configured).read_bytes()
    data = json.loads(catalog)
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1 or not isinstance(data.get("pairs"), list)):
        raise ValueError("建筑数据集清单格式无效。")
    ordered = tuple(inputs[side]["sha256"] for side in ("before", "after"))
    entries = {}
    fields = ("dataset", "revision", "pair_id", "before_sha256", "after_sha256")
    for entry in data["pairs"]:
        if (not isinstance(entry, dict) or not all(isinstance(entry.get(key), str) and entry[key].strip()
                                                   for key in fields) or entry["dataset"] not in DATASET_BACKENDS):
            raise ValueError("建筑数据集清单条目缺少有效的来源字段。")
        hashes = (entry["before_sha256"], entry["after_sha256"])
        if (not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)
                or hashes[0] == hashes[1] or hashes in entries or hashes[::-1] in entries):
            raise ValueError("建筑数据集清单含无效指纹、重复配对或时相冲突。")
        entries[hashes] = {key: entry[key] for key in fields}
        if "native_grid" in entry:
            source = entry["native_grid"]
            if (not isinstance(source, dict) or set(source) != {"index_sha256", "revision", "row", "origin"}
                    or not all(isinstance(source[key], str) and source[key].strip()
                               for key in ("index_sha256", "revision"))
                    or not re.fullmatch(r"[0-9a-f]{64}", source["index_sha256"])
                    or not ((isinstance(source["row"], str) and source["row"].strip())
                            or (type(source["row"]) is int and source["row"] >= 0))
                    or not isinstance(source["origin"], list) or len(source["origin"]) != 2
                    or any(type(v) is not int or v < 0 for v in source["origin"])):
                raise ValueError("建筑数据集清单的刊发网格绑定无效。")
            entries[hashes]["native_grid"] = source
    if ordered[::-1] in entries:
        raise ValueError("影像与部署登记的双期顺序相反。")
    if ordered in entries:
        return {**entries[ordered], "catalog_sha256": sha256(catalog).hexdigest()}
    return None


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
    mask_name = r"(?:(?:初始|原始|原有|原|最终|交付|候选|建筑变化|变化|检测|预测)?(?:预测)?掩膜|(?:初始|原始)?(?:预测结果|检测结果)|候选结果|mask)"
    protected = (r"(?:保持|维持|确保|要求)" + mask_name + r"(?:保持|维持)?(?:原样|不变|不动)"
                 + "|" + mask_name + r"(?:应当|必须|请)?(?:保持|维持)?(?:原样|不变|不动)"
                 + r"|(?:别动|不要动|不动)" + mask_name)
    if re.search(protected, question, re.I):
        return False
    if re.search(r"(?:不要|禁止|不得|无需|不许|不允许|不授权|不同意|不可|未授权|无权|先别|暂不|不能).{0,12}(?:改|修正|纠正|采纳|采用|替换|翻转|多视图)|(?:仅|只)(?:观察|查看|出示|补证|供人工|供参考)|(?:仅|只)(?:能|准)?(?:保留|使用|用|统计|报告).{0,8}(?:原始|初始|原预测)|(?:原始|初始)(?:掩膜|结果).{0,6}(?:不变|不动)|(?:人工|我).{0,5}(?:确认|批准|同意).{0,8}(?:再|才)|(?:修正|更改|采用).{0,8}(?:须|需|先)(?:经|由)?(?:人工|我)|(?:统计|报告|最终结果|最终掩膜).{0,6}(?:按|用|保留).{0,4}(?:原始|初始|原预测)|(?:能否|是否可以|可否).{0,8}(?:修正|修改|采用)", question):
        return False
    same_model = re.search(r"同(?:一|一个|个)?(?:个)?(?:检测器|模型|权重)|固定(?:的)?(?:模型|权重)|原(?:有)?模型",question)
    review = re.search(r"复核|复验|核验|复查|翻转|多视图",question)
    if re.search(r"(?:以|按|按原样输出|交付|提交|输出|使用|保留)(?:本次)?(?:原始|初始)(?:预测)?(?:掩膜|mask|结果)"
                 r"(?:作为(?:最终|正式)(?:结果|输出)|(?:进行)?交付|提交|输出|为准|不动)", question, re.I):
        return False
    permission = r"(?:可以|可|允许|同意|授权|请|准许|直接|据此|就|应当|必要时|有证据时)"
    operation = r"(?:修正|纠正|更正|改正|调整|修订|采用|采纳|替换|更改|修改)"
    error = r"(?:误报|漏报|错检|漏检|伪变化|假阳性|假阴性)"
    errors = error + r"(?:(?:和|或|及|、|与)" + error + ")*"
    target = r"(?:(?:已)?(?:核实|证实|确认)的)?(?:" + errors + "|" + mask_name + r"(?:中(?:的)?" + errors + ")?)"
    end = r"(?=$|[\s，,。；;、！!）)]|并|但|同时|然后)"
    modify = re.search(permission + r"\s*" + operation + r"\s*" + target + end, question, re.I)
    if not modify:
        modify = re.search(permission + r"\s*对" + target + r"(?:进行|加以)?" + operation + end, question, re.I)
    return bool(same_model and review and modify)
