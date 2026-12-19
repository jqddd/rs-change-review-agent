"""Blind M3 study. No labels, sample identities, grade decisions or condition-specific prompts."""
from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/"work/m3-llm-autonomous-20261217"
REPORT = ROOT/"reports/m3-llm-autonomous-20261217"
MODEL = "deepseek-flash"
LIMIT = 180
SEED = 24175603
DOMAINS = ("levir","whu","s2looking")
CONDITIONS = ("intact","mild","large","local","mixed","swap")
ACTIONS = ("detect","repair","review","reject")
REASONS = ("near_alignment","tolerable_shift","rigid_shift","regional_motion","pair_doubt",
           "insufficient","conflicting","appearance_change")
USER = ("我要做两期遥感影像的建筑变化初筛，结果只在内部供人工复核。允许一两像素左右的轻微错位。"
        "请尽量保留可用影像，避免明显整体错位、局部变形或疑似错配引起伪变化。请决定现在能否直接检测。")
SYSTEM = """你负责遥感建筑变化检测前的几何决策。本轮独立决定一个窗口，不可追问。用户只授权内部试算。你只看到真实测量的数值，不知道配对和对齐是否正确。
从四个动作中自主选择一个。detect 允许原样进入内部变化检测。repair 认为存在可校正的整体平移，先校正并复验，本次不直接检测。review 暂缓并做局部或人工核验。reject 高度怀疑不是同一地点或输入不可用，要求重配对。不要因单一弱匹配就断定大错位，也不能仅因全图平均对齐就忽视可信的局部偏移。建筑确实变化、季节、纹理和曝光都可能降低相似度。
测量字典说明。双时相均为256×256 RGB。profile 有两期亮度、对比度、细节熵等，median_similarity 为16个分块原位高频相关系数中位数，matching_blocks 为较相似分块数。
dx,dy 是从第一期到第二期的匹配位移，单位像素。phase 为整窗相位相关，response 越强越可信。regions 包括整窗 whole 和四个象限 quadrants 的结构互相关，peak 为相关系数，strength 为峰的相对强度，gap 为相对竞争峰的优势。弱而多解的峰可能给出任意位移。
anchors 和 grid 为两类双向匹配摘要，n 为匹配数，span 为覆盖象限数，dx,dy 为中位位移，spread 为相对中位向量的误差第90百分位，ncc 为相关系数中位数。无匹配时用 null。
sites 为25个位置的互相匹配计数。small 为接近原位的匹配数，far 为偏远匹配数，distinct、strong_far 分别为其中强匹配数，far_consensus 为相近的远匹配向量数。quadrants 为近处支持的象限数。
clusters 为双向光流 flow 和独立小模板 patch 找到的局部运动簇，n 为紧邻且方向一致的票数，dx,dy 为代表位移。0票表示未测出明显局部运动，不能证明对齐。结合不同测量的可靠性、重复性和相互一致性判断。
只输出一个JSON对象，键 action、reason、confidence。action 使用以上四个动作之一。reason 只可为 near_alignment、tolerable_shift、rigid_shift、regional_motion、pair_doubt、insufficient、conflicting、appearance_change 之一。confidence 是对你的动作的自评信心，取0到100的整数。"""

GUIDE = {
    "question": USER, "calls_ceiling": LIMIT, "model": MODEL, "seed": SEED,
    "design": "72 unaltered pairs, 24 per domain. 18 disjoint source tiles, 6 conditions each.",
    "decision": "No prior eligibility or local overrides. One independent request per pair, no retries.",
    "controlled_target": dict(intact="detect", mild="detect", large="repair", local="review",
                              mixed="review", swap="reject"),
    "binary": "Only detect admits. Count technical failure as missing, never as a successful hold.",
    "screening_goals": {"intact_and_mild_min_detect_fraction":.80,
                        "large_and_swap_max_false_admissions":0,
                        "local_and_mixed_max_false_admission_fraction":.10},
    "natural": ("No geometric ground truth. Join original-grid TinyCD predictions and building labels "
                "after locking choices. Report micro F1 and useful positive coverage at per-window F1 >= 0.80. "
                "Never count empty-empty windows as positive F1=1."),
    "interpretation": "Exploratory objectives for this test only. No production authorization.",
}

def encoded(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"),ensure_ascii=False).encode("utf8")


def hash_of(value):
    return sha256(encoded(value)).hexdigest()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    with path.open("xb")as f:
        f.write(encoded(obj)+b"\n")


def load(path):
    return json.loads(path.read_bytes())


def only(v,keys):
    if type(v) is not dict or set(v)!=set(keys.split()):
        raise ValueError("Unexpected fields in numeric measurements")


def validate_values(v):
    if type(v) is dict:
        for z in v.values():
            validate_values(z)
    elif type(v) is list:
        for z in v:
            validate_values(z)
    elif v is not None and (type(v) not in (int,float) or not math.isfinite(v) or abs(v)>100000):
        raise ValueError("Only anonymous bounded measurements are permitted")


def body(features):
    """Regenerate the entire outbound body from fixed text and allowlisted numeric fields only."""
    only(features,"profile phase regions anchors grid sites clusters")
    p=features["profile"]
    only(p,"width height channels before after exposure_gap detail_ratio median_similarity matching_blocks matching_quadrants")
    for side in ("before","after"):
        only(p[side],"luminance contrast entropy detail clipped")
    if [p["width"],p["height"],p["channels"]]!=[256,256,3]:
        raise ValueError("Unexpected dimensions")
    only(features["phase"],"dx dy response")
    for k in ("anchors","grid"):
        only(features[k],"n dx dy span spread ncc")
    only(features["regions"],"quadrants whole")
    quadrants=features["regions"]["quadrants"]
    if type(quadrants) is not list or len(quadrants)!=4:
        raise ValueError("Unexpected number of regions")
    for peak in [features["regions"]["whole"],*quadrants]:
        only(peak,"dx dy peak strength gap")
    only(features["sites"],"small far distinct strong_far far_consensus quadrants stationary strongest")
    only(features["clusters"],"flow patch")
    for c in features["clusters"].values():
        only(c,"n dx dy")
    # Disallow all composite values outside the explicitly declared shape, including hidden nested keys.
    leaves=[p["before"],p["after"],{k:v for k,v in p.items()if k not in ("before","after")},
            features["phase"],features["anchors"],features["grid"],features["regions"]["whole"],
            *quadrants,features["sites"],*features["clusters"].values()]
    if any(type(x) not in (int,float) and x is not None for leaf in leaves for x in leaf.values()):
        raise ValueError("Unexpected non-numeric leaf")
    validate_values(features)
    text=encoded({"request":USER,"measurements":features}).decode()
    if len(text)>3000:
        raise ValueError("Unexpected payload")
    return dict(model=MODEL,temperature=0,stream=False,max_tokens=120,
                thinking={"type":"disabled"},response_format={"type":"json_object"},
                messages=[dict(role="system",content=SYSTEM),dict(role="user",content=text)])


def unique(pairs):
    out=dict(pairs)
    if len(out)!=len(pairs):
        raise ValueError("Duplicate response key")
    return out


def decision(text):
    v=json.loads(text,object_pairs_hook=unique)
    only(v,"action reason confidence")
    if (v["action"]not in ACTIONS or v["reason"]not in REASONS
            or type(v["confidence"])is not int or not 0<=v["confidence"]<=100):
        raise ValueError("Invalid model decision")
    return v
