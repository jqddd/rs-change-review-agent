"""Optional T01 M3 review of an existing private candidate. Never authorizes publication.

The model sees bounded numeric fields only; neither image metadata nor spatial locations
are part of the remote contract. A local caller must validate the source pair separately.
"""
from __future__ import annotations

import json
from math import isfinite

MODEL="deepseek-flash"
ACTIONS=("keep","repair","review","reject")
REASONS=("stable_candidate","near_alignment","tolerable_shift","rigid_shift","regional_motion",
         "pair_doubt","insufficient","conflicting","appearance_change","unstable_mask")
QUESTION=("我要做两期遥感影像的建筑变化初筛，结果只在内部供人工复核。允许一两像素左右的轻微错位。"
          "请尽量保留可用影像，避免明显整体错位、局部变形或疑似错配引起伪变化。已有初步检测结果，请决定能否直接留用。")
SYSTEM="""你负责遥感建筑变化初筛的几何复核。已在原网格上试算候选掩膜。仅根据本窗口测量独立判断，不可追问，不知道真实配对、错位和变化情况。
自主选一个动作。keep 表示原候选可用于内部初筛，不必先做几何处置。repair 表示存在可纠正的整体平移，需校正并复验。review 表示有局部几何异常、掩膜不稳定或证据冲突，先做针对性复核。reject 表示高度怀疑位置不对应或影像不可用，需要重配对。任何动作都不代表可以正式交付。
要区分全局平移、局部形变和真实地物变化。考察整体与局部是否有不同运动，结合光流和小模板位移簇的方向一致性、票数与背景运动判断。即使整体高度吻合或掩膜为空，有可靠的局部大位移也不能当成配准正常。整体一致平移应考虑校正，局部不一致不能靠整图平移解决。弱相关的峰值位移不一定可靠。季节、视角、建筑真实变化也会降低相似度。若未发现可靠几何异常，形态完整、翻转后依然稳定的候选具有内部初筛价值，不能仅因全图相关性低就否定。空掩膜与非空掩膜都可能出错。
测量字典。双期均为256×256 RGB。profile 包括亮度、对比度、细节和分区相似度。dx,dy 均为从第一期到第二期的像素偏移。phase 是相位相关，response 反映峰强弱。regions 是整窗和四象限结构相关，peak、strength、gap 分别是峰值、相对强度及竞争峰优势。anchors、grid 描述双向匹配的数量 n、覆盖象限 span、中位位移、离散度 spread、相关中位数 ncc。sites 是25处的近远匹配计数。clusters 为偏离原位的局部光流 flow 和小模板 patch 位移簇。
post.mask 为候选掩膜变化像素数、连通区域、碎片和图边像素数。flip_iou 是同模型将两图同时水平翻转推理后映回原位与原掩膜的重叠率，并非与真值比较。都为空时此值为 null。post.background 排除两次候选及其邻域后重测位移。usable_fraction 为剩余占比，ncc 是最佳位移处背景相关，zero_ncc 为原位相关，competing_gap、peak_strength 表示峰的区分度。弱或缺失时勿将该向量视为定论。
post.flow 与 post.patch 给出异常运动簇近邻票数 votes（各自最多49、29）、位移量 amplitude、相对背景向量的偏差量 relative_to_background、簇周围候选面积占比 local_occupancy 和这片区域占全部候选的比例 fraction_of_mask。cluster_vector_difference 是两种局部位移向量之差的长度，cluster_center_separation 是两簇中心距离。没有票不能证明配准。局部运动簇与掩膜可能重合，也可能位于掩膜外。null 表示未测得或无定义。
仅输出 JSON 对象，键为 action、reason、confidence。action 取 keep、repair、review、reject 之一。confidence 为自评动作信心0至100的整数。reason 仅取 """ + "、".join(REASONS)+" 之一。"


def _fields(obj,names):
    if type(obj)is not dict or set(obj)!=set(names.split()):
        raise ValueError("invalid_post_fields")


def _numbers(obj,names):
    _fields(obj,names)
    for v in obj.values():
        if v is not None and (type(v) not in (float,int) or not isfinite(v) or abs(v)>100000):
            raise ValueError("non_numeric_evidence")


def validate_geometry(g):
    _fields(g,"profile phase regions anchors grid sites clusters")
    p=g["profile"]
    _fields(p,"before after width height channels exposure_gap detail_ratio median_similarity matching_blocks matching_quadrants")
    for side in ("before","after"):
        _numbers(p[side],"luminance contrast entropy detail clipped")
    _numbers({k:v for k,v in p.items()if k not in ("before","after")},
             "width height channels exposure_gap detail_ratio median_similarity matching_blocks matching_quadrants")
    if [p["width"],p["height"],p["channels"]]!=[256,256,3]:
        raise ValueError("unsupported_candidate_size")
    _numbers(g["phase"],"dx dy response")
    _fields(g["regions"],"whole quadrants")
    regions=g["regions"]
    if type(regions["quadrants"])is not list or len(regions["quadrants"])!=4:
        raise ValueError("invalid_region_count")
    for c in [regions["whole"],*regions["quadrants"]]:
        _numbers(c,"dx dy peak strength gap")
    for k in ("anchors","grid"):
        _numbers(g[k],"n dx dy span spread ncc")
    _numbers(g["sites"],"small far distinct strong_far far_consensus quadrants stationary strongest")
    _fields(g["clusters"],"flow patch")
    for k in ("flow","patch"):
        _numbers(g["clusters"][k],"n dx dy")


def validate_candidate(post):
    _fields(post,"mask background flow patch cluster_center_separation cluster_vector_difference")
    _numbers({k:v for k,v in post.items() if k.startswith("cluster_")},
             "cluster_center_separation cluster_vector_difference")
    _numbers(post["background"],"usable_fraction dx dy ncc zero_ncc competing_gap peak_strength")
    for k,limit in (("flow",49),("patch",29)):
        _numbers(post[k],"votes amplitude relative_to_background local_occupancy fraction_of_mask")
        if type(post[k]["votes"]) is not int or not 0<=post[k]["votes"]<=limit:
            raise ValueError("invalid_vote_count")
    m=post["mask"]
    _numbers(m,"pixels components regions_ge16 largest_px speckle_px edge_px flip_pixels intersection union flip_iou")
    if any(type(v)is not int or not 0<=v<=65536 for k,v in m.items()if k!="flip_iou"):
        raise ValueError("invalid_mask_count")
    if (m["pixels"]+m["flip_pixels"]!=m["intersection"]+m["union"]
        or m["intersection"]>min(m["pixels"],m["flip_pixels"])
        or m["flip_iou"]!=(round(m["intersection"]/m["union"],5) if m["union"] else None)
        or not m["regions_ge16"]<=m["components"]<=m["pixels"]
        or any(m[k]>m["pixels"]for k in ("largest_px","speckle_px","edge_px"))):
        raise ValueError("invalid_mask_summary")


def payload(geometry,post):
    validate_geometry(geometry)
    validate_candidate(post)
    for key in ("flow","patch"):
        if post[key]["votes"]!=geometry["clusters"][key]["n"]:
            raise ValueError("motion_measurements_not_from_same_pair")
    question=dict(request=QUESTION,measurements=geometry,post=post)
    content=json.dumps(question,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    if len(content)>4200:
        raise ValueError("excessive_post_payload")
    return dict(model=MODEL,temperature=0,stream=False,max_tokens=120,
                thinking={"type":"disabled"},response_format={"type":"json_object"},
                messages=[dict(role="system",content=SYSTEM),dict(role="user",content=content)])


def _unique(pairs):
    out=dict(pairs)
    if len(out)!=len(pairs):
        raise ValueError("duplicate_response_key")
    return out


def decide(value):
    result=json.loads(value,object_pairs_hook=_unique)
    _fields(result,"action reason confidence")
    if (result["action"]not in ACTIONS or result["reason"]not in REASONS
            or type(result["confidence"])is not int or not 0<=result["confidence"]<=100):
        raise ValueError("invalid_post_decision")
    return result
