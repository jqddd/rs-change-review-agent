"""Verify a same-weight review result on the same valid grid before M6 and M7."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import rasterio

from agent_framework.building_backends import prediction_path


def mask_pixels(path):
    with rasterio.open(path) as ds:
        if (ds.width,ds.height,ds.count) != (256,256,1) or not ds.read_masks(1).all():
            raise ValueError("同模型复核需要全有效、与输入一致的 256×256 单通道掩膜")
        values=ds.read(1)
        if not np.isin(values,[0,1]).all():
            raise ValueError("同模型复核掩膜不是 0/1 编码")
        return values.astype(bool)


def compare(initial, result):
    if isinstance(result,dict) and set(result)=={"text"}:
        result=json.loads(result["text"])
    if isinstance(result,dict) and set(result)=={"result"}:
        result=result["result"]
    candidate=prediction_path(result)
    if not candidate or not isinstance(result,dict) or not result.get("views"):
        raise ValueError("同模型复核缺少候选掩膜或视图记录")
    before,after=mask_pixels(initial),mask_pixels(candidate)
    if Path(result["initial_mask"]).resolve() != Path(initial).resolve():
        raise ValueError("复核结果引用了不同的初始掩膜")
    views=result["views"]
    if [v["view"] for v in views] != ["original","horizontal","vertical","both"]:
        raise ValueError("缺少固定四视图记录")
    votes=[]
    for view in views:
        path=Path(view["mask_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != view["sha256"]:
            raise ValueError("回到原网格的视图掩膜与记录指纹不一致")
        votes.append(mask_pixels(path))
    if not np.array_equal(votes[0],before):
        raise ValueError("原视图未逐像素复现初始掩膜")
    positive=np.sum(votes,axis=0)
    disagree=(positive>0)&(positive<4)
    added=int((~before & after).sum())
    removed=int((before & ~after).sum())
    if (not np.array_equal(after,(positive>2)|((positive==2)&before)) or
            not np.array_equal(disagree,mask_pixels(result["disagreement_mask"])) or
            (added,removed,added+removed,int(disagree.sum())) !=
            (result["added_pixels"],result["removed_pixels"],result["modified_pixels"],result["disagreement_pixels"])):
        raise ValueError("候选、多视图分歧图或增删像素计数与四视图记录不一致")
    y,x=disagree.nonzero()
    return dict(initial=initial, candidate=candidate, views=result["views"],
                initial_sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest(),
                candidate_sha256=hashlib.sha256(Path(candidate).read_bytes()).hexdigest(),
                added=added, removed=removed,disagreement_mask=result["disagreement_mask"],
                disagreement_sha256=hashlib.sha256(Path(result["disagreement_mask"]).read_bytes()).hexdigest(),
                disagreement_pixels=int(disagree.sum()),disagreement_bbox=(
                    [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None),
                valid_pixels=int(before.size))


def protect_initial_foreground(comparison, directory):
    """Three transformed views may support additions. Keep the original foreground."""
    original = Path(comparison["initial"])
    proposal = Path(comparison["candidate"])
    for path, key in ((original, "initial_sha256"), (proposal, "candidate_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != comparison[key]:
            raise ValueError("复核掩膜在选择前已改变")
    added = comparison["added"]
    removed = comparison["removed"]
    decision = "identical_to_initial"
    selected = original
    if added:
        decision = "selected_supported_additions"
        selected = proposal
        if removed:
            union = mask_pixels(original) | mask_pixels(proposal)
            selected = directory / (uuid4().hex + "_retained_foreground.png")
            with rasterio.open(selected, "w", driver="PNG", width=256, height=256,
                               count=1, dtype="uint8") as target:
                target.write(union.astype("uint8"), 1)
            if not np.array_equal(mask_pixels(selected), union):
                raise ValueError("复核归档与应交付的像素不一致")
    elif removed:
        decision = "retained_original_foreground"
    return dict(path=str(selected), sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),
                decision=decision, added=added, removed=0, protected_pixels=removed)
