"""Post-hoc, veto-only experiment. A reviewer may flag an existing V2 candidate, never add one."""
from __future__ import annotations
from math import isfinite


def advise(base, residual, dense):
    """Operate only on a bound proposal. Checking the image and matching are lazy callbacks."""
    result = dict(approved=False, publishable=False, flagged=False, calls=[])
    if not (base.get("accepted") is True or base.get("action")=="estimate"):
        return dict(result,status="unchanged_hold")
    offset=base["offset"] if base["repaired"] else [0,0]
    result["calls"].append("residual")
    check=residual(offset)
    if check is None or check.get("conflict") is True:
        return dict(result,flagged=True,status="check_support_or_local_motion")
    if check.get("reason")!="measured" or check.get("near")==check.get("cells"):
        return dict(result,status="no_new_veto")
    result["calls"].append("loftr")
    point=dense()
    if not point or point.get("valid") is not True:
        return dict(result,status="review_inconclusive")
    fields=[point[k]for k in ("inliers","ratio","hull","local_votes","unique")]
    if not all(type(v) in (int,float) and isfinite(v) for v in fields):
        return dict(result,status="review_inconclusive")
    if (6<=point["inliers"]<=point["unique"] and .25<=point["ratio"]<=1 and .2<=point["hull"]<=1
            and point["local_votes"]>=max(3,.02*point["unique"])):
        return dict(result,flagged=True,status="local_votes")
    return dict(result,status="no_new_veto")
