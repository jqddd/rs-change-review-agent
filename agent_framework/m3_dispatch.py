"""Opt-in M3 shadow routing. Never grants permission to deliver a mask or certify alignment.

The host owns the images, request, binding, budget and native pixel checks. The policy
sees only bounded measurements. An offset samples T2(x+dx,y+dy) in the original T1 frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Callable

VERSION = "m3_shadow_1"
ALTERNATES = ("xfeat", "xfeat_star", "loftr", "sift")


@dataclass(frozen=True)
class Conditions:
    source_verified: bool = False
    grid_comparable: bool = False
    quality_usable: bool = False
    full_support: bool = False
    allow_preview: bool = False
    allow_translation: bool = False


@dataclass(frozen=True)
class Policy:
    alternates: tuple = ()
    min_near: int = 6
    min_fraction: float = .75
    min_hull: float = .10
    agreement: float = 1.
    single_strong: bool = True
    reviewer: str | None = "loftr"
    veto_ratio: float = .02

    def __post_init__(self):
        if (type(self.alternates) is not tuple or len(set(self.alternates)) != len(self.alternates)
                or any(a not in ALTERNATES for a in self.alternates)):
            raise ValueError("Unknown or repeated matcher")
        if not (type(self.min_near) is int and 3 <= self.min_near <= 100
                and .5 <= self.min_fraction <= 1 and .04 <= self.min_hull < 1
                and .25 <= self.agreement <= 1.5 and type(self.single_strong) is bool):
            raise ValueError("Invalid thresholds")
        if ((self.reviewer is not None and self.reviewer not in ALTERNATES)
                or self.reviewer in self.alternates or not .005<=self.veto_ratio<=.04):
            raise ValueError("The independent reviewer must be outside the proposal pool")


class Unavailable(Exception):
    """An unavailable optional matcher consumes budget and may not count as support."""


class _Limit(Exception):
    pass


def _numbers(*values):
    return all(type(n) in (int, float) and isfinite(n) for n in values)


def _trusted(name, r):
    """A sufficiently distributed motion field for the independent image recheck."""
    if r.get("candidate") is None:
        return False
    dx, dy = r["dx"], r["dy"]
    offset = r["candidate"]
    if (not _numbers(dx,dy) or hypot(dx,dy)>12 or not isinstance(offset,(list,tuple))
            or len(offset)!=2 or not _numbers(*offset) or hypot(*offset)>12.15):
        raise ValueError("Invalid displacement")
    expected = [0,0] if hypot(dx,dy)<=1 else [round(v) if abs(v-round(v))<.1 else v for v in (dx,dy)]
    if list(offset)!=expected:
        raise ValueError("Proposal and observation disagree")
    if name=="phase":
        if not _numbers(r["response"]) or r["response"]<.4:
            raise ValueError("Weak phase candidate")
    elif not (r.get("valid") is True and _numbers(r["ratio"],r["inliers"],r["hull"],r["drift"])
              and .15<=r["ratio"]<=1 and r["inliers"]>=6 and .12<=r["hull"]<=1 and 0<=r["drift"]<=1.5):
        raise ValueError("Unsupported fit")
    return True


def _strong(name, r):
    if name=="ncc":
        return r["inliers"]>=10 and r["ratio"]>=.72 and r["hull"]>=.22 and r["drift"]<=1.
    return r["inliers"]>=36 and r["ratio"]>=.45 and r["hull"]>=.30 and r["drift"]<=1.


def _nontranslation(name, r):
    if name=="phase" or r.get("valid") is not True:
        return False
    return (r["inliers"]>=8 and r["ratio"]>=.55 and r["hull"]>=.18 and
            (r["drift"]>2.25 or hypot(r["dx"],r["dy"])>12.5))


def recheck(e, policy):
    if e.get("conflict") is True:
        return e["reason"]
    if e.get("conflict") is not False or e.get("reason")!="measured":
        return "insufficient_residual_evidence"
    if (not _numbers(e["near"],e["cells"],e["quadrants"],e["hull"],e["fraction"])
            or not (0<e["near"]<=e["cells"]<=100 and 0<=e["hull"]<=1 and 0<=e["quadrants"]<=4)
            or abs(e["fraction"]-e["near"]/e["cells"])>1e-6):
        raise ValueError("Invalid recheck")
    if e["near"]<policy.min_near or e["hull"]<policy.min_hull or e["quadrants"]<3:
        return "weak_spatial_support"
    if e["fraction"]<policy.min_fraction:
        return "mixed_residuals"
    return None


def confirms(m, offset, policy):
    """Use an independent matcher's field for a residual disagreement, never another warp."""
    if m is None or m.get("valid") is not True:
        return False
    if not _numbers(*(m[k] for k in ("ratio","inliers","unique","hull","drift","local_votes","dx","dy"))):
        return False
    return (6<=m["inliers"]<=m["unique"] and .25<=m["ratio"]<=1 and .2<=m["hull"]<=1
            and 0<=m["drift"]<=1.5 and 0<=m["local_votes"]<max(3,policy.veto_ratio*m["unique"])
            and hypot(m["dx"]-offset[0],m["dy"]-offset[1])<=1.25)


def dispatch(measure: Callable, conditions: Conditions, *, policy=Policy(), budget=5,
             mode="adaptive"):
    """Plan one shadow window. A fixed comparator preloads the same matcher pool.

    measure(name, None) supplies a geometric measurement, including a bounded
    candidate field when applicable. measure("residual", (name, offset)) samples
    only real pixels and checks the result. Only one resampling is permitted.
    """
    if mode not in ("adaptive","fixed_all","supplement"):
        raise ValueError(mode)
    if type(budget) is not int or not 0<=budget<=10:
        raise ValueError("Budget must be an integer from zero to ten")
    trace, cache = [], {}

    def finish(reason, action="review", selected=None, offset=None):
        return dict(version=VERSION, action=action, reason=reason, method=selected, offset=offset,
                    shadow=True, alignment_verified=False, publishable=False, calls=trace)

    if not all(v is True for v in (conditions.source_verified,conditions.grid_comparable,
                                    conditions.quality_usable,conditions.full_support)):
        return finish("host_precondition","stop")
    if conditions.allow_preview is not True:
        return finish("preview_not_permitted","stop")

    def get(name, detail=None):
        if name not in cache:
            if len(trace)>=budget:
                raise _Limit
            request=dict(name=name,status="started")
            trace.append(request)
            try:
                result=measure(name,detail)
            except Unavailable:
                result=None
            if result is not None and not isinstance(result,dict):
                raise ValueError("Malformed measurement")
            request["status"]="measured" if result is not None else "unavailable"
            cache[name]=result
        return cache[name]

    try:
        if mode=="supplement":
            base=get("m3")
            if not base:
                return finish("base_unavailable")
            if base.get("accepted") is True or base.get("action")=="estimate":
                return finish("retain_base")
            # No path around an existing conflict, failed repair or ambiguous periodicity.
            if not (base.get("raw")=="unknown" and base.get("action")=="request_evidence"
                    and base.get("grade") in ("unresolved","limited_evidence")
                    and base.get("grid_reason")=="insufficient_grid_support"):
                return finish("retain_hold")
        pool=("phase","ncc")+policy.alternates
        if mode=="fixed_all":
            for name in pool:
                get(name)
            if policy.reviewer:
                get(policy.reviewer)
        seen=[]
        choice=None
        for name in pool:
            obs=get(name)
            if obs is None:
                if name in ("phase","ncc"):
                    return finish("initial_check_unavailable")
                continue
            if _nontranslation(name,obs):
                return finish("not_a_safe_translation")
            if not _trusted(name,obs):
                continue
            distances=[hypot(obs["dx"]-q["dx"],obs["dy"]-q["dy"]) for _,q in seen]
            if distances and max(distances)>1.75:
                return finish("matchers_disagree")
            if name!="phase":
                if distances and min(distances)<=policy.agreement:
                    # Prefer the grid displacement when it was confirmed by another matcher.
                    choice=next((v for v,gap in zip(seen,distances)
                                 if v[0]=="ncc" and gap<=policy.agreement),(name,obs))
                    break
                if policy.single_strong and not distances and _strong(name,obs):
                    choice=(name,obs)
                    break
            seen.append((name,obs))
        if choice is None:
            return finish("no_supported_consensus")
        name,obs=choice
        offset=list(obs["candidate"])
        moving=bool(hypot(*offset))
        if moving and conditions.allow_translation is not True:
            return finish("translation_not_permitted",selected=name)
        if moving and mode=="supplement":
            return finish("requires_separate_repair",selected=name)
        check=get("residual",(name,tuple(offset)))
        if check is None:
            return finish("residual_unavailable",selected=name)
        if check.get("offset")!=offset:
            raise ValueError("Mismatched residual")
        if check.get("supported") is not True:
            return finish("missing_real_border",selected=name)
        reason=recheck(check["evidence"],policy)
        if reason:
            return finish(reason,selected=name)
        if policy.reviewer and check["evidence"]["near"] != check["evidence"]["cells"]:
            if not confirms(get(policy.reviewer),offset,policy):
                return finish("independent_check_failed",selected=name)
        return finish("preview_only","correct" if moving else "estimate",name,offset)
    except _Limit:
        return finish("budget_exhausted")
    except (KeyError,TypeError,ValueError,OverflowError):
        return finish("invalid_evidence","stop")
