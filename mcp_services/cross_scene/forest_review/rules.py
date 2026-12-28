"""Review2 decisions on native RGB windows. No ground truth or sample IDs."""
from hashlib import sha256
import json
from operator import ge, gt, lt
from pathlib import Path

import cv2
import numpy as np

from . import RULE_DIGEST

RULES = Path(__file__).resolve().parents[3] / "configs/agent/forest-review-v2.json"


def load_rules():
    data = RULES.read_bytes()
    if sha256(data).hexdigest() != RULE_DIGEST:
        raise ValueError("Unexpected forest review configuration")
    return json.loads(data)


def matches(paths, values):
    operators = {"ge": ge, "gt": gt, "lt": lt}
    return any(all(operators[op](values[name], threshold) for name, op, threshold in path)
               for path in paths)


def _triage(model, features):
    # Frozen review2 transform and logistic score. This is not a calibrated probability.
    raw = np.array([[features[field] for field in model["fields"]]], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    lifted = np.where(scale > 0, np.arcsinh(raw / np.where(scale > 0, scale, 1.)), raw)
    inputs = np.clip((lifted - model["mean"]) / model["sigma"], -3, 3)
    z = inputs @ np.asarray(model["coef"]) + model["bias"]
    return round(float(1 / (1 + np.exp(-np.clip(z[0], -42, 42)))), 8)


def _measure(frames, mask):
    """Compute only the optical and mask features read by the pinned policy."""
    if mask.shape != (256, 256) or mask.dtype != np.uint8 or mask.max() != 1:
        raise ValueError("Expected a nonempty binary forest mask")
    selected = mask > 0
    size = np.count_nonzero(mask)
    count, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask), 8)
    largest = stats[1:, 4].max()
    values = dict(p_n=size, p_largest=largest, p_share=largest / size, p_islands=count - 1,
                  p_cores=np.count_nonzero(cv2.erode(mask, np.ones((5, 5), np.uint8))) / size,
                  p_span=np.count_nonzero(mask.reshape(8, 32, 8, 32).sum(axis=(1, 3))),
                  p_edge=(size - np.count_nonzero(mask[4:-4, 4:-4])) / size)

    def measure(name, plane, blocks=True):
        average = plane.mean(dtype=np.float64)
        mark = plane[selected].mean(dtype=np.float64)
        values[name + "_avg"] = average
        values[name + "_sd"] = plane.std(dtype=np.float64)
        values[name + "_mark"] = mark
        values[name + "_focus"] = mark - average
        if blocks:
            pooled = plane.reshape(16, 16, 16, 16).mean(axis=(1, 3), dtype=np.float64).ravel()
            values[name + "_block"] = pooled.max()
            values[name + "_q"] = np.partition(pooled, 248)[248]

    def planes(x):
        if x.shape != (256, 256, 3) or x.dtype != np.uint8:
            raise ValueError("Expected a native RGB window")
        gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        r, g, b = x.astype(np.float32).transpose(2, 0, 1)
        green = ((hsv[..., 0] >= 28) & (hsv[..., 0] <= 90)
                 & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 30))
        return dict(l=gray, ex=(2*g - r - b) / (r + g + b + 4), rg=(g-r) / (g+r+1),
                    edge=np.abs(gray - cv2.GaussianBlur(gray, (9, 9), 1.7)),
                    sat=hsv[..., 1].astype(np.float32) / 255., green=green.astype(np.float32))

    a, b = frames
    first, last = planes(a), planes(b)
    for key, plane in first.items():
        measure(key + "_both", (plane + last[key]) / 2, blocks=False)
        if key in ("ex", "rg", "sat", "green"):
            measure(key + "_dif", np.abs(plane - last[key]))

    def box(x):
        return cv2.blur(x, (13, 13))

    x, y = first["l"], last["l"]
    mx, my = box(x), box(y)
    sx, sy = np.maximum(0, box(x*x) - mx**2), np.maximum(0, box(y*y) - my**2)
    structural = (2*(box(x*y) - mx*my) + 58.5225) / (sx + sy + 58.5225)
    tint = cv2.absdiff(a, b).astype(np.float32).mean(axis=2)
    measure("gray_decor", 1 - structural)
    measure("colour", tint)
    measure("litcorr", np.abs((x - x.mean()) / (x.std() + 10) - (y - y.mean()) / (y.std() + 10)))
    green = np.maximum(first["green"], last["green"])
    measure("canopy_hint", green * np.maximum(first["edge"], last["edge"]))
    changed = (structural < .33) & (tint > 26)
    values["scene_n"] = np.count_nonzero(changed)
    values["mixed_marks"] = np.count_nonzero(selected & changed & (green > 0))
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite optical evidence")
    return {name: round(float(value), 6) for name, value in values.items()}


def screen(spec, frames, mask, grade):
    values = _measure(frames, mask)
    values["prior_grade"] = grade
    values["triage"] = _triage(spec["models"]["triage"]["body"], values)
    fields = {key for path in spec["trigger"] for key, _, _ in path}
    return {key: values[key] for key in sorted(fields)}


def region(index, pad=0):
    if index not in range(4):
        raise ValueError("Invalid window")
    y, x = (v * 256 for v in divmod(index, 2))
    return np.s_[max(0, y-pad):min(y+256+pad, 512), max(0, x-pad):min(x+256+pad, 512)]


def secondary_features(maps, scores):
    """Prepare the same four-window context once, never altering the detector outputs."""
    change, early, late = maps
    binary = change > 0
    if not binary.any() or binary.all():
        raise ValueError("Uniform auxiliary mask")
    tree = binary & ((early == 3) | (late == 3))
    green = tree | (binary & ((early == 1) | (late == 1)))
    unknown = binary & ((early == 0) | (late == 0))
    contrast, t0, t1 = scores[:3].astype(np.float32)
    mass = np.maximum(t0, t1) * (1 / (1 + np.exp(-np.clip(contrast, -40, 40))))
    windows = [dict() for _ in range(4)]
    for name, condition in (("cd", binary), ("anytree", tree), ("green", green)):
        distance = (cv2.distanceTransform((~condition).astype(np.uint8), cv2.DIST_L2, 5)
                    if condition.any() else np.full(binary.shape, 800, np.float32))
        for i, values in enumerate(windows):
            values[name + "_near"] = distance[region(i)].min()
    for i, values in enumerate(windows):
        area = region(i)
        peak = np.partition(mass[area].ravel(), [65536-k for k in (8, 64, 512, 4096)])[-64:]
        values.update(cd_here=binary[area].sum(), anytree_here=tree[area].sum(),
                      unknown_here=unknown[area].sum(), green_here=green[area].sum(),
                      aux_treemass_64=peak.mean(dtype=np.float64),
                      aux_treemass_context=mass[region(i, 64)].max(), aux_treemass_whole=mass.max())
    return [{k: round(float(v), 6) for k, v in row.items()} for row in windows]


def assess(spec, primary, secondary):
    # Never flag a quarter with a tree or unassigned transition. Even a flagged
    # quarter keeps every candidate pixel and its original notification.
    if secondary["anytree_here"] or secondary["unknown_here"]:
        return "protected_transition"
    if matches(spec["release"], primary | secondary):
        return "suspected_false_positive"
    return "insufficient_evidence"
