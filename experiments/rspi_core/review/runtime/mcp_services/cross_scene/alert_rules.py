"""Risk of issuing a *notification*, never an edit to the existing mask.

Evidence scores are descriptive, not calibrated probabilities. Only the fixed CPU
forest and road backends can enter this code. No cross-request state is kept.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Evidence(NamedTuple):
    area: int
    peak: float
    total: float
    local_mean: float
    local_max: float
    strongest: float
    gap: float
    correlation: float


def forest_signals(margin, frames):
    from mcp_services.cross_scene.forest_support import features, support

    x, gap, corr = features(frames)
    # No suppression on nearly flat images, very little paired contrast, extreme
    # illumination differences, or images outside the range of the auxiliary model.
    if not (.02 <= gap <= .22 and (corr < .17 or gap > .070)):
        return None
    light = x[:, :6].reshape(1, 2, 3, 64, 64).mean(2)
    if float(light.flatten(2).std(dim=2, unbiased=False).min()) < .125:
        return None
    predicted = support(x)
    cells = margin.reshape(64, 4, 64, 4).max(axis=(1, 3)) > 0
    occupied = predicted[cells]
    if not occupied.size:
        return None
    return Evidence(int(np.count_nonzero(margin > 0)), float(margin.max()),
                    float(predicted.sum()), float(occupied.sum()) / (occupied.size + 1),
                    float(occupied.max()), float(np.partition(predicted.ravel(), -16)[-16:].mean()),
                    gap, corr)


def forest_grade(s):
    """-1 means ordinary output, 0 means annotate only. Larger values require more agreement."""
    if s is None or s.strongest >= .30:
        return -1
    if s.area > 2048 or s.peak >= 6.:
        return 0
    # Compare evidence globally and in the location proposed by the detector.
    unsupported = (s.local_max < .013 or s.local_mean < .0035 or s.total < 11.
                   or (s.local_mean < .006 and s.total < 25.))
    weak_peak = (s.peak < .60 or (s.peak < 1.5 and s.strongest < .20 and s.total < 55.)
                 or (s.peak < 2.3 and s.total < 28.))
    mixed = (s.correlation < .15 and s.gap > .055 and s.peak < 3. and s.local_mean < .007)
    small = (s.correlation < .125 and s.gap > .065 and s.peak < 2.
             and s.strongest < .20 and s.area <= 128)
    if not (unsupported or weak_peak or mixed or small):
        return 0
    if not (s.peak < 4. and s.area <= 512 and s.strongest < .2 and s.total < 70.):
        return 1
    if not ((s.peak < 1.1 or s.local_max < .009) and s.area <= 128 and s.total < 45.):
        return 2
    return 3


def road_grade(margin):
    # Tiny road hits can be valid. A road result is never suppressed.
    area = int(np.count_nonzero(margin > 0))
    return 0 if 0 < area <= 16 and float(margin.max()) < 1.3 else -1


def grade(task, logits, frames):
    values = logits.detach().cpu().numpy()
    classes = 2 if task == "forest_change" else 3
    if values.shape != (1, classes, 256, 256) or values.dtype != np.float32 or not np.isfinite(values).all():
        return None
    scores = values[0]
    if task == "forest_change":
        return forest_grade(forest_signals(scores[1] - scores[0], frames))
    if task == "road_change":
        margin = scores[1] - np.maximum(scores[0], scores[2])
        # The original three-class argmax keeps road on a 1/2 tie, not on a 0/1 tie.
        if np.any(margin == 0):
            return -1
        return road_grade(margin)
    return -1


def advice(level, minimum):
    if type(level) is not int or level not in (-1, 0, 1, 2, 3):
        return "unassessed"
    if level < 0:
        return None
    if type(minimum) is int and minimum in (1, 2, 3) and level >= minimum:
        return "weak"
    return "uncertain"


def assess(task, logits, frames):
    from agent_framework.alert_profile import MINIMUM

    return advice(grade(task, logits, frames), MINIMUM)
