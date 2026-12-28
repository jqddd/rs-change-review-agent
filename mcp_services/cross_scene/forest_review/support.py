"""Local optical evidence for an existing forest-change candidate, independent of routing."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import SUPPORT_WEIGHT

N_BYTES = 269026


def _color_ratios(rgb, mean):
    green = rgb[:, 1:2]
    return torch.cat(((green - rgb[:, :1]) / (mean + .05),
                      (green - rgb[:, 2:3]) / (mean + .05)), 1)


def describe(pair):
    """Pool each 4 by 4 tile. The 19 planes are derived solely from the two RGB frames."""
    rgb = pair.permute(0, 1, 4, 2, 3).float() * (1 / 255)
    a, b = rgb[:, 0], rgb[:, 1]
    ga, gb = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    joint = torch.cat([a, b, ga ** 2, gb ** 2, ga * gb, (b - a).abs()], 1)
    pooled = F.avg_pool2d(joint, 4)
    first, last = pooled[:, :3], pooled[:, 3:6]
    x, y = first.mean(1, keepdim=True), last.mean(1, keepdim=True)
    sx = (pooled[:, 6:7] - x * x).clamp_min(0)
    sy = (pooled[:, 7:8] - y * y).clamp_min(0)
    corr = (pooled[:, 8:9] - x * y) / torch.sqrt((sx + .00012) * (sy + .00012))
    return torch.cat([
        (first - .36) * 5, (last - .36) * 5, (last - first) * 5,
        pooled[:, 9:12] * 5, _color_ratios(first, x) * 4, _color_ratios(last, y) * 4,
        (torch.sqrt(sx) - .05) * 12, (torch.sqrt(sy) - .05) * 12, corr,
    ], 1)


def _block(channels, width, stride=1):
    return nn.Sequential(nn.Conv2d(channels, width, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(width), nn.SiLU())


class Support(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(_block(19, 16), _block(16, 16))
        self.middle = nn.Sequential(_block(16, 24, 2), _block(24, 24))
        self.wide = nn.Sequential(_block(24, 32, 2), _block(32, 32), _block(32, 32))
        self.join = nn.Sequential(_block(56, 24), _block(24, 24))
        self.final = nn.Sequential(_block(40, 16), nn.Conv2d(16, 1, 1))

    def forward(self, inputs):
        local = self.local(inputs)
        mid = self.middle(local)
        coarse = F.interpolate(self.wide(mid), scale_factor=2, mode="nearest")
        joined = self.join(torch.cat((mid, coarse), 1))
        return self.final(torch.cat((local, F.interpolate(joined, scale_factor=2, mode="nearest")), 1))


@lru_cache(maxsize=1)
def _net(path):
    """Only load the pinned numerical arrays from this package."""
    with path.open("rb") as stream:
        data = stream.read(N_BYTES + 1)
    if len(data) != N_BYTES or sha256(data).hexdigest() != SUPPORT_WEIGHT:
        raise ValueError("Unexpected support weights")
    with torch.random.fork_rng(devices=[]):
        net = Support()
    with np.load(BytesIO(data), allow_pickle=False) as weights:
        state = {key: torch.from_numpy(weights[key]) for key in weights.files}
    net.load_state_dict(state, strict=True)
    return net.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def features(frames):
    images = np.stack(frames)
    if images.shape != (2, 256, 256, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected source pixels")
    x = describe(torch.from_numpy(images).unsqueeze(0))
    color_gap = float(x[:, 9:12].mean()) / 5.0
    local_corr = float(x[:, 18].mean())
    return x, color_gap, local_corr


@torch.inference_mode()
def support(x, path):
    logits = _net(path)(x.contiguous(memory_format=torch.channels_last))
    p = logits.sigmoid()[0, 0].numpy()
    if p.shape != (64, 64) or not np.isfinite(p).all():
        raise ValueError("Invalid support output")
    return p


class Evidence(NamedTuple):
    area: int
    peak: float
    total: float
    local_mean: float
    local_max: float
    strongest: float
    gap: float
    correlation: float


def forest_signals(margin, frames, path):
    x, gap, corr = features(frames)
    # Skip grading on nearly flat images, very little paired contrast, extreme
    # illumination differences, or images outside the range of the auxiliary model.
    if not (.02 <= gap <= .22 and (corr < .17 or gap > .070)):
        return None
    light = x[:, :6].reshape(1, 2, 3, 64, 64).mean(2)
    if float(light.flatten(2).std(dim=2, unbiased=False).min()) < .125:
        return None
    predicted = support(x, path)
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
