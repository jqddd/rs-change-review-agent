"""Exploratory minimum coverage policy. It ranks only first-pass uncertainties."""
from __future__ import annotations
import numpy as np
from .review_policy import choose

def covered(x,ok,keys):
    first=choose(x,ok,keys,"uncertain",1)
    # One extra slot per scene with two or more valid tiles = the unspent quota.
    rest=choose(x,ok & ~first,keys,"uncertain",1,pooled=True)
    m=first|rest
    if (first & rest).any() or not np.array_equal(m.any(axis=1),ok.any(axis=1)):
        raise ValueError("coverage was lost")
    if int(m.sum())!=int(np.minimum(2,ok.sum(axis=1)).sum()):
        raise ValueError("aggregate capacity not respected")
    return m
