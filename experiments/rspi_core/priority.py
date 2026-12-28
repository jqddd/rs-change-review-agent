"""Read-only audit of review priority. All detections are retained.

The original ranking and assessment scripts live in review/archive. This
independent check works on their numeric outputs, with no model or workbench.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "review/runtime"))
from agent_framework.alert_inbox import ReviewItem, review_order

TOOLS = {
    "forest": "rs_forestchat_detect_forest_changes",
    "forest480": "rs_forestchat_detect_forest_changes",
    "road": "rs_mci_detect_roads",
    "land256": "rs_bifa_sysu_detect_changes",
    "land512": "rs_bifa_dsifn_detect_changes",
    "semantic": "rs_mambascd_detect_semantic_changes",
    "crop": "rs_bifa_clcd_detect_changes",
}
HELD = {"unseen": ("forest", 576), "medium_test": ("forest480", 15),
        "road_test": ("road", 600)}
BUDGETS = (48, 96, 154, 193, 256, 289)


def check(valid, message):
    if not valid:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index(items):
    result = {r["id"]: r for r in items}
    check(len(result) == len(items) and all(result), "Missing or repeated ID")
    return result


def bin_number(area, total):
    # Same inclusive upper bounds as supplement/rank.py.
    return bisect_left([total, 10 * total, 50 * total, 200 * total], 1000 * area)


def prior(development):
    """Fit the prior on the development panel alone, before seeing evaluation cases."""
    size, bad = Counter(), Counter()
    for sample in development.values():
        tp, fp, fn, tn = sample["masks"]["table_bifa"]
        if not tp + fp:
            continue
        tool = TOOLS[sample["domain"]]
        for group in (None, bin_number(tp + fp, tp + fp + fn + tn)):
            size[tool, group] += 1
            bad[tool, group] += int(tp + fn == 0)
    table = {}
    for tool in set(TOOLS.values()):
        center = (bad[tool, None] + 1) / (size[tool, None] + 2)
        for b in range(5):
            table[tool, b] = (bad[tool, b] + 10 * center) / (size[tool, b] + 10)
    return table


@dataclass(frozen=True)
class Candidate:
    key: str
    tool: str
    item: ReviewItem


def orders(candidates, rates):
    """The new ranking consumes only flags, areas and grid sizes, never labels."""
    keys = list(candidates)
    items = [candidates[i].item for i in keys]

    def historical(i):
        v = candidates[i]
        area, total = v.item.changed_pixels, v.item.total_pixels
        secondary = hashlib.sha256(("mac-review-priority-2026-12-24/" + v.key).encode()).hexdigest()
        return -rates[v.tool, bin_number(area, total)], secondary

    result = {
        "flag_area": [keys[i] for i in review_order(items)],
        "area": sorted(keys, key=lambda i: Fraction(candidates[i].item.changed_pixels,
                                                   candidates[i].item.total_pixels)),
        "old_learned": sorted(keys, key=historical),
    }
    for order in result.values():
        check(sorted(order) == sorted(keys), "Ranking changed the candidate set")
    return result


def marks(folder, name):
    file = folder / (name + ".csv")
    meta = folder / (name + ".json")
    if meta.is_file():
        doc = json.loads(meta.read_bytes())
        check(doc["output_sha"] == hashlib.sha256(file.read_bytes()).hexdigest(), "Changed flags")
        check(doc["profile"] == 4, "This report uses the no-deferral profile")
    result = index(rows(file))
    for r in result.values():
        check(int(r["minimum"]) == 4 and int(r["hold"]) == 0, "Unexpected notification hold")
        level, flag = int(r["level"]), int(r["mark"])
        check(level in range(-1, 4) and flag == int(level >= 0), "Invalid review marker")
        check(0 <= int(r["area"]) <= 65536, "Wrong area")
    return result


def cohorts(folder, data, banks):
    old = data["fresh"]
    decisions = index(banks["fresh"]["agent"])
    flags = marks(folder, "approved_known")
    blind = marks(folder, "approved_blind")
    check(flags.keys().isdisjoint(blind), "Development/evaluation overlap")
    check((old.keys() | data["mixed"].keys()).isdisjoint(blind), "Repeated evaluation case")
    eligible = {k for k, v in old.items() if v["domain"] in {"forest", "forest480", "road"}}
    check((flags.keys() & old.keys()) == eligible, "Incomplete original review markers")

    # The archived decision_eval.csv was in ascending key order, not request order.
    original = []
    for k, sample in sorted(old.items()):
        tp, fp, fn, tn = sample["masks"]["agent"]
        area, total = tp + fp, tp + fp + fn + tn
        domain = sample["domain"]
        r = decisions[k]
        check(TOOLS[domain] == r["selected"], "Different detector in original batch")
        candidate = r["status"] == "completed" and area > 0
        suspect = False
        if k in flags:
            marker = flags[k]
            check(int(marker["area"]) == area and marker["domain"] == domain, "Changed detection")
            suspect = bool(int(marker["mark"]))
        check(not suspect or candidate, "Non-candidate marked for review")
        original.append((k, domain, sample["parent"], area, total, suspect, candidate, tp, fp, fn))

    truth = {}
    for split, (domain, n) in HELD.items():
        cells = index(rows(folder / ("signals_" + split + ".csv")))
        check(len(cells) == n and cells.keys().isdisjoint(truth), "Invalid evaluation split")
        check(all(x["domain"] == domain and x["split"] == split for x in cells.values()), "Wrong split")
        truth.update(cells)
    check(truth.keys() == blind.keys(), "Unpaired signals")
    new = []
    for k, r in blind.items():
        v = truth[k]
        area = int(r["area"])
        tp, fp, fn = (int(v[f]) for f in ("tp", "fp", "fn"))
        check(min(tp, fp, fn) >= 0 and tp + fp + fn <= 65536, "Invalid confusion counts")
        check(int(v["area"]) == tp + fp == area and int(v["truth_count"]) == tp + fn, "Changed pixels")
        check(r["domain"] == v["domain"] and r["split"] == v["split"] and v["parent"], "Bad pairing")
        new.append((k, r["domain"], v["parent"], area, 65536, bool(int(r["mark"])),
                    0 < area < 65536, tp, fp, fn))
    return {"old": original, "extra": new}


def interval(cases, ranking, bad, draws, budget=96):
    """Paired parent bootstrap. Keep memory bounded while preserving the original RNG order."""
    import numpy as np

    gen = np.random.default_rng(449703)
    weights = np.zeros((draws, len(cases)), dtype=np.int16)
    for domain in sorted({x[1] for x in cases}):
        slots = [i for i, r in enumerate(cases) if r[1] == domain]
        parents, loc = np.unique([cases[i][2] for i in slots], return_inverse=True)
        n = len(parents)
        weights[:, slots] = gen.multinomial(n, np.full(n, 1 / n), size=draws)[:, loc]

    def counts(order):
        found = np.empty(draws)
        labels = np.array([bad[i] for i in order], dtype=np.int32)
        for start in range(0, draws, 128):
            block = weights[start:start + 128, order]
            end = np.cumsum(block, axis=1, dtype=np.int32)
            selected = np.clip(block - np.maximum(end - budget, 0), 0, None)
            found[start:start + len(block)] = np.where(
                selected.sum(axis=1) == budget, selected @ labels, np.nan)
        return found

    result = {}
    active = counts(ranking["flag_area"])
    for label in ("old_learned", "area"):
        delta = active - counts(ranking[label])
        finite = delta[np.isfinite(delta)]
        check(len(finite), "Too few candidates for resampling")
        result[label] = {"valid": len(finite),
                         "quantiles": np.quantile(finite, [.025, .5, .975]).round(5).tolist()}
    return result


def evaluate(cases, rates, draws):
    candidates = {}
    for i, (k, domain, _, area, total, flag, eligible, *_) in enumerate(cases):
        if eligible:
            candidates[i] = Candidate(k, TOOLS[domain], ReviewItem(flag, area, total))
        else:
            check(not flag, "Marked non-candidate")
    ranking = orders(candidates, rates)
    # Only now use the held-out labels to grade the queues.
    bad = [tp + fn == 0 and fp > 0 for *_, tp, fp, fn in cases]
    result = {"n": len(cases), "candidates": len(candidates), "false_alerts": sum(bad),
              "uncertain": sum(c.item.uncertain for c in candidates.values()), "rankings": {}}
    for name, order in ranking.items():
        found = [j for j, i in enumerate(order, 1) if bad[i]]
        result["rankings"][name] = {
            "found": {n: sum(v <= n for v in found) for n in BUDGETS if n <= len(order)},
            "checks_for_70": found[69] if len(found) >= 70 else None,
            "true_hits_at_96": sum(cases[i][7] > 0 for i in order[:96]),
        }
    if draws:
        result["delta_at_96"] = interval(cases, ranking, bad, draws)
    return result, ranking


def audit(folder, data, banks, draws):
    rates = prior(data["mixed"])
    result = {}
    for label, cases in cohorts(folder, data, banks).items():
        result[label], ranking = evaluate(cases, rates, draws)
        if label == "old":
            example = banks["fresh"]["agent"][548]["id"]
            order = [cases[i][0] for i in ranking["flag_area"]]
            result[label]["position_of_request_549"] = order.index(example) + 1 if example in order else None
    return result
