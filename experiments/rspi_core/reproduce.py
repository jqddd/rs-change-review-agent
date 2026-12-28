"""Read-only reconstruction of the tables from locally retained workbench exports.

No inference, network, workstation-specific identifier or saved result is required
to compute the metrics. CSV inputs must come from completed, authorised runs.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CROSS = ROOT.parents[1] / "integrations/rspi/workspace/cross_scene"
ACTIVE = CROSS / "active_comparison"
sys.path[:0] = [str(ROOT), str(ACTIVE), str(CROSS)]
import confirm_math as cm
from confirm_math import need
from summarize import goal_panel
from cost_numbers.recount_cost import recount
from verify_history import f1 as history_f1, stats


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_optional(folder, files):
    """If a run has a manifest, refuse to process modified evidence."""
    path = folder / "evidence.json"
    if path.is_file():
        pins = json.loads(path.read_bytes())
        for field in files:
            raw = (folder / (field + ".csv")).read_bytes()
            need(pins[field] == hashlib.sha256(raw).hexdigest(), "Changed evidence: " + field)


def orders(path, phase):
    rows = read(path / "requests.csv")
    size, rgb = {"fresh": (966, 966), "mixed": (1087, 593)}[phase]
    need(len(rows) == 3 * size, "Incomplete workbench requests")
    bank = {}
    for arm in cm.VARIANTS:
        ordered = sorted((r for r in rows if r["arm"] == arm), key=lambda r: int(r["mixed_index"]))
        need([int(r["mixed_index"]) for r in ordered] == list(range(1, size + 1)), "Invalid positions")
        need(len({r["id"] for r in ordered}) == size, "Duplicate request")
        for r in ordered:
            delivered = r["has_product"] == "True" and r["correct_goal"] == "True"
            need(r["correct_delivery"] == str(delivered), "Delivery mismatch")
            need(r["automatic"] == str(delivered and r["status"] == "completed"), "Status mismatch")
        bank[arm] = ordered
    agent = bank["agent"]
    need(sum(r["domain"] in cm.SPLITS for r in agent) == rgb, "Incorrect RGB support")
    for group in bank.values():
        need(all(all(a[k] == b[k] for k in ("id", "domain", "question", "task"))
                 for a, b in zip(agent, group, strict=True)), "Inputs are not paired")
    return bank


def risk(data, method):
    empty = [item for item in data.values() if not item["pos"]]
    alerts = [item for item in empty if item["masks"][method][1] > 0]
    pooled = cm.score_sum(cm.plus(item["masks"][method] for item in data.values()))
    empty_fp = sum(item["masks"][method][1] for item in empty)
    return {
        "pixels": pooled, "empty": len(empty), "empty_alerts": len(alerts),
        "empty_alert_rate": cm.rate(len(alerts), len(empty)), "empty_fp_pixels": empty_fp,
        "nonempty_fp_pixels": pooled["fp"] - empty_fp,
        "empty_by_domain": Counter(r["domain"] for r in empty),
        "alerts_by_domain": Counter(r["domain"] for r in alerts),
    }


def comparison(root, phase, draws):
    folder = root / phase
    verify_optional(folder, ("counts", "requests"))
    bank = orders(folder, phase)
    agent = bank["agent"]
    data = cm.parse(folder)
    metrics = cm.summarize(folder, draws=draws)
    primary = metrics["primary"]
    need(primary["n"] == len(data), "Missing enhanced detector outputs")
    best = primary["checks"][0]["best"]
    stats_by_method = primary["summary"]
    result = {
        "requests": len(agent),
        "phrases": len({r["question"] for r in agent}),
        "switches": sum(x["task"] != y["task"] for x, y in zip(agent, agent[1:])),
        "delivery": {k: goal_panel(v) for k, v in bank.items()},
        "rgb": len(data),
        "parents": len({(r["domain"], r["parent"]) for r in data.values()}),
        "sources": Counter(r["domain"] for r in data.values()),
        "macro_f1": {k: v["macro"] for k, v in stats_by_method.items()},
        "fixed": best, "delta": primary["checks"][0]["gap"],
        "by_task": {k: stats_by_method[k]["by_goal"] for k in ("agent", best)},
        "paired": {},
    }
    if draws:
        result["paired_delta_interval"] = primary["bootstrap"]["best"]
    # The split rule run in mixed is not an original-prompt LLM arm.
    for key, arm in [("keywords", "rules"), ("matched", "original")]:
        panel = metrics[key]
        result["paired"][arm] = dict(n=panel["n"], **{
            m: panel["summary"][m]["macro"] for m in ("agent", arm)})
    if phase == "fresh":
        result["risk"] = {m: risk(data, m) for m in ("agent", best)}
        result["cases"] = {}
        for order in (515, 549, 603):
            sample = data[agent[order - 1]["id"]]
            result["cases"][order] = {m: cm.score_sum(sample["masks"][m])
                                      for m in (best, "agent", "original", "table_cf")
                                      if m in sample["masks"]}
    return result, data, bank


def historical(root, data, banks):
    # Pair by the registered order, never by file name or by a model's scores.
    inputs = read(root / "experience_input.csv")
    need(len(inputs) == 148, "Missing historical or new pairs")
    parts = {}
    for group, phase, n in [("history", "mixed", 48), ("fresh", "fresh", 100)]:
        values = [r for r in inputs if r["group"] == group]
        need([int(r["number"]) for r in values] == list(range(1, n + 1)), "History order")
        pairs = [data[phase][r["id"]] for r in banks[phase]["agent"] if r["domain"] == "land256"]
        for r, pair in zip(values, pairs, strict=True):
            for key, fixed in (("bifa", "fixed_01"), ("cf", "fixed_04")):
                need(stats(r, key) == pair["masks"][fixed], "History is not paired with fixed masks")
        parts[group] = values
    history, fresh = parts["history"][:12], parts["fresh"]
    first = {k: float(history_f1(history, k)) for k in ("bifa", "cf")}
    later = {k: float(history_f1(fresh, k)) for k in ("bifa", "cf")}
    winner = max(first, key=first.get) if first["bifa"] != first["cf"] else None
    return {"prior_f1": first, "choice_by_prior": winner, "new_f1": later,
            "delta": later["bifa"] - later["cf"]}


def compute(args):
    root = args.comparison.resolve()
    out, data, banks = {}, {}, {}
    for phase in ("fresh", "mixed"):
        out[phase], data[phase], banks[phase] = comparison(root, phase, args.draws)
    need(data["fresh"].keys().isdisjoint(data["mixed"]), "Repeated request IDs")
    out["history"] = historical(root, data, banks)
    if args.tiny:
        import summarize
        summarize.D = args.tiny.resolve().parent
        need(args.tiny.resolve().name == "specialist", "Expected the specialist directory")
        summarize.add_tiny(data["fresh"], "fresh")
        out["fresh"]["tiny"] = cm.view(data["fresh"], ("tiny",))["summary"]["tiny"]["macro"]
    if args.cost:
        out["planning"] = {}
        for phase in data:
            rows = read(args.cost / (phase + ".csv"))
            numbers = [{k: int(v) for k, v in r.items()} for r in rows]
            totals = recount(numbers)
            known = out[phase]
            need(totals["n"] == known["requests"] and
                 totals["old"] == known["delivery"]["agent"]["api"], "Planning batch mismatch")
            out["planning"][phase] = totals
    if args.review:
        from priority import audit
        out["review"] = audit(args.review, data, banks, args.draws)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison", required=True, type=Path, help="active_comparison directory")
    p.add_argument("--tiny", type=Path, help="optional specialist directory")
    p.add_argument("--cost", type=Path, help="optional cost_numbers directory")
    p.add_argument("--review", type=Path, help="optional local folder with review CSVs")
    p.add_argument("--draws", type=int, default=5000,
                   help="paired bootstrap draws, use 0 for a quick deterministic check")
    args = p.parse_args()
    if not 0 <= args.draws <= 5000:
        p.error("use between 0 and 5000 draws")
    print(json.dumps(compute(args), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
