"""Summarize paired trials. Stopped requests contribute time but no artificial pixel counts."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def divide(num, den):
    return num / den if den else None


def load_records(root, graded):
    metadata = json.loads((root / "scored.json").read_bytes())
    raw = (root / "scores.jsonl").read_bytes()
    if sha256(raw).hexdigest() != metadata["score_hash"]:
        raise ValueError("Score file changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len({r["key"] for r in rows}) != len(rows) or len(rows) != metadata["count"]:
        raise ValueError("Duplicate or incomplete requests")
    base = {(r["domain"], r["id"]): r for r in rows if r["shift"] == 0}
    for r in rows:
        ref = base[(r["domain"], r["id"])]
        if (ref["fg"], ref["label_sha"]) != (r["fg"], r["label_sha"]):
            raise ValueError("Perturbation changed the target label")
        if "C_tp" in r and not r["repaired"]:
            if any(r["C_" + m] != r["A_" + m] for m in ("tp", "fp", "fn")):
                raise ValueError("Reference output drift on unchanged input")
        for arm in ("A", "B", "C", "rejected"):
            if arm + "_tp" in r and r[arm + "_tp"] + r[arm + "_fn"] != r["fg"]:
                raise ValueError("Invalid confusion matrix")
        if graded:
            from agent_framework.m3_policy import grade_geometry

            data = (root / "evidence" / (r["key"] + ".json")).read_bytes()
            if sha256(data).hexdigest() != r["proof_hash"]:
                raise ValueError("Geometry record changed")
            evidence = json.loads(data)
            start = perf_counter()
            grade = grade_geometry(
                evidence["initial"],
                verified=evidence["accepted"],
                repaired=evidence["repaired"],
                repair_reason=evidence["reason"],
                estimate_allowed=True,
                source_verified=True,
                grid_comparable=True,
                full_support=True,
                quality_usable=True,
            )
            r["grade_ms"] = (perf_counter() - start) * 1000
            r["grade"] = grade["level"]
            r["action"] = grade["action"]
            if (grade["action"] in ("detect", "detect_repaired")) != r["accepted"]:
                raise ValueError("Strict gate changed")
            if grade["action"] == "estimate" and r["raw"] != "unknown":
                raise ValueError("Estimate on inadmissible request")
    return rows


def prediction(r, policy):
    if policy == "B_fallback":
        return "B" if "B_tp" in r else "A"
    if policy == "legacy_estimate":
        return "A" if r["raw"] == "unknown" else "C"
    if policy == "graded_estimate":
        return "A" if r["action"] == "estimate" else "C"
    return policy


def summarize(group, policy):
    done = []
    ms = 0.0
    for r in group:
        arm = prediction(r, policy)
        if policy != "A":
            ms += r["B_geo_ms"] if policy.startswith("B") else r["C_geo_ms"]
        if policy == "graded_estimate":
            ms += r["grade_ms"]
        if arm + "_tp" not in r:
            continue
        ms += r[arm + "_model_ms"]
        done.append((r, arm))
    tp, fp, fn = (sum(r[arm + "_" + m] for r, arm in done) for m in ("tp", "fp", "fn"))
    f1 = [
        2 * r[k + "_tp"] / (2 * r[k + "_tp"] + r[k + "_fp"] + r[k + "_fn"]) for r, k in done if r["fg"]
    ]
    return dict(
        n=len(group),
        done=len(done),
        completion=divide(len(done), len(group)),
        unique=len({(r["domain"], r["id"]) for r, k in done}),
        positive_requested=sum(r["fg"] > 0 for r in group),
        positive=len(f1),
        good80=sum(f >= 0.80 for f in f1),
        good90=sum(f >= 0.90 for f in f1),
        negative_fp=sum(not r["fg"] and r[k + "_fp"] > 0 for r, k in done),
        tp=tp,
        fp=fp,
        fn=fn,
        f1=divide(2 * tp, 2 * tp + fp + fn),
        iou=divide(tp, tp + fp + fn),
        ms_per_request=divide(ms, len(group)),
        ms_per_completion=divide(ms, len(done)),
    )


def build(rows, graded):
    results = {}

    def emit(tag, subset, arms):
        results[tag] = {arm: summarize(subset, arm) for arm in arms}

    for scenario in ("natural", "shift6"):
        data = [r for r in rows if bool(r["shift"]) == (scenario == "shift6")]
        for split in ("all", "development", "remaining"):
            section = [r for r in data if split == "all" or r["split"] == split]
            for domain in ["all"] + sorted({r["domain"] for r in section}):
                part = [r for r in section if domain == "all" or r["domain"] == domain]
                tag = "/".join((scenario, split, domain))
                arms = ["A", "B", "B_fallback", "C", "legacy_estimate"]
                if graded:
                    arms.append("graded_estimate")
                emit(tag, part, arms)
                emit(tag + "/AB", [r for r in part if "B_tp" in r], ["A", "B"])
                emit(tag + "/ABC", [r for r in part if "B_tp" in r and r["accepted"]], ["A", "B", "C"])
                emit(tag + "/AC", [r for r in part if r["accepted"]], ["A", "C"])
                emit(tag + "/blocked", [r for r in part if not r["accepted"]], ["A"])
                emit(tag + "/retry_pass", [r for r in part if r["repaired"]], ["A", "C"])
                emit(tag + "/retry_fail", [r for r in part if "rejected_tp" in r], ["A", "rejected"])
                for status in ("aligned", "misaligned", "unknown", "refused"):
                    cases = [r for r in part if r["raw"] == status]
                    emit(tag + "/" + status, cases, ["A", "C"])
                    emit(tag + "/" + status + "_AB", [r for r in cases if "B_tp" in r], ["A", "B"])
                if graded:
                    for level in sorted({r["grade"] for r in part}):
                        emit(
                            tag + "/level_" + level,
                            [r for r in part if r["grade"] == level],
                            ["A", "graded_estimate"],
                        )
                    emit(tag + "/new_estimates", [r for r in part if r["action"] == "estimate"], ["A"])
                    emit(
                        tag + "/held_for_review",
                        [r for r in part if r["raw"] == "unknown" and r["action"] != "estimate"],
                        ["A"],
                    )
    return results


def dump_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_effect(group, arm, seed=120316, draws=2000):
    """Bootstrap entire parents within domain. Never resample pixels or signs separately."""
    rng = np.random.default_rng(seed)
    counts = defaultdict(Counter)
    direction = Counter()
    for r in group:
        key = (r["domain"], r["parent"])
        k = prediction(r, arm)
        for label, name in (("direct", "A"), ("compare", k)):
            for m in ("tp", "fp", "fn"):
                counts[key][label + m] += r[name + "_" + m]
        if r["fg"]:
            # For a non-empty reference, IoU and F1 orderings coincide.
            change = r[k + "_tp"] * (r["fg"] + r["A_fp"]) - r["A_tp"] * (r["fg"] + r[k + "_fp"])
            direction["gain" if change > 0 else "loss" if change < 0 else "tie"] += 1
    fields = [s + m for s in ("direct", "compare") for m in ("tp", "fp", "fn")]
    matrix = np.zeros((draws, 6), dtype=np.int64)
    for domain in sorted({k[0] for k in counts}):
        x = np.asarray([[r[f] for f in fields] for k, r in counts.items() if k[0] == domain])
        for start in range(0, draws, 100):
            n = min(draws - start, 100)
            indexes = rng.integers(len(x), size=(n, len(x)))
            matrix[start : start + n] += x[indexes].sum(axis=1)

    def values(m):
        tp, fp, fn = m.T
        den = 2 * tp + fp + fn
        return np.divide(2 * tp, den, out=np.full(draws, np.nan), where=den != 0)

    delta = values(matrix[:, 3:]) - values(matrix[:, :3])
    valid = delta[np.isfinite(delta)]
    pos = sum(c["directtp"] + c["directfn"] > 0 for c in counts.values())
    report = dict(
        count=len(group),
        parents=len(counts),
        positive_parents=pos,
        gain=direction["gain"],
        loss=direction["loss"],
        tie=direction["tie"],
        valid_draws=len(valid),
        lower=None,
        upper=None,
    )
    if pos >= 10 and len(valid) >= 0.95 * draws:
        report["lower"], report["upper"] = np.quantile(valid, [0.025, 0.975]).tolist()
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--graded", action="store_true")
    args = cli.parse_args()
    rows = load_records(args.benchmark, args.graded)
    summary = build(rows, args.graded)
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    dump_csv(
        args.out / "groups.csv",
        [
            dict(group=key, policy=arm, **result)
            for key, arms in summary.items()
            for arm, result in arms.items()
        ],
    )
    effects = []
    for scenario in ("natural", "shift6"):
        for split in ("all", "development", "remaining"):
            cohort = [
                r
                for r in rows
                if bool(r["shift"]) == (scenario == "shift6") and (split == "all" or r["split"] == split)
            ]
            for arm in ("B", "B_fallback", "C", "rejected"):
                matched = [
                    r
                    for r in cohort
                    if prediction(r, arm) + "_tp" in r and (arm != "C" or r["repaired"])
                ]
                effects.append(
                    dict(scenario=scenario, split=split, compare=arm, **paired_effect(matched, arm))
                )
    dump_csv(args.out / "paired_effects.csv", effects)
    if args.graded:
        dump_csv(
            args.out / "routing.csv",
            [
                {k: r[k] for k in ("key", "split", "raw", "grade", "action", "reason", "grade_ms")}
                for r in rows
            ],
        )
    for scenario in ("natural", "shift6"):
        print(scenario)
        for arm, r in summary[scenario + "/all/all"].items():
            print(arm, r["done"], r["positive"], r["f1"], r["iou"], r["ms_per_request"])
