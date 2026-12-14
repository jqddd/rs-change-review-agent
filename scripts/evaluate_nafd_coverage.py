"""Compare six-band COLD and chronological S-CCD on interpreted NAFD event intervals."""
import csv
from collections import defaultdict
from datetime import date
from io import StringIO
from pathlib import Path
import re
import sys
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyxccd

from algorithms.cold_monitor.inference import native_detect
from evaluation.core import digest_json, ratio, read_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "pyxccd"
SOURCE = DATA / "pyxccd_data.zip"
REFERENCE = "data/correction/nafd_rearrange_v2.csv"
FIRST_YEAR, LAST_YEAR = 1991, 2012
COUNT = 128


def series(data):
    observations = np.loadtxt(StringIO(data.decode("utf-8-sig")), delimiter=",", dtype=np.int64, ndmin=2)
    if observations.shape[1] != 10:
        raise ValueError("Unexpected archive Landsat series schema")
    dates, values, qa = observations[:, 0] - 366, observations[:, 1:7], observations[:, 8]
    # Stable sort keeps the source order within each date. Prefer an eligible
    # clear observation over flagged alternatives, then retain the first.
    eligible = (qa == 0) & (values > 0).all(axis=1) & (values < 10000).all(axis=1)
    keep = eligible & (dates >= date(1984, 1, 1).toordinal()) & (dates <= date(LAST_YEAR, 12, 31).toordinal())
    clear_indices = np.flatnonzero(keep)
    days, unique = np.unique(dates[clear_indices], return_index=True)
    arrays = np.ascontiguousarray(values[clear_indices[unique]], dtype=np.int64)
    return days, arrays, np.zeros(len(days), dtype=np.int64)


def sccd_online(days, values, qa, p):
    cutoff = int(np.searchsorted(days, date(FIRST_YEAR, 1, 1).toordinal()))

    def args(start, end):
        return days[start:end], *(values[start:end, i] for i in range(6)), qa[start:end]

    pack = pyxccd.sccd_detect(*args(0, cutoff), p_cg=p["p_cg"], conse=p["conse"], lam=p["lam"],
                              anomaly_pcg=p["anomaly_pcg"])
    updates = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        end = int(np.searchsorted(days, date(year + 1, 1, 1).toordinal()))
        if end > cutoff:
            pack = pyxccd.sccd_update(pack, *args(cutoff, end), p_cg=p["p_cg"], conse=p["conse"], lam=p["lam"],
                                      anomaly_pcg=p["anomaly_pcg"], predictability_pcg=p["predictability_pcg"])
            updates.append(year)
        cutoff = end
    return pack.rec_cg, updates


def scored_breaks(codes, *, confirmed_only):
    results = []
    for row in codes:
        day = int(row["t_break"])
        if not day or (confirmed_only and row["change_prob"] != 100):
            continue
        event = date.fromordinal(day)
        if FIRST_YEAR <= event.year <= LAST_YEAR:
            results.append(event.isoformat())
    return sorted(set(results))


def match_breaks(predictions, intervals):
    available = sorted(intervals, key=lambda x: (x[1], x[0]))
    hits = 0
    for day in predictions:
        year = date.fromisoformat(day).year
        candidate = next((i for i, (lo, hi) in enumerate(available) if lo <= year <= hi), None)
        if candidate is not None:
            available.pop(candidate)
            hits += 1
    return {"tp": hits, "fp": len(predictions) - hits, "fn": len(intervals) - hits}


def summarize(rows, name):
    stats = {key: sum(row["scores"][name][key] for row in rows) for key in ("tp", "fp", "fn")}
    tp, fp, fn = (stats[key] for key in ("tp", "fp", "fn"))
    return {**stats, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def main():
    cold_policy = read_json(ROOT / "configs" / "policies" / "cold_research_v1.json")
    sccd_policy = read_json(ROOT / "RS-Dataset" / "mcp-smoke" / "t07" / "policy.json")
    out = ROOT / "reports" / "labelled-task-coverage" / f"nafd-cold-sccd-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows, skipped = [], []
    with ZipFile(SOURCE) as archive:
        paths = {match[1]: name for name in archive.namelist()
                 if (match := re.fullmatch(r"data/nafd_singlepath_spectral/spectral_(\d+)\.csv", name))}
        ids = {row["plotid"] for row in csv.DictReader(archive.read("data/correction/nafd_allplotid_v2.csv").decode("utf-8-sig").splitlines())}
        reference_hash = archive.getinfo(REFERENCE).CRC
        labels = defaultdict(list)
        for row in csv.DictReader(archive.read(REFERENCE).decode("utf-8-sig").splitlines()):
            lo, hi = (int(row[key]) for key in ("beginning", "ending"))
            if FIRST_YEAR <= lo <= hi <= LAST_YEAR and row["change_process"] not in ("", "Stable", "Growth/Recovery"):
                labels[row["plotid"]].append((lo, hi, row["change_process"]))
        selection = sorted(ids & paths.keys(), key=lambda pid: digest_json(["nafd-sixband-v1", pid]))[:COUNT]
        if len(selection) != COUNT:
            raise ValueError("Fewer matched NAFD author plot IDs than requested")
        for pid in selection:
            days, bands, qa = series(archive.read(paths[pid]))
            cutoff = int(np.searchsorted(days, date(FIRST_YEAR, 1, 1).toordinal()))
            if cutoff < 24 or days[cutoff - 1] - days[0] < 730 or len(days) < 48:
                skipped.append({"site_id": pid, "reason": "insufficient clear historical data"})
                continue
            try:
                cold = native_detect({"dates": days, "values": bands, "qa": qa, "policy": cold_policy})
                sccd, updates = sccd_online(days, bands, qa, sccd_policy)
            except (RuntimeError, ValueError, IndexError) as exc:
                skipped.append({"site_id": pid, "reason": str(exc)})
                continue
            results = {"cold": scored_breaks(cold, confirmed_only=True), "sccd": scored_breaks(sccd, confirmed_only=False)}
            intervals = [(lo, hi) for lo, hi, _ in labels[pid]]
            rows.append({"site_id": pid, "archive_crc32": f"{archive.getinfo(paths[pid]).CRC:08x}",
                         "clear_observations": len(days), "sccd_initial_observations": cutoff, "update_years": updates,
                         "predictions": results, "reference_year_intervals": labels[pid],
                         "scores": {name: match_breaks(values, intervals) for name, values in results.items()}})
    if not rows:
        raise ValueError("No NAFD series supported by both algorithms")
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "NAFD interpreted Landsat disturbance intervals", "source_archive_sha256": sha256_file(SOURCE),
               "source": "https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/80881ce265ef4f2cff7c58217223ea6ca2caac04/tutorials/notebooks/10_performance_eval_general_landsat.ipynb",
               "reference_crc32": f"{reference_hash:08x}", "sample_count": len(rows), "selection_count": COUNT, "skipped": skipped,
               "cold": summarize(rows, "cold"), "sccd": summarize(rows, "sccd"), "version": pyxccd.__version__,
               "scope": "Clear QA=0 Landsat observations within scaled reflectance range; six bands and the same scoring years for both methods.",
               "year_window": [FIRST_YEAR, LAST_YEAR], "cold_policy": cold_policy, "sccd_policy": sccd_policy,
               "limit": "Reference is interpreted disturbance-year intervals. Track generic confirmed breaks without semantic filtering. S-CCD initializes through 1990 and updates year by year; onset dates do not measure alert latency."})
    print(out / "summary.json", len(rows), flush=True)


if __name__ == "__main__":
    main()
