"""Optional local evidence. No registry writes, execution rights or model selection."""
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import sqlite3
import subprocess

from .fingerprint_lookup import lookup_fingerprints
from .domain_similarity import DOMAINS
from .scene_history import history_for, _domain_id


def _ranking(rows):
    if not isinstance(rows, list) or len(rows) != len(DOMAINS):
        return []
    clean = []
    for row in rows:
        name, distance = row["dataset"], row["distance"]
        if name not in DOMAINS or type(distance) not in (int, float) or not math.isfinite(distance):
            return []
        clean.append({"dataset": _domain_id(name), "distance": distance})
    if len({row["dataset"] for row in clean}) != len(DOMAINS):
        return []
    return sorted(clean, key=lambda row: row["distance"])


def public_advice(advice, backends):
    allowed = {"levir", "whu", "levirplus", "levir-mci", "s2looking", "fotbcd",
               "bandon", "gz", "second", "egy-bcd", "iccd", "valaiscd"}
    output = dict(registered=advice["registered"] is True,
                  matches=[name for name in advice["matches"] if name in allowed],
                  unavailable=[k for k in advice["unavailable"] if k in ("stats", "dino", "history")],
                  similarity={}, history={})
    if advice["fingerprint"] in ("miss", "ambiguous", "verified_files", "index_only", "unavailable"):
        output["fingerprint"] = advice["fingerprint"]
    for method in ("stats", "dino"):
        rows = advice["similarity"].get(method, [])
        output["similarity"][method] = [
            {"dataset": row["dataset"], "distance": row["distance"]} for row in rows
            if row["dataset"] in allowed and type(row["distance"]) in (int, float)
            and math.isfinite(row["distance"])]
    for key in backends:
        if key not in advice["history"]:
            continue
        info = advice["history"][key]
        entry = {"training_domains": [name for name in info["training_domains"] if name in allowed]}
        for field in ("references", "historical_benchmarks"):
            if field not in info:
                continue
            entry[field] = [
                {"domain": r["domain"], "sample_count": r["sample_count"], "change_f1": r["change_f1"],
                 "evaluation_id": r["evaluation_id"], "scope": "local_subset_only_overlap_unverified"}
                for r in info[field] if r["domain"] in allowed
                and isinstance(r.get("evaluation_id"), str)
                and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", r["evaluation_id"])
                and (type(r["sample_count"]) is int or r["sample_count"] is None)
                and (type(r["change_f1"]) in (int, float) and 0 <= r["change_f1"] <= 1
                     or r["change_f1"] is None)]
        output["history"][key] = entry
    return output


class ModelAdvice:
    def __init__(self, config):
        self.root = Path(config["root"])
        self.python = Path(config["python"])
        self.manifest_sha = config["feature_manifest_sha256"]
        if not self.root.is_absolute() or not self.python.is_absolute():
            raise ValueError("Absolute reference paths required")

    def _similarity(self, pair):
        folder = self.root / "features"
        if sha256((folder / "manifest.json").read_bytes()).hexdigest() != self.manifest_sha:
            raise ValueError("Feature manifest changed")
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "APPDATA",
                                "LOCALAPPDATA", "WINDIR", "HOMEDRIVE", "HOMEPATH", "COMSPEC"}}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        result = subprocess.run(
            [str(self.python), "-B", "-X", "utf8", "-m", "agent_framework.domain_similarity",
             "--root", str(folder), "--manifest-sha256", self.manifest_sha,
             "--before", str(pair.before.path), "--after", str(pair.after.path)],
            cwd=Path(__file__).resolve().parents[1], env=env, stdin=subprocess.DEVNULL,
            capture_output=True, encoding="utf-8", timeout=120, check=True,
        )
        data = json.loads(result.stdout)
        ranked = {}
        for name in ("stats", "dino"):
            try:
                ranked[name] = _ranking(data.get(name))
            except (TypeError, KeyError, ValueError, OverflowError):
                ranked[name] = []
        return ranked

    def describe(self, request, pair, source, backends):
        try:
            hits = lookup_fingerprints(self.root / "fingerprints.sqlite",
                                       request["before_sha256"], request["after_sha256"])
            state = ("miss" if not hits else "ambiguous" if len(hits) > 1 else
                     "verified_files" if hits[0]["verified_files"] else "index_only")
        except (sqlite3.Error, OSError, ValueError):
            hits, state = [], "unavailable"
        datasets = [_domain_id(row["dataset"]) for row in hits]
        output = dict(registered=bool(source), fingerprint=state, matches=datasets,
                      similarity={}, unavailable=[])
        if source:
            domains = [_domain_id(source)]
        elif state == "verified_files":
            domains = datasets
        else:
            try:
                output["similarity"] = self._similarity(pair)
            except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError):
                output["similarity"] = {}
            domains = []
            for method in ("stats", "dino"):
                rows = output["similarity"].get(method)
                if rows:
                    domains.extend(row["dataset"] for row in rows[:2])
                else:
                    output["unavailable"].append(method)
        try:
            output["history"] = history_for(backends, domains)
        except (OSError, KeyError, TypeError, ValueError):
            output["history"] = {}
            output["unavailable"].append("history")
        return output


def upload_advice(config, request, pair, source, backends):
    """Optional local evidence for an already eligible, host-authorized pair."""
    from hashlib import file_digest

    def matches(path, expected):
        if path.drive.startswith("\\\\") or not path.is_file():
            return False
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest() == expected

    try:
        advisor = ModelAdvice(config)
        index = advisor.root / "fingerprints.sqlite"
        if (not matches(index, config["fingerprints_sha256"])
                or not matches(advisor.python, config["python_sha256"])):
            return None
        result = advisor.describe(request, pair, source, backends)
        if matches(index, config["fingerprints_sha256"]):
            return public_advice(result, backends)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, sqlite3.Error):
        # Bad or incomplete ancillary data must not block the original detector.
        return None
    return None
