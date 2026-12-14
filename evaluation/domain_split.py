"""Normalize annotated pair indexes for shared-domain evaluation."""
from pathlib import Path
import re

from evaluation.core import digest_json, sha256_file


def select_role(rows, role, count, dataset_id):
    available = [row for row in rows if row["role"] == role]
    available.sort(key=lambda row: digest_json([dataset_id, role, row["id"]]))
    if len(available) < count:
        raise ValueError(f"{dataset_id} has {len(available)} {role} samples, requires {count}")
    return available[:count]


def validate_split(index):
    """Reject group overlap or exact input tile reuse across declared roles."""
    dataset = index["dataset_id"]
    groups, seen_ids, image_hashes = {}, set(), {}
    for row in index["samples"]:
        sample_id, role, group = row["id"], row["role"], row["source_group"]
        if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", sample_id):
            raise ValueError("Sample IDs must be file-safe identifiers")
        if sample_id in seen_ids:
            raise ValueError(f"{dataset}: duplicate sample ID {sample_id}")
        if role not in {"reference", "evaluation"} or not group:
            raise ValueError(f"{dataset}: missing group or unsupported sample role")
        if groups.setdefault(group, role) != role:
            raise ValueError(f"{dataset}: source group {group} spans reference/evaluation")
        seen_ids.add(sample_id)
        for side in ("before", "after"):
            checksum = row["sha256"][side]
            if image_hashes.setdefault(checksum, role) != role:
                raise ValueError(f"{dataset}: identical source image spans reference/evaluation")
    return {"dataset_id": dataset, "groups": groups, "sample_count": len(seen_ids)}


def verify_paths(row):
    result = {}
    for key in ("before", "after", "label"):
        path = Path(row[key])
        if not path.is_absolute() or sha256_file(path) != row["sha256"][key]:
            raise ValueError(f"Sample {row['id']} changed or has nonabsolute path: {path}")
        result[key] = path
    return result
