"""File-backed handoff between mask review and statistics."""
import hashlib
import json
from pathlib import Path


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def record_decision(folder, report, disposition, reason, parent=None):
    selected = fingerprint(report["request"]["mask"]["path"])
    original = selected
    if disposition == "adopt":
        if parent is None:
            raise ValueError("Adopting a candidate requires its previous review")
        earlier = json.loads(parent.read_text(encoding="utf-8"))
        if selected not in earlier["candidates"].values():
            raise ValueError("Reviewed file is not a candidate of the preceding review")
        original = earlier["initial"]
    elif parent is not None:
        raise ValueError("Only a candidate adoption takes a parent decision")
    valid = report["request"].get("valid")
    data = dict(disposition=disposition, reason=reason, initial=original, selected=selected,
                review=str(folder/"report.json"), parent=str(parent) if parent else None,
                valid=fingerprint(valid["path"]) if valid else None,
                valid_foreground=valid["foreground"] if valid else None,
                fully_valid=report["request"].get("fully_valid", False),
                candidates={k:fingerprint(folder/v["mask"]) for k,v in report["candidates"].items()})
    path = folder/"decision.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def checked_decision(path, source, root):
    decision = json.loads((root/path).read_text(encoding="utf-8"))
    if decision["selected"] != fingerprint(root/source["mask"]):
        raise ValueError("Statistics mask differs from the reviewed version")
    supplied = source.get("valid_mask")
    if decision["valid"] != (fingerprint(root/supplied) if supplied else None):
        raise ValueError("Statistics coverage differs from review")
    if decision["valid"] and decision["valid_foreground"] != 1:
        raise ValueError("Statistics requires a 0/1 validity mask")
    if not supplied and not (source.get("fully_valid") and decision["fully_valid"]):
        raise ValueError("Missing reviewed valid coverage")
    return decision
