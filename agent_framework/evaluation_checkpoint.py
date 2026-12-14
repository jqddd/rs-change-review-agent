"""Reuse only passing local records whose recorded artifacts still match."""
import hashlib
import json
from pathlib import Path
from agent_framework.routing_evaluation import assess


def verified_checkpoint(case, record):
    try:
        result = json.loads(Path(record).read_text(encoding="utf-8"))
        if not assess(case, result)["strict_passed"]:
            return None
        for invocation in result.get("invocations", []):
            artifacts = invocation.get("verified_artifacts", [])
            if not artifacts:
                return None
            for item in artifacts:
                with Path(item["path"]).open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != item["sha256"]:
                    return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None
