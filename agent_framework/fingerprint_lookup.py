"""Look up advisory dataset hints for an ordered pair of file digests."""

from contextlib import closing
from pathlib import Path
import re
import sqlite3


SCHEMA_VERSION = 1


def normalize_sha256(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("expected a SHA-256 hex digest")
    return value.lower()


def lookup_fingerprints(
    path: Path, before_sha256: str, after_sha256: str
) -> list[dict]:
    """Return inventory hints only. Missing or incompatible databases raise."""
    pair = (normalize_sha256(before_sha256), normalize_sha256(after_sha256))
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise sqlite3.DatabaseError("unsupported fingerprint database version")
        rows = db.execute(
            """SELECT dataset, MAX(verified_files)
               FROM fingerprints WHERE before_sha256 = ? AND after_sha256 = ?
               GROUP BY dataset ORDER BY dataset""",
            pair,
        ).fetchall()
    return [{"dataset": name, "verified_files": bool(verified)} for name, verified in rows]
