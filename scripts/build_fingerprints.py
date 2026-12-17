"""Build or update the advisory fingerprint database from an inventory CSV."""

import argparse
from contextlib import closing
import csv
from pathlib import Path
import sqlite3

from agent_framework.fingerprint_lookup import SCHEMA_VERSION, normalize_sha256


_COLUMNS = ("T1_SHA256", "T2_SHA256", "数据集", "台账来源", "本机双图和标签已验文件")
_VERIFICATION = {"是": 1, "未核": 0}


def update_database(csv_path: Path, db_path: Path) -> int:
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not reader.fieldnames or not set(_COLUMNS).issubset(reader.fieldnames):
            raise ValueError("fingerprint CSV is missing required columns")
        for row in reader:
            before, after, dataset, ledger, verification = (row[key] for key in _COLUMNS)
            if not all((before, after, dataset, ledger)) or verification not in _VERIFICATION:
                raise ValueError(f"invalid fingerprint CSV row at line {reader.line_num}")
            rows.append((
                normalize_sha256(before), normalize_sha256(after), dataset, ledger,
                _VERIFICATION[verification],
            ))

    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
            db.execute("""CREATE TABLE fingerprints (
                before_sha256 TEXT NOT NULL,
                after_sha256 TEXT NOT NULL,
                dataset TEXT NOT NULL,
                ledger_source TEXT NOT NULL,
                verified_files INTEGER NOT NULL CHECK(verified_files IN (0, 1)),
                PRIMARY KEY (before_sha256, after_sha256, dataset, ledger_source)
            ) WITHOUT ROWID""")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise sqlite3.DatabaseError("unsupported fingerprint database version")
        db.executemany(
            """INSERT INTO fingerprints VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(before_sha256, after_sha256, dataset, ledger_source)
               DO UPDATE SET verified_files = MAX(fingerprints.verified_files, excluded.verified_files)""",
            rows,
        )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    print(f"Imported {update_database(args.csv, args.database)} fingerprint rows")


if __name__ == "__main__":
    main()
