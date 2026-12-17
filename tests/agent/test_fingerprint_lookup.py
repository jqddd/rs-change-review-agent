import csv
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from agent_framework.fingerprint_lookup import lookup_fingerprints
from scripts.build_fingerprints import update_database


class FingerprintLookupTests(unittest.TestCase):
    before = "a" * 64
    after = "b" * 64

    def setUp(self):
        work = self.enterContext(TemporaryDirectory())
        self.source = Path(work) / "图对.csv"
        self.database = Path(work) / "指纹 #1.sqlite"

    def import_rows(self, *rows):
        with self.source.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("T1_SHA256", "T2_SHA256", "数据集", "台账来源", "本机双图和标签已验文件"))
            writer.writerows(rows)
        return update_database(self.source, self.database)

    def test_order_is_significant(self):
        self.import_rows((self.before, self.after, "LEVIR-CD+", "D1", "未核"))
        self.assertEqual(
            lookup_fingerprints(self.database, self.before.upper(), self.after),
            [{"dataset": "LEVIR-CD+", "verified_files": False}],
        )
        self.assertEqual(lookup_fingerprints(self.database, self.after, self.before), [])

    def test_increment_keeps_conflicting_datasets_and_source_evidence(self):
        self.import_rows((self.before, self.after, "LEVIR-CD", "D1", "未核"))
        self.import_rows(
            (self.before.upper(), self.after, "LEVIR-CD", "P1/P4", "是"),
            (self.before, self.after, "WHU-CD", "D1", "未核"),
        )
        self.import_rows((self.before, self.after, "LEVIR-CD", "P1/P4", "未核"))
        self.assertEqual(
            lookup_fingerprints(self.database, self.before, self.after),
            [
                {"dataset": "LEVIR-CD", "verified_files": True},
                {"dataset": "WHU-CD", "verified_files": False},
            ],
        )

    def test_missing_database_does_not_create_file(self):
        with self.assertRaises(sqlite3.OperationalError):
            lookup_fingerprints(self.database, self.before, self.after)
        self.assertFalse(self.database.exists())

    def test_bad_database_raises(self):
        self.database.write_bytes(b"not SQLite")
        with self.assertRaises(sqlite3.DatabaseError):
            lookup_fingerprints(self.database, self.before, self.after)

    def test_invalid_increment_leaves_existing_rows(self):
        self.import_rows((self.before, self.after, "BANDON", "D1", "是"))
        with self.assertRaises(ValueError):
            self.import_rows(
                (self.before, self.after, "WHU-CD", "D2", "是"),
                ("invalid", self.after, "LEVIR-CD", "P4", "未核"),
            )
        self.assertEqual(
            lookup_fingerprints(self.database, self.before, self.after),
            [{"dataset": "BANDON", "verified_files": True}],
        )
