"""Offline release checks. No downloads, raw dataset, Torch, or private configuration."""
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from agent_framework.domain_similarity import BASE_TEMPLATE, DOMAINS, library_domains, read_matrices, row_digest
from agent_framework.fingerprint_lookup import lookup_fingerprints
from agent_framework.scene_advice import ModelAdvice, _ranking, public_advice
from agent_framework.scene_detector import _TOOLS
from agent_framework.scene_history import VALAIS_PANEL_SHA256, _domain_id, history_for, measurement_reference
from scripts import scene_reference_audit, scene_valais
from scripts.build_fingerprints import _COLUMNS, update_database
from scripts.scene_reference_release import deploy, extend_manifest, staged_directory
from scripts.scene_valais import (BASE, BASE_INVENTORY, BACKENDS, HASH, LABELS, LEDGER, check, detector_spec,
                                  digest, mask_counts, prior_records, unpack, zip_groups)


def manifest(root=BASE):
    return json.loads((root / "manifest.template.json").read_bytes())


def extra():
    return {"id": "f" * 24, "domain": "valaiscd", "rgb_sha256": ["a" * 64, "b" * 64]}


def backend(name):
    spec = detector_spec(name)
    return dict(tool=_TOOLS[name], checkpoint_sha256=spec["sha256"], domain=spec["dataset"])


class VersionedFeatures(unittest.TestCase):
    def test_legacy_is_usable_and_unchanged(self):
        check(BASE / "manifest.template.json", BASE_TEMPLATE)
        check(BASE / "inventory.csv", BASE_INVENTORY)
        self.assertEqual(library_domains(manifest()), DOMAINS)
        for family in ("stats", "dino"):
            for matrix in read_matrices(BASE, manifest(), family).values():
                self.assertEqual(len(matrix), 80)
        self.assertEqual(len(prior_records()), 24)

    def test_version_count_order_parent_and_duplicate_guard(self):
        config = extend_manifest(manifest(), [extra()])
        self.assertEqual(library_domains(config), DOMAINS | {"valaiscd"})
        for k, value in (("format", True), ("format", 3), ("increment_sha256", "0" * 64),
                         ("parent_manifest_sha256", "0" * 64), ("domain_counts", {"valaiscd": 81}),
                         ("domain_counts", {**config["domain_counts"], "valaiscd": True})):
            with self.subTest(k=k), self.assertRaises(ValueError):
                library_domains({**config, k: value})
        bad = deepcopy(config)
        bad["references"][0], bad["references"][1] = bad["references"][1], bad["references"][0]
        with self.assertRaises(ValueError):
            library_domains(bad)
        prior = config["references"][0]
        for change in (dict(id=prior["id"]), dict(id="not-public"), dict(domain="invented"),
                       dict(rgb_sha256=prior["rgb_sha256"][::-1]), dict(rgb_sha256=["a" * 64] * 2),
                       dict(rgb_sha256=["x" * 64, "a" * 64])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                extend_manifest(manifest(), [{**extra(), **change}])

    def test_npz_digest_shape_finite_and_normalization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for family in ("stats", "dino"):
                data = read_matrices(BASE, manifest(), family)
                key = next(iter(data))
                matrix = data[key]
                name = f"{family}.npz"
                modified = matrix.copy()
                modified[0, 0] += 0.25
                for broken in [matrix[1:], matrix.astype("float32"), matrix * np.nan, modified]:
                    np.savez_compressed(root / name, **{**data, key: broken})
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        read_matrices(root, manifest(), family)
                    config = manifest()
                    config["files"][name] = digest(root / name)
                    with self.assertRaises(ValueError):
                        read_matrices(root, config, family)

    def test_dynamic_complete_sorted_rankings(self):
        domains = DOMAINS | {"valaiscd"}
        rows = [dict(dataset=d, distance=i) for i, d in enumerate(sorted(domains))]
        self.assertEqual(_ranking(rows), [])
        self.assertEqual([r["dataset"] for r in _ranking(rows[::-1], domains)],
                         [_domain_id(d) for d in sorted(domains)])
        for bad in [rows[:-1], rows[:-1] + [rows[0]], rows + [rows[0]],
                    rows[:-1] + [dict(rows[-1], distance=float("nan"))]]:
            self.assertEqual(_ranking(bad, domains), [])
        self.assertEqual(_domain_id("Valais_CD"), "valaiscd")

    def test_staging_never_clobbers_an_existing_library(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "release"
            with self.assertRaises(RuntimeError), staged_directory(dest) as scratch:
                (scratch / "partial").touch()
                raise RuntimeError("broken source")
            self.assertFalse(dest.exists())
            with staged_directory(dest) as scratch:
                (scratch / "complete").touch()
            with self.assertRaises(FileExistsError), staged_directory(dest):
                pass
            self.assertTrue((dest / "complete").is_file())


class InputTests(unittest.TestCase):
    def test_confusion_counts_mask_ignore_and_invalid_detector(self):
        labels = np.array([[0, 1, 255], [1, 0, 255]], dtype=np.uint8)
        mask = np.array([[0, 1, 0], [0, 1, 1]], dtype=np.uint8)
        self.assertEqual(mask_counts(mask, labels), {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        for invalid in [mask[:, :2], mask * 2]:
            with self.assertRaises(ValueError):
                mask_counts(invalid, labels)

    def test_exact_native_inputs_and_change_labels_only(self):
        def image(mode, value, size=(256, 256), fmt="TIFF"):
            blob = BytesIO()
            Image.new(mode, size, value).save(blob, format=fmt)
            return blob.getvalue()

        self.assertEqual(unpack(image("RGB", "red")).shape, (256, 256, 3))
        for value in LABELS.values():
            self.assertEqual(int(unpack(image("L", value), True)[0, 0]), value)
        for img, label in [(image("L", 2), True), (image("RGB", "blue"), True),
                           (image("RGB", "red", (512, 256)), False),
                           (image("RGB", "red", fmt="PNG"), False)]:
            with self.assertRaises(ValueError):
                unpack(img, label)

    def test_no_test_or_incomplete_members_in_prepare(self):
        for filenames in [["test/2017/1.tif"], ["val/2017/1.tif"] * 2, ["val/labels/1.tif"]]:
            archive = SimpleNamespace(infolist=lambda: [SimpleNamespace(filename=f, file_size=2)
                                                        for f in filenames])
            with self.assertRaises(ValueError):
                zip_groups(archive)
        with self.assertRaises(ValueError):
            detector_spec("unapproved")

    def test_old_test_epochs_and_reference_pixels_are_excluded_before_ranking(self):
        def tiff(value, label=False):
            data = BytesIO()
            Image.new("L" if label else "RGB", (256, 256), value).save(data, format="TIFF")
            return data.getvalue()

        with TemporaryDirectory() as temp:
            work = Path(temp)
            archive, prior = work / "test.zip", work / "old.json"
            # One historical sample reappears with a different second epoch.
            # Other probes cover a shared reference epoch, missing support and a clean pair.
            entries = [(1, 2, 0)] * 128 + [(1, 3, 1), (4, 5, 1), (6, 7, 255), (8, 9, 1)]
            old = []
            with ZipFile(archive, "w", compression=8) as z:
                for i, values in enumerate(entries, 1):
                    crc = {}
                    for (band, tag), value in zip(scene_valais.FIELDS.items(), values, strict=True):
                        member = f"test/{band}/{i}.tif"
                        z.writestr(member, tiff(value, band == "labels"))
                        crc[tag] = f"{z.getinfo(member).CRC:08x}"
                    if i <= 128:
                        old.append(dict(id=f"test-{i}", zip_crc32=crc, role="evaluation"))
            prior.write_text(json.dumps({"samples": old}), encoding="utf-8")
            release = (archive.stat().st_size, digest(archive), "evaluation", "Martigny")
            reference = sha256(unpack(tiff(5)).tobytes()).hexdigest()
            audit = {}
            with patch.dict(scene_valais.TRIPLES, test=len(entries)), \
                    patch.dict(scene_reference_audit.RELEASE, test=release), \
                    patch.object(scene_reference_audit, "PREVIOUS", prior), \
                    patch.object(scene_reference_audit, "PREVIOUS_SHA", digest(prior)), \
                    patch.object(scene_reference_audit, "overlap_guard", return_value=(set(), {reference})):
                kept = list(scene_reference_audit.test_pairs(archive, work, audit))
            self.assertEqual(len(kept), 1)
            self.assertTrue(np.array_equal(kept[0][1], unpack(tiff(8))))
            self.assertEqual(audit["excluded"], dict(historical_test=128, duplicate_epoch=1,
                                                     reference_epoch=1, no_valid_label=1))


class ValidationHistory(unittest.TestCase):
    def setUp(self):
        self.deployed = backend("mci")
        self.row = dict(evaluation_id="scene-c-v2-valaiscd-val-mci",
                        tool=self.deployed["tool"], training_domain=self.deployed["domain"],
                        checkpoint_sha256=self.deployed["checkpoint_sha256"], domain="valaiscd",
                        task="building_change", subset_role="advisory_validation", source_sha256=HASH,
                        cohort_sha256=VALAIS_PANEL_SHA256, window=[0, 0, 256, 256], labels=LABELS,
                        split="val", source_group="Sierre", sample_count=1681, valid_pixels=110166016,
                        tp=144705, fp=144705, fn=144705, tn=109731901, change_f1=0.5)

    def test_unbound_or_inconsistent_aggregate_does_not_surface(self):
        def project(row):
            deployed = (self.deployed["domain"], self.deployed["checkpoint_sha256"])
            return measurement_reference(row, self.deployed["tool"], deployed, {"valaiscd"})

        self.assertEqual(project(self.row)["change_f1"], 0.5)
        for field, value in (
            ("training_domain", "whu"), ("checkpoint_sha256", "1" * 64), ("domain", "whu"),
            ("tool", _TOOLS["tinycd"]), ("sample_count", True), ("sample_count", 1), ("sample_count", 0),
            ("change_f1", 0.6), ("tp", -5), ("fn", 9), ("valid_pixels", 119999),
            ("labels", {"change": 255}), ("window", [10, 10, 256, 256]), ("subset_role", "test"),
            ("source_group", "Martigny"), ("source_sha256", "c" * 64), ("split", "test"),
            ("cohort_sha256", "b" * 64), ("evaluation_id", "anything"), ("path", "private"),
        ):
            with self.subTest(field=field):
                self.assertIsNone(project({**self.row, field: value}))

    def test_deployment_and_requested_domain_still_limit_evidence(self):
        same = dict(self.deployed)
        bad = dict(same, checkpoint_sha256="f" * 64)
        rows = [self.row, self.row]
        self.assertEqual(history_for({"mci": bad}, ["valaiscd"], measurements=rows), {})
        self.assertEqual(history_for({"mci": same}, ["whu"], measurements=rows)["mci"]["references"], [])
        info = history_for({"mci": same}, ["Valais-CD"], measurements=rows)["mci"]
        self.assertEqual(len(info["references"]), 1)
        self.assertEqual(info["references"][0]["evaluation_id"], self.row["evaluation_id"])
        self.assertEqual(len(info["historical_benchmarks"]), 2)

    def test_verified_file_uses_only_pinned_aggregate_and_never_runs_encoder(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "features").mkdir()
            config = extend_manifest(manifest(), [extra()])
            config["measurements"] = [self.row]
            path = root / "features/manifest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            advice = ModelAdvice(dict(root=str(root), python=str(root / "python"),
                                      feature_manifest_sha256=digest(path)))
            request = dict(before_sha256="a" * 64, after_sha256="b" * 64)
            job = {"mci": self.deployed}
            with patch("agent_framework.scene_advice.lookup_fingerprints",
                       return_value=[dict(dataset="ValaisCD", verified_files=True)]), \
                    patch.object(advice, "_similarity", side_effect=AssertionError):
                result = public_advice(advice.describe(request, None, None, job), job)
                self.assertEqual(result["fingerprint"], "verified_files")
                self.assertEqual(result["history"]["mci"]["references"][0]["change_f1"], 0.5)
                for key in ("checkpoint_sha256", "cohort_sha256", "source_sha256", str(root)):
                    self.assertNotIn(key, json.dumps(result))
                path.write_bytes(path.read_bytes() + b" ")
                changed = advice.describe(request, None, None, job)
                self.assertEqual(changed["history"]["mci"]["references"], [])
                self.assertEqual(len(changed["history"]["mci"]["historical_benchmarks"]), 2)


class PublishedRelease(unittest.TestCase):
    root = BASE / "v2"

    def test_deploy_rejects_wrong_template_or_weights_before_publishing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            template = self.root / "manifest.template.json"
            target = root / "live"
            (root / "model.safetensors").write_bytes(b"wrong")
            for sha in ("1" * 64, digest(template)):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    deploy(template, sha, target, Path(__file__), root)
                self.assertFalse(target.exists())

    def test_all_pins_and_both_numeric_prefixes(self):
        check(self.root / "manifest.template.json", "e17adbdc9dd3c0b1245f7bba4f401d75b34b4fefdd72ba914e38d6c52362a023")
        cfg = manifest(self.root)
        self.assertEqual(library_domains(cfg), DOMAINS | {"valaiscd"})
        self.assertEqual(set(cfg["domain_counts"].values()), {10})
        self.assertEqual(cfg["references"][:80], manifest()["references"])
        self.assertEqual(cfg["inventory"]["base_sha256"], BASE_INVENTORY)
        check(self.root / "inventory.delta.csv", cfg["inventory"]["delta_sha256"])
        for family in ("stats", "dino"):
            updated = read_matrices(self.root, cfg, family)
            for key, legacy in read_matrices(BASE, manifest(), family).items():
                self.assertEqual(updated[key].shape[0], 90)
                self.assertEqual(updated[key][:80].tobytes(), legacy.tobytes())
        for key in ("stats_python", "weights", "model_config"):
            self.assertNotIn(key, cfg)

    def test_reimport_reverse_lookup_and_delta_provenance(self):
        delta = self.root / "inventory.delta.csv"
        with delta.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            self.assertEqual(next(reader), list(_COLUMNS))
            rows = list(reader)
        self.assertEqual(len(rows), 1715)
        self.assertEqual({tuple(r[2:]) for r in rows}, {("ValaisCD", LEDGER, "是")})
        pairs = {tuple(r[:2]) for r in rows}
        self.assertEqual(len({h for pair in pairs for h in pair}), 2 * len(rows))
        self.assertTrue({r["id"] for r in manifest(self.root)["references"][80:]}
                        <= {row_digest(pair)[:24] for pair in pairs})
        with TemporaryDirectory() as temp:
            db = Path(temp) / "fingerprints.sqlite"
            update_database(BASE / "inventory.csv", db)
            for _ in range(2):
                update_database(delta, db)
                with sqlite3.connect(db) as conn:
                    self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                    self.assertEqual(conn.execute("SELECT COUNT(*), SUM(verified_files) FROM fingerprints")
                                     .fetchone(), (393 + len(rows),) * 2)
                    count = conn.execute("""SELECT COUNT(*) FROM fingerprints a JOIN fingerprints b
                        ON a.before_sha256=b.after_sha256 AND a.after_sha256=b.before_sha256""").fetchone()
                    self.assertEqual(count, (0,))
                conn.close()
            self.assertEqual(lookup_fingerprints(db, *rows[0][:2]), [{"dataset": "ValaisCD", "verified_files": True}])
            self.assertEqual(lookup_fingerprints(db, *rows[0][:2][::-1]), [])

    def test_exact_backends_share_one_measured_cohort(self):
        rows = manifest(self.root)["measurements"]
        self.assertEqual(len(rows), len(BACKENDS))
        self.assertEqual(len({r["cohort_sha256"] for r in rows}), 1)
        self.assertEqual(len({(r["tp"] + r["fn"], r["valid_pixels"]) for r in rows}), 1)
        self.assertEqual({r["sample_count"] for r in rows}, {1681})
        deployed = {name: backend(name) for name in BACKENDS}
        history = history_for(deployed, ["valaiscd"], measurements=rows)
        for name in BACKENDS:
            current = [r for r in history[name]["references"]
                       if r["evaluation_id"].startswith("scene-c-v2-")]
            self.assertEqual([r["evaluation_id"] for r in current], ["scene-c-v2-valaiscd-val-" + name])
            source = next(r for r in rows if r["tool"] == _TOOLS[name])
            self.assertEqual(current[0]["change_f1"], 2 * source["tp"] /
                             (2 * source["tp"] + source["fp"] + source["fn"]))
        self.assertEqual(set(history_for({"tinycd": deployed["tinycd"]}, ["valaiscd"],
                                         measurements=rows)), {"tinycd"})


if __name__ == "__main__":
    unittest.main()
