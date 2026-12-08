"""CPU regression tests for task semantics and resumable provenance, no models."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.core import (aggregate, assert_identity, counts, digest_json, label_masks,
                             load_chunks, metrics, read_json, save_chunk, score_prediction,
                             size_group, summarize, validate_prediction, write_json)
from evaluation.prepare import perturb_b


class EvaluationTests(unittest.TestCase):
    def temporary_directory(self):
        # Windows managed shells may redirect %TEMP% to a nonwritable sandbox.
        return tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)

    def fixture(self, index=0, group="building_positive"):
        labels = np.zeros((256, 256), np.uint8)
        labels[0, 0] = 255
        labels[0, 1] = 128
        pred = np.zeros((256, 256), np.uint8)
        pred[0, :2] = 1
        info = dict(index=index, name=f"sample_{index}.png", group=group, building_pixels=1,
                    road_pixels=1, building_size_group=size_group(1))
        return info, pred, labels

    def test_road_is_negative_for_building_task(self):
        info, pred, labels = self.fixture()
        row = score_prediction(pred, labels, info, .1)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 1, 0))
        self.assertEqual(row["road_fp_pixels"], 1)
        self.assertEqual(row["any_tp"], 2)
        self.assertEqual(row["any_fp"], 0)

    def test_empty_ground_truth_has_undefined_iou_without_predictions(self):
        empty = np.zeros((256, 256), bool)
        result = metrics(counts(empty, empty))
        self.assertIsNone(result["iou"])
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertEqual(result["pixel_accuracy"], 1)
        prediction = empty.copy()
        prediction[0, 0] = True
        self.assertEqual(metrics(counts(prediction, empty))["iou"], 0)

    def test_global_aggregation_is_not_mean_per_image_iou(self):
        rows = [dict(tp=1, fp=0, fn=0, tn=9), dict(tp=0, fp=0, fn=9, tn=1)]
        self.assertEqual(aggregate(rows)["iou"], .1)
        self.assertNotEqual(aggregate(rows)["iou"], .5)

    def test_probability_nan_nonbinary_and_wrong_shapes_rejected(self):
        for value in (.1, 255, -1, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_prediction(np.full((256, 256), value))
        with self.assertRaises(ValueError):
            validate_prediction(np.zeros((1, 256, 256)))
        self.assertEqual(validate_prediction(np.zeros((256, 256), np.uint8)).dtype, bool)

    def test_label_values_and_broadcast_rejected(self):
        with self.assertRaises(ValueError):
            label_masks(np.ones((256, 256), np.uint8))
        with self.assertRaises(ValueError):
            counts(np.zeros((256, 1)), np.zeros((256, 256)))

    def test_label_metadata_mismatch_rejected(self):
        info, pred, labels = self.fixture()
        info["building_pixels"] = 2
        with self.assertRaises(ValueError):
            score_prediction(pred, labels, info, .1)

    def test_resume_identity_rejects_protocol_source_and_weights_changes(self):
        identity = dict(protocol="a", source={"inference.py": "b"}, weights=["c"])
        assert_identity(identity, dict(identity))
        for key in identity:
            modified = dict(identity, **{key: "changed"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity mismatch"):
                assert_identity(identity, modified)

    def test_chunk_roundtrip_and_identity_guard(self):
        info, pred, labels = self.fixture()
        row = score_prediction(pred, labels, info, .1)
        with self.temporary_directory() as temp:
            save_chunk(temp, "identity1", [row], [pred])
            rows, masks = load_chunks(temp, "identity1", [info])
            self.assertEqual(rows, [row])
            np.testing.assert_array_equal(masks[0], pred)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_chunks(temp, "identity2", [info])
            changed_info = dict(info, name="wrong.png")
            with self.assertRaisesRegex(ValueError, "row/list mismatch"):
                load_chunks(temp, "identity1", [changed_info])

    def test_corrupt_npz_rejected(self):
        info, pred, labels = self.fixture()
        with self.temporary_directory() as temp:
            save_chunk(temp, "id", [score_prediction(pred, labels, info, .1)], [pred])
            path = next(Path(temp).glob("*.npz"))
            with path.open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                load_chunks(temp, "id", [info])

    def test_corrupt_chunk_metadata_rejected(self):
        info, pred, labels = self.fixture()
        with self.temporary_directory() as temp:
            save_chunk(temp, "id", [score_prediction(pred, labels, info, .1)], [pred])
            path = next(Path(temp).glob("*.json"))
            meta = read_json(path)
            meta["rows"][0]["tp"] += 1
            write_json(path, meta)
            with self.assertRaisesRegex(ValueError, "metadata SHA256 mismatch"):
                load_chunks(temp, "id", [info])

    def test_gap_rejected_and_orphan_uncommitted_array_ignored(self):
        info, pred, labels = self.fixture(index=1)
        row = score_prediction(pred, labels, info, .1)
        with self.temporary_directory() as temp:
            (Path(temp) / "chunk_000000_000001.npz").write_bytes(b"orphan")
            self.assertEqual(load_chunks(temp, "id", [info]), ([], []))
            save_chunk(temp, "id", [row], [pred])
            with self.assertRaisesRegex(ValueError, "Noncontiguous"):
                load_chunks(temp, "id", [dict(info, index=0), info])

    def test_negative_diagnostics_do_not_inflate_empty_image_iou(self):
        rows = []
        for index, predicted in enumerate((0, 1)):
            info = dict(index=index, name=f"negative{index}.png", group="road_only" if index else "no_annotated_change",
                        building_pixels=0, road_pixels=1 if index else 0, building_size_group="none")
            labels = np.zeros((256, 256), np.uint8)
            pred = np.zeros_like(labels)
            if index:
                labels[0, 0] = 128
                pred[0, 0] = predicted
            rows.append(score_prediction(pred, labels, info, .1))
        summary = summarize(rows)
        self.assertEqual(summary["iou"], 0)
        self.assertEqual(summary["no_building"]["fraction_images_with_any_prediction"], .5)
        self.assertEqual(summary["no_building"]["mean_false_positive_pixels"], .5)
        self.assertEqual(summary["road_false_positive_pixel_rate"], 1)

    def test_stress_shift_and_noise_are_fixed_and_do_not_mutate_input(self):
        source = np.zeros((256, 256, 3), np.uint8)
        source[20, 30] = 255
        original = source.copy()
        shifted = perturb_b(source, "shift_4_4", "x.png")
        np.testing.assert_array_equal(shifted[24, 34], [255, 255, 255])
        np.testing.assert_array_equal(shifted[20, 30], [0, 0, 0])
        first = perturb_b(source, "noise_10", "x.png")
        np.testing.assert_array_equal(first, perturb_b(source, "noise_10", "x.png"))
        self.assertFalse(np.array_equal(first, perturb_b(source, "noise_10", "y.png")))
        np.testing.assert_array_equal(source, original)


if __name__ == "__main__":
    unittest.main()
