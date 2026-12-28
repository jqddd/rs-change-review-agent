"""After-delivery behavior, including the advisory safeguard and private-page export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import hashlib
import json
import unittest

from agent_framework.alert_inbox import ReviewItem, review_order
from agent_framework.alert_notices import advisory_plan
from agent_framework.alert_page import ReviewCase, write_review_page

RECEIPT = dict(operation="detect", requirement="standard", priority="balanced", task_id="T05",
               delivery_count=1, status="delivered", reason_code="required_artifacts_verified")
FLAG = dict(alert_action="flag_as_uncertain", original_mask_preserved=True, change_confirmed=False)


class AdvisoryTests(unittest.TestCase):
    def test_inconsistent_old_deferral_cannot_delay_notice(self):
        r = dict(RECEIPT, alert_action="verify_before_alert", original_mask_preserved=True,
                 change_confirmed=False, suppress_auto_alert=True)
        snapshot = dict(r)
        plan = advisory_plan(r, changed_pixels=8, total_pixels=65536)
        self.assertTrue(plan["candidate"])
        self.assertTrue(plan["auto_alert"])
        self.assertEqual(plan["lane"], "flag_as_uncertain")
        self.assertEqual(r, snapshot)

    def test_original_workflow_stays_in_charge(self):
        for override in (dict(status="failed"), dict(reason_code="uniform_prediction"),
                         dict(status="needs_review"), dict(operation="preview"), dict(delivery_count=2)):
            r = dict(RECEIPT, **override)
            self.assertIsNone(ReviewItem.from_receipt(r, changed_pixels=7, total_pixels=65536))
            self.assertFalse(advisory_plan(r, changed_pixels=7, total_pixels=65536)["auto_alert"])

    def test_all_alerts_survive(self):
        for task in ("T02", "T03", "T04", "T05", "T06"):
            for priority in ("balanced", "recall", "speed", "precision"):
                for n in (1, 64, 2048, 65535):
                    r = dict(RECEIPT, **FLAG)
                    r.update(task_id=task, priority=priority)
                    plan = advisory_plan(r, changed_pixels=n, total_pixels=65536)
                    self.assertTrue(plan["auto_alert"])
                    item = ReviewItem.from_receipt(r, changed_pixels=n, total_pixels=65536)
                    self.assertEqual(item.uncertain, task in ("T02", "T05"))

    def test_empty_and_uniform_masks_keep_original_state(self):
        for n in (0, -1, True, 1.0, 65536, 70000):
            self.assertIsNone(ReviewItem.from_receipt(RECEIPT, changed_pixels=n, total_pixels=65536))
            with self.assertRaises(ValueError):
                ReviewItem(False, n, 65536)

    def test_stable_ranking_without_truncation(self):
        terms = [ReviewItem(False, 1, 100), ReviewItem(True, 5, 100),
                 ReviewItem(True, 2, 200), ReviewItem(True, 20, 400),
                 ReviewItem(False, 1, 200)]
        before = tuple(terms)
        self.assertEqual(review_order(iter(terms)), [2, 1, 3, 4, 0])
        self.assertEqual(tuple(terms), before)
        self.assertEqual(review_order(()), [])
        with self.assertRaises(TypeError):
            review_order([None])


class PageTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.target = self.base / "index.html"
        self.frames = (self.base / "before #1.png", self.base / "after 2.png", self.base / "mask.png")
        # Minimal test arrays. No training samples are required.
        for x in self.frames[:2]:
            Image.new("RGB", (16, 16)).save(x)
        mask = Image.new("L", (16, 16))
        mask.putpixel((2, 5), 1)
        mask.save(self.frames[-1])
        self.pins = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in self.frames)

    def create(self, run="r_1", uncertain=True):
        return ReviewCase(ReviewItem(uncertain, 1, 256), run, "T05", *self.frames, self.pins)

    def test_queue_output_has_no_absolute_paths_or_reference_marks(self):
        a, b = self.create("r1", False), self.create("r2", True)
        self.assertEqual(write_review_page(self.target, [a, b], root=self.base), {"local": 2})
        doc = self.target.read_text()
        self.assertNotIn(str(self.base), doc)
        self.assertNotIn("https://", doc)
        self.assertIn("before%20%231.png", doc)
        parts = doc.split('id="rows">', 1)[1].split("</script>", 1)[0]
        rows = json.loads(parts)["local"]
        self.assertEqual([r["run"] for r in rows], ["r2", "r1"])
        self.assertTrue(all("check" not in r for r in rows))
        self.assertEqual(rows[0]["extent"], [2, 5, 3, 6, 16])
        js = doc.split('<script id="review-code">', 1)[1].split("</script>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", doc)
        self.assertIn("connect-src 'none'", doc)
        self.assertNotEqual(rows[0]["key"], rows[1]["key"])

    def test_changed_result_does_not_overwrite_a_good_inbox(self):
        write_review_page(self.target, [self.create()], root=self.base)
        original = self.target.read_bytes()
        self.frames[-1].write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            write_review_page(self.target, [self.create()], root=self.base)
        self.assertEqual(original, self.target.read_bytes())

    def test_refuse_mixed_labels_duplicate_runs_and_markup(self):
        v = self.create()
        for records, opts in [([v], {"public_scores": {}}), ([v, v], {}),
                              ([self.create("</script>")], {}),
                              ([v], {"public_groups": {"old": [], "extra": []}})]:
            with self.assertRaises(TypeError if opts else ValueError):
                write_review_page(self.target, records, root=self.base, **opts)
        with self.assertRaises(ValueError):
            write_review_page(self.base.parent / "outside.html", [v], root=self.base)

    def test_host_must_verify_the_original_count(self):
        case = ReviewCase(ReviewItem(False, 2, 256), "t", "T02", *self.frames, self.pins)
        with self.assertRaises(ValueError):
            write_review_page(self.target, [case], root=self.base)
