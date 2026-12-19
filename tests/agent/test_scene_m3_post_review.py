"""Offline tests. No downloaded weights, input archive, API keys, or remote reviewer."""
import json
from dataclasses import replace
from functools import partial
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from agent_framework.m3_agent import goal
from agent_framework.m3_dispatch import Conditions
from agent_framework.m3_policy import GRID_POLICY
from agent_framework.m3_post_review import decide, payload, QUESTION
from agent_framework.m3_private_trial import trial
from algorithms.registration.m3_post_evidence import _on_background, _components, post_evidence
from algorithms.registration.m3_post_match import outside_fit
from algorithms.registration.m3_post_followup import ReviewLayers, review_layers, full_grid_candidate
from algorithms.registration.m3_post_support import support_map
from algorithms.registration.m3_screen import _structure
from scripts.m3_eval.llm_admission_prepare import measurement


def rgb():
    return np.random.default_rng(136).integers(0, 255, (256, 256, 3), dtype=np.uint8)


def mask():
    v = np.zeros((256, 256), dtype=np.uint8)
    v[50:110, 62:90] = 1
    return v


def answer(action):
    return json.dumps(dict(action=action, reason="insufficient", confidence=72))


class CandidateEvidenceTests(TestCase):
    def test_undefined_when_both_empty(self):
        blank = mask()*0
        self.assertIsNone(_components(blank, blank)["flip_iou"])
        self.assertEqual(_components(mask(), blank)["flip_iou"], 0)
        self.assertEqual(_components(mask(), mask())["flip_iou"], 1)

    def test_no_invented_measurement_for_opaque_or_flat_background(self):
        a = rgb()
        self.assertIsNone(_on_background(a, a, mask()*0)["ncc"])
        flat = np.zeros_like(a)
        self.assertIsNone(_on_background(flat, flat, 1-mask())["dx"])

    def test_masked_normalized_correlation_matches_direct_calculation(self):
        a = rgb()
        b = np.roll(a, (-5, 6), axis=(0, 1))
        bg = (1-mask()).copy()
        bg[40:160, 145:184] = 0
        b[bg == 0] = 0
        result = _on_background(a, b, bg)
        self.assertEqual([result["dx"], result["dy"]], [6, -5])
        for u, v, key in ((0, 0, "zero_ncc"), (6, -5, "ncc")):
            area = np.s_[12:244, 12:244]
            dest = np.s_[12+v:244+v, 12+u:244+u]
            ok = (bg[area] & bg[dest]).astype(bool)
            ref = np.corrcoef(_structure(a)[area][ok], _structure(b)[dest][ok])[0, 1]
            self.assertAlmostEqual(result[key], ref, delta=1.5e-5)

    def test_source_or_destination_on_foreground_ignored(self):
        a, m = rgb(), mask()
        x = np.array([[75, 60, 180, 150], [40, 40, 85, 80], [30, 40, 40, 40],
                      [58, 78, 200, 100], [170, 170, 170, 170]], dtype=np.float32)
        other = m.copy()
        other[165:175, 165:175] = 1
        res = outside_fit(a, a, m, other, lambda *_: x)
        self.assertEqual(res["background"]["pairs"], 1)
        self.assertFalse(res["background"]["valid"])
        with self.assertRaises(ValueError):
            outside_fit(a, a, m, other, lambda *_: x*10)

    def test_invalid_masks_before_local_extraction(self):
        a, m = rgb(), mask()
        for bad in (m*255, m.astype(float), m[1:], m[..., None]):
            with self.assertRaises(ValueError):
                post_evidence(a, a, m, bad)

    def test_disjoint_overlap_and_uncertainty(self):
        a, m = rgb(), mask()
        f = np.roll(m, 7, axis=1)
        post, locations = post_evidence(a, a, m, f)
        result = review_layers(a, a, m, f, post, locations)
        self.assertTrue(np.array_equal(result.disagreement, m^f))
        self.assertFalse(np.any((result.motion | result.disagreement) & result.overlap))
        self.assertEqual(result.priority_boxes, [])
        post["mask"]["pixels"] += 1
        with self.assertRaises(ValueError):
            review_layers(a, a, m, f, post, locations)

    def test_translation_never_pads_outside_parent(self):
        a = rgb()
        self.assertIsNone(full_grid_candidate(a, a, 0, 0, (0, -.02)))
        self.assertIsNone(full_grid_candidate(a, a, 0, 0, (1, 0)))
        parent = np.random.default_rng(11).integers(0, 255, (272, 272, 3), dtype=np.uint8)
        b = parent[8:264, 8:264].copy()
        self.assertTrue(np.array_equal(full_grid_candidate(b, parent, 8, 8, (-3, 2)),
                                       parent[10:266, 5:261]))
        self.assertIsNone(full_grid_candidate(b, parent, 8, 8, (9, 0)))
        with self.assertRaises(ValueError):
            full_grid_candidate(b, parent, 7, 8, (-3, 2))
        with self.assertRaises(ValueError):
            full_grid_candidate(a, a, 0, 0, (float("nan"), 0))


class ReviewerContractTests(TestCase):
    def setUp(self):
        a, m = rgb(), mask()
        self.geom = measurement(a, a)
        self.post, _ = post_evidence(a, a, m, m)

    def test_numeric_input_only(self):
        p = payload(self.geom, self.post)
        j = json.loads(p["messages"][1]["content"])
        self.assertEqual(set(j), {"request", "measurements", "post"})
        self.assertEqual(j["request"], QUESTION)
        for k in ("label", "path", "dataset", "case", "user_name", "actual_f1"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                payload(dict(self.geom, **{k: "sample.png"}), self.post)
        for value in ("sample.png", True, [], float("inf"), float("nan")):
            self.geom["phase"]["dx"] = value
            with self.assertRaises(ValueError):
                payload(self.geom, self.post)

    def test_checks_counts_and_motion_binding(self):
        for key, value in (("intersection", 0), ("union", 65537), ("flip_iou", .8)):
            changed = dict(self.post, mask=dict(self.post["mask"], **{key: value}))
            with self.assertRaises(ValueError):
                payload(self.geom, changed)
        self.post["flow"]["votes"] = 12
        with self.assertRaises(ValueError):
            payload(self.geom, self.post)

    def test_closed_response_actions(self):
        self.assertEqual(decide(answer("review"))["action"], "review")
        for bad in (answer("release"), answer("review").replace("72","true"),
                    answer("keep").replace("72","101"), answer("keep").replace("72","NaN"),
                    '{"action":"keep","action":"review","reason":"insufficient","confidence":65}',
                    '{"action":"keep","override":true,"reason":"insufficient","confidence":33}'):
            with self.assertRaises(ValueError):
                decide(bad)


class SupportLayerTests(TestCase):
    def setUp(self):
        self.img = rgb()
        self.blank = np.zeros((256,256), np.uint8)
        self.m = mask()
        self.post, self.locs = post_evidence(self.img, self.img, self.m, self.m)
        self.layers = ReviewLayers(self.blank.copy(), self.blank.copy(), self.m.copy(), [])

    def report(self, points):
        return support_map(self.img, self.img, self.m, self.m,
                           self.post, self.locs, points, layers=self.layers)

    @staticmethod
    def points(x=140, y=150, dx=0, dy=0):
        return np.asarray([(x+i, y+j, x+i+dx, y+j+dy)
                           for i in (-8,0,8) for j in (-8,0,8)], np.float32)

    def test_missing_evidence_is_not_near(self):
        result = self.report(self.points()[:0])
        self.assertEqual(int(result.unobserved.sum()),65536)
        self.assertEqual(result.summarize(self.m)["candidate_unobserved"],int(self.m.sum()))
        self.assertFalse(result.new_motion.any())

    def test_consensus_requires_independent_points(self):
        repeated = np.repeat(self.points()[0:1], 25, axis=0)
        self.assertTrue(self.report(repeated).unobserved.all())
        self.assertEqual(self.report(self.points()).status[150,140],1)
        self.assertEqual(self.report(self.points(dx=8)).status[150,140],2)
        self.assertEqual(self.report(self.points(dx=3)).status[150,140],0)

    def test_proposal_cannot_support_itself(self):
        centers = self.points(76,80)
        self.assertTrue(self.report(centers).unobserved.all())
        self.assertEqual(self.report(self.points(76,80,dy=-7)).status[80,76],2)

    def test_motion_has_priority_and_three_labels_partition_grid(self):
        self.layers.motion[150,140]=1
        measured = self.report(self.points())
        self.assertEqual(measured.status[150,140],2)
        self.assertEqual(measured.new_motion[150,140],0)
        partition = measured.unobserved+measured.background_near+measured.suspected_motion
        self.assertTrue(np.all(partition==1))
        self.assertFalse(measured.flip_disagreement.any())
        self.assertEqual(int(self.layers.motion.sum()),1)

    def test_reject_out_of_grid_and_nonfinite_tracks(self):
        for p in (np.full((4,4), np.nan), np.full((4,4), -1.),np.ones((4,5))):
            with self.assertRaises(ValueError):
                self.report(p)


class FrozenReviewerTests(TestCase):
    def test_no_retry_even_on_http_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.m3_eval import post_m3_live as runner
        from scripts.m3_eval.llm_admission_protocol import hash_of
        image, m = rgb(), mask()
        g = measurement(image, image)
        evidence, _ = post_evidence(image,image,m,m)
        case = dict(seq=71, geometry=g, post=evidence, request_sha=hash_of(payload(g,evidence)))
        fake = Mock()
        fake.post.side_effect=TimeoutError("unavailable")
        with TemporaryDirectory() as td, patch.object(runner, "LEDGER", Path(td)):
            self.assertEqual(runner.request(fake, case)["status"],"transport_error")
            with self.assertRaises(FileExistsError):
                runner.request(fake,case)
            fake.post.assert_called_once()
            for i in (0,-1,181,True,1.0):
                with self.assertRaises(ValueError):
                    runner.claim(i)

    def test_invalid_evidence_stops_before_provider(self):
        from scripts.m3_eval import post_m3_live as runner
        fake = Mock()
        image, m = rgb(), mask()
        g = measurement(image, image)
        evidence, _ = post_evidence(image,image,m,m)
        with self.assertRaises(ValueError):
            runner.request(fake, dict(seq=1,geometry=g,post=evidence,request_sha="wrong"))
        fake.post.assert_not_called()


class TrialIntegrationTests(TestCase):
    def setUp(self):
        a = rgb()
        self.detector = Mock(side_effect=lambda x, y: (x[:, :, 0]>244).astype(np.uint8))
        self.reviewer = Mock(return_value=answer("keep"))
        self.conditions = Conditions(True, True, True, True, True, False)
        self.grade = dict(policy=GRID_POLICY, level="unresolved", action="request_evidence",
                          grid_reason="insufficient_grid_support")
        self.run_trial = partial(trial, before=a, after=a.copy(), conditions=self.conditions,
                                 grade=self.grade, user=goal("estimate_allowed", QUESTION),
                                 detect=self.detector, measure=measurement, reviewer=self.reviewer)

    def test_hard_restrictions_preempt_all_callbacks(self):
        for field in ("source_verified", "grid_comparable", "quality_usable", "full_support", "allow_preview"):
            self.assertEqual(self.run_trial(conditions=replace(self.conditions, **{field:False})).action,
                             "blocked")
        for reason in ("source_mismatch", "large_motion", "local_conflict", "input_blocked"):
            self.assertEqual(self.run_trial(grade=dict(self.grade,level=reason)).action, "blocked")
        for user in (goal("strict"), goal("estimate_allowed", "不要初筛"),
                     goal("estimate_allowed", "只补测一次")):
            self.assertEqual(self.run_trial(user=user).action, "blocked")
        self.detector.assert_not_called()
        self.reviewer.assert_not_called()

    def test_detection_and_flip_before_review(self):
        result = self.run_trial()
        self.assertEqual((result.action, result.next_step), ("keep", "retain_private"))
        self.assertFalse(result.public_delivery)
        self.assertEqual(result.detector_calls, 2)
        self.assertEqual(self.reviewer.call_count, 1)
        orig, flip = self.detector.call_args_list
        for direct, mirrored in zip(orig.args, flip.args):
            self.assertTrue(np.array_equal(direct[:, ::-1], mirrored))
        body = json.loads(self.reviewer.call_args.args[0]["messages"][1]["content"])
        self.assertEqual(body["post"]["mask"]["flip_iou"], 1.0)
        self.assertNotIn(result.pair_sha256, str(body))

    def test_no_release_or_warp_when_suggested(self):
        self.reviewer.return_value = answer("repair")
        self.assertEqual(self.run_trial().next_step, "manual_review")
        allowed = replace(self.conditions, allow_translation=True)
        self.assertEqual(self.run_trial(conditions=allowed).next_step, "request_correction")
        self.reviewer.return_value = answer("reject")
        self.assertEqual(self.run_trial().next_step, "verify_pair")
        self.reviewer.return_value = answer("review")
        self.assertIsNotNone(self.run_trial().layers)

    def test_explicit_optional_matcher_runs_after_review_only(self):
        def match(a,b):
            self.reviewer.assert_called_once()
            return np.empty((0,4),np.float32)
        matcher = Mock(side_effect=match)
        result = self.run_trial(local_matcher=matcher)
        self.assertEqual((result.action,result.support_status),("keep","measured"))
        self.assertTrue(result.local_support.unobserved.all())
        self.assertFalse(result.public_delivery)
        self.reviewer.return_value = answer("reject")
        refused = self.run_trial(local_matcher=matcher)
        self.assertEqual(refused.support_status,"not_run")
        self.assertIsNone(refused.local_support)
        matcher.assert_called_once()

    def test_optional_match_failure_preserves_action_but_requests_manual_review(self):
        matcher = Mock(side_effect=RuntimeError("unavailable"))
        result = self.run_trial(local_matcher=matcher)
        self.assertEqual((result.action,result.support_status),("keep","unavailable"))
        self.assertEqual(result.next_step,"manual_review")
        self.assertIsNone(result.local_support)
        self.assertFalse(result.public_delivery)

    def test_no_retry_and_no_error_data_leak(self):
        self.reviewer.side_effect = RuntimeError("sensitive diagnostics")
        result = self.run_trial()
        self.assertEqual(result.action, "failed")
        self.assertEqual(result.reviewer_calls, 1)
        self.assertNotIn("sensitive", str(result))
        self.assertFalse(result.public_delivery)
        other = Mock(return_value=mask()*255)
        result = self.run_trial(detect=other)
        self.assertEqual((result.detector_calls, result.reviewer_calls), (1,0))
        self.assertFalse(result.public_delivery)
