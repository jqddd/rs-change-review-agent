"""Unit and guard-rail checks for the optional Scene C estimate policy."""

import unittest

from agent_framework.m3_policy import grade_geometry, measurement_advice


def weak(votes):
    return dict(
        status="unknown",
        phase=dict(
            status="unknown",
            implementation="scene_m3_structure_3",
            proposal={},
            global_phase={"response": 0},
            tiles=[],
        ),
        rigid=dict(
            status="unknown",
            reason="insufficient_reciprocal_landmarks",
            implementation="scene_m3_structure_3",
            anchors=[dict(x=32 + 80 * i, y=60, dx=u, dy=v) for i, (u, v) in enumerate(votes)],
        ),
    )


def route(initial, **changes):
    defaults = dict(
        verified=False,
        repaired=False,
        repair_reason=None,
        estimate_allowed=True,
        source_verified=True,
        grid_comparable=True,
        full_support=True,
        quality_usable=True,
    )
    return grade_geometry(initial, **{**defaults, **changes})


class GradeTests(unittest.TestCase):
    def test_permissions_and_usable_support_are_mandatory(self):
        row = weak([(2, 0), (2.1, 0)])
        self.assertEqual(route(row)["action"], "estimate")
        for flag in (
            "estimate_allowed",
            "source_verified",
            "grid_comparable",
            "full_support",
            "quality_usable",
        ):
            for invalid in (False, 1, "true", None):
                self.assertNotEqual(route(row, **{flag: invalid})["action"], "estimate")
        advice = measurement_advice(row, verified=False, repaired=False, repair_reason=None)
        self.assertEqual(advice["action"], "request_permission")

    def test_weak_repeated_disagreeing_or_large_signals(self):
        for votes in ([], [(0, 0)], [(2, 0), (-2, 0)], [(2, 0), (3.01, 0)], [(0, 0), (1.51, 0)]):
            self.assertNotEqual(route(weak(votes))["action"], "estimate")
        row = weak([(2, 0), (2, 0)])
        row["rigid"]["anchors"][1]["x"] = 32
        self.assertNotEqual(route(row)["action"], "estimate")
        self.assertEqual(route(weak([(3, 0), (1.5, 0)]))["action"], "estimate")
        row["rigid"]["reason"] = "ambiguous_periodic_pattern"
        self.assertEqual(route(row)["level"], "unresolved")

    def test_failed_or_missing_repair_does_not_enable_estimate(self):
        row = weak([(1, 0), (1, 0)])
        row["status"] = "misaligned"
        row["phase"]["proposal"]["eligible"] = True
        self.assertEqual(route(row)["action"], "request_repair")
        self.assertEqual(
            route(row, repair_reason="missing_real_border_pixels")["action"], "request_border"
        )
        self.assertEqual(
            route(row, repair_reason="registration_recheck_failed")["action"], "review_region"
        )
        self.assertEqual(
            route(row, verified=True, repaired=True, repair_reason="verified_after_translation")[
                "action"
            ],
            "detect_repaired",
        )

    def test_conflict_and_mismatch_veto(self):
        row = weak([(1, 0), (1, 0)])
        row["status"] = "refused"
        row["phase"]["tiles"] = [dict(x=224, y=32, response=0.7, dx=4, dy=-2)]
        self.assertEqual(route(row)["target_local_boxes"], [[192, 0, 64, 64]])
        self.assertEqual(route(row)["action"], "review_region")
        self.assertEqual(route(dict(status="mismatch"))["action"], "stop")
        self.assertEqual(route(dict(status="aligned"), verified=True)["action"], "detect")
        with self.assertRaises(ValueError):
            route(weak([]), verified=True)

    def test_no_status_or_scale_fabrication(self):
        row = weak([(0, 0), (0, 0)])
        row["rigid"]["status"] = "misaligned"
        self.assertEqual(route(row)["action"], "request_evidence")
        self.assertEqual(route(dict(status="unknown"))["action"], "request_evidence")
        with self.assertRaises(ValueError):
            route(weak([(0, 0), (float("nan"), 0)]))


class GateAuditTests(unittest.TestCase):
    def test_baseline_reverses_offset_using_real_pixels(self):
        import numpy as np
        from scripts.benchmark_m3_gate import fixed

        src = np.random.default_rng(713).integers(0, 256, (300, 300, 3), dtype=np.uint8)
        shifted = np.zeros_like(src)
        shifted[:, 6:] = src[:, :-6]
        state, crop, offset = fixed(src, shifted, 10, 10)
        self.assertEqual((state, offset), ("shift", (6, 0)))
        np.testing.assert_array_equal(src[10:266, 10:266], crop)
        state, crop, _ = fixed(src, shifted, 44, 10)
        self.assertEqual(state, "missing_border")
        self.assertIsNone(crop)

    def test_stops_count_towards_cost_and_requests_only(self):
        from scripts.summarize_m3_gate import summarize

        stop = dict(domain="d", id="1", fg=10, C_geo_ms=4)
        empty = dict(domain="d", id="2", fg=0, C_geo_ms=3, C_model_ms=2, C_tp=0, C_fp=0, C_fn=0)
        summary = summarize([stop, empty], "C")
        self.assertEqual(summary["completion"], 0.5)
        self.assertEqual(summary["ms_per_request"], 4.5)
        self.assertEqual(summary["positive_requested"], 1)
        self.assertEqual(summary["positive"], 0)
        self.assertIsNone(summary["f1"])
        self.assertIsNone(summary["iou"])


class GridTests(unittest.TestCase):
    @staticmethod
    def row(x, y, dx, scale=0):
        return dict(
            x=x, y=y, dx=dx, dy=0.0, scale=scale, psr=5.0, ncc=0.39, roundtrip=0.1, prominence=0.1
        )

    def example(self, votes=()):
        initial = weak(votes)
        grid = dict(
            method="reciprocal_grid_v2",
            periodic=False,
            local_motion=[],
            matches=[self.row(48, 48, 1), self.row(128, 48, 2)],
        )
        initial["rigid"]["estimate_grid"] = grid
        return initial, grid

    def test_separated_support_needs_explicit_policy_and_permission(self):
        initial, grid = self.example()
        self.assertNotEqual(route(initial)["action"], "estimate")
        self.assertEqual(route(initial, policy="graded_v2")["action"], "estimate")
        self.assertEqual(
            route(initial, policy="graded_v2", estimate_allowed=False)["action"], "request_permission"
        )
        for flag in ("source_verified", "grid_comparable", "full_support", "quality_usable"):
            self.assertEqual(route(initial, policy="graded_v2", **{flag: False})["action"], "stop")
        for bad in [
            self.row(48, 48, 1, 1),
            self.row(88, 48, 1),
            self.row(128, 48, 2.001),
            self.row(128, 48, -1),
            self.row(48, 48, 1),
            self.row(128, 48, float("nan")),
        ]:
            grid["matches"][1] = bad
            self.assertNotEqual(route(initial, policy="graded_v2")["action"], "estimate")

    def test_grid_cannot_override_an_original_veto(self):
        for votes in [[(4, 0)], [(1, 0), (-2, 0)]]:
            initial, _ = self.example(votes)
            self.assertEqual(route(initial, policy="graded_v2")["action"], "review_region")
        initial, _ = self.example()
        for state in ("refused", "misaligned", "mismatch"):
            self.assertNotEqual(
                route(dict(initial, status=state), policy="graded_v2")["action"], "estimate"
            )
        initial["rigid"]["reason"] = "ambiguous_periodic_pattern"
        self.assertEqual(route(initial, policy="graded_v2")["action"], "request_evidence")
        with self.assertRaises(ValueError):
            route(initial, policy="graded_v3")

    def test_counterevidence_or_missing_receipt_stops_estimates(self):
        for votes in [[], [(1, 0), (1.25, 0)]]:
            initial, grid = self.example(votes)
            grid["matches"].extend([self.row(48, 208, 6), self.row(208, 208, 6)])
            self.assertEqual(route(initial, policy="graded_v2")["action"], "review_region")
            grid["matches"] = grid["matches"][:2]
            grid["local_motion"] = [dict(x=30, y=30, size=14)]
            self.assertEqual(route(initial, policy="graded_v2")["level"], "local_conflict")
            grid.update(local_motion=[], periodic=True)
            self.assertEqual(route(initial, policy="graded_v2")["action"], "request_evidence")
            del initial["rigid"]["estimate_grid"]
            self.assertEqual(route(initial, policy="graded_v2")["action"], "request_evidence")
        initial, grid = self.example()
        grid["matches"].extend([self.row(48, 208, 6), self.row(88, 208, 6.5)])
        self.assertEqual(route(initial, policy="graded_v2")["grid_reason"], "neighbour_disagreement")

    def test_direct_grid_measurement_is_not_a_certificate(self):
        import numpy as np
        from algorithms.registration.estimate import estimate_grid

        texture = np.random.default_rng(460).integers(0, 256, (256, 256)).astype(np.float32)
        plain = np.zeros_like(texture)
        self.assertTrue(estimate_grid(plain, plain)["periodic"])
        initial, _ = self.example()
        initial["rigid"]["estimate_grid"] = estimate_grid(texture, texture)
        self.assertEqual(route(initial, policy="graded_v2")["level"], "grid_support")
        shifted = np.zeros_like(texture)
        shifted[6:] = texture[:-6]
        initial["rigid"]["estimate_grid"] = estimate_grid(texture, shifted)
        self.assertEqual(route(initial, policy="graded_v2")["action"], "review_region")
