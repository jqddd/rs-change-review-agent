import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from PIL import Image

from agent_framework.scene_geometry import GeometryCheck, GeometryStatus, bind_file
from agent_framework.scene_overlay import render_change_overlay
from agent_framework.scene_probe import inspect_inputs
from agent_framework.scene_session import SceneSession, evaluate_scene_status


QUESTIONS = {"building": ["pixels", "regions"]}


class SceneSessionTest(IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        before, after = self.root / "a.png", self.root / "b.png"
        Image.new("RGB", (4, 4), "red").save(before)
        Image.new("RGB", (4, 4), "blue").save(after)
        checkpoint = self.root / "fixed.pth"
        checkpoint.write_bytes(b"test checkpoint")
        self.request = {
            "id": "private-id", "manifest_sha256": "a" * 64, "intent": "strict",
            "target": [0, 0, 4, 4], "declared_source": "levir",
            "before_sha256": bind_file(before).sha256, "after_sha256": bind_file(after).sha256,
        }
        self.relation = {**self.request, "source": "levir", "source_conflict": False,
                         "same_parent": True, "temporal_pair": True, "published_grid_comparable": True}
        self.request.update(before=str(before), after=str(after))
        self.backends = {"tinycd": {
            "domain": "levir", "checkpoint": str(checkpoint),
            "checkpoint_sha256": bind_file(checkpoint).sha256, "tool": "M5",
        }}
        self.select_status = GeometryStatus.VERIFIED
        self.detect_input_mode = "correct"
        self.review_mode = "correct"
        self.measure_mode = "correct"
        self.partially_verified = False
        self.foreground_pixels = 1
        self.probe_pixels = 16
        self.probe_claimed_pixels = None
        self.probe_calls_m1 = True
        self.probe_reason = None
        self.called = []
        for name, function in (
            ("scene_probe.inspect_inputs", self.inspect),
            ("scene_measurement.measure_geometry", self.geometry),
            ("scene_detector.detect_buildings", self.detect),
            ("scene_reporting.review_mask", self.review),
            ("scene_reporting.measure_mask", self.statistics),
        ):
            patcher = patch(f"agent_framework.{name}", new=function)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.attempt = 0

    def session(self, *, assist=False, registered=True):
        self.attempt += 1
        return SceneSession(self.invoke, request=self.request,
                            registration=self.relation if registered else None,
                            backends=self.backends, work=self.root / f"job-{self.attempt}",
                            attempt=self.attempt, assist_statistics=assist)

    async def invoke(self, service, tool, arguments):
        self.called.append("M1" if tool == "rs_inspect_pair_grid" else tool)
        return {"isError": False, "structuredContent": {"tool": tool}}

    async def inspect(self, invoke, *, before, after, target, work):
        if self.probe_calls_m1:
            await invoke("scene_review", "rs_inspect_pair_grid", {"before": str(before), "after": str(after)})
        await invoke("scene_review", "M2", {})
        support = work / "support.png"
        image = Image.new("L", target[2:])
        image.putdata([1] * self.probe_pixels + [0] * (16 - self.probe_pixels))
        image.save(support)
        valid = self.probe_pixels if self.probe_claimed_pixels is None else self.probe_claimed_pixels
        return {"before": before, "after": after, "support": support, "valid_pixels": valid,
                "quality": "normal", "quality_usable": self.probe_pixels == 16 and self.probe_reason is None,
                "flags": [], "reason": self.probe_reason}

    async def geometry(self, invoke, *, pair, work):
        await invoke("scene_review", "M3", {})
        receipt = work / "geometry.json"
        receipt.write_text("{}")
        verified = None
        if self.partially_verified:
            support = work / "verified.png"
            image = Image.new("L", (4, 4), 1)
            image.putpixel((0, 0), 0)
            image.save(support)
            verified = bind_file(support)
        return GeometryCheck(pair, self.select_status, bind_file(receipt), verified)

    async def detect(self, invoke, *, before, after, backend, checkpoint, checkpoint_sha256, work):
        self.assertEqual(bind_file(after).sha256, self.request["after_sha256"])
        await invoke(backend, "M5", {"before": str(before), "after": str(after)})
        mask = work / "mask.png"
        if self.detect_input_mode == "old_path":
            mask = self.root / "old.png"
        image = Image.new("L", (4, 4), 0)
        image.putdata([1] * self.foreground_pixels + [0] * (16 - self.foreground_pixels))
        image.save(mask)
        expected_before = str(0) * 64 if self.detect_input_mode == "wrong_sha" else bind_file(before).sha256
        return {"mask": mask, "mask_sha256": bind_file(mask).sha256, "backend": backend,
                "before_sha256": expected_before, "after_sha256": bind_file(after).sha256,
                "checkpoint_sha256": checkpoint_sha256}

    async def review(self, invoke, *, mask, support, scope, work):
        await invoke("scene_review", "M6", {})
        if self.review_mode == "old_scope":
            scope = replace(scope, attempt_id="0")
        receipt = {"scope": scope, "accepted": self.review_mode != "rejected", "reason": None}
        if self.review_mode == "legacy":
            return receipt
        count, pixels = (0, 0) if self.foreground_pixels == 16 else (1, self.foreground_pixels)
        if self.review_mode == "outside_foreground":
            pixels += 1
        if self.review_mode == "missing_count":
            return {**receipt, "small_region_pixels": pixels}
        return {**receipt, "reason": "small_regions_present" if count else None,
                "small_region_count": count, "small_region_pixels": pixels}

    async def statistics(self, invoke, *, mask, support, scope, work, questions):
        self.assertEqual(questions, QUESTIONS)
        await invoke("scene_review", "M7", {"questions": questions})
        report = work / "raw.json"
        report.write_text("{}")
        if self.measure_mode == "old_scope":
            scope = replace(scope, attempt_id="0")
        if self.measure_mode == "replace_mask":
            Image.new("L", (4, 4), 0).save(mask)
        return {"scope": scope,
                "changed_pixels": self.foreground_pixels if self.measure_mode != "wrong_count" else 0,
                "valid_pixels": 16,
                "region_count": int(self.foreground_pixels >= 6 or self.measure_mode == "invalid_region"),
                "report": report}

    async def through_review(self, session):
        for action in ("inspect", "geometry", "detect", "review"):
            kwargs = {"backend": "tinycd"} if action == "detect" else {}
            await session.act(action, **kwargs)

    def assert_not_published(self, session, outcome):
        result = session.result()
        self.assertEqual(result["outcome"], outcome)
        self.assertFalse(result["public_delivery"])
        self.assertIsNone(result["mask"])
        self.assertIsNone(result["changed_pixels"])

    async def test_adaptive_candidates_only_after_geometry(self):
        self.relation["adaptive_backends"] = ["tinycd", "tinycd_whu"]
        self.backends["tinycd_whu"] = dict(self.backends["tinycd"], domain="whu")
        context = {"candidates": {"tinycd_whu": {"same_domain": False, "reference": []}},
                   "features": {"before": {}, "after": {}}}
        with patch("agent_framework.scene_candidates.building_candidates", return_value=context) as select:
            session = self.session()
            await session.act("inspect")
            select.assert_not_called()
            self.assertEqual((await session.act("geometry"))["backends"], ["tinycd_whu"])
            self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "backend_unavailable")
            self.assertEqual((await session.act("detect", backend="tinycd_whu"))["reason"], "candidate_detected")
            await session.act("review")
            terminal = await session.act("statistics", questions=QUESTIONS)
            self.assertIs(terminal["same_domain"], False)
            report = json.loads(Path(session.result()["report_json"]).read_text(encoding="utf-8"))
            self.assertIn("跨域", report["coverage"])
            self.select_status = GeometryStatus.UNKNOWN
            other = self.session()
            await other.act("inspect")
            self.assertEqual((await other.act("geometry"))["outcome"], "diagnosis")
            select.assert_called_once()

    async def test_fixed_ignores_adaptive_approval(self):
        self.relation["adaptive_backends"] = ["tinycd_whu"]
        self.backends["tinycd_whu"] = dict(self.backends["tinycd"], domain="whu")
        session = self.session()
        await session.run_fixed()
        self.assertEqual(session.result()["backend"], "tinycd")

    async def test_fixed_publishes_one_bound_portable_result(self):
        session = self.session()
        public = await session.run_fixed()
        self.assertEqual(public["outcome"], "strict_full")
        self.assertEqual(self.called, ["M1", "M2", "M3", "M5", "M6", "M7"])
        self.assertNotIn("private-id", json.dumps(public))
        result = json.loads(json.dumps(session.result()))
        self.assertEqual(result["successful_calls"], 6)
        report = json.loads(Path(result["report_json"]).read_text(encoding="utf-8"))
        self.assertEqual(report["mask"]["sha256"], bind_file(result["mask"]).sha256)
        self.assertEqual(report["support"]["sha256"], bind_file(result["support"]).sha256)
        self.assertEqual(report["overlay"]["sha256"], bind_file(result["overlay"]).sha256)
        self.assertTrue(report["overlay"]["display_only"])
        self.assertEqual(report["change_ratio"], 1 / 16)
        self.assertEqual(result["change_ratio"], 1 / 16)
        with Image.open(result["overlay"]) as overlay:
            self.assertEqual(overlay.getpixel((0, 0)), (140, 0, 115))
            self.assertEqual(overlay.getpixel((1, 0)), (0, 0, 255))
        self.assertEqual(report["target_pixels"], 16)
        self.assertEqual(report["valid_pixels"], 16)
        self.assertEqual(report["changed_pixels"], 1)
        self.assertNotIn("report_covered_pixels", result)
        self.assertEqual((public["region_count"], public["region_min_pixels"]), (0, 6))
        self.assertEqual((report["region_count"], report["region_min_pixels"]), (0, 6))
        self.assertEqual((report["small_region_count"], report["small_region_pixels"]), (1, 1))
        self.assertEqual((result["small_region_count"], result["small_region_pixels"]), (1, 1))
        self.assertEqual(report["backend"], "tinycd")
        self.assertEqual(report["checkpoint_sha256"], self.backends["tinycd"]["checkpoint_sha256"])
        self.assertNotIn(self.backends["tinycd"]["checkpoint"], json.dumps(report))
        self.assertTrue(result["scene_status"]["publication_observed"])
        self.assertEqual(result["scene_status"]["business"], "strict_full")
        self.assertTrue(result["publication"]["verified"])
        report_md = Path(result["report"]).read_text(encoding="utf-8")
        self.assertIn("至少含 6 个变化像素的连通区域有 0 个", report_md)
        self.assertIn("发现 1 个少于 16 像素的连通斑，共 1 个像素", report_md)
        self.assertIn("连通区域的数量不能换算为建筑数量", report_md)
        self.assertEqual(set(path.name for path in Path(result["report"]).parent.iterdir()),
                         {"mask.png", "support.png", "overlay.png", "report.json", "report.md"})

    def test_overlay_distinguishes_unsupported_from_supported_change(self):
        output = self.root / "overlay.png"
        mask = bytes([1, 1, *([0] * 14)])
        support = bytes([0, *([1] * 15)])
        render_change_overlay(self.request["after"], mask, support, output)
        with Image.open(output) as overlay:
            self.assertEqual(overlay.getpixel((0, 0)), (83, 83, 148))
            self.assertEqual(overlay.getpixel((1, 0)), (140, 0, 115))
            self.assertEqual(overlay.getpixel((2, 0)), (0, 0, 255))
        with self.assertRaisesRegex(ValueError, "overlay_grid_mismatch"):
            render_change_overlay(self.request["after"], mask, support[:-1], output)

    async def test_unknown_or_swapped_registration_stops_before_tools(self):
        unknown = await self.session(registered=False).act("inspect")
        self.assertEqual(unknown["reason"], "source_registration_missing")
        self.assertEqual((unknown["target_pixels"], unknown["input_valid_pixels"], unknown["report_covered_pixels"]),
                         (16, None, 0))
        for key, value in (
            ("id", "wrong"), ("intent", "estimate_allowed"), ("target", [1, 0, 4, 4]),
            ("before_sha256", self.request["after_sha256"]), ("declared_source", "fotbcd"),
            ("manifest_sha256", "b" * 64),
        ):
            with self.subTest(key=key), patch.dict(self.relation, {key: value}):
                self.assertEqual((await self.session().act("inspect"))["reason"], "source_registration_mismatch")
        for key, value, reason in (
            ("same_parent", False, "source_pair_mismatch"), ("temporal_pair", False, "not_temporal_pair"),
            ("source_conflict", True, "source_conflict"),
        ):
            with self.subTest(key=key), patch.dict(self.relation, {key: value}):
                self.assertEqual((await self.session().act("inspect"))["reason"], reason)
        self.assertEqual(self.called, [])

    async def test_original_can_change_after_snapshot_but_not_before(self):
        session = self.session()
        await session.act("inspect")
        Image.new("RGB", (4, 4), "lime").save(self.request["after"])
        self.assertEqual((await session.act("geometry"))["outcome"], "incomplete")
        self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "candidate_detected")
        session = self.session()
        refusal = await session.act("inspect")
        self.assertEqual(refusal["outcome"], "technical_failure")
        self.assertEqual(refusal["reason"], "input_sha_mismatch")
        self.assertEqual(session.result()["actions"][-1]["error"]["detail"], "input_sha_mismatch")

    async def test_strict_never_uses_estimate_unknown_or_partial(self):
        session = self.session()
        self.select_status = GeometryStatus.UNKNOWN
        diagnostic = await session.run_fixed()
        self.assertEqual(diagnostic["reason"], "geometry_unknown")
        self.assertEqual(diagnostic["input_valid_pixels"], 16)
        self.assertEqual(session.result()["report_covered_pixels"], 0)
        self.assertIsNone(session.result()["valid_pixels"])
        self.assert_not_published(session, "diagnosis")
        self.select_status = GeometryStatus.VERIFIED
        self.partially_verified = True
        session = self.session()
        self.assertEqual((await session.run_fixed())["reason"], "incomplete_target_support")
        self.assertNotIn("M5", self.called)

    async def test_diagnosis_counts_only_m1_checked_and_recounted_input_support(self):
        for pixels, ran_m1, claimed, probe_reason, reason, expected in (
            (0, True, None, None, "no_supported_target_pixels", 0),
            (6, True, None, None, "incomplete_target_support", 6),
            (6, False, None, "incomplete_target_support", "explicit_support_unverified", None),
            (6, True, 0, "no_supported_target_pixels", "explicit_support_unverified", None),
            (6, True, 5, "incomplete_target_support", "explicit_support_unverified", None),
            (6, True, 0, "insufficient_texture", "insufficient_texture", None),
            (16, True, None, "insufficient_texture", "insufficient_texture", 16),
        ):
            with self.subTest(pixels=pixels, ran_m1=ran_m1, claimed=claimed):
                self.probe_pixels, self.probe_calls_m1, self.probe_claimed_pixels = pixels, ran_m1, claimed
                self.probe_reason = probe_reason
                session = self.session()
                reply = await session.run_fixed()
                self.assertEqual(reply["reason"], reason)
                self.assertEqual(reply["input_valid_pixels"], expected)
                self.assertEqual(reply["report_covered_pixels"], 0)
                self.assertIsNone(session.result()["valid_pixels"])
                again = await session.act("inspect")
                self.assertEqual(again["reason"], "attempt_finished")
                self.assertEqual((again["target_pixels"], again["input_valid_pixels"]), (16, expected))

    async def test_real_probe_early_format_refusal_keeps_reason_without_claiming_support(self):
        original = Path(self.request["before"])
        unknown_format = original.with_suffix(".bin")
        unknown_format.write_bytes(original.read_bytes())
        self.request["before"] = str(unknown_format)
        with patch("agent_framework.scene_probe.inspect_inputs", inspect_inputs):
            reply = await self.session().act("inspect")
        self.assertEqual(reply["reason"], "unsupported_source_format")
        self.assertIsNone(reply["input_valid_pixels"])
        self.assertEqual(self.called, [])

    async def test_active_diagnose_says_it_stopped_without_blame_and_keeps_m1_evidence(self):
        for checked in (False, True):
            with self.subTest(checked=checked):
                session = self.session()
                if checked:
                    await session.act("inspect")
                    await session.act("geometry")
                reply = await session.act("diagnose")
                self.assertEqual(reply["reason"], "diagnosis_requested")
                self.assertEqual(reply["guidance"], "本次尝试已主动提前终止。请用新尝试继续检查目标区域。")
                self.assertEqual(reply["input_valid_pixels"], 16 if checked else None)
                self.assertFalse(reply["public_delivery"])

    async def test_explicit_estimate_keeps_its_label(self):
        self.request["intent"] = self.relation["intent"] = "estimate_allowed"
        self.select_status = GeometryStatus.UNKNOWN
        session = self.session()
        self.assertEqual((await session.run_fixed())["outcome"], "estimate")
        self.assertEqual(session.result()["geometry"]["route"], "authorized_estimate")

    async def test_authorized_estimate_stops_before_detection_for_geometry_conflict(self):
        self.request["intent"] = self.relation["intent"] = "estimate_allowed"
        self.select_status = GeometryStatus.CONFLICT
        session = self.session()
        self.assertEqual((await session.act("inspect"))["next_action"], "geometry")
        self.assertEqual((await session.act("geometry"))["reason"], "geometry_conflict")
        self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "attempt_finished")
        self.assertEqual(self.called, ["M1", "M2", "M3"])
        self.assert_not_published(session, "diagnosis")

    async def test_assistance_only_supplies_omitted_questions(self):
        session = self.session()
        await self.through_review(session)
        self.assertEqual((await session.act("statistics"))["reason"], "statistics_questions_required")
        self.assert_not_published(session, "incomplete")
        self.assertNotIn("M7", self.called)
        self.assertEqual((await session.act("statistics", questions=QUESTIONS))["outcome"], "strict_full")
        assisted = self.session(assist=True)
        await self.through_review(assisted)
        self.assertEqual((await assisted.act("statistics", questions={"building": ["pixels"]}))["reason"],
                         "unsupported_statistics_questions")
        for malformed in ([], {}, None, {"road": []}):
            with self.subTest(malformed=malformed):
                self.assertEqual((await assisted.act("statistics", questions=malformed))["reason"],
                                 "statistics_questions_required")
        self.assertEqual(self.called.count("M7"), 1)
        self.assertEqual((await assisted.act("statistics"))["outcome"], "strict_full")
        self.assertTrue(assisted.result()["actions"][-1]["statistics_assisted"])
        self.assertEqual(assisted.result()["actions"][-1]["arguments"], {})

    async def test_both_arms_accept_reversed_questions_without_assistance(self):
        requested = {"building": ["regions", "pixels"]}
        for assist in (False, True):
            with self.subTest(assist=assist):
                session = self.session(assist=assist)
                await self.through_review(session)
                self.assertEqual((await session.act("statistics", questions=requested))["outcome"], "strict_full")
                final = session.result()
                action, call = final["actions"][-1], final["calls"][-1]
                self.assertEqual(action["arguments"], {"questions": requested})
                self.assertTrue(action["statistics_order_normalized"])
                self.assertNotIn("statistics_assisted", action)
                self.assertEqual(call["arguments"]["questions"], QUESTIONS)

    async def test_refuses_previous_artifact_scope_or_counts(self):
        cases = (("detect_input_mode", "old_path"), ("detect_input_mode", "wrong_sha"),
                 ("review_mode", "old_scope"), ("measure_mode", "old_scope"),
                 ("measure_mode", "wrong_count"), ("measure_mode", "replace_mask"),
                 ("measure_mode", "invalid_region"))
        for setting, value in cases:
            with self.subTest(setting=setting, value=value), patch.object(self, setting, value):
                session = self.session()
                self.assertEqual((await session.run_fixed())["outcome"], "technical_failure")
                self.assert_not_published(session, "technical_failure")

    async def test_backend_eligibility_and_action_errors_are_recoverable(self):
        self.backends["whu"] = {"domain": "whu"}
        session = self.session()
        self.assertEqual((await session.act("detect", backend="whu"))["next_action"], "inspect")
        await session.act("inspect")
        await session.act("geometry")
        self.assertEqual((await session.act("detect", backend="whu"))["reason"], "backend_unavailable")
        self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "candidate_detected")
        self.assert_not_published(session, "incomplete")

    async def test_detects_unregistered_sidecar(self):
        Path(self.request["before"] + ".msk").write_bytes(b"unregistered")
        session = self.session()
        self.assertEqual((await session.run_fixed())["reason"], "unregistered_raster_sidecar")
        self.assertEqual(self.called, [])

    async def test_statistics_before_review_publishes_only_after_review(self):
        session = self.session()
        await session.act("inspect")
        await session.act("geometry")
        detect = await session.act("detect", backend="tinycd")
        self.assertEqual(detect["available_actions"], ["review", "statistics"])
        prepared = await session.act("statistics", questions=QUESTIONS)
        self.assertEqual(prepared["reason"], "statistics_ready")
        self.assertNotIn("changed_pixels", prepared)
        self.assert_not_published(session, "incomplete")
        repeat = await session.act("statistics", questions=QUESTIONS)
        self.assertEqual(repeat["next_action"], "review")
        public = await session.act("review")
        self.assertEqual(public["outcome"], "strict_full")
        self.assertEqual(self.called, ["M1", "M2", "M3", "M5", "M7", "M6"])
        self.assertEqual(session.result()["changed_pixels"], 1)
        self.assertEqual((public["region_count"], public["region_min_pixels"]), (0, 6))
        self.assertEqual((public["small_region_count"], public["small_region_pixels"]), (1, 1))
        self.assertEqual((session.result()["region_count"], session.result()["region_min_pixels"]), (0, 6))
        report = json.loads(Path(session.result()["report_json"]).read_text(encoding="utf-8"))
        self.assertEqual((report["small_region_count"], report["small_region_pixels"]), (1, 1))

    async def test_statistics_before_review_with_rejected_or_replaced_mask(self):
        for reject in (True, False):
            with self.subTest(reject=reject):
                session = self.session()
                await session.act("inspect")
                await session.act("geometry")
                await session.act("detect", backend="tinycd")
                await session.act("statistics", questions=QUESTIONS)
                if not reject:
                    job = self.root / f"job-{self.attempt}"
                    Image.new("L", (4, 4), 0).save(job / "003-detect" / "mask.png")
                mode = "rejected" if reject else "correct"
                with patch.object(self, "review_mode", mode):
                    public = await session.act("review")
                outcome = "diagnosis" if reject else "technical_failure"
                self.assertEqual(public["outcome"], outcome)
                self.assertNotIn("changed_pixels", public)
                self.assert_not_published(session, outcome)

    async def test_small_region_counts_distinguish_verified_zero_from_legacy_unknown(self):
        for mode, foreground, expected in (("correct", 16, (0, 0)), ("legacy", 1, (None, None))):
            with self.subTest(mode=mode), patch.object(self, "review_mode", mode), patch.object(
                self, "foreground_pixels", foreground,
            ):
                session = self.session()
                public = await session.run_fixed()
                self.assertEqual(public["outcome"], "strict_full")
                self.assertEqual((public["small_region_count"], public["small_region_pixels"]), expected)
                report = Path(session.result()["report"]).read_text(encoding="utf-8")
                self.assertEqual("本次复核回执未提供小连通斑计数" in report, mode == "legacy")
                self.assertNotIn("发现", report)
        for mode in ("outside_foreground", "missing_count"):
            with self.subTest(mode=mode), patch.object(self, "review_mode", mode):
                session = self.session()
                self.assertEqual((await session.run_fixed())["outcome"], "technical_failure")
                self.assert_not_published(session, "technical_failure")

    async def test_scene_status_can_block_publication_before_atomic_rename(self):
        def refuse_publication(*args, **kwargs):
            candidate = evaluate_scene_status(*args, **kwargs)
            if kwargs["publication"] is not None:
                return replace(candidate, business="statistics_ready")
            return candidate

        session = self.session()
        with patch("agent_framework.scene_session.evaluate_scene_status", side_effect=refuse_publication) as assess:
            await session.run_fixed()
        self.assertEqual(assess.call_count, 2)
        self.assert_not_published(session, "technical_failure")
        self.assertIsNone(session.result()["publication"])
        self.assertFalse((self.root / "job-1" / "customer-delivery").exists())

    async def test_failed_verification_after_rename_records_publication_and_quarantines(self):
        def fail_public_hash(path):
            if Path(path).parent.name == "customer-delivery":
                raise ValueError("injected verification failure")
            return bind_file(path)

        session = self.session()
        with patch("agent_framework.scene_session.bind_file", side_effect=fail_public_hash):
            await session.run_fixed()
        self.assert_not_published(session, "technical_failure")
        publication = session.result()["publication"]
        self.assertTrue(publication["observed"])
        self.assertFalse(publication["verified"])
        self.assertFalse(Path(publication["path"]).exists())
        self.assertTrue(Path(publication["quarantined_path"]).is_dir())
        private_path = self.root / "job-1" / "action-005.json"
        self.assertEqual(json.loads(private_path.read_text(encoding="utf-8"))["publication"], publication)
