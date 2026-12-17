"""Local orchestration contracts; no model or geometry fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from agent_framework.offline_auto import assemble, digest, edge_context, geometry_diagnosis, predict, run, snapshot, target_windows
from agent_framework.target_geometry import MAX_BYTES, inspect_target


class LocalBridge:
    tools = {"grid_inspect", "quality_inspect", "detect_building_change", "review_candidates", "stats_report"}

    def __init__(self, folder, m5_ok=False):
        self.run_dir = folder
        self.invocations = []
        self.m5_ok = m5_ok

    def invoke(self, name, arguments):
        if name == "grid_inspect":
            record = {"tool": name, "ok": True, "result": {"same_grid_metadata": True}}
        else:
            record = {"tool": name, "ok": self.m5_ok, "result": {}, "error": "service error"}
        self.invocations.append(record)
        return record


class OfflineAutoContracts(unittest.TestCase):
    def test_stopped_geometry_report_explains_candidate_and_independent_landmarks(self):
        strict = {"method": "opencv_reciprocal_template_v1", "status": "unknown", "anchors": []}
        adaptive = {"method": "opencv_target_corners_reciprocal_v1", "status": "unknown",
                    "anchors": [{"x": i, "y": i} for i in range(9)], "residuals": [.1, 1.95]}
        stopped = {"status": "stopped", "reason": "independent_target_geometry_unverified",
                   "target_xywh": [0, 0, 256, 256],
                   "proposal_tool": "hai", "forward_t2_to_t1_xy": [2, 2],
                   "strict_after": strict, "independent": adaptive}

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "source.png"
            Image.new("RGB", (256, 256)).save(src)
            stopped["source_sha256"] = {"t1": digest(src), "t2": digest(src)}
            with patch("agent_framework.offline_auto.catalog_match", return_value={"dataset": "levir_cd"}), \
                 patch("agent_framework.offline_auto.inspect_target", return_value=stopped) as geometry:
                folder = root / "stopped"
                folder.mkdir()
                result = run(LocalBridge(folder), src, src)
                report = (folder / "report.md").read_text(encoding="utf8")
                self.assertEqual(result["calls"], ["grid_inspect"])
                self.assertEqual(result["windows"][0]["reason"], stopped["reason"])
                self.assertNotIn(stopped["reason"], report)
                for wording in ("HAI 提出了", "(+2, +2)", "固定模板找到 0 个", "角点找到 9 个",
                                "最大拟合残差 1.95 像素", "未调用变化检测（M5）", "未给出可交付的变化结论"):
                    self.assertIn(wording, report)

                geometry.return_value = {"status": "stopped", "target_xywh": stopped["target_xywh"],
                                         "reason": "geometry_runtime_failed_see_worker_log"}
                folder = root / "runtime_error"
                folder.mkdir()
                result = run(LocalBridge(folder), src, src)
                report = (folder / "report.md").read_text(encoding="utf8")
                self.assertIn("几何检查未能完成，未取得几何证据", report)
                self.assertNotIn("geometry_runtime_failed_see_worker_log", report)
                self.assertEqual(result["calls"], ["grid_inspect"])

                bound = {role: {"path": str(src), "sha256": digest(src)} for role in ("before", "after")}
                with patch("agent_framework.offline_auto.check_geometry", return_value=bound), \
                     patch("agent_framework.offline_auto.review_quality"):
                    for ok, status, wording in [
                        (False, "invocation_failed", "调用未取得成功回执"),
                        (True, "response_ok", "已收到变化检测（M5）的成功回执"),
                    ]:
                        folder = root / status
                        folder.mkdir()
                        result = run(LocalBridge(folder, ok), src, src)
                        report = (folder / "report.md").read_text(encoding="utf8")
                        self.assertEqual(result["calls"], ["grid_inspect", "detect_building_change"])
                        self.assertEqual(result["windows"][0]["m5_status"], status)
                        self.assertIn(wording, report)
                        self.assertIn("未给出可交付的变化结论", report)

    def test_fallback_runtime_failure_is_not_reported_as_an_image_mismatch(self):
        message = geometry_diagnosis({"reason": "fallback_tool_execution_incomplete"})
        self.assertIn("运行失败或超时", message)
        self.assertIn("日志后重试", message)
        message = geometry_diagnosis({"reason": "bounded_tools_exhausted_without_supported_translation"})
        self.assertIn("均完成了检查", message)
        self.assertNotIn("运行失败或超时", message)

    def test_dense_range_rejection_reports_estimates_and_only_bound_tool_facts(self):
        exhausted = "bounded_tools_exhausted_without_supported_translation"
        incomplete = "fallback_tool_execution_incomplete"
        first = {"tool": "minima", "name": "minima", "status": "rejected", "reason": "translation_exceeds_16px",
                 "estimated_dx": -18, "estimated_dy": .5, "usable_matches": 179}
        second = {**first, "tool": "roma", "name": "roma", "estimated_dx": -18.086456298828125,
                  "estimated_dy": .5132293701171875, "usable_matches": 550}
        message = geometry_diagnosis({"reason": exhausted, "attempts": [first, second]})
        for wording in ("MINIMA 估计 T2 到 T1 的位移为 (-18, +0.5)", "179 个可用匹配",
                        "RoMa 估计 T2 到 T1 的位移为 (-18.086456, +0.51322937)", "550 个可用匹配",
                        "适配器每轴 16 像素上限", "入口的每轴 24 像素上限", "本次停在校正之前"):
            self.assertIn(wording, message)

        insufficient = {"tool": "minima", "status": "rejected", "reason": "insufficient_support", "usable_matches": 3}
        timeout = {"tool": "roma", "status": "timeout", "reason": "90s_limit"}
        message = geometry_diagnosis({"reason": incomplete, "attempts": [insufficient, timeout]})
        self.assertIn("MINIMA 的匹配证据不足，有 3 个可用匹配", message)
        self.assertIn("RoMa 运行超时", message)
        self.assertNotIn("16 像素", message)

        for invalid in ({**first, "estimated_dy": None}, {**first, "estimated_dx": float("nan")},
                        {**first, "estimated_dx": 16}, {**first, "tool": "hai"}, {**first, "status": "accepted"},
                        {**first, "reason": None}, {**first, "name": "roma"}):
            with self.subTest(row=invalid):
                message = geometry_diagnosis({"reason": exhausted, "attempts": [invalid]})
                self.assertIn("未提出符合要求的平移", message)
                self.assertNotIn("估计 T2 到 T1", message)

    def test_landmark_report_describes_observed_identity_limits(self):
        reason = "independent_target_geometry_unverified"
        fixed = {"method": "opencv_reciprocal_template_v1", "status": "unknown",
                 "anchors": [{}] * 7, "inliers": 7, "quadrants": 2, "hull_fraction": .15625,
                 "residuals": [.453], "corner_displacements": [.586, .589, 1.010, 1.011]}
        adaptive = {"method": "opencv_target_corners_reciprocal_v1", "status": "unknown",
                    "anchors": [{"dx": .2, "dy": .3}] * 17, "quadrants": 4, "hull_fraction": .524,
                    "residuals": [.647], "corner_displacements": [.775, .415, 1.038862, .806]}
        message = geometry_diagnosis({"reason": reason, "strict_after": fixed, "independent": adaptive})
        self.assertIn("固定模板找到 7 个双向匹配地标，地标分布只覆盖 2 个象限", message)
        self.assertIn("自适应角点找到 17 个双向匹配地标，四角估计的最大位移为 1.039 像素", message)
        self.assertNotIn("最大位移为 1.011", message)

        motion = {"method": "reciprocal_local_motion_v1"}
        for method in (fixed["method"], adaptive["method"]):
            for changes, wording in [
                ({"anchors": [{"dx": 0, "dy": 1.6}] * 17}, "实测地标的最大位移为 1.6 像素，超过 1.5"),
                ({"local_motion_check": {**motion, "status": "conflict"}}, "局部运动复核发现与整体拟合不一致的位移"),
                ({"local_motion_check": {**motion, "status": "unknown"}}, "局部运动复核未能确定该窗的位移"),
            ]:
                with self.subTest(method=method, wording=wording):
                    proof = {**adaptive, "method": method, "corner_displacements": [.5] * 4, **changes}
                    key = "strict_after" if method == fixed["method"] else "independent"
                    self.assertIn(wording, geometry_diagnosis({"reason": reason, key: proof}))

    def test_landmark_report_does_not_invent_missing_measurements(self):
        reason = "independent_target_geometry_unverified"
        proof = {"method": "opencv_target_corners_reciprocal_v1", "status": "unknown",
                 "anchors": [{}] * 7, "quadrants": None, "hull_fraction": None,
                 "residuals": None, "corner_displacements": None, "local_motion_check": None}
        message = geometry_diagnosis({"reason": reason, "independent": proof})
        self.assertIn("找到 7 个双向匹配地标，但未达到", message)
        self.assertNotIn("局部运动", message)
        self.assertNotIn("最大位移", message)
        ready = {**proof, "status": "aligned"}
        message = geometry_diagnosis({"reason": reason, "independent": ready})
        self.assertIn("找到 7 个双向匹配地标。", message)

    def test_neighbor_landmarks_and_receipt_are_separate_from_original_target(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = np.random.default_rng(20261208).integers(10, 245, (512, 512, 3), dtype=np.uint8)
            shifted = np.zeros_like(src)
            shifted[:-1, 1:] = src[1:, :-1]
            before, after = root / "a.png", root / "b.png"
            Image.fromarray(src).save(before)
            Image.fromarray(shifted).save(after)
            target, neighbor = [256, 0, 256, 256], [255, 1, 256, 256]
            method = "opencv_target_corners_reciprocal_v1"
            bad_binding = None

            def inspect_replay(t1, t2, box, directory):
                if box == target:
                    result = inspect_target(t1, t2, box, directory)
                    self.assertEqual(result["reason"], "partial_target_support")
                    result["independent_before"] = {"method": method, "anchors": [{}] * 3}
                    return result
                self.assertEqual(box, neighbor)
                directory.mkdir()
                source = {"t1": digest(t1), "t2": digest(t2)}
                if bad_binding == "wrong_source":
                    source.update(t1=source["t2"], t2=source["t1"])
                return {"status": "stopped", "reason": "independent_target_geometry_unverified",
                        "target_xywh": target if bad_binding == "wrong_box" else neighbor, "source_sha256": source,
                        "independent": {"method": method, "anchors": [{}] * 4}}

            folder = root / "run"
            folder.mkdir()
            with patch("agent_framework.offline_auto.catalog_match", return_value={"dataset": "levir_cd"}), \
                 patch("agent_framework.offline_auto.inspect_target", side_effect=inspect_replay):
                result = run(LocalBridge(folder), before, after, target)
            self.assertEqual(result["outcome"], "diagnostic")
            self.assertEqual(result["calls"], ["grid_inspect"])
            self.assertEqual(result["delivered_pixels"], 0)
            item = result["windows"][0]
            self.assertEqual(item["diagnosis_geometry"], "neighbor")
            self.assertEqual(item["m5_status"], "not_called")
            for role, box, key, count in (("target", target, "independent_before", 3),
                                          ("neighbor", neighbor, "independent", 4)):
                evidence = item["geometry_receipts"][role]
                self.assertTrue(evidence["scope_bound"])
                self.assertEqual(evidence["target_xywh"], box)
                self.assertEqual(evidence["receipt_target_xywh"], box)
                self.assertEqual(evidence["landmarks"][key], {"method": method, "count": count})
                path = Path(evidence["path"])
                self.assertEqual(evidence["sha256"], digest(path))
                self.assertEqual(json.loads(path.read_bytes())["target_xywh"], box)
            report = (folder / "report.md").read_text(encoding="utf8").splitlines()
            target_line = next(line for line in report if f"原目标窗 {target}" in line)
            neighbor_line = next(line for line in report if f"复核邻窗 {neighbor}" in line)
            self.assertIn("3 个双向匹配地标", target_line)
            self.assertIn("4 个双向匹配地标", neighbor_line)
            self.assertNotIn("4 个双向匹配地标", target_line)

            for bad_binding in ("wrong_source", "wrong_box"):
                with self.subTest(binding=bad_binding):
                    folder = root / bad_binding
                    folder.mkdir()
                    with patch("agent_framework.offline_auto.catalog_match", return_value={"dataset": "levir_cd"}), \
                         patch("agent_framework.offline_auto.inspect_target", side_effect=inspect_replay):
                        result = run(LocalBridge(folder), before, after, target)
                    evidence = result["windows"][0]["geometry_receipts"]["neighbor"]
                    self.assertEqual(evidence["target_xywh"], neighbor)
                    self.assertEqual(evidence["receipt_target_xywh"], target if bad_binding == "wrong_box" else neighbor)
                    self.assertFalse(evidence["scope_bound"])
                    self.assertNotIn("landmarks", evidence)
                    report = (folder / "report.md").read_text(encoding="utf8")
                    self.assertIn("几何回执未能绑定到本次双期母图及核验框", report)
                    self.assertNotIn("4 个双向匹配地标", report)
                    self.assertEqual(result["calls"], ["grid_inspect"])

    def test_real_context_and_missing_support_use_same_coordinates(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            src = np.random.default_rng(20261208).integers(10, 245, (512, 512, 3), dtype=np.uint8)
            shifted = np.zeros_like(src)
            shifted[:-1, 1:] = src[1:, :-1]
            paths = [folder / name for name in ("a.png", "b.png")]
            for path, arr in zip(paths, (src, shifted)):
                Image.fromarray(arr).save(path)
            sources = {key: dict(path=str(p), sha256=digest(p)) for key, p in zip(("before","after"),paths)}
            geom = folder / "geometry"
            box = [256,0,256,256]
            receipt = inspect_target(*paths, box, geom)
            self.assertEqual(receipt["reason"], "partial_target_support", receipt["reason"])
            facts = {}
            bound, covered, crop = edge_context(receipt, sources, box, geom, facts)
            self.assertEqual(covered, [256,1,255,255])
            self.assertEqual(crop, (1,0,256,255))
            self.assertEqual(facts["context_xywh"], [255,1,256,256])
            self.assertGreaterEqual(facts["context_landmarks_in_overlap"], 6)
            with Image.open(bound["after"]["path"]) as image:
                np.testing.assert_array_equal(np.array(image.crop(crop)), src[1:256,256:511])
            with Image.open(facts["geometry_support"]["corrected_rgba"]) as preview:
                alpha = np.array(preview)[:,:,3]
            self.assertTrue((alpha[1:,:-1]==255).all())
            self.assertTrue((alpha[0,:]==0).all() and (alpha[:,-1]==0).all())
            strict = receipt["strict_before"]
            wrong_inputs = {**strict["inputs"], "after": bound["after"]}
            cases = [None, {**strict, "inputs": wrong_inputs},
                     {**strict, "anchors": [{"dx": -3.0, "dy": 4.0}]}]
            with patch("agent_framework.offline_auto.inspect_target") as neighbor:
                for bad in cases:
                    with self.subTest(strict=bad is None), self.assertRaisesRegex(ValueError, "严格几何"):
                        edge_context({**receipt, "strict_before": bad}, sources, box, geom, {})
                # Even a matching file path and SHA must correspond to the actual parent ROI.
                original = Path(strict["inputs"]["after"]["path"])
                Image.fromarray(src[:256, :256]).save(original)
                wrong_inputs = {**strict["inputs"], "after": {"path": str(original), "sha256": digest(original)}}
                with self.assertRaisesRegex(ValueError, "母图目标框"):
                    edge_context({**receipt, "strict_before": {**strict, "inputs": wrong_inputs}},
                                 sources, box, geom, {})
                neighbor.assert_not_called()
            mask = Path(receipt["valid_mask_path"])
            Image.fromarray(np.flipud(alpha)).save(mask)
            receipt["valid_mask_sha256"] = digest(mask)
            with self.assertRaisesRegex(ValueError, "采样方向"):
                edge_context(receipt, sources, box, geom, {})

    def test_masked_derivatives_stop_in_both_public_paths(self):
        for name, mask_name in (("aligned.png", "valid.png"), ("corrected.png", "valid.png"),
                                ("target-t2-corrected.png", "target-support.png")):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                folder = Path(tmp).resolve()
                path = folder / name
                Image.new("RGB", (256, 256)).save(path)
                valid = np.full((256, 256), 255, np.uint8)
                valid[:, -1] = 0
                Image.fromarray(valid).save(folder / mask_name)
                with self.assertRaisesRegex(ValueError, "external_validity"):
                    snapshot(path, folder / "snapshot")
                self.assertFalse((folder / "snapshot").exists())
                with patch("agent_framework.target_geometry.subprocess.run") as worker:
                    receipt = inspect_target(path, path, [0, 0, 256, 256], folder / "geometry")
                self.assertEqual(receipt["status"], "stopped")
                self.assertIn("external_validity", receipt["reason"])
                worker.assert_not_called()

    def test_oversize_input_stops_before_snapshot_or_raster_open(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            path = folder / "oversize.png"
            with path.open("wb") as stream:
                stream.truncate(MAX_BYTES + 1)
            with patch("agent_framework.offline_auto.rasterio.open") as open_raster:
                with self.assertRaisesRegex(ValueError, "16_MiB"):
                    snapshot(path, folder / "snapshot")
                open_raster.assert_not_called()
            self.assertFalse((folder / "snapshot").exists())

    def test_target_grid_does_not_lose_partial_edges(self):
        self.assertEqual(target_windows(512, 257, None), [
            [0, 0, 256, 256], [256, 0, 256, 256], [0, 256, 256, 1], [256, 256, 256, 1]])
        self.assertEqual(target_windows(512, 512, [9, 17, 256, 256]), [[9, 17, 256, 256]])
        with self.assertRaises(ValueError):
            target_windows(512, 512, [257, 256, 256, 256])

    def test_changed_m5_input_prevents_admission(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            p = folder / "input"
            p.write_bytes(b"initial")
            bound = {k: {"path": str(p), "sha256": digest(p)} for k in ("before", "after")}
            def change_input(name, args):
                p.write_bytes(b"new")
                return {}
            with self.assertRaisesRegex(ValueError, "发生变化"):
                predict(change_input, "tinycd", bound, {}, folder)

    def test_public_nodata_and_m7_denominator(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            labels = np.array([[0, 1, 0], [0, 0, 0]], dtype=np.uint8)
            valid = np.array([[0, 1, 1], [0, 0, 0]], dtype=np.uint8)
            decision_path = folder / "decision.json"
            def fake_statistics(name, args):
                if name == "review_candidates":
                    data = {
                        key: {"path": args[field]["path"], "sha256": digest(args[field]["path"])}
                        for key, field in (("selected", "mask"), ("valid", "valid"))}
                    data.update(valid_pixels=2, disposition="retain")
                    decision_path.write_text(json.dumps(data), encoding="utf8")
                    return {"decision": str(decision_path)}
                self.assertEqual(name, "stats_report")
                source = args["request"]["inputs"]["building"]
                with Image.open(source["valid_mask"]) as image:
                    self.assertTrue(np.array_equal(np.array(image), valid))
                row = dict(status="ok", mask=source["mask"], pixels={"valid": 2, "changed": 1},
                           review_decision=json.loads(decision_path.read_text(encoding="utf8")))
                report = folder / "m7.json"
                report.write_text(json.dumps({"building": row}), encoding="utf8")
                markdown = folder / "m7.md"
                markdown.write_text("M7", encoding="utf8")
                return {"json": str(report), "markdown": str(markdown)}
            result = {}
            assemble(fake_statistics, result, labels, valid, folder)
            self.assertEqual(result["delivered_pixels"], 2)
            with Image.open(folder / result["mask"]["file"]) as image:
                self.assertEqual(np.array(image).tolist(), [[255, 1, 0], [255, 255, 255]])


if __name__ == "__main__":
    unittest.main()
