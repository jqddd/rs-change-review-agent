"""Exercise the optional native-grid route through the normal building contract."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.building_review import BuildingReview, task_contract
from agent_framework import native_grid_review, review_handoff


class NativeGridReviewTests(unittest.TestCase):
    TOOLS = {"grid_inspect", "quality_inspect", "alignment_inspect_with_local_motion", "alignment_verify_rigid",
             "native_grid_verify", "detect_building_change", "review_candidates", "stats_report"}
    QUESTION = "请用 TinyCD 检测单块建筑变化、复核并出统计报告。"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.pair = {name: str(self.directory / (name + ".png")) for name in ("before", "after")}
        for key, name in self.pair.items():
            Path(name).write_bytes(key.encode())
        metadata = dict(width=256, height=256, bands=3)
        self.grid = dict(same_grid_metadata=True, before=metadata, after=metadata)
        image = dict(validation={"valid": True}, texture_assessment="measurable", heuristic_flags=[])
        self.quality = dict(heuristic_flags=[], config_version="fixture", images=dict(before=image, after=image))
        self.alignment = dict(status="unknown", reason="insufficient_internal_correlation_gain",
            diagnostics=dict(estimated_displacement_px=5.0),
            local_motion_check=dict(method="reciprocal_local_motion_v1", status="no_verified_displacement", searched_patches=128))
        self.rigid = dict(status="unknown", method="opencv_reciprocal_template_v1", reason="fewer_than_six_reciprocal_landmarks")
        self.proof = dict(status="verified", mode=native_grid_review.MODE, basis="ordered_native_product_window",
            certifies_pixel_alignment=False, inputs=native_grid_review.fingerprints(self.pair), index_sha256="a"*64,
            pixel_sha256=dict(before="b"*64, after="c"*64), parent_sha256=dict(before="d"*64, after="e"*64),
            parents=self.pair, window=[23, 44, 279, 300],
            source=dict(dataset="fixture", revision="r1", row=0, artifact_sha256="f"*64),
            native_product=dict(reference_grid="native", registration_bound_px=None,
                                registration_evidence="publication criteria", source_url="https://example.org"))

    def start(self, question=None, tools=None, quality=None):
        llm = Mock()
        llm.chat.return_value = json.dumps(dict(mask_policy="retain", repair="inspect", native_grid_allowed=True,
                                                alignment_quote=""))
        context = json.dumps({f"image_{key}": path for key, path in self.pair.items()})
        contract, pair = task_contract(llm, question or self.QUESTION, context, tools or self.TOOLS, required=True)
        flow = BuildingReview(contract, pair, self.directory)
        self.assertEqual(flow.next, ("grid_inspect", pair))
        flow.observe(self.grid)
        self.assertEqual(flow.next, ("quality_inspect", pair))
        flow.observe(self.quality if quality is None else quality)
        return flow

    def uncertain(self, flow, rigid=None):
        self.assertEqual(flow.next, ("alignment_inspect_with_local_motion", self.pair))
        flow.observe(self.alignment)
        self.assertEqual(flow.next, ("alignment_verify_rigid", self.pair))
        flow.observe(self.rigid if rigid is None else rigid)
        return flow

    def test_normal_screening_keeps_unknown_geometry_and_labels_m7_delivery(self):
        flow = self.uncertain(self.start())
        self.assertEqual(flow.next, ("native_grid_verify", self.pair))
        flow.observe(self.proof)
        self.assertEqual(flow.next, ("detect_building_change", {f"image_{key}": path for key, path in self.pair.items()}))
        selected = self.directory / "mask.png"
        selected.write_bytes(b"fixture mask")
        flow.observe(dict(mask_path=str(selected)))
        self.assertEqual(flow.next[0], "review_candidates")
        decision_path = self.directory / "decision.json"
        decision = dict(disposition="retain", selected=dict(sha256=review_handoff.digest(selected)))
        decision_path.write_text(json.dumps(decision), encoding="utf-8")
        flow.observe(dict(decision=str(decision_path), candidates={}))
        self.assertEqual(flow.next[0], "stats_report")
        module7 = {kind: str(self.directory / path) for kind, path in (("json", "M7.json"), ("markdown", "M7.md"))}
        raw = {"building": dict(status="ok", scheme="tinycd", mask=str(selected), review_decision=decision,
                               pixels=dict(changed=8, valid=65536, share=8/65536), regions=dict(count=1))}
        Path(module7["json"]).write_text(json.dumps(raw), encoding="utf-8")
        Path(module7["markdown"]).write_text("Module seven measurements", encoding="utf-8")
        flow.observe(module7)
        self.assertEqual(flow.outcome, "delivered")
        self.assertEqual(flow.facts["alignment"]["status"], "unknown")
        self.assertIn(native_grid_review.TITLE, flow.summary)
        self.assertIn(native_grid_review.LIMIT, flow.summary)
        self.assertEqual(json.loads(Path(module7["json"]).read_text(encoding="utf-8")), raw)
        labeled = flow.facts["report_files"]
        row = json.loads(Path(labeled["json"]).read_text(encoding="utf-8"))["building"]
        self.assertEqual(row["pixels"], raw["building"]["pixels"])
        self.assertIsNone(row["estimate_basis"]["registration_accuracy_px"])
        self.assertIn(native_grid_review.LIMIT, Path(labeled["markdown"]).read_text(encoding="utf-8"))
        review_handoff.finalize(flow, [], self.directory / "agent_result.json")
        handoff_path = Path(flow.facts["handoff"])
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        self.assertEqual(handoff["native_grid_estimate"]["source_verification"], self.proof)
        self.assertEqual(handoff["module7_reports"]["json"]["sha256"], review_handoff.digest(module7["json"]))

    def test_failed_or_mismatched_proof_never_reaches_m5(self):
        for proof in (dict(status="not_found", reason="no_registered_source"),
                      dict(status="conflict", reason="invalid_index"),
                      dict(self.proof, inputs=dict(before=self.proof["inputs"]["after"], after=self.proof["inputs"]["before"])),
                      dict(self.proof, certifies_pixel_alignment=True)):
            with self.subTest(status=proof["status"], proof=proof.get("reason")):
                flow = self.uncertain(self.start())
                self.assertEqual(flow.next[0], "native_grid_verify")
                flow.observe(proof)
                self.assertIsNone(flow.next)
                self.assertEqual(flow.outcome, "needs_review")
                self.assertEqual(flow.facts["native_grid_verification"], proof)

    def test_replaced_input_cannot_use_previous_binding(self):
        flow = self.uncertain(self.start())
        self.assertEqual(flow.next[0], "native_grid_verify")
        Path(self.pair["after"]).write_bytes(b"replaced")
        flow.observe(self.proof)
        self.assertIsNone(flow.next)

    def test_missing_service_precision_request_or_inadequate_quality_keep_strict_path(self):
        no_source = self.TOOLS - {"native_grid_verify"}
        for flow in (self.start(tools=no_source), self.start(self.QUESTION + "请确认配准误差≤1px。"),
                     self.start(quality=dict(self.quality, images={}))):
            self.assertIsNone(self.uncertain(flow).next)
        self.assertTrue(native_grid_review.scope_allows_estimate(self.QUESTION + "排除小于16像素的小斑块。"))

    def test_measured_displacement_keeps_legacy_route(self):
        flow = self.start()
        flow.observe(dict(self.alignment, status="misaligned", reason="translation_supported_by_internal_checks"))
        self.assertEqual(flow.next[0], "alignment_register")
        findings = deepcopy(self.alignment)
        findings["local_motion_check"]["status"] = "conflict"
        flow = self.start()
        flow.observe(findings)
        self.assertIsNone(flow.next)
        flow = self.uncertain(self.start(), dict(self.rigid, status="misaligned", reason="distributed_displacement",
                                                 inputs=self.proof["inputs"]))
        self.assertIsNone(flow.next)
        self.assertIn("独立几何复核检测到错位", flow.summary)

    def test_texture_limit_requires_both_usable_inputs_and_unique_published_source(self):
        for reason in ("insufficient_texture", "ambiguous_repeated_texture"):
            for source in (self.proof, dict(status="not_found", reason="ambiguous_repeated_source_content")):
                with self.subTest(reason=reason, source=source["status"]):
                    flow = self.start()
                    flow.observe(dict(self.alignment, reason=reason))
                    self.assertEqual(flow.next[0], "native_grid_verify")
                    flow.observe(source)
                    self.assertEqual(flow.next[0] if flow.next else None,
                                     "detect_building_change" if source["status"] == "verified" else None)
        quality = dict(self.quality, heuristic_flags=["before.low_texture_or_constant"])
        self.assertIsNone(self.start(quality=quality).next)

    def test_quality_warning_requires_eligible_corroboration(self):
        flags = ["after.low_laplacian_variance_screening"]
        quality = dict(self.quality, heuristic_flags=flags)
        self.assertIsNone(native_grid_review.usable_quality(quality, None))
        support = dict(flags=flags, method="crete_blur_effect_11", accepted=True)
        result = native_grid_review.usable_quality(quality, support)
        self.assertEqual(result["flags"], flags)
        self.assertEqual(result["corroboration"], support)
        unusable = ["after.many_255_channels"]
        self.assertIsNone(native_grid_review.usable_quality(dict(quality, heuristic_flags=unusable),
                                                           dict(support, flags=unusable)))

    def test_real_mcp_adapter_uses_pinned_index_and_ordered_pixels(self):
        from contextlib import closing
        import numpy as np
        import rasterio
        from agent_framework.mcp_bridge import MCPBridge
        from mcp_services.native_grid.native_grid import ANCHOR, STRIDE, pixels_sha256

        rng = np.random.default_rng(41)
        parents = [rng.integers(0, 256, (300, 300, 3), dtype=np.uint8) for _ in range(2)]
        parent_paths = [self.directory / f"parent_{i}.png" for i in range(len(parents))]
        x, y = 23, 44
        crops = [parent[y:y+256, x:x+256].copy() for parent in parents]
        for image, path in zip([*parents, *crops], [*parent_paths, *self.pair.values()]):
            height, width, bands = image.shape
            with rasterio.open(path, "w", driver="PNG", width=width, height=height, count=bands, dtype="uint8") as ds:
                ds.write(image.transpose(2, 0, 1))
        index = self.directory / "trusted.sqlite"
        with closing(sqlite3.connect(index)) as db:
            db.executescript("""
                PRAGMA user_version=1;
                CREATE TABLE scenes(id INTEGER PRIMARY KEY, source TEXT, product TEXT, width INTEGER, height INTEGER,
                    before_path TEXT, after_path TEXT, before_sha TEXT, after_sha TEXT);
                CREATE TABLE tiles(before TEXT, after TEXT, scene INTEGER, x INTEGER, y INTEGER);
                CREATE TABLE anchors(role INTEGER, digest TEXT, scene INTEGER, x INTEGER, y INTEGER);
            """)
            db.execute("INSERT INTO scenes VALUES(1,?,?,?,?,?,?,?,?)", (
                json.dumps(self.proof["source"]), json.dumps(self.proof["native_product"]), 300, 300,
                *(path.name for path in parent_paths), *(review_handoff.digest(path) for path in parent_paths)))
            db.execute("INSERT INTO tiles VALUES(?,?,1,?,?)", (*(pixels_sha256(crop) for crop in crops), x, y))
            db.executemany("INSERT INTO anchors VALUES(?,?,1,?,?)", (
                (role, pixels_sha256(parent[sy:sy+ANCHOR, sx:sx+ANCHOR]), sx, sy)
                for role, parent in enumerate(parents)
                for sy in range(0, parent.shape[0]-ANCHOR+1, STRIDE)
                for sx in range(0, parent.shape[1]-ANCHOR+1, STRIDE)))
            db.commit()
        spec = dict(command=sys.executable, args=[str(ROOT / "mcp_services" / "native_grid" / "server.py")],
                    env=dict(RS_NATIVE_GRID_INDEX=str(index), RS_NATIVE_GRID_SHA256=review_handoff.digest(index),
                             RS_NATIVE_GRID_PARENT_CACHE=str(self.directory), PYTHONDONTWRITEBYTECODE="1"))
        bridge = MCPBridge({"native_grid": spec}, self.directory / "calls", startup_timeout=20, tool_timeout=20)
        self.assertEqual(set(bridge.discover()), {"native_grid_verify"}, bridge.discovery_errors)
        actual = bridge.invoke("native_grid_verify", self.pair)
        self.assertTrue(actual["ok"], actual)
        self.assertTrue(native_grid_review.verified_source(actual["result"], native_grid_review.fingerprints(self.pair)), actual)
        self.assertEqual(actual["result"]["window"], [x, y, x+256, y+256])
        reversed_pair = dict(before=self.pair["after"], after=self.pair["before"])
        self.assertEqual(bridge.invoke("native_grid_verify", reversed_pair)["result"]["status"], "conflict")
        repeated = {}
        for role, value in (("before", 22), ("after", 133)):
            path = self.directory / f"repeated_{role}.png"
            with rasterio.open(path, "w", driver="PNG", width=256, height=256, count=3, dtype="uint8") as ds:
                ds.write(np.full((3, 256, 256), value, dtype="uint8"))
            repeated[role] = str(path)
        observed = bridge.invoke("native_grid_verify", repeated)["result"]
        self.assertEqual((observed["status"], observed["reason"]), ("not_found", "ambiguous_repeated_source_content"))
        spec["env"]["RS_NATIVE_GRID_SHA256"] = "0"*64
        self.assertEqual(bridge.invoke("native_grid_verify", self.pair)["result"]["status"], "conflict")


if __name__ == "__main__":
    unittest.main()
