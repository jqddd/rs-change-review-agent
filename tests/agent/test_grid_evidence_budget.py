import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from agent_framework import grid_review


class GridEvidenceBudgetTests(unittest.TestCase):
    def test_extra_check_reserves_remaining_detection_and_report_calls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pair = {name: str(root / (name + ".png")) for name in ("before", "after")}
            grid = {name: dict(width=1024, height=256, crs=None, bands=3, dtype=["uint8"]*3)
                    for name in pair}
            grid["same_grid_metadata"] = True
            contract = dict(grid_supported=True, backend="tinycd", mask_policy="retain",
                            alignment_tool="alignment_inspect_with_local_motion",
                            grid_budget=14, alignment_quote="已确认原始网格", rigid_verifier_available=True)
            review = SimpleNamespace(facts={}, contract=contract, directory=root, stop=Mock())
            run = grid_review.run(review, grid, pair)
            name, args = next(run)
            self.assertEqual(name, "grid_tile")
            output = Path(args["out"])
            output.mkdir()
            manifest = output / "manifest.json"
            windows = [dict(id=f"y0_x{x}", x=x, y=0, w=256, h=256, padded=False, valid_pixels=65536)
                       for x in range(0, 1024, 256)]
            manifest.write_text(json.dumps(dict(sources=list(pair.values()), size=256, tiles=windows)),
                                encoding="utf-8")
            self.assertEqual(run.send({"manifest": str(manifest)})[0], "quality_inspect")
            self.assertEqual(run.send({"heuristic_flags": []})[0], "alignment_inspect_with_local_motion")
            with self.assertRaises(StopIteration):
                run.send({"status": "unknown", "reason": "weak_or_ambiguous_phase_peak",
                          "local_motion_check": {"status":"no_verified_displacement","method":"reciprocal_local_motion_v1"}})
            self.assertIn("预算", review.stop.call_args.args[0])
            self.assertEqual(review.facts["inferred_pixels"], 0)
