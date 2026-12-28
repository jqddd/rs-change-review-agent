"""Standard-library checks with synthetic inputs. Run from any working directory."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce import cm, risk, verify_optional, recount, goal_panel
from priority import Candidate, ReviewItem, bin_number, evaluate, index, orders, prior


def request(product, goal, state):
    good = product and goal
    return dict(task="demo", question="demo", has_product=str(product), correct_task=str(goal),
                correct_delivery=str(good), correct_goal=str(goal), automatic=str(good and state == "completed"),
                binary_available=str(product), status=state, eligible="1", mcps="1", model_calls="1",
                part="rules", selected="tool")


def plan(position, profile, history=0):
    return dict(position=position, profile=profile, old=1 + history, first=int(position == profile),
                history=history, defer=0, prev_delivery=1, new_delivery=1, same_op=1, same_tool=1,
                same_state=1, reason_text_diff=0, mask_pairs=1, same_masks=1, map_pairs=1, same_maps=1)


class Scoring(unittest.TestCase):
    def test_equal_tasks_not_equal_sources(self):
        groups = {"forest": {"f1": 0.4}, "forest480": {"f1": 1.0}, "road": {"f1": 0.9}}
        score = cm.by_target(groups)
        self.assertAlmostEqual(score["森林"], 0.7)
        self.assertAlmostEqual(cm.mean(score.values()), 0.8)

    def test_pixel_pooling(self):
        pooled = cm.plus([(1, 0, 0, 1), (0, 1, 5, 0)])
        self.assertEqual(cm.f1(pooled), 0.25)
        self.assertIsNone(cm.f1((0, 2, 0, 0)))

    def test_any_positive_pixel_in_empty_pair(self):
        inputs = [(0, 1, 0, 9), (0, 0, 0, 10), (2, 3, 1, 4)]
        data = {i: {"pos": a + c, "domain": "forest", "masks": {"agent": (a, b, c, d)}}
                for i, (a, b, c, d) in enumerate(inputs)}
        output = risk(data, "agent")
        self.assertEqual((output["empty"], output["empty_alerts"]), (2, 1))
        self.assertEqual(output["pixels"]["fp"], 4)
        self.assertEqual(output["nonempty_fp_pixels"], 3)

    def test_delivery_and_review(self):
        rows = [request(True, True, "completed"), request(True, True, "needs_review"),
                request(True, False, "completed"), request(False, False, "needs_input")]
        counts = goal_panel(rows)
        self.assertEqual([counts[k] for k in ("delivered", "automatic", "review", "wrong", "no_product")],
                         [2, 1, 1, 1, 1])

    def test_manifest_rejects_tampering(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "counts.csv").write_text("changed")
            (root / "evidence.json").write_text(json.dumps({"counts": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "Changed evidence"):
                verify_optional(root, ["counts"])

    def test_planning_reuses_first_only(self):
        costs = recount([plan(1, 1), plan(2, 1, history=1), plan(3, 3)])
        self.assertEqual((costs["old"], costs["first"], costs["history"]), (4, 2, 1))
        self.assertEqual(costs["same_masks"], 3)
        with self.assertRaises(ValueError):
            recount([plan(1, 2)])

    def test_cannot_count_a_deferred_call_as_saved(self):
        row = plan(1, 1)
        row.update(old=2, defer=1)
        with self.assertRaisesRegex(ValueError, "deferral"):
            recount([row])


class Priority(unittest.TestCase):
    def test_inclusive_bins(self):
        self.assertEqual([bin_number(i, 1000) for i in (1, 2, 10, 50, 200, 201)], [0, 1, 1, 2, 3, 4])

    def test_stable_area_fraction_without_removal(self):
        items = [ReviewItem(False, 1, 20), ReviewItem(True, 2, 10), ReviewItem(True, 1, 5)]
        group = {i: Candidate(str(i), "x", v) for i, v in enumerate(items)}
        order = orders(group, {("x", b): 0.1 for b in range(5)})
        self.assertEqual(order["flag_area"], [1, 2, 0])
        self.assertEqual(order["area"], [0, 1, 2])
        self.assertEqual(sorted(order["old_learned"]), [0, 1, 2])

    def test_labels_cannot_reorder_review(self):
        def batch(first_empty):
            a, b = ((0, 1, 0), (1, 0, 0)) if first_empty else ((1, 0, 0), (0, 1, 0))
            return [("a", "forest", "p", 1, 10, True, True, *a),
                    ("b", "forest", "q", 1, 10, False, True, *b)]
        self.assertEqual(evaluate(batch(True), prior({}), 0)[1], evaluate(batch(False), prior({}), 0)[1])

    def test_non_candidates_and_duplicates(self):
        for pixels in (0, 100):
            with self.assertRaises(ValueError):
                ReviewItem(True, pixels, 100)
        with self.assertRaises(ValueError):
            index([{"id": "a"}, {"id": "a"}])


if __name__ == "__main__":
    unittest.main()
