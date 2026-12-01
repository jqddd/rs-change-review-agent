import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_framework.review_handoff import finalize


class ReviewHandoffTests(unittest.TestCase):
    def test_no_inference_no_unmeasured_counts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            review = Mock(directory=root, contract={"backend":"tinycd"},outcome="needs_review",
                          facts={"stop_reason":"无法确认对齐","inputs":{"before":"A","after":"B"}})
            calls=[dict(tool="grid_inspect",ok=True,result={"before":{"width":256,"height":256}})]
            summary=finalize(review,calls,root)
            hand=json.loads(Path(review.facts["manual_handoff"]).read_text(encoding="utf8"))
            self.assertIsNone(hand["versions"]["v0"])
            self.assertIsNone(hand["versions"]["final"])
            self.assertIsNone(hand["coverage"]["valid_pixels"])
            self.assertEqual(hand["coverage"]["total_pixels"],65536)
            self.assertEqual(hand["region_evidence"]["status"],"not_assessed")
            self.assertNotIn("handoff",review.facts)
            self.assertIn("下一步",summary)

    def test_copies_v0_and_region_evidence_for_human_review(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            initial = root/"initial.png"
            initial.write_bytes(b"test mask")
            source = root/"m6.json"
            source.write_text(json.dumps(dict(request={"mask":{"path":str(initial)}},size=16,
                regions=[dict(id=1,area=4,bbox=[1,2,3,4],below_size=True)])),encoding="utf8")
            review=Mock(directory=root,contract={"backend":"tinycd"},outcome="needs_review",
                        facts={"initial_mask":str(initial),"stop_reason":"需核对"})
            call=dict(tool="review_candidates",ok=True,arguments={"fully_valid":True},
                      result={"report":str(source),"valid_pixels":65536})
            summary=finalize(review,[call],root)
            path=Path(review.facts["manual_handoff"])
            hand=json.loads(path.read_text(encoding="utf8"))
            self.assertEqual((path.parent/hand["versions"]["v0"]["path"]).read_bytes(),b"test mask")
            self.assertIsNone(hand["versions"]["final"])
            self.assertIn("[1, 2, 3, 4]",summary)
            layer=hand["region_evidence"]["reviews"][0]
            self.assertTrue((path.parent/layer["report"]["path"]).is_file())
            self.assertTrue(layer["regions"][0]["reasons"])
