import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_framework.review_handoff import digest, finalize, review_hashes


class ReviewHandoffTests(unittest.TestCase):
    def delivered_fixture(self,root):
        folder = root/"package"
        folder.mkdir()
        names = ("initial.png","candidate.png","disagree.png","original.png","horizontal.png",
                 "vertical.png","both.png","stats.json","stats.md")
        files = {name:root/name for name in names}
        files["final.png"] = folder/"mask.png"
        for name,path in files.items():
            path.write_bytes(name.encode())
        initial=files["initial.png"]
        reports = {key:dict(path=str(files[name]),sha256=digest(files[name]))
                   for key,name in (("json","stats.json"),("markdown","stats.md"))}
        comparison = dict(candidate=str(files["candidate.png"]),candidate_sha256=digest(files["candidate.png"]),
                          disagreement_mask=str(files["disagree.png"]),disagreement_sha256=digest(files["disagree.png"]),
                          views=[dict(view=n,mask_path=str(files[n+".png"]),sha256=digest(files[n+".png"]))
                                 for n in ("original","horizontal","vertical","both")])
        hand = folder/"handoff.json"
        manifest = dict(mask="mask.png",mask_sha256=digest(files["final.png"]),reports=reports)
        review = Mock(directory=root,contract={"backend":"fotbcd"},outcome="delivered",
                      facts=dict(initial_mask=str(initial),initial_mask_sha256=digest(initial),view_review=comparison,
                                 handoff_draft=dict(path=str(hand),manifest=manifest)))
        return files,review,hand

    def test_archived_reports_masks_and_each_view_are_verified_before_publication(self):
        for asset in ("initial.png","final.png","candidate.png","disagree.png","original.png",
                      "horizontal.png","vertical.png","both.png","stats.json","stats.md"):
            for mutation in ("replace","remove"):
                with self.subTest(asset=asset,mutation=mutation), TemporaryDirectory() as temp:
                    root = Path(temp)
                    files,review,hand = self.delivered_fixture(root)
                    if mutation=="replace":
                        files[asset].write_bytes(b"tampered")
                    else:
                        files[asset].unlink()
                    with self.assertRaises((ValueError,FileNotFoundError)):
                        finalize(review,[],root/"turn.json")
                    self.assertFalse(hand.exists())
                    self.assertNotIn("handoff",review.facts)

    def test_intact_archive_publishes_all_files(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            _,review,hand=self.delivered_fixture(root)
            finalize(review,[],root/"turn.json")
            data=json.loads(hand.read_text(encoding="utf8"))
            for item in data["reports"].values():
                self.assertEqual(digest(hand.parent/item["local_path"]),item["sha256"])
            for item in data["fixed_model_view_review"]["view_artifacts"]:
                self.assertEqual(digest(hand.parent/item["path"]),item["sha256"])

    def test_module_six_report_decision_and_supplement_are_bound_to_observation(self):
        for label in ("report","decision","disagreement.png","entropy_bits.npy"):
            with self.subTest(label=label),TemporaryDirectory() as temp:
                root=Path(temp)
                _,review,hand=self.delivered_fixture(root)
                m6={"request":{"mask":{"path":"initial.png"}},"size":16,"regions":[]}
                paths={name:root/name for name in ("report","decision","disagreement.png","entropy_bits.npy")}
                for name,path in paths.items():
                    path.write_text(json.dumps(m6) if name=="report" else name,encoding="utf8")
                call=dict(tool="review_candidates",ok=True,arguments={"peer":{"path":"peer"},"probability":"prob"},
                          result={"report":str(paths["report"]),"decision":str(paths["decision"])})
                call["review_hashes"]=review_hashes(call)
                paths[label].write_text(json.dumps({**m6,"size":64}) if label=="report" else "changed",encoding="utf8")
                with self.assertRaises(ValueError):
                    finalize(review,[call],root/"turn.json")
                self.assertFalse(hand.exists())

    def test_requested_module_six_asset_absent_at_receipt_or_publication(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            _,review,hand=self.delivered_fixture(root)
            report=root/"m6.json"
            report.write_text(json.dumps(dict(request={"mask":{"path":"v0"}},regions=[],size=16)),encoding="utf8")
            call=dict(tool="review_candidates",ok=True,arguments={"peer":{"path":"peer"}},
                      result={"report":str(report),"decision":str(report)})
            with self.assertRaises(FileNotFoundError):
                review_hashes(call)
            peer=root/"disagreement.png"
            peer.write_bytes(b"signed by M6")
            call["review_hashes"]=review_hashes(call)
            peer.unlink()
            with self.assertRaises(FileNotFoundError):
                finalize(review,[call],root/"turn.json")
            self.assertFalse(hand.exists())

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

    def test_unverified_source_before_alignment_has_an_auditable_handoff(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            review = Mock(directory=root, contract={"backend": "fotbcd"}, outcome="needs_review",
                          facts={"stop_reason": "unverified source", "inputs": {"before": "A", "after": "B"},
                                 "native_grid_verification": {"status": "not_verified"}})
            finalize(review, [], root)
            hand = json.loads(Path(review.facts["manual_handoff"]).read_text(encoding="utf8"))
            self.assertEqual(hand["geometry_assessment"]["status"], "not_assessed")
            self.assertEqual(hand["native_grid_verification"]["status"], "not_verified")

    def test_copies_v0_and_region_evidence_for_human_review(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            initial = root/"initial.png"
            initial.write_bytes(b"test mask")
            source = root/"m6.json"
            source.write_text(json.dumps(dict(request={"mask":{"path":str(initial)}},size=16,
                regions=[dict(id=1,area=4,bbox=[1,2,3,4],below_size=True)])),encoding="utf8")
            review=Mock(directory=root,contract={"backend":"tinycd"},outcome="needs_review",
                        facts={"initial_mask":str(initial),"initial_mask_sha256":digest(initial),"stop_reason":"需核对"})
            call=dict(tool="review_candidates",ok=True,arguments={"fully_valid":True},
                      result={"report":str(source),"decision":str(source),"valid_pixels":65536})
            call["review_hashes"]=review_hashes(call)
            (source.parent/"disagreement.png").write_bytes(b"unrelated file added after the tool returned")
            (source.parent/"entropy_bits.npy").write_bytes(b"unrelated file")
            summary=finalize(review,[call],root)
            path=Path(review.facts["manual_handoff"])
            hand=json.loads(path.read_text(encoding="utf8"))
            self.assertEqual((path.parent/hand["versions"]["v0"]["path"]).read_bytes(),b"test mask")
            self.assertIsNone(hand["versions"]["final"])
            self.assertIn("[1, 2, 3, 4]",summary)
            layer=hand["region_evidence"]["reviews"][0]
            self.assertNotIn("disagreement",layer)
            self.assertNotIn("entropy_bits",layer)
            self.assertFalse((path.parent/"review_1_disagreement.png").exists())
            self.assertTrue((path.parent/layer["report"]["path"]).is_file())
            self.assertTrue(layer["regions"][0]["reasons"])
