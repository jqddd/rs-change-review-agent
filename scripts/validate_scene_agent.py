"""Exercise Scene C graph branches through real Lagent observations, offline."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.lagent_agent import run_agent
from agent_framework.mcp_bridge import MCPBridge, load_services

SAMPLE = ROOT / "algorithms/bit/samples"
A, B = (str(SAMPLE / period / "test_77_0512_0256.png") for period in ("A", "B"))
SCENE = "pair_grid,quality_registration,preprocess,scene_tinycd,change_review,change_statistics"


class Replay:
    """Send each actual ReAct observation back into the test case generator."""
    def __init__(self, steps):
        self.steps = steps

    def chat(self, messages):
        reply = messages[-1]["content"]
        observation = None
        if messages[-1]["role"] == "system" and reply.startswith("Response:"):
            observation = reply.removeprefix("Response:").strip()
            try:
                observation = json.loads(observation)
            except json.JSONDecodeError:
                pass  # Tool failures arrive as text.
        try:
            name, args = self.steps.send(observation)
        except StopIteration as end:
            return "Final Answer: " + json.dumps(end.value, ensure_ascii=False)
        return f"Action: {name}\nAction Input: {json.dumps(args)}"


def pair(after=B):
    return {"before": A, "after": after}


def measure(mask, **kwargs):
    return "stats_measure", dict(scene="building", scheme="tinycd", mask=mask,
                                 metrics=["pixels", "regions", "area_m2"], **kwargs)


def baseline(folder):
    grid = yield "grid_inspect", pair()
    assert grid["same_grid_metadata"]
    quality = yield "quality_inspect", pair()
    alignment = yield "alignment_inspect", pair()
    # The reference fixture has independently established pixel correspondence.
    result = yield "detect_building_change", dict(image_before=A, image_after=B)
    mask = result["mask_path"]
    assert result["changed_pixels"] == 11916
    descriptor = {"path": mask, "foreground": 1}
    review = yield "review_candidates", dict(mask=descriptor, fully_valid=True, methods=["remove_specks"])
    candidate = review["candidates"]["remove_specks"]
    assert candidate["removed"] == 13 and not review["applied"]
    original = (yield measure(mask, fully_valid=True))["building"]
    assert original["pixels"] == dict(changed=11916, valid=65536, share=11916/65536)
    assert original["regions"]["sizes"] == [11860, 43, 13]
    assert original["area_m2"]["status"] == "missing_scale"
    evidence = yield "review_flip_evidence", dict(**pair(), out=str(folder / "flip"))
    checked = yield "review_candidates", dict(mask=descriptor, fully_valid=True, methods=["remove_specks"],
        probability=evidence["probability"], peer=dict(path=evidence["peer"], foreground=1))
    details = json.loads(Path(checked["report"]).read_text())
    assert "peer_agreement" in details and "mean_entropy_bits" in details["regions"][0]
    # Exercise explicit candidate acceptance as a separate, controlled policy.
    accepted = str(Path(checked["folder"]) / checked["candidates"]["remove_specks"]["mask"])
    final = (yield measure(accepted, fully_valid=True))["building"]
    assert final["pixels"]["changed"] == 11903 and final["regions"]["count"] == 2
    return dict(quality=quality["assessment"], alignment=alignment["status"],
                baseline=original, controlled_candidate=final, evidence=checked["report"])


def grid_roundtrip(folder):
    tiled = yield "grid_tile", dict(**pair(), out=str(folder/"tiles"), pixel_aligned=True)
    predictions = yield "grid_predict_tiles", dict(manifest=tiled["manifest"], out=str(folder/"pred"))
    restored = yield "grid_restore", dict(manifest=tiled["manifest"], predictions=predictions["predictions"],
                                          out=str(folder/"restored.tif"))
    final = (yield measure(restored["mask"]))["building"]
    assert final["pixels"]["changed"] == 11916 and final["pixels"]["valid"] == 65536
    return final


def skipped_edge_tile(folder):
    # The 320x256 fixture contains one full tile and one 64px-wide padded tile.
    source = str(folder.parent/"wide.png")
    inputs = dict(before=source, after=source)
    grid = yield "grid_inspect", inputs
    assert grid["same_grid_metadata"] and grid["before"]["width"] == 320
    tiled = yield "grid_tile", dict(**inputs, out=str(folder/"tiles"), pixel_aligned=True)
    predictions = yield "grid_predict_tiles", dict(manifest=tiled["manifest"], out=str(folder/"pred"))
    restored = yield "grid_restore", dict(manifest=tiled["manifest"], predictions=predictions["predictions"],
                                          out=str(folder/"restored.tif"))
    final = (yield measure(restored["mask"]))["building"]
    assert final["pixels"] == dict(changed=0, valid=65536, share=0.0)
    coverage = json.loads(Path(predictions["coverage"]).read_text())
    assert [(t["status"], t["reason"]) for t in coverage["tiles"]] == [("detected", None), ("skipped", "padding")]
    return dict(coverage=coverage, result=final)


def mask_update_delivery(folder):
    # Explicit user policy in this fixture excludes regions below 16 pixels.
    result = yield "detect_building_change", dict(image_before=A, image_after=B)
    original = result["mask_path"]
    request = dict(mask=dict(path=original, foreground=1), fully_valid=True,
                   methods=["remove_specks"], size=16)
    review = yield "review_candidates", request
    candidate = review["candidates"]["remove_specks"]
    assert candidate["removed"] == 13 and not review["applied"]
    selected = str(Path(review["folder"])/candidate["mask"])
    repeated = yield "review_candidates", {**request, "mask": dict(path=selected, foreground=1)}
    assert repeated["region_count"] == 2 and repeated["candidates"]["remove_specks"]["edits"] == 0
    files = yield "stats_report", dict(request=dict(questions={"building":["pixels","regions"]},
        inputs={"building":dict(mask=selected, scheme="tinycd", fully_valid=True)}))
    row = json.loads(Path(files["json"]).read_text(encoding="utf-8"))["building"]
    assert row["mask"] == selected and row["pixels"]["changed"] == 11903
    assert row["regions"]["sizes"] == [11860,43]
    return dict(original=original, review=review["report"], second_review=repeated["report"], final=files)


def mask_human_review(folder):
    result = yield "detect_building_change", dict(image_before=A, image_after=B)
    request = dict(mask=dict(path=result["mask_path"], foreground=1), fully_valid=True, methods=["remove_specks"])
    first = yield "review_candidates", request
    assert first["candidates"]["remove_specks"]["edits"] > 0
    evidence = yield "review_flip_evidence", dict(**pair(), out=str(folder/"supplemental"))
    second = yield "review_candidates", dict(**request, probability=evidence["probability"],
                                              peer=dict(path=evidence["peer"], foreground=1))
    assert not second["applied"] and second["candidates"]["remove_specks"]["quality"] == "unverified"
    diagnostics = json.loads(Path(second["report"]).read_text(encoding="utf-8"))
    assert "peer_agreement" in diagnostics and diagnostics["regions"]
    return dict(outcome="human_review", retained=result["mask_path"], uncertain_regions=second["report"])


def repair(folder):
    dim = str(folder.parent/"dark.png")
    quality = yield "quality_inspect", pair(dim)
    assert quality["heuristic_flags"]
    fixed = yield "repair_match", dict(reference=A, source=dim)
    recheck = yield "quality_inspect", pair(fixed["image"])
    align = yield "alignment_inspect", pair(fixed["image"])
    assert align["status"] == "aligned"
    result = yield "detect_building_change", dict(image_before=A, image_after=fixed["image"])
    final = yield measure(result["mask_path"], fully_valid=True)
    assert not recheck["heuristic_flags"] and final["building"]["pixels"]["changed"] == 0
    assert final["building"]["regions"]["count"] == 0
    return dict(before=quality["heuristic_flags"], after=recheck["heuristic_flags"], result=final)


def registration(folder):
    inputs = pair(str(folder.parent/"shift.png"))
    issue = yield "alignment_inspect", inputs
    assert issue["status"] == "misaligned"
    fixed = yield "alignment_register", inputs
    assert fixed["status"] == "registered" and Path(fixed["valid_mask"]).is_file()
    assert 0 < fixed["coverage"]["valid_pixels"] < fixed["coverage"]["total_pixels"]
    aligned = fixed["aligned_image"]
    rejected = yield "detect_building_change", dict(image_before=A, image_after=aligned)
    assert isinstance(rejected, str) and "Partially valid registration" in rejected
    rejected = yield "grid_tile", dict(**pair(aligned), out=str(folder/"tiles"), pixel_aligned=True)
    assert isinstance(rejected, str) and "Partially valid registration" in rejected
    # A byte-for-byte copy keeps the marker even without its sidecar.
    copy = str(folder/"renamed.png")
    shutil.copyfile(aligned, copy)
    rejected = yield "repair_match", dict(reference=A, source=copy)
    assert isinstance(rejected, str) and "Partially valid registration" in rejected
    # Historical output had only the sibling valid.png, no embedded marker.
    legacy = str(folder/"aligned.png")
    shutil.copyfile(A, legacy)
    shutil.copyfile(fixed["valid_mask"], folder/"valid.png")
    rejected = yield "detect_building_change", dict(image_before=A, image_after=legacy)
    assert isinstance(rejected, str) and "does not establish full tile coverage" in rejected
    return dict(outcome="partial_valid_requires_retile_or_review", valid=fixed["valid_mask"])


def insufficient(folder):
    blank = str(folder.parent/"flat.png")
    inputs = dict(before=blank, after=blank)
    issue = yield "alignment_inspect", inputs
    assert issue["status"] == "unknown"
    return dict(outcome="human_review", reason=issue["reason"])


def refused(folder):
    issue = yield "alignment_register", pair(str(folder.parent/"large_shift.png"))
    assert issue["status"] == "refused" and issue["aligned_image"] is None
    return dict(outcome="stop_registration", reason=issue["reason"])


def repair_failure(folder):
    issue = yield "quality_inspect", pair(str(folder.parent/"dark.png"))
    assert issue["heuristic_flags"]
    reply = yield "repair_match", dict(reference=A, source=str(folder.parent/"coverage.png"))
    assert isinstance(reply, str) and "RGB" in reply
    return dict(outcome="stop_repair_failed", error=reply)


def partial_coverage(folder):
    # Supply a binary fixture with positives in both valid and invalid halves.
    mask = str(folder.parent/"positive.png")
    valid = str(folder.parent/"coverage.png")
    review = yield "review_candidates", dict(mask=dict(path=mask, foreground=1), methods=[],
                                            valid=dict(path=valid, foreground=1))
    final = (yield measure(mask, valid_mask=valid))["building"]
    assert final["pixels"] == dict(changed=32768, valid=32768, share=1.0)
    assert review["valid_pixels"] == 32768 and final["regions"]["sizes"] == [32768]
    return final


def failure(folder):
    reply = yield "detect_building_change", dict(image_before=A, image_after=str(folder/"missing.png"))
    assert isinstance(reply, str) and "not found" in reply.lower()
    return dict(outcome="request_missing_input")


def budget(folder):
    grid = yield "grid_inspect", pair()
    assert grid["same_grid_metadata"]
    reply = yield "quality_inspect", pair()
    assert "budget exhausted" in reply
    return dict(outcome="stop_budget")


def accept(folder):
    inputs = pair(A)
    grid = yield "grid_inspect", inputs
    quality = yield "quality_inspect", inputs
    alignment = yield "alignment_inspect", inputs
    assert grid["same_grid_metadata"] and not quality["heuristic_flags"]
    assert alignment["status"] == "aligned"
    result = yield "detect_building_change", dict(image_before=A, image_after=A)
    review = yield "review_candidates", dict(mask=dict(path=result["mask_path"], foreground=1),
                                            methods=[], fully_valid=True)
    assert review["region_count"] == 0 and not review["applied"]
    final = (yield measure(result["mask_path"], fully_valid=True))["building"]
    assert final["pixels"]["changed"] == 0 and final["regions"]["count"] == 0
    return final


def alternative(folder):
    inputs = dict(image_before=A, image_after=B)
    original = yield "detect_building_change", inputs
    peer = yield "bit_detect_building_change", inputs
    result = yield "review_candidates", dict(mask=dict(path=original["mask_path"], foreground=1),
        peer=dict(path=peer["mask_path"], foreground=1), methods=[], fully_valid=True)
    report = json.loads(Path(result["report"]).read_text())
    assert "peer_agreement" in report and not result["applied"]
    return dict(outcome="retain_baseline_pending_independent_evidence", agreement=report["peer_agreement"])


def library_delivery(folder):
    result = yield "rs_tinycd_detect_buildings", dict(image_before=A, image_after=B)
    mask = next(item["path"] for item in result["artifacts"] if item["kind"] == "mask_label")
    review = yield "review_candidates", dict(mask=dict(path=mask, foreground=1), methods=[], fully_valid=True)
    assert not review["applied"]
    request = dict(questions={"building": ["pixels", "regions"]},
                   inputs={"building": dict(mask=mask, scheme="tinycd", fully_valid=True)})
    files = yield "stats_report", dict(request=request)
    final = json.loads(Path(files["json"]).read_text(encoding="utf-8"))["building"]
    assert final["mask"] == mask and final["pixels"]["changed"] == result["diagnostics"]["changed_pixels"]
    assert final["pixels"]["valid"] == result["diagnostics"]["total_pixels"] == 65536
    assert final["regions"]["count"] == 3 and "18.18%" in Path(files["markdown"]).read_text(encoding="utf-8")
    return files


CASES = (baseline, grid_roundtrip, repair, registration, insufficient, refused, failure, budget,
         accept, alternative, library_delivery, repair_failure, partial_coverage)
ROUTE_EXTRAS = (skipped_edge_tile, mask_update_delivery, mask_human_review)
MODULE_CASES = tuple(case for case in CASES if case not in (alternative, library_delivery)) + ROUTE_EXTRAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", nargs="+", choices=[case.__name__ for case in (*CASES, *ROUTE_EXTRAS)])
    selection.add_argument("--module-routes", action="store_true", help="Fixed TinyCD, module handoffs only")
    args = parser.parse_args()
    cases = MODULE_CASES if args.module_routes else CASES
    if args.cases:
        cases = [case for case in (*CASES, *ROUTE_EXTRAS) if case.__name__ in args.cases]
    selection = SCENE
    if alternative in cases:
        selection += ",bit"
    if library_delivery in cases:
        selection += ",tinycd"
    services = load_services(args.config, selection)
    folder = ROOT/"outputs/mcp-scene-tests"/(datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid4().hex[:6])
    discovery = MCPBridge(services, folder)
    catalog = discovery.discover()
    if discovery.discovery_errors:
        raise RuntimeError(discovery.discovery_errors)
    # Generate controlled RGB fixtures in the imaging environment.
    fixture = """from PIL import Image, ImageChops, ImageEnhance
from pathlib import Path
import sys
a = Image.open(sys.argv[1])
d = Path(sys.argv[2])
wide = Image.new('RGB', (320, 256))
wide.paste(a)
wide.paste(a.crop((0,0,64,256)), (256,0))
wide.save(d/'wide.png')
ImageChops.offset(a, 4, 2).save(d/'shift.png')
ImageChops.offset(a, 32, 0).save(d/'large_shift.png')
ImageEnhance.Brightness(a).enhance(0.22).save(d/'dark.png')
Image.new('RGB', a.size).save(d/'flat.png')
coverage = Image.new('L', a.size)
coverage.paste(1, (0, 0, 128, 256))
coverage.save(d/'coverage.png')
Image.new('L', a.size, 1).save(d/'positive.png')
"""
    subprocess.run([services["pair_grid"]["command"], "-c", fixture, A, str(folder)], check=True)
    summary = {}
    for case in cases:
        bridge = MCPBridge(services, folder/case.__name__)
        bridge.tools = catalog
        report = run_agent(case.__name__, Replay(case(bridge.run_dir)), bridge,
            max_calls=1 if case is budget else 16, max_turns=20, require_report=case in (library_delivery, mask_update_delivery))
        summary[case.__name__] = {"status": report["status"], "error": report.get("error"),
                                  "answer": report["response"]}
        print(case.__name__, report["status"], report.get("error", ""), flush=True)
        (folder/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(folder/"summary.json")
    return int(any(row["status"] != "completed" for row in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
