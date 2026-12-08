"""Smoke-test newly integrated Scene C tools with real MCP, without scoring model accuracy."""
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from agent_framework.mcp_bridge import MCPBridge, load_services

DETECTORS = ("rs_snunet_c16_detect_buildings", "rs_snunet_cdd_detect_changes",
             "rs_ddpm_cd_detect_buildings", "rs_bit_detect_buildings", "rs_changeformer_levir_detect_buildings",
             "rs_mci_detect_semantic_changes", "rs_mci_describe_changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("scene", "detectors", "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--detector", choices=DETECTORS, action="append")
    args = parser.parse_args()
    run = ROOT / "outputs/mcp-scene-integration" / uuid4().hex[:10]
    selected = {"scene": "scene_review,tinycd", "detectors": "mci_road,snunet,ddpm_cd,bit,changeformer_levir",
                "all": "all"}[args.part]
    bridge = MCPBridge(load_services(ROOT / "configs/agent/services.json", selected), run,
                       device=args.device, startup_timeout=55, tool_timeout=600)
    bridge.discover()
    if bridge.discovery_errors:
        raise RuntimeError(bridge.discovery_errors)
    out = run / "artifacts"
    checks = {}

    def call(tool, **parameters):
        result = bridge.invoke(tool, {"output_dir": str(out), **parameters})
        checks[tool] = result["ok"]
        print(f"{tool}: {'OK' if result['ok'] else result['error']}", flush=True)
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result["result"]

    def path(result, kind):
        return next(item["path"] for item in result["artifacts"] if item["kind"] == kind)

    real = ROOT / "Multi_change/demo_images"
    pair = {"image_before": str(real / "A.png"), "image_after": str(real / "B.png")}
    if args.part != "detectors":
        inputs = run / "fixtures"
        inputs.mkdir()
        pixels = np.random.default_rng(12).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        after = np.roll(pixels, (4, 4), axis=(0, 1))
        for name, image in (("a", pixels), ("b", after), ("wide", np.pad(pixels, ((0, 0), (0, 128), (0, 0))))):
            Image.fromarray(image).save(inputs / f"{name}.png")
        a, b, wide = [str(inputs / f"{name}.png") for name in ("a", "b", "wide")]
        call("rs_check_image_quality", image_before=a, image_after=b)
        call("rs_check_image_alignment", image_before=a, image_after=b)
        registered = call("rs_correct_image_registration", image_before=a, image_after=b)
        if registered["diagnostics"]["status"] != "registered":
            raise RuntimeError("Synthetic translation did not produce a corrected image")
        call("rs_inspect_pair_grid", image_before=wide, image_after=wide)
        prepared = call("rs_prepare_pair_tiles", image_before=wide, image_after=wide, pixel_aligned=True)
        tile_manifest = path(prepared, "tile_manifest")
        predicted = call("rs_tinycd_detect_tiles", tile_manifest=tile_manifest)
        if predicted["diagnostics"]["detected_tiles"] != 1 or predicted["diagnostics"]["skipped_tiles"] != 1:
            raise RuntimeError("Expected one full tile and one skipped edge tile")
        restored = call("rs_restore_change_mask", tile_manifest=tile_manifest, prediction_manifest=path(predicted, "prediction_manifest"))
        registered_pair = call("rs_prepare_pair_tiles", image_before=a, image_after=path(registered, "registered_image"),
                               valid_after=path(registered, "valid_mask"), pixel_aligned=True)
        refused_partial = call("rs_tinycd_detect_tiles", tile_manifest=path(registered_pair, "tile_manifest"))
        if refused_partial["diagnostics"]["detected_tiles"] != 0:
            raise RuntimeError("A partial-coverage tile was sent to TinyCD")
        with Image.open(path(restored, "mask_label")) as mask:
            result = np.asarray(mask)
            if result.shape != (256, 384) or not (result[:, 256:] == 255).all():
                raise RuntimeError("The restored edge must remain NoData")
        tiled_review = call("rs_review_change_mask", mask_path=path(restored, "mask_label"), methods=["remove_specks"])
        with Image.open(path(tiled_review, "candidate_mask")) as candidate:
            if not (np.asarray(candidate)[:, 256:] == 255).all():
                raise RuntimeError("Mask review discarded edge NoData")
        call("rs_match_image_histograms", **pair)
        call("rs_denoise_image", image_path=pair["image_after"])
        call("rs_sharpen_image", image_path=pair["image_after"])
        evidence = call("rs_tinycd_measure_flip_stability", **pair)
        call("rs_review_change_mask", mask_path=path(evidence, "mask_label"), fully_valid=True,
             probability_path=path(evidence, "probability"), peer_mask=path(evidence, "peer_mask"),
             methods=["sieve", "remove_specks", "fill_holes"])
        stats = inputs / "statistics.json"
        stats.write_text(json.dumps({"questions": {"building": ["pixels", "roi", "vectors"]},
                      "inputs": {"building": {"scheme": "tinycd", "mask": path(restored, "mask_label"),
                                             "roi": {"bbox": [0, 0, 384, 256]}}}}), encoding="utf-8")
        counts = call("rs_summarize_change_statistics", analysis_manifest=str(stats))["diagnostics"]["building"]["pixels"]
        if counts["valid"] != 256*256:
            raise RuntimeError("Statistics included the skipped edge")
    if args.part != "scene":
        for tool in args.detector or DETECTORS:
            call(tool, **pair)
    summary = {"scope": "MCP integration smoke check, no ground-truth scoring",
               "services": len(bridge.services), "discovered_tools": len(bridge.tools),
               "successful_tool_names": sorted(checks)}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(run / "summary.json", flush=True)


if __name__ == "__main__":
    main()
