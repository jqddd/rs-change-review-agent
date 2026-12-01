"""Replay the historical single-tile TinyCD dataset audit and score its delivered masks.

This evaluator expects the original quality and alignment route. Runs using gradient
corroboration, local motion, or independent rigid checks need a different evaluator.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(case, run, fixtures):
    folder = fixtures / case["folder"]
    record = read_json(run / case["folder"] / "agent_result.json")
    review = record.get("review", {})
    require(record["status"] == "completed" and review.get("outcome") in ("delivered", "needs_review"),
            "Agent did not reach a valid terminal state")
    calls = record["invocations"]
    names = [c["tool"] for c in calls]
    contract = review.get("contract", {})
    evidence = review.get("evidence", {})
    require("alignment_tool" not in contract and "relative_gradient_evidence" not in evidence
            and "alignment_verify_rigid" not in names and "alignment_inspect_with_local_motion" not in names
            and not any(c["tool"] == "alignment_inspect" and "local_motion_check" in (c.get("result") or {})
                        for c in calls),
            "Historical dataset audit only: this run uses a newer evidence route outside its scope")
    require(all(c["ok"] for c in calls), "MCP or input error in a real dataset case")
    require(names and names[0] == "grid_inspect", "Missing initial grid inspection")
    pair = dict(before=str(folder/"A.png"), after=str(folder/"B.png"))
    require(calls[0]["arguments"] == pair, "Grid inspected the wrong pair")
    with Image.open(folder/"reference.png") as im:
        gt = np.asarray(im)
    require(gt.ndim == 2 and np.isin(gt, [0,255]).all(), "Invalid reference mask")
    gt = gt == 255
    expected = ["grid_inspect"]
    result = {**case, "calls": names, "outcome": review["outcome"], "reference_changed": int(gt.sum())}
    result["input_sha256"] = {k: hashlib.sha256((folder/f"{k}.png").read_bytes()).hexdigest()
                              for k in ("A", "B", "reference")}
    if case["kind"] == "native_size":
        require(gt.shape != (256,256), "Native-size fixture is already a single tile")
        require(f"{gt.shape[1]}×{gt.shape[0]}" in record["response"] and "256×256" in record["response"],
                "Handoff omits actual/required dimensions")
        stop = "grid_size"
    else:
        require(gt.shape == (256,256), "Unexpected tile size")
        expected.append("quality_inspect")
        require(names[:2] == expected and calls[1]["arguments"] == pair, "Missing quality inspection")
        flags = calls[1]["result"]["heuristic_flags"]
        result["quality_flags"] = flags
        if flags:
            require(all(flag in record["response"] for flag in flags), "Handoff omits quality warning details")
        stop = "quality" if flags else None
        if not stop:
            expected.append("alignment_inspect")
            require(names[:3] == expected and calls[2]["arguments"] == pair, "Missing alignment inspection")
            status = calls[2]["result"]["status"]
            result["alignment"] = status
            if status in ("unknown", "refused"):
                stop = "alignment_" + status
            elif status == "misaligned":
                expected.append("alignment_register")
                require(names[:4] == expected and all(calls[3]["arguments"].get(k) == v for k,v in pair.items()),
                        "No registration attempt on the current pair")
                fixed = calls[3]["result"]
                if fixed["status"] not in ("registered", "noop"):
                    stop = "registration_" + fixed["status"]
                elif not fixed["coverage"]["fully_valid"]:
                    require(Path(fixed["valid_mask"]).is_file(), "Missing coverage mask")
                    stop = "partial_coverage"
                else:
                    pair = dict(before=pair["before"], after=fixed["aligned_image"])
                    expected.append("alignment_inspect")
                    require(names[:5] == expected and calls[4]["arguments"] == pair, "Missing derived image recheck")
                    if calls[4]["result"]["status"] != "aligned":
                        stop = "alignment_recheck"
            else:
                require(status == "aligned", "Unexpected alignment status")
    if stop:
        require(names == expected and review["outcome"] == "needs_review" and not record["verified_report"],
                "The recorded stop is inconsistent with observed inputs")
        result["stop"] = stop
        return result

    require(names == expected + ["detect_building_change", "review_candidates", "stats_report"],
            "Missing or out-of-order detection, review, or reporting")
    detector, checked, reporting = calls[-3:]
    require(detector["arguments"] == dict(image_before=pair["before"], image_after=pair["after"]),
            "Detector used the wrong source")
    mask = Path(detector["result"]["mask_path"])
    decision = Path(checked["result"]["decision"])
    require(Path(checked["arguments"]["mask"]["path"]) == mask, "Review used a different mask")
    request = reporting["arguments"]["request"]["inputs"]["building"]
    require(Path(request["decision"]) == decision and Path(request["mask"]) == mask, "Wrong statistics inputs")
    files = record["verified_report"]
    require(files and review["outcome"] == "delivered", "Missing verified delivery")
    root = (run / case["folder"] / "artifacts").resolve()
    for key in ("json", "markdown"):
        path = Path(files[key]).resolve(strict=True)
        require(path.is_relative_to(root) and path == Path(reporting["result"][key]).resolve(),
                "Report file outside this run")
    row = read_json(files["json"])["building"]
    digest = hashlib.sha256(mask.read_bytes()).hexdigest()
    lineage = row["review_decision"]
    require(row["status"] == "ok" and lineage == read_json(decision)
            and lineage["disposition"] == "retain" and Path(row["mask"]) == mask
            and lineage["selected"] == dict(path=str(mask.resolve()), sha256=digest), "Review lineage mismatch")
    with Image.open(mask) as im:
        labels = np.asarray(im)
    require(labels.shape == gt.shape and np.isin(labels, [0,1]).all(), "Invalid detector label image")
    pred = labels == 1
    changed = int(pred.sum())
    components, _ = ndimage.label(pred, structure=np.ones((3,3)))
    sizes = sorted((int(n) for n in np.bincount(components.ravel())[1:] if n >= 6), reverse=True)
    require(row["pixels"] == dict(changed=changed, valid=gt.size, share=changed/gt.size)
            and row["regions"]["sizes"] == sizes and row["regions"]["count"] == len(sizes),
            "Report measurements disagree with independent pixel/region counting")
    markdown = Path(files["markdown"]).read_text(encoding="utf-8")
    require(f"{changed/gt.size:.2%}" in markdown, "Markdown share mismatch")
    if not changed:
        note = row.get("interpretation", "")
        require("预测掩膜" in note and "漏检" in note and note in markdown and note in record["response"],
                "Zero-prediction interpretation missing from JSON, Markdown or Agent response")
    tp, fp, fn = (int(np.count_nonzero(a)) for a in (pred & gt, pred & ~gt, ~pred & gt))
    result.update(predicted=changed, regions=len(sizes), selected_sha256=digest, tp=tp, fp=fp, fn=fn,
                  iou=tp/(tp+fp+fn) if tp+fp+fn else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parents[1]/"outputs/mcp-dataset-fixtures")
    args = parser.parse_args()
    results = []
    cases = read_json(args.run/"cases.json")
    require(cases and cases == read_json(args.fixtures/"manifest.json"), "Input and run manifests must match")
    for case in cases:
        try:
            results.append(audit(case, args.run, args.fixtures.resolve()))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            results.append({**case, "error": str(exc)})
    (args.run/"audit.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("cases", len(results), "delivered", sum(r.get("outcome") == "delivered" for r in results),
          "errors", [r["folder"] for r in results if "error" in r])
    raise SystemExit(int(any("error" in r for r in results)))
