"""Verify every local image against its official archive member; freeze protocol."""
from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import PIL

from .core import (ROOT, EXPECTED_GROUPS, EXPECTED_TEST_LIST_SHA256, digest_json,
                   label_masks, sha256_file, size_group, write_json, read_json)


def perturb_b(array, transform, name):
    """Only B observation changes; original scene GT stays in original A coordinates."""
    if transform == "shift_4_4":
        return np.pad(array, ((4, 0), (4, 0), (0, 0)), mode="edge")[:256, :256].copy()
    if transform == "blur_1_5":
        return np.asarray(Image.fromarray(array).filter(ImageFilter.GaussianBlur(1.5))).copy()
    if transform == "noise_10":
        seed = int.from_bytes(hashlib.sha256(("0:" + name).encode("utf-8")).digest()[:8], "little")
        noise = np.random.Generator(np.random.PCG64(seed)).normal(0, 10, size=array.shape)
        return np.clip(np.rint(array.astype(np.float64) + noise), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown transform: {transform}")


def prepare_stress(infos, data, output):
    selected = []
    for group in EXPECTED_GROUPS:
        selected.extend([item for item in infos if item["group"] == group][:20])
    selected.sort(key=lambda item: item["index"])
    records = []
    for transform in ("shift_4_4", "blur_1_5", "noise_10"):
        for item in selected:
            name = transform + "__" + item["name"]
            path = output / "stress/B" / name
            with Image.open(data / "test/B" / item["name"]) as image:
                array = perturb_b(np.asarray(image), transform, item["name"])
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
            payload = buffer.getvalue()
            digest = hashlib.sha256(payload).hexdigest()
            if path.exists() and sha256_file(path) != digest:
                raise ValueError(f"Refusing to replace changed stress asset: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(payload)
            row = dict(item, index=len(records), name=name, source_name=item["name"], transform=transform,
                       paths={"A": str(data / "test/A" / item["name"]), "B": str(path),
                              "label": str(data / "test/label" / item["name"])},
                       sha256=dict(item["sha256"], B=digest))
            records.append(row)
    return {"schema_version": 1, "data_root": str(data), "pairs": 180, "images": records}, selected


def prepare(data, archive, test_list, output):
    data, archive, test_list, output = map(lambda path: Path(path).resolve(), (data, archive, test_list, output))
    if sha256_file(test_list) != EXPECTED_TEST_LIST_SHA256:
        raise ValueError("Official test.txt byte SHA256 differs from the frozen expected value")
    names = test_list.read_text(encoding="utf-8").splitlines()
    if len(names) != 1929 or len(set(names)) != 1929:
        raise ValueError("Expected exactly 1929 distinct official test filenames")
    infos = []
    with zipfile.ZipFile(archive) as source:
        for index, name in enumerate(names):
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError("Unsafe/unexpected test filename")
            hashes = {}
            for kind in ("A", "B", "label"):
                path = data / "test" / kind / name
                member = f"LEVIR-MCI-dataset/images/test/{kind}/{name}"
                archive_hash = hashlib.sha256(source.read(member)).hexdigest()
                local_hash = sha256_file(path)
                if archive_hash != local_hash:
                    raise ValueError(f"Local/archive SHA256 mismatch: {path}")
                hashes[kind] = local_hash
                with Image.open(path) as image:
                    if image.mode != "RGB" or image.size != (256, 256) or image.format != "PNG":
                        raise ValueError(f"Expected native RGB256 PNG: {path}")
                    image.load()
                    if kind == "label":
                        gt, road = label_masks(np.asarray(image)[:, :, 0])
                        building_pixels, road_pixels = int(gt.sum()), int(road.sum())
            group = "building_positive" if building_pixels else "road_only" if road_pixels else "no_annotated_change"
            infos.append(dict(index=index, name=name, group=group, building_pixels=building_pixels,
                              road_pixels=road_pixels, building_size_group=size_group(building_pixels), sha256=hashes))
            if (index + 1) % 250 == 0:
                print(f"VERIFIED {index + 1}/{len(names)}", flush=True)
    if dict(Counter(item["group"] for item in infos)) != EXPECTED_GROUPS:
        raise ValueError("Label group counts differ from the frozen protocol")
    manifest = {"schema_version": 1, "data_root": str(data), "pairs": len(names), "images": infos}
    stress_manifest, selected = prepare_stress(infos, data, output)
    protocol = {"schema_version": 1,
                "dataset": {"name": "LEVIR-MCI official test", "pairs": 1929, "data_root": str(data),
                            "archive": str(archive), "archive_bytes": archive.stat().st_size,
                            "archive_sha256": sha256_file(archive), "archive_members_verified": 5787,
                            "test_list": str(test_list), "test_list_sha256": EXPECTED_TEST_LIST_SHA256,
                            "manifest_sha256": digest_json(manifest), "groups": EXPECTED_GROUPS},
                "suites": {"clean": {"pairs": 1929, "manifest": "manifest.json", "manifest_sha256": digest_json(manifest)},
                           "stress": {"pairs": 180, "manifest": "stress_manifest.json", "manifest_sha256": digest_json(stress_manifest),
                                      "selection": "first20 in official test order from each of three GT groups; selected60 sorted by test order",
                                      "clean_reference_names": [item["name"] for item in selected],
                                      "transforms": {"shift_4_4": "B only: right4/down4 pixels, edge replication",
                                                     "blur_1_5": "B only: PIL GaussianBlur(radius=1.5)",
                                                     "noise_10": "B only: iid RGB Gaussian sigma10 intensity units; rint/clip[0,255]"},
                                      "noise_seed": "PCG64(int.from_bytes(SHA256('0:'+original_filename)[:8],'little'))",
                                      "generator_versions": {"numpy": np.__version__, "Pillow": PIL.__version__},
                                      "gt_policy": "A and GT unchanged; original A coordinates/original scene semantics",
                                      "interpretation": "controlled observation-quality pressure test, not real registration or routing gains"}},
                "task": {"positive": "RGB label first channel 255=building", "negative": "128=road;0=background",
                         "shape": [256, 256], "color": "RGB", "ordering": "A before, B after",
                         "aggregation": "global pixel TP/FP/FN/TN; foreground IoU/F1, precision/recall",
                         "empty_gt_and_prediction_iou": None,
                         "building_area_bins": "small:0<area<=1%;medium:1%<area<=5%;large:area>5%"},
                "inference": {"batch_size": 1, "dtype": "float32", "threads": 2, "seed": 0,
                              "warmups": 3, "tf32": False, "cudnn_benchmark": False,
                              "tta": False, "time_exchange": False, "resize": False,
                              "threshold_tuning": False, "postprocessing": False,
                              "ddpm_cd": "official decoder t=50/100/400; independent A/B/t noise; seed0 per detect",
                              "changeformer": "RGB [0,1],mean/std=.5; final head argmax",
                              "bit": "RGB [0,1],mean/std=.5; argmax",
                              "tinycd": "RGB [0,1],ImageNet mean/std; sigmoid strictly >0.5"},
                "timing": {"scope": "existing detect: image reads/validation/preprocessing, GPU inference, CPU mask",
                           "synchronization": "CUDA before and after each timed detect",
                           "excluded": "loading, hashing, labels, metrics, warmups, result writes, LLM",
                           "statistics": "mean,median,p95; batch1; serialized independent model processes",
                           "memory": "peak torch allocated/reserved including resident model, after warmups; not nvidia-smi or concurrent residency"},
                "limits": ["Not the published LEVIR-CD evaluation or independent OOD generalization",
                           "LEVIR-CD training / LEVIR-MCI geographic and sample overlap not excluded",
                           "No training, threshold selection, checkpoint/seed selection on these labels",
                           "GT-derived scenarios and post-hoc oracle choices are descriptive, not deployable routing or Agent gains",
                           "Unannotated changes may exist; negative groups mean no annotated building change"]}
    output.mkdir(parents=True, exist_ok=True)
    for filename, value in (("manifest.json", manifest), ("stress_manifest.json", stress_manifest), ("protocol.json", protocol)):
        target = output / filename
        if target.exists() and digest_json(read_json(target)) != digest_json(value):
            raise ValueError(f"Refusing to replace a different frozen protocol: {target}")
        write_json(target, value)
    print(f"PREPARED {output / 'protocol.json'} sha256={digest_json(protocol)}", flush=True)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "work/cdd-building-eval-20261118")
    parser.add_argument("--archive", type=Path, default=Path("D:/AIProjects/datasets/LEVIR-MCI-dataset.zip"))
    parser.add_argument("--test-list", type=Path, default=ROOT / "Multi_change/data/LEVIR_MCI/test.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "work/model-suitability-eval-20261122/prepared")
    args = parser.parse_args()
    prepare(args.data, args.archive, args.test_list, args.output)


if __name__ == "__main__":
    main()
