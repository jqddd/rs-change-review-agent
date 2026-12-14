"""Score MCI road changes on the author's public RB-SCD labeled preview."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from evaluation.core import aggregate, counts, read_json, sha256_file, write_json
from mcp_services.mci_road.server import service


def main():
    index = ROOT / "RS-Dataset" / "RB-SCD" / "preview-manifest.json"
    manifest = read_json(index)
    files = manifest["files"]
    groups = {role: {Path(name).stem for name in files if Path(name).parent.name == role}
              for role in ("T1", "T2", "Label")}
    ids = set.intersection(*groups.values())
    if not ids:
        raise ValueError("No exactly matched public RB-SCD preview triplets")
    model = service.backend_factory(service.weight_path, "cuda")
    out = ROOT / "reports" / "labelled-task-coverage" / f"rbscd-mci-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows = []
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        for name in sorted(ids, key=int):
            for role in ("T1", "T2", "Label"):
                file = files[f"dataset_samples/{role}/{name}.tif"]
                source = Path(file["path"])
                if sha256_file(source) != file["sha256"]:
                    raise ValueError(f"RB-SCD raster differs: {source}")
                with Image.open(source) as image:
                    if image.size != (256, 256) or image.mode != "RGB":
                        raise ValueError("Expected native RGB256 preview raster")
                    if role == "Label":
                        rgb = np.asarray(image)
                        truth = (rgb != 0).any(axis=2)
                    else:
                        image.save(temp / f"{role}.png")
            pred = np.asarray(model.detect(temp / "T1.png", temp / "T2.png"))
            if pred.shape != truth.shape or not np.isin(pred, (0, 1)).all():
                raise ValueError("Unexpected MCI road mask")
            prediction = out / f"{name}.png"
            Image.fromarray(pred.astype(np.uint8)).save(prediction)
            rows.append({"name": name, **counts(pred == 1, truth), "prediction_sha256": sha256_file(prediction)})
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "RB-SCD preview", "model": "MCI LEVIR-MCI road head",
               "source": "https://github.com/AeroVILab-AHU/RB-SCD/tree/main/dataset_samples",
               "git_tree": manifest["git_tree"], "index_sha256": sha256_file(index),
               "checkpoint_sha256": sha256_file(service.weight_path), "scores": aggregate(rows),
               "unmatched_ids_by_role": {role: sorted(names - ids) for role, names in groups.items()},
               "scope": "All exactly matched author preview triplets, native RGB256 TIFF losslessly re-encoded as PNG. Black is background; all nonblack transition colors are positive.",
               "limit": "Preview diagnostic for broader road/bridge transition masks, no official held-out split or separate bridge-only scoring."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
