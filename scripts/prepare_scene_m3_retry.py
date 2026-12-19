"""Prepare one reviewable T2 re-crop. Never grant source approval or overwrite inputs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mcp_services.scene_review.geometry_server import VERSION, _phase, phase_evidence, rigid_evidence


def _rgb(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Input changed since manifest creation")
    with Image.open(BytesIO(data)) as im:
        if (im.format != "PNG" or im.mode != "RGB" or im.size != (1024, 1024)
                or im.getexif().get(274, 1) != 1 or "transparency" in im.info or im.n_frames != 1):
            raise ValueError("Only native upright RGB1024 PNG benchmark parents are supported")
        return np.asarray(im)


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def propose(before, after, x, y, classify):
    """One integer translation from phase; the new tile must independently pass the rigid check."""
    if (before.shape != (1024, 1024, 3) or after.shape != before.shape or
            before.dtype != np.uint8 or after.dtype != np.uint8 or
            any(type(i) is not int or not 0 <= i <= 768 for i in (x, y))):
        raise ValueError("Expected an in-bounds RGB256 window of two uint8 RGB1024 parents")
    a, b = [im[y:y+256, x:x+256] for im in (before, after)]
    phase = phase_evidence(_gray(a), _gray(b))
    rigid = rigid_evidence(_gray(a), _gray(b))
    original, _ = classify(phase, rigid)
    record = dict(implementation=VERSION, target=[x, y, 256, 256], original=original.value,
                  phase=phase, rigid=rigid, accepted=False, reason="no_unambiguous_displacement")
    if original.value != "misaligned":
        return record, None
    # No padding. Test a second field of view, with the same origin in each date.
    left, top = max(0, min(x-64, 640)), max(0, min(y-64, 640))
    context = [_gray(im[top:top+384, left:left+384]) for im in (before, after)]
    outer = _phase(*(p-cv2.GaussianBlur(p, (0, 0), 3) for p in context))
    inner = phase["global_phase"]
    motion = np.array([[row["dx"], row["dy"]] for row in (inner, outer)])
    dx, dy = map(int, np.rint(motion[0]))
    record.update(context_phase=outer, sampling_offset=[dx, dy], reason="unstable_or_excessive_shift")
    if (min(inner["response"], outer["response"]) < .25
            or np.linalg.norm(motion[0]-motion[1]) > .5
            or not np.array_equal(np.rint(motion[1]), [dx, dy])
            or not 1 < np.hypot(dx, dy) <= 12):
        return record, None
    u, v = x+dx, y+dy
    if not (0 <= u <= 768 and 0 <= v <= 768):
        record.update(reason="missing_real_border_pixels")
        return record, None
    corrected = after[v:v+256, u:u+256]
    new_phase = phase_evidence(_gray(a), _gray(corrected))
    new_rigid = rigid_evidence(_gray(a), _gray(corrected))
    status, reason = classify(new_phase, new_rigid)
    record.update(recheck=status.value, recheck_reason=reason, corrected_phase=new_phase,
                  corrected_rigid=new_rigid, after_window=[u, v, 256, 256],
                  reason="recheck_failed")
    if status.value != "verified":
        return record, None
    record.update(accepted=True, reason="candidate_requires_new_source_review")
    return record, (a, corrected)


def prepare(files, digests, x, y, out, classify, *, original=None):
    inputs = {role: dict(path=str(Path(files[role]).resolve(strict=True)), sha256=digests[role])
              for role in ("before", "after")}
    parents = [_rgb(Path(item["path"]), item["sha256"]) for item in inputs.values()]
    if original is not None:
        for key, parent in zip(("before", "after"), parents):
            data = Path(original["files"][key]).read_bytes()
            if sha256(data).hexdigest() != original["sha256"][key]:
                raise ValueError("Original target hash changed")
            with Image.open(BytesIO(data)) as tile:
                if not np.array_equal(np.asarray(tile), parent[y:y+256, x:x+256]):
                    raise ValueError("Original tile does not match this parent window")
    record, pair = propose(*parents, x, y, classify)
    record.update(parents=inputs, outputs={}, production_approved=False)
    out.mkdir(parents=True, exist_ok=False)
    if pair is not None:
        for role, im in zip(("before", "after"), pair):
            file = out/(role+".png")
            Image.fromarray(im).save(file)
            record["outputs"][role] = dict(path=str(file.resolve()), sha256=sha256(file.read_bytes()).hexdigest())
    with (out/"retry.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, required=True, help="Reviewed local RGB1024 benchmark manifest")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--xy", type=int, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scene_root.resolve()))
    from agent_framework.scene_measurement import _classify
    data = json.loads(args.manifest.read_text("utf-8-sig"))
    row, = [s for s in data.get("samples", data.get("pairs", [])) if s["id"] == args.sample]
    result = prepare(row["files"], row["sha256"], *args.xy, args.out, _classify)
    print(result["reason"], args.out/"retry.json")


if __name__ == "__main__":
    main()
