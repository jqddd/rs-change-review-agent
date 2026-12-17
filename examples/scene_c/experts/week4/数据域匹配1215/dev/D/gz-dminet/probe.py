"""Local DMINet architecture and two pinned reference controls. No upstream imports."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.transforms import functional as TF


HERE = Path(__file__).resolve().parent
DEPT_F = HERE.parents[1] / "F"
WEIGHT = DEPT_F / "incoming/BANDON/checkpoints/DMINet-GZ/best_ckpt.pt"
WEIGHT_SHA = "bd66ea4ab8a1c733b4598721128ceeb2c567299fda302d87984f91ec0ca222f8"
FREEZE_SHA = "51cf0a8765ba460e39a9c88cf9e9d11d13a971c55380e670a400a754ebaf7cca"
AUDIT_SHA = "c8a131420c7d4f5dcc084e31e82e6b7dcb849c0293029b2661d49c8226a31aac"


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(path, pin):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, f"Pinned metadata changed: {path.name}")
    return json.loads(data)


def float64_metadata(dtype, raw):
    require(dtype.str == "<f8" and type(raw) is bytes and len(raw) == 8, "Unexpected checkpoint metadata scalar")
    return struct.unpack("<d", raw)[0]


def checkpoint_state():
    require(digest(WEIGHT) == WEIGHT_SHA, "Checkpoint digest mismatch")
    allowed = {"numpy.core.multiarray.scalar", "numpy.dtype"}
    require(set(torch.serialization.get_unsafe_globals_in_checkpoint(WEIGHT)) == allowed, "Unexpected pickle globals")
    with torch.serialization.safe_globals([np.dtype, type(np.dtype("<f8")),
                                          (float64_metadata, "numpy.core.multiarray.scalar")]):
        checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    return checkpoint["model_G_state_dict"]


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, kernel, *, bn, relu=False, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=bias)
        self.bn = nn.BatchNorm2d(cout) if bn else nn.Identity()
        self.relu = nn.ReLU() if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class CrossAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query1 = nn.Conv2d(width, width // 8, 1)
        self.query2 = nn.Conv2d(width, width // 8, 1)
        self.key1 = nn.Conv2d(width, width // 4, 1)
        self.key2 = nn.Conv2d(width, width // 4, 1)
        self.value1 = nn.Conv2d(width, width, 1)
        self.value2 = nn.Conv2d(width, width, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.conv_cat = nn.Sequential(nn.Conv2d(2 * width, width, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(width), nn.ReLU())

    def residual(self, queries, key, value, original):
        attention = queries.bmm(key.flatten(2)).softmax(dim=-1)
        aggregate = value.flatten(2).bmm(attention.transpose(1, 2))
        return self.gamma * aggregate.reshape_as(original) + original

    def forward(self, a, b):
        queries = torch.cat((self.query1(a), self.query2(b)), 1).flatten(2).transpose(1, 2)
        first = self.residual(queries, self.key1(a), self.value1(a), a)
        second = self.residual(queries, self.key2(b), self.value2(b), b)
        return self.conv_cat(torch.cat((first, second), 1)), (first - second).abs()


class GatedDecoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_d1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv_l = nn.Conv2d(width, width, 3, padding=1)
        self.conv3 = nn.Conv2d(width * 2, width, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(width)

    def forward(self, fine, coarse):
        size = fine.shape[-2:]
        finer = lambda value: F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        gated_fine = (self.conv_l(fine) * finer(coarse)).relu()
        gated_coarse = (finer(self.conv_d1(coarse)) * fine).relu()
        return self.bn3(self.conv3(torch.cat((gated_fine, gated_coarse), 1))).relu()


def head(width):
    return nn.Sequential(ConvBlock(width, 32, 3, bn=True, relu=True), ConvBlock(32, 2, 3, bn=False))


class DMINetLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = resnet18(weights=None)
        self.resnet.layer4 = nn.Identity()
        self.cross2, self.cross3, self.cross4 = (CrossAttention(width) for width in (256, 128, 64))
        self.Translayer2_1, self.Translayer2_2 = (ConvBlock(256, 128, 1, bn=True, bias=False) for _ in range(2))
        self.Translayer3_1, self.Translayer3_2 = (ConvBlock(128, 64, 1, bn=True, bias=False) for _ in range(2))
        self.fam32_1, self.fam32_2 = GatedDecoder(128), GatedDecoder(128)
        self.fam43_1, self.fam43_2 = GatedDecoder(64), GatedDecoder(64)
        self.final, self.final2, self.final_2, self.final2_2 = head(64), head(64), head(128), head(128)

    def pyramid(self, image):
        r = self.resnet
        stem = r.maxpool(r.relu(r.bn1(r.conv1(image))))
        fine = r.layer1(stem)
        mid = r.layer2(fine)
        return r.layer3(mid), mid, fine

    def forward(self, before, after):
        deep, mid, fine = [cross(a, b) for cross, a, b in zip((self.cross2, self.cross3, self.cross4),
                             self.pyramid(before), self.pyramid(after), strict=True)]
        joined = self.fam32_1(mid[0], self.Translayer2_1(deep[0]))
        change = self.fam32_2(mid[1], self.Translayer2_2(deep[1]))
        main_joined = self.fam43_1(fine[0], self.Translayer3_1(joined))
        main_change = self.fam43_2(fine[1], self.Translayer3_2(change))
        return tuple(layer(F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False))
                     for layer, x, scale in ((self.final, main_joined, 4), (self.final2, main_change, 4),
                                              (self.final_2, joined, 8), (self.final2_2, change, 8)))


def strict_model():
    wrapped = nn.Module()
    wrapped.module = DMINetLocal()
    desired = wrapped.state_dict()
    state = checkpoint_state()
    require(state.keys() == desired.keys(), "State keys differ from the original architecture")
    require(all(type(state[k]) is torch.Tensor and state[k].shape == v.shape and state[k].dtype == v.dtype
                and state[k].device.type == "cpu" for k, v in desired.items()), "State shape or dtype mismatch")
    wrapped.load_state_dict(state, strict=True)
    return wrapped.module.eval(), len(desired)


def control_frames():
    gz = DEPT_F / "gz"
    freeze = read_pinned(gz / "freeze.json", FREEZE_SHA)
    audit = read_pinned(gz / "sample-checks.json", AUDIT_SHA)
    entries = {x["parent_id"]: x for x in freeze["selection"] if x["role"] == "reference"}
    refs = [x for x in audit if x["role"] == "reference" and x["complete"]]
    for positive in (True, False):
        item = min((x for x in refs if bool(x["center_code_counts"].get("255", 0)) == positive),
                   key=lambda x: x["parent_id"])
        ident = item["parent_id"]
        meta = entries[ident]
        require(item["bounds"] == meta["bounds"], "F reference grids differ")
        path = gz / "samples" / f"reference-{ident:02d}"
        frames, inputs = [], []
        for phase in ("T1", "T2"):
            image_path = path / f"{phase}.png"
            with Image.open(image_path) as image:
                require((image.format, image.mode, image.size, image.n_frames) == ("PNG", "RGB", (256, 256), 1),
                        "Expected frozen native RGB target")
                rgb_pin = sha256(image.tobytes()).hexdigest()
                require(rgb_pin == meta[f"{phase}_center_rgb_sha256"], "Reference RGB changed")
                frames.append(TF.normalize(TF.to_tensor(image), [0.5] * 3, [0.5] * 3)[None])
            inputs.append({"phase": phase, "sample": str(image_path.relative_to(DEPT_F)),
                           "file_sha256": digest(image_path), "decoded_rgb_sha256": rgb_pin})
        yield path.name, positive, meta["bounds"], inputs, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, state_count = strict_model()
    print(f"Strict architecture matched {state_count} state entries", flush=True)
    if args.check_only:
        return
    run = HERE / "reference-controls"
    run.mkdir()
    for name, positive, bounds, inputs, frames in control_frames():
        start = perf_counter()
        utc = datetime.now(timezone.utc).isoformat()
        with torch.inference_mode():
            heads = model(*frames)
            logits = heads[0] + heads[1]
            require(tuple(logits.shape) == (1, 2, 256, 256) and bool(torch.isfinite(logits).all()), "Invalid logits")
            mask = logits.argmax(1)[0].numpy().astype(np.uint8)
        elapsed = perf_counter() - start
        dest = run / name
        dest.mkdir()
        Image.fromarray(mask).save(dest / "mask.png")
        Image.fromarray(mask * 255).save(dest / "raw.png")
        Image.new("L", (256, 256), 1).save(dest / "support.png")
        receipt = {"sample": name, "selected_from": "F development reference", "reference_control_positive": positive,
                   "parent_bounds_xyxy": bounds, "target_xywh": [0, 0, 256, 256], "inputs": inputs,
                   "checkpoint_sha256": WEIGHT_SHA, "freeze_sha256": FREEZE_SHA, "audit_sha256": AUDIT_SHA,
                   "matched_state_entries": state_count, "device": "cpu", "torch": torch.__version__,
                   "valid_pixels": int(mask.size), "predicted_changed_pixels": int(mask.sum()),
                   "started_utc": utc, "elapsed_seconds": elapsed,
                   "encoding": {"raw.png": "0/255", "mask.png": "0/1", "support.png": "0/1"},
                   "output_sha256": {p.name: digest(p) for p in sorted(dest.glob("*.png"))}}
        with (dest / "receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        print(f"{name}: {receipt['predicted_changed_pixels']} / 65536", flush=True)


if __name__ == "__main__":
    main()
