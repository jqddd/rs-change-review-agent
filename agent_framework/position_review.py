"""Review fixed-model sensitivity to displacement using only published parent pixels."""
import hashlib
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from agent_framework.review_handoff import digest
from mcp_services.native_grid.native_grid import pixels_sha256, read_rgb


SIZE = 256
FULL = SIZE * SIZE
BACKENDS = {
    "fotbcd": ("fotbcd", "fotbcd_position_probe", 4,
               "01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed"),
    "schanger": ("s2looking", "schanger_position_probe", 8,
                 "70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c"),
    "schanger_levirplus": ("levir_cd_plus", "schanger_levirplus_position_probe", 4,
                           "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530"),
}
PROBE_TOOLS = frozenset(item[1] for item in BACKENDS.values())
LIMIT = ("多位移复核衡量本次预测对所试位移的稳定性。试验范围无法用于保证配准精度。"
         "不确定区包括预测分歧、试验覆盖缺口和实测局部位移证据框。边界及细小斑块请结合双期原图判读。")


def measured_displacements(inspected, resolved):
    if resolved.get("reason") == "conflicting_local_displacement":
        local = inspected.get("local_motion_check") or {}
        matches = local.get("matches")
        if (local.get("method") == "reciprocal_local_motion_v1" and local.get("status") == "conflict"
                and isinstance(matches, list) and 1 <= len(matches) <= 2):
            return matches
    if (inspected.get("status") == resolved.get("status") == "misaligned"
            and inspected.get("reason") == "translation_supported_by_internal_checks"):
        shifts = inspected.get("diagnostics", {}).get("estimated_shift_reference_to_moving_px")
        if isinstance(shifts, list) and len(shifts) == 2:
            return [dict(dx=shifts[0], dy=shifts[1])]
    return None


def checked_bytes(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("文件与已核验指纹不一致")
    return data


def write_png(path, pixels):
    if pixels.ndim == 2:
        pixels = pixels[:, :, np.newaxis]
    with rasterio.open(path, "w", driver="PNG", width=SIZE, height=SIZE, count=pixels.shape[2], dtype="uint8") as output:
        output.write(pixels.transpose(2, 0, 1))


def read_mask(path, sha256):
    with MemoryFile(checked_bytes(path, sha256)) as memory, memory.open() as image:
        if (image.driver != "PNG" or (image.width, image.height, image.count) != (SIZE, SIZE, 1)
                or image.dtypes != ("uint8",) or not image.read_masks(1).all()):
            raise ValueError("位置复核需要全有效的 256×256 PNG 标签")
        raw = image.read(1)
    if not np.isin(raw, [0, 1]).all():
        raise ValueError("位置复核只接受 0/1 标签编码")
    return raw.astype(bool)


def circle_offsets(radius):
    diag = round(radius / math.sqrt(2))
    return [(radius, 0), (-radius, 0), (0, radius), (0, -radius),
            (diag, diag), (diag, -diag), (-diag, diag), (-diag, -diag)]


class PositionReview:
    def __init__(self, backend, source, inputs, measured, directory):
        dataset, self.tool, base_radius, self.checkpoint = BACKENDS[backend]
        if source["source"]["dataset"] != dataset:
            raise ValueError("来源与该固定模型的位置复核规则不匹配")
        self.source, self.inputs, self.measured = source, inputs, measured
        self.output_root = directory.resolve()
        self.existing_output_dirs = {path.name for path in directory.iterdir()} if directory.is_dir() else set()
        self.uncertain = np.zeros((SIZE, SIZE), dtype=bool)
        lengths = []
        for point in measured:
            dx, dy = point["dx"], point["dy"]
            if point.get("exact") or any(type(v) not in (int, float) or not math.isfinite(v) for v in (dx, dy)):
                raise ValueError("实测位移超出试验范围或属于精确移位")
            lengths.append(math.hypot(dx, dy))
        if not lengths or min(lengths) <= 0 or max(lengths) > 8:
            raise ValueError("实测位移超出试验范围或属于精确移位")
        product = source["native_product"]
        bound = product["registration_bound_px"]
        largest = max(lengths)
        if bound is not None and (largest > min(base_radius, bound)
                                  or (largest == bound and product.get("registration_bound_relation") == "strictly_less_than")):
            raise ValueError("实测位移超出刊发产品的位移界限")
        self.radius = max(base_radius, math.ceil(largest))
        self.tested_rings = [base_radius] if self.radius == base_radius else [base_radius, self.radius]
        r = self.radius
        offsets = [(0, 0), *circle_offsets(r)]
        if r > base_radius:
            offsets += [offset for offset in circle_offsets(base_radius) if offset not in offsets]
        for point in measured:
            dx, dy = point["dx"], point["dy"]
            if (round(dx), round(dy)) not in offsets:
                offsets.append((round(dx), round(dy)))
            if "x" in point or "y" in point:
                x, y = point["x"], point["y"]
                if any(type(v) is not int or not 0 <= v <= SIZE-16 for v in (x, y)):
                    raise ValueError("局部位移证据框超出图块")
                self.uncertain[max(0, y-r):min(SIZE, y+16+r), max(0, x-r):min(SIZE, x+16+r)] = True
        self.box = tuple(source["window"])
        x, y, right, bottom = self.box
        parents = []
        for side in ("before", "after"):
            parent = read_rgb(checked_bytes(source["parents"][side], source["parent_sha256"][side]))
            tile = read_rgb(checked_bytes(inputs[side]["path"], inputs[side]["sha256"]))
            if (tile.shape != (SIZE, SIZE, 3) or pixels_sha256(tile) != source["pixel_sha256"][side]
                    or not np.array_equal(parent[y:bottom, x:right], tile)):
                raise ValueError("父景未复现当前原生输入")
            parents.append(parent)
        if parents[0].shape != parents[1].shape:
            raise ValueError("双期父景尺寸不一致")
        height, width, _ = parents[0].shape
        self.views = []
        for dx, dy in offsets:
            left, right = max(0, -dx), min(width-SIZE, width-SIZE-dx)
            top, bottom = max(0, -dy), min(height-SIZE, height-SIZE-dy)
            if left > right or top > bottom:
                raise ValueError("父景有效覆盖不足，无法完成所需位置试验")
            ax, ay = min(max(x, left), right), min(max(y, top), bottom)
            self.views.append(dict(offset=[dx, dy], before_origin=[ax, ay], after_origin=[ax+dx, ay+dy]))
        self.directory = directory / uuid4().hex
        self.directory.mkdir(parents=True)
        self.pairs = [inputs]
        for i, view in enumerate(self.views):
            paths = {}
            for side, parent in zip(("before", "after"), parents):
                sx, sy = view[f"{side}_origin"]
                path = self.directory / f"{i:02d}_{side}.png"
                write_png(path, parent[sy:sy+SIZE, sx:sx+SIZE])
                paths[side] = dict(path=str(path), sha256=digest(path))
            self.pairs.append(paths)

    def arguments(self):
        return dict(pairs=[{f"image_{side}": info["path"] for side, info in row.items()} for row in self.pairs])

    def observe(self, result):
        if result["checkpoint_sha256"] != self.checkpoint or len(result["masks"]) != len(self.pairs):
            raise ValueError("检查点或位置试验输出数量不一致")
        for side in ("before", "after"):
            checked_bytes(self.source["parents"][side], self.source["parent_sha256"][side])
        output_folder = None
        records = []
        arrays = []
        for i, (row, pair) in enumerate(zip(result["masks"], self.pairs, strict=True)):
            path = Path(row["mask_path"])
            if not path.is_absolute():
                raise ValueError("位置试验返回了重复文件或非本轮输出路径")
            resolved = path.resolve(strict=True)
            if output_folder is None:
                output_folder = resolved.parent
            if (resolved.parent != output_folder or output_folder.parent != self.output_root
                    or output_folder.name in self.existing_output_dirs or output_folder == self.directory.resolve()
                    or resolved.name != f"view_{i:02d}.png"):
                raise ValueError("位置试验返回了重复文件或非本轮输出路径")
            reported = row["input_sha256"]
            if (reported != {side: digest(info["path"]) for side, info in pair.items()}
                    or reported != {side: info["sha256"] for side, info in pair.items()}):
                raise ValueError("位置试验输入指纹与实际图对不一致")
            arrays.append(read_mask(resolved, row["sha256"]))
            records.append(dict(mask=str(resolved), sha256=row["sha256"], inputs=pair))
        initial, repeat = arrays[:2]
        if not np.array_equal(initial, repeat):
            raise ValueError("零位移试验未复现原始预测")
        x, y, right, bottom = self.box
        uncertain = self.uncertain.copy()
        for view, prediction in zip(self.views, arrays[1:], strict=True):
            ax, ay = view["before_origin"]
            left, top, high_x, high_y = max(x, ax), max(y, ay), min(right, ax+SIZE), min(bottom, ay+SIZE)
            if left >= high_x or top >= high_y:
                raise ValueError("位置试验无法回填至原生窗口")
            roi = np.s_[top-y:high_y-y, left-x:high_x-x]
            delta = np.ones_like(initial)
            delta[roi] = initial[roi] != prediction[top-ay:high_y-ay, left-ax:high_x-ax]
            uncertain |= delta
        uncertainty = self.directory / "uncertainty.png"
        write_png(uncertainty, uncertain.astype("uint8"))
        stable = (FULL - int(uncertain.sum())) / FULL
        positives = int(initial.sum())
        uncertain_positive = int((uncertain & initial).sum())
        foreground = (positives - uncertain_positive) / positives if positives else None
        return dict(accepted=stable >= .90 and (foreground is None or foreground >= .65),
                    tested_radius=self.radius, tested_rings=self.tested_rings, stable_share=stable, stable_foreground_share=foreground,
                    initial_pixels=positives, uncertain_pixels=int(uncertain.sum()), uncertain_positive=uncertain_positive,
                    uncertainty=str(uncertainty), sha256=digest(uncertainty), checkpoint_sha256=self.checkpoint,
                    measured_displacement=self.measured, initial=records[0],
                    views=[dict(view, **record) for view, record in zip(self.views, records[1:], strict=True)])


def description(evidence):
    rings = "、".join(str(radius) for radius in evidence["tested_rings"])
    return (f"名义试验半径 {rings} 像素。初始预测变化 {evidence['initial_pixels']} 像素，"
            f"位置不确定 {evidence['uncertain_pixels']}/{FULL} 像素，其中 {evidence['uncertain_positive']} 像素属于初始预测前景。"
            f"全窗稳定比例 {evidence['stable_share']:.2%}。" +
            (f"初始预测前景稳定比例 {evidence['stable_foreground_share']:.2%}。"
             if evidence["stable_foreground_share"] is not None else "初始预测前景为空，本轮前景稳定比例不适用。"))
