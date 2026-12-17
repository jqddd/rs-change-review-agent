"""Render a display-only overlay on the T2 target grid."""

from PIL import Image


OVERLAY_LEGEND = {"change": "红色：有效区内的变化像素", "unsupported": "灰色：未覆盖区域"}


def render_change_overlay(after, mask: bytes, support: bytes, output):
    with Image.open(after) as image:
        base = image.convert("RGB")
    if len(mask) != len(support) or len(support) != base.width * base.height:
        raise ValueError("overlay_grid_mismatch")

    change_alpha = bytes(140 if label == 1 and valid else 0
                         for label, valid in zip(mask, support, strict=True))
    unsupported_alpha = bytes(190 if not valid else 0 for valid in support)
    base.paste((112, 112, 112), mask=Image.frombytes("L", base.size, unsupported_alpha))
    base.paste((255, 0, 0), mask=Image.frombytes("L", base.size, change_alpha))
    base.save(output, format="PNG")
