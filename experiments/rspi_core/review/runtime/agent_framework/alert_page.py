"""Offline page for a trusted host. Persist human decisions separately from detections."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import base64
import json
import os
import re
import tempfile
from urllib.parse import quote

from agent_framework.alert_inbox import ReviewItem, review_order


@dataclass(frozen=True)
class ReviewCase:
    """A host-verified item bound to one run, time-ordered inputs and original mask."""

    item: ReviewItem
    run: str
    task: str
    before: Path
    after: Path
    mask: Path
    hashes: tuple[str, str, str]


def _identity(case):
    if (not isinstance(case, ReviewCase) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,90}", case.run)
            or case.task not in ("T02", "T03", "T04", "T05", "T06")
            or len(case.hashes) != 3
            or any(not re.fullmatch("[a-f0-9]{64}", x) for x in case.hashes)):
        raise ValueError("Invalid review record")
    payload = ["review-v1", case.run, case.task, *case.hashes]
    return sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _url(path, digest, root, folder):
    p = Path(path).absolute()
    if (not p.is_file() or p != p.resolve() or not p.is_relative_to(root)
            or p.suffix.lower() not in (".png", ".jpg", ".jpeg")):
        raise ValueError("Image is outside the allowed location")
    with p.open("rb") as src:
        h = sha256()
        while piece := src.read(131072):
            h.update(piece)
    if h.hexdigest() != digest:
        raise ValueError("Saved file changed since delivery")
    return quote(Path(os.path.relpath(p, folder)).as_posix(), safe="/-._")


def _extent(case):
    from PIL import Image

    with Image.open(case.mask) as image:
        if (image.mode != "L" or image.width != image.height
                or image.width * image.height != case.item.total_pixels):
            raise ValueError("Unexpected binary mask dimensions")
        hist = image.histogram()
        if hist[1] != case.item.changed_pixels or hist[0] + hist[1] != case.item.total_pixels:
            raise ValueError("Inconsistent candidate pixel count")
        x0, y0, x1, y1 = image.getbbox()
        return [x0, y0, x1, y1, image.width]


def _queue(cases, root, folder):
    order = review_order(c.item for c in cases)
    rows = []
    for i in order:
        c = cases[i]
        key = _identity(c)
        paths = [_url(p, s, root, folder)
                 for p, s in zip((c.before, c.after, c.mask), c.hashes)]
        rows.append(dict(key=key, run=c.run, task=c.task, paths=paths, n=c.item.changed_pixels,
                         total=c.item.total_pixels, flag=c.item.uncertain, extent=_extent(c)))
    if len({c["run"] for c in rows}) != len(rows):
        raise ValueError("A run was supplied twice")
    return rows


def write_review_page(destination, items, *, root):
    """Write only to a dedicated local HTML destination chosen by the host.

    Only item identifiers, local image links, the candidate extent and counts are used.
    """
    root = Path(root).resolve(strict=True)
    path = Path(destination).absolute()
    if (path != path.resolve() or not path.is_relative_to(root)
            or path.suffix.lower() != ".html" or not path.parent.is_dir()):
        raise ValueError("Invalid local output")
    batches = {"local": _queue(list(items), root, path.parent)}
    template = Path(__file__).resolve().parents[1] / "integrations/rspi/alert-inbox.html"
    document = template.read_text(encoding="utf-8")
    payload = json.dumps(batches, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    if document.count("__RS_REVIEW_ROWS__") != 1 or document.count("__RS_REVIEW_SCRIPT__") != 1:
        raise ValueError("Unexpected template")
    document = document.replace("__RS_REVIEW_ROWS__", payload)
    script = document.split('<script id="review-code">', 1)[1].split("</script>", 1)[0]
    pin = base64.b64encode(sha256(script.encode("utf-8")).digest()).decode("ascii")
    document = document.replace("__RS_REVIEW_SCRIPT__", pin)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as temp:
        temp.write(document)
    try:
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return {k: len(v) for k, v in batches.items()}
