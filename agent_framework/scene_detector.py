"""Bind existing M5 detector receipts to one Scene C target and checkpoint."""

from hashlib import file_digest
import json
from pathlib import Path

from PIL import Image

from .scene_delivery import validate_label_image


REGISTERED_TOOLS = {
    "tinycd": "rs_tinycd_detect_buildings",
    "tinycd_whu": "rs_tinycd_whu_detect_buildings",
    "bit": "rs_bit_detect_buildings",
    "changeformer_levir": "rs_changeformer_levir_detect_buildings",
    "snunet": "rs_snunet_c16_detect_buildings",
    "ddpm_cd": "rs_ddpm_cd_detect_buildings",
    "changer_s2looking": "rs_changer_s2looking_detect_buildings",
}
EXPERT_TOOLS = {name: f"{name}_detect_building_change"
                for name in ("schanger_plus", "bandon_tinycd", "gz_dminet", "mci")}
_TOOLS = {
    **EXPERT_TOOLS,
    **REGISTERED_TOOLS,
    "schanger": "schanger_detect_building_change",
    "fotbcd_hybridsiam": "fotbcd_detect_building_change",
}


def native_size(backend):
    return (1024, 1024) if backend == "changer_s2looking" else (256, 256)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _payload(response: dict) -> dict:
    if response.get("isError") is not False:
        raise RuntimeError("M5 tool call failed")
    payload = response.get("structuredContent")
    if payload is None:
        content = response.get("content", [])
        if len(content) != 1 or content[0].get("type") != "text":
            raise RuntimeError("M5 tool returned no structured result")
        payload = json.loads(content[0].get("text", ""))
    if not isinstance(payload, dict):
        raise RuntimeError("M5 tool result must be a JSON object")
    return payload


def _receipt_path(payload: dict, *, tinycd: bool, arguments: dict,
                  checkpoint_sha256: str) -> tuple[Path, int | None]:
    if tinycd:
        provenance = payload.get("provenance", {})
        if provenance.get("weight_sha256") != checkpoint_sha256:
            raise ValueError("TinyCD receipt does not match the active checkpoint")
        inputs = provenance.get("inputs", {})
        if any(not inputs.get(role) or Path(inputs[role]).resolve() != Path(arguments[role]).resolve()
               for role in ("image_before", "image_after")):
            raise ValueError("TinyCD receipt does not match the input pair")
        masks = [row.get("path") for row in payload.get("artifacts", []) if row.get("kind") == "mask_label"]
        if len(masks) != 1:
            raise ValueError("Expected one TinyCD label mask")
        raw = masks[0]
        changed = payload.get("diagnostics", {}).get("changed_pixels")
    else:
        raw = payload.get("mask_path")
        changed = payload.get("changed_pixels")
    if not isinstance(raw, str) or not Path(raw).is_absolute():
        raise ValueError("M5 receipt is missing an absolute mask path")
    return Path(raw).resolve(strict=True), changed


async def detect_buildings(invoke, *, backend: str, before: Path, after: Path, work: Path,
                           checkpoint: Path, checkpoint_sha256: str, output_root: Path | None = None,
                           scoped_output: bool = False) -> dict:
    """Invoke the chosen backend. The host owns the service/weight binding and its private output root."""
    if backend not in _TOOLS:
        raise ValueError(f"Unknown M5 backend {backend!r}")
    work = work.resolve(strict=True)
    if not work.is_dir() or any(work.iterdir()):
        raise ValueError("M5 requires an empty private working directory")
    size = native_size(backend)
    for path in (before, after):
        with Image.open(path) as image:
            if image.size != size or image.mode != "RGB":
                raise ValueError(f"M5 backend requires a {size[0]}x{size[1]} RGB tile for each date")
    paths = {"before_sha256": before, "after_sha256": after, "checkpoint_sha256": checkpoint}
    hashes = {key: _sha256(path) for key, path in paths.items()}
    if hashes["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("M5 checkpoint file does not match its registered SHA-256")
    standard = backend in REGISTERED_TOOLS
    if scoped_output and (backend not in {"schanger", "fotbcd_hybridsiam"} or output_root is not None):
        raise ValueError("Invalid per-tile building adapter")
    expert_receipt = scoped_output or backend in EXPERT_TOOLS
    raw_root = (work / "raw") if standard or output_root is None else output_root.resolve()
    if raw_root == work:
        raise ValueError("M5 raw output must be separate from its working directory")
    raw_root.mkdir(exist_ok=True)
    if any(raw_root.iterdir()):
        raise ValueError("M5 requires an empty raw output directory for this session")
    arguments = {"image_before": str(before), "image_after": str(after)}
    if standard or scoped_output:
        arguments["output_dir"] = str(raw_root)
    payload = _payload(await invoke(backend, _TOOLS[backend], arguments))
    if backend == "ddpm_cd":
        from .domain_registry import building_specs
        diffusion = building_specs()[_TOOLS[backend]]["components"][0]
        details = payload.get("provenance", {}).get("algorithm_details", {})
        if details.get("diffusion_weight_sha256") != diffusion["sha256"]:
            raise ValueError("DDPM-CD diffusion receipt mismatch")
    if expert_receipt and payload.get("weight_sha256") != checkpoint_sha256:
        raise ValueError("Expert receipt does not match the active checkpoint")
    if any(_sha256(path) != hashes[key] for key, path in paths.items()):
        raise ValueError("M5 input or checkpoint changed during inference")
    raw, reported_changed = _receipt_path(payload, tinycd=standard, arguments=arguments,
                                          checkpoint_sha256=checkpoint_sha256)
    if not raw.is_relative_to(raw_root):
        raise ValueError("M5 mask is outside the current private output directory")
    mask = work / "mask.png"
    with Image.open(raw) as image:
        if image.format != "PNG" or image.mode != "L" or image.size != size:
            raise ValueError("M5 output must be a matching single-channel PNG tile")
        validate_label_image(image, size)
        histogram = image.histogram()
        labels = {label for label, count in enumerate(histogram) if count}
        if labels <= {0, 1}:
            changed = histogram[1]
        elif labels <= {0, 255}:
            changed = histogram[255]
            image = image.point(lambda value: int(value == 255))
        else:
            raise ValueError("M5 output contains non-binary labels")
        if reported_changed is not None and (type(reported_changed) is not int or reported_changed != changed):
            raise ValueError("M5 receipt count disagrees with its label mask")
        image.save(mask, format="PNG")
    (work / "detector-receipt.json").write_text(json.dumps({
        "backend": backend, "tool": _TOOLS[backend], **hashes, "raw_mask": str(raw),
        "raw_mask_sha256": _sha256(raw), "changed_pixels": changed,
        "checkpoint_binding": "tool_receipt" if standard or expert_receipt else "host_deployment",
    }, indent=2) + "\n", encoding="utf-8")
    return {"mask": mask, "mask_sha256": _sha256(mask), "backend": backend, **hashes}
