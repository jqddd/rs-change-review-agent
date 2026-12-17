"""Run a short sequence through an existing fixed detector in one MCP session."""
import hashlib
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field


MAX_PROBE_PAIRS = 20


class ProbePair(BaseModel):
    image_before: str
    image_after: str


class ProbeMask(BaseModel):
    mask_path: str
    sha256: str
    input_sha256: dict[str, str]


class ProbeResult(BaseModel):
    checkpoint_sha256: str
    masks: list[ProbeMask] = Field(min_length=10, max_length=MAX_PROBE_PAIRS)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_probe(pairs, output_dir, predict_mask, checkpoint):
    directory = Path(output_dir)
    if not directory.is_absolute() or not 10 <= len(pairs) <= MAX_PROBE_PAIRS:
        raise ValueError("Expected a bounded probe and an absolute output directory")
    directory = directory / uuid4().hex
    directory.mkdir(parents=True)
    masks = []
    for i, pair in enumerate(pairs):
        paths = dict(before=pair.image_before, after=pair.image_after)
        if not all(Path(path).is_absolute() for path in paths.values()):
            raise ValueError("Expected absolute input paths")
        hashes = {role: file_sha(path) for role, path in paths.items()}
        output = directory / f"view_{i:02d}.png"
        predict_mask(pair.image_before, pair.image_after, output)
        if hashes != {role: file_sha(path) for role, path in paths.items()}:
            raise ValueError("Probe input changed during inference")
        masks.append(ProbeMask(mask_path=str(output), sha256=file_sha(output), input_sha256=hashes))
    return ProbeResult(checkpoint_sha256=checkpoint, masks=masks)
