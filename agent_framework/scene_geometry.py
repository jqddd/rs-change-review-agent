"""Scene C geometry decisions from locally verified evidence, before M5.

Build the evidence objects in trusted application code from inspected inputs and
tool receipts. In particular, a match in dimensions or CRS, a model declaration,
and the legacy translation inspector's internal alignment checks do not establish
GeometryStatus.VERIFIED. That status requires independent content evidence for
the target area. Any coverage mask is on the target crop of the T1 pixel grid.
"""

from dataclasses import dataclass
from enum import StrEnum
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

Target = tuple[int, int, int, int]  # x, y, width, height, in T1 pixels


class Correspondence(StrEnum):
    TRUSTED = "trusted"
    UNKNOWN = "unknown"
    MISMATCH = "mismatch"


class GridStatus(StrEnum):
    COMPARABLE = "comparable"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"


class GeometryStatus(StrEnum):
    VERIFIED = "verified"
    UNKNOWN = "unknown"
    MISALIGNED = "misaligned"
    MISMATCH = "mismatch"
    CONFLICT = "conflict"


class GeometryRoute(StrEnum):
    STRICT_FULL = "strict_full"
    STRICT_PARTIAL = "strict_partial"
    AUTHORIZED_ESTIMATE = "authorized_estimate"
    DIAGNOSIS = "diagnosis"


def legacy_geometry_status(status: str, reason: str) -> GeometryStatus:
    """Interpret the trusted phase/ECC tool's older diagnostics conservatively."""
    if status == "misaligned":
        return GeometryStatus.MISALIGNED
    if status == "refused" or reason in {
        "conflicting_local_displacement", "ecc_disagrees_with_phase_initialization",
    }:
        return GeometryStatus.CONFLICT
    return GeometryStatus.UNKNOWN


@dataclass(frozen=True)
class FileBinding:
    path: Path
    sha256: str

    def current(self) -> bool:
        try:
            return self == bind_file(self.path)
        except (OSError, RuntimeError):
            return False


def bind_file(path: str | Path) -> FileBinding:
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return FileBinding(path, file_digest(stream, "sha256").hexdigest())


@dataclass(frozen=True)
class PairBinding:
    before: FileBinding
    after: FileBinding
    target: Target

    def current(self) -> bool:
        return self.before.current() and self.after.current()


def bind_pair(before: str | Path, after: str | Path, *, target: Target) -> PairBinding:
    x, y, width, height = target
    if any(type(value) is not int for value in target) or min(x, y) < 0 or min(width, height) < 1:
        raise ValueError("target must be an integer (x, y, width, height) pixel rectangle")
    pair = PairBinding(bind_file(before), bind_file(after), (x, y, width, height))
    with Image.open(pair.before.path) as image:
        if x + width > image.width or y + height > image.height:
            raise ValueError("target outside the T1 grid")
    if not pair.current():
        raise ValueError("input changed while binding target")
    return pair


@dataclass(frozen=True)
class SourceEvidence:
    pair: PairBinding
    correspondence: Correspondence
    receipt: FileBinding


@dataclass(frozen=True)
class InputSupport:
    pair: PairBinding
    grid: GridStatus
    quality_usable: bool
    valid_mask: FileBinding


@dataclass(frozen=True)
class GeometryCheck:
    pair: PairBinding
    status: GeometryStatus
    receipt: FileBinding
    verified_mask: FileBinding | None = None  # None with VERIFIED means the whole target


@dataclass(frozen=True)
class Candidate:
    inputs: InputSupport
    geometry: GeometryCheck | None = None


@dataclass(frozen=True)
class RepairEvidence:
    original: PairBinding
    candidate: Candidate
    valid_mask: FileBinding
    receipt: FileBinding


@dataclass(frozen=True)
class GeometryDecision:
    route: GeometryRoute
    reason: str
    pair: PairBinding | None = None
    support: bytes = b""  # row-major uint8 0/1 on pair.target
    repair_reason: str | None = None

    @property
    def covered_pixels(self) -> int:
        return self.support.count(1)


def _mask(binding: FileBinding, target: Target) -> Image.Image:
    data = binding.path.read_bytes()
    if sha256(data).hexdigest() != binding.sha256:
        raise ValueError("stale_support_mask")
    with Image.open(BytesIO(data)) as image:
        if "A" in image.getbands():
            raise ValueError("support_mask_has_transparency")
        if image.size != target[2:] or image.mode not in ("L", "1"):
            raise ValueError("support_mask_grid_mismatch")
        image.load()
        if "transparency" in image.info:
            raise ValueError("support_mask_has_transparency")
        if image.mode == "1":
            return image.convert("L").point([0] + [1] * 255)
        if image.getextrema()[1] > 1:
            raise ValueError("support_mask_requires_0_or_1")
        return image.copy()


def _assess(
    pair: PairBinding, candidate: Candidate, *, repair_mask: FileBinding | None = None,
) -> tuple[str, bytes]:
    inputs, check = candidate.inputs, candidate.geometry
    if inputs.pair != pair or (check is not None and check.pair != pair):
        return "evidence_pair_or_target_mismatch", b""
    if inputs.grid is GridStatus.CONFLICT:
        return "grid_conflict", b""
    if check is not None:
        if not isinstance(check.status, GeometryStatus) or not check.receipt.current():
            return "geometry_receipt_invalid", b""
        if check.status in (GeometryStatus.MISMATCH, GeometryStatus.CONFLICT, GeometryStatus.MISALIGNED):
            return "geometry_" + check.status, b""
    if inputs.grid is not GridStatus.COMPARABLE:
        return "grid_unverified", b""
    if inputs.quality_usable is not True:
        return "quality_unusable_or_unknown", b""
    try:
        x, y, width, height = pair.target
        with Image.open(pair.after.path) as image:
            if x + width > image.width or y + height > image.height:
                return "target_outside_comparable_after_grid", b""
        valid = _mask(inputs.valid_mask, pair.target)
        if repair_mask is not None:
            valid = ImageChops.darker(valid, _mask(repair_mask, pair.target))
        if check is not None and check.status is GeometryStatus.VERIFIED and check.verified_mask is not None:
            valid = ImageChops.darker(valid, _mask(check.verified_mask, pair.target))
    except (OSError, ValueError) as exc:
        return str(exc) if isinstance(exc, ValueError) else "support_mask_unreadable", b""
    if not valid.getbbox():
        return "no_supported_target_pixels", b""
    if check is not None and check.status is GeometryStatus.VERIFIED:
        return "target_geometry_verified", valid.tobytes()
    return "geometry_unknown", valid.tobytes()


def _assess_repair(original: PairBinding, repair: RepairEvidence) -> tuple[str, bytes]:
    pair = repair.candidate.inputs.pair
    if repair.original != original or pair.before != original.before or pair.target != original.target:
        return "repair_origin_or_target_mismatch", b""
    if pair.after.sha256 == original.after.sha256:
        return "repair_unchanged_bytes", b""
    if not pair.current() or not repair.receipt.current():
        return "repair_input_or_receipt_changed", b""
    return _assess(pair, repair.candidate, repair_mask=repair.valid_mask)


def adjudicate_geometry(
    original: PairBinding,
    source: SourceEvidence | None,
    original_check: Candidate,
    *,
    repair: RepairEvidence | None = None,
    estimate_authorized: bool = False,
    strict_measurement: bool = True,
) -> GeometryDecision:
    """Choose full, partial, estimated, or diagnostic output for this target.

    The caller must enforce the returned input bindings and support at execution.
    RGB models requiring full-valid inputs may only use genuinely valid windows.
    """
    if not original.current():
        return GeometryDecision(GeometryRoute.DIAGNOSIS, "original_input_changed")
    if source is not None:
        if (source.pair != original or not isinstance(source.correspondence, Correspondence)
                or not source.receipt.current()):
            return GeometryDecision(GeometryRoute.DIAGNOSIS, "source_evidence_invalid")
        if source.correspondence is Correspondence.MISMATCH:
            return GeometryDecision(GeometryRoute.DIAGNOSIS, "source_pair_mismatch")

    reason, support = _assess(original, original_check)
    if reason in ("geometry_mismatch", "geometry_conflict", "grid_conflict",
                  "evidence_pair_or_target_mismatch", "geometry_receipt_invalid"):
        return GeometryDecision(GeometryRoute.DIAGNOSIS, reason)
    selected, repair_reason = original, None
    verified = reason == "target_geometry_verified"
    target_pixels = original.target[2] * original.target[3]
    if repair is not None and not (verified and support.count(1) == target_pixels):
        repair_reason, repaired_support = _assess_repair(original, repair)
        if repair_reason == "target_geometry_verified":
            # A repair may extend strict support without losing established pixels.
            if not verified or (repaired_support.count(1) > support.count(1)
                                and all(not a or b for a, b in zip(support, repaired_support, strict=True))):
                selected = repair.candidate.inputs.pair
                reason, support, verified = repair_reason, repaired_support, True
            else:
                repair_reason = "repair_does_not_extend_verified_support"
    if verified:
        if not selected.current():
            return GeometryDecision(GeometryRoute.DIAGNOSIS, "selected_input_changed")
        route = GeometryRoute.STRICT_FULL if support.count(1) == target_pixels else GeometryRoute.STRICT_PARTIAL
        return GeometryDecision(route, reason, selected, support, repair_reason)
    if repair_reason in ("geometry_conflict", "geometry_mismatch"):
        return GeometryDecision(GeometryRoute.DIAGNOSIS, repair_reason, repair_reason=repair_reason)
    if (reason == "geometry_unknown" and source is not None
            and source.correspondence is Correspondence.TRUSTED
            and estimate_authorized is True and strict_measurement is False):
        if not original.current():
            return GeometryDecision(GeometryRoute.DIAGNOSIS, "original_input_changed")
        return GeometryDecision(GeometryRoute.AUTHORIZED_ESTIMATE, "authorized_original_estimate",
                                original, support, repair_reason)
    return GeometryDecision(GeometryRoute.DIAGNOSIS, reason, repair_reason=repair_reason)
