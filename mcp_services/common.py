"""Shared wire contract; each service installs its own independent dependencies."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("rs_mcp")


class InferenceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "0.1"
    run_id: str
    summary: str
    artifacts: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    warnings: list[str]
    elapsed_seconds: float
    provenance: dict[str, Any]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def absolute_path(value: str, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty absolute local path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field} must be absolute; do not depend on the client's working directory")
    return path.resolve()


def operation_directory(output_dir: str, operation: str) -> Path:
    directory = absolute_path(output_dir, "output_dir") / f"{operation}_{uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def operation_result(directory, summary, diagnostics, started, *, artifacts=(), provenance=None, warnings=()):
    path = directory / "result.json"
    result = InferenceResult(run_id=directory.name, summary=summary,
                             artifacts=[*artifacts, {"kind": "run_record", "path": str(path)}],
                             diagnostics=diagnostics, warnings=list(warnings),
                             elapsed_seconds=time.perf_counter() - started, provenance=provenance or {})
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def validate_image(value: str, field: str, input_size: tuple[int, int] = (256, 256)) -> Path:
    path = absolute_path(value, field)
    if not path.is_file():
        raise ValueError(f"{field}: image file does not exist: {path}")
    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG"} or image.mode != "RGB" or image.size != input_size:
                raise ValueError(f"{field}: expected RGB PNG/JPEG, exactly {input_size[0]}x{input_size[1]}; no automatic resizing or channel conversion")
            image.load()
            if any("nodata" in key.casefold() for key in image.info) or image.info.get("fully_valid") == "false":
                raise ValueError(f"{field}: image declares invalid coverage; use the grid/valid-mask tools before detection")
    except OSError as exc:
        raise ValueError(f"{field}: cannot decode image: {path}") from exc
    return path


def resolve_weight(algorithm: str, filename: str, original: Path) -> Path:
    explicit = os.environ.get("RS_WEIGHT_PATH")
    if explicit:
        return absolute_path(explicit, "RS_WEIGHT_PATH")
    central = Path(os.environ.get("RS_WEIGHTS_ROOT", str(ROOT / "RS-Weight"))) / algorithm / filename
    return central.resolve() if central.is_file() else original.resolve()


class InferenceService:
    def __init__(self, *, algorithm: str, task: str, weight_path: Path,
                 backend_factory: Callable[[Path, str], Any],
                 input_size: tuple[int, int] = (256, 256), training_dataset: str | None = None,
                 semantic_labels: dict[str, str] | None = None,
                 capability_overrides: dict[str, Any] | None = None):
        self.algorithm = algorithm
        self.task = task
        self.weight_path = weight_path
        self.backend_factory = backend_factory
        self.input_size = input_size  # PIL convention: width, height.
        self.training_dataset = training_dataset or {"TinyCD": "LEVIR-CD", "MCI": "LEVIR-MCI"}.get(algorithm, "unspecified")
        self.semantic_labels = semantic_labels
        self.capability_overrides = capability_overrides or {}
        self.backend: Any = None
        self.lock = threading.Lock()
        self.weight_digest: str | None = None

    def run(self, image_before: str, image_after: str, output_dir: str) -> InferenceResult:
        # Validation precedes torch/model imports, weight loading, and directory writes.
        try:
            before = validate_image(image_before, "image_before", self.input_size)
            after = validate_image(image_after, "image_after", self.input_size)
            out = absolute_path(output_dir, "output_dir")
            if out.exists() and not out.is_dir():
                raise ValueError("output_dir must be a directory, not a file")
            if not self.weight_path.is_file():
                raise ValueError(f"Weight file missing: {self.weight_path}. Set RS_WEIGHT_PATH to your downloaded official weight")
            device = os.environ.get("RS_DEVICE", "auto")
            if device not in {"auto", "cpu", "cuda", "cuda:0"}:
                raise ValueError("RS_DEVICE must be auto, cpu, cuda or cuda:0")
            started = time.perf_counter()
            with self.lock, redirect_stdout(sys.stderr):
                loaded_now = self.backend is None
                if loaded_now:
                    self.backend = self.backend_factory(self.weight_path, device)
                prediction = self.backend.detect(before, after)
                mask = prediction.get("mask") if isinstance(prediction, dict) else prediction
                width, height = self.input_size
                if not isinstance(mask, np.ndarray) or mask.shape != (height, width) or mask.dtype != np.uint8:
                    raise RuntimeError(f"Backend must return a uint8 mask of shape {(height, width)}")
                if not np.isin(mask, [0, 1]).all():
                    raise RuntimeError("Backend returned labels outside {0,1}")
                semantics = {}
                if self.semantic_labels is not None:
                    if not isinstance(prediction, dict):
                        raise RuntimeError("Semantic backend must return mask, semantic_before and semantic_after")
                    for key in ("semantic_before", "semantic_after"):
                        semantic = prediction.get(key)
                        if not isinstance(semantic, np.ndarray) or semantic.shape != mask.shape or semantic.dtype != np.uint8:
                            raise RuntimeError(f"{key} must be uint8 with shape {mask.shape}")
                        if not np.isin(semantic, [int(label) for label in self.semantic_labels]).all():
                            raise RuntimeError(f"{key} has labels outside the declared taxonomy")
                        if np.any(semantic[mask == 0] != 0):
                            raise RuntimeError(f"{key} must use 0 outside changes; 0 inside changes remains explicitly unassigned")
                        semantics[key] = semantic
                if self.weight_digest is None:
                    self.weight_digest = sha256(self.weight_path)
                details = self.backend.provenance()
                actual_device = str(self.backend.device)

                run_id = f"{self.algorithm.lower()}_{uuid4().hex}"
                run_dir = out / run_id
                run_dir.mkdir(parents=True, exist_ok=False)
                label_path = run_dir / "mask_label.png"
                viz_path = run_dir / "mask_viz.png"
                record_path = run_dir / "result.json"
                Image.fromarray(mask, mode="L").save(label_path)
                colors = {"building_change": (255, 0, 0), "road_change": (255, 255, 0),
                          "mixed_landcover_change": (255, 255, 255), "forest_change": (0, 200, 80),
                          "forest_loss": (0, 200, 80), "semantic_landcover_change": (220, 80, 220),
                          "semantic_land_cover_change": (220, 80, 220)}
                foreground = colors.get(self.task, (255, 255, 0))
                color = np.zeros((height, width, 3), dtype=np.uint8)
                color[mask == 1] = foreground
                Image.fromarray(color, mode="RGB").save(viz_path)
                for path in (label_path, viz_path):
                    if not path.is_file() or path.stat().st_size == 0:
                        raise OSError(f"Output file was not written: {path}")
                changed = int(np.count_nonzero(mask))
                spatial = {"shape": [height, width], "reference": str(before),
                           "coordinate_system": "pixel", "origin": "top_left", "x_direction": "right",
                           "y_direction": "down", "valid_region": [0, 0, width, height],
                           "alignment_verified": False, "georeferencing": None}
                artifacts = [{"kind": "mask_label", "path": str(label_path), "encoding": "uint8",
                              "labels": {"0": "unchanged_or_other", "1": self.task}, **spatial},
                             {"kind": "mask_viz", "path": str(viz_path), "encoding": "RGB",
                              "foreground_color": {"building_change": "red", "road_change": "yellow"}.get(self.task, list(foreground)), **spatial}]
                extra_diagnostics = {}
                if semantics:
                    # A transition is reported only where binary change is predicted.
                    assigned = (mask == 1) & (semantics["semantic_before"] > 0) & (semantics["semantic_after"] > 0)
                    transition = semantics["semantic_before"].astype(np.uint16) * 256 + semantics["semantic_after"]
                    transition[~assigned] = 0
                    for kind, values in {**semantics, "transition_label": transition}.items():
                        path = run_dir / f"{kind}.png"
                        Image.fromarray(values).save(path)
                        if not path.is_file() or path.stat().st_size == 0:
                            raise OSError(f"Output file was not written: {path}")
                        artifact = {"kind": kind, "path": str(path), "encoding": "uint16" if kind == "transition_label" else "uint8",
                                    "semantic_scope": "predicted_changed_pixels_only", **spatial}
                        if kind == "transition_label":
                            artifact["decoding"] = "0=no assigned transition (unchanged or unassigned semantics); otherwise before_class*256+after_class"
                        else:
                            artifact["labels"] = self.semantic_labels
                        artifacts.append(artifact)
                    codes, counts = np.unique(transition[assigned], return_counts=True)
                    extra_diagnostics["transitions"] = [{"before_class": int(code) // 256,
                        "after_class": int(code) % 256,
                        "before_label": self.semantic_labels[str(int(code) // 256)],
                        "after_label": self.semantic_labels[str(int(code) % 256)], "pixels": int(count)}
                        for code, count in zip(codes, counts)]
                    extra_diagnostics["same_class_changed_pixels"] = int(np.count_nonzero(assigned & (semantics["semantic_before"] == semantics["semantic_after"])))
                    extra_diagnostics["semantic_unassigned_changed_pixels"] = int(np.count_nonzero((mask == 1) & ~assigned))
                    extra_diagnostics["semantic_scope"] = "predicted_changed_pixels_only; class estimates are not ground truth"
                artifacts.append({"kind": "run_record", "path": str(record_path)})
                result = InferenceResult(
                    run_id=run_id,
                    summary=f"{self.algorithm}: {changed} predicted {self.task} pixels; not an object count or a quality guarantee.",
                    artifacts=artifacts,
                    diagnostics={"changed_pixels": changed, "total_pixels": int(mask.size),
                                 "changed_fraction": changed / mask.size, "area_unit": "pixel",
                                 "model_loaded_this_call": loaded_now,
                                 "elapsed_includes_first_load_when_needed": True,
                                 "elapsed_includes_weight_hash_and_image_writes": True,
                                 "elapsed_excludes_final_record_write": True, **extra_diagnostics},
                    warnings=["Inputs must already share a spatial grid; this tool does not check or correct alignment.",
                              "Binary change does not distinguish construction from demolition; no calibrated confidence or square-metre area is returned."] +
                             (["Semantic and transition labels are estimated only in predicted changed pixels; same-class changes remain possible."] if semantics else []) +
                             list(self.capability_overrides.get("warnings", [])),
                    elapsed_seconds=time.perf_counter() - started,
                    provenance={"algorithm": self.algorithm, "task": self.task, "device": actual_device,
                                "weight_path": str(self.weight_path), "weight_sha256": self.weight_digest,
                                "python_executable": sys.executable,
                                "inputs": {"image_before": str(before), "image_after": str(after)},
                                "algorithm_details": details},
                )
                record_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
                return result
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("%s inference failed", self.algorithm)
            raise ToolError(f"{self.algorithm} inference failed ({type(exc).__name__}): {exc}") from exc


def build_server(service: InferenceService, name: str, tool_name: str, description: str) -> FastMCP:
    if os.environ.get("RS_MCP_DEBUG_STACK_SECONDS"):
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ["RS_MCP_DEBUG_STACK_SECONDS"]), repeat=True)
    width, height = service.input_size
    server = FastMCP(name, instructions=f"Local inference only. Inputs must be aligned RGB {width}x{height} PNG/JPEG files. No training or testing tools are exposed.")
    register_detector(server, service, tool_name, description, resource_id=service.algorithm.lower())
    return server


def register_detector(server: FastMCP, service: InferenceService, tool_name: str, description: str, *, resource_id=None):
    width, height = service.input_size
    @server.tool(name=tool_name, description=description, annotations=ToolAnnotations(
        title=description.split(".")[0], readOnlyHint=False, destructiveHint=False,
        idempotentHint=False, openWorldHint=False))
    def detect(
        image_before: str = Field(description=f"Absolute local path of T1, before-change RGB PNG/JPEG, exactly {width}x{height}."),
        image_after: str = Field(description=f"Absolute local path of T2, after-change RGB PNG/JPEG, exactly {width}x{height}, aligned with T1."),
        output_dir: str = Field(description="Absolute local output directory; a unique child directory is created, without modifying inputs."),
    ) -> InferenceResult:
        return service.run(image_before, image_after, output_dir)

    @server.resource(f"rs://capabilities/{resource_id or tool_name}")
    def capability_profile() -> str:
        """Read the algorithm's supported task and limits, without loading its model."""
        profile = {
            "schema_version": "0.1", "algorithm": service.algorithm, "tool_name": tool_name,
            "task": service.task, "input_modality": "RGB optical",
            "input_formats": ["PNG", "JPEG"], "input_size": list(service.input_size),
            "input_paths": "absolute paths on the MCP server computer",
            "alignment": "inputs must already be aligned; not checked or corrected here",
            "automatic_resize": False, "supported_devices": ["cpu", "cuda:0"],
            "device_selection": "server environment RS_DEVICE; auto prefers CUDA when available",
            "training_dataset": service.training_dataset,
            "available_for_inference": service.weight_path.is_file(),
            "output_labels": {"0": "unchanged_or_other", "1": service.task},
            "original_target_class": 1 if service.algorithm == "MCI" else None,
            "output_artifacts": ["mask_label", "mask_viz", "run_record"] + (["semantic_before", "semantic_after", "transition_label"] if service.semantic_labels else []),
            "area_unit": "pixel", "reports_construction_or_demolition": False,
            "reports_calibrated_confidence": False, "training_tool_exposed": False,
            "model_loading": "lazy, cached within this service process",
            "integration_validation_scope": "protocol and sample numerical compatibility; not autonomous scheduling or cross-dataset accuracy",
        }
        if service.semantic_labels:
            profile["semantic_labels"] = service.semantic_labels
            profile["semantic_scope"] = "predicted_changed_pixels_only"
        profile.update(service.capability_overrides)
        return json.dumps(profile, ensure_ascii=False)

    return server
