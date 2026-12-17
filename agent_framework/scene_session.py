"""Run one Scene C request using the existing local scene adapters."""

import asyncio
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from time import perf_counter

from PIL import Image

from .scene_delivery import validate_label_image
from .scene_geometry import (
    Candidate, Correspondence, GeometryCheck, GeometryDecision, GeometryRoute, GeometryStatus,
    GridStatus, InputSupport, SourceEvidence, adjudicate_geometry, bind_file, bind_pair,
)
from .scene_overlay import OVERLAY_LEGEND, render_change_overlay
from .scene_status import DeliveryReceipt, MaskScope, evaluate_scene_status


_REQUEST_FIELDS = (
    "id", "manifest_sha256", "before_sha256", "after_sha256",
    "intent", "target", "declared_source",
)
_QUESTIONS = {"building": ["pixels", "regions"]}
_REGION_MIN_PIXELS = 6
_SMALL_REGION_LIMIT = 16
_ACTIONS = ("inspect", "geometry", "detect", "review", "statistics", "diagnose")
_NEXT = {
    "new": ("inspect",), "inspected": ("geometry",), "eligible": ("detect",),
    "detected": ("review", "statistics"), "reviewed": ("statistics",), "measured": ("review",),
}
_HELP = {
    "layout_unconfirmed": "没有足够的同位置影像结构支持初筛，未执行变化检测。",
    "source_registration_missing": "请部署方登记本次有序双期原图和目标范围。",
    "source_registration_mismatch": "请部署方核对原图顺序、目标范围、来源声明和授权。",
    "source_conflict": "请核对已登记来源并纠正来源声明。",
    "source_pair_mismatch": "请提供同一母景对应的两期原图。",
    "not_temporal_pair": "请提供真正的前后两期原图。",
    "source_not_verified": "请部署方补充可核对的真实来源。",
    "unregistered_raster_sidecar": "请提供已登记且自包含的双期原图，并内嵌有效区和网格信息。",
    "ambiguous_source_frames": "请为每个时相提供单帧原图。",
    "ambiguous_source_orientation": "请提供方向明确的双期原图。",
    "unsupported_source_format": "请向部署方确认可用的原图格式。",
    "grid_metadata_disagree": "请核对双期原图的物理网格。",
    "invalid_target": "请核对目标窗的坐标和尺寸。",
    "target_out_of_bounds": "请将目标窗设在双期原图覆盖范围内。",
    "requires_rgb256_target": "请提供可处理的 256×256 目标窗。",
    "requires_rgb8_source": "请提供每通道为 8 位的 RGB 原图，可内嵌透明通道。",
    "quality_unusable_or_unknown": "请补充两期清晰原图及真实有效区。",
    "insufficient_texture": "请补充有足够可辨地物纹理的原图或扩大目标范围。",
    "suspected_sharpness_loss": "请补充更清晰的同区域双期原图。",
    "no_supported_target_pixels": "请补充两期覆盖目标的原图。",
    "explicit_support_unverified": "本次未核验目标范围内的有效输入。请核对原图的有效区信息后新建尝试。",
    "geometry_unknown": "请补充目标区域的独立几何证据或带真实外围像素的母图。",
    "grid_unverified": "请核对两期物理网格并补充可比坐标依据。",
    "geometry_conflict": "请复核目标区几何冲突并补充独立地标。",
    "geometry_mismatch": "请核对两期影像是否对应同一区域。",
    "geometry_misaligned": "请提供经独立核验的已配准图对。",
    "incomplete_target_support": "如果目标窗缺少有效像素，请补充覆盖目标窗的两期原图。如果输入像素完整但几何支持仍不足，请核对目标区的对齐证据。",
    "no_same_domain_backend": "请部署方核验并启用同源检测模型及权重。",
    "no_adaptive_backend": "本次核准的模型未通过建筑变化候选筛选，请核对权重和输入要求。",
    "no_unique_fixed_backend": "请部署方为该来源保留唯一已核验的固定检测后端。",
    "mask_review_rejected": "请核查当前候选掩膜和有效范围后重新处理。",
}
_FAILURE_HELP = {
    "input_sha_mismatch": "登记后的原图文件发生变化，请按原有双期顺序核对原图并重试。",
    "checkpoint_sha_mismatch": "请部署方核对已登记后端及实际权重后重试。",
    "bound_artifact_changed": "本次运行的已绑定文件发生变化，请重新开始一次尝试。",
}
_INPUT_COVERAGE_REASONS = {"no_supported_target_pixels", "incomplete_target_support"}


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def _absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("absolute_path_required")
    return path


def _inside(value, directory):
    path = _absolute(value).resolve(strict=True)
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("artifact_outside_step")
    return path


def _pinned(*bindings):
    if any(not binding.current() for binding in bindings):
        raise ValueError("bound_artifact_changed")


def _pair_files(pair):
    return pair.before, pair.after


def _questions_malformed(questions):
    return not isinstance(questions, dict) or not questions or any(
        not isinstance(fields, list) or not fields
        or any(not isinstance(field, str) or not field for field in fields)
        for fields in questions.values()
    )


def _png(binding, size, labels):
    with Image.open(binding.path) as image:
        try:
            validate_label_image(image, size)
        except ValueError as exc:
            raise ValueError("invalid_label_grid") from exc
        data = image.tobytes()
    if set(data) - labels:
        raise ValueError("invalid_label_values")
    _pinned(binding)
    return data


def _foreground_pixels(mask, support):
    return sum(label for label, valid in zip(mask, support, strict=True) if valid)


def _request_target(value):
    if (isinstance(value, (tuple, list)) and len(value) == 4 and all(type(v) is int for v in value)
            and min(value[:2]) >= 0 and min(value[2:]) > 0):
        return list(value)
    return None


class SceneSession:
    """Own the private, ordered steps and public deliverable of one attempt."""

    def __init__(self, invoke, *, request: dict, registration: dict | None,
                 backends: dict, work: Path, attempt: int = 1,
                 assist_statistics: bool = False, references=None, web_mode=None):
        if web_mode not in (None, "quick", "strict"):
            raise ValueError("invalid_web_mode")
        self._web_mode = web_mode
        self._quick = web_mode == "quick" and request.get("intent") == "estimate_allowed"
        self._references = references
        self._screen = (references is not None and registration is None
                        and request.get("intent") == "estimate_allowed")
        self._invoke_tool = invoke
        self._request = deepcopy(request)
        self._registration = deepcopy(registration)
        self._backends = deepcopy(backends)
        self._work = _absolute(work)
        self._work.mkdir(parents=True, exist_ok=True)
        self._work = self._work.resolve()
        if any(self._work.iterdir()):
            raise ValueError("attempt_work_directory_not_empty")
        if type(attempt) is not int or attempt < 1 or type(assist_statistics) is not bool:
            raise ValueError("invalid_attempt_configuration")
        self._attempt = attempt
        self._assist_statistics = assist_statistics
        self._lock = asyncio.Lock()
        self._stage = "new"
        self._outcome = "incomplete"
        self._reason = "awaiting_inspect"
        self._source = None
        self._quality = None
        self._input_valid_pixels = None
        self._geometry_evidence = None
        self._measured = None
        self._review_receipt = None
        self._review_scope = None
        self._small_regions = {"small_region_count": None, "small_region_pixels": None}
        self._available = []
        self._proposed = None
        self._fixed = False
        self._backend = None
        self._checkpoint_sha256 = None
        self._delivery = None
        self._publication = None
        self._actions = []
        self._calls = []

    def result(self) -> dict:
        """Return a private, JSON-serializable snapshot for the trusted host."""
        return json.loads(json.dumps({
            "id": self._request.get("id"), "attempt": self._attempt, "stage": self._stage,
            "outcome": self._outcome, "reason": self._reason, "backend": self._backend,
            "checkpoint_sha256": self._checkpoint_sha256,
            "request": self._request, "source": self._source, "quality": self._quality,
            "geometry": self._geometry_evidence, "actions": self._actions,
            "calls": self._calls,
            "tool_calls": len(self._calls),
            "successful_calls": sum(call["success"] for call in self._calls),
            "mask": None, "support": None, "report": None, "overlay": None,
            "changed_pixels": None, "valid_pixels": None, "change_ratio": None, "public_delivery": False,
            "publication": self._publication,
            **self._small_regions,
            **(self._delivery or {}),
            **(self._diagnostic_scope() if self._outcome == "diagnosis" else {}),
        }, default=str, allow_nan=False))

    async def _invoke(self, service, tool, arguments):
        started = perf_counter()
        call = {"service": service, "tool": tool, "arguments": deepcopy(arguments),
                "success": False, "stage": self._actions[-1]["action"]}
        self._calls.append(call)
        try:
            response = await self._invoke_tool(service, tool, arguments)
            call["response"] = deepcopy(response)
            call["success"] = isinstance(response, dict) and response.get("isError", False) is False
            return response
        except Exception as exc:
            call["error"] = {"type": type(exc).__name__, "detail": str(exc)}
            raise
        finally:
            call["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
            _json(self._work / f"call-{len(self._calls):03}.json", call)

    def _step(self, action):
        path = self._work / f"{len(self._actions):03}-{action}"
        path.mkdir()
        return path

    def _response(self, reason, *, next_action=None, **details):
        scope = self._diagnostic_scope() if self._outcome == "diagnosis" else {}
        return {"outcome": self._outcome, "reason": reason,
                "next_action": next_action, **scope, **details}

    def _m1_checked(self):
        return any(call["service"] == "scene_review" and call["tool"] == "rs_inspect_pair_grid"
                   and call["stage"] == "inspect" and call["success"] for call in self._calls)

    def _diagnostic_scope(self):
        target = _request_target(self._request.get("target"))
        return dict(target_pixels=target[2] * target[3] if target else None,
                    input_valid_pixels=self._input_valid_pixels,
                    report_covered_pixels=0, public_delivery=False)

    def _diagnosis(self, reason):
        self._stage, self._outcome, self._reason = "terminal", "diagnosis", reason
        guidance = ("本次尝试已主动提前终止。请用新尝试继续检查目标区域。" if reason == "diagnosis_requested" else
                    _HELP.get(reason, "请核对输入与任务范围后重新处理。"))
        return self._response(reason, guidance=guidance)

    async def act(self, action: str, **kwargs) -> dict:
        async with self._lock:
            entry = {"action": action, "arguments": deepcopy(kwargs)}
            self._actions.append(entry)
            started = perf_counter()
            had_delivery, previous_publication = self._delivery is not None, self._publication
            try:
                response = await self._act(action, deepcopy(kwargs))
                entry["response"] = response
                entry["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
                if self._publication is not previous_publication:
                    entry["publication"] = deepcopy(self._publication)
                _json(self._work / f"action-{len(self._actions):03}.json", entry)
                return deepcopy(response)
            except Exception as exc:
                reason = str(exc) if str(exc) in _FAILURE_HELP else "step_failed"
                if self._delivery is not None and not had_delivery:
                    entry["receipt_error"] = str(exc)
                    return deepcopy(entry["response"])
                if not had_delivery:
                    self._stage, self._outcome, self._reason = "terminal", "technical_failure", reason
                response = self._response(reason, guidance=_FAILURE_HELP.get(
                    reason, "请联系部署方核对运行回执后重试。",
                ))
                entry.update(response=response, error={"type": type(exc).__name__, "detail": str(exc)},
                             elapsed_ms=round((perf_counter() - started) * 1000, 3))
                if self._publication is not previous_publication:
                    entry["publication"] = deepcopy(self._publication)
                try:
                    _json(self._work / f"action-{len(self._actions):03}.json", entry)
                except OSError as write_error:
                    entry["receipt_error"] = str(write_error)
                return response

    async def _act(self, action, kwargs):
        if self._stage == "terminal":
            return self._response("attempt_finished")
        if action not in _ACTIONS:
            return self._response("unknown_action", available_actions=list(_ACTIONS))
        if action == "diagnose" and not kwargs:
            return self._diagnosis("diagnosis_requested")
        expected = _NEXT[self._stage]
        if action not in expected:
            return self._response("step_out_of_order", next_action=expected[0], available_actions=list(expected))
        allowed = {"detect": {"backend", "selection_reason"}, "statistics": {"questions"},
                   "geometry": {"backend", "selection_reason"} if self._screen else set()}.get(action, set())
        if kwargs.keys() - allowed:
            return self._response("invalid_action_parameters", next_action=action)
        if action == "detect" or (action == "geometry" and self._screen):
            if "selection_reason" in kwargs:
                reason = kwargs.pop("selection_reason")
                if self._references is None or not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 400:
                    return self._response("invalid_action_parameters", next_action=action)
            backend = kwargs.get("backend")
            if not isinstance(backend, str) or backend not in self._available:
                return self._response("backend_unavailable", next_action=action,
                                      backends=list(self._available))
            if action == "geometry":
                self._proposed = kwargs.pop("backend")
        if action == "statistics":
            questions = kwargs.get("questions")
            if "questions" not in kwargs and self._assist_statistics:
                kwargs = {"questions": deepcopy(_QUESTIONS)}
                self._actions[-1]["statistics_assisted"] = True
            elif questions == {"building": ["regions", "pixels"]}:
                kwargs = {"questions": deepcopy(_QUESTIONS)}
                self._actions[-1]["statistics_order_normalized"] = True
            elif questions != _QUESTIONS:
                malformed = _questions_malformed(questions)
                reason = "statistics_questions_required" if malformed else "unsupported_statistics_questions"
                return self._response(reason, next_action=action,
                                      expected_questions=deepcopy(_QUESTIONS))
        return await getattr(self, f"_{action}")(self._step(action), **kwargs)

    async def run_fixed(self) -> dict:
        """Execute the same steps with a single trusted same-domain backend."""
        if self._stage != "new":
            raise ValueError("fixed_run_requires_new_session")
        self._fixed = True
        for action in _ACTIONS[:-1]:
            if action == "detect" and len(self._available) != 1:
                async with self._lock:
                    self._actions.append({"action": "diagnose", "arguments": {},
                                          "response": self._diagnosis("no_unique_fixed_backend")})
                    _json(self._work / f"action-{len(self._actions):03}.json", self._actions[-1])
                    return self._actions[-1]["response"]
            kwargs = {}
            if action == "detect":
                kwargs["backend"] = self._available[0]
            elif action == "statistics":
                kwargs["questions"] = deepcopy(_QUESTIONS)
            response = await self.act(action, **kwargs)
            if response["outcome"] != "incomplete" or response["reason"] == "attempt_finished":
                break
        return response

    def _validate_registration(self):
        request, relation = self._request, self._registration
        if (any(field not in request for field in _REQUEST_FIELDS)
                or not isinstance(request["id"], str) or not request["id"]
                or request["intent"] not in ("strict", "estimate_allowed")
                or any(not isinstance(request[key], str) or not re.fullmatch("[a-f0-9]{64}", request[key])
                       for key in ("manifest_sha256", "before_sha256", "after_sha256"))):
            raise ValueError("invalid_request_identity")
        if _request_target(request["target"]) is None:
            raise ValueError("invalid_request_target")
        if relation is None:
            return "source_registration_missing"
        if any(field not in relation or request[field] != relation[field] for field in _REQUEST_FIELDS):
            return "source_registration_mismatch"
        source = relation.get("source")
        if not isinstance(source, str) or not source:
            return "source_not_verified"
        if relation.get("source_conflict") is not False or request["declared_source"] not in (None, source):
            return "source_conflict"
        if relation.get("same_parent") is not True:
            return "source_pair_mismatch"
        if relation.get("temporal_pair") is not True:
            return "not_temporal_pair"
        return None

    async def _inspect(self, work):
        from .scene_probe import inspect_inputs

        reason = self._validate_registration()
        if reason and not (reason == "source_registration_missing" and self._screen and not self._fixed):
            return self._diagnosis(reason)
        originals = work / "originals"
        originals.mkdir()
        copies = []
        for label in ("before", "after"):
            source = _absolute(self._request[label])
            world = {".png": ".pgw", ".jpeg": ".jgw", ".jpg": ".jgw",
                     ".tif": ".tfw", ".tiff": ".tfw"}.get(source.suffix.lower())
            sidecars = [Path(str(source) + suffix) for suffix in (".msk", ".aux.xml", ".ovr", "w")]
            sidecars.extend(source.with_suffix(suffix) for suffix in (".wld", ".tab", world) if suffix)
            if any(sidecar.exists() for sidecar in sidecars):
                return self._diagnosis("unregistered_raster_sidecar")
            snapshot = originals / (label + source.suffix)
            copyfile(source, snapshot)
            pinned = bind_file(snapshot)
            if pinned.sha256 != self._request[f"{label}_sha256"]:
                raise ValueError("input_sha_mismatch")
            copies.append(pinned)
        self._originals = tuple(copies)
        self._source = deepcopy(self._registration)
        if self._screen:
            # No original source attestation. Never inherit the deployment example's identity.
            for file in copies:
                with Image.open(file.path) as image:
                    if image.size != (256, 256):
                        return self._diagnosis("requires_rgb256_target")
            self._source = dict(source=None, published_grid_comparable=False,
                                adaptive_backends=list(self._backends), unregistered=True)
        self._source["snapshots"] = [str(file.path) for file in copies]
        self._source_receipt = bind_file(_json(work / "source.json", self._source))
        self._available = sorted(name for name, config in self._backends.items()
                                 if config["domain"] == self._source["source"])
        if not self._fixed and "adaptive_backends" in self._source:
            approved = self._source["adaptive_backends"]
            if (not isinstance(approved, list) or not approved
                    or not all(isinstance(n, str) and n in self._backends for n in approved)
                    or len(set(approved)) != len(approved)):
                return self._diagnosis("no_adaptive_backend")
            self._available = sorted(approved)
        if not self._available:
            return self._diagnosis("no_same_domain_backend")
        probe = work / "probe"
        probe.mkdir()
        self._target = tuple(self._request["target"])
        inspected = await inspect_inputs(self._invoke, before=copies[0].path, after=copies[1].path,
                                         target=self._target, work=probe)
        _pinned(*self._originals, self._source_receipt)
        usable, quality = inspected["quality_usable"], inspected["quality"]
        if type(usable) is not bool or quality not in ("normal", "risk", "unusable"):
            raise ValueError("invalid_quality_receipt")
        self._pixel_grid_checked = inspected.get("pixel_grid_checked") is True and self._m1_checked()
        self._quality = {key: inspected[key] for key in ("quality_usable", "quality", "flags", "reason",
                                                         "valid_pixels")}
        if self._web_mode:
            self._quality["mode"] = self._web_mode
        if (self._quick and self._pixel_grid_checked and quality != "unusable"
                and inspected["valid_pixels"] == 65536 and self._target[2:] == (256, 256)):
            from .scene_screening import informative
            if not all(informative(_inside(inspected[k], work)) for k in ("before", "after")):
                return self._diagnosis("insufficient_texture")
            if inspected["reason"] in ("suspected_sharpness_loss", "insufficient_texture"):
                self._quality["screening_warning"] = inspected["reason"]
                usable = True
        _json(work / "quality.json", self._quality)
        if not usable or quality == "unusable":
            expected = inspected["valid_pixels"]
            target_pixels = self._target[2] * self._target[3]
            if self._m1_checked() and type(expected) is int and 0 <= expected <= target_pixels:
                try:
                    support = bind_file(_inside(inspected.get("support"), probe))
                    if _png(support, self._target[2:], {0, 1}).count(1) == expected:
                        self._input_valid_pixels = expected
                except (OSError, TypeError, ValueError):
                    pass  # A missing count must not change an existing business diagnosis.
            valid = self._input_valid_pixels
            reason = inspected["reason"]
            if valid is not None and valid < target_pixels:
                reason = "no_supported_target_pixels" if valid == 0 else "incomplete_target_support"
            elif reason not in _HELP or reason in _INPUT_COVERAGE_REASONS:
                reason = "explicit_support_unverified" if valid is None else "quality_unusable_or_unknown"
            return self._diagnosis(reason)
        self._size = self._target[2:]
        self._pair = bind_pair(_inside(inspected["before"], work), _inside(inspected["after"], work),
                               target=(0, 0, *self._size))
        self._input_support = bind_file(_inside(inspected["support"], probe))
        for file in _pair_files(self._pair):
            with Image.open(file.path) as image:
                if image.size != self._size:
                    raise ValueError("probe_target_grid_mismatch")
        pixels = _png(self._input_support, self._size, {0, 1}).count(1)
        if type(inspected["valid_pixels"]) is not int or pixels != inspected["valid_pixels"]:
            raise ValueError("probe_support_count_mismatch")
        if self._m1_checked():
            self._input_valid_pixels = pixels
        if pixels == 0:
            reason = "no_supported_target_pixels" if self._input_valid_pixels == 0 else "explicit_support_unverified"
            return self._diagnosis(reason)
        details = {}
        if self._screen:
            with Image.open(self._pair.before.path) as first, Image.open(self._pair.after.path) as second:
                if first.convert("RGB").tobytes() == second.convert("RGB").tobytes():
                    return self._diagnosis("not_temporal_pair")
            from .scene_candidates import building_candidates
            details = building_candidates(self._pair, "", self._backends, self._available,
                                          None, preview=True)
            self._available = sorted(details["candidates"])
            if not self._available:
                return self._diagnosis("no_adaptive_backend")
        if self._references is not None:
            self._check_inputs()
            details["model_advice"] = await asyncio.to_thread(
                self._references.describe, self._request, self._pair, self._source["source"],
                {key: self._backends[key] for key in self._available})
            self._check_inputs()
        self._stage, self._reason = "inspected", "inputs_inspected"
        return self._response(self._reason, next_action="geometry", quality=quality,
                              valid_pixels=pixels, backends=list(self._available), **details)

    def _check_inputs(self):
        _pinned(*self._originals, *_pair_files(self._pair), self._source_receipt, self._input_support)

    async def _geometry(self, work):
        from .scene_measurement import measure_geometry

        self._check_inputs()
        measured = await measure_geometry(self._invoke, pair=self._pair, work=work)
        self._check_inputs()
        if (not isinstance(measured, GeometryCheck) or measured.pair != self._pair
                or not isinstance(measured.status, GeometryStatus)):
            raise ValueError("geometry_evidence_binding_mismatch")
        evidence = [measured.receipt]
        if measured.verified_mask is not None:
            evidence.append(measured.verified_mask)
        for item in evidence:
            _inside(item.path, work)
        _pinned(*evidence)
        self._geometry_files = tuple(evidence)
        comparable = self._source["published_grid_comparable"] is True
        # M1 checks the native pixel grid; it cannot establish temporal correspondence.
        grid = GridStatus.COMPARABLE if comparable or (self._screen and self._pixel_grid_checked) else GridStatus.UNKNOWN
        relation = Correspondence.UNKNOWN if self._screen else Correspondence.TRUSTED
        estimate = not self._screen and self._web_mode != "strict" and self._request["intent"] == "estimate_allowed"
        decision = adjudicate_geometry(
            self._pair, SourceEvidence(self._pair, relation, self._source_receipt),
            Candidate(InputSupport(self._pair, grid, True, self._input_support), measured),
            estimate_authorized=estimate, strict_measurement=not estimate,
        )
        if self._quick and self._quality.get("screening_warning") and decision.route == GeometryRoute.STRICT_FULL:
            decision = GeometryDecision(GeometryRoute.AUTHORIZED_ESTIMATE, "quick_quality_estimate",
                                        decision.pair, decision.support)
        layout = None
        if (self._quick and self._screen and decision.reason == "geometry_unknown"
                and measured.status == GeometryStatus.UNKNOWN
                and json.loads(measured.receipt.path.read_bytes()).get("reason") == "insufficient_independent_target_evidence"
                and self._pixel_grid_checked and self._input_valid_pixels == 65536):
            from .scene_screening import compare_native_layout
            layout = compare_native_layout(self._pair)
            self._check_inputs()
            support = _png(self._input_support, self._size, {0, 1})
            if layout["passed"] and support.count(1) == 65536:
                decision = GeometryDecision(GeometryRoute.AUTHORIZED_ESTIMATE,
                                            "quick_layout_estimate", self._pair, support)
            else:
                decision = GeometryDecision(GeometryRoute.DIAGNOSIS, "layout_unconfirmed")
        self._geometry_evidence = {
            "status": measured.status.value, "reason": decision.reason, "route": decision.route.value,
            "receipt": str(measured.receipt.path), "receipt_sha256": measured.receipt.sha256,
            "before_sha256": self._pair.before.sha256, "after_sha256": self._pair.after.sha256,
            "target": list(self._target), "covered_pixels": decision.covered_pixels,
        }
        if layout is not None:
            self._geometry_evidence["layout"] = layout
        _json(work / "decision.json", self._geometry_evidence)
        if decision.route is GeometryRoute.DIAGNOSIS:
            return self._diagnosis(decision.reason)
        total = self._size[0] * self._size[1]
        if decision.pair != self._pair:
            raise ValueError("geometry_selected_unexpected_pair")
        if decision.covered_pixels != total:
            return self._diagnosis("incomplete_target_support")
        self._route = decision.route
        support = work / "support.png"
        Image.frombytes("L", self._size, decision.support).save(support)
        self._support = bind_file(support)
        context = {}
        if not self._fixed and "adaptive_backends" in self._source:
            from .scene_candidates import building_candidates
            context = building_candidates(self._pair, self._source["source"] or "", self._backends,
                                          self._available, self._route)
            self._check_geometry()
            self._available = sorted(context["candidates"])
            if self._proposed is not None:
                if self._proposed not in self._available:
                    return self._diagnosis("no_adaptive_backend")
                self._available = [self._proposed]
            if not self._available:
                return self._diagnosis("no_adaptive_backend")
        self._stage, self._reason = "eligible", "target_eligible"
        return self._response(self._reason, next_action="detect", coverage=total,
                              delivery_kind=self._delivery_kind(), backends=list(self._available), **context)

    def _delivery_kind(self):
        return "estimate" if self._route is GeometryRoute.AUTHORIZED_ESTIMATE else self._route.value

    def _check_geometry(self):
        self._check_inputs()
        _pinned(self._support, *self._geometry_files)

    async def _detect(self, work, *, backend):
        from .scene_detector import EXPERT_TOOLS, detect_buildings

        self._check_geometry()
        config = self._backends[backend]
        checkpoint = bind_file(_absolute(config["checkpoint"]))
        if checkpoint.sha256 != config["checkpoint_sha256"]:
            raise ValueError("checkpoint_sha_mismatch")
        async def invoke_detector(service, tool, arguments):
            if (service, tool) != (backend, config["tool"]):
                raise ValueError("detector_call_does_not_match_deployment")
            return await self._invoke(service, tool, arguments)

        options = {}
        if backend in EXPERT_TOOLS or backend in {"schanger", "fotbcd_hybridsiam"}:
            options["output_root"] = self._work.parent / "artifacts" / backend
        found = await detect_buildings(
            invoke_detector, backend=backend, before=self._pair.before.path, after=self._pair.after.path,
            work=work, checkpoint=checkpoint.path, checkpoint_sha256=checkpoint.sha256, **options,
        )
        self._check_geometry()
        _pinned(checkpoint)
        for key, expected in (
            ("backend", backend), ("checkpoint_sha256", checkpoint.sha256),
            ("before_sha256", self._pair.before.sha256), ("after_sha256", self._pair.after.sha256),
        ):
            if found[key] != expected:
                raise ValueError("detector_receipt_binding_mismatch")
        self._mask = bind_file(_inside(found["mask"], work))
        if self._mask.sha256 != found["mask_sha256"]:
            raise ValueError("detector_mask_sha_mismatch")
        _png(self._mask, self._size, {0, 1})
        self._backend = backend
        self._checkpoint_sha256 = checkpoint.sha256
        candidate = {key: str(value) if isinstance(value, Path) else value for key, value in found.items()}
        grid = [*(file.sha256 for file in self._originals),
                self._pair.before.sha256, self._pair.after.sha256, *self._target]
        self._scope = MaskScope(self._request["id"], str(self._attempt),
                                sha256(json.dumps(grid).encode("utf-8")).hexdigest(),
                                self._mask.sha256, self._support.sha256)
        self._candidate_receipt = bind_file(_json(
            work / "candidate.json", {"scope": asdict(self._scope), "detector": candidate},
        ))
        self._stage, self._reason = "detected", "candidate_detected"
        return self._response(self._reason, next_action="review",
                              available_actions=list(_NEXT[self._stage]))

    def _check_mask(self):
        self._check_geometry()
        _pinned(self._mask, self._candidate_receipt)

    def _check_post_detection(self):
        self._check_mask()
        if self._review_receipt is not None:
            _pinned(self._review_receipt)
        if self._measured is not None:
            _pinned(self._measured["raw_report"], self._measured["receipt"])

    async def _review(self, work):
        from .scene_reporting import review_mask

        self._check_post_detection()
        reviewed = await review_mask(self._invoke, mask=self._mask.path, support=self._support.path,
                                     scope=self._scope, work=work)
        self._check_post_detection()
        if reviewed["scope"] != self._scope or type(reviewed["accepted"]) is not bool:
            raise ValueError("review_receipt_binding_mismatch")
        if not reviewed["accepted"]:
            _json(work / "review.json", {**reviewed, "scope": asdict(reviewed["scope"])})
            return self._diagnosis("mask_review_rejected")
        self._record_small_regions(reviewed)
        self._review_scope = reviewed["scope"]
        self._review_receipt = bind_file(_json(
            work / "review.json", {**reviewed, **self._small_regions, "scope": asdict(self._review_scope)},
        ))
        if self._measured is not None:
            return self._complete(work)
        self._stage, self._reason = "reviewed", "mask_reviewed"
        return self._response(self._reason, next_action="statistics", **self._small_regions)

    def _record_small_regions(self, reviewed):
        if not self._small_regions.keys() & reviewed.keys():
            return
        count = reviewed.get("small_region_count")
        pixels = reviewed.get("small_region_pixels")
        mask = _png(self._mask, self._size, {0, 1})
        support = _png(self._support, self._size, {0, 1})
        if (type(count) is not int or type(pixels) is not int
                or not (0 <= count <= pixels <= min(_foreground_pixels(mask, support),
                                                   (_SMALL_REGION_LIMIT - 1) * count))):
            raise ValueError("small_region_count_mismatch")
        self._small_regions = {"small_region_count": count, "small_region_pixels": pixels}

    async def _statistics(self, work, *, questions):
        from .scene_reporting import measure_mask

        self._check_post_detection()
        measured = await measure_mask(self._invoke, mask=self._mask.path, support=self._support.path,
                                      scope=self._scope, work=work, questions=questions)
        self._check_post_detection()
        if measured["scope"] != self._scope:
            raise ValueError("statistics_receipt_binding_mismatch")
        stats_report = bind_file(_inside(measured["report"], work))
        mask = _png(self._mask, self._size, {0, 1})
        support = _png(self._support, self._size, {0, 1})
        changed = _foreground_pixels(mask, support)
        valid = support.count(1)
        regions = measured["region_count"]
        if (any(type(measured[key]) is not int for key in ("changed_pixels", "valid_pixels", "region_count"))
                or (changed, valid) != (measured["changed_pixels"], measured["valid_pixels"])
                or valid == 0 or not (0 <= regions <= changed // _REGION_MIN_PIXELS)):
            raise ValueError("statistics_count_mismatch")
        receipt = _json(work / "statistics.json", {"scope": asdict(self._scope), "questions": questions,
                                                   "raw_report": str(stats_report.path),
                                                   "raw_report_sha256": stats_report.sha256,
                                                   "changed_pixels": changed, "valid_pixels": valid,
                                                   "region_count": regions,
                                                   "region_min_pixels": _REGION_MIN_PIXELS})
        self._measured = {"raw_report": stats_report, "receipt": bind_file(receipt),
                          "scope": measured["scope"], "changed": changed, "valid": valid, "regions": regions}
        if self._review_receipt is None:
            self._stage, self._reason = "measured", "statistics_ready"
            return self._response(self._reason, next_action="review")
        return self._complete(work)

    def _complete(self, work):
        self._check_post_detection()
        if self._assess_status().business != "statistics_ready":
            raise ValueError("delivery_evidence_binding_mismatch")
        mask = _png(self._mask, self._size, {0, 1})
        support = _png(self._support, self._size, {0, 1})
        changed, valid, regions = (self._measured[key] for key in ("changed", "valid", "regions"))
        self._publish(work, mask, support, changed, valid, regions)
        self._stage, self._outcome, self._reason = "terminal", self._delivery_kind(), "delivered"
        details = dict(self._small_regions)
        if not self._fixed and "adaptive_backends" in self._source:
            details["same_domain"] = self._backends[self._backend]["domain"] == self._source["source"]
        return self._response("delivered", changed_pixels=changed, valid_pixels=valid,
                              change_ratio=changed / valid, region_count=regions, region_min_pixels=_REGION_MIN_PIXELS,
                              public_delivery=True, **details)

    def _assess_status(self, publication=None):
        return evaluate_scene_status(
            self._request["id"], str(self._attempt), candidate=self._scope,
            review=self._review_scope, statistics=self._measured["scope"],
            eligibility=DeliveryReceipt(self._scope, self._route.value),
            publication=publication, publication_observed=publication is not None,
        )

    def _publish(self, work, mask, support, changed, valid, regions):
        staged = work / "delivery"
        staged.mkdir()
        public_mask = bytes(label if covered else 255 for label, covered in zip(mask, support, strict=True))
        Image.frombytes("L", self._size, public_mask).save(staged / "mask.png")
        copyfile(self._support.path, staged / "support.png")
        public_binding, support_binding = (bind_file(staged / name) for name in ("mask.png", "support.png"))
        if (_png(public_binding, self._size, {0, 1, 255}) != public_mask
                or support_binding.sha256 != self._support.sha256):
            raise ValueError("public_mask_binding_mismatch")
        render_change_overlay(self._pair.after.path, mask, support, staged / "overlay.png")
        overlay = bind_file(staged / "overlay.png")
        kind = self._delivery_kind()
        qualification = {"strict_full": "目标窗几何已独立核验",
                         "strict_partial": "发布仅覆盖独立核验区域",
                         "estimate": "刊发网格估计，目标区内容几何尚未独立核验"}[kind]
        if self._geometry_evidence["reason"] == "quick_quality_estimate":
            qualification = "几何已独立核验，因影像质量风险仅供初筛"
        elif self._screen and kind == "estimate":
            qualification = "原图快速初筛估计，仅有局部结构相符，几何未经独立确认"
        if self._quality.get("screening_warning"):
            qualification += "。清晰度或纹理存在风险，可能误报或漏报"
        totals = {"outcome": kind, "target": list(self._target), "changed_pixels": changed,
                  "valid_pixels": valid, "target_pixels": len(support), "region_count": regions,
                  "region_min_pixels": _REGION_MIN_PIXELS, "change_ratio": changed / valid,
                  **self._small_regions,
                  "backend": self._backend, "checkpoint_sha256": self._checkpoint_sha256,
                  "coverage": qualification, "nodata": 255,
                  "mask": {"path": "mask.png", "sha256": public_binding.sha256},
                  "support": {"path": "support.png", "sha256": support_binding.sha256},
                  "overlay": {"path": overlay.path.name, "sha256": overlay.sha256,
                              "display_only": True, "legend": OVERLAY_LEGEND}}
        if self._web_mode:
            totals["mode"] = self._web_mode
            totals["geometry_verified"] = self._geometry_evidence["status"] == "verified"
            totals["quality_warning"] = bool(self._quality.get("screening_warning"))
            totals["unregistered"] = self._screen
        if not self._fixed and "adaptive_backends" in self._source:
            totals["adaptive_selection"] = True
            totals["same_domain"] = self._backends[self._backend]["domain"] == self._source["source"]
            if self._screen:
                qualification += "。来源和拍摄时相未经登记，未验证模型在该来源上的检测精度"
                totals["coverage"] = qualification
            elif not totals["same_domain"]:
                qualification += "。本次为跨域模型检测，未验证该来源上的检测精度"
                totals["coverage"] = qualification
        _json(staged / "report.json", totals)
        count, pixels = self._small_regions["small_region_count"], self._small_regions["small_region_pixels"]
        warning = ""
        if count is None:
            warning = "本次复核回执未提供小连通斑计数。\n\n"
        elif count > 0:
            warning = (
                f"发现 {count} 个少于 {_SMALL_REGION_LIMIT} 像素的连通斑，共 {pixels} 个像素。"
                "掩膜保留这些候选，尚未证实为真实变化。\n\n"
            )
        (staged / "report.md").write_text(
            f"# 建筑变化报告\n\n![T2 变化叠加图](overlay.png)\n\n"
            f"{OVERLAY_LEGEND['change']}。{OVERLAY_LEGEND['unsupported']}。此图仅供展示。\n\n"
            f"{qualification}。\n\n"
            f"检测后端为 `{self._backend}`，权重 SHA-256 为 `{self._checkpoint_sha256}`。\n\n"
            f"目标窗左上及宽高（T1 像素）为 {list(self._target)}。"
            f"有效范围 {valid}/{len(support)} 像素，共识别 {changed} 个变化像素，占有效范围 {changed / valid:.2%}。"
            f"至少含 {_REGION_MIN_PIXELS} 个变化像素的连通区域有 {regions} 个。"
            "连通区域的数量不能换算为建筑数量。"
            "掩膜值 255 表示未覆盖，统计仅使用有效区。检测结果为模型判断，"
            f"无法据此确认新增、拆除或变化原因。\n\n{warning}"
            "[变化掩膜](mask.png) · [有效区](support.png) · [统计 JSON](report.json)\n",
            encoding="utf-8",
        )
        files = {file.path.name: file.sha256 for file in
                 (public_binding, support_binding, overlay,
                  bind_file(staged / "report.json"), bind_file(staged / "report.md"))}
        self._check_post_detection()
        status = self._assess_status(DeliveryReceipt(self._scope, self._route.value))
        if status.business != self._route.value:
            raise ValueError("publication_evidence_binding_mismatch")
        final = self._work / "customer-delivery"
        if final.exists() or final.is_symlink():
            raise ValueError("publication_destination_exists")
        staged.rename(final)
        self._publication = {"observed": True, "verified": False, "path": str(final), "sha256": files}
        try:
            if any(bind_file(final / name).sha256 != digest for name, digest in files.items()):
                raise ValueError("published_artifact_changed")
            self._check_post_detection()
        except Exception:
            final.rename(staged)
            self._publication["quarantined_path"] = str(staged)
            raise
        self._publication["verified"] = True
        self._delivery = {
            "mask": str(final / "mask.png"), "support": str(final / "support.png"),
            "overlay": str(final / overlay.path.name), "change_ratio": changed / valid,
            "report": str(final / "report.md"), "report_json": str(final / "report.json"),
            "changed_pixels": changed, "valid_pixels": valid, "region_count": regions,
            "region_min_pixels": _REGION_MIN_PIXELS,
            "public_delivery": True, "publication_sha256": files, "scope": asdict(self._scope),
            "scene_status": asdict(status),
        }
