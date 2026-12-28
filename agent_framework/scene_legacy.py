"""Host-pinned handoff from Scene C to the existing non-building workflows."""

import hashlib
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import mkdtemp


_TASKS = {f"T{number:02d}" for number in range(2, 19)}
_OPERATIONS = {"detect", "initialize", "update", "chain", "point", "automatic"}
_REQUIREMENTS = {"standard", "significance", "dnbr", "crop_transition", "cva", "new_flood", "unsupported"}
_PRIORITIES = {"balanced", "recall", "precision", "speed"}
_INPUTS = {"before", "after", "manifest", "update", "state"}
_SELECTOR = "domain_review"
_SELECTOR_TOOLS = {"rs_select_change_tools", "rs_analyze_image_pair"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


class _Refusal(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


def _is_enum(value, options):
    return isinstance(value, str) and value in options


def _absolute_path(value):
    if not isinstance(value, (str, Path)):
        raise ValueError("absolute local path required")
    path = Path(value)
    if not path.is_absolute() or path.anchor.startswith(("\\\\", "//")):
        raise ValueError("absolute local path required")
    return path.resolve()


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest_ok(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _config(path, digest, question_sha256):
    if not _digest_ok(digest):
        raise _Refusal("rejected", "invalid_configuration_pin")
    try:
        data = _absolute_path(path).read_bytes()
    except OSError as exc:
        raise _Refusal("unavailable", "configuration_unavailable") from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise _Refusal("rejected", "configuration_digest_mismatch")
    config = json.loads(data.decode("utf-8-sig"))
    if not isinstance(config, dict) or set(config) != {"targets", "services", "work_root", "question_sha256"}:
        raise ValueError("invalid deployment schema")
    if not _digest_ok(question_sha256) or config["question_sha256"] != question_sha256:
        raise _Refusal("rejected", "question_digest_mismatch")
    return config


def _target(config, task_id):
    targets = config["targets"]
    if not isinstance(targets, list) or not all(isinstance(target, dict) and
                                               _is_enum(target.get("task_id"), _TASKS) for target in targets):
        raise ValueError("invalid deployment targets")
    if len({target["task_id"] for target in targets}) != len(targets):
        raise ValueError("ambiguous deployment task")
    matches = [target for target in targets if target["task_id"] == task_id]
    if not matches:
        raise _Refusal("unavailable", "backend_unavailable")
    target = matches[0]
    allowed = {"task_id", "operation", "requirement", "inputs", "services", "dataset_id", "confirm_alignment",
               "assets", "spatial", "candidate_products"}
    if set(target) - allowed or not isinstance(target.get("dataset_id", ""), str) or \
            type(target.get("confirm_alignment", False)) is not bool or \
            not _is_enum(target.get("operation"), _OPERATIONS) or not _is_enum(target.get("requirement"), _REQUIREMENTS):
        raise ValueError("invalid deployment target")
    return target


def _bound_inputs(target, operations):
    bindings = target.get("inputs")
    if not isinstance(bindings, dict) or set(bindings) - _INPUTS:
        raise ValueError("invalid input bindings")
    keys = set(bindings)
    if operations == ["initialize", "update"]:
        permitted = ({"manifest", "update"},)
    elif operations == ["update"]:
        permitted = ({"manifest", "state"}, {"update", "state"})
    elif target["task_id"] in {"T07", "T18"}:
        permitted = ({"manifest"},)
    else:
        permitted = ({"before", "after"}, {"manifest"})
    if keys not in permitted:
        raise _Refusal("needs_input", "input_contract_unmet")
    bound = {}
    for role, entry in bindings.items():
        bound[role] = _input_pin(entry)
    return bound


def _input_pin(entry):
    if not isinstance(entry, dict) or set(entry) != {"path", "sha256"} or not _digest_ok(entry["sha256"]):
        raise ValueError("invalid input pin")
    return _absolute_path(entry["path"]), entry["sha256"]


def _bound_assets(target, bound, referenced_files):
    entries = target.get("assets", [])
    if not isinstance(entries, list):
        raise ValueError("invalid manifest assets")
    assets = dict(_input_pin(entry) for entry in entries)
    if len(assets) != len(entries):
        raise ValueError("duplicate manifest asset")
    expected = set()
    for role in ("manifest", "update", "state"):
        if role not in bound:
            continue
        path, digest = bound[role]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise _Refusal("rejected", "input_digest_mismatch")
        try:
            manifest = json.loads(data.decode("utf-8-sig"))
        except ValueError as exc:
            raise _Refusal("needs_input", "input_contract_unmet") from exc
        if not isinstance(manifest, dict):
            raise _Refusal("needs_input", "input_contract_unmet")
        for reference in referenced_files(manifest, path.parent):
            resolved = _absolute_path(reference)
            if not resolved.is_relative_to(path.parent):
                raise _Refusal("rejected", "manifest_asset_outside_input_directory")
            expected.add(resolved)
    if assets.keys() != expected:
        raise _Refusal("rejected", "manifest_asset_binding_mismatch")
    return {path: (path, digest) for path, digest in assets.items()}


def _verify_inputs(bound):
    for path, digest in bound.values():
        try:
            actual = _sha(path)
        except OSError as exc:
            raise _Refusal("needs_input", "input_unavailable") from exc
        if actual != digest:
            raise _Refusal("rejected", "input_digest_mismatch")


def _allowed_tools(plan, operations, requires, *, contracts, models):
    allowed = {_SELECTOR: set(_SELECTOR_TOOLS)}
    for key, model in models.items():
        if model.get("canonical_model_id") != key or model.get("operational_status") != "callable":
            continue
        contract = contracts.get(key, {})
        task = plan["task"]
        if task not in contract.get("tasks", model.get("task_ids", [])):
            continue
        for operation in operations:
            tool = contract.get("task_tools", {}).get(task, contract.get("operation_tools", {
                "detect": model["tool_id"],
            }).get(operation))
            if tool and (plan["requirement"] == "standard" or tool == requires[plan["requirement"]][1]):
                allowed.setdefault(model["service"], set()).add(tool)
    return allowed


def _bound_services(config, target, allowed_tools):
    names, services = target.get("services"), config["services"]
    if not isinstance(services, dict) or not isinstance(names, list) or not all(
            isinstance(name, str) and name in allowed_tools for name in names):
        raise ValueError("invalid service binding")
    if len(names) != len(set(names)):
        raise ValueError("duplicate service binding")
    if _SELECTOR not in names or len(names) < 2 or any(name not in services for name in names):
        raise _Refusal("unavailable", "services_unavailable")
    selected = {name: services[name] for name in names}
    if any(not isinstance(spec, dict) or spec.get("result_contract", "rs_inference") != "rs_inference"
           for spec in selected.values()):
        raise ValueError("invalid service configuration")
    return {name: dict(spec, result_contract="rs_inference") for name, spec in selected.items()}


def _public_result(result, trace, allowed_names, invocations):
    result["tool_calls"] = trace["calls"]
    if trace.get("estimate_only") is True:
        result.update(estimate_only=True, geometry_verified=False)
    status, reason = trace["status"], trace["reason"]
    if (status == "failed" and result.get("task_id") == "T18" and result.get("operation") == "point"
            and invocations and invocations[-1].get("tool") == "rs_anychange_query_point"
            and "SAM produced no usable point-query mask" in str(reason)):
        return dict(result, status="needs_input", reason_code="point_not_resolved", fields=["point"])
    if status == "completed":
        result.update(status="delivered", reason_code="required_artifacts_verified",
                      delivery_count=len(trace["deliveries"]))
        if trace["deliveries"] and invocations:
            diagnostics = invocations[-1]["result"]["diagnostics"]
            # Expose counts in their original units. Do not mix flood, damage,
            # trajectory and point products under a generic change count.
            fields = {
                "T06": ("before_observations", "after_observations"),
                "T07": ("new_observations", "new_clear_observations", "consecutive_anomaly_observations"),
                "T08": ("flood_pixels", "permanent_water_pixels", "new_flood_candidate_pixels"),
                "T12": ("increase_pixels", "decrease_pixels"),
                "T16": ("observations", "break_count", "segment_count"),
                "T17": ("after_points", "candidate_points", "valid_points", "significant_points"),
                "T18": ("candidate_count",),
            }
            for field in fields.get(result.get("task_id"), ()):
                count = diagnostics.get(field)
                if type(count) is int and 0 <= count < 10**15:
                    result[field] = count
            if result.get("task_id") == "T07" and type(diagnostics.get("monitoring_ready")) is bool:
                result["monitoring_ready"] = diagnostics["monitoring_ready"]
            valid = diagnostics.get("valid_pixels")
            if valid is None and trace.get("estimate_only") is True:
                valid = diagnostics.get("total_pixels")
            if valid is None and result.get("task_id") == "T08":
                valid = diagnostics.get("jointly_clear_valid_pixels")
            if type(valid) is int and 0 < valid < 10**15:
                result["valid_pixels"] = valid
                if result.get("task_id") == "T11":
                    levels = diagnostics.get("damage_pixels")
                    labels = ("no_damage", "minor_damage", "major_damage", "destroyed")
                    if (isinstance(levels, dict) and all(type(levels.get(k)) is int and levels[k] >= 0 for k in labels)
                            and sum(levels[k] for k in labels) <= valid):
                        result["damage_pixels"] = {k: levels[k] for k in labels}
                candidate = diagnostics.get("candidate_pixels", diagnostics.get("changed_pixels"))
                if type(candidate) is int and 0 <= candidate <= valid:
                    result["candidate_pixels"] = candidate
                    result["candidate_ratio"] = candidate / valid
    elif reason == "no_eligible_tool":
        checks = [check for item in trace.get("prechecks", []) for check in item["checks"]
                  if check["tool"] in allowed_names]
        if checks and any(check["status"] in {"needs_input", "incompatible", "precheck_passed"} for check in checks):
            result.update(status="needs_input", reason_code="input_contract_unmet")
        else:
            result.update(status="unavailable", reason_code="backend_unavailable")
    elif status in {"needs_input", "needs_review", "unsupported", "budget_exhausted"}:
        code = {
            "needs_input": "input_contract_unmet",
            "needs_review": "review_required",
            "unsupported": "requested_output_unavailable",
            "budget_exhausted": "call_budget_exhausted",
        }[status]
        if reason in {"planner_required", "uniform_prediction", "no_valid_pixels_or_monitor_not_ready",
                      "reference_checkpoint_mismatch", "invalid_selection_reference"}:
            code = reason
        result.update(status=status, reason_code=code)
    return result


def run_legacy(config_path, config_sha256, task_id, operation, requirement, priority, *, question_sha256, cancel_event=None):
    """Run a locked non-building goal. Only flags and counts leave the private host."""
    keys = ("task_id", "operation", "requirement", "priority")
    values = (task_id, operation, requirement, priority)
    enums = (_TASKS, _OPERATIONS, _REQUIREMENTS, _PRIORITIES)
    public = {key: value if _is_enum(value, allowed) else None for key, value, allowed in zip(keys, values, enums)}
    public.update(status="failed", reason_code="legacy_execution_failed", tool_calls=0, delivery_count=0)
    if public["task_id"] is None or public["priority"] is None or \
            (operation is not None and public["operation"] is None) or \
            (requirement is not None and public["requirement"] is None):
        return dict(public, status="rejected", reason_code="invalid_task_parameters")
    if config_path is None and config_sha256 is None:
        return dict(public, status="unavailable", reason_code="configuration_unavailable")
    try:
        # Import the old optional dependencies only after the non-building handoff.
        from agent_framework.adaptive import REQUIRE, Stop, run_adaptive, steps
        from agent_framework.domain_registry import PUBLISHED, read_json
        from agent_framework.mcp_bridge import MCPBridge
        from agent_framework.tool_selection import CONTRACTS, referenced_files
    except ImportError:
        return dict(public, status="unavailable", reason_code="legacy_dependencies_unavailable")

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise _Refusal("failed", "legacy_cancelled")

    try:
        check_cancelled()
        config = _config(config_path, config_sha256, question_sha256)
        target = _target(config, task_id)
        for field, proposed in (("operation", operation), ("requirement", requirement)):
            if proposed is not None and proposed != target[field]:
                raise _Refusal("rejected", f"{field}_not_approved")
            public[field] = target[field]
        plan = dict(task=task_id, operation=public["operation"], requirement=public["requirement"],
                    priority=priority, reason="locked_route")
        operations = steps(plan)
        bound = _bound_inputs(target, operations)
        _verify_inputs(bound)
        protected = bound | _bound_assets(target, bound, referenced_files)
        _verify_inputs(protected)
        if "candidate_products" in target:
            from .scene_products import CANDIDATES, analyze_candidates
            product = target["candidate_products"]
            if ("manifest" not in bound or "spatial" in target or not isinstance(product, dict)
                    or product.get("profile") not in CANDIDATES or not isinstance(product.get("options"), dict)):
                raise _Refusal("rejected", "invalid_spatial_binding")
            if "zones" in product["options"]:
                protected["zones"] = _input_pin(product["options"]["zones"])
                _verify_inputs(protected)
        spatial = None
        if "spatial" in target:
            from .scene_spatial import InputNeeded, resolve_options
            if (task_id not in {"T02", "T03", "T04", "T05", "T06"} or "before" not in bound
                    or public["requirement"] != "standard" or target.get("confirm_alignment") is not True
                    or not isinstance(target["spatial"], dict) or target.get("dataset_id")):
                raise _Refusal("rejected", "invalid_spatial_binding")
            try:
                spatial = resolve_options(task_id, bound["before"][0], bound["after"][0], target["spatial"])
                if spatial and "zones" in spatial:
                    protected["zones"] = _input_pin(spatial["zones"])
                    _verify_inputs(protected)
            except InputNeeded as exc:
                return dict(public, status="needs_input", reason_code=exc.code, fields=exc.fields)
        allowed = _allowed_tools(plan, operations, REQUIRE,
                                 contracts=read_json(CONTRACTS)["models"], models=read_json(PUBLISHED / "models.json"))
        services = _bound_services(config, target, allowed)
        root = _absolute_path(config["work_root"])
        if not root.is_dir():
            raise _Refusal("unavailable", "work_directory_unavailable")
        run = Path(mkdtemp(prefix="legacy-", dir=root))
        private = dict(config_sha256=config_sha256, question_sha256=question_sha256, intent=plan, target=target)
        (run / "handoff.json").write_text(json.dumps(private, ensure_ascii=False), encoding="utf-8")
    except _Refusal as exc:
        return dict(public, status=exc.status, reason_code=exc.code)
    except Stop as exc:
        return dict(public, status="unsupported" if exc.status == "unsupported" else "rejected",
                    reason_code=str(exc))
    except (OSError, ValueError, TypeError, KeyError):
        return dict(public, status="rejected", reason_code="invalid_deployment_configuration")

    invocations = []

    def verify_protected():
        _verify_inputs(protected)
        _bound_assets(target, bound, referenced_files)

    class LockedBridge(MCPBridge):
        def invoke(self, tool, arguments):
            check_cancelled()
            verify_protected()
            check_cancelled()
            return super().invoke(tool, arguments)

    try:
        inputs = {role: path for role, (path, _) in bound.items()}
        # Preserve the relative layout of manifests and state; freeze raw RGB pairs.
        for role in ("before", "after") if "before" in bound else ():
            source, digest = bound[role]
            snapshot = run / f"{role}{source.suffix}"
            copyfile(source, snapshot)
            _verify_inputs({role: (snapshot, digest)})
            inputs[role] = snapshot
        bridge = LockedBridge(services, run, device="cpu", quiet=True)
        invocations = bridge.invocations
        check_cancelled()
        bridge.discover()
        bridge.tools = {name: tool for name, tool in bridge.tools.items()
                        if name in allowed.get(tool["server"], set()) and tool["server"] in services}
        if "rs_select_change_tools" not in bridge.tools or not (bridge.tools.keys() - _SELECTOR_TOOLS):
            return dict(public, status="unavailable", reason_code="services_unavailable")
        if spatial:
            from .scene_spatial import run_native
            def check():
                check_cancelled()
                verify_protected()
            result = run_native(bridge, inputs, plan, spatial, public, check)
            check()
            return result
        trace = run_adaptive(bridge, None, "", **inputs, intent=plan, guided=True,
                             dataset_id=target.get("dataset_id", ""),
                             confirm_alignment=target.get("confirm_alignment", False))
        public["tool_calls"] = trace["calls"]
        check_cancelled()
        verify_protected()
        check_cancelled()
        if "candidate_products" in target and trace["status"] == "completed":
            from .scene_spatial import visible_metrics
            result = analyze_candidates(run, product, inputs["manifest"], trace, bridge.invocations)
            check_cancelled()
            verify_protected()
            if result["status"] != "delivered":
                return dict(public, **result)
            with (run / "candidate-products.json").open("x", encoding="utf-8") as stream:
                json.dump(result, stream)
            public.update(visible_metrics(result["summary"]), candidate_only=True,
                          products=product["options"]["metrics"])
        return _public_result(public, trace, bridge.tools.keys() - _SELECTOR_TOOLS, bridge.invocations)
    except _Refusal as exc:
        stopped = dict(public, status=exc.status, reason_code=exc.code, tool_calls=len(invocations))
        try:
            (run / "handoff-stop.json").write_text(json.dumps(stopped), encoding="utf-8")
        except OSError:
            pass
        return stopped
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        try:
            (run / "handoff-error.log").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        except OSError:
            pass
        return public
