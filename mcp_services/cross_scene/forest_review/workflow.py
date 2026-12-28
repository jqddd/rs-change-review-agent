"""Optional post-check on a locked T05 host binding. No alternate planner or suppression mode."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from agent_framework.adaptive import SELECT, run_adaptive, sha
from agent_framework.scene_legacy import _public_result
from . import FOREST_TOOL, RULE_DIGEST, SEMANTIC_TOOL
from . import evidence, rules

LOG = logging.getLogger(__name__)


@dataclass
class Window:
    pair: evidence.Pair
    region: int | None
    mask: np.ndarray
    grade: int | None
    ready: bool
    bridge: object
    trace: dict


def _pass(bridge, pair, plan, tool, records):
    """Keep the normal selector, registry, detector and artifact checks for both tasks."""
    bridge.discover()
    allowed = {SELECT: "domain_review", tool: "forest_change" if tool == FOREST_TOOL else "mambascd_second"}
    bridge.tools = {key: value for key, value in bridge.tools.items() if allowed.get(key) == value["server"]}
    if set(bridge.tools) != set(allowed):
        return dict(status="unavailable", reason="services_unavailable", calls=0, stages=[],
                    decisions=[], deliveries=[], intent=plan)
    try:
        return run_adaptive(bridge, None, "", before=pair.paths[0], after=pair.paths[1],
                            intent=plan, confirm_alignment=True, guided=True, max_calls=2)
    finally:
        records.extend(bridge.invocations)


def _join(traces, plan):
    # Keep all four original primary deliveries addressable. No auxiliary
    # outputs may become forest deliveries, even when the second task succeeds.
    if len(traces) == 1:
        return dict(traces[0])
    # A hard primary failure takes precedence over an earlier uniform tile.
    incomplete = [t for t in traces if t["status"] != "completed"]
    lead = next((t for t in incomplete if t["reason"] != "uniform_prediction"),
                incomplete[0] if incomplete else traces[0])
    result = dict(lead, intent=plan, max_calls=2*len(traces), estimate_only=True, geometry_verified=False)
    for key in ("stages", "decisions", "deliveries", "prechecks"):
        result[key] = [dict(entry, window=i) for i, t in enumerate(traces) for entry in t.get(key, [])]
    result["calls"] = sum(t["calls"] for t in traces)
    return result


def _merge(windows):
    if len(windows) == 1:
        return windows[0].mask.copy()
    if len(windows) != 4:
        raise ValueError("Incomplete forest image")
    result = np.zeros((512, 512), np.uint8)
    for i, window in enumerate(windows):
        result[rules.region(i)] = window.mask
    return result


def _store(path, array):
    with path.open("xb") as out:
        Image.fromarray(array).save(out, format="PNG")
    with Image.open(path) as image:
        if not np.array_equal(np.array(image), array):
            raise ValueError("Unexpected raster content")
    return dict(path=str(path), sha256=sha(path), size_bytes=path.stat().st_size)


def _semantic(run, parent, pending, windows, selector, service, cls, records):
    area = run / "auxiliary"
    area.mkdir(mode=0o700)
    with TemporaryDirectory(dir=area) as temp:
        observed = evidence.observed("mambascd_second", service, Path(temp))
        bridge = cls({"domain_review": selector, "mambascd_second": observed}, area,
                     device="cpu", quiet=True)
        plan = dict(task="T04", operation="detect", requirement="standard",
                    priority="balanced", reason="forest_advisory_only")
        trace = _pass(bridge, parent, plan, SEMANTIC_TOOL, records)
        if trace["status"] != "completed":
            return None
        maps = evidence.checked_maps(bridge, parent, trace, semantic=True)
        scores = evidence.read_observation(Path(temp), parent, maps, semantic=True)
        fields = rules.secondary_features(maps, scores)
        return {i: fields[windows[i].region] for i in pending}


def _review(run, parent, windows, selector, service, cls, records, details):
    if not any(window.ready for window in windows):
        return "no_eligible_window", []
    if not any(w.ready and w.region is not None for w in windows):
        return "unverified_context", []
    if not isinstance(service, dict) or service.get("result_contract", "rs_inference") != "rs_inference":
        return "service_unavailable", []
    spec = rules.load_rules()
    screen = {}
    for i, window in enumerate(windows):
        if window.ready and window.region is not None:
            # Grade -1 enables no grade-dependent trigger. Independent optical
            # rules remain usable when the small support model is unavailable.
            grade = -1 if window.grade is None else window.grade
            screen[i] = rules.screen(spec, window.pair.images, window.mask, grade)
            details[i].update(screen=screen[i], reason="not_triggered")
    pending = {i for i, row in screen.items() if rules.matches(spec["trigger"], row)}
    if not pending:
        return "not_triggered", []
    pending.update(i for i, row in screen.items() if rules.matches(spec["reuse"], row))
    for i in pending:
        details[i]["reason"] = "evidence_unavailable"
    if not evidence.enough_memory():
        return "resource_limit", []
    parent.check()
    fields = _semantic(run, parent, pending, windows, selector, service, cls, records)
    parent.check()
    if fields is None:
        return "auxiliary_not_delivered", []
    decisions = {i: rules.assess(spec, screen[i], fields[i]) for i in pending}
    for i, decision in decisions.items():
        details[i].update(reason=decision, comparison=fields[i])
    return "checked", sorted(i for i, d in decisions.items() if d == "suspected_false_positive")


def run_review(run, plan, bound, inputs, options, services, semantic, bridge_class,
               public, invocations, check_cancelled):
    """Host-only entry. All paths and service specs come from the digest-locked binding."""
    try:
        source = evidence.Pair.load([inputs[k] for k in evidence.ROLES], [bound[k][1] for k in evidence.ROLES])
        tiles = ([source] if source.width == 256 else [source.tile(run, i) for i in range(4)])
    except (ValueError, OSError):
        return dict(public, status="needs_input", reason_code="input_contract_unmet")
    enabled = plan["priority"] in ("precision", "balanced")
    parent = None
    if enabled:
        try:
            parent = source if source.width == 512 else evidence.load_context(run, options["context"])
        except (ValueError, OSError):
            parent = None

    selector = services["domain_review"]
    support = evidence.support_file(selector) if enabled and parent is not None else None
    windows, traces = [], []
    for i, tile in enumerate(tiles):
        check_cancelled()
        position = tile.position(parent)
        folder = run / f"primary-{i}"
        folder.mkdir(mode=0o700)
        original = services["forest_change"]
        with TemporaryDirectory(dir=folder) as temp:
            service = original
            if support and position is not None:
                try:
                    service = evidence.observed("forest_change", original, Path(temp), support)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            bridge = bridge_class({"domain_review": selector, "forest_change": service},
                                  folder, device="cpu", quiet=True)
            trace = _pass(bridge, tile, plan, FOREST_TOOL, invocations)
            traces.append(trace)
            if trace["status"] != "completed" and trace["reason"] != "uniform_prediction":
                evidence.write_json(run / "invocations.json", invocations)
                evidence.write_json(run / "adaptive_result.json", _join(traces, plan))
                if trace["reason"] == "services_unavailable":
                    return dict(public, status="unavailable", reason_code=trace["reason"], tool_calls=len(invocations))
                refusal = _public_result(public, trace, {FOREST_TOOL}, bridge.invocations)
                return dict(refusal, tool_calls=len(invocations), delivery_count=0)
            mask = evidence.checked_maps(bridge, tile, trace)
            ready = trace["status"] == "completed"
            if ready != (0 < int(mask.sum()) < mask.size):
                raise ValueError("Invalid primary status")
            grade = None
            if ready and service is not original:
                try:
                    grade = evidence.read_observation(Path(temp), tile, mask)
                except (ValueError, OSError, KeyError, TypeError):
                    pass
            if bridge.invocations[-1]["result"]["provenance"]["device"] != "cpu":
                position = None
            windows.append(Window(tile, position, mask, grade, ready, bridge, trace))

    check_cancelled()
    primary_count = len(invocations)
    trace = _join(traces, plan)
    outcome = _public_result(public, trace, {FOREST_TOOL}, invocations)
    original = _merge(windows)
    files = {"original": _store(run / "forest-original.png", original)}
    details = [dict(index=i, context_index=w.region, original_pixels=int(w.mask.sum()),
                    active=w.ready, grade=w.grade, reason="unverified_context" if w.ready else "primary_needs_review")
               for i, w in enumerate(windows)]
    try:
        if enabled:
            for row in details:
                if row["active"] and row["context_index"] is not None:
                    row["reason"] = "not_checked"
            state, flags = _review(run, parent, windows, selector, semantic, bridge_class, invocations, details)
        else:
            state, flags = "priority_skip", []
            for row in details:
                row["reason"] = state
    except Exception:
        LOG.warning("Optional forest review unavailable. Primary deliveries retained.")
        state, flags = "evidence_unavailable", []

    check_cancelled()
    source.check()
    for window in windows:
        current = evidence.checked_maps(window.bridge, window.pair, window.trace)
        if not np.array_equal(current, window.mask):
            raise ValueError("Primary output changed")
    if sha(run / "forest-original.png") != files["original"]["sha256"]:
        raise ValueError("Joined primary output changed")
    if flags:
        # Mark the existing candidates inside flagged windows, never the whole
        # window or the complement of the forest mask.
        marked = np.zeros_like(original)
        for i in flags:
            area = rules.region(i) if source.width == 512 else np.s_[:, :]
            marked[area] = original[area]
        try:
            files["suspected_candidates"] = _store(run / "forest-suspects.png", marked)
        except (OSError, ValueError):
            LOG.warning("Optional candidate overlay unavailable. Use the flagged window indices.")

    active = [i for i, w in enumerate(windows) if w.ready]
    summary = dict(mode="advisory", status=state, image_width=source.width,
                   flagged_windows=flags, active_windows=active,
                   unresolved_windows=[i for i, w in enumerate(windows) if not w.ready],
                   original_mask_preserved=True, alerts_preserved=True, change_confirmed=False,
                   support_grades_available=sum(w.grade is not None for w in windows),
                   review_tool_calls=len(invocations) - primary_count)
    review = run / "forest-review.json"
    evidence.write_json(review, dict(**summary, version="review2", criteria_sha256=RULE_DIGEST,
                                     input_sha256=source.pins, windows=details, files=files))
    trace.update(forest_review=dict(**summary, report=review.name, sha256=sha(review)),
                 primary_calls=primary_count, calls=len(invocations), max_calls=2*len(tiles)+2)
    for call in invocations[primary_count:]:
        trace["stages"].append(dict(tool=call["tool"], ok=call["ok"], role="forest_review",
                                    seconds=call["elapsed_seconds"]))
    evidence.write_json(run / "invocations.json", invocations)
    evidence.write_json(run / "adaptive_result.json", trace)
    return dict(outcome, forest_review=summary, tool_calls=len(invocations))
