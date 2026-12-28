"""Create an explicit, checkpoint-bound T01 deployment from host-owned services."""
from pathlib import Path

from agent_framework.domain_registry import building_specs
from agent_framework.mcp_bridge import load_services, server_parameters
from agent_framework.scene_detector import REGISTERED_TOOLS, native_size
from agent_framework.scene_transport import SERVICE_TOOLS, _DEPLOYMENT_ENV
from .bindings import _pin


def building_deployment(config, checkpoint_root, approved):
    """Return job services/backends. Do not grant new candidates to existing deployments."""
    if (not isinstance(approved, (list, tuple)) or not approved or len(set(approved)) != len(approved)
            or any(name not in REGISTERED_TOOLS for name in approved)):
        raise ValueError("Explicit registered building backends required")
    available = load_services(Path(config))
    root = Path(checkpoint_root).resolve(strict=True)
    specs = building_specs()
    services, backends = {}, {}
    for name in ("scene_review", *approved):
        if name not in available:
            raise ValueError(f"Service not installed: {name}")
        original = available[name]
        params = server_parameters(name, original, "cpu")
        tools = sorted(SERVICE_TOOLS[name]) if name == "scene_review" else [REGISTERED_TOOLS[name]]
        if "tools" in original:
            tools = [tool for tool in tools if tool in original["tools"]]
        if not tools or (name == "scene_review" and not {
                "rs_inspect_pair_grid", "rs_check_image_quality", "rs_review_change_mask",
                "rs_summarize_change_statistics"}.issubset(tools)):
            raise ValueError("Required tools disabled by deployment")
        service = {"command": params.command, "args": params.args, "cwd": str(params.cwd),
                   "env": {k: v for k, v in (params.env or {}).items() if k in _DEPLOYMENT_ENV}, "tools": tools}
        # Keep any operator-provided approvals. Only pin the concrete script for script-based services.
        service["command_sha256"] = original.get("command_sha256") or _pin(params.command)["sha256"]
        if "entry_sha256" in original:
            service["entry_sha256"] = original["entry_sha256"]
        elif params.args and Path(params.args[-1]).is_absolute() and params.args[-1].endswith(".py"):
            service["entry_sha256"] = _pin(params.args[-1])["sha256"]
        services[name] = service
        if name == "scene_review":
            continue
        spec = specs[tools[0]]
        if spec["service"] != name or spec["size"] != list(native_size(name)):
            raise ValueError("Building service/registry mismatch")
        path = root / spec["file"]
        if not path.is_file() and "fallback" in spec:
            path = root / spec["fallback"]
        pin = _pin(path)
        if pin["sha256"] != spec["sha256"]:
            raise ValueError("Unverified building checkpoint")
        backends[name] = {"tool": tools[0], "domain": spec["dataset"], "checkpoint": pin["path"],
                          "checkpoint_sha256": pin["sha256"]}
    return {"services": services, "backends": backends}


def bind_building(work, question, pair, registration, approved, options, *, config, checkpoint_root):
    """The host vouches for identity, order, common coverage and the allowed estimate scope."""
    from hashlib import sha256
    from .bindings import _write, bind_router
    from agent_framework.scene_spatial import InputNeeded, check_pair
    from agent_framework.scene_runtime import _validate_job
    from copy import deepcopy

    required = ("source", "same_parent", "temporal_pair", "source_conflict", "published_grid_comparable")
    if not isinstance(registration, dict) or any(k not in registration for k in required):
        raise InputNeeded("building_registration_required", *required)
    source = registration["source"]
    if (not isinstance(source, str) or not source.strip() or registration["same_parent"] is not True
            or registration["temporal_pair"] is not True or registration["source_conflict"] is not False
            or registration["published_grid_comparable"] is not True):
        raise InputNeeded("building_evidence_incomplete", *required)
    if not approved:
        raise InputNeeded("approved_building_backends_required", "building_backends")
    transfer = source == "user_upload" and registration.get("allow_cross_domain_estimate") is True
    specs = building_specs()
    names = [name for name in approved if name in REGISTERED_TOOLS
             and native_size(name)[0] == options["tile_size"]
             and (transfer or specs[REGISTERED_TOOLS[name]]["dataset"] == source)]
    if not names:
        raise InputNeeded("no_approved_native_building_backend", "source", "building_backends", "tile_size")
    before, after = (pair[k]["path"] for k in ("before", "after"))
    width, height, _ = check_pair(before, after)
    identity = dict(id=work.name, target=[0, 0, width, height], intent="estimate_allowed",
                    declared_source=None if transfer else source,
                    before_sha256=pair["before"]["sha256"], after_sha256=pair["after"]["sha256"])
    if identity["before_sha256"] == identity["after_sha256"]:
        raise InputNeeded("not_temporal_pair", "before", "after")
    if any(k in registration and registration[k] != identity[k] for k in
           ("before_sha256", "after_sha256", "target", "intent", "declared_source")):
        raise InputNeeded("building_registration_conflict", "registration")
    evidence = {k: registration[k] for k in required}
    evidence.update(allow_cross_domain_estimate=transfer, adaptive_backends=names)
    manifest = _write(work / "registration.json", {"request": identity, "evidence": evidence, "products": options})
    identity["manifest_sha256"] = manifest["sha256"]
    if ((width, height) != (options["tile_size"],) * 2 or set(options["metrics"]) != {"pixels", "regions"}):
        evidence["spatial"] = options
    try:
        job = dict(request=dict(identity, before=before, after=after), registration=dict(identity, **evidence),
                   work=str(work / "run"), assist_statistics=True, attempt=1,
                   **building_deployment(config, checkpoint_root, names))
        _validate_job(deepcopy(job))
    except (OSError, ValueError, KeyError) as exc:
        raise InputNeeded("building_deployment_invalid", "deployment.services", "deployment.checkpoints") from exc
    pin = _write(work / "job.json", job)
    checksum = sha256(f"{question['sha256']}:{pin['sha256']}".encode("ascii")).hexdigest()
    return bind_router(work, question, ["--job", pin["path"], "--job-binding-sha256", checksum], building=True)
