"""Use the peer T01 selector with the host-approved RSPi deployment."""

from pathlib import Path

from algorithms.domain_review import profile_pair
from .adaptive import shortlist
from .domain_registry import ADDITIONAL_BUILDING, BUILDING, building_specs, load_registry
from .scene_detector import _TOOLS, native_size
from .scene_geometry import GeometryRoute
from .tool_selection import select_candidates


def building_candidates(pair, source, backends, approved, route, *, preview=False):
    if not preview and route not in (GeometryRoute.STRICT_FULL, GeometryRoute.AUTHORIZED_ESTIMATE):
        return {"candidates": {}}
    profile = profile_pair(str(pair.before.path), str(pair.after.path), check_alignment=False)
    if (profile["before"]["sha256"], profile["after"]["sha256"]) != (pair.before.sha256, pair.after.sha256):
        raise ValueError("profile_input_mismatch")
    if not profile["compatible_rgb_pair"]:
        return {"candidates": {}}

    registry = load_registry()
    specs = building_specs() if any(_TOOLS[name] in ADDITIONAL_BUILDING for name in approved) else BUILDING
    tools, aliases, candidates = {}, {}, {}
    for name in approved:
        if list(native_size(name)) != profile["before"]["size"]:
            continue
        config = backends[name]
        if route == GeometryRoute.AUTHORIZED_ESTIMATE and source and config["domain"] != source:
            continue
        tool = _TOOLS[name]
        if tool != config["tool"]:
            raise ValueError("backend_tool_mismatch")
        if tool in specs:
            spec = specs[tool]
            record = registry["models"][spec["model_id"]]
            files = record["checkpoint_files"]
            if (len(files) != (2 if name == "ddpm_cd" else 1) or files[-1]["sha256"] != config["checkpoint_sha256"]
                    or spec["sha256"] != config["checkpoint_sha256"] or spec["dataset"] != config["domain"]):
                continue
            # Resolve the same pinned weight from the Job, even outside the repository.
            files[-1]["path"] = config["checkpoint"]
            if name == "ddpm_cd":
                files[0]["path"] = str(Path(config["checkpoint"]).with_name(Path(files[0]["path"]).name))
        else:
            from .scene_history import _EXTERNAL
            # Unknown-source previews use only explicitly deployed, pinned experts.
            # A visual match never supplies registration or changes same_domain.
            expected = _EXTERNAL.get(name)
            if expected and expected[0] == config["domain"] and (
                source == config["domain"] or (not source and expected[1] == config.get("checkpoint_sha256"))
            ):
                candidates[name] = {"same_domain": bool(source), "reference": []}
            continue
        aliases[tool] = name
        tools[tool] = {"description": name}
    selection = select_candidates("T01", list(tools), profile=profile, dataset_id=source, registry=registry)
    # Registered estimates stay within the declared domain.
    choices = shortlist({"task": "T01", "requirement": "standard"}, "detect", selection, tools,
                        confirmed=True)
    for tool, choice in choices.items():
        name = aliases[tool]
        candidates[name] = {"same_domain": backends[name]["domain"] == source,
                            "reference": choice["reference"]}
    return {"candidates": candidates, "features": {role: profile[role]["features"] for role in ("before", "after")}}
