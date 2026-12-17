"""Use the peer T01 selector with the host-approved RSPi deployment."""

from algorithms.domain_review import profile_pair
from .adaptive import shortlist
from .domain_registry import BUILDING, load_registry
from .scene_detector import _TOOLS
from .scene_geometry import GeometryRoute
from .tool_selection import select_candidates


def building_candidates(pair, source, backends, approved, route, *, preview=False):
    if not preview and route not in (GeometryRoute.STRICT_FULL, GeometryRoute.AUTHORIZED_ESTIMATE):
        return {"candidates": {}}
    profile = profile_pair(str(pair.before.path), str(pair.after.path), check_alignment=False)
    if (profile["before"]["sha256"], profile["after"]["sha256"]) != (pair.before.sha256, pair.after.sha256):
        raise ValueError("profile_input_mismatch")
    if not profile["compatible_rgb_pair"] or profile["before"]["size"] != [256, 256]:
        return {"candidates": {}}

    registry = load_registry()
    tools, aliases, candidates = {}, {}, {}
    for name in approved:
        config = backends[name]
        if route == GeometryRoute.AUTHORIZED_ESTIMATE and source and config["domain"] != source:
            continue
        tool = _TOOLS[name]
        if tool != config["tool"]:
            raise ValueError("backend_tool_mismatch")
        if tool in BUILDING:
            spec = BUILDING[tool]
            record = registry["models"][spec["model_id"]]
            files = record["checkpoint_files"]
            if (len(files) != 1 or files[0]["sha256"] != config["checkpoint_sha256"]
                    or spec["sha256"] != config["checkpoint_sha256"] or spec["dataset"] != config["domain"]):
                continue
            # Resolve the same pinned weight from the Job, even outside the repository.
            files[0]["path"] = config["checkpoint"]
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
    # M3 already decided eligibility. Estimates stay same-domain and retain
    # their estimate status through publication, without a second alignment test.
    choices = shortlist({"task": "T01", "requirement": "standard"}, "detect", selection, tools,
                        confirmed=True)
    for tool, choice in choices.items():
        name = aliases[tool]
        candidates[name] = {"same_domain": backends[name]["domain"] == source,
                            "reference": choice["reference"]}
    return {"candidates": candidates, "features": {role: profile[role]["features"] for role in ("before", "after")}}
