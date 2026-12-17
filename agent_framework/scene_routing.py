"""Local M5 candidate context for Scene C experiments."""

from collections.abc import Iterable, Mapping, Sequence

from .domain_registry import MINIMUM_BUILDING_REFERENCE_F1, building_specs, evidence_rows


_ALIASES = {
    "levir-cd": "levir",
    "levir-cd+": "levirplus",
    "levir-cd-plus": "levirplus",
    "levir+": "levirplus",
    "whu-cd": "whu",
    "egybcd": "egy-bcd",
}


def _domain_id(value: str | None) -> str | None:
    key = value.strip().casefold().replace("_", "-") if value else ""
    return _ALIASES.get(key, key) or None


def build_routing_context(
    compatible_tools: Iterable[str],
    deployment_checkpoints: Mapping[str, Sequence[str]],
    *,
    dataset_id: str | None = None,
    dataset_source: str = "unknown",
    filter_to_domain: bool = False,
) -> dict:
    """Describe prechecked tools using deployment metadata supplied by the host.

    Checkpoints are ordered SHA-256 values from the active deployment. The host
    supplies ``verified`` only for an independently input-bound dataset ID.
    A domain candidate is eligible for a selection experiment. Execution and
    delivery still require their own permission and evidence checks.
    """
    if dataset_source not in {"verified", "declared", "unknown"}:
        raise ValueError("dataset_source must be verified, declared or unknown")
    reported = _domain_id(dataset_id) if dataset_source != "unknown" else None
    if dataset_source == "verified" and reported is None:
        raise ValueError("A verified source requires a dataset_id")
    domain = reported if dataset_source == "verified" else None
    specs = building_specs()
    references = evidence_rows() if domain else []
    candidates = []
    domain_tools = []
    for tool in dict.fromkeys(compatible_tools):
        spec = specs.get(tool)
        deployed = tuple(deployment_checkpoints.get(tool, ()))
        expected = ()
        if spec:
            expected = tuple(component["sha256"] for component in spec.get("components", ())) or (spec["sha256"],)
        bound = bool(expected) and deployed == expected
        training_domain = spec["dataset"] if bound else None
        measurements = [
            {"protocol_id": row["protocol_id"], "sample_count": row["sample_count"], "f1": row["metrics"]["f1"]}
            for row in references
            if bound and row["tool"] == tool and row["dataset_id"] == domain
            and row["checkpoint_sha256"] == expected[-1]
            and (len(expected) == 1 or set(row.get("checkpoint_components", ())) == set(expected))
            and row["task"] == "building_change" and row["subset_role"] == "routing_reference"
            and row["sample_count"] >= 8 and row["metrics"]["f1"] is not None
        ]
        if domain is None or not bound:
            relation = "unknown"
        elif training_domain == domain:
            relation = "training_domain"
        elif measurements:
            relation = "evaluated_domain"
        else:
            relation = "no_domain_evidence"
        passes_references = all(row["f1"] >= MINIMUM_BUILDING_REFERENCE_F1 for row in measurements)
        if relation in {"training_domain", "evaluated_domain"} and passes_references:
            domain_tools.append(tool)
        candidates.append({
            "tool": tool,
            "deployment_verified": bound,
            "checkpoint_hashes": list(deployed) if bound else [],
            "training_dataset_id": training_domain,
            "domain_relation": relation,
            "reference_evidence": measurements,
        })
    filter_applied = filter_to_domain and domain is not None
    return {
        "dataset_id": reported,
        "dataset_source": dataset_source,
        "candidates": candidates,
        "filter_applied": filter_applied,
        "candidate_tools": domain_tools if filter_applied else [row["tool"] for row in candidates],
    }
