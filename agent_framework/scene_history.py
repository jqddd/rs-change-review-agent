"""Expose checkpoint-bound routing references for already eligible Scene C backends."""

import hashlib
import json

from .domain_registry import building_specs, load_registry
from .scene_detector import _TOOLS


_DOMAIN_ALIASES = {
    "levir-cd": "levir",
    "levircd": "levir",
    "levir-cd+": "levirplus",
    "levir-cd-plus": "levirplus",
    "levir+": "levirplus",
    "mci": "levir-mci",
    "whu-cd": "whu",
}

# These Scene C deployments have approved weights but no routing references in the registry.
_EXTERNAL = {
    "schanger": ("s2looking", "70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c"),
    "fotbcd_hybridsiam": ("fotbcd", "01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed"),
    "schanger_plus": ("levirplus", "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530"),
    "bandon_tinycd": ("bandon", "bc9aadb02b165fa842b2e98f30ea6684ef924529ddd2557eaf8677c15ff1cea0"),
    "gz_dminet": ("gz", "bd66ea4ab8a1c733b4598721128ceeb2c567299fda302d87984f91ec0ca222f8"),
    "mci": ("levir-mci", "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9"),
}

# Recomputed from the dev16 fixed-model matrix after excluding all quick-panel overlaps.
# Evidence and replay command: week4/local-verification/reference-1217/seven/history/.
_DEV16_F1 = {
    "tinycd": (0.7418992054501975, 0.023204085627346657),
    "schanger": (0.4963819830023993, 0.32357515073800236),
    "fotbcd_hybridsiam": (0.8599995743805463, 0.3779230610419104),
    "schanger_plus": (0.8293558557521921, 0.41517781623703626),
    "bandon_tinycd": (0.0037616128082246796, 0.010564257595136455),
    "gz_dminet": (0.42510409106535774, 0.1471351087297864),
    "mci": (0.6696646081882726, 0.21072250849687535),
}
_DEV16_TINYCD_SHA256 = "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"


def _domain_id(name: str) -> str:
    key = name.strip().casefold().replace("_", "-")
    return _DOMAIN_ALIASES.get(key, key)


def history_for(backends: dict, domains: list[str]) -> dict:
    """Use the host's validated Job metadata and treat domains only as search hints."""
    if not backends:
        return {}
    registry = load_registry()
    specs = building_specs()
    requested = {_domain_id(domain) for domain in domains if isinstance(domain, str)}
    for dataset_id, dataset in registry["datasets"].items():
        if _domain_id(dataset.get("name") or dataset_id) in requested:
            requested.add(dataset_id)

    result = {}
    for backend, config in backends.items():
        tool = _TOOLS.get(backend)
        if not tool or config.get("tool") != tool:
            continue
        deployed = (config.get("domain"), config.get("checkpoint_sha256"))
        if backend in _EXTERNAL:
            if deployed == _EXTERNAL[backend]:
                result[backend] = {"training_domains": [deployed[0]], "references": []}
            continue

        spec = specs.get(tool)
        if not spec:
            continue
        model_id = spec["model_id"]
        model = registry["models"].get(model_id, {})
        hashes = [item["sha256"] for item in spec.get("components", [spec])]
        identity = hashes[0] if len(hashes) == 1 else hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
        if (deployed != (spec["dataset"], spec["sha256"])
                or model.get("canonical_model_id") != model_id
                or model.get("operational_status") != "callable"
                or model.get("tool_id") != tool
                or model.get("checkpoint_id") != f"{model_id}:{identity}"
                or model.get("trained_on", {}).get("dataset_id") != deployed[0]
                or [file["sha256"] for file in model.get("checkpoint_files", [])] != hashes):
            continue

        references = []
        # Match tool_selection's exact checkpoint, routing subset and dataset rules.
        for row in model.get("local_evaluations", []):
            domain = row.get("dataset_id")
            if (domain not in requested or domain not in registry["datasets"]
                    or not row.get("evaluation_id")
                    or row.get("eligible_for_routing") is not True
                    or row.get("subset_role") != "routing_reference"
                    or row.get("evaluation_kind") != "routing_reference"
                    or row.get("weight_binding") != "exact_hash"
                    or row.get("checkpoint_id") != model["checkpoint_id"]
                    or row.get("observed_checkpoint_sha256") != hashes):
                continue
            size = row.get("sample_count")
            f1 = row.get("metrics", {}).get("f1")
            reference = {
                "evaluation_id": row["evaluation_id"],
                "domain": domain,
                "sample_count": size if type(size) is int and size > 0 else None,
                "change_f1": f1 if type(f1) in (int, float) and 0 <= f1 <= 1 else None,
            }
            if reference not in references:
                references.append(reference)
        result[backend] = {"training_domains": [deployed[0]], "references": references}
    for backend, entry in result.items():
        if backend in _DEV16_F1 and (
            backend != "tinycd" or backends[backend].get("checkpoint_sha256") == _DEV16_TINYCD_SHA256
        ):
            whu_f1, egy_f1 = _DEV16_F1[backend]
            entry["historical_benchmarks"] = [
                {"evaluation_id": "dev16-fixed-excluding-quick-panel-whu", "domain": "whu",
                 "sample_count": 30, "change_f1": whu_f1},
                {"evaluation_id": "dev16-fixed-excluding-quick-panel-egy", "domain": "egy-bcd",
                 "sample_count": 26, "change_f1": egy_f1},
            ]
    return result
