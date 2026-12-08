"""Dataset records and results linked to exact model checkpoints."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "reports/dataset-model-research-20261205/research.json"
EVIDENCE = ROOT / "configs/agent/domain-routing-evidence.json"
PUBLISHED = ROOT / "configs/registry"
MINIMUM_BUILDING_REFERENCE_F1 = 0.5
ADDITIONAL_MCP_MODELS = {
    "R003": ("bit", "rs_bit_detect_buildings", (256, 256)),
    "R006": ("changeformer_levir", "rs_changeformer_levir_detect_buildings", (256, 256)),
    "R007": ("changeformer_dsifn", "rs_changeformer_detect_mixed_changes", (256, 256)),
    "R008": ("snunet", "rs_snunet_cdd_detect_changes", (256, 256)),
    "R009": ("snunet", "rs_snunet_c16_detect_buildings", (256, 256)),
    "R012": ("ddpm_cd", "rs_ddpm_cd_detect_buildings", (256, 256)),
    "R031": ("mci_road", "rs_mci_detect_semantic_changes", (256, 256)),
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_registry(*, use_published=True):
    data = read_json(RESEARCH)
    sources = {item["id"]: item for item in data["sources"]}
    datasets = {row["id"]: dict(row, checked_date=data["date"]) for row in data["datasets"]}
    datasets["valaiscd"] = {
        "id": "valaiscd", "name": "ValaisCD", "tasks": ["T01"],
        "modality": "registered aerial RGB image pairs", "labels": "binary building-footprint change",
        "gsd_m": .5, "input_size": [256, 256], "dates": [2017, 2023],
        "split": {"validation": "Sierre", "test": "Martigny", "training": "Sion"},
        "source_url": "https://huggingface.co/datasets/EPFL-ECEO/ValaisCD/tree/dbf58176968d17c964cfda960a314b243f73ca8b",
        "license": "MIT on publisher dataset card",
        "label_method": "SwissTLM3D vector footprints; date mismatch may affect supervision",
        "checked_date": data["date"],
    }
    models, relationships = {}, []
    for row in data["records"]:
        # The research record identifies a model/weight combination, including
        # candidates for which a suitable public checkpoint was never found.
        model = dict(row, model_id=row["id"], checked_date=data["date"])
        model["sources"] = [sources[key] for key in row["source_ids"] if key in sources]
        if row["id"] in ADDITIONAL_MCP_MODELS:
            service, tool, size = ADDITIONAL_MCP_MODELS[row["id"]]
            model.update(tool_id=tool, service=service, native_size=list(size), integration_state="mcp_registered")
        models[row["id"]] = model
        training = row.get("trained_on")
        if isinstance(training, dict) and training.get("dataset_id") in datasets:
            relationships.append({"model_id": row["id"], "dataset_id": training["dataset_id"],
                                  "relationship": "trained_on", "evidence": training.get("evidence")})
        relationships.append({"model_id": row["id"], "dataset_id": row["dataset_id"],
                              "relationship": "survey_candidate", "status": row["status"],
                              "evidence_urls": row.get("evidence_urls", [])})
    validation = read_json(EVIDENCE) if EVIDENCE.is_file() else {}
    for tool, spec in BUILDING.items():
        model = models[spec["model_id"]]
        model.update(tool_id=tool, service=spec["service"], native_size=spec["size"],
                     local_checkpoint_sha256=approved_weights(spec), local_evaluations=[])
        for key, relationship in (("entries", "local_routing_reference"), ("test_entries", "local_held_out_test")):
            for row in validation.get(key, ()):
                if row["tool"] == tool and row["checkpoint_sha256"] == model["local_checkpoint_sha256"]:
                    relationships.append(dict(row, model_id=spec["model_id"], relationship=relationship))
                    model["local_evaluations"].append(row)
    registry = {"datasets": datasets, "models": models, "relationships": relationships}
    if use_published and (PUBLISHED / "manifest.json").is_file():
        manifest = read_json(PUBLISHED / "manifest.json")
        if manifest.get("selection_contract_sha256") and digest(PUBLISHED / "selection-contracts.json") != manifest["selection_contract_sha256"]:
            raise ValueError("Selection contracts changed; rebuild the registry")
        for name in ("datasets", "models", "relationships", "evaluations"):
            path = PUBLISHED / f"{name}.json"
            if digest(path) != manifest["files"][path.name]:
                raise ValueError(f"Registry checksum mismatch: {path.name}; rebuild the registry")
        registry["datasets"].update(read_json(PUBLISHED / "datasets.json"))
        for key, record in read_json(PUBLISHED / "models.json").items():
            live = models.get(key, {}).get("local_evaluations", [])
            record["local_evaluations"] = live + record.get("local_evaluations", [])
            models[key] = record
        registry["relationships"].extend(read_json(PUBLISHED / "relationships.json"))
    return registry


# Executable policy for the building pilot only. Research entries for other
# tasks remain searchable. Each tool pins preprocessing at its own entry point.
BUILDING = {
    "rs_tinycd_detect_buildings": {
        "model_id": "R001", "service": "tinycd", "dataset": "levir", "size": [256, 256],
        "file": "RS-Weight/tinycd/levir_best.pth",
        "fallback": "algorithms/tinycd/pretrained_models/levir_best.pth",
        "sha256": "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e",
    },
    "rs_tinycd_whu_detect_buildings": {
        "model_id": "R002", "service": "tinycd_whu", "dataset": "whu", "size": [256, 256],
        "file": "RS-Weight/tinycd_whu/whu_best.pth",
        "sha256": "13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4",
    },
    "rs_changer_s2looking_detect_buildings": {
        "model_id": "R028", "service": "changer_s2looking", "dataset": "s2looking", "size": [1024, 1024],
        "file": "RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt",
        "sha256": "cd61dfdec9c5511bb21de781325ccf2522b26ab5da69f1b72dd17c89e37d8022",
    },
}


ADDITIONAL_BUILDING = {
    "rs_bit_detect_buildings": ("R003", "levir"),
    "rs_changeformer_levir_detect_buildings": ("R006", "levir"),
    "rs_snunet_c16_detect_buildings": ("R009", "levir"),
    "rs_ddpm_cd_detect_buildings": ("R012", "levir"),
    "rs_mci_detect_buildings": ("R031", "levir-mci"),
}


def building_specs():
    """Resolve additional binary endpoints from pinned deployed checkpoint records."""
    result = dict(BUILDING)
    path = PUBLISHED / "models.json"
    if path.is_file():
        manifest = read_json(PUBLISHED / "manifest.json")
        if digest(path) != manifest["files"]["models.json"]:
            raise ValueError("Model registry checksum mismatch")
        records = read_json(path)
        for tool, (model_id, dataset) in ADDITIONAL_BUILDING.items():
            model = records.get(model_id, {})
            files = model.get("checkpoint_files", [])
            if model.get("operational_status") != "callable" or not files:
                continue
            # DDPM's final component is its change head, the primary MCP weight.
            result[tool] = {"model_id": model_id, "dataset": dataset, "service": model["service"],
                            "size": model["native_size"], "file": files[-1]["path"],
                            "sha256": files[-1]["sha256"], "components": files}
    return result


@lru_cache(maxsize=32)
def _weight_digest(path, size, modified_ns):
    return digest(path)


def weight_digest(path):
    stamp = path.stat()
    return _weight_digest(str(path), stamp.st_size, stamp.st_mtime_ns)


def approved_weights(spec):
    for item in spec.get("components", []):
        path = ROOT / item["path"]
        if not path.is_file() or weight_digest(path) != item["sha256"]:
            return None
    path = ROOT / spec["file"]
    if not path.is_file() and "fallback" in spec:
        path = ROOT / spec["fallback"]
    if not path.is_file():
        return None
    actual = weight_digest(path)
    if spec.get("sha256", actual) != actual:
        return None
    return actual


def evidence_rows():
    if not EVIDENCE.is_file():
        return []
    return read_json(EVIDENCE)["entries"]


def route_building(profile, dataset_id, available_tools, allow_trial=False, evidence=None):
    """Select by compatible input and measured exact-domain/checkpoint evidence."""
    rows = evidence_rows() if evidence is None else evidence
    rankings = []
    for tool, spec in building_specs().items():
        item = {"tool": tool, "training_dataset_id": spec["dataset"], "input_size": spec["size"]}
        rankings.append(item)
        compatible = profile["compatible_rgb_pair"] and profile["before"]["size"] == spec["size"]
        if not compatible or profile.get("alignment", {}).get("status") in {"misaligned", "refused"}:
            item.update(status="input_incompatible", reason="rgb_grid_or_alignment")
            continue
        weight = approved_weights(spec) if tool in available_tools else None
        if weight is None:
            item.update(status="unavailable", reason="missing_tool_or_weight")
            continue
        item["checkpoint_sha256"] = weight
        required_components = {value["sha256"] for value in spec.get("components", [])}
        measurements = [row for row in rows if row["tool"] == tool
                        and row["dataset_id"] == dataset_id and row["checkpoint_sha256"] == weight
                        and row["task"] == "building_change" and row["subset_role"] == "routing_reference"
                        and row["sample_count"] >= 8 and row["metrics"]["f1"] is not None
                        and (len(required_components) < 2 or set(row.get("checkpoint_components", [])) == required_components)]
        if measurements:
            measurement = max(measurements, key=lambda row: (row["sample_count"], row["protocol_id"]))
            item.update(status="measured_candidate", evidence=measurement,
                        reason="matching_task_dataset_and_checkpoint_with_local_measurement")
        else:
            item.update(status="compatible_unverified", reason="no_matching_local_accuracy_evidence")
    measured = [row for row in rankings if row["status"] == "measured_candidate"]
    measured.sort(key=lambda row: (-row["evidence"]["metrics"]["f1"],
                                  row["evidence"].get("mean_inference_seconds") or float("inf"),
                                  row["tool"]))
    for row in measured:
        if row["evidence"]["metrics"]["f1"] < MINIMUM_BUILDING_REFERENCE_F1:
            row.update(status="measured_below_minimum", reason="reference_f1_below_acceptance_floor")
    # Compare only on a common frozen reference subset/label protocol.
    eligible = [row for row in measured if row["status"] == "measured_candidate"]
    comparable = len({row["evidence"]["protocol_id"] for row in eligible}) <= 1
    compatible = [row for row in rankings if row["status"] == "compatible_unverified"]
    decision, primary, secondary = "manual_review", None, None
    reason = "no_matching_local_accuracy_evidence"
    if dataset_id and eligible and comparable:
        primary = eligible[0]
        secondary = eligible[1] if len(eligible) > 1 else None
        decision = "route_using_local_reference"
        reason = "reference_evidence_passed"
    elif not comparable:
        reason = "reference_protocols_differ"
    elif measured:
        reason = "reference_f1_below_acceptance_floor"
    elif allow_trial:
        named = [row for row in compatible if row["training_dataset_id"] == dataset_id]
        if len(named) == 1 or len(compatible) == 1:
            primary = (named or compatible)[0]
            decision = "provisional_trial"
            reason = "caller_enabled_unverified_trial"
    return {"decision": decision, "declared_dataset_id": dataset_id,
            "primary": primary, "secondary": secondary, "candidates": rankings,
            "reason": reason, "minimum_reference_f1": MINIMUM_BUILDING_REFERENCE_F1,
            "evidence_comparable": comparable, "secondary_budget": 1,
            "scope": "building_change; dataset identity supplied by caller, local references have stated limits"}
