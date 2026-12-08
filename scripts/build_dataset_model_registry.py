"""Build and verify the local dataset/checkpoint/evaluation registry without model loading."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.domain_registry import load_registry

OUT = ROOT / "configs/registry"
CATALOG = "outputs/mcp-agent/20261205-214122-ff969f39/catalog.json"
AUDIT_DATE = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
# Each canonical entry describes one deployed checkpoint or one untrained method.
# Other research entries remain candidates, including other weights of the same graph.
MODELS = {
    "R001": ("tinycd", "rs_tinycd_detect_buildings", "T01", "RS-Weight/tinycd/levir_best.pth"),
    "R002": ("tinycd_whu", "rs_tinycd_whu_detect_buildings", "T01", "RS-Weight/tinycd_whu/whu_best.pth"),
    "R003": ("bit", "rs_bit_detect_buildings", "T01", "algorithms/bit/checkpoints/best_ckpt.pt"),
    "R006": ("changeformer_levir", "rs_changeformer_levir_detect_buildings", "T01", "algorithms/changeformer/checkpoints/best_ckpt.pt"),
    "R007": ("changeformer_dsifn", "rs_changeformer_detect_mixed_changes", "T03", "RS-Weight/changeformer_dsifn/best_ckpt.pt"),
    "R008": ("snunet", "rs_snunet_cdd_detect_changes", "T03", "algorithms/snunet/checkpoints/snunet_cdd.pth"),
    "R009": ("snunet", "rs_snunet_c16_detect_buildings", "T01", "algorithms/snunet/checkpoints/snunet_levir_c16.pth"),
    "R012": ("ddpm_cd", "rs_ddpm_cd_detect_buildings", "T01", "algorithms/ddpm_cd/checkpoints/diffusion-model-I190000_E97_gen.pth|algorithms/ddpm_cd/checkpoints/cd-levir-50-100-400-best_cd_model_gen.pth"),
    "R022": ("multidomain", "rs_bifa_sysu_detect_changes", "T03", "RS-Weight/bifa/SYSU.pth"),
    "R023": ("multidomain", "rs_bifa_dsifn_detect_changes", "T03", "RS-Weight/bifa/DSIFN.pth"),
    "R024": ("multidomain", "rs_bifa_clcd_detect_changes", "T06", "RS-Weight/bifa/CLCD.pth"),
    "R028": ("changer_s2looking", "rs_changer_s2looking_detect_buildings", "T01", "RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt"),
    "R031": ("mci_road", "rs_mci_detect_semantic_changes", "T01,T02,T04", "Multi_change/models_ckpt/MCI_model.pth"),
    "R032": ("mambascd_second", "rs_mambascd_detect_semantic_changes", "T04", "RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth"),
    "R040": ("forest_change", "rs_forestchat_detect_forest_changes", "T05", "RS-Weight/forest_change/Forest-Change_model.pth"),
    "R045": ("dynamicworld_transition", "rs_dynamicworld_detect_crop_conversions", "T06", ""),
    "R048": ("sccd_monitor", "rs_sccd_initialize_monitor", "T07", ""),
    "R052": ("multidomain", "rs_floodvit_detect_sar_floods", "T08", "RS-Weight/floodvit/floodvit_state_dict.pt"),
    "R056": ("multidomain", "rs_worldfloods_compare_optical_water", "T08", "RS-Weight/worldfloods/model.pt"),
    "R057": ("sar_flood", "rs_sentinel1_detect_new_flood", "T08", ""),
    "R058": ("burn_change", "rs_dnbr_detect_burn_changes", "T09", ""),
    "R061": ("prithvi_burn", "rs_prithvi_segment_burn_scars", "T09", "RS-Weight/prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt"),
    "R063": ("bbunet", "rs_bbunet_detect_new_landslides", "T10", "RS-Weight/bbunet/bbunet_r18_state_dict.pt"),
    "R064": ("multidomain", "rs_landslide4sense_segment_landslides", "T10", "RS-Weight/landslide4sense/batch3500_F1_7396.pth"),
    "R065": ("changeos", "rs_changeos_assess_building_damage", "T11", "RS-Weight/changeos/changeos_r18.pt"),
    "R066": ("multidomain", "rs_changemamba_bright_assess_damage", "T11,T13", "RS-Weight/changemamba_bright/ckpt_ChangeMamba_bright_standard_ML_split.pth"),
    "A_SAR_GENERAL": ("sar_change", "rs_sar_detect_general_changes", "T12", ""),
    "R072": ("irg_mcs", "rs_irg_mcs_detect_heterogeneous_changes", "T13", ""),
    "R076": ("fc_siam_diff", "rs_fc_siam_diff_detect_urban_changes", "T14", "RS-Weight/fc_siam_diff/net_final.pth.tar"),
    "R078": ("hyperspectral_cva", "rs_cva_detect_hyperspectral_changes", "T15", ""),
    "R084": ("cold_monitor", "rs_cold_detect_historical_breaks", "T16", ""),
    "R087": ("m3c2", "rs_m3c2_detect_geometric_changes", "T17", ""),
    "R088": ("multidomain", "rs_c2c_compare_pointclouds", "T17", ""),
    "R090": ("anychange", "rs_anychange_detect_candidates", "T18", "RS-Weight/anychange/sam_vit_b_01ec64.pth"),
    "A_IRMAD": ("multidomain", "rs_irmad_detect_spectral_changes", "T03,T06,T15", ""),
}
ALIASES = {"R046": "R024", "R049": "R048", "R059": "R058", "R073": "R072", "R074": "R072",
           "R079": "R078", "R080": "R078", "R081": "R078", "R091": "R090", "R092": "R090"}
EXTRA_TOOLS = {
    "R031": ["rs_mci_detect_roads", "rs_mci_describe_changes", "rs_mci_detect_buildings"],
    "R001": ["rs_tinycd_detect_tiles", "rs_tinycd_measure_flip_stability"],
    "R048": ["rs_sccd_update_monitor"], "R090": ["rs_anychange_query_point"],
}
DATASETS = {
    "rbscd": ("RB-SCD", ["T02"], "RGB optical pairs", "road/bridge colour transitions", "https://github.com/AeroVILab-AHU/RB-SCD/tree/main/dataset_samples"),
    "nafd": ("NAFD interpreted Landsat disturbance intervals", ["T07", "T16"], "dated six-band Landsat observations", "expert disturbance year intervals", "https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/80881ce265ef4f2cff7c58217223ea6ca2caac04/tutorials/notebooks/10_performance_eval_general_landsat.ipynb"),
    "gbmt-slid": ("GBMT-SLID", ["T10"], "event inventory with separately prepared S2 L2A and DSM", "expert landslide inventory raster", "https://zenodo.org/records/17853584"),
    "hkscd": ("HKSCD", ["T17"], "paired point clouds", "point-level binary geometric change", "https://doi.org/10.6084/m9.figshare.31745005"),
    "burn-intensity": ("NASA/IBM Burn Intensity", ["T09"], "pre/post multispectral chips", "burn intensity classes", "https://huggingface.co/datasets/ibm-nasa-geospatial/burn_intensity"),
}
DATASET_IDS = {"whu": "whu", "s2looking": "s2looking", "dsifn": "dsifn", "sysu": "sysu", "clcd": "clcd",
               "jl1trees": "forest-jl1", "second": "second", "xview2": "xbd", "hls": "hls-burn",
               "kuro-siwo": "kuro", "gbmt": "gbmt-slid", "rbscd": "rbscd", "nafd": "nafd", "oscd": "oscd",
               "italy": "italy", "california": "california", "bayarea": "bay", "hkscd": "hkscd", "burn-intensity": "burn-intensity"}
BINARY_MODELS = {"tinycd": "R001", "tinycd_whu": "R002", "changer": "R028", "changeformer_dsifn": "R007",
                 "snunet_cdd": "R008", "forest_chat": "R040", "bifa_sysu": "R022", "bifa_dsifn": "R023", "bifa_clcd": "R024"}
# Earlier attempts are retained on disk, but do not become additional independent evidence.
SUPERSEDED = {"whu-tinycd_whu-f11a64a4", "whu-tinycd-ceab3173", "burn-intensity-dnbr-e34f8c84",
              "italy-irg-mcs-5076877f", "kuro-siwo-grd-b13c5315", "gbmt-bbunet-a6fd6cf4"}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=None)
def fingerprint(path):
    with (ROOT / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_path(value):
    path = Path(value)
    return path.relative_to(ROOT).as_posix() if path.is_absolute() else path.as_posix()


def portable(value):
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str) and value.casefold().startswith(str(ROOT).casefold() + "\\"):
        return local_path(value)
    return value


def evidence(path):
    return {"path": local_path(path), "sha256": fingerprint(path), "checked_date": AUDIT_DATE,
            "reviewer": "Codex local source audit", "verification": "local_file_sha256_verified"}


def file_record(path):
    return dict(evidence(path), size_bytes=(ROOT / path).stat().st_size)


def checkpoint_matches(record, observed):
    """An evaluation must identify the deployed checkpoint before it is weight evidence."""
    expected = {row["sha256"] for row in record["checkpoint_files"]}
    return bool(observed) and expected == set(observed)


def model_records(registry, catalog):
    for key, model in registry["models"].items():
        model.update(operational_status="survey_only", checkpoint_id=None, checkpoint_files=[],
                     evaluated_on=[], local_evaluations=[], unknown_fields=[], canonical_model_id=ALIASES.get(key, key))
    for key, (service, tool, task_ids, paths) in MODELS.items():
        entry = catalog["tools"][tool]
        cap = next(c for c in entry["capabilities"] if c.get("tool_name", tool) == tool)
        model = registry["models"].setdefault(key, {"id": key, "model_id": key, "algorithm": cap.get("algorithm", service),
                                                  "dataset_id": None, "dataset_name": "untrained", "license": None})
        files = [file_record(p) for p in paths.split("|") if p and (ROOT / p).is_file()]
        blocked = cap.get("available_for_inference") is False
        state = cap.get("operational_status", "blocked_capability") if blocked else "callable"
        if paths and len(files) != len(paths.split("|")):
            state = "blocked_missing_checkpoint"
        hashes = [f["sha256"] for f in files]
        identity = hashes[0] if len(hashes) == 1 else hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
        model.update(canonical_model_id=key, task_ids=task_ids.split(","), tool_id=tool,
                     tool_ids=[tool, *EXTRA_TOOLS.get(key, [])], service=service, operational_status=state,
                     integration_state="mcp_registered", requires_model_weights=bool(paths),
                     checkpoint_id=f"{key}:{identity}" if hashes else None,
                     checkpoint_files=files, local_checkpoint_sha256=hashes[0] if len(hashes) == 1 else None,
                     native_size=cap.get("input_size", cap.get("native_size")),
                     input_schema=entry["input_schema"], output_schema=entry["output_schema"],
                     capabilities=cap, input=entry["description"], evaluated_on=[], local_evaluations=[],
                     runtime_service=read("configs/agent/services.json")["services"][service].get("runtime_service", service),
                     evidence_urls=model.get("evidence_urls", []), checked_date=AUDIT_DATE,
                     checkpoint_verification="local_bytes_hashed; upstream provenance retained separately",
                     upstream_trained_on=model.get("trained_on"),
                     known_limits=[entry["description"]], inference_cost=[],
                     source_evidence=[evidence(CATALOG), evidence(f"mcp_services/{service}/server.py")])
        runtime = model["runtime_service"]
        model["runtime"] = {"environment": f"mcp_services/{runtime}/.venv", "files": [
            file_record(f"mcp_services/{runtime}/{name}") for name in ("pyproject.toml", "uv.lock")
            if (ROOT / f"mcp_services/{runtime}/{name}").is_file()]}
        model["unknown_fields"] = [k for k in ("license", "native_size") if not model.get(k)]
    return registry["models"]


def measured_hashes(report):
    values = set()
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("checkpoint_sha256", "weight_sha256", "verified_checkpoint_sha256", "tensor_checkpoint_sha256"):
                    values.add(item)
                elif isinstance(item, (dict, list)):
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    for key in ("provenance", "model", "checkpoint"):
        visit(report.get(key))
    if isinstance(report.get("checkpoint"), dict) and "sha256" in report["checkpoint"]:
        values.add(report["checkpoint"]["sha256"])
    if report.get("checkpoint_sha256"):
        values.add(report["checkpoint_sha256"])
    return values


def evaluation_record(path, report, model, dataset, metrics, scope, observed=None):
    record = evidence(path)
    eid = f"{Path(path).parent.name}:{model['model_id']}:{scope}"
    untrained = not model.get("requires_model_weights", True)
    matched = checkpoint_matches(model, observed if observed is not None else measured_hashes(report))
    manifests = []
    for field in ("input_manifest", "manifest"):
        filename = report.get(field)
        if isinstance(filename, str) and (ROOT / filename).is_file():
            digest = report.get("manifest_sha256")
            if digest and fingerprint(filename) != digest:
                raise ValueError(f"Evaluation manifest changed: {filename}")
            manifests.append(evidence(filename))
    record.update(evaluation_id=eid, model_id=model["model_id"], dataset_id=dataset,
                  checkpoint_id=model["checkpoint_id"] if matched else None,
                  weight_binding="not_applicable" if untrained else "exact_hash" if matched else "unverified",
                  observed_checkpoint_sha256=sorted(observed if observed is not None else measured_hashes(report)),
                  evaluation_kind=scope, metrics=metrics,
                  sample_manifests=manifests,
                  subset_role="evaluation", eligible_for_routing=False,
                  protocol={k: report[k] for k in ("protocol", "scope", "limit", "split_limit", "policy", "policy_sha256",
                             "manifest_sha256", "source_manifest_sha256", "year_window", "ground_truth_rule") if k in report},
                  sample_count=report.get("sample_count", report.get("samples", metrics.get("image_count"))),
                  sample_unit="points" if dataset == "hkscd" else "sites" if dataset == "nafd" else "image_pairs_or_chips",
                  source={k: report[k] for k in ("source", "sources", "dataset_source", "source_url", "revision", "events", "event_results") if k in report},
                  cost={k: report[k] for k in ("inference_seconds", "total_inference_seconds", "peak_cuda_bytes", "load_seconds", "device") if k in report})
    return record


def report_evaluations(models):
    result = []
    for path in sorted((ROOT / "reports/labelled-task-coverage").glob("*/summary.json")):
        name = path.parent.name
        if name in SUPERSEDED:
            continue
        dataset = next((v for k, v in DATASET_IDS.items() if name.startswith(k + "-")), None)
        if dataset is None:
            raise ValueError(f"Unmapped report: {name}; assign its dataset and protocol explicitly")
        report = read(path)
        jobs = []
        if isinstance(report.get("model"), str) and report["model"] in BINARY_MODELS:
            jobs = [(BINARY_MODELS[report["model"]], report["scores"], "labelled_scene")]
        elif "anychange" in name:
            mode = "point_query_diagnostic" if "-point-" in name else "class_agnostic_proposals"
            scores = report.get("scores", {k: report[k] for k in ("positive_query_count", "positive_matches_iou_0_5", "background_query_count", "background_queries_with_candidate_at_point", "no_query_proposal") if k in report})
            jobs = [("R090", scores, mode)]
        elif dataset == "second":
            jobs = [("R032", {"binary": report["binary_scores"], "semantic": report["semantic_scores"]}, "labelled_semantic_scene")]
        elif dataset == "xbd":
            jobs = [("R065", {"localization": report["localization_scores"], "damage": report["damage_scores"]}, "labelled_damage_scene")]
        elif dataset == "nafd":
            jobs = [("R048", report["sccd"], "disturbance_year_intervals"), ("R084", report["cold"], "disturbance_year_intervals")]
        elif dataset == "kuro":
            jobs = [("R052", report["floodvit_flood_scores"], "labelled_flood_scene"),
                    ("A_SAR_GENERAL", report["sar_change_flood_scores"], "general_sar_against_flood_labels")]
        else:
            key = {"hls-burn": "R061", "gbmt-slid": "R063", "rbscd": "R031", "oscd": "R076",
                   "italy": "R072", "california": "R072", "bay": "R078", "hkscd": "R087", "burn-intensity": "R058"}.get(dataset)
            if key is None:
                raise ValueError(f"Unmapped evaluation: {name}")
            mode = "core_diagnostic" if dataset in ("bay", "burn-intensity", "italy", "california") else "labelled_scene"
            jobs = [(key, report["scores"], mode)]
        for key, metrics, scope in jobs:
            observed = None
            if dataset == "gbmt-slid":
                row = next(iter(report["event_results"].values()))["per_tile"][0]
                observed = measured_hashes({"provenance": read(row["result"])["provenance"]})
            result.append(evaluation_record(path, report, models[key], dataset, metrics, scope, observed))
    return result


def historical_evaluations(models):
    records = []
    sources = read("reports/six-model-suitability-20261123/model_sources.json")["models"]
    p = "reports/six-model-suitability-20261123/results.json"
    report = read(p)
    mapping = {"ddpm_cd": "R012", "bit": "R003", "changeformer": "R006", "snunet": "R009", "tinycd": "R001", "mci": "R031"}
    for row in report["clean"]:
        name = row.get("model", row.get("algorithm"))
        if name not in mapping:
            raise ValueError(f"Unknown historical clean model: {name}")
        hashes = {w["sha256"] for w in sources[name]["weights"]}
        records.append(evaluation_record(p, report, models[mapping[name]], "levir-mci", row, "historical_building_test", hashes))
    p = "reports/cross-domain-review/forest/df01bafc9d/summary.json"
    report = read(p)
    records.append(evaluation_record(p, report, models["R040"], "forest", report["scores"], "labelled_scene"))
    p = "reports/cross-domain-review/mci-semantic/95ae9a3897/summary.json"
    report = read(p)
    records.append(evaluation_record(p, report, models["R031"], "levir-mci", report["scores"], "labelled_semantic_scene"))
    for role in ("entries", "test_entries"):
        for index, row in enumerate(read("configs/agent/domain-routing-evidence.json").get(role, [])):
            key = next(k for k, v in MODELS.items() if row["tool"] in [v[1], *EXTRA_TOOLS.get(k, [])])
            item = evaluation_record("configs/agent/domain-routing-evidence.json", row, models[key], row["dataset_id"], row["metrics"],
                                     "routing_reference" if role == "entries" else "held_out_evaluation",
                                     set(row.get("checkpoint_components", [row["checkpoint_sha256"]])))
            item.update(evaluation_id=f"existing-{role}-{index}", subset_role=row["subset_role"], sample_count=row["sample_count"],
                        protocol={"protocol_id": row["protocol_id"], "limit": row["evidence_limit"]},
                        eligible_for_routing=role == "entries" and item["weight_binding"] == "exact_hash")
            records.append(item)
    return records


def development_evaluations(models):
    path = ROOT / "reports/building-selection-20261207/seven-candidates-v1/registered_evidence.json"
    if not path.is_file():
        return []
    records = []
    document = read(path)
    for role in ("entries", "test_entries"):
        for index, row in enumerate(document[role]):
            key = next(k for k, value in MODELS.items() if row["tool"] in [value[1], *EXTRA_TOOLS.get(k, [])])
            kind = "development_reference" if role == "entries" else "development_held_out"
            item = evaluation_record(path, row, models[key], row["dataset_id"], row["metrics"], kind,
                                     set(row["checkpoint_components"]))
            item.update(evaluation_id=f"building-seven-{role}-{index}", subset_role=kind,
                        sample_count=row["sample_count"], eligible_for_routing=False,
                        protocol={"protocol_id": row["protocol_id"], "scope": row["evidence_limit"],
                                  "deployment_status": document["deployment_status"]},
                        sample_manifests=[evidence(path.parent / "study.json")])
            records.append(item)
    return records


def original_domain_evaluations(models):
    """Only import the complete, audited native/external verification run."""
    root = ROOT / 'reports/official-baselines-20261208/full-v1'
    report_path, validation_path = root / 'summary.json', root / 'validation.json'
    if not report_path.is_file() or not validation_path.is_file():
        return []
    report, validation, study = read(report_path), read(validation_path), read(root / 'study.json')
    if (not validation.get('passed') or report['study_sha256'] != fingerprint(root / 'study.json')
            or validation.get('study_sha256') != report['study_sha256']
            or set(validation.get('profiles', {})) != set(study['profiles'])):
        raise ValueError('Original-domain evaluation is incomplete or has changed')
    result = []
    for variant, profile in study['profiles'].items():
        summary_path = root / variant / 'summary.json'
        data = read(summary_path)
        if data != report['profiles'][variant] or data['identity']['study_sha256'] != report['study_sha256']:
            raise ValueError('Original-domain profile identity differs')
        verified = validation['profiles'][variant]
        if (verified['summary_sha256'] != fingerprint(summary_path)
                or verified['rows_sha256'] != fingerprint(root / variant / 'rows.json')):
            raise ValueError('Original-domain scores changed after validation')
        key = profile['model_id']
        observed = {item['sha256'] for item in data['identity']['weights']}
        per_sample = read(root / variant / 'rows.json')
        for group, scores in data['scores'].items():
            phase, dataset = group.split('/')
            kind = 'original_domain_protocol_check' if phase == 'official_test' else 'external_implementation_revalidation'
            metrics = dict(scores)
            if variant == 'mci' and phase == 'official_test':
                metrics['semantic'] = data['mci_three_class_scores']
            row = evaluation_record(summary_path, data, models[key], dataset, metrics, kind, observed)
            row.update(evaluation_id=f'original-domain-20261208:{variant}:{group}',
                subset_role='original_domain_test' if phase == 'official_test' else 'external_revalidation',
                sample_count=data['sample_counts'][group], eligible_for_routing=False,
                implementation_compatibility='current_contiguous_nchw_20261208',
                sample_manifests=[evidence(root / 'study.json')],
                protocol={'profile':variant,'phase':phase,'input_protocol':profile['protocol'],
                          'independence_limit':profile['independence_limit'],
                          'external_scope':'Previously examined frozen crops reused for implementation verification; not fresh blind evaluation.',
                          'implementation_files':data['identity']['implementation_files'],
                          'precision_flags':data['identity']['precision_flags'],
                          'rng':study['rng'] if variant == 'ddpm_cd' else 'eval inference; no random test augmentation'},
                source={'audit':evidence(root.parent / 'protocol_audit.json'),'validation':evidence(validation_path)},
                cost={'inference_seconds':sum(r['inference_seconds'] for r in per_sample if r['phase']==phase and r['dataset_id']==dataset),
                      'shared_instance_load_seconds':data['load_seconds'],
                      'scope':'Loading shared across native/external groups, not additive; hashing and writing excluded.'})
            result.append(row)
    return result


def transfer_screening_evaluations(models):
    """Exploratory cross-domain scores are searchable, never routing references."""
    root = ROOT / 'reports/building-generalization-20261208/frozen-v1'
    if not (root / 'summary.json').is_file() or not (root / 'validation.json').is_file():
        return []
    report, validation, study = read(root / 'summary.json'), read(root / 'validation.json'), read(root / 'study.json')
    if (not validation.get('passed') or report['study_sha256'] != fingerprint(root / 'study.json')
            or validation['study_sha256'] != report['study_sha256']):
        raise ValueError('Transfer screening audit differs')
    result = []
    for name, profile in study['profiles'].items():
        path = root / name / 'summary.json'
        data, verified = read(path), validation['profiles'][name]
        if (data != report['profiles'][name] or verified['summary_sha256'] != fingerprint(path)
                or verified['rows_sha256'] != fingerprint(root / name / 'rows.json')):
            raise ValueError('Transfer screening changed after validation')
        observed = {w['sha256'] for w in profile['weights']}
        for dataset, scores in data['scores'].items():
            scope = 'class_agnostic_proposal_building_coverage' if name == 'anychange' else 'cross_dataset_building_transfer_screen'
            row = evaluation_record(path, data, models[profile['model_id']], dataset, scores, scope, observed)
            row.update(evaluation_id=f'transfer-screen-20261208:{name}:{dataset}',
                subset_role='transfer_screening', eligible_for_routing=False,
                sample_count=scores['image_count'], sample_manifests=[evidence(root / 'study.json')],
                implementation_compatibility='frozen_20261208_source_fingerprints',
                protocol={'task_scope':profile['task_scope'],'declared_task_training_dataset':profile['trained_on'],
                          'counted_as_external_domain':dataset in data['external_domains'],
                          'sampling':study['sampling'],'labels':study['label_rules'],
                          'source':study['scope'],'limits':study['limits'],
                          'implementation_files':data['identity']['implementation_files'],
                          'anychange_policy':study['anychange_policy'] if name == 'anychange' else None,
                          'execution_compatibility':('Offline array-backend benchmark, grid32 exceeds current MCP grid<=16 contract; no production policy change.'
                                                     if name == 'anychange' else 'Native detector backend; Changer crops retain real1024 parent context.')},
                source={'validation':evidence(root / 'validation.json')},
                cost={'scope':'Includes audited prediction reuse and shared Changer whole-parent context; not an independent end-to-end timing benchmark.'})
            result.append(row)
    return result


def build():
    registry = load_registry(use_published=False)
    original_sources = {row["id"]: row for row in read("reports/dataset-model-research-20261205/research.json")["sources"]}
    for key, (name, tasks, modality, labels, url) in DATASETS.items():
        registry["datasets"][key] = {"id": key, "name": name, "tasks": tasks, "modality": modality,
                                     "labels": labels, "source_url": url, "checked_date": AUDIT_DATE}
    models = model_records(registry, read(CATALOG))
    evaluations = (report_evaluations(models) + historical_evaluations(models) + development_evaluations(models)
                   + original_domain_evaluations(models) + transfer_screening_evaluations(models))
    repaired = {'R009','R012','R031'}
    for key in repaired:
        models[key]['current_input_layout'] = 'contiguous NCHW aligned to original test loader, 2026-12-08'
        models[key]['historical_evidence_note'] = 'Inference input layout was aligned on 2026-12-08. Historical scores retain their original protocol/version and are not automatic current-version accuracy evidence.'
        models[key]['known_limits'].append(models[key]['historical_evidence_note'])
    for item in evaluations:
        if item['model_id'] in repaired and not item['evaluation_id'].startswith(('original-domain-20261208:', 'transfer-screen-20261208:')):
            item['implementation_compatibility'] = 'historical_record_requires_version_check_after_20261208_layout_alignment'
    relationships = registry["relationships"]
    for row in relationships:
        model = models[row["model_id"]]
        row.update(evidence_urls=row.get("evidence_urls", []), checked_date=row.get("checked_date", "2026-12-05"),
                   checkpoint_id=model.get("checkpoint_id"),
                   reviewer="original survey; local links audited", verification="survey_record")
    for item in evaluations:
        model = models[item["model_id"]]
        model["evaluated_on"].append(item["evaluation_id"])
        model["local_evaluations"].append(item)
        if item["cost"]:
            model["inference_cost"].append({"evaluation_id": item["evaluation_id"], **item["cost"]})
        relationships.append({k: item[k] for k in ("evaluation_id", "model_id", "checkpoint_id", "dataset_id", "path", "sha256", "checked_date", "reviewer", "verification")}
                             | {"relationship": "validation" if item["subset_role"] in ("routing_reference", "development_reference") else "test",
                                "evaluation_kind": item["evaluation_kind"], "eligible_for_routing": item["eligible_for_routing"]})
    for key, data in registry["datasets"].items():
        data["dataset_id"] = key
        data["sources"] = [original_sources[source_id] for source_id in data.get("source_ids", [])
                           if source_id in original_sources]
        for field in ("sensor", "bands", "gsd_m", "input_size", "geography", "dates", "label_granularity", "split", "license", "version", "preprocessing", "alignment", "quality", "representative_samples"):
            data.setdefault(field, None)
        data["evaluation_ids"] = [row["evaluation_id"] for row in evaluations if row["dataset_id"] == key]
        data["evaluated_versions"] = [{"evaluation_id": row["evaluation_id"], "source": row["source"],
                                       "sample_manifests": row["sample_manifests"], "protocol": row["protocol"]}
                                      for row in evaluations if row["dataset_id"] == key]
        data["source_evidence"] = [evidence("reports/dataset-model-research-20261205/research.json"), *[
            {k: row[k] for k in ("path", "sha256", "checked_date", "reviewer", "verification")}
            for row in evaluations if row["dataset_id"] == key]]
        data["representative_samples"] = [item for row in evaluations if row["dataset_id"] == key
                                          for item in row["sample_manifests"]] or None
        data["unknown_fields"] = [k for k, v in data.items() if v is None]
    for key, model in models.items():
        evaluated = model["local_evaluations"]
        model["validation_status"] = ("blocked" if model["operational_status"].startswith("blocked") else
                                      "real_data_evaluated" if evaluated else
                                      "registered_with_prior_interface_validation" if key in MODELS else "survey_only")
        model["unverified_domains"] = "Any domain outside the individually scoped evaluation records remains unverified."
        model["unknown_fields"] = sorted(set(model["unknown_fields"]) | {
            field for field in ("license", "native_size", "checkpoint_id") if model.get(field) is None})
    registry["evaluations"] = {row["evaluation_id"]: row for row in evaluations}
    return portable(registry)


def validate(registry):
    datasets, models, evaluations = (registry[k] for k in ("datasets", "models", "evaluations"))
    for row in registry["relationships"]:
        if row["model_id"] not in models or row["dataset_id"] not in datasets:
            raise ValueError("Dangling dataset/model relationship")
    for key, row in evaluations.items():
        if key != row["evaluation_id"] or fingerprint(row["path"]) != row["sha256"]:
            raise ValueError("Evaluation identity or report digest mismatch")
        if row["subset_role"] != "routing_reference" and row["eligible_for_routing"]:
            raise ValueError("Test evaluation cannot be used as routing reference")
        if row["eligible_for_routing"] and row["weight_binding"] != "exact_hash":
            raise ValueError("Routing reference must match exact checkpoint bytes")
        if row["weight_binding"] == "exact_hash" and not checkpoint_matches(models[row["model_id"]], row["observed_checkpoint_sha256"]):
            raise ValueError("Evaluation and deployed weight hashes differ")
        for item in row["sample_manifests"]:
            if fingerprint(item["path"]) != item["sha256"]:
                raise ValueError("Evaluation sample manifest changed")
    for key in MODELS:
        for item in models[key]["checkpoint_files"]:
            if fingerprint(item["path"]) != item["sha256"]:
                raise ValueError("Deployed checkpoint changed")
        for item in models[key]["source_evidence"] + models[key]["runtime"]["files"]:
            if fingerprint(item["path"]) != item["sha256"]:
                raise ValueError("Tool implementation or runtime definition changed; rebuild the registry")
    canonical = [m for k, m in models.items() if k in MODELS]
    return {"dataset_records": len(datasets), "model_and_method_records": len(models),
            "canonical_deployed_or_blocked_entries": len(canonical),
            "callable_weight_configs": sum(m["operational_status"] == "callable" and m["requires_model_weights"] for m in canonical),
            "callable_untrained_methods": sum(m["operational_status"] == "callable" and not m["requires_model_weights"] for m in canonical),
            "blocked_entries": [m["model_id"] for m in canonical if m["operational_status"] != "callable"],
            "scored_data_sources": len({e["dataset_id"] for e in evaluations.values()}),
            "evaluations": len(evaluations), "relationships": len(registry["relationships"]),
            "weight_bindings": dict(Counter(row["weight_binding"] for row in evaluations.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate published files and evidence without rewriting")
    args = parser.parse_args()
    if args.check:
        manifest = read(OUT / "manifest.json")
        registry = {name: read(OUT / f"{name}.json") for name in ("datasets", "models", "relationships", "evaluations")}
        for file, digest in manifest["files"].items():
            if fingerprint(OUT / file) != digest:
                raise ValueError(f"Published file changed: {file}")
        if fingerprint(OUT / "selection-contracts.json") != manifest["selection_contract_sha256"]:
            raise ValueError("Selection contracts changed; rebuild the registry")
        print(json.dumps(validate(registry), ensure_ascii=False))
        return
    registry = build()
    summary = validate(registry)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in registry.items():
        write_json(OUT / f"{name}.json", value)
    write_json(OUT / "manifest.json", {"schema_version": "1.0", "checked_date": AUDIT_DATE,
               "created_utc": datetime.now(timezone.utc).isoformat(), "summary": summary,
               "selection_contract_sha256": fingerprint(OUT / "selection-contracts.json"),
               "files": {f"{name}.json": fingerprint(OUT / f"{name}.json") for name in registry},
               "source_evidence": [evidence("reports/dataset-model-research-20261205/research.json"), evidence(CATALOG)],
               "unknown_value_policy": "Unverified metadata is null; survey candidates do not imply callable models.",
               "evaluation_policy": "Held-out and diagnostic results are searchable evidence; only existing frozen routing references retain routing eligibility."})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
