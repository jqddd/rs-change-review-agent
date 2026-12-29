"""Bind a reviewed deployment and one approved pair to a fresh local workspace config."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
WHU_SUM = HERE / "weights/SHA256SUMS.optional.txt"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def asset_paths(*, include_whu=False):
    root = Path(os.environ.get("RSPI_MCP_WEIGHTS_DIR", HERE / "weights"))
    dino = Path(os.environ.get("SCENE_DINO_DIR", root / "dinov2-small"))
    checks = (HERE / "weights/SHA256SUMS.txt").read_text("utf8").splitlines()
    if include_whu:
        checks += WHU_SUM.read_text("utf8").splitlines()
    for line in checks:
        expected, name = line.split("  ", 1)
        path = dino / Path(name).name if name.startswith("dinov2-small/") else root / name
        if not path.is_absolute() or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or invalid {name}. See mcp/scene-c/weights/README.md")
    return root.resolve(), dino.resolve()


def source_root():
    root = Path(os.environ.get("SCENE_SOURCE_ROOT", ""))
    if not root.is_absolute() or not (root / "mcp_services/scene_c/server.py").is_file():
        raise ValueError("Set SCENE_SOURCE_ROOT to the absolute path of the pinned Scene C checkout")
    sys.path.insert(0, str(root))
    return root.resolve()


def interpreter(path):
    # Resolving a venv symlink would launch the base interpreter on Unix.
    if not path.is_file():
        raise ValueError(f"Expected a Python interpreter: {path}")
    return str(path.absolute())


def prepare(args):
    source = source_root()
    from scripts.build_fingerprints import update_database
    from scripts.scene_c_prepare import prepare as prepare_job, _approved_json

    deployment = _approved_json(args.deployment, args.deployment_sha256, "deployment")
    registration = _approved_json(args.registration, args.registration_sha256, "registration")
    template = json.loads((source / "examples/scene_c/experts/deployment.template.json").read_bytes())
    backends = template["backends"]
    include_whu = "tinycd_whu" in deployment["backends"]
    if include_whu != ("tinycd_whu" in deployment["services"]):
        raise ValueError("Enable tinycd_whu in both deployment services and backends")
    if include_whu:
        checkpoint_sha256, checkpoint = WHU_SUM.read_text("utf8").strip().split("  ", 1)
        backends["tinycd_whu"] = {"checkpoint": checkpoint, "checkpoint_sha256": checkpoint_sha256,
                                  "domain": "whu", "tool": "rs_tinycd_whu_detect_buildings"}
    if deployment["backends"].keys() != backends.keys():
        raise ValueError("Expected the seven approved backends and only the optional tinycd_whu backend")
    weights, dino = asset_paths(include_whu=include_whu)
    for name, spec in backends.items():
        expected = weights / spec["checkpoint"].removeprefix("<assets>/")
        backend = deployment["backends"][name]
        if Path(backend["checkpoint"]).resolve() != expected.resolve() or any(
                backend[k] != spec[k] for k in ("checkpoint_sha256", "domain", "tool")):
            raise ValueError(f"Check {name} against mcp/scene-c/weights/README.md")
    for service in deployment["services"].values():
        if not {"entry_sha256", "command_sha256"} <= service.keys():
            raise ValueError("Pin the service entry and interpreter")
    project = args.project.resolve(strict=True)
    output = args.output.resolve()
    if not project.is_dir() or output.is_relative_to(project):
        raise ValueError("Use a private new output directory outside the project")
    output.mkdir(mode=0o700)
    job_path, job_hash = prepare_job(
        deployment=args.deployment, deployment_sha256=args.deployment_sha256,
        registration=args.registration, registration_sha256=args.registration_sha256,
        request_id=registration["id"], target=registration["target"], intent=registration["intent"],
        declared_source=registration["declared_source"], manifest=args.manifest,
        before=args.before, after=args.after, output=output / "approved")
    refs = source / "examples/scene_c/references"
    features = output / "features"
    features.mkdir()
    manifest = json.loads((refs / "manifest.template.json").read_bytes())
    for spec in manifest["sources"].values():
        spec["path"] = str(refs / spec["path"])
    for name, expected in manifest["files"].items():
        if digest(refs / name) != expected:
            raise ValueError(f"Invalid feature file {name}")
        shutil.copyfile(refs / name, features / name)
    manifest.update(stats_python=interpreter(args.stats_python),
                    weights=str(dino / "model.safetensors"), model_config=str(dino / "config.json"))
    feature_file = features / "manifest.json"
    feature_file.write_text(json.dumps(manifest), encoding="utf8")
    if update_database(refs / "inventory.csv", output / "fingerprints.sqlite") != 393:
        raise ValueError("Expected 393 source fingerprints")
    config = dict(project_root=str(project), approved_jobs=[dict(path=str(job_path), sha256=job_hash)],
                  references=dict(root=str(output), python=interpreter(args.dino_python),
                                  feature_manifest_sha256=digest(feature_file),
                                  screening_template_sha256=job_hash))
    path = output / "web.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf8")
    print(json.dumps(dict(SCENE_WEB_CONFIG=str(path), SCENE_WEB_SHA256=digest(path))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("deployment", "registration", "manifest", "before", "after", "stats-python",
                "dino-python", "project", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("deployment", "registration"):
        parser.add_argument("--" + key + "-sha256", required=True)
    try:
        prepare(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.error(str(error))
