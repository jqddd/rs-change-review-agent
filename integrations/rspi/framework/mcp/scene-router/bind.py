"""Host-only preparation for one approved native RGB pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp

from PIL import Image

from server import local, source_root

HERE = Path(__file__).resolve().parent
MODELS = {
    ("T02", 256): ("R031",),
    ("T03", 256): ("R022", "R007"),
    ("T03", 512): ("R023",),
    ("T04", 512): ("R032",),
    ("T05", 256): ("R040",),
    ("T06", 512): ("R024",),
}


def checked_weight(root, record):
    path = root / record["path"]
    if path.is_file() and path.resolve().is_relative_to(root):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]:
                return path
    raise ValueError(f"Missing or invalid {path}, see mcp/scene-router/weights/README.md")


def executable(path):
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Provide an absolute detector Python executable")
    return path


def service_paths(entries, names, check):
    paths = {}
    for entry in entries:
        name, sep, path = entry.partition("=")
        if not sep or name not in names or name in paths:
            raise ValueError(f"Expected one SERVICE=ABSOLUTE_PATH entry per detector: {entry}")
        paths[name] = check(path)
        if not paths[name].is_file():
            raise ValueError(f"Expected a regular file for {name}: {path}")
    return paths


def detectors(source, weights, python, ids, *, python_by_service, overlays, partial):
    models = json.loads((source / "configs/registry/models.json").read_text("utf-8"))
    services = {}
    verified = set()
    for key in ids:
        model = models[key]
        name = model["service"]
        try:
            weight = checked_weight(weights, model["checkpoint_files"][0])
        except (OSError, ValueError):
            if not partial:
                raise
            print(f"Excluded unavailable checkpoint: {key}", file=sys.stderr)
            continue
        verified.add(key)
        if name in services:
            continue  # The same BiFA process serves multiple checked checkpoints.
        env = {"RS_DEVICE": "cpu", "HF_HUB_OFFLINE": "1", "PROJ_NETWORK": "OFF",
               "RS_NUM_THREADS": "1", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        flags = ["-I", "-B"]
        if name == "multidomain":
            args = [str(HERE / "bifa.py"), str(source), str(weights)]
        else:
            args = [str(source / "mcp_services" / name / "server.py")]
            env["RS_WEIGHT_PATH"] = str(weight)
        if name in overlays:
            flags.append("-S")
            args = [str(overlays[name]), name]
        services[name] = dict(command=str(python_by_service.get(name, python)),
                              args=[*flags, "-X", "utf8", *args],
                              env=env, cwd=str(source), result_contract="rs_inference")
    if not verified:
        raise ValueError("No compatible verified checkpoints")
    return services, verified


def bind(args):
    source = source_root()
    from mcp_services.cross_scene.bindings import RGB_SERVICES, bind_pair

    weights = local(os.environ.get("RSPI_MCP_WEIGHTS_DIR", HERE / "weights"))
    with Image.open(args.before) as first, Image.open(args.after) as second:
        width, height = first.size
        selected = {task: ids for (task, size), ids in MODELS.items()
                    if size == width and args.task_id in (None, task)}
        if not selected or width != height or first.size != second.size or any(
                im.mode != "RGB" or im.format not in ("PNG", "JPEG") for im in (first, second)):
            raise ValueError("Expected a compatible pair of native RGB PNG/JPEG files")
    names = set().union(*RGB_SERVICES.values())
    python_by_service = service_paths(getattr(args, "detector_python_for", ()), names, executable)
    overlays = service_paths(getattr(args, "detector_overlay_for", ()), names - {"multidomain"}, local)
    ids = [model for models in selected.values() for model in models]
    services, verified = detectors(source, weights, executable(args.detector_python), ids,
                                   python_by_service=python_by_service, overlays=overlays,
                                   partial=args.task_id is None)
    # DSIFN and CLCD share a process. Approve each task only with its own verified weights.
    available = {task for task, keys in selected.items() if verified.intersection(keys)}
    with TemporaryDirectory(dir=args.work_root) as tmp:
        config = Path(tmp) / "detectors.json"
        config.write_text(json.dumps({"mcpServers": services}), encoding="utf-8")
        raw = bind_pair(args.question_file, args.before, args.after, work_root=tmp,
                        config=config, selector_python=sys.executable, checkpoint_root=weights,
                        confirm_alignment=args.confirm_alignment)
        entry = json.loads(raw.read_text("utf-8"))["mcpServers"]["scene_router"]
        request = json.loads((raw.parent / "request.json").read_text("utf-8"))
    work = Path(mkdtemp(prefix="scene-", dir=args.work_root))
    request["work_root"] = str(work)
    request["targets"] = [t for t in request["targets"] if t["task_id"] in available]
    approved = work / "approved.json"
    data = json.dumps(request, indent=2).encode()
    approved.write_bytes(data)
    entry.update(args=["-I", "-B", "-X", "utf8", str(HERE / "server.py"),
                       "--question-file", str(args.question_file),
                       "--question-sha256", request["question_sha256"],
                       "--legacy-config", str(approved),
                       "--legacy-sha256", hashlib.sha256(data).hexdigest()],
                 cwd=str(HERE), env={"SCENE_SOURCE_ROOT": str(source),
                                     "RSPI_MCP_WEIGHTS_DIR": str(weights)}, exposure="deferred")
    del entry["toolExposure"]
    result = work / "rspi.json"
    result.write_text(json.dumps({"autoEnableCodemode": False, "mcpServers": {"scene-router": entry}},
                                 indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("question-file", "before", "after", "work-root"):
        parser.add_argument("--" + field, required=True, type=local)
    parser.add_argument("--task-id", choices=sorted({task for task, _ in MODELS}),
                        help="Bind only this task. If omitted, bind all tasks compatible with the image size.")
    parser.add_argument("--detector-python", required=True, type=Path)
    parser.add_argument("--detector-python-for", action="append", default=[], metavar="SERVICE=PYTHON",
                        help="Override the detector interpreter for a service. Repeatable.")
    parser.add_argument("--detector-overlay-for", action="append", default=[], metavar="SERVICE=SCRIPT",
                        help="Launch a service through a trusted dependency overlay script. Repeatable.")
    parser.add_argument("--confirm-alignment", action="store_true", required=True)
    try:
        print(bind(parser.parse_args()))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
