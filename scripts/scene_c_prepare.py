"""Prepare one local Scene C Job from explicitly approved deployment inputs."""

import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

from agent_framework import scene_runtime, scene_transport


_SERVICE_REQUIRED = {"command", "args", "command_sha256", "entry_sha256"}
_SERVICE_OPTIONAL = {"cwd", "env", "tools"}
_ENV_PATHS = {"RS_WEIGHT_PATH", "SCHANGER_HOME", "FOTBCD_SOURCE", "FOTBCD_WEIGHTS"}


def _file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _approved_json(path, expected_sha256, description):
    data = scene_runtime._path(path.absolute()).read_bytes()
    if sha256(data).hexdigest() != scene_runtime._digest(expected_sha256):
        raise ValueError(f"{description} SHA-256 does not match its approval")
    return json.loads(data)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _validate_services(services):
    if not isinstance(services, dict):
        raise ValueError("Expected a deployment services object")
    for service in services.values():
        if (not isinstance(service, dict) or _SERVICE_REQUIRED - service.keys()
                or service.keys() - (_SERVICE_REQUIRED | _SERVICE_OPTIONAL)):
            raise ValueError("Expected pinned service command, args and approved service fields")
        args = service["args"]
        if not isinstance(args, list) or not args or any(not isinstance(arg, str) for arg in args):
            raise ValueError("Service args must be a list of strings ending with its entry script")
        if "cwd" in service and not scene_runtime._path(service["cwd"]).is_dir():
            raise ValueError("Service cwd must be an absolute local directory")
        env = service.get("env", {})
        if (not isinstance(env, dict) or env.keys() - scene_transport._DEPLOYMENT_ENV
                or any(not isinstance(value, str) for value in env.values())):
            raise ValueError("Service environment includes a key or value outside the deployment contract")
        for key in env.keys() & _ENV_PATHS:
            scene_runtime._path(env[key])
        if "PYTHONPATH" in env:
            for entry in env["PYTHONPATH"].split(os.pathsep):
                scene_runtime._path(entry)


def _mcp_template(job_path, job_sha256):
    return {
        "mcpServers": {
            "scene_c": {
                "command": str(Path(sys.executable).absolute()),
                "args": ["-B", "-m", "mcp_services.scene_c.server",
                         "--job", str(job_path), "--sha256", job_sha256],
                "cwd": str(Path(__file__).resolve().parents[1]),
                "env": {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
                "exposure": "deferred",
                "timeout": 300,
            }
        },
        "autoEnableCodemode": False,
    }


def prepare(*, deployment, deployment_sha256, request_id, before, after, target, intent, output,
            declared_source=None, manifest=None, registration=None, registration_sha256=None,
            attempt=1, assist_statistics=False, mcp=False):
    """Validate a Job without opening transport, then write it to a fresh directory."""
    config = _approved_json(deployment, deployment_sha256, "Deployment")
    scene_runtime._object(config, {"services", "backends"}, "deployment")
    _validate_services(config["services"])
    if (registration is None) != (registration_sha256 is None):
        raise ValueError("Registration path and its independently approved SHA-256 must be given together")
    if registration is not None and manifest is None:
        raise ValueError("Registered jobs require the manifest referenced by the registration")

    record = None
    if registration is not None:
        record = _approved_json(registration, registration_sha256, "Registration")
        if (not isinstance(record, dict) or "source" not in record
                or any(type(record.get(key)) is not bool for key in (
                    "same_parent", "temporal_pair", "source_conflict", "published_grid_comparable"
                ))):
            raise ValueError("Expected an independently reviewed source registration object")

    request = {"id": request_id, "target": list(target), "intent": intent, "declared_source": declared_source}
    for role, argument in (("before", before), ("after", after)):
        path = scene_runtime._path(argument.absolute())
        request.update({role: str(path), f"{role}_sha256": _file_hash(path)})
    request["manifest_sha256"] = (
        _file_hash(scene_runtime._path(manifest.absolute())) if manifest is not None
        else sha256(_json_bytes(request)).hexdigest()
    )

    directory = scene_runtime._path(output.absolute(), must_exist=False)
    job_path = directory / "job.json"
    job = dict(request=request, registration=record, **config, work=str(directory / "run"),
               attempt=attempt, assist_statistics=assist_statistics)
    # Runtime validation normalizes the service selection in place.
    scene_runtime._validate_job(deepcopy(job))
    job_bytes = _json_bytes(job)
    job_sha256 = sha256(job_bytes).hexdigest()
    files = {"job.json": job_bytes}
    if mcp:
        files["mcp.json"] = _json_bytes(_mcp_template(job_path, job_sha256))
    files["job.sha256"] = (job_sha256 + "\n").encode("ascii")

    directory.mkdir(mode=0o700)
    for name, content in files.items():
        with (directory / name).open("xb") as stream:
            stream.write(content)
    return job_path, job_sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--deployment-sha256", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--target", type=int, nargs=4, metavar=("X", "Y", "W", "H"), required=True)
    parser.add_argument("--intent", choices=("strict", "estimate_allowed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--declared-source")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--registration-sha256")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--assist-statistics", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    try:
        job_path, digest = prepare(**vars(parser.parse_args(argv)))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"job": str(job_path), "sha256": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
