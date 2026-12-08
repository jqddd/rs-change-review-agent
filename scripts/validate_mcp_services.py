"""Exercise the real stdio MCP services without a language model or API key.

Run this client in either service's locked uv environment. Server processes use
their own environments; no dependency installation is performed by this script.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_SPECS = {
    "tinycd": {"tool": "rs_tinycd_detect_buildings", "foreground": "building", "size": (256, 256)},
    "tinycd_whu": {"tool": "rs_tinycd_whu_detect_buildings", "foreground": "building", "size": (256, 256)},
    "changer_s2looking": {"tool": "rs_changer_s2looking_detect_buildings", "foreground": "building", "size": (1024, 1024), "fixture": "building-domains"},
    "mci_road": {"tool": "rs_mci_detect_roads", "foreground": "road", "size": (256, 256)},
    "changeformer_dsifn": {"tool": "rs_changeformer_detect_mixed_changes", "foreground": "mixed", "size": (256, 256), "fixture": "t03"},
    "mambascd_second": {"tool": "rs_mambascd_detect_semantic_changes", "foreground": "semantic", "size": (512, 512), "fixture": "t04", "semantic": True},
    "forest_change": {"tool": "rs_forestchat_detect_forest_changes", "foreground": "forest", "size": (256, 256), "fixture": "t05"},
}
REQUIRED_RESULT_FIELDS = {
    "schema_version", "run_id", "summary", "artifacts", "diagnostics",
    "warnings", "elapsed_seconds", "provenance",
}


class ContractError(AssertionError):
    """A server answered, but its answer violates the published tool contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(value: Any) -> Any:
    return value.model_dump(mode="json", by_alias=True, exclude_none=True)


def validate_tool_listing(tools: list[Any], server: str) -> dict[str, Any]:
    """Check discoverability and the limited inference-only interface."""
    expected = SERVER_SPECS[server]["tool"]
    names = [tool.name for tool in tools]
    additional = {
        "tinycd": {"rs_tinycd_detect_tiles", "rs_tinycd_measure_flip_stability"},
        "mci_road": {"rs_mci_describe_changes", "rs_mci_detect_semantic_changes"},
    }
    require(set(names) == {expected} | additional.get(server, set()) and len(names) == len(set(names)),
            f"{server}: unexpected tool catalog {names}")
    tool = next(item for item in tools if item.name == expected)
    require(bool(tool.description), f"{expected}: missing task description")
    schema = tool.inputSchema
    properties = schema.get("properties", {})
    require(set(properties) == {"image_before", "image_after", "output_dir"},
            f"{expected}: unexpected input parameters: {sorted(properties)}")
    require({"image_before", "image_after"}.issubset(schema.get("required", [])),
            f"{expected}: both input image paths must be required")
    for name in properties:
        require(properties[name].get("type") == "string",
                f"{expected}: {name} must have a string schema")
    require(isinstance(tool.outputSchema, dict) and bool(tool.outputSchema),
            f"{expected}: no machine-readable outputSchema")
    annotations = tool.annotations
    require(annotations is not None, f"{expected}: missing tool annotations")
    require(annotations.readOnlyHint is False,
            f"{expected}: writes artifacts and must not claim readOnlyHint=true")
    require(annotations.destructiveHint is False,
            f"{expected}: must declare non-destructive artifact writing")
    require(annotations.openWorldHint is False,
            f"{expected}: local inference should declare openWorldHint=false")
    return json_value(tool)


def validate_error_result(result: Any, case: str) -> dict[str, Any]:
    """Tool-domain errors must be MCP errors, not successful error strings."""
    require(result.isError is True, f"{case}: invalid input returned isError=false")
    messages = [block.text for block in result.content
                if getattr(block, "type", None) == "text"]
    require(any(message.strip() for message in messages),
            f"{case}: error result has no actionable text")
    return {"isError": True, "messages": messages}


def validate_success_result(result: Any, server: str, output_dir: Path,
                            expected_size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Check transport data and the real artifact files, not a textual claim."""
    from PIL import Image
    expected_size = expected_size or SERVER_SPECS[server]["size"]

    require(result.isError is not True, f"{server}: valid inference returned an error")
    payload = result.structuredContent
    require(isinstance(payload, dict), f"{server}: missing structuredContent")
    require(REQUIRED_RESULT_FIELDS.issubset(payload),
            f"{server}: missing result fields {sorted(REQUIRED_RESULT_FIELDS - payload.keys())}")
    require(payload["schema_version"] == "0.1", f"{server}: unsupported contract version")
    require(isinstance(payload["run_id"], str) and bool(payload["run_id"].strip()),
            f"{server}: empty run_id")
    require(isinstance(payload["summary"], str), f"{server}: summary must be text")
    require(isinstance(payload["diagnostics"], dict), f"{server}: diagnostics must be an object")
    require(isinstance(payload["warnings"], list), f"{server}: warnings must be a list")
    elapsed = payload["elapsed_seconds"]
    require(isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
            and math.isfinite(elapsed) and elapsed >= 0,
            f"{server}: invalid elapsed_seconds")
    require(isinstance(payload["provenance"], dict) and bool(payload["provenance"]),
            f"{server}: missing provenance")
    artifacts = payload["artifacts"]
    require(isinstance(artifacts, list) and bool(artifacts), f"{server}: no artifacts")
    inspected = []
    by_kind: dict[str, dict[str, Any]] = {}
    for artifact in artifacts:
        require(isinstance(artifact, dict), f"{server}: malformed artifact")
        require(isinstance(artifact.get("kind"), str), f"{server}: artifact kind missing")
        path = Path(artifact.get("path", ""))
        require(path.is_absolute(), f"{server}: artifact path must be absolute: {path}")
        path = path.resolve()
        require(path.is_relative_to(output_dir.resolve()),
                f"{server}: artifact escaped requested output_dir: {path}")
        require(path.is_file() and path.stat().st_size > 0,
                f"{server}: artifact does not exist or is empty: {path}")
        require(artifact["kind"] not in by_kind,
                f"{server}: duplicate artifact kind {artifact['kind']}")
        by_kind[artifact["kind"]] = artifact
        inspected.append({"kind": artifact["kind"], "path": str(path),
                          "sha256": sha256(path), "size_bytes": path.stat().st_size})
    require("mask_label" in by_kind, f"{server}: missing mask_label artifact")
    require("mask_viz" in by_kind, f"{server}: missing separate mask_viz artifact")
    label = by_kind["mask_label"]
    with Image.open(label["path"]) as mask:
        require(mask.size == expected_size, f"{server}: mask grid {mask.size}, expected {expected_size}")
        require(mask.mode in {"L", "I", "I;16"},
                f"{server}: mask must be single-channel integers, got {mask.mode}")
        values = sorted(set(mask.getdata()))
        require(set(values).issubset({0, 1}),
                f"{server}: binary label mask must contain only 0/1, got {values}")
        mask_info = {"mode": mask.mode, "size": list(mask.size), "values": values,
                     "foreground_pixels": sum(value == 1 for value in mask.getdata())}
    labels = label.get("labels", label.get("label_mapping", {}))
    require(isinstance(labels, dict) and {"0", "1"}.issubset(map(str, labels)),
            f"{server}: mask_label must describe its 0/1 labels")
    foreground = str(labels.get("1", labels.get(1, ""))).lower()
    expected_class = SERVER_SPECS[server]["foreground"]
    require(expected_class in foreground,
            f"{server}: class 1 must explicitly mean {expected_class}, got {foreground!r}")
    with Image.open(by_kind["mask_viz"]["path"]) as viz:
        require(viz.size == expected_size, f"{server}: visualization grid mismatch")
        require(viz.mode in {"RGB", "RGBA"}, f"{server}: visualization must be color")
    if SERVER_SPECS[server].get('semantic'):
        import numpy as np
        with Image.open(label['path']) as image:
            binary = np.asarray(image)
        arrays = {}
        for kind in ('semantic_before', 'semantic_after', 'transition_label'):
            require(kind in by_kind, f'{server}: missing {kind} artifact')
            with Image.open(by_kind[kind]['path']) as image:
                require(image.size == expected_size, f'{server}: {kind} grid mismatch')
                arrays[kind] = np.asarray(image)
        before, after, transition = arrays['semantic_before'], arrays['semantic_after'], arrays['transition_label']
        for kind in ('semantic_before', 'semantic_after'):
            require(set(np.unique(arrays[kind])).issubset(range(7)), f'{server}: invalid SECOND semantic ID')
            require(np.all(arrays[kind][binary == 0] == 0), f'{server}: semantic outputs must be gated by change')
        assigned = (binary == 1) & (before > 0) & (after > 0)
        expected_transition = before.astype(np.uint16) * 256 + after
        expected_transition[~assigned] = 0
        require(np.array_equal(expected_transition, transition), f'{server}: transition decoding mismatch')
        require(sum(item['pixels'] for item in payload['diagnostics']['transitions']) == int(assigned.sum()),
                f'{server}: transition count disagrees with artifacts')
        require(payload['diagnostics']['semantic_unassigned_changed_pixels'] == int(((binary == 1) & ~assigned).sum()),
                f'{server}: unassigned changed pixels must be reported')
    return {"result": payload, "artifacts_verified": inspected, "mask_verified": mask_info}


def resolve_uv(value: str | None) -> str:
    candidates = [value, str(PROJECT_ROOT / "work" / "mcp-tooling" / "bin" / "uv.exe"), str(PROJECT_ROOT / ".tools" / "uv" / "uv.exe"),
                  str(PROJECT_ROOT / ".tools" / "uv.exe")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    from_path = shutil.which("uv")
    if from_path:
        return str(Path(from_path).resolve())
    raise FileNotFoundError("uv executable not found; specify --uv with its absolute path")


def make_invalid_fixtures(directory: Path, input_size: tuple[int, int] = (256, 256)) -> dict[str, Path]:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    fixtures = {"valid": directory / "valid_rgb.png",
                "grayscale": directory / "invalid_grayscale.png",
                "wrong_size": directory / "invalid_size.png",
                "corrupt": directory / "invalid_bytes.png",
                "missing": directory / "missing_image.png"}
    Image.new("RGB", input_size, (40, 80, 120)).save(fixtures["valid"])
    Image.new("L", input_size, 80).save(fixtures["grayscale"])
    Image.new("RGB", (input_size[0] - 1, input_size[1]), (40, 80, 120)).save(fixtures["wrong_size"])
    fixtures["corrupt"].write_bytes(b"This is deliberately not an image.\n")
    return fixtures


async def validate_server(server: str, *, uv: str, output_dir: Path,
                          image_before: Path, image_after: Path, device: str = "auto",
                          skip_inference: bool = False, repeat: int = 1,
                          timeout_seconds: float = 600) -> dict[str, Any]:
    """Start one real child service and execute its protocol checks sequentially."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures = make_invalid_fixtures(output_dir / "fixtures", SERVER_SPECS[server]['size'])
    service_dir = PROJECT_ROOT / "mcp_services" / server
    require((service_dir / "server.py").is_file(), f"Service not found: {service_dir}")
    env = {key: os.environ[key] for key in
           ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "RS_WEIGHTS_ROOT", "RS_WEIGHT_PATH", "RS_NUM_THREADS", "RS_MCP_DEBUG_STACK_SECONDS")
           if key in os.environ}
    env.update({"RS_DEVICE": device, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.setdefault("UV_CACHE_DIR", str(PROJECT_ROOT / "work/uv-cache"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(PROJECT_ROOT / "work/uv-python"))
    args = ["--directory", str(service_dir), "run", "--frozen", "--no-sync", "python", "server.py"]
    params = StdioServerParameters(command=uv, args=args, cwd=str(PROJECT_ROOT), env=env)
    report: dict[str, Any] = {"server": server, "command": [uv, *args],
        "requested_device": device, "inference_requested": not skip_inference,
        "stderr_log": str(output_dir / "server_stderr.log"), "calls": [], "status": "running"}
    tool_name = SERVER_SPECS[server]["tool"]
    base = {"image_before": str(fixtures["valid"]), "image_after": str(fixtures["valid"]),
            "output_dir": str(output_dir / "invalid_call_outputs")}
    invalid_cases = [
        ("missing_before", {**base, "image_before": str(fixtures["missing"])}),
        ("missing_after", {**base, "image_after": str(fixtures["missing"])}),
        ("grayscale_before", {**base, "image_before": str(fixtures["grayscale"])}),
        ("grayscale_after", {**base, "image_after": str(fixtures["grayscale"])}),
        ("wrong_size", {**base, "image_before": str(fixtures["wrong_size"])}),
        ("corrupt_image", {**base, "image_after": str(fixtures["corrupt"])}),
        ("missing_required_argument", {"image_before": str(fixtures["valid"]),
                                       "output_dir": base["output_dir"]}),
    ]
    originals = {str(path): sha256(path) for path in (image_before, image_after)} if not skip_inference else {}
    start = time.perf_counter()
    try:
        with (output_dir / "server_stderr.log").open("w", encoding="utf-8") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=timeout_seconds)) as session:
                    initialized = await session.initialize()
                    report["initialize"] = json_value(initialized)
                    listed = await session.list_tools()
                    report["tool"] = validate_tool_listing(listed.tools, server)
                    resources = await session.list_resources()
                    profiles = []
                    for item in resources.resources:
                        resource_result = await session.read_resource(item.uri)
                        profile = json.loads(resource_result.contents[0].text)
                        if profile.get('tool_name') == tool_name:
                            profiles.append(profile)
                    require(len(profiles) == 1, f'{server}: expected a capability profile for {tool_name}')
                    report['capability_profile'] = profiles[0]
                    for case, arguments in invalid_cases:
                        called_at = time.perf_counter()
                        result = await session.call_tool(tool_name, arguments=arguments)
                        report["calls"].append({"case": case,
                            "wall_seconds": time.perf_counter() - called_at,
                            **validate_error_result(result, case)})
                    if not skip_inference:
                        run_ids: set[str] = set()
                        previous_paths: set[str] = set()
                        for index in range(repeat):
                            arguments = {"image_before": str(image_before.resolve()),
                                         "image_after": str(image_after.resolve()),
                                         "output_dir": str(output_dir / "inference")}
                            called_at = time.perf_counter()
                            result = await session.call_tool(tool_name, arguments=arguments)
                            checked = validate_success_result(result, server, Path(arguments["output_dir"]))
                            run_id = checked["result"]["run_id"]
                            paths = {item["path"] for item in checked["artifacts_verified"]}
                            require(run_id not in run_ids, f"{server}: repeated call reused run_id {run_id}")
                            require(not paths.intersection(previous_paths), f"{server}: repeated call overwrote artifacts")
                            run_ids.add(run_id)
                            previous_paths.update(paths)
                            report["calls"].append({"case": f"valid_inference_{index + 1}",
                                "wall_seconds": time.perf_counter() - called_at, **checked})
                    await session.send_ping()
        for path, original_hash in originals.items():
            require(sha256(Path(path)) == original_hash, f"Input image was modified: {path}")
        report["input_files_unchanged"] = bool(originals) if originals else "inference skipped"
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["wall_seconds"] = time.perf_counter() - start
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", choices=[*SERVER_SPECS, "all"], default="all")
    parser.add_argument("--uv", help="Absolute path to the uv executable, if it is not on PATH")
    parser.add_argument("--fixture-dir", type=Path, help="Folder containing native-size RGB A.png/B.png; defaults to each service's task-specific fixture directory")
    parser.add_argument("--image-before", type=Path)
    parser.add_argument("--image-after", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "work" / "mcp-validation")
    parser.add_argument("--report", type=Path, help="JSON report path; defaults to this validation run directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-inference", action="store_true", help="List tools and test invalid inputs only; no model needed")
    parser.add_argument("--repeat", type=int, default=1, help="Valid calls per service; use 2 to check isolated run outputs")
    parser.add_argument("--timeout-seconds", type=float, default=600)
    options = parser.parse_args(argv)
    if options.repeat < 1 or options.timeout_seconds <= 0:
        parser.error("--repeat and --timeout-seconds must be positive")
    return options


async def run_validation(options: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    uv = resolve_uv(options.uv)
    run_dir = options.output_dir.resolve() / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                                            + "-" + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"started_at": datetime.now(timezone.utc).isoformat(),
        "client_python": sys.version, "mcp_sdk_version": version("mcp"),
        "scope": "stdio interface and inference artifact contract; not model accuracy or autonomous routing",
        "services": []}
    servers = list(SERVER_SPECS) if options.server == "all" else [options.server]
    # Deliberately sequential: both backends can reserve substantial GPU memory.
    for server in servers:
        fixture_id = SERVER_SPECS[server].get('fixture')
        default_dir = PROJECT_ROOT / 'RS-Dataset/mcp-smoke' / fixture_id if fixture_id else PROJECT_ROOT / 'Multi_change/demo_images'
        fixture_dir = options.fixture_dir or default_dir
        before = options.image_before or fixture_dir / 'A.png'
        after = options.image_after or fixture_dir / 'B.png'
        if not options.skip_inference:
            for path in (before, after):
                if not path.is_file():
                    raise FileNotFoundError(f'{server}: input fixture not found: {path}; supply --fixture-dir with native-size images')
        print(f"Validating {server} ({options.device})...", flush=True)
        result = await validate_server(server, uv=uv, output_dir=run_dir / server,
            image_before=before, image_after=after, device=options.device,
            skip_inference=options.skip_inference, repeat=options.repeat,
            timeout_seconds=options.timeout_seconds)
        report["services"].append(result)
        print(f"{server}: {result['status']}", flush=True)
    report["status"] = "passed" if all(item["status"] == "passed" for item in report["services"]) else "failed"
    report_path = (options.report or run_dir / "protocol_report.json").resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report, report_path


def main(argv: list[str] | None = None) -> int:
    try:
        report, path = asyncio.run(run_validation(parse_args(argv)))
    except (ImportError, FileNotFoundError, ContractError) as exc:
        print(f"Validation could not start: {exc}", file=sys.stderr)
        print("Run this script with either MCP service's locked uv environment.", file=sys.stderr)
        return 2
    print(f"Report: {path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
