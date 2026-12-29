"""Build host-owned service and deployment JSON for the Scene C attachment bridge."""
import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ISOLATED = ["-I", "-B", "-X", "utf8"]


def run_multidomain(source, weights):
    from special import MODULES, refresh_profiles

    sys.path.insert(0, str(source))
    with redirect_stdout(sys.stderr):
        server = import_module("mcp_services.multidomain.server")
        modules = MODULES["multidomain"]
        refresh_profiles(server.PROFILES, source, weights, modules)
        for name in modules:
            import_module(f"algorithms.{name}.inference").ROOT = weights

        server.ROOT = weights
        # BiFA captures the checkpoint path when its tool is registered.
        for name in ("sysu", "dsifn", "clcd"):
            tool = f"rs_bifa_{name}_detect_changes"
            profile = server.PROFILES[tool]
            server.mcp.remove_tool(tool)
            server.register_bifa(name, profile["training_dataset"], profile["input_size"][0], profile["task"])
            # The registered capability resource retains the original dictionary.
            profile.update(server.PROFILES[tool])
    server.mcp.run(transport="stdio")


def build_services(source, weights, python, python_by_service, overlays):
    from bind import MODELS as RGB_MODELS, detectors, executable, service_paths
    from server import local
    from special import MODULES

    sys.path.insert(0, str(source))
    from mcp_services.cross_scene.profiles import MODELS as SPECIALIST_MODELS

    registry = json.loads((source / "configs/registry/models.json").read_bytes())
    ids = dict.fromkeys([key for group in RGB_MODELS.values() for key in group] + list(SPECIALIST_MODELS.values()))
    names = {registry[key]["service"] for key in ids}
    interpreters = service_paths((f"{name}={path}" for name, path in python_by_service.items()), names, executable)
    overlay_paths = service_paths((f"{name}={path}" for name, path in overlays.items()), names - MODULES.keys(), local)
    services, _ = detectors(source, weights, python, [key for key in ids if registry[key]["checkpoint_files"]],
                            python_by_service=interpreters, overlays=overlay_paths, partial=False)
    # Keep the same offline environment and interpreter selection for checkpoint-free tools.
    env = services["multidomain"]["env"]
    for name in sorted(names):
        entrypoint = source / "mcp_services" / name / "server.py"
        if not entrypoint.is_file():
            raise ValueError(f"Missing service entry point for {name}")
        if name not in services:
            args = [*ISOLATED, str(entrypoint)]
            if name in overlay_paths:
                args = ["-I", "-B", "-S", "-X", "utf8", str(overlay_paths[name]), name]
            services[name] = dict(command=str(interpreters.get(name, python)), args=args,
                                  env=env.copy(), cwd=str(source), result_contract="rs_inference")
        if name == "multidomain":
            services[name]["args"] = [*ISOLATED, str(HERE / "deployment.py"), "multidomain", str(source), str(weights)]
        elif name in MODULES:
            services[name]["args"] = [*ISOLATED, str(HERE / "special.py"), str(source), str(weights), name]
    return services


def write_deployment(settings, out, extra_services):
    from bind import executable
    from server import local

    source = local(settings["source"])
    weights = local(settings.get("checkpoint_root", os.environ.get("RSPI_MCP_WEIGHTS_DIR", HERE / "weights")))
    python = executable(settings["python"])
    detector = executable(settings.get("detector", python))
    work_root = local(settings["work_root"])
    if not all(path.is_dir() for path in (source, weights, work_root)):
        raise ValueError("Source, checkpoint, and work roots must be local directories")
    services = build_services(source, weights, detector, settings.get("python_by_service", {}),
                              settings.get("overlays", {}))
    from agent_framework.mcp_bridge import load_services
    from mcp_services.cross_scene.profiles import MODELS as SPECIALIST_MODELS
    from mcp_services.cross_scene.prepare import bundled_policies

    if "cloudcompare" in settings:
        services["m3c2"]["env"]["RS_CLOUDCOMPARE_BIN"] = str(executable(settings["cloudcompare"]))

    for path in extra_services:
        entries = load_services(local(path))
        if services.keys() & entries.keys():
            raise ValueError("Extra services must use distinct names")
        services.update(entries)
    policies = settings.get("policy_by_profile", {})
    if not isinstance(policies, dict) or policies.keys() - (SPECIALIST_MODELS.keys() - {"sar_triplet", "hls_burn"}):
        raise ValueError("Unknown policy profile")
    approved = settings.get("approved_bundled_policies", [])
    bundled = bundled_policies()
    if (not isinstance(approved, list) or not all(isinstance(k, str) and k in bundled for k in approved)
            or len(set(approved)) != len(approved) or set(approved) & policies.keys()):
        raise ValueError("Invalid or duplicate bundled policy approval")
    policies = {**policies, **{k: str(bundled[k]) for k in approved}}
    for profile, policy in policies.items():
        if isinstance(policy, dict):
            if profile not in {"spectral", "distance", "optical_water"}:
                raise ValueError(f"{profile} requires a policy file")
        elif not isinstance(policy, str):
            raise ValueError("Expected a policy file")
        else:
            path = local(policy)
            if (not path.is_file() or path.suffix.lower() != ".json" or path.stat().st_size > 2_000_000
                    or not isinstance(json.loads(path.read_bytes()), dict)):
                raise ValueError(f"{profile} requires a JSON policy object")

    config = out / "services.json"
    deployment = dict(python=str(python), selector_python=str(executable(settings.get("selector_python", python))),
                      work_root=str(work_root), config=str(config), checkpoint_root=str(weights),
                      policy_by_profile=policies)
    if "building_backends" in settings:
        from mcp_services.cross_scene.buildings import building_deployment

        approved = settings["building_backends"]
        with TemporaryDirectory(dir=out) as tmp:
            check = Path(tmp) / "services.json"
            check.write_text(json.dumps({"mcpServers": services}), encoding="utf-8")
            available = building_deployment(check, weights, approved)["backends"]
        if not available or set(available) != set(approved):
            raise ValueError("Check every approved building service, adapter and weight")
        for name, backend in available.items():
            path = services[name].get("env", {}).get("RS_WEIGHT_PATH")
            if path and local(path) != local(backend["checkpoint"]):
                raise ValueError(f"{name}: RS_WEIGHT_PATH does not match the registered checkpoint")
        deployment["building_backends"] = approved
        if "building_references" in settings:
            deployment["building_references"] = settings["building_references"]
    config.write_text(json.dumps({"mcpServers": services}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output = out / "deployment.json"
    output.write_text(json.dumps(deployment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extra-services", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        settings = json.loads(args.settings.read_bytes())
        print(write_deployment(settings, args.out.resolve(strict=True), args.extra_services))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))  # Isolated service launch omits the script directory.
    if len(sys.argv) == 4 and sys.argv[1] == "multidomain":
        run_multidomain(*(Path(path).resolve(strict=True) for path in sys.argv[2:]))
    else:
        main()
