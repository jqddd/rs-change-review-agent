"""Run an approved upstream manifest service with external model files."""
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys


# Keep the upstream service, input validation, inference and digest checks intact.
MODULES = {
    "multidomain": ("floodvit", "worldfloods"),
    "prithvi_burn": ("prithvi_burn",),
    "dynamicworld_transition": (),
}


def refresh_profiles(profiles, source, root, modules):
    # The upstream MCP captures these flags at import, before ROOT is relocated.
    registry = json.loads((source / "configs/registry/models.json").read_bytes())
    for key in ("R052", "R056"):
        model = registry[key]
        profile = profiles[model["tool_id"]]
        checkpoint, = model["checkpoint_files"]
        profile["weights_present"] = (
            profile["algorithm"] in modules and (root / checkpoint["path"]).is_file()
        )


def main(source, weights, service, mode=None):
    modules = MODULES[service]
    if mode is not None:
        if (service, mode) != ("multidomain", "light"):
            raise ValueError("Unknown service profile")
        # IR-MAD and C2C do not require PyTorch or checkpoint relocation.
        modules = ()
    source = Path(source).resolve(strict=True)
    sys.path.insert(0, str(source))
    root = Path(weights).resolve(strict=True)
    with redirect_stdout(sys.stderr):
        server = import_module(f"mcp_services.{service}.server")
        if service == "multidomain":
            refresh_profiles(server.PROFILES, source, root, modules)
        if modules:
            server.ROOT = root
        for name in modules:
            import_module(f"algorithms.{name}.inference").ROOT = root
    server.mcp.run(transport="stdio")


if __name__ == "__main__":
    main(*sys.argv[1:])
