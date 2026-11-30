"""Compose the team Agent configuration with a Scene C registry export."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene_c_mcp.manage import read, write_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry_export", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    services = read(ROOT / "configs/agent/services.json")["services"]
    catalog = {entry["id"]: entry for entry in read(ROOT / "scene_c_mcp/catalog.json")}
    local = read(args.registry_export)["mcpServers"]
    for name, entry in local.items():
        key = "scene_tinycd" if name == "tinycd" else name
        if key in services:
            raise ValueError(f"Duplicate service: {key}")
        if name not in catalog or not entry.get("args"):
            services[key] = entry  # Extra services retain their registry-defined entry points.
            continue
        exported_script = Path(entry["args"][0])
        if not exported_script.as_posix().endswith("/" + catalog[name]["dir"] + "/server.py"):
            services[key] = entry
            continue
        server = ROOT / catalog[name]["dir"] / "server.py"
        if not server.is_file() or not Path(entry["command"]).is_file():
            raise FileNotFoundError(f"Missing server or local interpreter for {name}")
        services[key] = {**entry, "args": [str(server), *entry["args"][1:]]}
        env = services[key].get("env", {})
        for var, (dependency, kind) in catalog[name].get("env", {}).items():
            folder = ROOT / catalog[dependency]["dir"]
            if kind in ("module", "directory"):
                env[var] = str(folder.parent if kind == "module" else folder)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    write_config(args.destination, {"mcpServers": services})


if __name__ == "__main__":
    main()
