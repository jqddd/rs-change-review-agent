"""Export service locks for CPython 3.11 on Apple silicon without editing the source checkout."""
import argparse
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess

HERE = Path(__file__).resolve().parent

# PyPI release digests for cp311 macosx_11_0_arm64 wheels. Only the hardware
# build changes. Do not carry CUDA / x86 hashes over to the native wheels.
NATIVE = {
    "torch==2.1.2+cu121": "e2d83f07b4aac983453ea5bf8f9aa9dacf2278a8d31247f5d9037f37befc60e4",
    "torchvision==0.16.2+cu121": "bef30d03e1d1c629761f4dca51d3b7d8a0dc0acce6f4068ab2a1634e8e7b64e0",
    "torch==2.6.0+cpu": "94fc63b3b4bedd327af588696559f68c264440e2503cc9e6954019473d74ae21",
    "torchvision==0.21.0+cpu": "110d115333524d60e9e474d53c7d20f096dbd8a080232f88dddb90566f90064c",
}


def native_locks(export):
    """Preserve all markers and all unrelated package hashes from uv export."""
    lines = []
    for line in re.sub(r"\\\r?\n[ \t]*", "", export).splitlines():
        if re.match(r"^torch(?:vision)?==", line):
            requirement, _, _ = line.partition(" --hash=")
            pin = requirement.partition(";")[0].strip()
            digest = NATIVE.get(pin)
            if not digest:
                raise ValueError(f"No reviewed Mac wheel for {pin}")
            line = requirement.replace(pin, pin.split("+")[0], 1) + f" --hash=sha256:{digest}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def export_locks(source, out, uv="uv"):
    settings = json.loads((HERE / "settings.example.json").read_bytes())
    services = {name: PureWindowsPath(p).parts[-3] for name, p in settings["python_by_service"].items()}
    out.mkdir(parents=True, exist_ok=False)
    for name in sorted(set(services.values()) - {"host"}):
        project = source / "mcp_services" / name
        if not (project / "uv.lock").is_file():
            raise FileNotFoundError(project / "uv.lock")
        raw = subprocess.check_output([
            uv, "export", "--frozen", "--offline", "--project", str(project),
            "--no-emit-project", "--no-header", "--no-annotate",
        ], text=True, cwd=project)
        (out / f"{name}.txt").write_text(native_locks(raw), encoding="utf-8")
    (out / "interpreters.json").write_text(json.dumps(services, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the source checkout")
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    export_locks(args.source.resolve(strict=True), args.out.resolve(), args.uv)
