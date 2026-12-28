"""Build an independent copy of the review experiment from a local d9ab8ef checkout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BASE = "d9ab8ef91db4103211f670337ad97b81b1ffb1c7"


def materialize(repo: Path, destination: Path) -> None:
    obj = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify", BASE + "^{commit}"],
                                  text=True).strip()
    if obj != BASE:
        raise ValueError("Expected the delivery commit")
    if destination.exists() or destination.is_symlink() or destination.is_relative_to(repo):
        raise ValueError("Choose a new directory outside the input checkout")
    if destination.is_relative_to(HERE.parents[2]):
        raise ValueError("Keep generated checkouts outside the experiment source tree")
    os.umask(0o077)
    destination.mkdir(parents=True, exist_ok=False)
    # Use only the named commit, never the live worktree, ignored files or credentials.
    with subprocess.Popen(["git", "-C", str(repo), "archive", BASE], stdout=subprocess.PIPE) as stream:
        subprocess.run(["tar", "-xf", "-", "-C", str(destination)], stdin=stream.stdout, check=True)
        if stream.wait():
            raise RuntimeError("Incomplete delivery archive")
    patch = HERE / "server_hooks.patch"
    for options in (["--check"], []):
        subprocess.run(["git", "apply", *options, str(patch)], cwd=destination, check=True)
    runtime = HERE / "runtime"
    for path in sorted(runtime.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in runtime")
        if not path.is_file() or path.suffix not in (".py", ".html") or path.name == "__init__.py":
            continue
        target = destination / path.relative_to(runtime)
        if target.exists() or target.is_symlink() or not target.resolve().is_relative_to(destination):
            raise ValueError("Unexpected path in overlay")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    print("Review source prepared. Optional evidence requires the separate, pinned support weights.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delivery", type=Path, required=True, help="local repository containing d9ab8ef")
    p.add_argument("--dest", type=Path, required=True, help="new, isolated directory")
    args = p.parse_args()
    materialize(args.delivery.resolve(strict=True), args.dest.expanduser().absolute())
