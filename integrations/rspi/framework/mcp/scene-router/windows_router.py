"""Load the upstream router's native dependencies before starting MCP stdio."""

from contextlib import redirect_stdout
from importlib import import_module
import os
from pathlib import Path
import sys


def main():
    if not (sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode):
        raise ValueError("Launch the scene router with python -I -B -X utf8")

    source = Path(os.environ.get("SCENE_SOURCE_ROOT", ""))
    if not source.is_absolute() or source.anchor.startswith(("//", "\\\\")) or ".." in source.parts:
        raise ValueError("SCENE_SOURCE_ROOT must be an absolute local source path")
    root = source.resolve(strict=True)
    if root.anchor.startswith(("//", "\\\\")) or root != Path.cwd().resolve():
        raise ValueError("SCENE_SOURCE_ROOT must match the local working directory")

    for filename in ("agent_framework/scene_spatial.py", "mcp_services/scene_router/server.py"):
        entry = (root / filename).resolve(strict=True)
        if not entry.is_file() or not entry.is_relative_to(root):
            raise ValueError(f"Invalid upstream scene router source: {filename}")

    sys.path.insert(0, str(root))
    with redirect_stdout(sys.stderr):
        for name in ("agent_framework.scene_spatial", "mcp_services.scene_c.server", "mcp_services.scene_router.server"):
            module = import_module(name)
            if Path(module.__file__).resolve() != root / (name.replace(".", "/") + ".py"):
                raise ValueError(f"Unexpected module source: {name}")
        import_module("mcp_services.scene_c.server")._preload_native_dependencies()
        router_main = import_module("mcp_services.scene_router.server").main

    # Pi unregisters asynchronously. Let the Web worker wait for actual process exit.
    if os.environ.get("SCENE_WEB_PROCESS") == "1":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from server import release_tools

        # Only adapt MCP discovery in this one-request process. Keep Router.call,
        # authorization and the complete structured receipt with the upstream server.
        router = import_module("mcp_services.scene_router.server")
        upstream_tools = router._tools
        router._tools = lambda: release_tools(upstream_tools())
        question = Path(sys.argv[sys.argv.index("--question-file") + 1]).resolve(strict=True)
        with question.with_name("router.pid").open("x", encoding="ascii") as handle:
            handle.write(str(os.getpid()))

    return router_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
