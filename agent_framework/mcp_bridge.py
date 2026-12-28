"""Synchronous Lagent bridge to real stdio MCP services.

Each async context opens and closes in the same task. Default calls are
cold-started. A native-grid batch can reuse a selector and one detector.
No generated Python, shell command, or LLM-provided service configuration runs.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, asynccontextmanager, contextmanager
from copy import deepcopy
from datetime import timedelta
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


def error_detail(exc: Exception) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(error_detail(child) for child in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


def load_services(config: Path, selection: str = "all") -> dict[str, dict]:
    data = json.loads(config.read_text(encoding="utf-8"))
    # Also accept a teammate's conventional local stdio MCP client config.
    available = data.get("mcpServers")
    if available is None and data.get("schema_version") == "0.1":
        available = data.get("services")
    if not isinstance(available, dict):
        raise ValueError("Unsupported Agent service configuration")
    names = list(available) if selection == "all" else list(dict.fromkeys(selection.split(",")))
    if not names or any(name not in available for name in names):
        raise ValueError("Unknown/empty service selection; use names in configs/agent/services.json")
    for name in names:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise ValueError("Invalid service directory name")
        if not isinstance(available[name], dict):
            raise ValueError("Each service configuration must be an object")
    return {name: available[name] for name in names}


def merge_services(configs: list[Path], selection: str = "all") -> dict[str, dict]:
    merged = {}
    for config in configs:
        entries = load_services(config)
        duplicates = set(merged) & set(entries)
        if duplicates:
            raise ValueError(f"Duplicate service names across configs: {sorted(duplicates)}")
        merged.update(entries)
    names = list(merged) if selection == "all" else list(dict.fromkeys(selection.split(",")))
    if not names or any(name not in merged for name in names):
        raise ValueError("Unknown/empty service selection across supplied configs")
    return {name: merged[name] for name in names}


def server_parameters(name: str, spec: dict, device: str) -> StdioServerParameters:
    def expand(value):
        return str(value).replace("${PROJECT_ROOT}", ROOT.as_posix())

    if "command" in spec:
        # A trusted local configuration, never arguments produced by the LLM.
        # No shell=True, downloads or package installation here.
        return StdioServerParameters(command=expand(spec["command"]),
            args=[expand(value) for value in spec.get("args", [])],
            cwd=expand(spec.get("cwd", ROOT)),
            env={key: expand(value) for key, value in spec.get("env", {}).items()})
    directory = ROOT / "mcp_services" / name
    runtime = spec.get("runtime_service", name)
    if not isinstance(runtime, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", runtime):
        raise ValueError("Invalid local MCP runtime service name")
    runtime_dir = ROOT / "mcp_services" / runtime
    python = runtime_dir / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if not python.is_file():
        raise FileNotFoundError(f"{name}: environment missing; run scripts/setup_mcp_services.ps1 -Service {name}")
    uv = ROOT / "work/mcp-tooling/bin" / ("uv.exe" if os.name == "nt" else "uv")
    if not uv.is_file():
        raise FileNotFoundError("Project uv executable missing; run scripts/setup_mcp_services.ps1")
    temp = ROOT / "work/mcp-temp"
    temp.mkdir(parents=True, exist_ok=True)
    env = {
        "UV_CACHE_DIR": str(ROOT / "work/uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(ROOT / "work/uv-python"),
        "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "RS_DEVICE": device, "RS_NUM_THREADS": "4",
        "TEMP": str(temp), "TMP": str(temp),
    }
    # Only server-side runtime/weight settings are inherited; never API keys.
    allowed = ("RS_WEIGHT_PATH", "RS_WEIGHTS_ROOT", "RS_MATLAB_BIN",
               "RS_IRG_GRAPHCUT_DIR", "RS_CLOUDCOMPARE_BIN")
    env.update({key: os.environ[key] for key in allowed if key in os.environ})
    for key, value in spec.get("env", {}).items():
        if key not in allowed:
            raise ValueError(f"Unsupported server environment override: {key}")
        if key not in os.environ:
            env[key] = str(value).replace("${PROJECT_ROOT}", ROOT.as_posix())
    return StdioServerParameters(command=str(uv), args=["--directory", str(runtime_dir),
        "run", "--frozen", "--no-sync", "python", str(directory / "server.py")], env=env, cwd=ROOT)


class MCPBridge:
    def __init__(self, services: dict[str, dict], run_dir: Path, *, device: str = "auto",
                 startup_timeout: float = 180, tool_timeout: float = 600, quiet: bool = False):
        if startup_timeout <= 0 or tool_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.services, self.run_dir, self.device = services, run_dir.resolve(), device
        self.startup_timeout, self.tool_timeout = startup_timeout, tool_timeout
        self.quiet = quiet
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tools: dict[str, dict[str, Any]] = {}
        self.discovery_errors: dict[str, str] = {}
        self.invocations: list[dict] = []
        self._batch_call = None

    def _params(self, name):
        return server_parameters(name, self.services[name], self.device)

    async def _discover_one(self, name: str) -> list[dict]:
        with (self.run_dir / f"{name}.stderr.log").open("a", encoding="utf-8") as log:
            async with stdio_client(self._params(name), errlog=log) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=self.startup_timeout)) as session:
                    await session.initialize()
                    tools, cursor = [], None
                    while True:
                        page = await session.list_tools(cursor=cursor)
                        tools.extend(page.tools)
                        cursor = page.nextCursor
                        if not cursor:
                            break
                    resources, cursor = [], None
                    while True:
                        page = await session.list_resources(cursor=cursor)
                        resources.extend(page.resources)
                        cursor = page.nextCursor
                        if not cursor:
                            break
                    capabilities = []
                    for resource in resources:
                        if str(resource.uri).startswith("rs://capabilities/"):
                            content = await session.read_resource(resource.uri)
                            for block in content.contents:
                                if hasattr(block, "text"):
                                    capabilities.append(json.loads(block.text))
                    return [{"server": name, "name": tool.name,
                             "description": tool.description or "",
                             "input_schema": tool.inputSchema,
                             "output_schema": tool.outputSchema,
                             "capabilities": ([profile for profile in capabilities
                                 if profile.get('tool_name') == tool.name
                                 or tool.name in profile.get('tool_names', [])] or capabilities),
                             "result_contract": self.services[name].get("result_contract",
                                 "generic" if "command" in self.services[name] else "rs_inference")}
                            for tool in tools]

    def discover(self) -> dict[str, dict]:
        self.tools, self.discovery_errors = {}, {}
        for name in self.services:
            if not self.quiet:
                print(f"[MCP] 发现工具：{name}", flush=True)
            try:
                entries = asyncio.run(self._discover_one(name))
                pending = {}
                for entry in entries:
                    if entry["name"] in self.tools or entry["name"] in pending:
                        raise ValueError(f"Duplicate MCP tool name: {entry['name']}")
                    Draft202012Validator.check_schema(entry["input_schema"])
                    pending[entry["name"]] = entry
                expected = self.services[name].get("expected_tools")
                if expected is not None and len(pending) != expected:
                    raise ValueError(f"{name}: discovered {len(pending)} tools, expected {expected}")
                self.tools.update(pending)
            except Exception as exc:
                self.discovery_errors[name] = error_detail(exc)
        (self.run_dir / "catalog.json").write_text(json.dumps({"tools": self.tools,
            "discovery_errors": self.discovery_errors}, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.tools

    @asynccontextmanager
    async def _connected(self, server):
        with (self.run_dir / f"{server}.stderr.log").open("a", encoding="utf-8") as log:
            async with stdio_client(self._params(server), errlog=log) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=self.tool_timeout)) as session:
                    await session.initialize()
                    yield session

    async def _call(self, server: str, tool: str, arguments: dict):
        async with self._connected(server) as session:
            return await session.call_tool(tool, arguments=arguments,
                                           read_timeout_seconds=timedelta(seconds=self.tool_timeout))

    @contextmanager
    def serial_windows(self):
        """One request only. Keep one selector and at most one detector resident, with SDK task ownership."""
        from anyio.from_thread import start_blocking_portal

        if self._batch_call is not None:
            raise RuntimeError("Nested MCP window batch")
        with start_blocking_portal() as portal, ExitStack() as selector, ExitStack() as detector:
            sessions = {}

            def call(server, tool, arguments):
                if server not in sessions:
                    stack = selector if server == "domain_review" else detector
                    if stack is detector:
                        detector.close()
                        for previous in set(sessions) - {"domain_review"}:
                            del sessions[previous]
                    context = portal.wrap_async_context_manager(self._connected(server))
                    sessions[server] = stack.enter_context(context)
                return portal.call(partial(sessions[server].call_tool, tool, arguments=arguments,
                                           read_timeout_seconds=timedelta(seconds=self.tool_timeout)))

            self._batch_call = call
            try:
                yield
            finally:
                self._batch_call = None

    def invoke(self, tool: str, arguments: dict) -> dict:
        started = time.monotonic()
        record = {"tool": tool, "arguments": deepcopy(arguments)}
        try:
            entry = self.tools[tool]
            if self._batch_call is not None:
                result = self._batch_call(entry["server"], tool, arguments)
            else:
                result = asyncio.run(self._call(entry["server"], tool, arguments))
            payload = result.structuredContent
            text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")
            if result.isError:
                raise RuntimeError(text or "MCP service returned isError=true")
            strict = entry.get("result_contract", "rs_inference") == "rs_inference"
            if strict and not isinstance(payload, dict):
                raise ValueError("MCP success response is missing structuredContent")
            if entry.get("output_schema"):
                Draft202012Validator(entry["output_schema"]).validate(payload)
            artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
            if strict and (not isinstance(artifacts, list) or not artifacts):
                raise ValueError("No artifact evidence in successful MCP response")
            inspected = []
            for artifact in (artifacts if strict else []):
                path = Path(artifact.get("path", ""))
                if not path.is_absolute() or not path.resolve().is_relative_to(Path(arguments["output_dir"]).resolve()):
                    raise ValueError("Artifact path outside this run's output directory")
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Artifact missing/empty: {path}")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                inspected.append({"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size})
            record.update(ok=True, result=payload if payload is not None else {"text": text},
                          verified_artifacts=inspected)
        except Exception as exc:
            record.update(ok=False, error=error_detail(exc))
        record["elapsed_seconds"] = time.monotonic() - started
        self.invocations.append(record)
        (self.run_dir / "invocations.json").write_text(json.dumps(self.invocations,
            ensure_ascii=False, indent=2), encoding="utf-8")
        return record
