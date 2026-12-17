"""Private, allowlisted stdio transport for local Scene C MCP services."""

import asyncio
from copy import deepcopy
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import re
from time import perf_counter

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .scene_detector import EXPERT_TOOLS


SERVICE_TOOLS = {
    **{name: frozenset({tool}) for name, tool in EXPERT_TOOLS.items()},
    "scene_review": frozenset({
        "rs_inspect_pair_grid", "rs_check_image_quality", "rs_check_image_alignment",
        "rs_correct_image_registration", "rs_prepare_pair_tiles", "rs_restore_change_mask",
        "rs_review_change_mask", "rs_summarize_change_statistics",
    }),
    "quality_registration": frozenset({
        "quality_inspect", "alignment_inspect_with_local_motion", "alignment_verify_rigid",
    }),
    "change_review": frozenset({"review_candidates"}),
    "tinycd": frozenset({"rs_tinycd_detect_buildings", "rs_tinycd_detect_tiles"}),
    "tinycd_whu": frozenset({"rs_tinycd_whu_detect_buildings"}),
    "schanger": frozenset({"schanger_detect_building_change"}),
    "fotbcd_hybridsiam": frozenset({"fotbcd_detect_building_change"}),
}
_OUTPUT_ENV = {"schanger": "SCHANGER_OUTPUT", "fotbcd_hybridsiam": "FOTBCD_OUTPUT"}
_OUTPUT_ENV.update(dict.fromkeys(EXPERT_TOOLS, "SCENE_EXPERT_OUTPUT"))
_DEPLOYMENT_ENV = frozenset({
    "SCENE_EXPERT_WEIGHTS",
    "PYTHONPATH", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED",
    "RS_DEVICE", "RS_NUM_THREADS", "RS_WEIGHT_PATH", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SCHANGER_HOME", "FOTBCD_SOURCE",
    "FOTBCD_WEIGHTS",
})


def _write_record(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def verify_service_pins(config):
    """Verify optional deployment pins for the exact executable and entry script."""
    if "entry_sha256" in config:
        args = config.get("args")
        if not isinstance(args, list) or not args or not isinstance(args[-1], str) or Path(args[-1]).suffix.lower() != ".py":
            raise ValueError("Pinned MCP service entry must be the final Python script argument")
    for pin, value in (("command_sha256", config.get("command")),
                       ("entry_sha256", config["args"][-1] if "entry_sha256" in config else None)):
        if pin not in config:
            continue
        expected = config[pin]
        path = Path(value) if isinstance(value, str) else None
        if path is None or not path.is_absolute() or path.drive.startswith("\\\\"):
            raise ValueError(f"{pin} requires an absolute local file path")
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"{pin} must be a lowercase SHA-256 digest")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{pin} does not match its deployment approval")


class SceneTransport:
    """Use one SDK owner task per service and serialize application calls.

    The deadline covers async process startup, initialization, and the tool
    response. SDK cleanup and synchronous OS operations can extend wall time.
    """

    def __init__(self, services, *, work: Path, timeout=180):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("MCP timeout must be positive and finite")
        self._services = deepcopy(services)
        self._work = work.resolve(strict=True)
        self._timeout = timeout
        self._workers = {}
        self._lock = asyncio.Lock()
        self._active = False
        self._sequence = 0
        self._generation = 0

    async def __aenter__(self):
        if not self._work.is_dir() or any(self._work.iterdir()):
            raise ValueError("SceneTransport requires a fresh private run directory")
        self._calls = self._work / "mcp-calls"
        self._processes = self._work / "mcp-services"
        self._calls.mkdir()
        self._processes.mkdir()
        self._active = True
        return self.invoke

    async def __aexit__(self, *exc):
        self._active = False
        for queue, task in self._workers.values():
            if not task.done():
                queue.put_nowait(None)
        await asyncio.gather(*(task for _, task in self._workers.values()))

    def _authorized(self, service, tool):
        allowed = SERVICE_TOOLS.get(service, frozenset())
        if tool not in allowed or service not in self._services:
            return False
        configured = self._services[service].get("tools")
        if configured is None:
            return True
        if not isinstance(configured, list) or any(
                not isinstance(name, str) or name not in allowed for name in configured):
            raise ValueError("Invalid Scene C tools allowlist")
        return tool in configured

    def _arguments(self, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Expected a JSON object for MCP arguments")
        arguments = json.loads(json.dumps(arguments, allow_nan=False))
        for key in ("output_dir", "output_path", "out"):
            if key not in arguments:
                continue
            value = arguments[key]
            roots = (self._work / "job", self._work / "artifacts")
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError("Expected an absolute local MCP output path")
            path = Path(value).resolve()
            if not any(path.is_relative_to(root) for root in roots):
                raise ValueError("MCP output must remain inside this run")
            arguments[key] = str(path)
        return arguments

    def _parameters(self, service):
        config = self._services[service]
        verify_service_pins(config)
        if not Path(config["command"]).is_absolute():
            raise ValueError("Scene C service command must be absolute")
        if config.get("cwd") is not None and not Path(config["cwd"]).is_absolute():
            raise ValueError("Scene C service cwd must be absolute")
        env = {name: value for name, value in config.get("env", {}).items()
               if name in _DEPLOYMENT_ENV}
        temp = self._work / "artifacts" / ".tmp"
        temp.mkdir(exist_ok=True, parents=True)
        env.update({"TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp)})
        if service in _OUTPUT_ENV:
            output = self._work / "artifacts" / service
            output.mkdir(exist_ok=True)
            env[_OUTPUT_ENV[service]] = str(output)
        return StdioServerParameters(command=config["command"], args=config.get("args", []),
                                     cwd=config.get("cwd"), env=env)

    async def _serve(self, service, queue, generation):
        started = perf_counter()
        record = {"service": service, "startup_ms": None, "status": "technical_failure"}
        job = await queue.get()
        try:
            # The same task must enter and exit the SDK's AnyIO cancel scopes.
            with open(os.devnull, "w", encoding="utf-8") as stderr:
                async with stdio_client(self._parameters(service), errlog=stderr) as streams:
                    async with ClientSession(*streams) as session:
                        await session.initialize()
                        record["startup_ms"] = round((perf_counter() - started) * 1000, 2)
                        while job is not None:
                            tool, arguments, future = job
                            if not future.done():
                                result = await session.call_tool(tool, arguments)
                                if not future.done():
                                    future.set_result(result.model_dump(
                                        mode="json", by_alias=True, exclude_none=True))
                            job = await queue.get()
            record["status"] = "closed"
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            raise
        except Exception as exc:
            error = exc
            while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
                error = error.exceptions[0]
            record["error_type"] = type(error).__name__
            if job is None:
                raise RuntimeError(f"{service}: MCP shutdown failed") from None
            future = job[2]
            if not future.done():
                future.set_exception(RuntimeError(f"{service}: MCP technical_failure"))
        finally:
            _write_record(self._processes / f"{generation:06d}-{service}.json", record)

    async def _retire(self, service, task):
        del self._workers[service]
        task.cancel()
        completion = asyncio.gather(task, return_exceptions=True)
        cancelled = False
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def invoke(self, service: str, tool: str, arguments: dict) -> dict:
        async with self._lock:
            if not self._active:
                raise RuntimeError("SceneTransport is outside its context")
            if not self._authorized(service, tool):
                raise PermissionError("Scene C MCP service/tool is not authorized")
            arguments = self._arguments(arguments)
            self._sequence += 1
            path = self._calls / f"{self._sequence:06d}.json"
            started = perf_counter()
            record = {"service": service, "tool": tool, "arguments": arguments, "result": None}
            try:
                worker = self._workers.get(service)
                if worker is None or worker[1].done():
                    queue = asyncio.Queue()
                    self._generation += 1
                    task = asyncio.create_task(self._serve(service, queue, self._generation))
                    worker = self._workers[service] = (queue, task)
                queue, task = worker
                future = asyncio.get_running_loop().create_future()
                queue.put_nowait((tool, arguments, future))
                try:
                    done, _ = await asyncio.wait(
                        {task, future}, timeout=self._timeout, return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        raise TimeoutError(f"{service}: MCP timeout")
                    if not future.done():
                        raise RuntimeError(f"{service}: MCP stopped before returning a result")
                    result = future.result()
                except (asyncio.CancelledError, TimeoutError):
                    if future.done() and not future.cancelled():
                        future.exception()
                    else:
                        future.cancel()
                    await self._retire(service, task)
                    raise
                finally:
                    if not future.done():
                        future.cancel()
                record["result"] = result
                record["status"] = "tool_error" if result.get("isError") else "ok"
                return result
            except TimeoutError:
                record["status"] = "timeout"
                raise
            except asyncio.CancelledError:
                record["status"] = "cancelled"
                raise
            except Exception:
                record["status"] = "technical_failure"
                raise
            finally:
                record["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
                _write_record(path, record)
