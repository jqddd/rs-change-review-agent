"""Expose the approved non-building route on a single local stdio connection."""
import argparse
import asyncio
import hashlib
import json
import re
import shutil
from tempfile import mkdtemp
import os
from pathlib import Path
import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ToolAnnotations


def local(path):
    path = Path(path)
    if not path.is_absolute() or path.anchor.startswith(("//", "\\\\")) or ".." in path.parts:
        raise ValueError("Expected an absolute local path without traversal")
    resolved = path.resolve(strict=True)
    if resolved.anchor.startswith(("//", "\\\\")):
        raise ValueError("Remote paths are not supported")
    return resolved


def source_root():
    root = local(os.environ["SCENE_SOURCE_ROOT"])
    if not (root / "mcp_services/scene_router/server.py").is_file():
        raise ValueError("Check SCENE_SOURCE_ROOT")
    sys.path.insert(0, str(root))
    return root


def checked(path, digest):
    data = local(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Approved input digest mismatch")
    return data


def released_legacy_router(base):
    """Keep upstream routing and block retired profiles before legacy execution."""
    from agent_framework.scene_legacy import _config, _Refusal, _target
    from mcp_services.scene_c.server import _result

    class ReleasedRouter(base):
        async def _run_legacy(self, arguments):
            task = self.selection.task_id
            try:
                target = _target(_config(*self.legacy, self.question_sha256), task)
                if (target["requirement"] == "new_flood"
                        or (target.get("candidate_products") or {}).get("profile") == "new_flood"
                        or "sar_flood" in target["services"]):
                    return _result({"status": "unavailable", "task_id": task,
                                    "reason_code": "profile_not_released"}, error=True)
            except _Refusal as exc:
                return _result({"status": exc.status, "task_id": task, "reason_code": exc.code})
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                return _result({"status": "rejected", "task_id": task,
                                "reason_code": "invalid_deployment_configuration"})
            return await super()._run_legacy(arguments)

    return ReleasedRouter


def with_pixel_units(reply):
    from mcp_services.scene_c.server import _result

    record = reply.structuredContent or {}
    units = {key: "pixel" for key in ("valid_pixels", "candidate_pixels")
             if type(record.get(key)) is int}
    if not reply.isError and record.get("status") == "delivered" and units:
        return _result(dict(record, coordinate_frame="pixel", units=units))
    return reply


def publish(reply, work, project):
    """Export verified products only. Keep service arguments and private paths out of Web."""
    from mcp_services.scene_c.server import _result

    record = reply.structuredContent or {}
    if reply.isError or record.get("status") != "delivered":
        return reply
    dest = None
    try:
        run, = work.glob("legacy-*")
        trace = json.loads((run / "adaptive_result.json").read_text("utf-8"))
        if not trace["deliveries"] or trace["status"] != "completed" or len(trace["deliveries"]) != record["delivery_count"]:
            raise ValueError("Inconsistent delivery")
        outputs = project / "outputs"
        outputs.mkdir(exist_ok=True)
        if outputs.resolve() != outputs:
            raise ValueError("Invalid output directory")
        dest = Path(mkdtemp(prefix="scene-router-", dir=outputs))
        results = []
        for i, item in enumerate(trace["deliveries"]):
            folder = dest / str(i)
            folder.mkdir()
            files = {}
            for kind, name in item["artifacts"].items():
                path = local(name)
                if not path.is_relative_to(run / "artifacts"):
                    raise ValueError("Invalid artifact")
                if kind in {"run_record", "native_log"}:
                    continue  # Internal execution records may contain deployment paths.
                target = folder / path.name
                if target.exists() or path.suffix.lower() not in {
                    ".png", ".tif", ".tiff", ".geojson", ".csv", ".npz", ".npy", ".las",
                    ".laz", ".asc", ".ini", ".json",
                }:
                    raise ValueError("Unsupported or duplicate artifact")
                if kind == "monitor_state":
                    state = json.loads(path.read_text("utf-8"))
                    arrays = local(item["artifacts"]["monitor_arrays"])
                    checked(arrays, state["arrays_sha256"])
                    state["arrays_path"] = str(folder / arrays.name)
                    target.write_text(json.dumps(state, ensure_ascii=False), "utf-8")
                else:
                    shutil.copyfile(path, target)
                files[kind] = target.relative_to(project).as_posix()
            if not files:
                raise ValueError("Missing output")
            results.append(dict(tool=item["tool"], files=files, summary=item["summary"]))
        receipt = dict(record, results=results, report=(dest / "report.json").relative_to(project).as_posix())
        (dest / "report.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), "utf-8")
        return _result(receipt)
    except (OSError, ValueError, KeyError, TypeError):
        if dest is not None and dest.resolve().parent == project / "outputs":
            shutil.rmtree(dest)
        return _result({"status": "unavailable", "reason_code": "web_export_failed"})


def excluded_request(question):
    from agent_framework.scene_intent import _CLAUSE, _NEGATIVE_CLAUSE, _normalize

    text = " ".join(part for part in _CLAUSE.split(_normalize(question))
                    if not _NEGATIVE_CLAUSE.match(part))
    return bool(re.search(
        r"(?:(?<![a-z0-9_])(?:t13|irg[-_ ]?mcs)(?![a-z0-9_])"
        r"|异构.{0,8}(?:影像|变化|图像)|异源.{0,6}(?:影像|图像)变化|heterogeneous\s+(?:images?|change)"
        r"|(?:sar|雷达).{0,28}(?:光学|optical)|(?:光学|optical).{0,28}(?:sar|雷达))",
        text, re.IGNORECASE))


def release_tools(tools):
    """Limit discovery to released tasks while keeping the upstream schemas."""
    from agent_framework.vision_scene import TASKS

    for tool in tools:
        tool.annotations = ToolAnnotations(readOnlyHint=tool.name == "route",
                                           destructiveHint=tool.name != "route",
                                           openWorldHint=False)
    route = next(t for t in tools if t.name == "route")
    route.inputSchema["properties"]["task_id"]["enum"].remove("T13")
    route.description = route.description.replace(f"T13 {TASKS['T13']}, ", "")
    # The upstream catalog names only the default products. Describe all
    # supported spectral branches without revealing the proposed task.
    for task, detail in (
        ("T03", "含混合地物的多波段反射率光谱筛查"),
        ("T06", "含耕地的多波段反射率光谱筛查"),
        ("T15", "含独立的光谱向量变化分析"),
    ):
        title = f"{task} {TASKS[task]}"
        route.description = route.description.replace(title, f"{title}（{detail}）", 1)
    return tools


def create_server(router, export=None):
    from mcp_services.scene_c.server import _result
    from mcp_services.scene_router.server import _tools

    server = Server("scene-router")
    tools = {t.name: t for t in release_tools(_tools()) if t.name in ("route", "run_legacy")}
    tools["route"].description = "非建筑遥感变化检测任务核对。T01 请使用独立建筑服务。" + tools["route"].description
    blocked = excluded_request(router.question)
    tools["run_legacy"].description = "运行已批准的变化检测并在宿主私有目录写入产物，仅返回摘要。" + tools["run_legacy"].description

    @server.list_tools()
    async def list_tools():
        return list(tools.values())

    # Router.call validates both actions without echoing rejected user input.
    @server.call_tool(validate_input=False)
    async def call(name, arguments):
        if name not in tools:
            raise ValueError("Unsupported action")
        if blocked or (name == "route" and arguments.get("task_id") == "T13"):
            if name == "run_legacy":
                return _result({"status": "unavailable", "reason": "unsupported_task"}, error=True)
            return _result({"status": "unavailable", "reason": "unsupported_task",
                            "message": "当前版本暂不支持异构影像变化检测，请勿改用其他任务或模型。"})
        reply = await router.call(name, arguments)
        if name == "run_legacy":
            reply = with_pixel_units(reply)
            if export:
                return publish(reply, *export)
        return reply

    return server


async def serve(args):
    source_root()
    from mcp_services.scene_router.server import Router

    question = checked(args.question_file, args.question_sha256).decode("utf-8-sig")
    config = local(args.legacy_config)
    approved = checked(config, args.legacy_sha256)
    export = None
    if "SCENE_WEB_PROJECT" in os.environ:
        export = (local(json.loads(approved)["work_root"]), local(os.environ["SCENE_WEB_PROJECT"]))
    router = released_legacy_router(Router)(question, args.question_sha256, legacy=(config, args.legacy_sha256))
    server = create_server(router, export)
    try:
        async with stdio_server() as (receive, send):
            await server.run(receive, send, server.create_initialization_options())
    finally:
        await router.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("question-file", "question-sha256", "legacy-config", "legacy-sha256"):
        parser.add_argument("--" + field, required=True)
    asyncio.run(serve(parser.parse_args()))
