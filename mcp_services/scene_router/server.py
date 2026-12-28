"""Route one approved remote-sensing request over local MCP stdio."""

import argparse
import asyncio
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import sys
from threading import Event

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool

from agent_framework.scene_guidance import TASK_GUIDE
from agent_framework.scene_intent import requires_crop_probabilities
from agent_framework.scene_runtime import _load_job
from agent_framework.vision_scene import TASKS
from mcp_services.scene_c.server import (
    _DESCRIPTIONS, _PROPERTIES, _error, _preload_native_dependencies, _result, _visible,
    open_job,
)


_LEGACY_PRIORITIES = ("balanced", "recall", "precision", "speed")
_MISALIGNED = re.compile(
    r"(?:未经|尚未|还没|没有|未|没|无法|不能|未能)(?:做过|完成|确认|进行|经过)?(?:配准|对齐)|"
    r"(?:配准|对齐)(?:失败|不准|有误|未确认)|(?:存在|明显|严重)(?:错位|偏移)|"
    r"\b(?:unregistered|misaligned|unaligned|not (?:co[- ]?)?registered|not aligned)\b", re.I)
_DISCOVERY_PROPERTIES = _PROPERTIES | {"statistics": {"questions": {
    "type": ["object", "null"],
    "required": ["building"],
    "additionalProperties": False,
    "description": "Normally provide both building measures. Omit questions or pass null only if "
                   "statistics assistance has been configured for this job.",
    "properties": {"building": {
        "type": "array",
        "items": {"type": "string", "enum": ["pixels", "regions"]},
        "minItems": 2,
        "maxItems": 2,
        "uniqueItems": True,
        "description": "Include pixels and regions, in either order.",
    }},
}}}
_STRICT_REQUEST = re.compile(
    r"(?<!不要求)(?<!不需要)(?<!无需)严格|"
    r"(?:禁止|严禁|不允许|不准|不能|不得|不要|不接受|拒绝).{0,8}(?:估计|估算|推估|近似)|"
    r"(?:只要|只接受|仅接受|必须).{0,8}(?:精确|精准|准确|实测)|"
    r"(?:只|仅|唯有|必须).{0,16}(?:独立(?:几何)?(?:验证|核验)|(?:验证|核验)(?:过|后的|的)?(?:结果|几何))|"
    r"\b(?:only|must|require[ds]?)\b[^.!?;]{0,32}\bindependent(?:ly)?\b[^.!?;]{0,24}\bverif\w*|"
    r"\bindependent(?:ly)?\b[^.!?;]{0,24}\bverif\w*[^.!?;]{0,20}\bonly\b|"
    r"\b(?:strict(?:ly)?|exact(?:ly)?|no estimat\w*|(?:do not|don't|never) estimate)\b",
    re.IGNORECASE,
)
_ESTIMATE_TOPIC = re.compile(r"估计|估算|推估|近似|非严格|\b(?:estimat\w*|approximat\w*|non[- ]strict)\b", re.I)
_ESTIMATE_ACCEPTANCE = re.compile(
    r"(?:我)?(?:明确)?(?:同意|接受|允许)(?:提供|使用)?(?:估计|估算|近似)(?:结果)?|"
    r"可以(?:提供|使用)(?:估计|估算|近似)(?:结果)?|"
    r"(?:i )?(?:explicitly )?(?:accept|allow|authorize) (?:the |any )?(?:estimations?|estimates?|"
    r"estimated results|approximations?|approximate results)|"
    r"(?:estimates?|estimated results|approximate results) (?:are|is) (?:fine|acceptable|allowed)",
    re.I,
)
_WITHDRAWAL = re.compile(r"反悔|撤回|改变主意|\b(?:withdraw|take back|chang(?:e|ed) my mind)\b", re.I)
_QUALIFICATION = re.compile(r"^\s*(?:但|不过|前提|仅当|除非|\b(?:but|however|provided|only if|subject to|except)\b)", re.I)


def _estimate_topic_conflicts(question):
    if not _ESTIMATE_TOPIC.search(question):
        return False
    if _WITHDRAWAL.search(question):
        return True
    # Require unqualified assent in every clause that discusses estimates.
    clauses = re.split(r"[.!?;。！？；\n]+", question)
    return any(_QUALIFICATION.match(clause) or (
        _ESTIMATE_TOPIC.search(clause) and not _ESTIMATE_ACCEPTANCE.fullmatch(clause.strip())
    ) for clause in clauses)


def _tool(name, description, properties, required=()):
    return Tool(name=name, description=description, inputSchema={
        "type": "object", "properties": properties,
        "required": list(required), "additionalProperties": False,
    })


def _tools():
    catalog = ", ".join(f"{task_id} {title}" for task_id, title in TASKS.items() if task_id != "unknown")
    return [
        _tool("route", "First select the single supported task explicitly requested. Choose unknown if the request "
              "has multiple goals, has no clear task, or asks for an unsupported capability. Do not drop any goal. "
              "Continue only if status is routed. Stop if it is unavailable or needs_clarification. "
              "Never suggest another task as a substitute for an unavailable one. "
              f"Tasks: {catalog}. The selection is checked against the approved request."
              + TASK_GUIDE + "这里只提交 task_id。操作和产品要求由宿主核对，无法确定时选择 unknown。",
              {"task_id": {"type": "string", "enum": list(TASKS)}}, ("task_id",)),
        *[_tool(action, f"Only when route returns status routed and task T01. {description}",
                _DISCOVERY_PROPERTIES.get(action, {}),
                ("backend",) if action == "detect" else ())
          for action, description in _DESCRIPTIONS.items()],
        _tool("run_legacy", "Only when route returns status routed for a non-T01 task. Uses the operation and "
              "requirement approved for this request. If there is no priority preference, pass an empty object. "
              "Changing the operation or subtask requires a newly approved request. Its receipt ends the attempt.",
              {"priority": {"type": "string", "enum": list(_LEGACY_PRIORITIES),
                            "description": "Optional selection preference. Defaults to balanced."}}),
    ]


class Router:
    """One immutable task selection over a single stdio connection."""

    def __init__(self, question, question_sha256, *, job=None, legacy=None):
        self.question = question
        self.question_sha256 = question_sha256
        self.job = job
        self.legacy = legacy
        self.selection = None
        self.finished = False
        self.busy = False
        self.session = None
        self._scene_owner = None
        self._scene_close = asyncio.Event()
        self._legacy_task = None
        self._legacy_cancel = Event()
        self._closed = False

    async def _own_scene(self, job_sha256, ready):
        try:
            async with open_job(self.job[0], job_sha256) as session:
                self.session = session
                ready.set_result(True)
                await self._scene_close.wait()
        except Exception:
            if not ready.done():
                self.finished = True
                ready.set_result(False)
            else:
                raise

    async def close(self):
        self._closed = True
        self._legacy_cancel.set()
        if self._legacy_task is not None:
            await asyncio.shield(self._legacy_task)
        if self._scene_owner is not None:
            self._scene_close.set()
            await self._scene_owner

    async def _route(self, task_id):
        from agent_framework.scene_intent import resolve_scene_intent

        self.selection = resolve_scene_intent(self.question, proposed_task_id=task_id)
        selected = self.selection
        receipt = {"status": selected.status, "route": selected.route,
                   "task_id": selected.task_id, "reason": selected.reason}
        if selected.status == "needs_clarification":
            self.finished = True
            return _result(receipt)
        if selected.task_id == "T13":
            self.finished = True
            return _result({**receipt, "status": "unavailable", "reason": "task_not_released"})
        if selected.task_id not in ("T07", "T16") and _MISALIGNED.search(self.question):
            self.finished = True
            return _result({**receipt, "status": "needs_clarification", "reason": "alignment_confirmation_conflict"})
        if selected.route == "scene_c" and self.job is None:
            self.finished = True
            return _result({**receipt, "status": "unavailable", "reason": "scene_c_job_unavailable"})
        if selected.route == "legacy" and self.legacy is None:
            self.finished = True
            return _result({**receipt, "status": "unavailable", "reason": "legacy_configuration_unavailable"})
        if selected.task_id in {"T02", "T03", "T04", "T05", "T06"} and (
                _STRICT_REQUEST.search(self.question) or _estimate_topic_conflicts(self.question)):
            self.finished = True
            return _result({**receipt, "status": "unavailable", "reason": "estimate_permission_conflict"})
        if selected.route == "scene_c":
            try:
                job_sha256 = self._bound_job_sha256()
            except (OSError, ValueError):
                self.finished = True
                return _result({**receipt, "status": "unavailable", "reason": "scene_c_job_binding_mismatch"})
            try:
                job_intent = _load_job(self.job[0], job_sha256)["request"]["intent"]
                if job_intent not in ("strict", "estimate_allowed"):
                    raise ValueError("Invalid Job intent")
            except Exception:
                self.finished = True
                return _error("scene_c_start_failed")
            if job_intent == "estimate_allowed":
                conflict = "strict_request_job_conflict" if _STRICT_REQUEST.search(self.question) else (
                    "estimate_permission_conflict" if _estimate_topic_conflicts(self.question) else None
                )
                if conflict is not None:
                    self.finished = True
                    return _result({**receipt, "status": "unavailable", "reason": conflict})
            ready = asyncio.get_running_loop().create_future()
            self._scene_owner = asyncio.create_task(self._own_scene(job_sha256, ready))
            try:
                started = await asyncio.shield(ready)
            except asyncio.CancelledError:
                self.finished = True
                self._scene_close.set()
                raise
            if not started:
                return _error("scene_c_start_failed")
        return _result({**receipt, "status": "routed"})

    def _bound_job_sha256(self):
        path, approved_binding = self.job
        with path.open("rb") as stream:
            job_sha256 = file_digest(stream, "sha256").hexdigest()
        actual_binding = sha256(f"{self.question_sha256}:{job_sha256}".encode("ascii")).hexdigest()
        if actual_binding != approved_binding:
            raise ValueError("Job is not approved for this question")
        return job_sha256

    async def _legacy(self, arguments):
        self.finished = True
        self._legacy_task = asyncio.create_task(self._run_legacy(arguments))
        try:
            return await asyncio.shield(self._legacy_task)
        except asyncio.CancelledError:
            self._legacy_cancel.set()
            await asyncio.shield(self._legacy_task)
            raise

    async def _run_legacy(self, arguments):
        try:
            from agent_framework.scene_legacy import run_legacy

            requirement = None
            if self.selection.task_id == "T06" and requires_crop_probabilities(self.question):
                requirement = "crop_transition"
            reply = await asyncio.to_thread(
                run_legacy, *self.legacy, self.selection.task_id,
                None, requirement, arguments.get("priority", "balanced"),
                question_sha256=self.question_sha256, cancel_event=self._legacy_cancel,
            )
            if isinstance(reply, dict):
                return _result(reply)
        except Exception:
            pass
        return _error("legacy_tool_error")

    async def call(self, action, arguments):
        if self._closed:
            return _error("attempt_finished")
        if self.busy:
            return _error("request_in_progress")
        if action == "route":
            if self.selection is not None:
                return _error("route_locked")
            if (not isinstance(arguments, dict) or arguments.keys() != {"task_id"}
                    or not isinstance(arguments["task_id"], str) or arguments["task_id"] not in TASKS):
                return _error("invalid_action_parameters")
        elif action == "run_legacy" or action in _DESCRIPTIONS:
            if self.selection is None:
                return _error("route_required")
            if self.finished:
                return _error("attempt_finished")
            expected_route = "legacy" if action == "run_legacy" else "scene_c"
            if self.selection.route != expected_route:
                return _error("cross_route_action")
            allowed = {"priority"} if action == "run_legacy" else _PROPERTIES.get(action, {})
            if not isinstance(arguments, dict) or arguments.keys() - allowed:
                return _error("invalid_action_parameters")
            if action == "run_legacy" and arguments.get("priority", "balanced") not in _LEGACY_PRIORITIES:
                return _error("invalid_action_parameters")
        else:
            return _error("unknown_action")

        self.busy = True
        try:
            if action == "route":
                return await self._route(arguments["task_id"])
            if action == "run_legacy":
                return await self._legacy(arguments)
            return _result(_visible(await self.session.act(action, **arguments)))
        except Exception:
            return _error("legacy_tool_error" if action == "run_legacy" else "tool_error")
        finally:
            self.busy = False


def create_server(router):
    server = Server("scene_router")

    @server.list_tools()
    async def list_tools():
        return _tools()

    server.call_tool(validate_input=False)(router.call)
    return server


def _binding(path, digest):
    if path is None and digest is None:
        return None
    if (path is None or not path.is_absolute() or path.drive.startswith("\\\\")
            or digest is None or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("Provide an absolute local path and a lowercase SHA-256 together")
    return path, digest


async def _serve(question, question_sha256, job, legacy):
    if job is not None:
        from agent_framework.scene_intent import resolve_scene_intent

        # Native imports need to precede Windows stdio, but only T01 can use them.
        if resolve_scene_intent(question).route == "scene_c":
            _preload_native_dependencies()
    router = Router(question, question_sha256, job=job, legacy=legacy)
    server = create_server(router)
    try:
        async with stdio_server() as (receive, send):
            await server.run(receive, send, server.create_initialization_options())
    finally:
        await router.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--question-sha256", required=True)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--job-binding-sha256")
    parser.add_argument("--legacy-config", type=Path)
    parser.add_argument("--legacy-sha256")
    args = parser.parse_args(argv)
    os.environ.pop("DEEPSEEK_API_KEY", None)
    try:
        question_path, expected_sha256 = _binding(args.question_file, args.question_sha256)
        question_bytes = question_path.read_bytes()
        if sha256(question_bytes).hexdigest() != expected_sha256:
            raise ValueError("Question digest mismatch")
        question = question_bytes.decode("utf-8-sig")
        asyncio.run(_serve(question, expected_sha256, _binding(args.job, args.job_binding_sha256),
                          _binding(args.legacy_config, args.legacy_sha256)))
    except Exception:
        print("Scene router MCP stopped during startup or transport", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
