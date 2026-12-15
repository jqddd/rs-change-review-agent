import asyncio
from contextlib import asynccontextmanager, redirect_stderr
from datetime import timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_services.scene_router import server
from mcp_services.scene_c import server as original_server


def intent(task_id, route, *, status="resolved"):
    return SimpleNamespace(task_id=task_id, route=route, status=status, reason="test_intent")


def replace_intent(result):
    resolve = Mock(return_value=result)
    return patch.dict(sys.modules, {"agent_framework.scene_intent":
                                   SimpleNamespace(resolve_scene_intent=resolve)}), resolve


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_building_lifecycle_and_concurrent_route_gate(self):
        owners = []
        waiting = asyncio.Event()
        release = asyncio.Event()
        session = SimpleNamespace(act=AsyncMock(return_value={
            "outcome": "incomplete", "reason": "inputs_inspected", "private_path": "must stay private",
        }))

        @asynccontextmanager
        async def open_job(*args):
            self.assertEqual(args, (Path("job.json"), "digest"))
            owners.append(asyncio.current_task())
            waiting.set()
            await release.wait()
            yield session
            owners.append(asyncio.current_task())

        router = server.Router("approved question", "question-digest", job=(Path("job.json"), "digest"))
        self.addAsyncCleanup(router.close)
        before = await router.call("detect", {"backend": "tinycd"})
        self.assertEqual(before.structuredContent["reason"], "route_required")
        override, resolve = replace_intent(intent("T01", "scene_c"))
        with override, patch.object(server, "open_job", open_job), patch.object(
            router, "_bound_job_sha256", return_value="digest",
        ), patch.object(server, "_load_job", return_value={"request": {"intent": "strict"}}):
            routing = asyncio.create_task(router.call("route", {"task_id": "T01"}))
            await asyncio.wait_for(waiting.wait(), timeout=2)
            try:
                concurrent = await router.call("inspect", {})
                self.assertEqual(concurrent.structuredContent["reason"], "request_in_progress")
            finally:
                release.set()
            self.assertEqual((await routing).structuredContent["status"], "routed")
        resolve.assert_called_once_with("approved question", proposed_task_id="T01")
        denied = await router.call("run_legacy", {})
        self.assertEqual(denied.structuredContent["reason"], "cross_route_action")
        result = await router.call("inspect", {})
        self.assertEqual(result.structuredContent, {"outcome": "incomplete", "reason": "inputs_inspected"})
        session.act.assert_awaited_once_with("inspect")
        await router.close()
        self.assertEqual(len(owners), 2)
        self.assertIs(*owners)

    async def test_nonbuilding_calls_only_bound_legacy_once(self):
        router = server.Router("approved roads", "question-digest", job=(Path("job.json"), "job-sha"),
                               legacy=(Path("legacy.json"), "legacy-sha"))
        override, _ = replace_intent(intent("T02", "legacy"))
        existing = Mock(return_value={"status": "succeeded"})
        with override, patch.object(server, "open_job") as scene, patch.dict(sys.modules, {
            "agent_framework.scene_legacy": SimpleNamespace(run_legacy=existing),
        }):
            route = await router.call("route", {"task_id": "T02"})
            building = await router.call("geometry", {})
            for arguments in ({"path": "arbitrary"}, {"operation": "automatic"}, {"operation": None},
                              {"requirement": "dnbr"}, {"requirement": None}, {"task_id": "T18"},
                              {"priority": "unsupported"}, {"priority": ["balanced"]}):
                with self.subTest(arguments=arguments):
                    invalid = await router.call("run_legacy", arguments)
                    self.assertTrue(invalid.isError)
                    self.assertEqual(invalid.structuredContent["reason"], "invalid_action_parameters")
            existing.assert_not_called()
            legacy = await router.call("run_legacy", {})
            again = await router.call("run_legacy", {})
            reroute = await router.call("route", {"task_id": "T01"})
        self.assertEqual(route.structuredContent["route"], "legacy")
        self.assertEqual(building.structuredContent["reason"], "cross_route_action")
        self.assertEqual(legacy.structuredContent, {"status": "succeeded"})
        self.assertEqual(again.structuredContent["reason"], "attempt_finished")
        self.assertEqual(reroute.structuredContent["reason"], "route_locked")
        existing.assert_called_once_with(Path("legacy.json"), "legacy-sha", "T02",
                                         None, None, "balanced", question_sha256="question-digest",
                                         cancel_event=router._legacy_cancel)
        scene.assert_not_called()

    async def test_ambiguity_and_available_tool_are_separate(self):
        cases = (
            ("unknown", intent(None, None, status="needs_clarification"), "needs_clarification"),
            ("T01", intent("T01", "scene_c"), "unavailable"),
            ("T02", intent("T02", "legacy"), "unavailable"),
        )
        for proposed, decision, status in cases:
            with self.subTest(proposed=proposed):
                router = server.Router("approved question", "question-digest")
                override, _ = replace_intent(decision)
                with override, patch.object(server, "open_job") as scene:
                    route = await router.call("route", {"task_id": proposed})
                    stopped = await router.call("inspect", {})
                self.assertEqual(route.structuredContent["status"], status)
                self.assertEqual(stopped.structuredContent["reason"], "attempt_finished")
                scene.assert_not_called()

    async def test_legacy_exception_does_not_leak_or_retry(self):
        router = server.Router("approved roads", "question-digest", legacy=(Path("private.json"), "digest"))
        override, _ = replace_intent(intent("T02", "legacy"))
        existing = Mock(side_effect=ValueError("private backend details"))
        with override, patch.dict(sys.modules, {"agent_framework.scene_legacy":
                                                SimpleNamespace(run_legacy=existing)}):
            await router.call("route", {"task_id": "T02"})
            result = await router.call("run_legacy", {})
            repeated = await router.call("run_legacy", {})
        self.assertEqual(dict(result.structuredContent), {"outcome": "technical_failure", "reason": "legacy_tool_error"})
        self.assertEqual(repeated.structuredContent["reason"], "attempt_finished")
        existing.assert_called_once()

    async def test_statistics_arguments_remain_owned_by_the_session(self):
        router = server.Router("approved buildings", "question-digest")
        router.selection = intent("T01", "scene_c")
        router.session = SimpleNamespace(act=AsyncMock(return_value={
            "outcome": "incomplete", "reason": "statistics_ready",
        }))
        for kwargs in ({}, {"questions": None}, {"questions": []},
                       {"questions": {"building": ["regions", "pixels"]}}):
            result = await router.call("statistics", kwargs)
            self.assertFalse(result.isError)
            router.session.act.assert_awaited_with("statistics", **kwargs)

    async def test_cancel_and_close_wait_for_inflight_legacy_call(self):
        for cancel_action in (True, False):
            with self.subTest(cancel_action=cancel_action):
                router = server.Router("approved roads", "question-digest", legacy=(Path("legacy.json"), "digest"))
                override, _ = replace_intent(intent("T02", "legacy"))
                first_call = Event()
                release = Event()
                calls = []

                def existing(*_, cancel_event, **__):
                    calls.append("inflight")
                    first_call.set()
                    if not release.wait(2):
                        raise TimeoutError("test release")
                    if not cancel_event.is_set():
                        calls.append("next")
                    return {"status": "failed"}

                with override, patch.dict(sys.modules, {"agent_framework.scene_legacy":
                                                        SimpleNamespace(run_legacy=existing)}):
                    await router.call("route", {"task_id": "T02"})
                    action = asyncio.create_task(router.call("run_legacy", {}))
                    try:
                        self.assertTrue(await asyncio.to_thread(first_call.wait, 2))
                        if cancel_action:
                            action.cancel()
                        close = asyncio.create_task(router.close())
                        self.assertTrue(await asyncio.to_thread(router._legacy_cancel.wait, 2))
                        self.assertFalse(close.done())
                        self.assertFalse(action.done())
                    finally:
                        release.set()
                    await close
                    if cancel_action:
                        with self.assertRaises(asyncio.CancelledError):
                            await action
                    else:
                        await action
                self.assertEqual(calls, ["inflight"])

    async def test_scene_start_failure_is_terminal(self):
        router = server.Router("approved buildings", "question-digest", job=(Path("job.json"), "digest"))
        self.addAsyncCleanup(router.close)
        override, _ = replace_intent(intent("T01", "scene_c"))
        with override, patch.object(server, "open_job", side_effect=ValueError("private invalid Job")), patch.object(
            router, "_bound_job_sha256", return_value="digest",
        ), patch.object(server, "_load_job", return_value={"request": {"intent": "strict"}}):
            route = await router.call("route", {"task_id": "T01"})
        self.assertEqual(route.structuredContent["reason"], "scene_c_start_failed")
        self.assertNotIn("private", route.content[0].text)
        self.assertEqual((await router.call("inspect", {})).structuredContent["reason"], "attempt_finished")

    async def test_scene_close_failure_is_not_swallowed(self):
        router = server.Router("approved buildings", "question-digest", job=(Path("job.json"), "digest"))
        override, _ = replace_intent(intent("T01", "scene_c"))

        @asynccontextmanager
        async def open_job(*_):
            yield object()
            raise ValueError("failed finalization")

        with override, patch.object(server, "open_job", open_job), patch.object(
            router, "_bound_job_sha256", return_value="digest",
        ), patch.object(server, "_load_job", return_value={"request": {"intent": "strict"}}):
            self.assertEqual((await router.call("route", {"task_id": "T01"})).structuredContent["status"], "routed")
        with self.assertRaisesRegex(ValueError, "failed finalization"):
            await router.close()

    async def test_strict_constraint_rejects_estimate_before_open_job(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.json"
            work = Path(tmp) / "run"
            data = json.dumps({"request": {"intent": "estimate_allowed"}, "registration": None,
                               "backends": {}, "services": {}, "work": str(work), "attempt": 1,
                               "assist_statistics": False}).encode()
            path.write_bytes(data)
            for question in ("请严格测量建筑变化", "检测建筑变化，禁止估计", "建筑变化只要精确结果",
                             "请检测建筑变化，只交付经过独立几何验证的结果", "建筑变化只要核验结果",
                             "Detect building changes. Deliver only independently verified geometry."):
                with self.subTest(question=question):
                    question_sha = sha256(question.encode()).hexdigest()
                    binding = sha256(f"{question_sha}:{sha256(data).hexdigest()}".encode()).hexdigest()
                    router = server.Router(question, question_sha, job=(path, binding))
                    result = await router.call("route", {"task_id": "T01"})
                    self.assertEqual(result.structuredContent["reason"], "strict_request_job_conflict")
                    self.assertEqual((await router.call("inspect", {})).structuredContent["reason"], "attempt_finished")
                    self.assertFalse(work.exists())

    async def test_job_binding_rejects_another_building_request_or_another_job(self):
        with TemporaryDirectory() as tmp, patch.object(server, "open_job") as open_job:
            path = Path(tmp) / "job.json"
            question = "检测建筑变化"
            question_sha = sha256(question.encode()).hexdigest()
            original = b'{"job":1}'
            binding = sha256(f"{question_sha}:{sha256(original).hexdigest()}".encode()).hexdigest()
            other_question = "请检测建筑变化"
            for active_question, data in ((other_question, original), (question, b'{"job":2}')):
                path.write_bytes(data)
                active_sha = sha256(active_question.encode()).hexdigest()
                router = server.Router(active_question, active_sha, job=(path, binding))
                result = await router.call("route", {"task_id": "T01"})
                self.assertEqual(result.structuredContent["reason"], "scene_c_job_binding_mismatch")
            open_job.assert_not_called()

    async def test_estimate_topic_checks_approved_job_before_opening(self):
        @asynccontextmanager
        async def opened(*_):
            yield object()

        cases = (
            ("Detect building changes. Do not provide any estimated results.", "estimate_allowed", False),
            ("Detect building changes. I decline estimates.", "estimate_allowed", False),
            ("请检测建筑变化。谢绝估计结果。", "estimate_allowed", False),
            ("Detect building changes. I accept estimates only if geometry is independently verified.",
             "estimate_allowed", False),
            ("Detect building changes. I accept estimates. But only if coverage is complete.", "estimate_allowed", False),
            ("Detect building changes. What would the estimate cover?", "estimate_allowed", False),
            ("Detect building changes. I accept estimates. I changed my mind.", "estimate_allowed", False),
            ("请检测建筑变化。我接受估计结果。后来我反悔了。", "estimate_allowed", False),
            ("Detect building changes. I accept estimates.", "estimate_allowed", True),
            ("请检测建筑变化。我接受估计结果。", "estimate_allowed", True),
            ("Detect building changes.", "estimate_allowed", True),
            ("Detect building changes. I accept estimates.", "strict", True),
        )
        for question, job_intent, permitted in cases:
            with self.subTest(question=question, job_intent=job_intent):
                router = server.Router(question, "question-digest", job=(Path("job.json"), "digest"))
                with patch.object(router, "_bound_job_sha256", return_value="digest"), patch.object(
                    server, "_load_job", return_value={"request": {"intent": job_intent}},
                ) as load_job, patch.object(server, "open_job", side_effect=opened) as open_job:
                    result = await router.call("route", {"task_id": "T01"})
                    self.assertEqual(result.structuredContent["status"], "routed" if permitted else "unavailable")
                    load_job.assert_called_once_with(Path("job.json"), "digest")
                    if permitted:
                        open_job.assert_called_once_with(Path("job.json"), "digest")
                    else:
                        self.assertIn(result.structuredContent["reason"],
                                      {"estimate_permission_conflict", "strict_request_job_conflict"})
                        open_job.assert_not_called()
                    await router.close()

    async def test_stdio_discovery_and_pre_route_rejection(self):
        with TemporaryDirectory() as tmp:
            question = Path(tmp) / "question.txt"
            question.write_text("请检测两期道路变化", encoding="utf-8")
            params = StdioServerParameters(command=sys.executable, args=[
                "-B", "-m", "mcp_services.scene_router.server", "--question-file", str(question),
                "--question-sha256", sha256(question.read_bytes()).hexdigest(),
            ])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as client:
                    await client.initialize()
                    listing = await client.list_tools()
                    denied = await client.call_tool("detect", {"backend": "tinycd"})
                    conflict = await client.call_tool("route", {"task_id": "T01"})
                    retry = await client.call_tool("route", {"task_id": "T02"})
        self.assertEqual({tool.name for tool in listing.tools},
                         {"route", "inspect", "geometry", "detect", "review", "statistics", "diagnose", "run_legacy"})
        route = next(tool for tool in listing.tools if tool.name == "route")
        self.assertIn("Do not drop any goal", route.description)
        self.assertEqual(set(route.inputSchema["properties"]["task_id"]["enum"]),
                         {"unknown", *(f"T{n:02d}" for n in range(1, 19))})
        self.assertTrue(denied.isError)
        self.assertEqual(denied.structuredContent["reason"], "route_required")
        self.assertEqual(conflict.structuredContent["status"], "needs_clarification")
        self.assertIsNone(conflict.structuredContent["route"])
        self.assertEqual(retry.structuredContent["reason"], "route_locked")
        legacy = next(tool for tool in listing.tools if tool.name == "run_legacy")
        self.assertIn("Only when route returns status routed for a non-T01 task", legacy.description)
        self.assertEqual(set(legacy.inputSchema["properties"]), {"priority"})
        legacy_validator = Draft202012Validator(legacy.inputSchema)
        self.assertTrue(legacy_validator.is_valid({}))
        for priority in ("balanced", "recall", "precision", "speed"):
            self.assertTrue(legacy_validator.is_valid({"priority": priority}))
        for arguments in ({"operation": "automatic"}, {"requirement": "dnbr"}, {"task_id": "T18"},
                          {"priority": "automatic"}):
            self.assertFalse(legacy_validator.is_valid(arguments), arguments)
        statistics = next(tool for tool in listing.tools if tool.name == "statistics")
        self.assertIn("Only when route returns status routed and task T01", statistics.description)
        validator = Draft202012Validator(statistics.inputSchema)
        for params in ({}, {"questions": None}, {"questions": {"building": ["pixels", "regions"]}},
                       {"questions": {"building": ["regions", "pixels"]}}):
            self.assertTrue(validator.is_valid(params), params)
        for questions in ([], {}, {"building": []}, {"building": ["pixels", "pixels"]},
                          {"building": ["pixels", "area"]}, {"building": ["pixels", "regions", "area"]},
                          {"building": ["pixels", "regions"], "road": []}):
            self.assertFalse(validator.is_valid({"questions": questions}), questions)


class StartupTests(unittest.TestCase):
    def test_old_flag_remains_only_on_the_original_entry(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
            server.main(["--question-file", "question", "--question-sha256", "0" * 64,
                         "--job", "job", "--sha256", "0" * 64])
        self.assertEqual(rejected.exception.code, 2)
        with patch.object(original_server, "_serve", new_callable=AsyncMock) as serve:
            self.assertEqual(original_server.main(["--job", "job", "--sha256", "0" * 64]), 0)
        serve.assert_awaited_once_with(Path("job"), "0" * 64)

    def test_bom_question_uses_the_approved_original_digest(self):
        with TemporaryDirectory() as tmp:
            question = Path(tmp) / "question.txt"
            original = b"\xef\xbb\xbfapproved"
            question.write_bytes(original)
            digest = sha256(original).hexdigest()
            with patch.object(server, "_serve", new_callable=AsyncMock) as serve:
                self.assertEqual(server.main(["--question-file", str(question), "--question-sha256", digest]), 0)
            serve.assert_awaited_once_with("approved", digest, None, None)

    def test_digest_mismatch_and_incomplete_legacy_binding_fail_before_serve(self):
        with TemporaryDirectory() as tmp:
            question = Path(tmp) / "question.txt"
            question.write_bytes(b"bound question")
            options = ["--question-file", str(question), "--question-sha256"]
            digest = sha256(question.read_bytes()).hexdigest()
            with patch.object(server, "_serve") as serve, redirect_stderr(io.StringIO()):
                self.assertEqual(server.main([*options, "0" * 64]), 1)
                self.assertEqual(server.main([*options, digest, "--legacy-config", str(question)]), 1)
            serve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
