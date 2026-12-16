import io
import json
import os
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework import scene_runtime
from agent_framework import scene_transport


class _Transport:
    def __init__(self, services, *, work, timeout):
        if any(work.iterdir()):
            raise AssertionError("Runtime started transport with a populated directory")
        if services["tinycd"]["tools"] != ["rs_tinycd_detect_buildings"] or timeout != 180:
            raise AssertionError("Transport did not receive the locked tool configuration")
        if Path(services["tinycd"]["env"]["RS_WEIGHT_PATH"]).name != "weight.pth":
            raise AssertionError("TinyCD must start with the approved checkpoint path")

    async def __aenter__(self):
        async def invoke(*args):
            raise AssertionError("Test must not call real MCP")

        return invoke

    async def __aexit__(self, *exc):
        pass


class _Session:
    def __init__(self, invoke, *, request, registration, backends, work, attempt, assist_statistics):
        if not work.is_dir() or any(work.iterdir()):
            raise AssertionError("Expected an empty private session directory")
        self._result = {"outcome": "incomplete", "reason": "awaiting_inspect"}

    def result(self):
        return self._result.copy()

    async def act(self, action, **kwargs):
        if action == "statistics":
            self._result = {"outcome": "strict_full", "reason": "published", "valid_pixels": 65536}
        return self.result()

    async def run_fixed(self):
        await self.act("inspect")
        return await self.act("statistics")


class _CloseFailure(_Transport):
    async def __aexit__(self, *exc):
        raise RuntimeError("private shutdown detail")


class _PublishAfterReviewAndStatistics(_Session):
    async def act(self, action, **kwargs):
        actions = getattr(self, "actions", set())
        actions.add(action)
        self.actions = actions
        if {"review", "statistics"} <= actions:
            self._result = {"outcome": "strict_full", "reason": "delivered", "public_delivery": True,
                            "changed_pixels": 3, "valid_pixels": 65536, "region_count": 1}
        return self.result()

    async def run_fixed(self):
        await self.act("review")
        return await self.act("statistics")


class SceneRuntimeTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        request = {
            "id": "request-01", "target": [0, 0, 256, 256], "intent": "strict", "declared_source": "levir",
            "manifest_sha256": sha256(b"manifest").hexdigest(),
        }
        for role in ("before", "after"):
            source = self.root / f"{role}.png"
            content = role.encode()
            source.write_bytes(content)
            request[role] = str(source)
            request[f"{role}_sha256"] = sha256(content).hexdigest()
        weight = self.root / "weight.pth"
        weight.write_bytes(b"approved")
        self.job = {
            "request": request,
            "registration": {
                **{key: value for key, value in request.items() if key not in {"before", "after"}},
                "source": "levir", "same_parent": True, "temporal_pair": True, "source_conflict": False,
            },
            "backends": {"tinycd": {
                "domain": "levir", "checkpoint": str(weight),
                "checkpoint_sha256": sha256(b"approved").hexdigest(), "tool": "rs_tinycd_detect_buildings",
            }},
            "services": {"tinycd": {}},
            "work": str(self.root / "run-1"), "attempt": 1, "assist_statistics": False,
        }

    def _approve(self):
        job_path = self.root / f"job-{self.job['attempt']}.json"
        content = json.dumps(self.job).encode()
        job_path.write_bytes(content)
        return job_path, sha256(content).hexdigest()

    def _result(self):
        return json.loads((Path(self.job["work"]) / "result.json").read_text(encoding="utf-8"))

    def _service_pins(self):
        executable, script = self.root / "python.exe", self.root / "server.py"
        executable.write_bytes(b"approved binary")
        script.write_bytes(b"approved entry")
        self.job["services"]["tinycd"].update(
            command=str(executable), args=["-I", str(script)],
            command_sha256=sha256(executable.read_bytes()).hexdigest(),
            entry_sha256=sha256(script.read_bytes()).hexdigest(),
        )
        return executable, script

    async def test_fresh_attempts_and_each_action_persistence(self):
        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(scene_runtime, "SceneSession", _Session):
            job_path, digest = self._approve()
            async with scene_runtime.open_job(job_path, digest) as runtime:
                await runtime.act("inspect")
                first = self._result()
                self.assertEqual(first["runtime_actions"][0]["state"], "incomplete")
                await runtime.act("statistics")
                self.assertEqual(runtime.result()["termination_reason"], "published")
            self.assertEqual(self._result()["job_sha256"], digest)
            with self.assertRaises(FileExistsError):
                async with scene_runtime.open_job(job_path, digest):
                    self.fail("Existing attempts must not be reused")
            self.job.update(attempt=2, work=str(self.root / "run-2"))
            second = await scene_runtime._run_cli(*self._approve())
            self.assertEqual(second["attempt"], 2)
            self.assertEqual(second["outcome"], "strict_full")
            self.assertEqual([item["action"] for item in second["runtime_actions"]], ["inspect", "statistics"])

    async def test_job_bytes_checked_before_work_directory_is_trusted(self):
        job_path, digest = self._approve()
        job_path.write_bytes(job_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Job digest"):
            async with scene_runtime.open_job(job_path, digest):
                self.fail("Changed job must fail before transport setup")
        self.assertFalse(Path(self.job["work"]).exists())

    async def test_changed_input_checkpoint_and_registration_fail_before_transport(self):
        for asset in ("before", "checkpoint", "registration"):
            with self.subTest(asset=asset):
                self.job["work"] = str(self.root / f"run-{asset}")
                job_path, digest = self._approve()
                if asset == "registration":
                    self.job["registration"]["after_sha256"] = self.job["registration"]["before_sha256"]
                    job_path, digest = self._approve()
                else:
                    path = Path(self.job["request"][asset] if asset == "before" else
                                self.job["backends"]["tinycd"]["checkpoint"])
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    self.addCleanup(path.write_bytes, original)
                with patch.object(scene_runtime, "SceneTransport") as transport:
                    with self.assertRaises(ValueError):
                        async with scene_runtime.open_job(job_path, digest):
                            self.fail("Changed approved asset must fail before transport setup")
                    transport.assert_not_called()
                self.assertEqual(self._result()["outcome"], "technical_failure")
                self.assertEqual(self._result()["termination_reason"], "job_preflight_failed")
                if asset != "registration":
                    path.write_bytes(original)

    async def test_wrong_declaration_and_non_temporal_pair_remain_business_diagnoses(self):
        for reason, update in (
            ("source_conflict", {"source": "fotbcd", "source_conflict": True}),
            ("not_temporal_pair", {"source": "levir", "source_conflict": False, "temporal_pair": False}),
        ):
            with self.subTest(reason=reason):
                self.job["work"] = str(self.root / reason)
                self.job["registration"].update(update)
                with patch.object(scene_runtime, "SceneTransport", _Transport):
                    receipt = await scene_runtime._run_cli(*self._approve())
                self.assertEqual(receipt["outcome"], "diagnosis")
                self.assertEqual(receipt["termination_reason"], reason)
                self.assertEqual(receipt["tool_calls"], 0)
                self.assertRegex(receipt["guidance"], r"[\u4e00-\u9fff]")

    async def test_start_failure_is_recorded(self):
        class FailingTransport(_Transport):
            async def __aenter__(self):
                raise RuntimeError("test startup error")

        with patch.object(scene_runtime, "SceneTransport", FailingTransport):
            with self.assertRaisesRegex(RuntimeError, "test startup error"):
                async with scene_runtime.open_job(*self._approve()):
                    self.fail("Failed startup must not yield a session")
        self.assertEqual(self._result()["termination_reason"], "transport_start_failed")

    async def test_schanger_levir_plus_requires_a_different_tool(self):
        service = self.job["services"].pop("tinycd")
        service.pop("tools", None)
        self.job["services"]["schanger"] = service
        backend = self.job["backends"].pop("tinycd")
        backend.update(domain="levir-cd+", tool="schanger_detect_building_change")
        self.job["backends"]["schanger"] = backend
        with self.assertRaisesRegex(ValueError, "requires the s2looking domain"):
            async with scene_runtime.open_job(*self._approve()):
                self.fail("Wrong SChanger tool must not run")

    async def test_existing_backend_path_must_match_approved_checkpoint(self):
        other = self.root / "other.pth"
        other.write_bytes(b"approved")
        self.job["services"]["tinycd"]["env"] = {"RS_WEIGHT_PATH": str(other)}
        with self.assertRaisesRegex(ValueError, "different checkpoint path"):
            async with scene_runtime.open_job(*self._approve()):
                self.fail("TinyCD must not bind a different service path")
        self.assertEqual(self._result()["termination_reason"], "job_preflight_failed")

    async def test_service_command_and_entry_are_checked_before_transport(self):
        paths = self._service_pins()
        for path, pin in zip(paths, ("command_sha256", "entry_sha256")):
            with self.subTest(pin=pin):
                self.job["work"] = str(self.root / pin)
                job_path, digest = self._approve()
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with patch.object(scene_runtime, "SceneTransport") as transport:
                    with self.assertRaisesRegex(ValueError, pin):
                        async with scene_runtime.open_job(job_path, digest):
                            self.fail("Changed service file must fail before transport setup")
                    transport.assert_not_called()
                self.assertEqual(self._result()["outcome"], "technical_failure")
                path.write_bytes(original)

    async def test_entry_changed_after_preflight_cannot_start_service(self):
        _, script = self._service_pins()
        work = Path(self.job["work"])
        work.mkdir()
        scene_runtime._validate_job(self.job)
        with patch.object(scene_transport, "stdio_client") as start:
            async with scene_transport.SceneTransport(self.job["services"], work=work) as invoke:
                script.write_bytes(b"changed after preflight")
                with self.assertRaisesRegex(RuntimeError, "technical_failure"):
                    await invoke("tinycd", "rs_tinycd_detect_buildings", {})
            start.assert_not_called()

    async def test_early_host_close_retains_incomplete_outcome_and_last_action(self):
        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(scene_runtime, "SceneSession", _Session):
            async with scene_runtime.open_job(*self._approve()) as runtime:
                await runtime.act("inspect")
        receipt = self._result()
        self.assertEqual(receipt["outcome"], "incomplete")
        self.assertEqual(receipt["termination_reason"], "session_closed_before_terminal")
        self.assertEqual(receipt["runtime_actions"][-1]["action"], "inspect")

    async def test_close_error_preserves_publication_after_either_review_order(self):
        with patch.object(scene_runtime, "SceneTransport", _CloseFailure), patch.object(
                scene_runtime, "SceneSession", _PublishAfterReviewAndStatistics):
            fixed = await scene_runtime._run_cli(*self._approve())
            self.assertEqual(fixed["outcome"], "strict_full")
            self.assertEqual(fixed["runtime_error"]["reason"], "transport_close_failed")
            self.job["work"] = str(self.root / "reverse-order")
            with self.assertRaisesRegex(RuntimeError, "private shutdown detail"):
                async with scene_runtime.open_job(*self._approve()) as runtime:
                    await runtime.act("statistics")
                    self.assertFalse(runtime.result().get("public_delivery", False))
                    await runtime.act("review")
        published = self._result()
        self.assertIs(published["public_delivery"], True)
        self.assertEqual(published["outcome"], "strict_full")
        self.assertEqual(published["termination_reason"], "delivered")
        self.assertEqual(published["runtime_error"]["reason"], "transport_close_failed")

    async def test_close_error_before_publication_is_a_technical_failure(self):
        with patch.object(scene_runtime, "SceneTransport", _CloseFailure), patch.object(
                scene_runtime, "SceneSession", _PublishAfterReviewAndStatistics):
            with self.assertRaisesRegex(RuntimeError, "private shutdown detail"):
                async with scene_runtime.open_job(*self._approve()) as runtime:
                    await runtime.act("statistics")
        failed = self._result()
        self.assertEqual(failed["outcome"], "technical_failure")
        self.assertEqual(failed["termination_reason"], "transport_close_failed")
        self.assertFalse(failed.get("public_delivery", False))

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    async def test_transient_reader_lock_recovers_before_the_action(self):
        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(scene_runtime, "SceneSession", _Session):
            async with scene_runtime.open_job(*self._approve()) as runtime:
                work = Path(self.job["work"])
                with (work / "result.json").open("rb") as reader, patch.object(
                        scene_runtime, "sleep", side_effect=lambda delay: reader.close()) as backoff:
                    reply = await runtime.act("inspect")
                backoff.assert_called_once()
                self.assertEqual(reply["outcome"], "incomplete")
                self.assertEqual(runtime.result()["runtime_actions"][-1]["state"], "incomplete")
                self.assertFalse((work / "result.failed.json").exists())

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    async def test_persistent_reader_lock_keeps_failure_through_clean_close(self):
        reader = None
        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(
                scene_runtime, "SceneSession", _Session), patch.object(scene_runtime, "sleep") as backoff:
            try:
                async with scene_runtime.open_job(*self._approve()) as runtime:
                    work = Path(self.job["work"])
                    reader = (work / "result.json").open("rb")
                    with self.assertRaises(PermissionError):
                        await runtime.act("inspect")
                    self.assertEqual(runtime.result()["runtime_actions"][-1]["state"], "failed")
                self.assertLessEqual(backoff.call_count, 8)
            finally:
                if reader is not None:
                    reader.close()
        self.assertEqual(self._result()["outcome"], "incomplete")
        result = scene_runtime.read_runtime_result(work)
        self.assertEqual(result["outcome"], "technical_failure")
        self.assertEqual(result["reason"], "journal_write_failed")
        self.assertEqual(result["runtime_actions"][-1]["state"], "failed")

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    async def test_cli_reads_fallback_when_the_final_publication_record_is_locked(self):
        work = Path(self.job["work"])
        readers = []

        class PublishAndLock(_PublishAfterReviewAndStatistics):
            async def act(self, action, **kwargs):
                reply = await super().act(action, **kwargs)
                if reply.get("public_delivery") is True:
                    readers.append((work / "result.json").open("rb"))
                return reply

        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(
                scene_runtime, "SceneSession", PublishAndLock), patch.object(scene_runtime, "sleep"):
            try:
                result = await scene_runtime._run_cli(*self._approve())
            finally:
                for reader in readers:
                    reader.close()
        self.assertEqual(self._result()["outcome"], "incomplete")
        self.assertEqual(result["outcome"], "strict_full")
        self.assertIs(result["public_delivery"], True)
        self.assertEqual(result["runtime_error"]["reason"], "journal_write_failed")
        self.assertEqual(result["runtime_actions"][-1]["state"], "failed")

    async def test_failure_to_write_either_journal_does_not_mask_action_exception(self):
        primary = ValueError("original action failure")

        class FailingSession(_Session):
            async def act(self, action, **kwargs):
                raise primary

        original_write = scene_runtime._write_result

        def deny_failure_record(path, data):
            if "runtime_error" in json.loads(data):
                raise OSError("journal write failed")
            original_write(path, data)

        with patch.object(scene_runtime, "SceneTransport", _Transport), patch.object(
                scene_runtime, "SceneSession", FailingSession), patch.object(
                scene_runtime, "_write_result", side_effect=deny_failure_record):
            with self.assertRaises(ValueError) as caught:
                await scene_runtime._run_cli(*self._approve())
        self.assertIs(caught.exception, primary)
        self.assertRegex(primary.__notes__[0], "Could not retain")

    async def test_close_exception_does_not_replace_the_primary_action_failure(self):
        primary = ValueError("original action failure")

        class FailingSession(_Session):
            async def act(self, action, **kwargs):
                raise primary

        with patch.object(scene_runtime, "SceneTransport", _CloseFailure), patch.object(
                scene_runtime, "SceneSession", FailingSession):
            with self.assertRaises(ValueError) as caught:
                async with scene_runtime.open_job(*self._approve()) as runtime:
                    await runtime.act("inspect")
        self.assertIs(caught.exception, primary)
        self.assertRegex(primary.__notes__[-1], "Exiting the job also raised")
        self.assertEqual(self._result()["runtime_error"]["reason"], "action_failed")


class SceneRuntimeCliTest(unittest.TestCase):
    def test_local_diagnosis_gives_real_scope_and_distinguishes_zero_and_unknown(self):
        for measured in (0, None, 12):
            with self.subTest(measured=measured):
                summary = self._run({"outcome": "diagnosis", "reason": "geometry_unknown",
                                     "request": {"target": [31, 42, 4, 4], "before": "private"},
                                     "input_valid_pixels": measured}, 1)
                self.assertEqual(summary["target"], [31, 42, 4, 4])
                self.assertEqual(summary["affected_scope"], "整个请求目标")
                self.assertEqual((summary["target_pixels"], summary["input_valid_pixels"],
                                  summary["report_covered_pixels"]), (16, measured, 0))
                self.assertIsNone(summary["valid_pixels"])
                self.assertIsNone(summary["changed_pixels"])
                self.assertNotIn("private", str(summary))

    def test_malformed_diagnostic_target_and_technical_failure_do_not_invent_scope(self):
        summary = self._run({"outcome": "diagnosis", "reason": "diagnosis_requested",
                             "request": {"target": [True, 0, 4, 4]}, "input_valid_pixels": 16}, 1)
        self.assertEqual((summary["target"], summary["target_pixels"], summary["input_valid_pixels"]),
                         (None, None, None))
        error = self._run({"outcome": "technical_failure", "reason": "step_failed",
                           "request": {"target": [31, 42, 4, 4]}}, 2)
        self.assertNotIn("target", error)
        self.assertNotIn("report_covered_pixels", error)

    def test_exit_status_and_stdout_summary(self):
        for outcome, status in (("diagnosis", 1), ("technical_failure", 2)):
            with self.subTest(outcome=outcome):
                result = {"outcome": outcome, "reason": "example", "request": {"before": "private"}}
                if outcome == "diagnosis":
                    result["guidance"] = "请核对双期影像来源。"
                summary = self._run(result, status)
                self.assertEqual(summary["outcome"], outcome)
                self.assertIn("请核对", summary["guidance"])
                self.assertNotIn("private", str(summary))

    def test_published_report_is_relative_and_keeps_counts_with_close_failure(self):
        result = {"outcome": "estimate", "reason": "delivered", "report": "private path", "public_delivery": True,
                  "changed_pixels": 3, "valid_pixels": 65536, "region_count": 1}
        summary = self._run(result, 0)
        self.assertEqual(summary["report"], "job/customer-delivery/report.md")
        self.assertEqual(summary["delivery_dir"], "job/customer-delivery")
        self.assertIn("估计", summary["qualification"])
        self.assertEqual((summary["changed_pixels"], summary["valid_pixels"], summary["region_count"]), (3, 65536, 1))
        result["runtime_error"] = {"reason": "transport_close_failed", "message": "private shutdown detail"}
        failed = self._run(result, 2)
        self.assertEqual(failed["outcome"], "estimate")
        self.assertEqual(failed["runtime_failure"], "transport_close_failed")
        self.assertEqual(failed["report"], summary["report"])
        self.assertNotIn("private", str(failed))

    def _run(self, result, status):
        with patch.object(scene_runtime, "_run_cli", return_value=result):
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(scene_runtime.main(["--job", "job.json", "--sha256", "0" * 64]), status)
        return json.loads(stdout.getvalue())
