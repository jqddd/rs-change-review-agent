from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from mcp.shared.memory import create_connected_server_and_client_session

from mcp_services.scene_c import server as scene_mcp
from mcp_services.scene_c.server import create_server, main


class SceneMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_diagnosis_only_passes_safe_counts_and_undelivered_state(self):
        private = {"outcome": "diagnosis", "reason": "diagnosis_requested", "target": [1, 2, 4, 4],
                   "guidance": "PRIVATE", "next_action": "PRIVATE", "report": "PRIVATE", "coverage": 4,
                   "changed_pixels": 0, "valid_pixels": 16, "report_covered_pixels": 7, "public_delivery": True}
        session = AsyncMock()
        replies = [{**private, "target_pixels": 16, "input_valid_pixels": value}
                   for value in (0, None, -1, 17, True, "PRIVATE")]
        replies.extend({**private, "reason": reason, "target_pixels": 16} for reason in (
            "ambiguous_source_frames", "ambiguous_source_orientation", "unsupported_source_format", "grid_metadata_disagree",
        ))
        session.act.side_effect = replies
        async with create_connected_server_and_client_session(create_server(session)) as client:
            results = [await client.call_tool("diagnose") for _ in replies]
        safe = {"outcome": "diagnosis", "reason": "diagnosis_requested", "target_pixels": 16,
                "public_delivery": False, "report_covered_pixels": 0}
        self.assertEqual(results[0].structuredContent, {**safe, "input_valid_pixels": 0})
        for reply, original in zip(results[1:], replies[1:], strict=True):
            self.assertEqual(reply.structuredContent, {**safe, "reason": original["reason"]})
            self.assertNotIn("PRIVATE", reply.model_dump_json())

    async def test_resolves_native_exports_after_job_approval_and_before_stdio(self):
        trace = []
        session = object()
        approved_job = Path("job.json")
        approved_sha = "a" * 64

        @asynccontextmanager
        async def open_approved_job(job, sha256):
            self.assertEqual((job, sha256), (approved_job, approved_sha))
            trace.append("approved_job")
            yield session

        @asynccontextmanager
        async def open_stdio():
            trace.append("stdio")
            yield "read", "write"

        def load(module):
            trace.append(module)

            class LazyExports:
                def __getattr__(self, name):
                    trace.append(f"{module}.{name}")
                    return object()

            return LazyExports()

        server = Mock()
        server.run = AsyncMock()
        with (patch.object(scene_mcp, "open_job", open_approved_job),
              patch.object(scene_mcp, "stdio_server", open_stdio),
              patch.object(scene_mcp, "create_server", return_value=server) as create,
              patch.object(scene_mcp, "import_module", side_effect=load)):
            await scene_mcp._serve(approved_job, approved_sha)

        self.assertEqual(trace, [
            "approved_job",
            "agent_framework.scene_probe",
            "scipy.ndimage", "scipy.ndimage.distance_transform_edt",
            "skimage.measure", "skimage.measure.label", "skimage.measure.regionprops",
            "algorithms.change_statistics.spatial", "algorithms.change_statistics.spatial.locate",
            "rasterio.features", "rasterio.features.geometry_mask",
            "rasterio.io", "rasterio.io.MemoryFile",
            "stdio",
        ])
        create.assert_called_once_with(session)
        server.run.assert_awaited_once_with("read", "write", server.create_initialization_options.return_value)

    async def test_lists_six_actions_and_preserves_public_estimate_metrics(self):
        session = AsyncMock()
        session.act.return_value = {
            "outcome": "estimate", "reason": "delivered", "delivery_kind": "authorized_estimate",
            "changed_pixels": 9, "valid_pixels": 41, "region_count": 1, "region_min_pixels": 4,
            "small_region_count": 2, "small_region_pixels": 3, "public_delivery": True,
            "next_action": "PRIVATE", "guidance": "PRIVATE", "expected_questions": "PRIVATE",
            "report": "PRIVATE", "stdout": "PRIVATE",
        }
        async with create_connected_server_and_client_session(create_server(session)) as client:
            result = await client.list_tools()
            self.assertEqual([t.name for t in result.tools],
                             ["inspect", "geometry", "detect", "review", "statistics", "diagnose"])
            reply = await client.call_tool("review")
        self.assertFalse(reply.isError)
        self.assertEqual(reply.structuredContent, {
            "outcome": "estimate", "reason": "delivered", "delivery_kind": "authorized_estimate",
            "changed_pixels": 9, "valid_pixels": 41, "region_count": 1, "region_min_pixels": 4,
            "small_region_count": 2, "small_region_pixels": 3, "public_delivery": True,
        })
        self.assertNotIn("PRIVATE", reply.model_dump_json())

    async def test_statistics_arguments_and_public_rejection_reasons_stay_distinct(self):
        session = AsyncMock()
        session.act.side_effect = [
            {"outcome": "incomplete", "reason": "statistics_questions_required"},
            {"outcome": "incomplete", "reason": "statistics_questions_required"},
            {"outcome": "incomplete", "reason": "unsupported_statistics_questions"},
            {"outcome": "incomplete", "reason": "statistics_ready"},
        ]
        async with create_connected_server_and_client_session(create_server(session)) as client:
            replies = [
                await client.call_tool("statistics", args) for args in (
                    {}, {"questions": {"building": "invalid"}},
                    {"questions": {"building": ["pixels"]}},
                    {"questions": {"building": ["pixels", "regions"]}},
                )
            ]
        self.assertEqual(session.act.await_args_list, [
            call("statistics"), call("statistics", questions={"building": "invalid"}),
            call("statistics", questions={"building": ["pixels"]}),
            call("statistics", questions={"building": ["pixels", "regions"]}),
        ])
        self.assertEqual([reply.structuredContent["reason"] for reply in replies], [
            "statistics_questions_required", "statistics_questions_required",
            "unsupported_statistics_questions", "statistics_ready",
        ])

    async def test_unknown_actions_and_path_overrides_cannot_invoke_session(self):
        session = AsyncMock()
        async with create_connected_server_and_client_session(create_server(session)) as client:
            for tool, arguments in (("shell", {}), ("inspect", {"before": "PRIVATE"})):
                reply = await client.call_tool(tool, arguments)
                self.assertTrue(reply.isError)
                self.assertNotIn("PRIVATE", reply.model_dump_json())
        session.act.assert_not_awaited()

    async def test_private_exception_is_replaced_by_fixed_protocol_error(self):
        session = AsyncMock()
        session.act.side_effect = RuntimeError("PRIVATE")
        async with create_connected_server_and_client_session(create_server(session)) as client:
            reply = await client.call_tool("inspect")
        self.assertTrue(reply.isError)
        self.assertEqual(reply.structuredContent, {"outcome": "technical_failure", "reason": "tool_error"})
        self.assertNotIn("PRIVATE", reply.model_dump_json())


class SceneMcpStartupTests(unittest.TestCase):
    def test_bad_job_pin_fails_before_stdio_without_leaking_path(self):
        with tempfile.NamedTemporaryFile(delete=False) as job:
            job.write(b"{}")
        job_path = Path(job.name).resolve()
        out, err = StringIO(), StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                status = main(["--job", str(job_path), "--sha256", "0" * 64])
        finally:
            job_path.unlink()
        self.assertEqual(status, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "Scene C MCP stopped during startup or transport\n")


if __name__ == "__main__":
    unittest.main()
