"""Bounded transport recovery and verifiable local evaluation checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import requests
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.lagent_agent import DeepSeekChat
from agent_framework.routing_evaluation import cases
from agent_framework.evaluation_checkpoint import verified_checkpoint


class RecoveryTests(unittest.TestCase):
    def test_transport_retry_is_opt_in_bounded_and_not_a_tool_call(self):
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "Final Answer: done"}, "finish_reason": "stop"}]}
        llm = DeepSeekChat("test-only", network_retries=1)
        with patch("agent_framework.lagent_agent.requests.post", side_effect=[requests.exceptions.ChunkedEncodingError(), response]) as post, patch("agent_framework.lagent_agent.time.sleep"):
            self.assertEqual(llm.chat([]), "Final Answer: done")
            self.assertEqual(post.call_count, 2)
            self.assertEqual(llm.transport_retry_count, 1)
        with patch("agent_framework.lagent_agent.requests.post", side_effect=requests.exceptions.ChunkedEncodingError()) as post, patch("agent_framework.lagent_agent.time.sleep"):
            with self.assertRaises(requests.exceptions.ChunkedEncodingError):
                llm.chat([])
            self.assertEqual(post.call_count, 2)

    def test_timeouts_ssl_and_http_errors_are_not_retried(self):
        for exc in (requests.exceptions.ConnectTimeout(), requests.exceptions.SSLError()):
            with patch("agent_framework.lagent_agent.requests.post", side_effect=exc) as post:
                with self.assertRaises(type(exc)):
                    DeepSeekChat("test-only", network_retries=1).chat([])
                self.assertEqual(post.call_count, 1)
        with patch("agent_framework.lagent_agent.requests.post", return_value=Mock(status_code=401)) as post:
            with self.assertRaises(RuntimeError):
                DeepSeekChat("test-only", network_retries=1).chat([])
            self.assertEqual(post.call_count, 1)

    def test_checkpoint_rejects_failed_or_tampered_artifacts(self):
        parent = ROOT / "work/mcp-temp"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix="checkpoint-test-") as folder:
            folder = Path(folder)
            artifact = folder / "fixture.bin"
            artifact.write_bytes(b"unit-fixture")
            case = cases(ROOT / "before.png", ROOT / "after.png")[0]
            result = {"status": "completed", "response": "unit only", "events": [{"state": "SUCCESS"}],
                "invocations": [{"tool": case["expected_tool"], "ok": True,
                    "arguments": {k: case["inputs"][k] for k in ("image_before", "image_after")},
                    "verified_artifacts": [{"path": str(artifact), "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}]}]}
            record = folder / "agent_result.json"
            record.write_text(json.dumps(result), encoding="utf-8")
            self.assertIsNotNone(verified_checkpoint(case, record))
            artifact.write_bytes(b"tampered")
            self.assertIsNone(verified_checkpoint(case, record))
            result["status"] = "failed"
            record.write_text(json.dumps(result), encoding="utf-8")
            self.assertIsNone(verified_checkpoint(case, record))


if __name__ == "__main__":
    unittest.main()
