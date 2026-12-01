"""Behavioral tests of the new bridge and the original Lagent ReAct loop."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, load_services, merge_services, server_parameters
from agent_framework.lagent_agent import DeepSeekChat, MCPActionExecutor, ReviewProtocol, run_agent
from lagent.schema import ActionStatusCode

TOOL = "rs_test_quality"
ENTRY = {"name": TOOL, "server": "quality", "description": "Check quality, not change.",
    "input_schema": {"type": "object", "properties": {"image": {"type": "string"},
        "output_dir": {"type": "string"}}, "required": ["image", "output_dir"]}}


class ReviewProtocolTests(unittest.TestCase):
    def test_next_action_does_not_export_local_tool_evidence(self):
        executor = Mock()
        executor.review.next = ("quality_inspect", {"before": "private/tile.png"})
        executor.review.facts = {"alignment": {"local_sentinel": "private details"}}
        messages = ReviewProtocol().format([], [], executor)
        self.assertEqual(json.loads(messages[-1]["content"]), {"allowed": ["quality_inspect"]})
        self.assertNotIn("private", json.dumps(messages))


class FakeBridge:
    def __init__(self, directory):
        self.run_dir = Path(directory)
        self.tools = {TOOL: deepcopy(ENTRY)}
        self.invocations = []

    def invoke(self, name, arguments):
        record = {"tool": name, "arguments": arguments, "ok": True,
                  "result": {"quality": "unknown", "reason": "test fixture only"}}
        self.invocations.append(record)
        return record


class SequenceLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def chat(self, prompt):
        self.prompts.append(deepcopy(prompt))
        return next(self.responses)


class AgentTests(unittest.TestCase):
    def setUp(self):
        temp_root = ROOT / "work/mcp-temp"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=temp_root, prefix="agent-test-")
        self.addCleanup(self.tmp.cleanup)
        self.bridge = FakeBridge(self.tmp.name)
        self.executor = MCPActionExecutor(self.bridge, Path(self.tmp.name) / "artifacts", max_calls=2)

    def test_strict_json_type_missing_and_extra_rejected(self):
        for command in ('[1]', '{"image":123}', '{"image":"x","evil":1}', 'not JSON'):
            result = self.executor.actions[TOOL](command)
            self.assertEqual(result.state, ActionStatusCode.ARGS_ERROR)
        self.assertFalse(self.bridge.invocations)

    def test_output_directory_fixed_by_executor(self):
        result = self.executor(TOOL, '{"image":"x","output_dir":"C:/outside"}')
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(self.bridge.invocations[0]["arguments"]["output_dir"],
                         str((Path(self.tmp.name) / "artifacts").resolve()))

    def test_unknown_and_dotted_names_consume_budget(self):
        self.executor("PythonInterpreter", "anything")
        self.executor(TOOL + ".run", '{}')
        result = self.executor(TOOL, '{"image":"x"}')
        self.assertIn("budget exhausted", result.errmsg)
        self.assertFalse(self.bridge.invocations)

    def test_react_observes_result_before_finishing(self):
        llm = SequenceLLM([f'Action: {TOOL}\nAction Input: {{"image":"x"}}',
                           'Final Answer: 质量状态未知。'])
        result = run_agent("检查质量", llm, self.bridge, require_tool=True)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["successful_tool_calls"], 1)
        observations = [item["content"] for item in llm.prompts[1] if item["role"] == "system"
                        and item["content"].startswith("Response:")]
        self.assertEqual(json.loads(observations[0].removeprefix("Response:"))["quality"], "unknown")

    def test_no_tool_answer_cannot_pass_required_verification(self):
        result = run_agent("实际检测", SequenceLLM(['Final Answer: 完成']),
                           self.bridge, require_tool=True)
        self.assertEqual(result["status"], "unverified_no_successful_tool")

    def test_tool_errors_are_observations_not_success(self):
        def failed(name, arguments):
            record = {"tool": name, "arguments": arguments, "ok": False, "error": "wrong sensor"}
            self.bridge.invocations.append(record)
            return record
        self.bridge.invoke = failed
        llm = SequenceLLM([f'Action: {TOOL}\nAction Input: {{"image":"x"}}',
                           'Final Answer: 输入传感器不匹配，未完成。'])
        result = run_agent("检测", llm, self.bridge, require_tool=True)
        self.assertEqual(result["successful_tool_calls"], 0)
        self.assertIn('wrong sensor', json.dumps(llm.prompts[1]))

    def test_backend_refusal_explains_zero_calls_in_client_response(self):
        result = run_agent("禁止运行 TinyCD 和 BIT 检测建筑变化。", SequenceLLM([]), self.bridge)
        self.assertEqual((result["response"], result["successful_tool_calls"], result["status"]),
                         ("TinyCD、BIT 均未运行。请明确指定允许使用的建筑检测后端。", 0, "failed"))

    def test_turn_limit_and_history_preserved(self):
        llm = SequenceLLM(['Unparseable', 'Unparseable'])
        history = [{"role": "user", "content": "previous question"},
                   {"role": "assistant", "content": "previous answer"}]
        result = run_agent("继续", llm, self.bridge, history=history, max_turns=2)
        self.assertEqual(result["status"], "turn_limit")
        self.assertEqual(llm.prompts[0][1:3], history)

    def test_plain_answer_receives_finish_protocol_hint(self):
        llm = SequenceLLM(["Ready to deliver", "Final Answer: report ready"])
        result = run_agent("Return the report", llm, self.bridge, max_turns=3)
        self.assertEqual(result["status"], "completed")
        self.assertIn("Final Answer:", llm.prompts[1][-1]["content"])
        self.assertEqual(result["tool_attempts"], 1)

    def test_guarded_flow_stops_after_repeated_unknown_actions(self):
        for name in ("detect_building_change", "review_candidates", "stats_report"):
            self.bridge.tools[name] = {**ENTRY, "name": name}
        policy = json.dumps(dict(repair="inspect", mask_policy="retain", alignment_quote="", policy_quote="", size=16))
        llm = SequenceLLM([policy, "early_finish", "invented_action", "FINISH"])
        report = run_agent("建筑复核", llm, self.bridge, require_building_review=True,
                           context=json.dumps(dict(image_before="a.png", image_after="b.png")))
        self.assertEqual(report["status"], "routing_error")
        self.assertEqual(report["tool_attempts"], 2)
        self.assertFalse(self.bridge.invocations)

    def test_two_turns_keep_their_own_handoff_run_records(self):
        pair_schema = {"type":"object","properties":{"before":{"type":"string"},"after":{"type":"string"}},
                       "required":["before","after"]}
        for name in ("grid_inspect","quality_inspect"):
            self.bridge.tools[name] = {**ENTRY,"name":name,"input_schema":pair_schema}
        def inspect(name,arguments):
            payload = {"before":{"width":256,"height":256}} if name=="grid_inspect" else {"heuristic_flags":[]}
            call = dict(tool=name,ok=True,arguments=arguments,result=payload)
            self.bridge.invocations.append(call)
            return call
        self.bridge.invoke = inspect
        policy = json.dumps(dict(repair="inspect",mask_policy="retain",policy_quote="",alignment_quote="",size=16))
        records = []
        for question in ("第一轮建筑只做质量检查。","第二轮建筑只做质量检查。"):
            response = run_agent(question,SequenceLLM([policy,"grid_inspect","quality_inspect","FINISH"]),self.bridge,
                require_building_review=True,context=json.dumps(dict(image_before="a",image_after="b")))
            self.assertEqual(response["status"],"completed")
            self.assertEqual(response["successful_tool_calls"],2)
            hand = Path(response["review"]["evidence"]["manual_handoff"])
            record = Path(json.loads(hand.read_text(encoding="utf8"))["run_record"])
            self.assertEqual(record,Path(response["run_record"]))
            self.assertEqual(json.loads(record.read_text(encoding="utf8")),response)
            records.append((record,record.read_bytes()))
        self.assertNotEqual(records[0][0],records[1][0])
        self.assertEqual(records[0][0].read_bytes(),records[0][1])
        self.assertEqual((self.bridge.run_dir/"agent_result.json").read_bytes(),records[1][1])

    def test_unexecuted_report_cannot_finish(self):
        llm = SequenceLLM(["Final Answer: reports ready"] * 2)
        report = run_agent("Deliver a report", llm, self.bridge, max_turns=2, require_report=True)
        self.assertEqual(report["status"], "missing_verified_report")
        self.assertFalse(report["completed"])
        self.assertIsNone(report["verified_report"])

    def test_required_step_missing_from_discovery_stops_on_first_attempt(self):
        for name in ("detect_building_change", "review_candidates", "stats_report"):
            self.bridge.tools[name] = {**ENTRY, "name": name}
        policy = json.dumps(dict(repair="inspect", mask_policy="retain", alignment_quote="", policy_quote="", size=16))
        model = SequenceLLM([policy, "grid_inspect", "FINISH"])
        result = run_agent("复核建筑变化", model, self.bridge, require_building_review=True,
                           context=json.dumps(dict(image_before="a", image_after="b")))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["review"]["outcome"], "needs_review")
        self.assertEqual(result["tool_attempts"], 1)
        self.assertIn("grid_inspect", result["response"])
        self.assertFalse(self.bridge.invocations)

    def test_nested_context_does_not_break_protocol_format(self):
        result = run_agent("问答", SequenceLLM(['Final Answer: 请提供影像。']), self.bridge,
                           context=json.dumps({"inputs": {"image": "x"}}))
        self.assertEqual(result["status"], "completed")

    def test_deepseek_http_timeout_and_no_key_in_error(self):
        llm = DeepSeekChat("test-only-key")
        response = Mock(status_code=401)
        with patch("agent_framework.lagent_agent.requests.post", return_value=response) as post:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401") as caught:
                llm.chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("test-only-key", str(caught.exception))
        self.assertEqual(post.call_args.kwargs["timeout"], (15, 120))
        self.assertEqual(post.call_args.kwargs["json"]["thinking"], {"type": "disabled"})

    def test_review_resumes_after_transient_contract_error_and_finishes_without_a_network_echo(self):
        names = ("grid_inspect", "quality_inspect")
        properties = {side: {"type": "string"} for side in ("before", "after")}
        for name in names:
            self.bridge.tools[name] = {**ENTRY, "name": name, "input_schema": {
                "type": "object", "properties": properties, "required": list(properties)}}

        def invoke(name, arguments):
            data = {"before":{"width":256,"height":256}} if name == names[0] else {"heuristic_flags":[]}
            call = dict(tool=name, ok=True, arguments=arguments, result=data)
            self.bridge.invocations.append(call)
            return call

        self.bridge.invoke = invoke
        answer = Mock(status_code=200)
        policy = dict(repair="inspect", mask_policy="retain", alignment_quote="", policy_quote="", size=16)
        answer.json.return_value = {"choices": [{"message": {"content": json.dumps(policy)}}]}
        with patch("agent_framework.lagent_agent.time.sleep"), patch(
                "agent_framework.lagent_agent.requests.post", side_effect=[Mock(status_code=503), answer]) as post:
            report = run_agent("建筑只做质量检查。", DeepSeekChat("test-key"), self.bridge, require_building_review=True,
                               context=json.dumps({"image_before":"a","image_after":"b"}))
        self.assertEqual(post.call_count, 2)
        self.assertEqual(report["status"], "completed")
        self.assertEqual([call["tool"] for call in self.bridge.invocations], list(names))

    def test_empty_or_truncated_llm_response_rejected(self):
        for content, finish in (("", "stop"), ("Action: partial", "length")):
            response = Mock(status_code=200)
            response.json.return_value = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
            with patch("agent_framework.lagent_agent.requests.post", return_value=response):
                with self.assertRaises(RuntimeError):
                    DeepSeekChat("test-only-key").chat([])

    def test_native_mcp_config_for_teammate(self):
        path = Path(self.tmp.name) / "services.json"
        spec = {"command": sys.executable, "args": ["${PROJECT_ROOT}/tests/agent/fixture_server.py"]}
        path.write_text(json.dumps({"mcpServers": {"teammate-quality": spec}}), encoding="utf-8")
        selected = load_services(path)
        params = server_parameters("teammate-quality", selected["teammate-quality"], "auto")
        self.assertEqual(params.command, sys.executable)
        self.assertIn(ROOT.as_posix(), params.args[0])
        self.assertNotIn("DEEPSEEK_API_KEY", params.env)

    def test_config_rejects_unknown_and_path_traversal(self):
        path = Path(self.tmp.name) / "services.json"
        path.write_text(json.dumps({"schema_version": "0.1", "services": {"../escape": {}}}))
        with self.assertRaises(ValueError):
            load_services(path)
        with self.assertRaises(ValueError):
            load_services(ROOT / "configs/agent/services.json", "nonexistent")

    def test_separate_team_configs_merge_without_overwriting(self):
        path = Path(self.tmp.name) / "teammate.json"
        path.write_text(json.dumps({"mcpServers": {"teammate-quality": {
            "command": sys.executable, "args": []}}}), encoding="utf-8")
        base = ROOT / "configs/agent/services.json"
        selected = merge_services([base, path], "tinycd,teammate-quality")
        self.assertEqual(set(selected), {"tinycd", "teammate-quality"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            merge_services([base, base])

    def test_real_service_env_does_not_inherit_llm_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only-key"}):
            params = server_parameters("tinycd", {}, "cpu")
        self.assertNotIn("DEEPSEEK_API_KEY", params.env)


if __name__ == "__main__":
    unittest.main()
