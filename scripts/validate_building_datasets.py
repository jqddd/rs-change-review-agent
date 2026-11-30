"""Run the integrated Lagent and real MCP servers on the prepared building fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
from uuid import uuid4

from validate_scene_agent import ROOT, SCENE
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.mcp_bridge import MCPBridge, load_services


QUESTION = ("请复核这对影像的建筑变化，给我变化占比和区域数的报告。只用 TinyCD。"
            "质量有告警就转人工，错位可尝试平移配准。保留原始预测，不做去斑。"
            "没有可靠的对齐依据就停止，不能交付时说明到哪一步。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "outputs/mcp-dataset-fixtures")
    args = parser.parse_args()
    cases = json.loads((args.fixtures / "manifest.json").read_text(encoding="utf-8"))
    if not cases:
        parser.error("No cases in fixture manifest")
    run = ROOT / "outputs/mcp-dataset-tests" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    services = load_services(args.config, SCENE)
    discovery = MCPBridge(services, run, device="cpu")
    catalog = discovery.discover()
    if discovery.discovery_errors:
        raise RuntimeError(discovery.discovery_errors)
    llm = DeepSeekChat(os.environ["DEEPSEEK_API_KEY"])

    def execute(case):
        directory = run / case["folder"]
        bridge = MCPBridge(services, directory, device="cpu")
        bridge.tools = catalog
        inputs = (args.fixtures / case["folder"]).resolve()
        # Only the two RGB inputs and the identical user question reach the Agent.
        context = json.dumps(dict(image_before=str(inputs/"A.png"), image_after=str(inputs/"B.png")))
        result = run_agent(QUESTION, llm, bridge, context=context, require_building_review=True,
                           max_calls=14, max_turns=18)
        print(case["folder"], case["dataset"], result["status"],
              result.get("review", {}).get("outcome"), flush=True)
        return result["status"] == "completed"

    (run / "cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=3) as pool:
        finished = list(pool.map(execute, cases))
    print(run)
    return int(not all(finished))


if __name__ == "__main__":
    raise SystemExit(main())
