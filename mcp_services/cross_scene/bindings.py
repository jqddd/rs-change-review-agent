"""Bind a trusted RSPi question and ordered uploads to one native-grid invocation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from agent_framework.mcp_bridge import ROOT, load_services


# Products allowed by this RGB-only deployment. Input and weight compatibility
# are checked separately by the registry service at execution time.
RGB_SERVICES = {
    "T02": ("mci_road",),
    "T03": ("multidomain", "changeformer_dsifn"),
    "T04": ("mambascd_second",),
    "T05": ("forest_change",),
    "T06": ("multidomain",),
}


def _pin(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as source:
        return {"path": str(path), "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return _pin(path)


def rgb_services(config, selector_python, checkpoint_root):
    """Use only a host-owned detector config. Never accept these paths from the model."""
    names = set().union(*RGB_SERVICES.values())
    services = {k: v for k, v in load_services(Path(config)).items() if k in names}
    if not services:
        raise ValueError("No RGB detector services configured")
    checkpoint_root = Path(checkpoint_root).resolve(strict=True)
    interpreter = Path(selector_python).absolute()  # Preserve the venv executable symlink.
    if not interpreter.is_file() or not checkpoint_root.is_dir():
        raise ValueError("Invalid selector interpreter or checkpoint root")
    services["domain_review"] = {
        "command": str(interpreter), "args": ["-B", "-m", "mcp_services.cross_scene.selector"],
        "cwd": str(ROOT), "env": {"RS_CHECKPOINT_ROOT": str(checkpoint_root),
                                 "PYTHONNOUSERSITE": "1", "PYTHONIOENCODING": "utf-8"},
        "expected_tools": 2, "result_contract": "rs_inference",
    }
    return services


def bind_pair(question_file, before, after, *, work_root, config, selector_python,
              checkpoint_root, confirm_alignment=False, forest_review=False, forest_context=None):
    """Call only after the host authorizes the original text and both uploaded files."""
    if confirm_alignment is not True:
        raise ValueError("The host must confirm aligned inputs and permit native-grid estimates")
    question = _pin(question_file)
    if not Path(question["path"]).read_text(encoding="utf-8-sig").strip():
        raise ValueError("Empty question")
    pair = {"before": _pin(before), "after": _pin(after)}
    if pair["before"]["path"] == pair["after"]["path"]:
        raise ValueError("Distinct ordered inputs required")
    services = rgb_services(config, selector_python, checkpoint_root)
    targets = [
        {"task_id": task, "operation": "detect", "requirement": "standard",
         "inputs": pair, "services": ["domain_review", *[n for n in names if n in services]],
         "confirm_alignment": True}
        for task, names in RGB_SERVICES.items() if any(n in services for n in names)
    ]
    if type(forest_review) is not bool or (forest_context is not None and not forest_review):
        raise ValueError("An optional parent pair requires host-enabled forest review")
    if forest_review:
        context = {}
        if forest_context is not None:
            if not isinstance(forest_context, (list, tuple)) or len(forest_context) != 2:
                raise ValueError("Provide both authorized parent images in time order")
            context = {key: _pin(path) for key, path in zip(("before", "after"), forest_context)}
        for target in targets:
            if target["task_id"] == "T05":
                # Only the host can authorize this secondary service and its input scope.
                target["forest_review"] = {"context": context, "mode": "advisory"}
    work = Path(mkdtemp(prefix="scene-", dir=Path(work_root).resolve(strict=True)))
    binding = _write(work / "request.json", {
        "question_sha256": question["sha256"], "work_root": str(work),
        "services": services, "targets": targets,
    })
    server = {
        "command": sys.executable, "cwd": str(ROOT), "timeout": 900,
        "description": "在这对已绑定的影像上执行变化检测。先用 route 核对用户任务，获准后调用 run_legacy。",
        "exposure": "hidden", "toolExposure": {"route": "direct", "run_legacy": "direct"},
        "args": ["-B", "-m", "mcp_services.scene_router.server",
                 "--question-file", question["path"], "--question-sha256", question["sha256"],
                 "--legacy-config", binding["path"], "--legacy-sha256", binding["sha256"]],
        "env": {"PYTHONNOUSERSITE": "1", "PYTHONIOENCODING": "utf-8", "DEEPSEEK_API_KEY": ""},
    }
    if forest_review:
        server["description"] += (
            "林地任务中，速度或召回优先分别传 speed 或 recall。forest_review 仅作提示，"
            "flagged_windows 需人工核对。保留全部原告警，不能判为无变化。")
    result = _write(work / "mcp.json", {"autoEnableCodemode": False,
                                        "mcpServers": {"scene_router": server}})
    return Path(result["path"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("question-file", "before", "after", "work-root", "config",
                 "selector-python", "checkpoint-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--confirm-alignment", action="store_true", required=True,
                        help="Only for approved pre-aligned images and estimates")
    parser.add_argument("--forest-review", action="store_true", help="Enable advisory-only T05 review")
    parser.add_argument("--forest-context", type=Path, nargs=2, metavar=("BEFORE", "AFTER"),
                        help="Optional authorized native 512 RGB parents of a 256 forest pair")
    print(bind_pair(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
