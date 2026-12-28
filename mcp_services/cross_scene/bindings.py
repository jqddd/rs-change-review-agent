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
    return with_selector(services, selector_python, checkpoint_root)


def with_selector(services, selector_python, checkpoint_root):
    services = dict(services)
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
              checkpoint_root, confirm_alignment=False, products=None):
    """Call only after the host authorizes the original text and both uploaded files."""
    if confirm_alignment is not True:
        raise ValueError("The host must confirm aligned inputs and permit native-grid estimates")
    question = _pin(question_file)
    text = Path(question["path"]).read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError("Empty question")
    pair = {"before": _pin(before), "after": _pin(after)}
    if pair["before"]["path"] == pair["after"]["path"]:
        raise ValueError("Distinct ordered inputs required")
    services = rgb_services(config, selector_python, checkpoint_root)
    from agent_framework.scene_spatial import requested_metrics
    spatial = dict(products or {})
    spatial["metrics"] = sorted(requested_metrics(text) | set(spatial.get("metrics", [])))
    targets = [
        {"task_id": task, "operation": "detect", "requirement": "standard",
         "inputs": pair, "services": ["domain_review", *[n for n in names if n in services]],
         "confirm_alignment": True, "spatial": spatial}
        for task, names in RGB_SERVICES.items() if any(n in services for n in names)
    ]
    work = Path(mkdtemp(prefix="scene-", dir=Path(work_root).resolve(strict=True)))
    return bind_targets(work, question, services, targets)


def bind_targets(work, question, services, targets):
    binding = _write(work / "request.json", {
        "question_sha256": question["sha256"], "work_root": str(work),
        "services": services, "targets": targets,
    })
    return bind_router(work, question, ["--legacy-config", binding["path"], "--legacy-sha256", binding["sha256"]])


def bind_router(work, question, extra_args, *, building=False):
    actions = ("inspect", "detect", "review", "statistics", "diagnose") if building else ("run_legacy",)
    server = {
        "command": sys.executable, "cwd": str(ROOT), "timeout": 900,
        "description": "先用 route 核对已授权任务，再按返回结果执行 " + "、".join(actions) + "。",
        "exposure": "hidden", "toolExposure": dict.fromkeys(("route", *actions), "direct"),
        "args": ["-B", "-m", "mcp_services.scene_router.server",
                 "--question-file", question["path"], "--question-sha256", question["sha256"],
                 *extra_args],
        "env": {"PYTHONNOUSERSITE": "1", "PYTHONIOENCODING": "utf-8", "DEEPSEEK_API_KEY": ""},
    }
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
    print(bind_pair(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
