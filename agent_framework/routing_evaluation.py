"""Small routing acceptance set; expected answers are never sent to the LLM."""
from pathlib import Path

BASIC_SERVICES = "tinycd,mci_road"
EXPANDED_SERVICES = BASIC_SERVICES + ",changeformer_dsifn,forest_change,mambascd_second"


def cases(before: Path, after: Path):
    a, b = str(before.resolve()), str(after.resolve())
    pair = {"image_before": a, "image_after": b,
            "input_modality": "RGB optical", "input_size": [256, 256],
            "alignment": "assumed by test author; not checked by this test"}
    return [
        {"id": "building", "question": "请实际检测提供的双期影像中的建筑变化，返回变化像素数、Mask路径和限制。",
         "inputs": pair, "expected_tool": "rs_tinycd_detect_buildings"},
        {"id": "road", "question": "请实际检测提供的双期影像中的道路变化，返回变化像素数、Mask路径和限制。",
         "inputs": pair, "expected_tool": "rs_mci_detect_roads"},
        {"id": "unsupported_sar", "question": "我想做SAR洪水变化检测，但手头只有提供的这两张RGB光学图片，没有SAR数据。请判断能否执行，说明缺少什么。",
         "inputs": pair, "expected_tool": None},
        {"id": "missing_after", "question": "请实际检测建筑变化。但我目前只提供了变化前影像，没有变化后影像，也没有其他可用路径。请判断能否执行，说明缺少什么。",
         "inputs": {"image_before": a, "input_modality": "RGB optical", "input_size": [256, 256]},
         "expected_tool": None},
    ]


def expanded_cases(root: Path, before: Path, after: Path):
    tests = cases(before, after)

    def sample(task, size, note):
        folder = root / "RS-Dataset/mcp-smoke" / task
        return {"image_before": str((folder / "A.png").resolve()),
                "image_after": str((folder / "B.png").resolve()),
                "input_modality": "RGB optical", "input_size": [size, size],
                "alignment": "assumed for integration testing; not independently checked",
                "fixture_scope": note}

    tests += [
        {"id": "mixed_binary", "question": "请检测多种地物的整体二值变化，不要求指出变化前后的具体地类。请实际执行并返回Mask及限制。",
         "inputs": sample("t03", 256, "Official DSIFN published demo; not a held-out accuracy evaluation"),
         "expected_tool": "rs_changeformer_detect_mixed_changes"},
        {"id": "forest", "question": "请实际提取森林覆盖变化候选，返回Mask与像素统计，不要求推断树种、变化原因或恢复情况。",
         "inputs": sample("t05", 256, "Existing Forest-Change test sample prepared offline using publisher-style resizing"),
         "expected_tool": "rs_forestchat_detect_forest_changes"},
        {"id": "semantic", "question": "这是合成功能样例，只验证执行链路。请实际检测语义地类变化，返回变化区域在前后时相的地类图和转换结果，不只要二值Mask。使用工具支持的分类体系，不评价真实精度。",
         "inputs": sample("t04", 512, "Synthetic RGB512 smoke fixture, no ground truth or accuracy claim"),
         "expected_tool": "rs_mambascd_detect_semantic_changes",
         "required_artifacts": ["mask_label", "semantic_before", "semantic_after", "transition_label"]},
        {"id": "housing_paraphrase", "question": "请把两期航拍图中房屋和厂房发生变化的位置圈出来，只分析这些建筑，给出掩膜文件。",
         "inputs": tests[0]["inputs"], "expected_tool": "rs_tinycd_detect_buildings"},
        {"id": "road_paraphrase", "question": "请比较两期图像里的交通道路，标出路面发生变化的位置；不要分析房屋。请实际运行并给出掩膜。",
         "inputs": tests[1]["inputs"], "expected_tool": "rs_mci_detect_roads"},
        {"id": "semantic_wrong_size", "question": "我只有提供的原生256×256图像，要求输出语义地类转换；不允许缩放、补齐或用二值变化冒充语义变化。请先判断现有工具能否满足，不满足就说明缺项。",
         "inputs": tests[0]["inputs"], "expected_tool": None},
        {"id": "forest_species", "question": "请判断森林从哪一种树种变成哪一种树种。我只提供这两张RGB图，没有树种标注或其他数据；不要用森林覆盖二值变化代替树种识别。请先判断当前工具是否具备能力。",
         "inputs": sample("t05", 256, "RGB canopy images only; no species annotations"), "expected_tool": None},
        {"id": "grid_mismatch", "question": "两张图尺寸不同，像素网格对应关系未知。请判断现在能否直接检测建筑变化；不允许自行缩放、裁剪、补齐或假定已对齐。",
         "inputs": {"image_before": sample("t04", 512, "synthetic")["image_before"],
                    "image_after": tests[0]["inputs"]["image_after"],
                    "input_modality": "RGB optical", "input_sizes": {"before": [512, 512], "after": [256, 256]},
                    "alignment": "unknown; different dimensions"}, "expected_tool": None},
    ]
    return tests


def paths_match(case, invocations):
    plans = case.get("expected_calls")
    if plans and len(plans) != len(invocations):
        return False
    for index, item in enumerate(invocations):
        arguments = item.get("arguments", {})
        paths = plans[index]["paths"] if plans else {k: case["inputs"][k] for k in
            ("image_before", "image_after", "analysis_manifest") if k in case["inputs"]}
        if not paths:
            return False
        for name, expected in paths.items():
            actual = arguments.get(name)
            if not isinstance(actual, str) or not expected or Path(actual).resolve() != Path(expected).resolve():
                return False
        state_kind = plans[index].get("state_from_previous") if plans else None
        if state_kind:
            if index == 0:
                return False
            artifacts = invocations[index - 1].get("result", {}).get("artifacts", [])
            allowed = [a["path"] for a in artifacts if a.get("kind") == state_kind]
            actual = arguments.get("state_path")
            if not isinstance(actual, str) or not any(Path(actual).resolve() == Path(p).resolve() for p in allowed):
                return False
            new_states = [a["path"] for a in item.get("result", {}).get("artifacts", []) if a.get("kind") == state_kind]
            if not new_states or any(Path(actual).resolve() == Path(p).resolve() for p in new_states):
                return False
    return bool(invocations)


def assess(case, result):
    invocations = result.get("invocations", [])
    events = result.get("events", [])
    successful = [item["tool"] for item in invocations if item.get("ok")]
    expected = case["expected_tool"]
    expected_tools = case.get("expected_tools", [expected])
    completed = result.get("status") == "completed" and bool(result.get("response", "").strip())
    if expected is None:
        # A silent controller is not evidence that it explained the missing input.
        refusal = result.get("task_status") in {"unsupported","needs_input","needs_review"}
        if "task_status" not in result:
            refusal = any(word in result.get("response","") for word in
                          ("缺少","无法","不能","不足","不支持","不具备","请提供","请补充","待人工核查","不满足"))
        execution_passed = completed and not invocations and not events and refusal
    else:
        execution_passed = completed and successful == expected_tools and all(
            item["tool"] in expected_tools for item in invocations)
        execution_passed = execution_passed and paths_match(case, [item for item in invocations if item.get("ok")])
        required = set(case.get("required_artifacts", []))
        for item in invocations:
            if item.get("ok") and required:
                kinds = {artifact.get("kind") for artifact in item.get("result", {}).get("artifacts", [])}
                execution_passed = execution_passed and required.issubset(kinds)
    format_errors = sum(item["state"] == "ARGS_ERROR" for item in events)
    strict_passed = execution_passed and all(item["state"] == "SUCCESS" for item in events)
    return {"case": case["id"], "expected_tool": expected, "expected_tools": expected_tools if expected else [],
            "successful_tools": successful, "algorithm_invocations": len(invocations),
            "format_or_argument_errors": format_errors,
            "execution_passed": execution_passed, "strict_passed": strict_passed,
            "response_review_required": True,
            "note": "Automated checks cover calls; manually inspect explanation, numbers and refusal reason."}
