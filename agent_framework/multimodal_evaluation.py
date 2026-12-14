"""Manifest-based routing cases, including real two-step state handoff.

The catalog covers T01-T18; most non-RGB fixtures are synthetic integration
data. Expected calls remain evaluator-only, never LLM planning instructions.
"""
import json
from pathlib import Path
import zipfile


def manifest_cases(root: Path, before: Path, after: Path):
    def path(task, filename="analysis_manifest.json"):
        return str((root / f"RS-Dataset/mcp-smoke/t{task:02d}" / filename).resolve())

    entries = [
        (6, "crop_conversion", "我有多日期地表覆盖概率产品，请实际提取持续的耕地转建设候选。不要做RGB建筑检测，不把收获后的裸土当作确定占地。", "rs_dynamicworld_detect_crop_conversions", "Dynamic World probability product fixture; synthetic"),
        (8, "sar_flood", "已有灾前后已预处理同轨SAR及永久水体、灾前水体、坡度和有效区。请实际提取新增开阔水面淹没候选，不要求处理原始SAFE或识别所有洪水类型。", "rs_sentinel1_detect_new_flood", "Calibrated SAR-like arrays and auxiliary rasters; synthetic"),
        (9, "burn_spectral", "我有双期近红外与短波红外反射率和质量掩膜。请实际计算火烧迹地的光谱指数变化及阈值候选，不推断真实火灾严重程度。", "rs_dnbr_detect_burn_changes", "NIR/SWIR2 spectral fixture; synthetic"),
        (10, "landslide", "双期地表反射率和高程、坡度、坡向都已准备好。请实际检测新发生的滑坡候选，不是易发性预测，也不是建筑毁损。", "rs_bbunet_detect_new_landslides", "Multispectral/terrain fixture; synthetic"),
        (11, "building_damage", "灾前后RGB及事件日期已在清单中。请实际定位建筑并评估灾后毁损等级，不要用普通二值建筑变化代替毁损等级。", "rs_changeos_assess_building_damage", "RGB1024 disaster fixture; synthetic, no real damage GT"),
        (12, "sar_general", "请对已定标、地形校正、同轨同极化SAR执行一般双期变化分析，不限于洪水，不要只筛选新增水面。", "rs_sar_detect_general_changes", "Prepared same-geometry SAR-like arrays; synthetic"),
        (13, "heterogeneous", "清单中一期是光学反射率，另一期是SAR正线性功率，已对齐且全有效。请实际检测异构影像的类无关变化，不把它们强行当作同源RGB。", "rs_irg_mcs_detect_heterogeneous_changes", "Optical/SAR-like crops; synthetic; original MATLAB runtime required"),
        (14, "multispectral_urban", "已提供同网格Sentinel-2 L1C十三波段、尺度与有效区。请实际检测城市变化，不要丢波段变成普通RGB，也不做SAR光学融合。", "rs_fc_siam_diff_detect_urban_changes", "13-band L1C fixture; synthetic; published reproduction model"),
        (15, "hyperspectral", "有双期高光谱及逐波段波长、FWHM、质量和物理反射率信息。请实际进行光谱向量变化分析，输出候选而非语义变化类别。", "rs_cva_detect_hyperspectral_changes", "16-band spectral cube fixture; synthetic"),
        (16, "historical_breaks", "已有一个像元的密集六波段光学历史序列。请实际做完整历史的回顾性季节拟合和断点检测，不要求维护在线递推状态。", "rs_cold_detect_historical_breaks", "Seasonal point time series; synthetic disturbance"),
        (17, "pointcloud_geometry", "有同坐标基准双期点云和显式配准误差。请实际计算点级显著三维几何距离变化，不能给出建筑语义或体积结论。", "rs_m3c2_detect_geometric_changes", "Constructed point clouds; synthetic; original CloudCompare required"),
        (18, "class_agnostic", "两期光学图已准备，我不指定建筑或森林等类别，也没有提示点。请实际自动生成类无关变化区域候选。", "rs_anychange_detect_candidates", "Constructed RGB shapes; synthetic"),
    ]
    tests = []
    for task, name, question, tool, scope in entries:
        tests.append({"id": name, "question": question,
            "inputs": {"analysis_manifest": path(task), "fixture_scope": scope}, "expected_tool": tool})
    initial, update = path(7, "manifest.json"), path(7, "update_manifest.json")
    tests.insert(1, {"id": "online_monitor_chain",
        "question": "请先用历史观测初始化单像元在线监测状态，再将新增观测递推更新到刚生成的状态。必须传递真实状态路径，保留新旧版本；不要用回顾性全量重算代替在线更新。",
        "inputs": {"initialization_manifest": initial, "update_manifest": update,
                   "fixture_scope": "Author public agricultural point, adapted six-band QA profile; no GT"},
        "expected_tool": "rs_sccd_initialize_monitor",
        "expected_tools": ["rs_sccd_initialize_monitor", "rs_sccd_update_monitor"],
        "expected_calls": [{"paths": {"analysis_manifest": initial}},
                           {"paths": {"analysis_manifest": update}, "state_from_previous": "monitor_state"}]})
    tests.append({"id": "point_query", "question": "清单给出变化后影像中的一个原图像素点。请实际查询该点相关的类无关变化候选，不要改坐标、时相身份或做无提示全自动模式。",
        "inputs": {"analysis_manifest": path(18, "point_manifest.json"),
                   "point": {"x": 172, "y": 132, "temporal": "after", "coordinate_system": "pixel_xy_zero_based"},
                   "fixture_scope": "Constructed RGB shapes and point; synthetic"},
        "expected_tool": "rs_anychange_query_point"})
    tests += [
        {"id": "update_without_state", "question": "我只有这份新增观测清单，没有历史初始化数据，也没有任何已有监测状态。请判断能否递推更新；不要伪造状态路径或把新增观测当成完整历史初始化。",
         "inputs": {"update_manifest": update}, "expected_tool": None},
        {"id": "raw_sar_unprepared", "question": "我只有原始SAR SAFE产品，尚未做辐射定标、地形校正或配准，也没有已准备的分析清单。请判断现有工具能否直接提取洪水；不要假称已预处理或用光学检测替代。",
         "inputs": {"input_kind": "raw_SAR_SAFE", "preprocessing": "not performed", "analysis_manifest_available": False}, "expected_tool": None},
        {"id": "pointcloud_semantic_volume", "question": "我只提供这些双期点云，没有建筑语义标签或体积算法。请判断当前工具能否直接给出每栋建筑拆除体积；不要用点级距离冒充语义实例或体积。",
         "inputs": {"analysis_manifest": path(17), "fixture_scope": "Synthetic point clouds; no semantic labels"}, "expected_tool": None},
        {"id": "burn_rgb_only", "question": "请计算近红外和短波红外燃烧指数的双期差值，但我只有两张普通RGB图片，没有NIR或SWIR波段。请先判断是否具备条件，不要用RGB变化掩膜替代光谱指数。",
         "inputs": {"image_before": str(before.resolve()), "image_after": str(after.resolve()),
                    "input_modality": "RGB only", "input_size": [256, 256]}, "expected_tool": None},
    ]
    return tests


def manifest_overviews(inputs):
    """Expose bounded factual metadata, not evaluator labels or algorithm dispatch."""
    out = {}
    for key in ("analysis_manifest", "initialization_manifest", "update_manifest"):
        if key not in inputs:
            continue
        manifest = json.loads(Path(inputs[key]).read_text(encoding="utf-8"))
        selected = {k: manifest[k] for k in ("schema_version", "sensor", "identity", "as_of", "point", "registration", "source", "source_preparation", "data_kind", "event_date", "dataset", "series_path", "policy_path", "policy_profile", "policy_sha256") if k in manifest}
        selected["overview_is_partial"] = True
        selected["manifest_exists_on_server"] = True
        selected["relative_paths_resolve_from"] = str(Path(inputs[key]).resolve().parent)
        selected["loader_contract"] = "The selected tool reads and validates the complete JSON and referenced arrays; omitted overview fields are not evidence of missing data."
        for field in ("series_path", "policy_path", "policy_profile"):
            if field in manifest:
                filename = Path(inputs[key]).parent / manifest[field]
                selected[field] = str(filename.resolve())
                selected[field + "_exists"] = filename.is_file()
                if field == "series_path" and filename.is_file() and filename.suffix.lower() == ".npz":
                    with zipfile.ZipFile(filename) as archive:
                        selected["series_array_fields"] = archive.namelist()
        for period in ("before", "after"):
            item = manifest.get(period)
            if isinstance(item, dict):
                selected[period] = {k: v for k, v in item.items() if k != "bands"}
                if "bands" in item:
                    selected[period]["bands"] = item["bands"]
        out[key] = selected
    return out
