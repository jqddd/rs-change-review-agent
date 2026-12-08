"""Export existing routing evidence to a self-contained, read-only local viewer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "reports/agent-routing-full-20261201/final_summary.json"
VIEWER = ROOT / "frontend/test-replay"

CASES = {
    "building": ("建筑变化检测", "RGB 光学", "TinyCD"),
    "road": ("道路变化检测", "RGB 光学", "MCI"),
    "mixed_binary": ("混合地物二值变化", "RGB 光学", "ChangeFormer"),
    "forest": ("森林覆盖变化", "RGB 光学", "ForestChat"),
    "semantic": ("语义地类变化", "RGB 光学", "MambaSCD"),
    "housing_paraphrase": ("建筑任务改写提问", "RGB 光学", "TinyCD"),
    "road_paraphrase": ("道路任务改写提问", "RGB 光学", "MCI"),
    "crop_conversion": ("耕地转换候选", "产品与时序", "Dynamic World"),
    "online_monitor_chain": ("在线监测初始化与更新", "产品与时序", "S-CCD"),
    "historical_breaks": ("历史时序断点", "产品与时序", "COLD"),
    "burn_spectral": ("火烧光谱变化候选", "多光谱与高光谱", "dNBR"),
    "multispectral_urban": ("多光谱城市变化", "多光谱与高光谱", "FC-Siam-diff"),
    "hyperspectral": ("高光谱变化候选", "多光谱与高光谱", "CVA"),
    "sar_flood": ("SAR 新增淹没候选", "SAR 与异构", "功率比规则"),
    "sar_general": ("SAR 一般变化", "SAR 与异构", "差异与阈值"),
    "heterogeneous": ("光学与 SAR 异构变化", "SAR 与异构", "IRG-McS"),
    "landslide": ("新增滑坡候选", "灾害专题", "BBUnet"),
    "building_damage": ("建筑毁损评估", "灾害专题", "ChangeOS"),
    "pointcloud_geometry": ("三维点云几何变化", "三维与通用候选", "M3C2"),
    "class_agnostic": ("类无关变化候选", "三维与通用候选", "AnyChange"),
    "point_query": ("单点变化候选查询", "三维与通用候选", "AnyChange"),
    "unsupported_sar": ("只有 RGB 的 SAR 请求", "能力边界", "模态不匹配"),
    "missing_after": ("缺少变化后影像", "能力边界", "缺少 T2"),
    "semantic_wrong_size": ("语义任务尺寸不符", "能力边界", "原生尺寸约束"),
    "forest_species": ("树种识别超出能力", "能力边界", "语义能力约束"),
    "grid_mismatch": ("两期网格不对应", "能力边界", "空间网格约束"),
    "update_without_state": ("缺少在线监测状态", "能力边界", "状态依赖"),
    "raw_sar_unprepared": ("未预处理的原始 SAR", "能力边界", "预处理条件"),
    "pointcloud_semantic_volume": ("要求点云建筑体积", "能力边界", "输出能力约束"),
    "burn_rgb_only": ("只有 RGB 的光谱指数请求", "能力边界", "缺少光谱波段"),
}


def clean(value):
    if isinstance(value, dict):
        return {key: ("[已隐藏]" if re.search(r"api.?key|authorization|password|access.?token|secret", key, re.I)
                      else clean(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"\bsk-[A-Za-z0-9_-]{16,}\b", "[已隐藏的密钥]", value)
    return value


def manifest_inputs(filename):
    """Read only image/data references explicitly contained in this input manifest."""
    path=Path(filename).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():return []
    content=json.loads(path.read_text(encoding='utf-8'))
    entries={}
    raster_suffixes={'.tif','.tiff','.png','.jpg','.jpeg'}

    def visit(value,trail=(),context=None):
        if isinstance(value,dict):
            for key,item in value.items():
                if key not in {'source','source_preparation','ground_truth'}:visit(item,trail+(key,),value)
        elif isinstance(value,list):
            for i,item in enumerate(value):visit(item,trail+(str(i),),context)
        elif isinstance(value,str) and Path(value).suffix.lower() in raster_suffixes|{'.npz','.csv'} and not value.startswith(('http:','https:')):
            target=(path.parent/value).resolve()
            if not target.is_relative_to(ROOT) or not target.is_file():return
            period=next((x for x in trail if x in {'before','after'}),None)
            observation=None
            if trail and trail[0]=='observations' and len(trail)>1:
                observation=content['observations'][int(trail[1])];period=observation.get('period')
            role='image_'+period if period else 'input_layer'
            is_mask=any('valid' in x or x in {'permanent_water','pre_event_water'} for x in trail)
            if is_mask:role='input_auxiliary'
            if target.suffix.lower() not in raster_suffixes:role='input_data'
            label=('T1 · ' if period=='before' else 'T2 · ' if period=='after' else '')+target.name
            if observation:label=f"{observation.get('date','')} · {target.name}"
            entry=entries.setdefault(str(target),{'kind':role,'label':label,'path':str(target),'bands':{},
                'is_mask':is_mask,'manifest_path':str(path),'comparison_group':str(path.parent)+(('|'+target.name) if role in {'input_layer','input_auxiliary'} else ''),
                'preview_source':'清单引用的本机输入文件','probabilities':'probabilities' in trail})
            if isinstance(context,dict) and isinstance(context.get('band'),int):
                b=context['band'];entry['bands'][str(b)]={'name':context.get('band_name',context.get('band_id',trail[-2] if len(trail)>1 else f'波段 {b}')),
                    'scale':context.get('scale',1),'offset':context.get('offset',0),'unit':context.get('unit',context.get('units',''))}
            if entry['probabilities']:
                entry['bands']={str(i+1):{'name':n,'unit':'probability'} for i,n in enumerate(content.get('probability_band_order',[]))}
            point=content.get('point')
            if point and period==point.get('temporal') and not is_mask:entry['point']=point
    visit(content)
    return list(entries.values())


def add_raster_previews(cases,assets):
    jobs=[];references={}
    for case in cases:
        for item in case['inputs']:
            if Path(item['path']).suffix.lower() in {'.tif','.tiff'}:
                key=hashlib.sha256(json.dumps({k:item.get(k) for k in ('path','bands','point','comparison_group')},sort_keys=True).encode()).hexdigest()
                if key not in references:jobs.append({**item,'id':key})
                references.setdefault(key,[]).append(item)
    if not jobs:return
    candidates=[Path(sys.executable),ROOT/'mcp_services/anychange/.venv/Scripts/python.exe',ROOT/'mcp_services/sar_change/.venv/Scripts/python.exe']
    python=next((p for p in candidates if p.is_file() and subprocess.run([str(p),'-c','import rasterio,numpy,PIL'],capture_output=True).returncode==0),None)
    if python is None:raise RuntimeError('TIFF preview requires rasterio, numpy and Pillow in an existing service environment. Rebuild the anychange service first.')
    process=subprocess.run([str(python),str(ROOT/'scripts/test_replay_previews.py')],
        input=json.dumps({'jobs':jobs,'assets':str(assets)},ensure_ascii=True),text=True,encoding='utf-8',capture_output=True)
    if process.returncode:raise RuntimeError('Raster preview failed: '+process.stderr[-2000:])
    previews=json.loads(process.stdout)
    for key,items in references.items():
        for item in items:item.update(previews[key])


def export(summary_path=DEFAULT_SUMMARY, destination=VIEWER):
    summary_path, destination = Path(summary_path).resolve(), Path(destination).resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Rejected cases have no tool arguments. Recover their provided fixtures only
    # from an exactly matching current test question, and label that provenance.
    sys.path.insert(0,str(ROOT))
    from agent_framework.routing_evaluation import expanded_cases
    from agent_framework.multimodal_evaluation import manifest_cases
    before,after=ROOT/'Multi_change/demo_images/A.png',ROOT/'Multi_change/demo_images/B.png'
    for score in summary['cases']:
        saved=json.loads(Path(score['record']).read_text(encoding='utf-8'))
        for invocation in saved.get('invocations',[]):
            arguments=invocation.get('arguments',{})
            if arguments.get('image_before') and arguments.get('image_after'):
                before,after=Path(arguments['image_before']),Path(arguments['image_after']);break
        else:continue
        break
    definitions={x['id']:x for x in expanded_cases(ROOT,before,after)+manifest_cases(ROOT,before,after)}
    destination.mkdir(parents=True, exist_ok=True)
    assets = destination / "assets"
    assets.mkdir(exist_ok=True)

    def copy_asset(filename):
        path = Path(filename).resolve()
        # Serve only explicitly referenced evidence within this project.
        if not path.is_relative_to(ROOT) or not path.is_file():
            return None
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".json", ".csv", ".txt"}:
            return None
        if path.stat().st_size > 12 * 1024 * 1024:
            return None
        name = hashlib.sha256(str(path).encode()).hexdigest()[:20] + path.suffix.lower()
        target = assets / name
        if path.suffix.lower() == ".json":
            try:
                target.write_text(json.dumps(clean(json.loads(path.read_text(encoding="utf-8"))), ensure_ascii=False, indent=2), encoding="utf-8")
            except (ValueError, UnicodeError):
                return None
        elif path.suffix.lower() in {".csv", ".txt"}:
            target.write_text(clean(path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        else:
            shutil.copyfile(path, target)
        return "assets/" + name

    cases = []
    for index, score in enumerate(summary["cases"]):
        record_path = Path(score["record"]).resolve()
        if not record_path.is_relative_to(ROOT):
            raise ValueError("Record outside project: " + str(record_path))
        record = clean(json.loads(record_path.read_text(encoding="utf-8")))
        title, group, algorithm = CASES.get(score["case"], (score["case"], "其他", ""))
        question = next((m.get("content", "") for m in record.get("history", []) if m.get("role") == "user"), "原记录未保存用户问题")
        invocations = list(record.get("invocations", []))
        matched = set()
        calls, artifacts, inputs = [], [], []
        for event in record.get("events", []):
            invocation = None
            for i, item in enumerate(invocations):
                if i not in matched and item.get("tool") == event.get("tool") and item.get("arguments") == event.get("arguments"):
                    invocation = item
                    matched.add(i)
                    break
            calls.append({**event, "result": invocation.get("result") if invocation else None,
                          "ok": invocation.get("ok", False) if invocation else False})
        # Preserve invocations even if an older log omitted the event wrapper.
        calls.extend({**item, "state": "SUCCESS" if item.get("ok") else "ERROR"} for i,item in enumerate(invocations) if i not in matched)
        for item in invocations:
            for key in ("image_before", "image_after", "analysis_manifest"):
                path = item.get("arguments", {}).get(key)
                if path and not any(x["path"] == path for x in inputs):
                    inputs.append({"kind": key, "path": path, "url": copy_asset(path)})
                if path and key=='analysis_manifest':
                    for entry in manifest_inputs(path):
                        if not any(x['path']==entry['path'] for x in inputs):
                            inputs.append({**entry,'url':copy_asset(entry['path'])})
            for artifact in (item.get("result") or {}).get("artifacts", []):
                if artifact.get("path") and not any(x["path"] == artifact["path"] for x in artifacts):
                    artifacts.append({**artifact, "url": copy_asset(artifact["path"])})
        input_origin='tool_arguments'
        definition=definitions.get(score['case'])
        if not inputs and definition and definition['question']==question:
            input_origin='current_test_definition'
            for key,value in definition['inputs'].items():
                if key not in {'image_before','image_after','analysis_manifest','initialization_manifest','update_manifest'}:continue
                path=Path(value).resolve()
                if not path.is_relative_to(ROOT) or not path.is_file():continue
                inputs.append({'kind':key,'path':str(path),'url':copy_asset(path)})
                if key.endswith('manifest'):
                    for entry in manifest_inputs(path):
                        if not any(x['path']==entry['path'] for x in inputs):inputs.append({**entry,'url':copy_asset(entry['path'])})
        history = [m for m in record.get("history", []) if m.get("role") in {"user", "assistant"}
                   or (m.get("role") == "system" and str(m.get("content", "")).startswith("Response:"))]
        cases.append({"id": score["case"], "number": index + 1, "title": title, "group": group,
                      "algorithm": algorithm, "question": question, "response": record.get("response", ""),
                      "status": record.get("status"), "strict_passed": score.get("strict_passed", False),
                      "execution_passed": score.get("execution_passed", False),
                      "reused_checkpoint": score.get("reused_checkpoint", False),
                      "successful_tool_calls": record.get("successful_tool_calls", 0),
                      "tool_attempts": record.get("tool_attempts", len(calls)), "calls": calls,
                      "inputs": inputs, "artifacts": artifacts, "history": history,
                      "input_origin": input_origin,
                      "record_path": str(record_path), "record_url": copy_asset(record_path),
                      "record_run": record_path.parents[1].name})
    add_raster_previews(cases,assets)
    coverage_path = summary_path.parent / "coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.exists() else {}
    payload = {"title": "Change-Agent 测试问答回放", "model": summary.get("model", "未记录"),
               "suite": summary.get("suite"), "source_summary": str(summary_path),
               "services": summary.get("services", []), "coverage": coverage, "cases": cases,
               "notice": "已有真实测试的只读回放，不会发起新的模型请求。30/30 为多轮开发验收累计结果，含断点复用；不代表真实场景检测精度。多数非 RGB 测试使用合成或受控数据。"}
    serialized = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (destination / "data.js").write_text("window.REPLAY_DATA = " + serialized + ";\n", encoding="utf-8")
    return {"cases": len(cases), "tools": len({x["tool"] for c in cases for x in c["calls"] if x.get("ok")}),
            "assets": len(list(assets.iterdir())), "destination": str(destination)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    print(json.dumps(export(args.summary), ensure_ascii=False))
