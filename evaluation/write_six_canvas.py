"""Create one self-contained six-model Canvas from the verified report JSON.

The report verifier must run first.  This exporter makes no inferences, executes
no detectors and never changes the original four-model canvas or its evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .core import ROOT, digest_json, read_json

MODELS = ("ddpm_cd", "changeformer", "bit", "tinycd", "snunet", "mci")
TRANSFORMS = ("shift_4_4", "blur_1_5", "noise_10")
FROZEN_PROTOCOL_SHA = "daf1b124777a53c577f79d8c64466784d8782ca808a5600957d2326abd6f179f"

TEMPLATE = r'''import { Stack, Row, Grid, H1, H2, Text, Table, BarChart, Select, Stat, Divider, useCanvasState, useHostTheme } from "cursor/canvas";

const DATA = __DATA__;
const NAMES: Record<string,string> = {ddpm_cd:"DDPM-CD", changeformer:"ChangeFormer", bit:"BIT", tinycd:"TinyCD", snunet:"SNUNet-CD C16", mci:"MCI"};
const CONDITIONS: Record<string,string> = {clean60:"原图：同一60对", shift_4_4:"B错位：右4 / 下4像素", blur_1_5:"B模糊：Gaussian radius 1.5", noise_10:"B噪声：RGB高斯σ10"};
const fmt = (v: number, digits=2) => v.toFixed(digits);
const integer = (v: number) => v.toLocaleString("en-US");

export default function SixModelSuitability() {
  const theme = useHostTheme();
  const [condition, setCondition] = useCanvasState("six-model-20261123-condition", "shift_4_4");
  const selected = CONDITIONS[condition] ? condition : "shift_4_4";
  const mci = DATA.clean.find(r => r.model === "mci")!;
  const selectedRows = DATA.stress.filter(r => r.transform === (selected === "clean60" ? "shift_4_4" : selected));
  const audit = DATA.cost_audit_window;
  const muted = {fontSize:12, color:theme.text.secondary, lineHeight:1.7};
  return <Stack gap={24} style={{padding:24, maxWidth:1120, margin:"0 auto", color:theme.text.primary}}>
    <Stack gap={8}>
      <Text style={muted}>场景C · 遥感建筑变化自适应复核 · 六模型统一协议</Text>
      <H1>MCI 基线已加入六模型评估</H1>
      <Text>补齐原始 Change-Agent 感知模型 MCI 的完整精度和扰动测试；六个模型在本轮共同窗口重新计时。</Text>
      <Text style={muted}>配置：当前仓库 MCI 与既有 LEVIR-MCI 权重，RGB 原生 256×256。三类 argmax 后仅类别2为建筑正类；0背景、1道路均按建筑负类计分。</Text>
    </Stack>
    <Grid columns={3} gap={20}>
      <Stat value={`${fmt(mci.iou*100)}%`} label="MCI · 建筑前景 IoU" tone="info"/>
      <Stat value={`${fmt(mci.f1*100)}%`} label="MCI · 建筑前景 F1"/>
      <Stat value={`${fmt(mci.mean_ms)} ms`} label="MCI · 同60对平均detect耗时"/>
    </Grid>
    <div style={{padding:14, background:theme.fill.tertiary, fontSize:13, lineHeight:1.8}}>
      本批结果说明这些固定权重在当前 LEVIR-MCI 建筑变化任务上的表现。测试集与权重训练数据的样本或地理重叠未排除；这些数字不能证明独立域外泛化，也不能证明 Agent 调度的实际收益。
    </div>
    <Text style={muted}>六模型主表测 MCI 原始 detect 路径，保留 encoder_trans 的 caption-neck，不调用 decoder.sample、不写可视化。描述工具额外调用耗时单列完整报告附录。当前源码所需参数无缺失，权重额外942个 encoder_trans 键按原 predict.py 兼容行为忽略；这不是裁剪后的纯检测网络或论文三类 MIoU/Caption 质量指标复现。</Text>
    <Stack gap={10}>
      <H2>完整测试集：1,929对的建筑变化精度</H2>
      <Table headers={["模型", "IoU %", "F1 %", "Precision %", "Recall %"]}
        columnAlign={["left","right","right","right","right"]}
        rowTone={DATA.clean.map(r=>r.model === "mci" ? "info" : undefined)}
        rows={DATA.clean.map(r=>[NAMES[r.model],fmt(r.iou*100),fmt(r.f1*100),fmt(r.precision*100),fmt(r.recall*100)])}/>
      <Text style={muted}>来源：官方固定 test 列表的全部 1,929 对；878 对含建筑变化，953 对无标注变化，98 对仅道路变化。先累计像素 TP/FP/FN/TN 再计算指标。GT 的 255 为建筑正类，128 道路与 0 背景为负类；这里是建筑前景 IoU，非 MIoU 或逐图平均 IoU。</Text>
      <Text style={muted}>旧五模型准确率证据按原样保留，本次补跑 MCI；各模型保持与权重匹配的原生预处理，无阈值搜索、后处理或测试标签调参。</Text>
    </Stack>
    <Stack gap={10}>
      <H2>成本：六模型同一轮分层60对短测</H2>
      <Table headers={["模型", "平均 ms/对", "中位 ms/对", "P95 ms/对", "GPU峰值 allocated MiB", "加载 s"]}
        columnAlign={["left","right","right","right","right","right"]}
        rowTone={DATA.clean.map(r=>r.model === "mci" ? "info" : undefined)}
        rows={DATA.clean.map(r=>[NAMES[r.model],fmt(r.mean_ms),fmt(r.median_ms),fmt(r.p95_ms),fmt(r.cost_peak_allocated_mib),fmt(r.cost_load_seconds)])}/>
      <Text style={muted}>来源：{audit.local_date}（{audit.timezone}），RTX 4060 Laptop；每组前20对，共60对，保持官方列表顺序。所有模型独立进程串行运行、FP32、batch1、2 CPU线程、预热3次；逐次 CUDA 同步。未删除耗时离群点，60对预测均与对应全量测试逐像素一致。</Text>
      <Text style={muted}>detect 耗时包含读图、校验、预处理、网络推理及 CPU mask；排除模型加载、标签、指标、保存和 LLM。各适配器校验成本可能不同，因此不是纯网络速度排名。GPU峰值为本轮短测 Torch allocated，包含已加载模型；MCI 包含未调用的描述 decoder 驻留；不是整机显存，未测 CPU-only 性能或整机 CPU/RAM 占用。分层60对不能代表完整1,929对的耗时分布。</Text>
    </Stack>
    <Divider/>
    <Stack gap={12}>
      <Row justify="space-between" align="center" wrap>
        <H2>切换质量条件：同60对的建筑 IoU</H2>
        <Select value={selected} onChange={setCondition} options={Object.entries(CONDITIONS).map(([value,label])=>({value,label}))}/>
      </Row>
      <Text style={{fontSize:13}}>同一组60对只改变变化后图像 B；A 与原场景 GT 保持不变。平移、模糊、噪声各60对，共180次新增推理/模型。</Text>
      <Text style={muted}>纵轴：建筑前景 IoU（%）；横轴：模型；{selected === "clean60" ? "单系列为同60对原图" : `图例：原图同60对 / ${CONDITIONS[selected]}`}</Text>
      <BarChart categories={selectedRows.map(r=>NAMES[r.model])} series={selected === "clean60" ? [
          {name:"原图同60对", data:selectedRows.map(r=>r.clean_matched_iou*100), tone:"neutral"}
        ] : [
          {name:"原图同60对", data:selectedRows.map(r=>r.clean_matched_iou*100), tone:"neutral"},
          {name:CONDITIONS[selected], data:selectedRows.map(r=>r.iou*100), tone:"info"}
        ]} height={290} valueSuffix="%"/>
      <Table headers={["模型", "原图同60对 IoU %", "当前条件 IoU %", "相对原图变化 pp"]}
        columnAlign={["left","right","right","right"]}
        rowTone={selectedRows.map(r=>r.model === "mci" ? "info" : undefined)}
        rows={selectedRows.map(r=>[NAMES[r.model],fmt(r.clean_matched_iou*100),fmt((selected === "clean60" ? r.clean_matched_iou : r.iou)*100),fmt(selected === "clean60" ? 0 : r.iou_delta_pp)])}/>
      <Text style={muted}>来源：固定协议的分层60对，均为同一批文件。平移右4/下4像素并复制边缘；模糊为 PIL GaussianBlur radius=1.5；噪声为固定种子 RGB 高斯 σ=10 灰度级。差值单位 pp 为百分点。此压力测试是描述性证据，不能当作总体扰动分布或据此训练路由策略。</Text>
    </Stack>
    <Stack gap={10}>
      <H2>建筑负样本：误报负担</H2>
      <Table headers={["模型", "任意误报图 / 负样本图", "负样本 FP 像素率 %"]}
        columnAlign={["left","right","right"]}
        rowTone={DATA.clean.map(r=>r.model === "mci" ? "info" : undefined)}
        rows={DATA.clean.map(r=>[NAMES[r.model],`${r.no_building_any_fp_images} / ${r.no_building_images}`,fmt(r.no_building_fp_pixel_rate*100,4)])}/>
      <Text style={muted}>来源：完整测试集的953对无标注变化 + 98对仅道路变化，共1,051对建筑负样本。“任意误报”指至少1个建筑预测正像素，不等同业务报警阈值；真实场景也可能存在未标注变化。</Text>
    </Stack>
    <Stack gap={10}>
      <H2>MCI 与其他模型的互补性</H2>
      <Text style={{fontSize:13}}>把其他模型当基线，统计 MCI 能纠正其漏检的建筑像素，同时统计新增误报。两项需要一起看。</Text>
      <Table headers={["基线模型", "MCI纠正漏检 像素", "MCI新增误报 像素", "两模型共同漏检 像素", "两次调用均时和 ms"]}
        columnAlign={["left","right","right","right","right"]}
        rows={DATA.mci_complementarity.map(r=>[NAMES[r.base_model],integer(r.mci_corrects_base_fn_pixels),integer(r.mci_adds_fp_pixels),integer(r.shared_fn_pixels),fmt(r.summed_audit_mean_ms)])}/>
      <Text style={muted}>来源：同一完整1,929对的预测与GT事后比较。纠正漏检指基线 FN 且 MCI TP；新增误报指基线 TN 且 MCI FP。两次调用均时和仅为单独短测均值的相加，未实测缓存、并行或完整 Agent 流程。</Text>
      <Text style={muted}>互补像素需要 GT 才能识别；它们不是部署时可直接获得的选择信号，也不是已实现的路由增益。完整报告另保存固定 OR/AND 诊断及逐图证据。</Text>
    </Stack>
    <Divider/>
    <Stack gap={8}>
      <H2>这些结果支持什么</H2>
      <Text>可以将当前精度、误报、成本和受扰退化作为算法能力画像的证据。下一步应在独立开发数据上设计质量或分歧触发条件，再用保留测试集对比固定流程、规则调度和 Agent，计入每次额外调用成本。</Text>
      <Text style={muted}>本次完成模型层面的统一评估；没有将测试 GT 用于运行时择优，没有新增训练，也没有通过这些数字宣称 Agent 已优于固定流程。</Text>
    </Stack>
    <Stack gap={4}>
      <Text style={{fontSize:11,color:theme.text.tertiary}}>协议 SHA256：{DATA.protocol_sha256}</Text>
      <Text style={{fontSize:11,color:theme.text.tertiary}}>成本批次：{audit.audit_id} · UTC {audit.started_utc} — {audit.finished_utc}</Text>
      <Text style={{fontSize:11,color:theme.text.tertiary}}>来源：reports/six-model-suitability-20261123/results.json · 报告摘要 SHA256 {DATA.report_digest}</Text>
    </Stack>
  </Stack>;
}
'''


def canvas_data(source):
    """Refuse incomplete or nonfinite artifacts instead of rendering placeholders."""
    if source.get("mci_deployment", {}).get("profile") != "mci_original_full_resident":
        raise ValueError("MCI canvas requires the original full-resident deployment")
    if source.get("protocol_sha256") != FROZEN_PROTOCOL_SHA:
        raise ValueError("Unexpected protocol; use the verified six-model report")
    clean = source["clean"]
    stress = source["stress"]
    pairs = source["mci_complementarity"]
    if [row["model"] for row in clean] != list(MODELS):
        raise ValueError("Expected six complete models in frozen display order")
    for row in clean:
        if row["image_count"] != 1929 or row["cost_pairs"] != 60:
            raise ValueError("Canvas requires full accuracy and matched60 cost results")
        for key in ("iou", "f1", "precision", "recall", "mean_ms", "median_ms", "p95_ms",
                    "cost_peak_allocated_mib", "cost_load_seconds", "no_building_fp_pixel_rate"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError("Invalid metric: " + key)
    if len(stress) != 18:
        raise ValueError("Expected three transforms per model")
    for transform in TRANSFORMS:
        selected = [r for r in stress if r["transform"] == transform]
        if [r["model"] for r in selected] != list(MODELS) or any(r["image_count"] != 60 for r in selected):
            raise ValueError("Incomplete stress condition: " + transform)
        for row in selected:
            if any(not math.isfinite(row[k]) for k in ("iou", "clean_matched_iou", "iou_delta_pp")):
                raise ValueError("Invalid stress metric")
    if ([r["base_model"] for r in pairs] != list(MODELS[:-1])
            or any(r["candidate_model"] != "mci" for r in pairs)):
        raise ValueError("Expected five MCI directed complementarity results")
    window = source["cost_audit_window"]
    if window["pairs_per_model"] != 60 or not window["audit_id"]:
        raise ValueError("Missing common fresh cost audit")
    keys = ("clean", "stress", "mci_complementarity", "cost_audit_window", "protocol_sha256")
    data = {key: source[key] for key in keys}
    # Keep the embedded artifact small: diagnostic case tables remain in HTML/JSON.
    data["mci_complementarity"] = [{k: row[k] for k in (
        "base_model", "candidate_model", "mci_corrects_base_fn_pixels", "mci_adds_fp_pixels",
        "shared_fn_pixels", "summed_audit_mean_ms")} for row in pairs]
    data["report_digest"] = digest_json(source)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "reports/six-model-suitability-20261123/results.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = canvas_data(read_json(args.results))
    rendered = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    args.output.write_text(rendered, encoding="utf-8")
    print(str(args.output.resolve()))


if __name__ == "__main__":
    main()
