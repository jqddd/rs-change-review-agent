"""Embed verified numerical results in one standalone Codex Canvas file."""
import argparse
import json
from pathlib import Path

from .core import ROOT, read_json

TEMPLATE = r'''import { Stack, Row, Grid, H1, H2, Text, Table, BarChart, Select, Stat, useCanvasState, useHostTheme } from "cursor/canvas";

const DATA = __DATA__;
const NAMES: Record<string,string> = {ddpm_cd:"DDPM-CD", changeformer:"ChangeFormer", bit:"BIT", tinycd:"TinyCD"};
const TRANSFORMS: Record<string,string> = {shift_4_4:"B错位：右4 / 下4像素", blur_1_5:"B模糊：Gaussian radius1.5", noise_10:"B噪声：RGB高斯σ10"};
const f = (v: number | null, digits=2) => v === null ? "—" : v.toFixed(digits);

export default function ModelSuitability() {
  const theme = useHostTheme();
  const [transform, setTransform] = useCanvasState("four-model-stress-transform", "shift_4_4");
  const currentTransform = TRANSFORMS[transform] ? transform : "shift_4_4";
  const clean = DATA.clean;
  const stress = DATA.stress.filter(r => r.transform === currentTransform);
  const best = clean.reduce((a,b) => a.iou > b.iou ? a : b);
  const fastest = clean.reduce((a,b) => a.mean_ms < b.mean_ms ? a : b);
  const chartNames = clean.map(r => NAMES[r.model]);
  return <Stack gap={24} style={{padding:24,maxWidth:1120,margin:"0 auto",color:theme.text.primary}}>
    <Stack gap={8}>
      <Text style={{color:theme.text.secondary,fontSize:12}}>场景C · 遥感建筑变化自适应复核 · 2026-11-22—23</Text>
      <H1>四模型场景适用性评估</H1>
      <Text>统一测试列表、建筑类别和运行口径，比较精度、误报、推理成本与受扰退化。</Text>
      <div style={{background:theme.fill.tertiary,padding:14,fontSize:13,lineHeight:1.7}}>
        这是当前LEVIR-MCI任务的实测适用性分析。训练/地理样本重叠未排除；不能据此证明独立域外泛化或Agent调度收益。各模型均使用已固定的LEVIR权重，未调阈值或训练。
      </div>
    </Stack>
    <Grid columns={3} gap={20}>
      <Stat value="1,929对" label="完整测试集 · 原生RGB 256×256"/>
      <Stat value={NAMES[best.model]} label={`本次最高建筑IoU ${f(best.iou*100)}%`}/>
      <Stat value={`${f(fastest.mean_ms)} ms`} label={`最低平均detect耗时 · ${NAMES[fastest.model]}`}/>
    </Grid>
    <Stack gap={10}>
      <H2>建筑前景精度与运行成本</H2>
      <Table headers={["模型","IoU %","F1 %","Precision %","Recall %","均时 ms","P95 ms","显存 MiB"]}
        rows={clean.map(r=>[NAMES[r.model],f(r.iou*100),f(r.f1*100),f(r.precision*100),f(r.recall*100),f(r.mean_ms),f(r.p95_ms),f(r.peak_allocated_mib)])}/>
      <Text style={{fontSize:12,color:theme.text.secondary}}>来源：本地完整测试集1929对；先累计TP/FP/FN/TN再计算前景指标。255建筑为正类，128道路与0背景为负类。不是逐图平均IoU或MIoU。</Text>
    </Stack>
    <Grid columns={2} gap={24}>
      <Stack gap={8}>
        <H2>建筑IoU（完整测试集）</H2>
        <Text style={{fontSize:12}}>纵轴：IoU（%）；横轴：模型</Text>
        <BarChart categories={chartNames} series={[{name:"建筑IoU",data:clean.map(r=>r.iou*100),tone:"info"}]} height={250} valueSuffix="%"/>
      </Stack>
      <Stack gap={8}>
        <H2>平均detect耗时（连续60对短测）</H2>
        <Text style={{fontSize:12}}>纵轴：毫秒/对；横轴：模型</Text>
        <BarChart categories={chartNames} series={[{name:"平均耗时",data:clean.map(r=>r.mean_ms),tone:"neutral"}]} height={250} valueSuffix=" ms"/>
      </Stack>
    </Grid>
    <Text style={{fontSize:12,color:theme.text.secondary}}>来源：2026-11-22—23本机RTX 4060 Laptop；FP32、batch1、2 CPU线程、3次预热、GPU串行且逐次同步。耗时为相同60对原图单轮连续短测，未删除离群点；预测与全量测试一致。DDPM全量有一对异常等待2661.44秒，全量原始耗时另存。计时含读图/预处理/推理/CPU mask，排除加载/标签/落盘/LLM。显存为全量Torch峰值allocated，非系统总显存。</Text>
    <Stack gap={10}>
      <H2>建筑负样本误报</H2>
      <Table headers={["模型","任意误报图 / 1051","负样本FP像素率 %"]}
        rows={clean.map(r=>[NAMES[r.model],`${r.no_building_any_fp_images} / ${r.no_building_images}`,f(r.no_building_fp_pixel_rate*100,4)])}/>
      <Text style={{fontSize:12,color:theme.text.secondary}}>953张无标注变化 + 98张仅道路变化。任意误报图指至少1个建筑预测正像素，不是业务报警阈值；可能存在未标注变化。</Text>
    </Stack>
    <Stack gap={12}>
      <Row justify="space-between" wrap>
        <H2>受控质量扰动：与相同60张原图比较</H2>
        <Select value={currentTransform} onChange={setTransform} options={Object.entries(TRANSFORMS).map(([value,label])=>({value,label}))}/>
      </Row>
      <Text style={{fontSize:13}}>按官方列表每组前20张构成固定60张；A与原场景GT不变，仅改变B。三种变换共180次新增推理/模型。这是描述性压力测试，样本不能代表总体扰动分布。</Text>
      <Text style={{fontSize:12}}>纵轴：建筑IoU（%）；横轴：模型；图例：原图同60张 / {TRANSFORMS[currentTransform]}</Text>
      <BarChart categories={stress.map(r=>NAMES[r.model])} series={[
        {name:"原图同60张",data:stress.map(r=>r.clean_matched_iou*100),tone:"neutral"},
        {name:TRANSFORMS[currentTransform],data:stress.map(r=>r.iou*100),tone:"info"}]} height={290} valueSuffix="%"/>
      <Table headers={["模型","同60张原图IoU %","受扰IoU %","IoU变化 pp","受扰F1 %"]}
        rows={stress.map(r=>[NAMES[r.model],f(r.clean_matched_iou*100),f(r.iou*100),f(r.iou_delta_pp),f(r.f1*100)])}/>
      <Text style={{fontSize:12,color:theme.text.secondary}}>来源：同一协议固定60对；平移边缘复制，模糊PIL GaussianBlur，噪声为固定种子的RGB高斯σ10灰度级。未使用结果选择模型或调参。</Text>
    </Stack>
    <Stack gap={10}>
      <H2>结果如何用于后续Agent</H2>
      <Text>将这些实测精度、成本和质量退化记录为算法能力证据，再用独立开发集设计触发条件和选择策略。模型分歧只能作为复核线索；最高单模型分数不能自动证明多算法调度有收益。</Text>
      <Text>本次保留逐图预测、互补性与固定OR/AND诊断。GT事后择优仅用于分析；部署时拿不到GT，不能将其写成Agent性能。下一阶段需在独立保留集与固定流程、规则调度比较，并计入每次额外算法调用成本。</Text>
    </Stack>
    <Text style={{fontSize:12,color:theme.text.tertiary}}>协议SHA256：{DATA.protocol_sha256} · 全部原始结果和复跑脚本随本次报告交付。</Text>
  </Stack>;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "reports/model-suitability-20261122/results.json")
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    source = read_json(args.results)
    data = {key: source[key] for key in ("clean", "stress", "protocol_sha256")}
    if len(data["clean"]) != 4 or len(data["stress"]) != 12:
        raise ValueError("Refusing an incomplete canvas")
    text = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    args.target.write_text(text, encoding="utf-8")
    print(str(args.target.resolve()))


if __name__ == "__main__":
    main()
