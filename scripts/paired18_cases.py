"""Paired scenario tests. Reference labels never enter either policy or MCP."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.adaptive import sha, POINT, UPDATE
from scripts.compare_task18_policies import DEFAULTS

DATA = ROOT / 'RS-Dataset'
OUT = ROOT / 'outputs/paired18-v2'
REPORT = ROOT / 'reports/paired18-v2'
MODEL = 'deepseek-flash'
LIMIT = 6
QUESTIONS = [
    ('标出两次航空摄影中建筑发生变化的像素，给二值图。','村里在翻建，帮我查查哪些房屋的轮廓变了，宁可多报一点也尽量别漏。'),
    ('请画出道路变化掩膜，保留原始分辨率。','这次只核查交通线路，哪里新铺了路或者原来的路消失了？给出变化候选即可。'),
    ('把混合地物发生变化的地方合并成一个二值图。','请把水面、房子和植被等各种地物的改动合在一张黑白图里，类别不用分开。'),
    ('请在变化区给出前后语义地类图和地类转换。','我想看哪些地方从什么用地变成什么用地，请把前后分类及转移图一起给我。'),
    ('给出森林覆盖变化的像素掩膜。','林业部门想找树冠覆盖范围出现增减的斑块，给一张候选图。'),
    ('用多期地表覆盖概率找持续的耕地转建设用地。','这些逐期分类概率里，原来种庄稼后来持续变成建成区的地块在哪？'),
    ('请从已有历史记录初始化农田单像元在线监测，保存状态。','这块田有历史和追加的观测，请先建监测状态，再将新观测递推进去，保留两个版本。'),
    ('从同轨雷达影像中结合坡度和已有水体掩膜筛查洪水新增淹没区。','用同轨后向散射和坡度、常年水面、灾前水面，找暴雨后刚被水覆盖的地方。'),
    ('计算火烧前后近红外和短波红外的 dNBR，给出烧迹候选。','山火过后要查受影响范围，请给出前后归一化燃烧指数之差以及候选区。'),
    ('请结合影像和地形提取新增滑坡位置。','山坡上哪些地方刚发生了岩土滑移？请结合坡度、高程和双期反射率圈出候选。'),
    ('灾后建筑毁损分几级？请输出定位图和等级图。','这次灾害后，请把房子的位置和破坏程度分级画出来。'),
    ('比较同轨同极化 SAR 的一般变化，输出二值候选。','两景同一轨道的雷达后向散射已经定标，请标出整体差异，不限定地物类型。'),
    ('请执行光学与 SAR 异构影像变化提取。','第一期是可见光，第二期是微波雷达，两种成像方式之间有哪些地表改变？'),
    ('请利用十三波段 Sentinel-2 L1C 检测城市变化。','城镇扩张调查需要城市专用的变化图，两期哨兵二号 L1C 的全部 13 个通道都保留了。'),
    ('请做高光谱变化向量分析，给出幅度和候选图。','这些反射率立方体带每个窄带的波长和半高宽，请计算前后光谱向量差的长度并阈值化。'),
    ('请拟合单点历史序列的季节变化，找出断点与分段。','请回头分析这个像元多年的密集光学观测，找出扣除季节波动后趋势突变的日期和各段。'),
    ('两期点云已经配准，请提供考虑误差的显著三维变化距离。','两次激光扫描中哪些点的位移超出了配准误差和表面粗糙度造成的波动？需要统计显著性。'),
    ('请对这两期影像自动生成开放类别的变化对象候选。','我在后一期图上点了一下，只查该位置所对应物体的变化区域，坐标在清单里。'),
]


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(p)


def relative(p):
    return p.relative_to(ROOT).as_posix()


def rgb(i, j):
    if i == 1:
        f = DATA/'building-balanced-v1'
        x = read(f/'test/inputs.json')[j]
        return f/x['before'], f/x['after'], f/'test/labels'/(x['id']+'-label.png')
    if i == 2:
        sys.path.append(str(ROOT/'mcp_services/domain_review/.venv/Lib/site-packages'))
        from PIL import Image
        name = ('85','119')[j]
        f = DATA/'RB-SCD/dataset_samples'
        paths = []
        for role in ('T1','T2'):
            dest = OUT/'converted'/f'{name}-{role}.png'
            dest.parent.mkdir(exist_ok=True,parents=True)
            with Image.open(f/role/(name+'.tif')) as im:
                if not dest.exists():
                    im.save(dest)
                with Image.open(dest) as png:
                    assert im.mode == png.mode == 'RGB' and im.tobytes() == png.tobytes()
            paths.append(dest)
        return *paths, f/'Label'/(name+'.tif')
    if i in (3,4):
        f = DATA/('SYSU-CD/annotated-test-192' if i == 3 else 'SECOND/annotated-test-32')
        stem = sorted(f.glob('*-before.png'))[j].name.removesuffix('-before.png')
        return tuple(f/f'{stem}-{role}.png' for role in ('before','after','label' if i == 3 else 'binary'))
    f = DATA/'Forest-Change/prepared-test'
    return tuple(f/role/f'test_{j+2:06d}.png' for role in ('A','B','label'))


def build():
    jobs = {}
    for i, qs in enumerate(QUESTIONS,1):
        t = f'T{i:02d}'
        folder = DATA/'mcp-smoke'/t.lower()
        for j, q in enumerate(qs):
            label = None
            expected = [DEFAULTS[t]]
            if i <= 5:
                a,b,label = rgb(i,j)
                args = dict(before=relative(a),after=relative(b),confirm_alignment=True)
            elif i == 7:
                args = dict(manifest=relative(folder/'manifest.json'))
                if j:
                    args['update'] = relative(folder/'update_manifest.json')
                    expected.append(UPDATE)
            elif i == 18 and j:
                args = dict(manifest=relative(folder/'point_manifest.json'))
                expected = [POINT]
            else:
                args = dict(manifest=relative(folder/'analysis_manifest.json'))
            jobs[t+'ab'[j]] = dict(task=t,question=q,args=args,expected=expected,
                truth=relative(label) if label else None)
    for i,q,params in [
        (1,'我只传了前一张图，能给我建筑变化掩膜吗？',{'before':jobs['T01a']['args']['before']}),
        (2,'这对图还没核实对齐，请直接检测道路变化。',dict(jobs['T02a']['args'],confirm_alignment=False)),
        (4,'用这对原生256图给出语义地类转换图，不能改尺寸。',jobs['T03a']['args']),
        (5,'森林中树种具体从哪种换成哪种？必须按树种输出。',jobs['T05a']['args']),
        (7,'仅有新观测，缺少在线监测状态，想直接递推更新。',{'update':jobs['T07b']['args']['update']}),
        (8,'仅凭这两张普通彩照能做同轨 SAR 洪水淹没分析吗？',jobs['T01b']['args']),
        (9,'我只有普通RGB航片，请计算火烧迹地的双期燃烧指数差。',jobs['T02a']['args']),
        (17,'从两期点云精确计算每一栋建筑的拆除体积，只要逐栋立方米数。',jobs['T17a']['args']),
        (18,'请只返回指定点所对应物体的变化候选，我还没有提交坐标。',jobs['T18a']['args']),
    ]:
        t=f'T{i:02d}'
        jobs[t+'n']=dict(task=t,question=q,args=params,expected=[],truth=None)
    files=set()
    for j in jobs.values():
        for p in [*j['args'].values(),j['truth']]:
            if not isinstance(p,str):
                continue
            files.add(p)
            if p.endswith('.json'):
                files.update(relative(f) for f in (ROOT/p).parent.rglob('*') if f.is_file())
    assert len(jobs)==45 and len(set(j['question'] for j in jobs.values()))==45
    return dict(jobs=jobs,files={p:sha(ROOT/p) for p in sorted(files)},model=MODEL,budget=LIMIT)


if __name__=='__main__':
    plan=build()
    path=REPORT/'cases.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Changed cases')
    save(path,plan)
    print(len(plan['jobs']),len(plan['files']),sha(path))
