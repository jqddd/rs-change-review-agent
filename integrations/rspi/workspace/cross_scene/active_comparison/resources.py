"""Read-only audit of protected jobs with RSPi receipts. No credentials, processes or service calls."""
from pathlib import Path
import sys,csv,collections,statistics,json,hashlib
from datetime import datetime
HERE=Path(__file__).resolve().parent
D=HERE.parent
MC=D/'memory_control'
NAMES={'dsmix':'九类 DeepSeek','dsbase':'新图原提示 DeepSeek','joinedrule':'九类同序规则',
    'rules-plain':'18 类技术问法','rules-informal':'18 类口语','rules-context':'18 类背景描述',
    'reuse-fresh':'五类复用','reuse-mixed':'九类复用'}
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def verify(ok,msg):
    if not ok:raise ValueError(msg)
def parse(f):return [json.loads(line)for line in f.read_bytes().splitlines(keepends=True)if line.endswith(b'\n')]
def batch(job):
    base=('reuse'if job.startswith('reuse-')else 'wording'if job.startswith('rules-')else None)
    if base:
        f=D/base/'evidence'/('receipt-'+job+'.json')
        if not f.exists():return
        ws=load(f)
        root=(D/'reuse'if base=='reuse'else D)/'runs'/ws['batch']
        log=f.parent/(ws['batch']+'.jsonl')
        n=len(load(root/('closed.json'if base=='reuse'else 'transport.json'))['receipts'])
    else:
        f=D/'logs'/('web-'+job+'.json')
        if not f.exists():return
        ws=load(f);root=D/'panels'/ws['batch']
        log=MC/'evidence'/(ws['batch']+'.jsonl')
        n=len(load(root/'closed.json')['receipts'])
    pub=load(root/'report/published.json')
    verify(pub['task']==ws['task'] and pub['batch']==ws['batch'] and sha(Path(ws['report']))==pub['reportHash'],'wrong report')
    verify(ws['method']=='RSPi WebSocket' and any(x['type']=='rspi-report'for x in ws['frames']),'wrong workbench event')
    rows=parse(log)
    verify(rows[0]['start']==job and rows[-1]['exit']==0 and not any(z.get('stop')for z in rows),'evidence is partial')
    limits=rows[0]['limits'];end=rows[-1];initial=rows[0]['system']
    verify(initial['pressure']==1 and initial['swap_mib']<=limits['start_swap_mib'],'preflight')
    verify(0<end['peak_group_mib']<=limits['group_mib']and 0<end['peak_process_mib']<=limits['process_mib'],'peak')
    verify(max(s['system']['pressure'] for s in rows)<=2 and end['max_swap_mib']<=min(limits['swap_abs_mib'],initial['swap_mib']+limits['swap_delta_mib']),'system pressure exceeded')
    pauses=[z['wait']for z in rows if z.get('action')=='pressure normal']
    verify(end['pressure_events']==sum(z.get('action')=='hold next request'for z in rows),'inconsistent pressure episodes')
    verify(len(pauses)<=end['pressure_events']<=len(pauses)+1,'inconsistent recovery events')
    burn=[];released=collections.Counter()
    for logf in sorted((root/'services').glob('*/prithvi_burn.stderr.log')):
        burn.extend(json.loads(s.split('RS_MEMORY ',1)[1])for s in logf.read_text(errors='replace').splitlines()if 'RS_MEMORY 'in s)
    for p in (root/'services').glob('*/idle-releases.jsonl'):
        released.update(v['reason']for v in parse(p))
    def med(k):
        return round(statistics.median(x[k]for x in burn),1)if burn else None
    stamps=[datetime.fromisoformat(v['utc']) for v in rows]
    wall=(stamps[-1]-stamps[0]).total_seconds()
    gaps=[(b-a).total_seconds() for a,b in zip(stamps,stamps[1:]) if (b-a).total_seconds()>60]
    verify(wall>=0,'invalid run duration')
    return dict(wall_seconds=round(wall,2),clock_difference_seconds=round(wall-end['seconds'],2),
                record_gap_over_60s=len(gaps),longest_record_gap_seconds=max(gaps,default=0),job=job,name=NAMES[job],batch=ws['batch'],n=n,task=ws['task'],began=rows[0]['utc'],ended=end['utc'],
                seconds=end['seconds'],samples=end['samples'],group_mib=end['peak_group_mib'],process_mib=end['peak_process_mib'],
                warnings=end['pressure_events'],recovered=len(pauses),peak_warning_s=max(pauses,default=0),total_warning_s=round(sum(pauses),2),
                swap_start_mib=initial['swap_mib'],swap_max_mib=end['max_swap_mib'],swap_end_mib=end['system']['swap_mib'],
                burn_n=len(burn),burn_before_mib=med('before_mib'),burn_after_mib=med('after_mib'),
                idle_evictions=sum(released.values()),model_switches=released['separate-detectors'],log_sha256=sha(log),ws_sha256=sha(f))
def report():
    allrows=[r for job in NAMES if (r:=batch(job))]
    if '--complete' in sys.argv:verify(len(allrows)==len(NAMES),'not all workbench events have closed')
    if allrows:
        with (HERE/'memory.csv').open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    p=['# Mac 内存告警与后续运行','',
       '## 为什么终端显示 48.47 GB','',
       '这台 Mac 有 16 GiB 统一内存。告警当时，系统把大量内存占用列在终端名下。检查进程后，终端应用自身约占 112 MB，两个批次各自保留的火烧迹地推理进程分别显示约 23 GB 和 15 GB，均出现卡住的状态。两个进程的日志指向 Prithvi 单景火烧迹地服务。系统当时的交换区已用 44,256 MiB。截图、进程和交换区采用不同口径，时间也不同，不能相加或要求数字完全相等。','',
       '较强的证据指向两个重型任务同时驻留，以及单景模型多次载入后未及时释放的内存。没有做底层分配追踪，尚不能断言是某个框架的内存泄漏。终止对应任务后，交换区已用量一度降到约 1.36 GiB，系统压力恢复正常。没有强制退出其他办公应用。','',
       '## 对实验做了哪些调整','',
       '只在实验入口加内存控制，串行执行。每次工具返回后释放暂用对象，压力预警时暂停后续调用。同一多领域服务在更换检测器或达到连续使用次数后重新启动。检测网络、模型权重、问题与图像顺序、原验收规则和评价口径沿用登记版本。','',
       '保护程序约每 0.25 秒抽样。单进程超过 6,400 MiB、整组超过 9,600 MiB、系统压力严重或持续预警 90 秒、交换区达到设定上限时，终止相应批次。系统交换区上限取 4,096 MiB 和启动已用量再加 2,048 MiB 中的较小值。阈值只针对受保护入口，也无法约束两次采样之间的瞬时峰值。','',
       '三次较早的配置均因保护条件中止。特别是第三次运行时，原来共用进程的耕地与综合地物模型切到洪水检测器后，单进程超过上限。后来把这些进程隔离，按相同顺序从头执行，保留原始记录，中断部分不计分。','',
       '## 已登记的完整批次','']
    if allrows:
        p+=['| 任务 | 请求 | 整组峰值 GiB | 最大进程 GiB | 预警次数 | 最长已恢复预警 秒 | 交换区峰值 GiB | 进程计时 分 | 起止间隔 分 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in allrows:p.append(f"| {r['name']} | {r['n']:,} | {r['group_mib']/1024:.2f} | {r['process_mib']/1024:.2f} | {r['warnings']} | {r['peak_warning_s']:.2f} | {r['swap_max_mib']/1024:.2f} | {r['seconds']/60:.1f} | {r['wall_seconds']/60:.1f} |")
        p+=['',f"表中峰值取自 {sum(r['samples']for r in allrows):,} 次进程组抽样。交换区是全系统的值。用时包含资源等待和模型重启，API 回复又可能来自历史回执，不能据此比较不同调度的线上延迟。"]
        p+=['','进程计时读取保护器的单调时钟。起止间隔按第一条和最后一条记录的 UTC 时间计算。系统休眠或时钟变化都可能使两者有差异。正常每约 20 秒写一次状态，出现内存信号时追加记录。长间隔只表示这段时间缺少密集的日志，不能据此推断原因或补算推理时长。']
        for r in allrows:
            if r['record_gap_over_60s']:
                p+=['',f"{r['name']}有 {r['record_gap_over_60s']} 次相邻记录间隔超过一分钟，最长 {r['longest_record_gap_seconds']/60:.1f} 分钟。起止间隔比进程计时多 {r['clock_difference_seconds']/60:.1f} 分钟。"]
        for r in allrows:
            if r['burn_n']:p+=['',f"{r['name']}组记录了 {r['burn_n']} 次火烧迹地服务释放内存的过程。释放前后该进程的占用中位数分别为 {r['burn_before_mib']:,.1f} 和 {r['burn_after_mib']:,.1f} MiB。"]
        p+=['','[逐批原始统计与校验值](memory.csv)']
    else:p+=['仍在运行，完整批次通过 RSPi 回执核验后才会列入。']
    p+=['','[保护条件与版本记录](../memory_control/RESOURCE.md) · [本机查看进度](../../查看实验进度.command) · [连续推理复测](../memory_control/evidence/mcp.log)']
    (HERE/'内存与运行记录.md').write_text('\n'.join(p)+'\n')
    print('verified protected batches',len(allrows),sum(r['n'] for r in allrows))
if __name__=='__main__':report()
