"""One supervised MCP process per experiment. The child runs the sealed experiment module."""
from pathlib import Path
import argparse, hashlib, json, os, re, signal, subprocess, sys, time
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
D=HERE.parent
S=D.parent/'source'
MAC=D.parents[2]/'Change-Agent-Mac'
sys.path.insert(0,str(HERE))
from mac_pressure import one_batch,MemorySafety,total_mib,memory,tree
PLANS={
 'paired':('paired/release.json','paired',{'joinedrule','joinedbase','memoryonly','guideonly'}),
 'deepseek':('deepseek/release.json','deepseek_panel',{'dsmix','dsbase'}),
 'confirmation':('confirmation/release.json','followup',{'nextmix'}),
 'release':('release/workbench.json','gateway',{'geoall','georule'})
}
def doc(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(cond,msg):
    if not cond:raise MemorySafety(msg)
def check_release(args):
    cfg=HERE/'release.json'
    require(sha(cfg)==args.resources,'运行环境登记不匹配')
    info=doc(cfg)
    for name,h in info['files'].items():
        require(sha(Path(name))==h,'本机资源控制代码或依赖有变动')
    p,module,modes=PLANS[args.group]
    require(re.fullmatch('[0-9a-f]{16}',args.batch) and args.mode in modes,'未知工作台任务')
    require(sha(D/p)==args.sha256 and args.mode in doc(D/p)['monitoring'],'原任务登记不匹配')
    plan=D/'protocol'/(args.mode+'.job.json')
    require(sha(plan)==doc(D/p)['monitoring'][args.mode],'未登记的实验')
    require(doc(plan)['mode'] in ('rules','deepseek'),'Qwen 实验已按要求停止')
    require(Path.cwd()==S,'不在工作台目录')
    return module
def install_allocator():
    """Select only the T09 stdio entry. Tools and run_adaptive remain unaltered."""
    sys.path.insert(0,str(S))
    from mcp_services.cross_scene import live_bridge
    base=live_bridge.server_parameters
    def parameters(name,spec,device):
        params=base(name,spec,device)
        if name!='prithvi_burn':return params
        expect=MAC/'mcp_services/prithvi_burn/server.py'
        require(device=='cpu' and params.args==['-B','-u',str(expect)],'unexpected T09 launch')
        require(Path(params.command)==MAC/'work/mac-arm64/envs/prithvi_burn/bin/python','unexpected T09 interpreter')
        return params.model_copy(update={'args':['-I','-B','-u',str(HERE/'burn_entry.py')]})
    live_bridge.server_parameters=parameters
    from admission import bounded_pool
    live_bridge.Pool=bounded_pool(live_bridge.Pool)
def child(args,module):
    import runpy
    install_allocator()
    sys.argv=['mcp_services.cross_scene.'+module,'--sha256',args.sha256]
    runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)
def permitted(cur,initial,group,largest,limits,warn_for=0):
    if cur['pressure'] not in (1,2):return '系统内存压力过高'
    if cur['pressure']==2 and warn_for>=limits['warning_timeout']:return '持续预警，停止本次实验'
    if cur['swap_mib']>min(limits['swap_abs_mib'],initial['swap_mib']+limits['swap_delta_mib']):return '交换区占用超过设定值'
    if group>limits['group_mib']:return '批次内存超过设定值'
    if largest>limits['process_mib']:return '单进程内存超过设定值'
    return ''
def supervise(argv,log_path,limits,mode,quiet=False):
    """Exit on pressure or lost parent. Only this supervised, finite process tree is measured."""
    def cancel(signum,frame):raise MemorySafety('工作台已中止本轮测试')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,cancel)
    parent=os.getppid()
    def now():return datetime.now(timezone.utc).isoformat(timespec="seconds")
    with one_batch(),log_path.open('x',encoding='utf-8') as f:
        def event(**fields):
            print(json.dumps(dict(utc=now(),**fields),ensure_ascii=False),file=f,flush=True)
        initial=memory()
        event(start=mode,system=initial,limits=limits)
        require(total_mib()>=16384 and initial['pressure']==1 and initial['swap_mib']<=limits['start_swap_mib'],'系统内存暂不适合新实验')
        before=time.monotonic()
        child_proc=subprocess.Popen(argv,stdin=subprocess.DEVNULL if quiet else None)
        peak=single=sw=workers=samples=0
        last=0;warn=None;episodes=0
        try:
            while child_proc.poll() is None:
                group=tree(child_proc.pid)
                total=round(sum(group.values()),1)
                largest=max(group.values(),default=0)
                peak=max(peak,total);single=max(single,largest)
                workers=max(workers,len(group))
                cur=memory();sw=max(sw,cur['swap_mib']);samples+=1
                if cur['pressure']==2 and warn is None:
                    warn=time.monotonic();episodes+=1
                    event(action="hold next request",system=cur,group_mib=total)
                if cur["pressure"]==1 and warn is not None:
                    event(action="pressure normal",system=cur,wait=round(time.monotonic()-warn,2))
                    warn=None
                reason=permitted(cur,initial,total,largest,limits,0 if warn is None else time.monotonic()-warn)
                if os.getppid()!=parent or parent==1:reason='工作台调用端已退出'
                if time.monotonic()-before>limits['seconds']:reason='达到本次时长上限'
                if reason or time.monotonic()-last>=20:
                    event(group_mib=total,peak_mib=peak,largest_mib=largest,n=len(group),system=cur,stop=reason)
                    last=time.monotonic()
                if reason:raise MemorySafety(reason)
                try:child_proc.wait(timeout=limits['period_s'])
                except subprocess.TimeoutExpired:pass
        finally:
            if child_proc.poll() is None:
                child_proc.terminate()
                try:child_proc.wait(timeout=4)
                except subprocess.TimeoutExpired:child_proc.kill();child_proc.wait()
            event(exit=child_proc.returncode,peak_group_mib=peak,peak_process_mib=single,
                  pressure_events=episodes,max_swap_mib=sw,max_process_count=workers,samples=samples,seconds=round(time.monotonic()-before,2),system=memory())
        return child_proc.returncode
def main():
    a=argparse.ArgumentParser()
    for s in ('group','mode','batch','resources','sha256'):a.add_argument('--'+s,required=True)
    a.add_argument('--worker',action='store_true')
    args=a.parse_args();module=check_release(args)
    if args.worker:
        child(args,module)
    else:
        limits=doc(HERE/'release.json')['limits']
        target=HERE/'evidence'/(args.batch+'.jsonl')
        cmd=[sys.executable,'-I','-B','-u',str(HERE/'bounded.py'),*sys.argv[1:],'--worker']
        sys.exit(supervise(cmd,target,limits,args.mode))
if __name__=='__main__':main()
