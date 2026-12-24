"""Run the real RSPi CLI briefly; use loopback only and close only our own process."""
from pathlib import Path
import re, http.client, json, subprocess, time, hashlib, selectors

HERE=Path(__file__).resolve().parent
W=HERE/'workbench'
PROJ=W/'project'
receipts=[json.loads((W/'published.json').read_text())]
for receipt in sorted((HERE/'runs').glob('quick-*/published.json')):
    item=json.loads(receipt.read_text())
    if Path(item['report']).is_relative_to(PROJ):
        receipts.append(item)
for receipt in sorted((HERE/'comparison').glob('*/*/published.json')):
    item=json.loads(receipt.read_text())
    if not Path(item['report']).is_relative_to(PROJ):
        raise RuntimeError("Unexpected project")
    receipts.append(item)
overview=HERE/'comparison'/'overview'/'published.json'
if overview.exists():receipts.append(json.loads(overview.read_text()))
port=8766
def request(path, payload=None, raw=False):
    h=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
    try:
        body=json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None
        h.request('POST' if body else 'GET',path,body,{'Content-Type':'application/json','Origin':f'http://127.0.0.1:{port}'})
        response=h.getresponse()
        data=response.read()
        if response.status not in (200,201):
            raise RuntimeError((response.status,path,data[:120]))
        return data if raw else json.loads(data)
    finally:
        h.close()

def inspect_running():
    html=request('/',raw=True)
    assert b'<html' in html and b'/assets/' in html
    projects=request('/api/projects')
    found=next((p for p in projects if p['rootPath']==str(PROJ)),None)
    if not found:
        raise RuntimeError('Registered local project missing')
    pid=found['id']
    tasks=request('/api/projects/'+pid+'/tasks')
    state={'project':found,'reports':[],'html_bytes':len(html)}
    for pub in receipts:
        task=next(t for t in tasks if t['taskId']==pub['task'])
        assert task['status']=='done'
        info=request('/api/projects/'+pid+'/tasks/'+task['taskId'])
        assert info['manifest']['report']['path']==str(Path(pub['report']).relative_to(PROJ))
        hashes={}
        files=[Path(pub["report"])]
        if "overlay" in pub: files.append(Path(pub["overlay"]))
        if "files" in pub:
            contents=files[0].read_text()
            assert all(term in contents for term in ("Scene C","TinyCD","F1"))
            assert pub["message"] in contents
            assert hashlib.sha256(files[0].read_bytes()).hexdigest()==pub["reportHash"]
            files.extend(Path(p) for p in pub["files"])
            assert {p.name for p in files}>={"summary.csv","timings.csv","evidence.json","comparison.png"}
            assert all(any(a["localPath"]==str(p.relative_to(PROJ)) for a in info["manifest"]["assets"])
                       for p in files[1:])
        for path in files:
            data=request('/api/files/'+pid+'/'+str(path.relative_to(PROJ)),raw=True)
            assert data==path.read_bytes()
            hashes[path.name]=hashlib.sha256(data).hexdigest()
        state['reports'].append(dict(task=task,hashes=hashes))
    print('验证通过', [r['task']['goal'] for r in state['reports']])
    return state


def check():
    global port
    proc=subprocess.Popen([HERE/'启动本地工作台.command','--no-open','--temporary-port'],cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout,selectors.EVENT_READ)
            log=b''
            until=time.monotonic()+25
            while time.monotonic()<until and proc.poll() is None:
                if sel.select(1):
                    chunk=proc.stdout.read1(65536)
                    if not chunk:
                        break
                    log+=chunk
                    match=re.search(rb'RSPi Web http://127\.0\.0\.1:(\d+)(?=\D|$)',log)
                    if match:
                        port=int(match.group(1))
                        break
        if proc.poll() is not None or (f'RSPi Web http://127.0.0.1:{port}').encode() not in log:
            raise RuntimeError(log.decode(errors='replace')[-820:])
        return inspect_running()
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

if __name__=='__main__':
    try:
        existing=inspect_running()
        print("核对了 8766 端口现有工作台，保留原进程。")
    except ConnectionRefusedError:
        existing=None
    first=check()
    second=check()
    if first!=second or (existing and existing['reports']!=first['reports']):
        raise RuntimeError("Report lost on restart")
    (HERE/'web-verified.json').write_text(json.dumps(first,ensure_ascii=False,indent=2)+'\n')
    print('已验证本地工作台启动、报告与图像读取、重启后持久化，验证进程已退出。')
