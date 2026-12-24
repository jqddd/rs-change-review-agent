"""Local, non-secret client of the study's finite DeepSeek interface."""
import json,hashlib,os,socket,stat,time
from pathlib import Path
BASE=Path(__file__).resolve().parent/"deepseek"
def ask_local(message):
    source=BASE/"relay.json"
    if not source.exists():raise RuntimeError("local_session_unavailable")
    session=json.loads(source.read_bytes())
    path=Path(session["socket"])
    if path.parent.parent!=Path("/private/tmp") or not path.parent.name.startswith("rsds-") or path.name!="in":raise RuntimeError("wrong_session")
    for p in (source,path,path.parent):
        st=p.lstat()
        if st.st_uid!=os.getuid() or st.st_mode&0o077 or p.is_symlink():raise RuntimeError("unsafe_local_permissions")
    if not stat.S_ISSOCK(path.stat().st_mode):raise RuntimeError("not_a_private_socket")
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(95)
        s.connect(str(path))
        s.sendall(json.dumps(message,ensure_ascii=False,allow_nan=False).encode()+b"\n")
        data=s.makefile("rb").readline(32768)
        if not data.endswith(b"\n"):raise RuntimeError("incomplete_local_reply")
        return json.loads(data)
def fingerprint(system,data):
    return hashlib.sha256(json.dumps([system,data],sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()
def request(arm,key,index,system,data):
    signals=None
    if index:
        signals={k:data[k] for k in ("features","priority","previous_failed")}
    return dict(arm=arm,key=key,index=index,signals=signals,expected=fingerprint(system,data))
def fetch(message):
    # The relay keeps a durable accounting reservation even when the transport fails.
    for delay in (0,2,7,19):
        if delay:time.sleep(delay)
        try:
            r=ask_local(message)
        except (TimeoutError,ConnectionResetError,BrokenPipeError):
            last="local_timeout"
            continue
        if r.get("ok"):return r
        last=r.get("error","unknown")
        if last not in {"http_408","http_429","http_500","http_502","http_503","http_504","RemoteDisconnected",
             "SSLEOFError","BrokenPipeError","TimeoutError","ConnectionResetError","ConnectionAbortedError","gaierror",
             "IncompleteRead","OSError","ConnectionRefusedError"}:break
    raise RuntimeError("deepseek_"+last)
if __name__=="__main__":
    import sys
    name=sys.argv[1] if len(sys.argv)>1 else "status"
    if name not in ("status","stop"):raise ValueError("status or stop")
    print(ask_local(dict(action=name)))
