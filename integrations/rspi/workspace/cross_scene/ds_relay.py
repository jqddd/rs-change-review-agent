"""Ephemeral, user-authorized DeepSeek relay. Only frozen benchmark text and scalar features leave this Mac."""
import hashlib,http.client,json,math,os,re,resource,socket,ssl,subprocess,sys,tempfile,time
from pathlib import Path
from datetime import datetime,timezone
import certifi
BASE=Path(__file__).resolve().parent/"deepseek"
SOURCE="7eb9056b21fbdc1d5b96fbaabc0949a7408dccef565e588bab0be414f855c7c2"
MODEL="deepseek-flash"
HOST="api.deepseek.com"
LIMIT=1_000_000_000 # integer units of 1e-8 CNY. No float rounding. 10 CNY total.
CEILING=980_000_000 # private safety reserve included inside the authorized total
MAX_OUT=180
TICKETS=BASE/"billing"
def need(v):
    if not v:raise ValueError("policy_check")
def blob(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def stamp():return datetime.now(timezone.utc).isoformat()
def write(file,obj):
    tmp=file.with_suffix(".next")
    with tmp.open("wb") as f:
        f.write(blob(obj)+b"\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,file)
def inputs():
    data=(BASE/"public.json").read_bytes()
    need(sha(data)==SOURCE)
    return json.loads(data)
def key_from_user():
    # The hidden field is read only through the child's private, non-inherited pipe.
    script='''use scripting additions
set resp to display dialog "仅用于本次变化监测实验。请输入 DeepSeek 官方 API Key。\\n只向 api.deepseek.com 发送已登记的公开任务文字、工具说明与匿名统计值。不会发送影像和本机路径。\\n本次总预算最多 10 元，密钥只驻留在本次进程内。" default answer "" with hidden answer buttons {"取消", "仅本次使用"} default button "仅本次使用" cancel button "取消" with title "变化监测工作台 · DeepSeek Flash"
return text returned of resp'''
    result=subprocess.run(["/usr/bin/osascript","-e",script],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
              stderr=subprocess.DEVNULL,env={"PATH":"/usr/bin:/bin","LANG":"en_US.UTF-8"},timeout=3600,close_fds=True)
    if result.returncode:return None
    key=result.stdout.strip()
    need(re.fullmatch(rb"sk-[A-Za-z0-9_.-]{12,200}",key))
    return key.decode("ascii")
def make_payload(spec,msg):
    # No free-form client strings: reconstruct both prompts from the registered vocabulary.
    need(set(msg)=={"arm","key","index","signals","expected"})
    arm=msg["arm"];key=msg["key"];idx=msg["index"];signals=msg["signals"]
    need(arm in spec["goals"] and key in spec["goals"][arm] and type(idx)is int and idx in (0,1,2))
    answer=spec["goals"][arm][key]
    extra=arm!="dsbase"
    if idx==0:
        need(signals is None)
        system=spec["task"]+(spec["guide"] if extra else "")
    else:
        need(answer["inputs"]=={"provided":["image_after","image_before"]})
        need(set(signals)=={"features","priority","previous_failed"})
        need(signals["priority"] in ("balanced","speed","precision","recall"))
        need(type(signals["previous_failed"]) is bool)
        f=signals["features"];need(set(f) in ({"before","after"},set()))
        for phase in f.values():
            need(set(phase)=={"brightness","contrast","entropy","texture"})
            need(all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=64 for v in phase.values()))
        answer=dict(task="T03",requirement="standard",candidates=spec["candidates"],priority=signals["priority"],
                    features=f,previous_failed=signals["previous_failed"])
        system=spec["choose"]+(spec["history"] if extra and signals["priority"]=="balanced" else "")
    msgs=[dict(role="system",content=system),dict(role="user",content=json.dumps(answer,ensure_ascii=False))]
    canon=lambda x:json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    need(sha(canon([system,answer]))==msg["expected"])
    payload=blob(dict(model=MODEL,messages=msgs,temperature=0,thinking={"type":"disabled"},
             response_format={"type":"json_object"},stream=False,max_tokens=MAX_OUT))
    need(len(payload)<6500)
    return arm+"-"+key+"-"+str(idx),payload
def charge(usage,hold,sz):
    p=usage["prompt_tokens"];q=usage["completion_tokens"];t=usage["total_tokens"]
    need(all(type(v)is int for v in (p,q,t)) and 0<p<=sz+512 and 0<=q<=MAX_OUT and t==p+q)
    # Charge the full peak input price if cache accounting is unavailable.
    h=usage.get("prompt_cache_hit_tokens",0);m=usage.get("prompt_cache_miss_tokens",p-h)
    need(type(h)is int and type(m)is int and 0<=h<=p and h+m==p)
    upper=m*200+h*4+q*800
    need(upper<=hold)
    return dict(input=p,output=q,hits=h,misses=m,upper=upper)
def history():
    total=0;known={}
    for f in TICKETS.glob("*.json"):
        item=json.loads(f.read_text())
        cost=item["upper"]
        need(isinstance(cost,int) and cost>=0)
        total+=cost
        if item["status"]=="ok":
            need(item["uid"] not in known)
            known[item["uid"]]=item
    need(total<=LIMIT)
    return total,known
class OfflineStop(Exception):pass
class Relay:
    def __init__(self,key,spec):
        self.key=key;self.spec=spec
        self.total,self.known=history()
        self.ctx=ssl.create_default_context(cafile=certifi.where())
        self.conn=None
        self.halt=False
    def drop(self):
        if self.conn is not None:
            self.conn.close();self.conn=None
    def http(self,body):
        if self.conn is None:
            self.conn=http.client.HTTPSConnection(HOST,timeout=75,context=self.ctx)
        headers={"Authorization":"Bearer "+self.key,"Accept":"application/json","Content-Type":"application/json"}
        self.conn.request("POST","/chat/completions",body=body,headers=headers)
        resp=self.conn.getresponse()
        data=resp.read(512000)
        if resp.will_close:self.drop()
        # No redirects, no proxy, no server error body passed to clients or logs.
        if resp.status!=200:
            self.drop()
            raise OfflineStop("http_"+str(resp.status))
        return json.loads(data)
    def send(self,req):
        uid,body=make_payload(self.spec,req)
        mark=sha(body)
        if uid in self.known:
            x=self.known[uid];need(x["request"]==mark)
            return dict(ok=True,restored=True,ticket=x)
        if req["arm"]!="dsprobe":
            need((BASE/"pilot-ok.json").is_file())
            need(len([key for key in self.known if key.startswith("dsprobe-") and key.endswith("-0")])==9)
        if self.halt:return dict(ok=False,error="stopped")
        # UTF-8 bytes plus generous template allowance and the hard output cap.
        hold=(len(body)+512)*200+MAX_OUT*800
        if self.total+hold>CEILING:return dict(ok=False,error="budget_limit")
        ticket=dict(uid=uid,model=MODEL,started=stamp(),request=mark,expected=req["expected"],
                    reserve=hold,upper=hold,status="reserved",request_bytes=len(body))
        file=TICKETS/(uid+"-"+os.urandom(8).hex()+".json")
        write(file,ticket)
        self.total+=hold
        try:
            result=self.http(body)
            billed=charge(result["usage"],hold,len(body))
            row=result["choices"][0]
            raw=row["message"]["content"]
            need(isinstance(raw,str) and self.key not in raw and len(raw)<5000)
            actual=result.get("model",MODEL)
            need(re.fullmatch(r"[A-Za-z0-9.-]{1,90}",actual) and self.key not in actual)
            finish=row["finish_reason"];need(finish in ("stop","length","content_filter","insufficient_system_resource"))
            ticket.update(billed,status="ok",finished=stamp(),served=actual,raw=raw,finish=finish,
                          response=sha(raw.encode()),receipt=sha(str(result.get("id","")).encode()))
            write(file,ticket)
            self.total-=hold-ticket["upper"]
            self.known[uid]=ticket
            return dict(ok=True,restored=False,ticket=ticket)
        except Exception as e:
            self.drop()
            status=str(e) if type(e)is OfflineStop else type(e).__name__
            self.halt=status in ("http_400","http_401","http_402","http_403","http_404","http_422","ValueError","KeyError","SSLCertVerificationError")
            ticket.update(status="held",error=status,finished=stamp())
            write(file,ticket)
            print("Held",status,"peak/reserved CNY",self.total/1e8,flush=True)
            return dict(ok=False,error=status)
def run():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    spec=inputs()
    TICKETS.mkdir(mode=0o700,exist_ok=True)
    state=BASE/"relay.json"
    if state.exists() and Path(json.loads(state.read_text())["socket"]).exists():raise OfflineStop("active")
    with tempfile.TemporaryDirectory(prefix="rsds-",dir="/private/tmp") as directory,socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        path=directory+"/in"
        s.bind(path);os.chmod(path,0o600);s.listen(2);s.settimeout(60)
        print("Waiting for the macOS secure input dialog",flush=True)
        key=key_from_user()
        if not key:print("Dialog cancelled or unavailable",flush=True);return
        relay=Relay(key,spec);del key
        write(state,dict(socket=path,public=SOURCE,model=MODEL,started=stamp(),pid=os.getpid(),limit=LIMIT))
        print("Local restricted session ready, no model request yet",flush=True)
        until=time.monotonic()+23*3600
        try:
            while time.monotonic()<until:
                try:client,_=s.accept()
                except socket.timeout:continue
                with client:
                    client.settimeout(100)
                    try:
                        if hasattr(client,"getpeereid"):need(client.getpeereid()[0]==os.getuid())
                        line=client.makefile("rb").readline(16385)
                        need(line.endswith(b"\n") and len(line)<16385)
                        req=json.loads(line)
                        if req=={"action":"stop"}:
                            client.sendall(blob(dict(ok=True))+b"\n");break
                        if req=={"action":"status"}:
                            reply=dict(ok=True,paid_upper=relay.total,completed=len(relay.known),stopped=relay.halt)
                        else:reply=relay.send(req)
                        client.sendall(blob(reply)+b"\n")
                    except Exception:
                        try:client.sendall(b'{"ok":false,"error":"blocked_local"}\n')
                        except OSError:pass
        finally:
            relay.drop();relay.key=None
            state.unlink(missing_ok=True)
            print("Closed",len(relay.known),"peak/reserved CNY",relay.total/1e8,flush=True)
if __name__=="__main__":
    try:run()
    except Exception as exc:
        print("No credential printed. Session unavailable",type(exc).__name__,flush=True)
        sys.exit(1)
