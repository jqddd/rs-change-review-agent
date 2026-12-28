"""No model, service credential or external provider. Identical prompt reuse via the project's Repeated."""
import json
from common import key,need,digest
from mcp_services.cross_scene.live_bridge import Repeated
from mcp_services.cross_scene.tasks import BIFA,CF
from mcp_services.cross_scene.followup import GUIDE
class Cold:
    def __init__(self,first):self.first=first
    def chat(self,messages):
        row=self.first[key(messages)]
        need(digest(messages[0]['content']+GUIDE)==row['effective'],'unexpected contract')
        need(digest(row['reply'])==row['response'],'altered first answer')
        return row['reply']
class Local:
    def __init__(self,first,history):
        need(set(history)=={BIFA,CF}and len(set(history.values()))==2,'different historical pair')
        self.shared=Repeated(Cold(first))
        self.history=history
        self.used=set()
        self.calls=[]
    def chat(self,messages):
        need(len(messages)==2 and messages[0]['role']=='system'and messages[1]['role']=='user','invalid roles')
        data=json.loads(messages[1]['content'])
        sig=key(messages)
        if set(data)=={'question','inputs'}:
            method='repeat'if sig in self.used else 'first'
            raw=self.shared.chat(messages)
            self.used.add(sig)
        else:
            need(set(data)=={'task','candidates','previous_failed','features','priority','requirement'},'wrong selection request')
            applicable=(data['task']=='T03' and data['requirement']=='standard' and data['priority']=='balanced'
                        and not data['previous_failed'] and set(data['candidates'])==set(self.history))
            method='history' if applicable else 'defer'
            pick=max(self.history,key=self.history.get) if applicable else ''
            raw=json.dumps(dict(tool=pick,reason='frozen_12_pair_history' if applicable else 'no_offline_strategy'))
        self.calls.append(dict(method=method,message=sig,prompt=digest(messages[0]['content']),data=data,reply=raw,response=digest(raw)))
        return raw
