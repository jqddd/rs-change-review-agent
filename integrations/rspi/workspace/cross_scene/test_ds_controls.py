"""Safety and arithmetic tests. No credential prompt or network in these checks."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import ds_relay as relay
from ds_client import request
class RelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=relay.inputs()
        cls.arm="dsprobe"
        cls.key=next(k for k,v in cls.spec["goals"][cls.arm].items() if "image_before" in v["inputs"]["provided"])
        cls.msg=request(cls.arm,cls.key,0,cls.spec["task"]+cls.spec["guide"],cls.spec["goals"][cls.arm][cls.key])
    def test_emitted(self):
        uid,data=relay.make_payload(self.spec,self.msg)
        raw=data.decode();obj=json.loads(data)
        self.assertEqual(obj["model"],"deepseek-flash")
        self.assertEqual(len(obj["messages"]),2)
        self.assertFalse(obj["stream"])
        self.assertEqual(obj["thinking"]["type"],"disabled")
        self.assertEqual(obj["max_tokens"],180)
        self.assertEqual(obj["response_format"],dict(type="json_object"))
        self.assertNotIn("tools",obj)
        for value in (self.key,self.arm,"/Users/","latlon","image_base64","sk-","tokenizer","http:","https:"):
            self.assertNotIn(value,raw)
        self.assertEqual(uid,self.arm+"-"+self.key+"-0")
    def test_no_injection(self):
        for changes in (dict(body="unused"),dict(expected="anything"),dict(index=8),dict(key="unregistered"),
           dict(signals=dict(extra="bypass")),dict(arm="unknown")):
            with self.assertRaises(ValueError):relay.make_payload(self.spec,dict(self.msg,**changes))
    def test_candidate(self):
        details=dict(brightness=.6,contrast=.21,entropy=.93,texture=.12)
        answer=dict(task="T03",requirement="standard",candidates=self.spec["candidates"],priority="balanced",features={"before":details,"after":details},previous_failed=False)
        create=lambda z:request(self.arm,self.key,1,self.spec["choose"]+self.spec["history"],z)
        msg=create(answer)
        uid,data=relay.make_payload(self.spec,msg)
        self.assertIn("历史参考",data.decode())
        for extra in ({"file":"hidden"},{"latitude":1.23},{"texture":900},{"texture":-1},{"entropy":"none"},{"brightness":True}):
            bad=dict(answer,features={"before":dict(details,**extra),"after":details})
            with self.assertRaises(ValueError):relay.make_payload(self.spec,create(bad))
        with self.assertRaises(ValueError):relay.make_payload(self.spec,create(dict(answer,target="hidden")))
    def test_peak_charge(self):
        x=dict(prompt_tokens=800,completion_tokens=77,total_tokens=877)
        self.assertEqual(relay.charge(x,1_000_000,3070)["upper"],800*200+77*800)
        y=dict(x,prompt_cache_hit_tokens=512,prompt_cache_miss_tokens=288)
        self.assertEqual(relay.charge(y,1_000_000,3070)["upper"],512*4+288*200+77*800)
        for wrong in (dict(prompt_tokens=-1),dict(total_tokens=800),dict(prompt_cache_hit_tokens=806),dict(completion_tokens=181,total_tokens=981)):
            with self.assertRaises(ValueError):relay.charge(dict(y,**wrong),1_000_000,3070)
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as t,patch.object(relay,"TICKETS",Path(t)):
            r=relay.Relay("unused",self.spec)
            r.total=relay.CEILING-1
            with patch.object(r,"http",side_effect=AssertionError("network disabled")) as client:
                self.assertEqual(r.send(self.msg)["error"],"budget_limit")
                client.assert_not_called()
                self.assertFalse(list(Path(t).iterdir()))
    def test_reserve_and_restore(self):
        with tempfile.TemporaryDirectory() as t,patch.object(relay,"TICKETS",Path(t)):
            r=relay.Relay("unused",self.spec)
            mock=dict(choices=[dict(message=dict(content="{}"),finish_reason="stop")],
               usage=dict(prompt_tokens=870,completion_tokens=20,total_tokens=890))
            with patch.object(r,"http",side_effect=[TimeoutError(),mock]) as client,patch("builtins.print"):
                self.assertFalse(r.send(self.msg)["ok"])
                held=r.total;self.assertGreater(held,0)
                completed=r.send(self.msg)
                self.assertTrue(completed["ok"])
                self.assertTrue(r.send(self.msg)["restored"])
                self.assertEqual(client.call_count,2)
                self.assertEqual(relay.history()[0],held+completed["ticket"]["upper"])
                self.assertEqual(r.total,relay.history()[0])
if __name__=="__main__":unittest.main()
