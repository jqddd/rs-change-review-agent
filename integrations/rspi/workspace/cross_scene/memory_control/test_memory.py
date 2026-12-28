"""Use miniature processes and simulated thresholds. No models or tokens."""
from pathlib import Path
from unittest.mock import patch
import os,sys,unittest,subprocess,json,tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from admission import candidate,capacity,change_service
from mac_pressure import tree,one_batch,MemorySafety
from bounded import permitted,supervise,doc
# Test only. Keep the real launcher's mandatory release verification in bounded.py.
L=(doc(HERE/'release.json')['limits'] if (HERE/'release.json').exists() else
   dict(start_swap_mib=2800,swap_abs_mib=4096,swap_delta_mib=2048,
        group_mib=9600,warning_timeout=90,process_mib=6400,seconds=12*3600,period_s=.25))
BASE={'pressure':1,'swap_mib':800}
class Guard(unittest.TestCase):
    def test_trials(self):
        self.assertFalse(permitted(BASE,BASE,7800,3200,L))
        self.assertTrue(permitted(dict(BASE,pressure=4),BASE,1200,500,L))
        self.assertFalse(permitted(dict(BASE,pressure=2),BASE,1200,500,L,1))
        self.assertTrue(permitted(dict(BASE,pressure=2),BASE,1200,500,L,90))
        self.assertTrue(permitted(dict(BASE,swap_mib=2900),BASE,1200,500,L))
        self.assertTrue(permitted(dict(BASE,swap_mib=4150),dict(BASE,swap_mib=2300),1200,500,L))
        self.assertTrue(permitted(BASE,BASE,10700,2000,L))
        self.assertTrue(permitted(BASE,BASE,7800,6500,L))
    def test_idle_only(self):
        g={1:2580,2:1800,3:400,4:700,5:200}
        p={'prithvi_burn':2,'multidomain':3,'forest_change':4,'domain_review':5}
        self.assertEqual(candidate(g,p,'multidomain',5700),'prithvi_burn')
        self.assertIsNone(candidate(g,p,'prithvi_burn',2470))
        self.assertIsNone(candidate(g,{'multidomain':3,'domain_review':5},'multidomain',6100))
        self.assertGreater(capacity('multidomain','rs_bifa_clcd_detect_changes'),5200)
    def test_separate(self):
        a="rs_bifa_dsifn_detect_changes";b="rs_floodvit_detect_sar_floods"
        for before,after,want in [(a,b,True),(b,a,True),(None,a,False),(a,a,False),(b,b,False)]:
            self.assertEqual(change_service("multidomain",before,after,1),want)
        self.assertTrue(change_service("multidomain",a,a,6))
        self.assertFalse(change_service("prithvi_burn",a,a,6))
    def test_lock(self):
        with one_batch():
            with self.assertRaises(MemorySafety):
                with one_batch():pass
        with one_batch():pass
    def test_descendants_only(self):
        with subprocess.Popen([sys.executable,'-I','-B','-c','import time; time.sleep(5)']) as p:
            try:
                self.assertNotIn(os.getpid(),tree(p.pid))
                self.assertIn(p.pid,tree(os.getpid()))
            finally:p.terminate()
    @patch("bounded.total_mib", return_value=16384)
    @patch("bounded.memory", return_value={"pressure": 1, "swap_mib": L["start_swap_mib"] + 1})
    def test_refuse_unsafe_start(self, _memory, _total):
        with tempfile.TemporaryDirectory() as tmp, patch("bounded.subprocess.Popen") as popen:
            with self.assertRaisesRegex(MemorySafety, "暂不适合"):
                supervise([sys.executable], Path(tmp)/"stop.jsonl", L, "reject-test", True)
            popen.assert_not_called()

    # A real, small child tests process-tree accounting and termination. Simulate
    # only host pressure so this test is independent of swap left by other apps.
    @patch("bounded.total_mib", return_value=16384)
    @patch("bounded.memory", return_value=BASE)
    def test_early_stop(self, _memory, _total):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'limit.jsonl'
            with self.assertRaisesRegex(MemorySafety,'单进程'):
                supervise([sys.executable,'-I','-B','-S','-c','import time; a=bytearray(25<<20); time.sleep(4)'],
                   log,dict(L,process_mib=15,period_s=.05),'stop-test',True)
            rows=list(map(json.loads,log.read_text().splitlines()))
            self.assertLess(rows[-1]['seconds'],4)
            self.assertNotEqual(rows[-1]['exit'],0)
            with one_batch():pass
if __name__=='__main__':unittest.main()
