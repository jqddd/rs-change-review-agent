"""Offline checks for process accounting, exclusivity and time-limited pressure controls."""
from pathlib import Path
import sys, os, subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mac_pressure import *
with one_batch():
    try:
        with one_batch():raise AssertionError('concurrent lock was admitted')
    except MemorySafety:pass
    with subprocess.Popen([sys.executable,'-I','-B','-S','-c','import time; time.sleep(3)']) as p:
        try:
            assert children(os.getpid())==[p.pid]
            assert not children(p.pid)
            stats=tree(os.getpid())
            assert stats.keys()=={os.getpid(),p.pid}
            print('process family',len(stats),'exclusive lock ok',memory(),total_mib(),'MiB')
        finally:p.terminate()
print('done',usage())
