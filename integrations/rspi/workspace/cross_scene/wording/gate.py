"""Use the same 16 GiB budget and exclusive lock as the nine-target workflow."""
from pathlib import Path
from shutil import which
import sys,os,re
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phrases_catalog import D,verify,doc,check
sys.path.insert(0,str(D/'memory_control'))
from bounded import supervise
if __name__=='__main__':
    node,batch,mode=sys.argv[1:]
    check(Path(node).is_absolute() and which('node') is not None and Path(node).resolve(strict=True)==Path(which('node')).resolve(strict=True),'unexpected local Node')
    check(re.fullmatch('[0-9a-f]{16}',batch) and mode in verify()['jobs'],'unapproved task')
    require=doc(D/'memory_control/release.json')['limits']
    args=[node,str(HERE/'driver.mjs'),batch,mode]
    sys.exit(supervise(args,HERE/'evidence'/(batch+'.jsonl'),require,mode,True))
