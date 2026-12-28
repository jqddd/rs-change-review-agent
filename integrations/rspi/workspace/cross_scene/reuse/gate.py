"""Deny overlap, apply the registered resource limits to this one offline child tree."""
import sys,re,os
from pathlib import Path
from shutil import which
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import R,D,E,S,REG,filehash,checked,need,use_imports
use_imports()
from bounded import supervise
if __name__=='__main__':
    node,batch,job=sys.argv[1:]
    need(Path(node).is_absolute() and which('node') is not None and Path(node).resolve(strict=True)==Path(which('node')).resolve(strict=True),'unapproved node')
    seal=filehash(REG)
    spec,limits=checked(job,batch,seal)
    args=[node,str(R/'driver.mjs'),batch,job,seal]
    sys.exit(supervise(args,E/(batch+'.jsonl'),limits,job,True))
