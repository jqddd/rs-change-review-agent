"""Verify a pinned public CARGO archive, without installing or editing upstream files."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
REV="c80ec0824eb0497cfc08085c035eab02a3b4c403"
HOME=ROOT/"work/m3-cargo-20261218"
REPORT=ROOT/"reports/m3-cargo-20261218"
UP=HOME/"vendor"/("CARGO-"+REV)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def ensure(yes,msg):
    if not yes:
        raise ValueError(msg)


def main():
    arc=HOME/"upstream.zip"
    prefix=UP.name+"/"
    with ZipFile(arc) as z:
        ensure(len(z.infolist())<2000 and sum(v.file_size for v in z.infolist())<25_000_000,"Unexpected size")
        manifest=json.loads(z.read(prefix+"FILE_MANIFEST.json"))["copied_source_files"]
        files={}
        for v in z.infolist():
            ensure(v.filename.startswith(prefix),"Wrong CARGO version")
            if v.is_dir():
                continue
            name=v.filename[len(prefix):]
            path=PurePosixPath(name)
            ensure(not path.is_absolute() and "\\" not in name and ":" not in name and ".." not in path.parts,
                   "Unsafe archive path")
            if path.parts[0] not in {"configs","src","tools","docs","tests","README.md","FILE_MANIFEST.json"}:
                continue
            if path.suffix not in (".py",".yaml",".md",".json",".txt"):
                continue
            dst=UP/name
            ensure(dst.resolve().is_relative_to(UP.resolve()) and name not in files,"Archive path collision")
            raw=z.read(v)
            h=hashlib.sha256(raw).hexdigest()
            if name in manifest:
                ensure(h==manifest[name]["sha256"],"Upstream manifest mismatch "+name)
            if dst.exists():
                ensure(sha(dst)==h,"Already extracted different file "+name)
            else:
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.write_bytes(raw)
            files[name]=h
    for name in ("tools/run_p27_selector.py","src/rs_cd/p27_selector.py","src/rs_cd/dual_path.py",
                 "configs/p27_selector.yaml","tools/run_p30.py"):
        ensure(name in manifest and name in files,"Incomplete upstream: "+name)
        print(name, files[name])
    meta=dict(commit=REV,archive_sha256=sha(arc),hashes=files,checked=len(files.keys() & manifest.keys()))
    (HOME/"upstream.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("Extracted",len(files),"verified",meta["checked"],meta["archive_sha256"])


if __name__=="__main__":
    main()
