"""Manage the Scene C stdio registry using standard-library Python."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(rows):
    ids, tools, dirs = set(), set(), set()
    for r in rows:
        name = r["id"]
        folder = PurePosixPath(r["dir"])
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in ids:
            raise ValueError(f"Invalid or duplicate service: {name}")
        if (not r["dir"] or folder.is_absolute() or ".." in folder.parts or ":" in r["dir"]
                or "\\" in r["dir"] or not folder.parts or str(folder).casefold() in dirs):
            raise ValueError(f"Invalid or duplicate service directory: {folder}")
        if not r["modules"] or not all(type(m) is int and 1 <= m <= 7 for m in r["modules"]):
            raise ValueError("Specify module numbers 1..7")
        if not r["branch"] or not r["tools"]:
            raise ValueError("Specify branch and tools")
        ids.add(name)
        dirs.add(str(folder).casefold())
        for tool in r["tools"]:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", tool) or tool in tools:
                raise ValueError(f"Invalid or duplicate tool: {tool}")
            tools.add(tool)
    for r in rows:
        for var, (ref, kind) in r.get("env", {}).items():
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", var) or ref not in ids or kind not in {"python","directory","module"}:
                raise ValueError(f"Invalid runtime reference: {r['id']}:{var} -> {ref}")


def configuration(rows, roots_path):
    roots = read(roots_path)
    paths = {}
    for r in rows:
        root = (roots_path.resolve().parent / roots[r["id"]]).resolve()
        folder = (root / r["dir"]).resolve()
        if not folder.is_relative_to(root):
            raise ValueError(f"Service outside checkout: {folder}")
        exe = folder / (".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
        for required in (exe, folder/"server.py"):
            if not required.is_file():
                raise FileNotFoundError(required)
        paths[r["id"]] = dict(python=str(exe), directory=str(folder), module=str(folder.parent))
    servers = {}
    for r in rows:
        p = paths[r["id"]]
        item = dict(command=p["python"],args=[str(Path(p["directory"])/"server.py")])
        env = {k:paths[ref][kind] for k,(ref,kind) in r.get("env",{}).items()}
        if env:
            item["env"] = env
        servers[r["id"]] = item
    return {"mcpServers":servers}


def write_config(path, config):
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",delete=False,dir=path.parent) as f:
        tmp = Path(f.name)
        json.dump(config,f,indent=2,ensure_ascii=False)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=Path("scene-c-registry.local.sqlite"))
    sub=parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("init")
    sub.add_parser("list").add_argument("--module",type=int,choices=range(1,8))
    for action in ("get","remove"):
        sub.add_parser(action).add_argument("id")
    for action in ("add","update"):
        sub.add_parser(action).add_argument("entry",type=Path)
    for action in ("export","verify"):
        cmd=sub.add_parser(action)
        cmd.add_argument("--roots",type=Path,required=True)
        if action=="export":
            cmd.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.cmd!="init" and not a.db.is_file():
        parser.error("Initialize the registry first")
    db=sqlite3.connect(a.db)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS services (id TEXT PRIMARY KEY, entry TEXT NOT NULL)")
            rows={key:json.loads(v) for key,v in db.execute("SELECT id,entry FROM services ORDER BY id")}
            if a.cmd=="init":
                if rows:
                    raise ValueError("Already initialized")
                data=read(HERE/"catalog.json")
                validate(data)
                db.executemany("INSERT INTO services VALUES (?,?)",[(r["id"],json.dumps(r)) for r in data])
                return
            if a.cmd in ("add","update","remove"):
                if a.cmd=="remove":
                    del rows[a.id]
                    validate(rows.values())
                    db.execute("DELETE FROM services WHERE id=?",(a.id,))
                else:
                    r=read(a.entry)
                    if (a.cmd=="add") == (r["id"] in rows):
                        raise ValueError("add requires a new ID; update requires an existing ID")
                    rows[r["id"]]=r
                    validate(rows.values())
                    db.execute("INSERT OR REPLACE INTO services VALUES (?,?)",(r["id"],json.dumps(r)))
                return
        if a.cmd=="list":
            print(json.dumps([r for r in rows.values() if not a.module or a.module in r["modules"]],indent=2))
        elif a.cmd=="get":
            print(json.dumps(rows[a.id],indent=2))
        else:
            config=configuration(rows.values(),a.roots)
            if a.cmd=="export":
                write_config(a.out,config)
            else:
                for name,item in config["mcpServers"].items():
                    proc=subprocess.run([item["command"],str(HERE/"discover.py"),item["args"][0]],
                                        env={**os.environ,**item.get("env",{})},capture_output=True,
                                        text=True,timeout=90)
                    if proc.returncode:
                        raise RuntimeError(f"{name}: {proc.stderr[-2000:]}")
                    actual=json.loads(proc.stdout)
                    if sorted(actual)!=sorted(rows[name]["tools"]):
                        raise ValueError(f"{name}: catalog differs from tools/list: {actual}")
                    print(name, len(actual), "OK", flush=True)
    finally:
        db.close()


if __name__=="__main__":
    main()
