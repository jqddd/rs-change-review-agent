"""Archive only the pre-existing regex order and allowed forms of the task inputs."""
from pathlib import Path
import ast,json,hashlib,re
from datetime import datetime,timezone
D=Path(__file__).resolve().parent
B=D/"scheduling"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def word_rules():
    src=D.parent/"source/mcp_services/cross_scene/router.py"
    tree=ast.parse(src.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="rule")
    expr=next(n.value for n in fn.body if isinstance(n,ast.Assign) and n.targets[0].id=="rules")
    rules=ast.literal_eval(expr)
    assert len(rules)==18 and {n for n,p in rules}==set(range(1,19))
    return dict(patterns=rules,router=sha(src))
def seal():
    z=word_rules()
    forms={}
    for nm,total in (("nextagent",966),("nextmix",1087)):
        path=D/f"protocol/{nm}.entries.json"
        inputs=json.loads(path.read_bytes())
        assert len(inputs)==total
        for k,v in inputs.items():
            fields=set(v["inputs"])
            assert fields in ({"before","after"},{"manifest"}) and k not in forms
            forms[k]=dict(form="pair" if "before" in fields else "manifest",question=v["question"])
    z.update(forms=forms,protocol=sha(D/"protocol/POLICIES.md"),script=sha(Path(__file__)))
    B.mkdir(exist_ok=True);path=B/"forms.json"
    if not path.exists():path.write_text(json.dumps(z,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n")
    assert json.loads(path.read_bytes())==json.loads(json.dumps(z))
    print("input formats",len(forms),sha(path))
if __name__=="__main__":seal()
