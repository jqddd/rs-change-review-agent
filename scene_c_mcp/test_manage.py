import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RegistryTests(unittest.TestCase):
    def test_crud_and_collision_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def cmd(*args, ok=True):
                proc=subprocess.run([sys.executable,str(Path(__file__).with_name("manage.py")),
                                     "--db",str(root/"test.db"),*map(str,args)],capture_output=True,text=True)
                self.assertEqual(proc.returncode==0,ok,proc.stderr)
                return json.loads(proc.stdout) if proc.stdout else None
            cmd("init")
            self.assertEqual(len(cmd("list")),11)
            self.assertEqual(cmd("list","--module","2"),cmd("list","--module","3"))
            entry=cmd("get","bit")
            entry.update(id="trial",dir="algorithms/trial/mcp_demo")
            file=root/"entry.json"
            def save():
                file.write_text(json.dumps(entry))
            save()
            cmd("add",file,ok=False)
            entry["tools"]=["trial_detect"]
            save()
            cmd("add",file)
            cmd("add",file,ok=False)
            entry["modules"]=[6]
            save()
            cmd("update",file)
            self.assertEqual(cmd("get","trial")["modules"],[6])
            entry["dir"]=cmd("get","bit")["dir"]
            save()
            cmd("update",file,ok=False)
            self.assertNotEqual(cmd("get","trial")["dir"],entry["dir"])
            cmd("remove","tinycd",ok=False)
            cmd("remove","trial")
            self.assertEqual(len(cmd("list")),11)
            cmd("get","trial",ok=False)


if __name__=="__main__":
    unittest.main()
