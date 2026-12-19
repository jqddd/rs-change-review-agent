"""Local tests for the Apple Silicon bootstrap. No downloaded data or LLM access."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.mac_port import assets, mac, personal


class LocalInstallTests(unittest.TestCase):
    def test_clean_bootstrap_without_site_packages(self):
        for cmd in (("assets.py", "list"), ("mac.py", "inventory"), ("personal.py", "--help")):
            run = subprocess.run([sys.executable, "-B", "-I", "-S", "-X", "utf8",
                                  str(mac.HERE/cmd[0]), cmd[1]], cwd=mac.ROOT,
                                 capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr.decode("utf-8", "replace"))
        tree = ast.parse((mac.ROOT/"scripts/m3_eval/loretta_inputs.py").read_bytes())
        pins = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("LREV", "LWEIGHT")}
        self.assertEqual(pins, dict(LREV=assets.LREV, LWEIGHT=assets.LWEIGHT))

    def test_manifest_and_runtime_coverage(self):
        entries=assets.catalog()
        self.assertEqual(assets.resolve(["tinycd","core"],entries),["tinycd","tinycd_whu"])
        self.assertEqual(assets.resolve(["ddpm_cd"],entries),["ddpm_diffusion","ddpm_head"])
        self.assertTrue(all(d.url.startswith("https://") and len(d.digest)==64 for d in entries.values()))
        for d in entries.values():
            self.assertTrue((assets.ROOT/d.target).is_relative_to(assets.ROOT))
            self.assertNotIn("..",Path(d.target).parts)
        for service in (*mac.BASE,*mac.EXT):
            self.assertTrue((mac.ROOT/"mcp_services"/service/"server.py").is_file(),service)
            self.assertTrue((mac.HERE/"locks"/(mac.runtime(service)+".txt")).is_file(),service)
        self.assertNotIn("irg_mcs",mac.EXT)
        self.assertNotIn("m3c2",mac.EXT)

    def test_argv_does_not_require_shell_or_credentials(self):
        data=mac.spec("tinycd",PurePosixPath("/home/Space Path/bin/python"))
        self.assertEqual(data["command"],"/home/Space Path/bin/python")
        self.assertEqual(data["env"]["RS_DEVICE"],"cpu")
        self.assertFalse(any("KEY" in x or "TOKEN" in x for x in data["env"]))

    def test_checksum_and_collisions(self):
        blob=b"not a model"
        d=assets.Asset("models/a.pt","https://example.invalid/a.pt",hashlib.sha256(blob).hexdigest(),len(blob))
        with tempfile.TemporaryDirectory() as temp,patch.object(assets,"ROOT",Path(temp).resolve()), \
             patch.object(assets.shutil,"which",return_value="curl"),patch.object(assets.subprocess,"run") as run:
            p=assets.path_for(d)
            def stub(args):
                Path(args[args.index("--output")+1]).write_bytes(blob)
                return assets.subprocess.CompletedProcess(args,0)
            run.side_effect=stub
            assets.fetch("test",d)
            assets.fetch("test",d)
            run.assert_called_once()
            p.write_bytes(b"do not replace")
            with self.assertRaises(ValueError):assets.fetch("test",d)
            self.assertEqual(p.read_bytes(),b"do not replace")
            with self.assertRaises(ValueError):
                assets.path_for(assets.Asset("../out.pt",d.url,d.digest))

    def test_extract_only_known_member(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            archive=root/"model.zip"
            target=root/"best_ckpt.pt"
            data=b"a test asset"
            d=assets.Asset("best_ckpt.pt","https://example.invalid/a.zip","0"*64,len(data))
            with zipfile.ZipFile(archive,"w") as z:
                z.writestr("../../test.txt",b"other")
                z.writestr("release/best_ckpt.pt",data)
            assets.extract_model(archive,target,d)
            self.assertEqual(target.read_bytes(),data)
            self.assertEqual(set(root.iterdir()),{target,archive})

    def test_incomplete_personal_data_is_rejected(self):
        with self.assertRaises(ValueError):personal.local("../not-private")
        with self.assertRaises(ValueError):personal.local(".env")
        with self.assertRaises(ValueError):personal.local("scripts/mac_port/mac.py")
        with self.assertRaises(ValueError):assets.resolve(["fake"],assets.catalog())


if __name__=="__main__":
    unittest.main()
