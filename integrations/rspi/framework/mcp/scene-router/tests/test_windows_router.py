import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "windows_router.py"


class WindowsRouterTests(unittest.TestCase):
    def launch(self, root, source, *args, python_flags=("-I", "-B", "-X", "utf8"), **env):
        return subprocess.run(
            [sys.executable, *python_flags, str(LAUNCHER), *args],
            cwd=root,
            env={**os.environ, "SCENE_SOURCE_ROOT": str(source), **env},
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )

    def test_preloads_before_main_and_keeps_stdout_clean(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sources = {
                "agent_framework/scene_spatial.py": 'print("spatial preload")\n',
                "mcp_services/scene_c/server.py": (
                    'def _preload_native_dependencies():\n'
                    '    import sys\n'
                    '    assert "agent_framework.scene_spatial" in sys.modules\n'
                    '    print("native preload")\n'
                ),
                "mcp_services/scene_router/server.py": (
                    'def main(args):\n'
                    '    import json, sys\n'
                    '    assert sys.path[0] == str(__import__("pathlib").Path.cwd())\n'
                    '    print(json.dumps(args))\n'
                    '    return 7\n'
                ),
                "untrusted/agent_framework/__init__.py": 'raise AssertionError("PYTHONPATH was used")\n',
            }
            for relative, code in sources.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(code, encoding="utf-8")

            args = ["--question-file", str(root / "森林 变化.txt"), "--question-sha256", "a" * 64]
            result = self.launch(root, root, *args, PYTHONPATH=str(root / "untrusted"))
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(json.loads(result.stdout), args)
            self.assertEqual(result.stderr.splitlines(), ["spatial preload", "native preload"])

    def test_rejects_unsafe_source_roots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for source in ("", ".", "relative", "//remote/share", root / ".." / root.name, root.parent):
                with self.subTest(source=source):
                    result = self.launch(root, source)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("SCENE_SOURCE_ROOT", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_requires_isolated_invocation(self):
        with TemporaryDirectory() as tmp:
            result = self.launch(tmp, tmp, python_flags=("-B", "-X", "utf8"))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("python -I -B -X utf8", result.stderr)
