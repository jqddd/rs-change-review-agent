from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from macos_locks import native_locks, NATIVE


class MacLocksTests(unittest.TestCase):
    def test_build_change_is_pinned_and_retains_other_hashes_and_markers(self):
        for pin, digest in NATIVE.items():
            raw = "other==1 \\\n    --hash=sha256:123\n" + pin + " ; python_version >= '3.11' \\\n    --hash=sha256:456\n"
            self.assertEqual(native_locks(raw), "other==1 --hash=sha256:123\n" +
                             pin.split("+")[0] + " ; python_version >= '3.11' --hash=sha256:" + digest + "\n")
        with self.assertRaisesRegex(ValueError, "No reviewed Mac wheel"):
            native_locks("torch==1.0+cpu --hash=sha256:789\n")
