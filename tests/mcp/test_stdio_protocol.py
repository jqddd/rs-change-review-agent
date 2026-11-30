"""Opt-in actual subprocess protocol tests; regular tests never reserve a GPU."""
import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.validate_mcp_services import validate_server, resolve_uv


@unittest.skipUnless(os.environ.get('RS_MCP_RUN_PROTOCOL') == '1', 'Enable RS_MCP_RUN_PROTOCOL=1 for real subprocess checks')
class StdioProtocolTests(unittest.TestCase):
    def check_service(self, name):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            result = asyncio.run(validate_server(name, uv=resolve_uv(None), output_dir=Path(directory),
                image_before=ROOT / 'Multi_change/demo_images/A.png',
                image_after=ROOT / 'Multi_change/demo_images/B.png',
                device='cpu', skip_inference=True))
            self.assertEqual(result['status'], 'passed', result.get('error'))

    def test_tinycd(self):
        self.check_service('tinycd')

    def test_mci_road(self):
        self.check_service('mci_road')


if __name__ == '__main__':
    unittest.main()
