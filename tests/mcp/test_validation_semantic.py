"""Check that protocol validation handles SECOND's actual grid and unassigned labels."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService
from scripts.validate_mcp_services import ContractError, validate_success_result


class SemanticProtocolValidationTests(unittest.TestCase):
    def test_real_written_semantic_artifacts_are_checked_and_tampering_is_detected(self):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            root = Path(directory)
            before, after, weight = root/'A.png', root/'B.png', root/'weight.bin'
            for path in (before, after):
                Image.new('RGB', (512, 512)).save(path)
            weight.write_bytes(b'test only')

            class Backend:
                device = 'cpu'

                def __init__(self, *args):
                    pass

                def detect(self, a, b):
                    mask = np.zeros((512,512), dtype=np.uint8)
                    mask[1, 1:3] = 1
                    first, second = np.zeros_like(mask), np.zeros_like(mask)
                    first[1, 1] = 3
                    second[1, 1:3] = 5
                    return {'mask': mask, 'semantic_before': first, 'semantic_after': second}

                def provenance(self):
                    return {'test_only': True}

            labels = {str(i): str(i) for i in range(7)}
            service = InferenceService(algorithm='Test', task='semantic_landcover_change', weight_path=weight,
                backend_factory=Backend, input_size=(512,512), training_dataset='SECOND', semantic_labels=labels)
            output = root / 'out'
            result = service.run(str(before), str(after), str(output))
            response = SimpleNamespace(isError=False, structuredContent=result.model_dump())
            checked = validate_success_result(response, 'mambascd_second', output)
            self.assertEqual(checked['mask_verified']['foreground_pixels'], 2)
            artifact = next(item for item in result.artifacts if item['kind']=='transition_label')
            bad = np.zeros((512,512), dtype=np.uint16)
            bad[1,1] = 3 * 256 + 4
            Image.fromarray(bad).save(artifact['path'])
            with self.assertRaises(ContractError):
                validate_success_result(response, 'mambascd_second', output)


if __name__ == '__main__':
    unittest.main()
