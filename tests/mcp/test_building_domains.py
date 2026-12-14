"""Domain metadata, strict weights and numerical/input contract regression."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
from mcp.server.fastmcp.exceptions import ToolError
from algorithms.changer_s2looking.model import exchange, FDAF
from mcp_services.changer_s2looking.backend import preprocess, load_state
from mcp_services.tinycd_whu.server import service as whu_service, backend_factory
from mcp_services.changer_s2looking.server import service as changer_service


class DomainTests(unittest.TestCase):
    def setUp(self):
        temp = ROOT/'work/mcp-temp'
        temp.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=temp)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_weight_domain_and_native_grids_distinct(self):
        self.assertEqual(whu_service.training_dataset, 'WHU-CD')
        self.assertEqual(changer_service.training_dataset, 'S2Looking')
        self.assertEqual(whu_service.input_size, (256,256))
        self.assertEqual(changer_service.input_size, (1024,1024))

    def test_wrong_native_grid_never_loads_or_writes(self):
        p = self.dir/'wrong.png';Image.new('RGB',(256,256)).save(p)
        with patch.object(changer_service, 'backend_factory') as factory:
            with self.assertRaises(ToolError): changer_service.run(str(p),str(p),str(self.dir/'out'))
            factory.assert_not_called()
        self.assertFalse((self.dir/'out').exists())

    def test_whu_rejects_renamed_non_whu_weight(self):
        p = self.dir/'whu_best.pth';p.write_bytes(b'not the official WHU weights')
        with self.assertRaisesRegex(ValueError,'whu_best'): backend_factory(p,'cpu')

    def test_missing_state_tensor_is_not_ignored(self):
        model = torch.nn.Linear(2,2)
        with self.assertRaisesRegex(ValueError,'missing'): load_state(model,{'weight':model.weight})
        with self.assertRaisesRegex(ValueError,'shapes'): load_state(model,{'weight':torch.ones(3,2),'bias':model.bias})

    def test_rgb_normalization_not_bgr_or_divided_twice(self):
        p=self.dir/'rgb.png';Image.new('RGB',(1024,1024),(255,128,0)).save(p)
        x=preprocess(p)
        torch.testing.assert_close(x[0,:,0,0],(torch.tensor([255.,128.,0.])-torch.tensor([123.675,116.28,103.53]))/torch.tensor([58.395,57.12,57.375]))

    def test_grayscale_not_silently_converted(self):
        p=self.dir/'gray.png';Image.new('L',(1024,1024)).save(p)
        with self.assertRaises(ValueError): preprocess(p)

    def test_exchange_preserves_author_even_columns_and_channels(self):
        a=torch.arange(48.).reshape(1,3,4,4);b=a+100
        x,y=exchange(a,b,'spatial')
        torch.testing.assert_close(x[...,::2],b[...,::2]);torch.testing.assert_close(y[...,1::2],b[...,1::2])
        x,y=exchange(a,b,'channel')
        torch.testing.assert_close(x[:,::2],b[:,::2]);torch.testing.assert_close(y[:,1::2],b[:,1::2])

    def test_zero_flow_warp_preserves_grid(self):
        x=torch.rand(1,3,8,9)
        torch.testing.assert_close(FDAF.warp(x,torch.zeros(1,2,8,9)),x,atol=1e-6,rtol=1e-6)

    def test_whu_namespace_mapping_is_bijective_and_preserves_values(self):
        from algorithms.tinycd_whu.inference import migrate_state, RENAMES
        state={k:torch.rand(2,2) for k in RENAMES}
        state['other']=torch.tensor([5.])
        mapped=migrate_state(state)
        self.assertEqual(len(mapped),len(state))
        for k,v in state.items(): self.assertIs(mapped[RENAMES.get(k,k)],v)
        state[next(iter(RENAMES.values()))]=torch.zeros(1)
        with self.assertRaises(ValueError): migrate_state(state)

if __name__=='__main__': unittest.main()
