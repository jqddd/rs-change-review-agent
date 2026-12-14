"""Original-label edge cases and original DataLoader memory-layout regression."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from scripts.evaluate_official_building_baselines import truth_for,c16_inputs
from mcp_services.mci_road.backend import RoadDetector,MEAN,STD
from algorithms.snunet.inference import SNUNet
from algorithms.ddpm_cd.inference import DDPMCD,fixed_noise
from torchvision.transforms import functional as TF


class OfficialPreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir='work/mcp-temp')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()

    def sample(self,array,domain='levir',foreground=255):
        path=self.root/'label.png';Image.fromarray(array).save(path)
        return {'dataset_id':domain,'foreground':foreground,'files':{'label':str(path)}}

    def test_official_254_label_is_not_silently_rewritten(self):
        sample=self.sample(np.array([[0,127,128,254,255]],np.uint8))
        self.assertEqual(truth_for(sample,'tinycd')[1].tolist(),[[False,True,True,True,True]])
        self.assertEqual(truth_for(sample,'bit')[1].tolist(),[[False,False,False,False,True]])
        self.assertEqual(truth_for(sample,'ddpm_cd')[1].tolist(),[[False,False,False,False,True]])
        self.assertEqual(truth_for(sample,'snunet')[1].tolist(),[[False,False,True,True,True]])

    def test_external_255_ignore_keeps_actual_change_class(self):
        sample=self.sample(np.array([[0,1,255]],np.uint8),'valaiscd',1)
        _,gt,valid=truth_for(sample,'snunet')
        self.assertEqual(gt.tolist(),[[False,True,False]])
        self.assertEqual(valid.tolist(),[[True,True,False]])

    def test_ambiguous_rgb_annotation_rejected(self):
        sample=self.sample(np.array([[[0,1,255]]],np.uint8))
        with self.assertRaisesRegex(ValueError,'Ambiguous'):truth_for(sample,'mci')

    def test_mci_matches_original_contiguous_dataset_tensor(self):
        image=(np.arange(256*256*3).reshape(256,256,3)%256).astype(np.uint8)
        path=self.root/'rgb.png';Image.fromarray(image).save(path)
        detector=RoadDetector.__new__(RoadDetector);detector.device=torch.device('cpu')
        actual=detector.preprocess(path)
        expected=image.astype(np.float32).transpose(2,0,1)
        for c in range(3):expected[c]-=MEAN[c];expected[c]/=STD[c]
        reference=torch.from_numpy(expected.copy()).unsqueeze(0)
        self.assertTrue(actual.is_contiguous())
        self.assertEqual(actual.stride(),reference.stride())
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)

    def test_c16_matches_opencd_rgb_normalization_and_layout(self):
        image=(np.arange(256*256*3).reshape(256,256,3)%256).astype(np.uint8)
        path=self.root/'rgb.png';Image.fromarray(image).save(path)
        actual=SNUNet._preprocess(path,'levir_c16')
        reference,_,shape=c16_inputs(path,path,resize_to=None)
        self.assertEqual(shape,(256,256));self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(actual,reference,rtol=1e-6,atol=1e-6)

    def test_ddpm_official_layout_preserves_seeded_noise_pixel_mapping(self):
        image=(np.arange(256*256*3).reshape(256,256,3)%256).astype(np.uint8)
        path=self.root/'rgb.png';Image.fromarray(image).save(path)
        actual=DDPMCD._preprocess(path)
        reference=(TF.to_tensor(Image.fromarray(image))*2-1).unsqueeze(0)
        self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
        with fixed_noise(0,torch.device('cpu')):noise_actual=torch.randn_like(actual)
        with fixed_noise(0,torch.device('cpu')):noise_reference=torch.randn_like(reference)
        torch.testing.assert_close(noise_actual,noise_reference,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
