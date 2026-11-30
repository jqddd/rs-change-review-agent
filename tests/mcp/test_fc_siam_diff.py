"""T14 data contracts; fake outputs below are explicitly not learned-model evidence."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from algorithms.fc_siam_diff.inference import prepare_inputs,run_manifest
from scripts.make_fc_siam_diff_fixture import create_fixture


class FakeBackend:
    def predict(self,*arrays):
        p=np.full((96,96),.25,np.float32);p[20:28,30:42]=.75
        return {'probability':p,'labels':(p>.5).astype(np.uint8)}
    def provenance(self):return {'device':'cpu','algorithm':'explicit_contract_fake','real_model_executed':False}


class FCSiamDiffContracts(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir=ROOT/'work/mcp-temp');self.addCleanup(temporary.cleanup)
        self.directory=Path(temporary.name);self.manifest=create_fixture(self.directory/'fixture');self.out=self.directory/'out'
    def edit(self,callback):
        m=json.loads(self.manifest.read_text());callback(m);self.manifest.write_text(json.dumps(m),encoding='utf-8')
    def prepare(self):return prepare_inputs(str(self.manifest))
    def test_shape_validity_and_window_transform(self):
        result=self.prepare()
        self.assertEqual(result['before'].shape,(13,96,96));self.assertEqual(int((~result['valid']).sum()),38)
        self.assertEqual(result['grid']['transform'],from_origin(500240,3199840,10,10))
    def test_statistics_are_full_scene_scalar_not_crop_or_per_band(self):
        result=self.prepare()
        with rasterio.open(self.manifest.parent/'before.tif') as source:a=source.read().astype(np.float64)*.0001
        valid=np.isfinite(a).all(axis=0)&(a[0]!=-.9999)
        # Read declared NoData validity directly to avoid floating comparison assumptions.
        with rasterio.open(self.manifest.parent/'before.tif') as source:valid=source.read_masks().all(axis=0)>0
        mean=a[:,valid].mean();std=a[:,valid].std()
        self.assertAlmostEqual(result['normalization']['before']['mean'],mean)
        expected=((a-mean)/std)[:,16:112,24:120]
        expected[:,~valid[16:112,24:120]]=0
        np.testing.assert_allclose(result['before'],expected,atol=1e-6)
    def test_l2a_is_not_zero_padded_to_thirteen_channels(self):
        self.edit(lambda m:m['before'].update(processing_level='L2A'))
        with self.assertRaisesRegex(ValueError,'L1C'):self.prepare()
    def test_qa_excluded_pixel_outside_crop_still_contributes_to_scene_statistics(self):
        original=self.prepare()
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:
            a=d.read();a[:,0,0]+=4000;d.write(a)
        with rasterio.open(self.manifest.parent/'before_valid.tif','r+') as d:
            q=d.read(1);q[0,0]=0;d.write(q,1)
        updated=self.prepare()
        self.assertGreater(updated['normalization']['before']['mean'],original['normalization']['before']['mean'])
        self.assertFalse(updated['normalization']['before']['quality_mask_used_for_statistics'])
        self.assertFalse(np.array_equal(updated['before'],original['before']))
        np.testing.assert_array_equal(updated['valid'],original['valid'])
    def test_missing_b10_rejected(self):
        self.edit(lambda m:m['before']['bands'].pop())
        with self.assertRaisesRegex(ValueError,'13'):self.prepare()
    def test_wrong_band_order_rejected(self):
        self.edit(lambda m:m['after']['bands'].reverse())
        with self.assertRaisesRegex(ValueError,'order'):self.prepare()
    def test_index_cannot_contradict_band_description(self):
        self.edit(lambda m:m['before']['bands'][0].update(band=2))
        with self.assertRaisesRegex(ValueError,'contradicts'):self.prepare()
    def test_native_resolution_metadata_required(self):
        self.edit(lambda m:m['before']['bands'][-1].update(native_resolution_m=10))
        with self.assertRaisesRegex(ValueError,'resolution'):self.prepare()
    def test_wrong_unit_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].update(unit='unspecified_raw_dn'))
        with self.assertRaisesRegex(ValueError,'unit'):self.prepare()
    def test_explicit_scale_required(self):
        self.edit(lambda m:m['before']['bands'][0].pop('scale'))
        with self.assertRaisesRegex(ValueError,'scale'):self.prepare()
    def test_channel_specific_scaling_not_silently_accepted(self):
        self.edit(lambda m:m['before']['bands'][0].update(scale=1))
        with self.assertRaisesRegex(ValueError,'same affine'):self.prepare()
    def test_reverse_dates_rejected(self):
        self.edit(lambda m:m['before'].update(date='2025-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):self.prepare()
    def test_context_required(self):
        self.edit(lambda m:m.pop('normalization_context'))
        with self.assertRaisesRegex(ValueError,'normalization_context'):self.prepare()
    def test_invalid_window_rejected(self):
        self.edit(lambda m:m['window'].update(col_off=100))
        with self.assertRaisesRegex(ValueError,'outside'):self.prepare()
    def test_context_grid_mismatch_rejected(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as d:d.transform=from_origin(500010,3200000,10,10)
        with self.assertRaisesRegex(ValueError,'grids differ'):self.prepare()
    def test_constant_scene_cannot_be_normalized(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:d.write(np.full((13,128,144),1000,np.float32))
        with self.assertRaisesRegex(ValueError,'standard deviation'):self.prepare()
    def test_all_invalid_quality_rejected(self):
        with rasterio.open(self.manifest.parent/'before_valid.tif','r+') as d:d.write(np.zeros((128,144),np.uint8),1)
        with self.assertRaisesRegex(ValueError,'jointly valid'):self.prepare()
    def test_mock_output_pipeline_preserves_crop_grid_and_nodata(self):
        with patch('algorithms.fc_siam_diff.inference.backend.get_backend',return_value=FakeBackend()):
            a=run_manifest(str(self.manifest),str(self.out));b=run_manifest(str(self.manifest),str(self.out))
        self.assertNotEqual(a['run_id'],b['run_id']);self.assertEqual(a['diagnostics']['invalid_pixels'],38)
        paths={x['kind']:x['path'] for x in a['artifacts']}
        with rasterio.open(paths['mask_label']) as d:
            self.assertEqual(d.transform,from_origin(500240,3199840,10,10));self.assertEqual(d.nodata,255)
            self.assertEqual(set(np.unique(d.read(1))),{0,1,255})
        self.assertFalse(a['provenance']['real_model_executed'])
    def test_validation_precedes_backend_loading(self):
        self.edit(lambda m:m['before']['bands'].pop())
        with patch('algorithms.fc_siam_diff.inference.backend.get_backend') as factory:
            with self.assertRaises(ValueError):run_manifest(str(self.manifest),str(self.out))
        factory.assert_not_called();self.assertFalse(self.out.exists())


if __name__=='__main__':unittest.main()
