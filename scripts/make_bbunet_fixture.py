"""Create explicitly synthetic T10 inputs for code/coordinate checks, not accuracy."""
from pathlib import Path
import json
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
S2_BANDS = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']


def create_fixture(directory: Path) -> Path:
    """Write 256x256 aligned S2-like/terrain rasters with intentional invalid areas."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    size = 256
    profile_path = ROOT / 'algorithms/bbunet/checkpoint.json'
    if profile_path.is_file():
        checkpoint_profile = json.loads(profile_path.read_text(encoding='utf-8'))
        if checkpoint_profile.get('bands', S2_BANDS) != S2_BANDS:
            raise ValueError('Synthetic fixture must be revised for changed checkpoint bands')
    rows, cols = np.indices((size, size), dtype=np.float32)
    before = np.stack([500 + index * 350 + cols * .3 + rows * .2
                       for index in range(len(S2_BANDS))]).astype(np.float32)
    after = before.copy()
    # Deliberate spectral perturbation only. It is not labelled as a real landslide.
    after[3, 80:128, 96:160] += 1200
    after[7:9, 80:128, 96:160] *= .55
    for values in (before, after):
        values[:, 200:202, 4:7] = -9999
    terrain = np.stack((1000 + 2 * cols + rows,
                        20 + 10 * cols / size,
                        360 * cols / size)).astype(np.float32)
    qa_before = np.ones((size, size), dtype=np.uint8)
    qa_before[:8, :8] = 0
    qa_after = np.ones_like(qa_before)
    qa_after[100:108, 100:108] = 0
    qa_terrain = np.ones_like(qa_before)
    qa_terrain[-8:, -8:] = 0
    grid = {'driver': 'GTiff', 'height': size, 'width': size,
            'crs': 'EPSG:32650', 'transform': from_origin(500000, 3200000, 10, 10),
            'compress': 'deflate'}
    for name, values in [('before', before), ('after', after)]:
        with rasterio.open(directory / f'{name}.tif', 'w', **grid,
                           count=len(S2_BANDS), dtype='float32', nodata=-9999) as dataset:
            dataset.write(values)
            for index, band_name in enumerate(S2_BANDS, start=1):
                dataset.set_band_description(index, band_name)
    with rasterio.open(directory / 'terrain.tif', 'w', **grid,
                       count=3, dtype='float32', nodata=-9999) as dataset:
        dataset.write(terrain)
        for index, name in enumerate(['elevation', 'slope', 'aspect'], start=1):
            dataset.set_band_description(index, name)
    for name, values in [('before_valid', qa_before), ('after_valid', qa_after),
                         ('terrain_valid', qa_terrain)]:
        with rasterio.open(directory / f'{name}.tif', 'w', **grid,
                           count=1, dtype='uint8', nodata=None) as dataset:
            dataset.write(values, 1)
    policy = json.loads((ROOT / 'configs/policies/bbunet_research_v1.json').read_text(encoding='utf-8'))
    (directory / 'policy.json').write_text(json.dumps(policy, indent=2), encoding='utf-8')
    phases = []
    for name, observed in [('before', '2023-07-01'), ('after', '2023-08-10')]:
        phases.append({'date': observed, 'processing_level': 'L2A',
                       'bands': [{'path': f'{name}.tif', 'band': index,
                                  'band_name': band_name, 'scale': .0001,
                                  'offset': 0, 'unit': 'surface_reflectance'}
                                 for index, band_name in enumerate(S2_BANDS, start=1)],
                       'valid_mask': f'{name}_valid.tif'})
    manifest = {
        'schema_version': '0.1', 'task': 'new_landslide_bbunet', 'sensor': 'Sentinel-2',
        'event_date': '2023-08-01', 'before': phases[0], 'after': phases[1],
        'terrain': {
            'elevation': {'path': 'terrain.tif', 'band': 1, 'scale': 1, 'offset': 0, 'unit': 'metre'},
            'slope': {'path': 'terrain.tif', 'band': 2, 'scale': 1, 'offset': 0, 'unit': 'degree'},
            'aspect': {'path': 'terrain.tif', 'band': 3, 'scale': 1, 'offset': 0, 'unit': 'degree'},
            'aspect_encoding': 'degrees_clockwise_from_north', 'valid_mask': 'terrain_valid.tif'},
        'policy_path': 'policy.json',
        'source': {'kind': 'synthetic', 'real_event': False, 'ground_truth': None,
                   'description': 'Constructed 256x256 10m projected S2-like spectral/terrain arrays. '
                                  'No real Sentinel-2 observation, event labels or landslide accuracy.'}}
    path = directory / 'analysis_manifest.json'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return path


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'RS-Dataset/mcp-smoke/t10'
    print(create_fixture(target))
