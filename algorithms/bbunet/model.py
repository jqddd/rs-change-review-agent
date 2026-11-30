"""Offline BBUnet architecture factory for a complete task checkpoint.

The vendored architecture comes from the author's MIT-licensed source. Encoder
bootstrap weights are deliberately not loaded: the caller must strictly load
the complete landslide task state_dict before using the model for inference.
"""
from argparse import Namespace
from collections.abc import Mapping

from .vendor.bbunet import BBUnet

S2_L2A_BANDS = (
    'B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08',
    'B8A', 'B09', 'B11', 'B12',
)
UPSTREAM_COMMIT = 'ce34d3ac02b80d4db7e542203b7e534649a46352'


def hparams_dict(hparams: Mapping | Namespace) -> dict:
    """Read the author's uppercase architecture hyperparameters without mutation."""
    if isinstance(hparams, Mapping):
        result = dict(hparams)
    elif isinstance(hparams, Namespace):
        result = dict(vars(hparams))
    else:
        raise ValueError('Checkpoint hparams must be an argparse.Namespace or dictionary')
    for key in ('MODEL', 'ENCODER', 'BANDS', 'N_CLASSES'):
        if key not in result:
            raise ValueError(f'Checkpoint hparams is missing required architecture key {key}')
    if result['MODEL'] != 'bbunet' or result['ENCODER'] != 'resnet18':
        raise ValueError('Only the official BBUnet ResNet18 task architecture is supported')
    bands = result['BANDS']
    if not isinstance(bands, (list, tuple)) or not bands or any(not isinstance(band, str) for band in bands):
        raise ValueError('Checkpoint BANDS must be a nonempty ordered list of S2-L2A band names')
    if len(set(bands)) != len(bands) or not set(bands).issubset(S2_L2A_BANDS):
        raise ValueError('Checkpoint BANDS contains duplicates or unsupported S2-L2A bands')
    classes = result['N_CLASSES']
    if isinstance(classes, bool) or not isinstance(classes, int) or classes not in (1, 2):
        raise ValueError('Checkpoint N_CLASSES must be 1 (binary logits) or 2 (two-class logits)')
    if result.get('ADD_DEM') is not None:
        raise ValueError('BBUnet uses its four-channel terrain encoder; additional UNet ADD_DEM strategies are unsupported')
    result['BANDS'] = list(bands)
    return result


def build_model(hparams: Mapping | Namespace) -> BBUnet:
    """Build the exact author BBUnet graph without network or pretrained files.

    Inputs are ordered ``model(before, after, terrain)`` with tensors BCHW.
    Terrain contains elevation/3000, slope/90, and the author's scaled half-angle
    sine/cosine aspect encoding. Output is raw logits, with no sigmoid/threshold.
    The returned model is in eval mode. This function never loads task weights.
    """
    params = hparams_dict(hparams)
    model = BBUnet(s2_in_channels=len(params['BANDS']), dem_in_channels=4,
                   classes=params['N_CLASSES'])
    return model.eval()
