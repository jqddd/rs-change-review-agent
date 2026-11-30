"""Offline conversion of the hash-pinned official BBUnet task checkpoint.

Only use this CLI on the source file linked in algorithms/bbunet/README.md.
The MCP server never deserializes a user-selected legacy pickle checkpoint.
"""
from argparse import ArgumentParser, Namespace
import hashlib
import json
from pathlib import Path
import pickletools
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def prepare(original):
    import torch

    profile = json.loads((ROOT/'algorithms/bbunet/checkpoint.json').read_text(encoding='utf-8'))
    source = profile['upstream']
    original = Path(original).expanduser().resolve()
    if (not original.is_file() or original.stat().st_size!=source['original_size_bytes']
            or sha256(original)!=source['original_sha256']):
        raise ValueError('Original file must match the pinned official BBUnet task checkpoint size and SHA256')
    allowed = {('collections','OrderedDict'),('argparse','Namespace'),
               ('torch._utils','_rebuild_tensor_v2'),('torch','FloatStorage'),('torch','LongStorage')}
    with zipfile.ZipFile(original) as archive:
        if archive.testzip() is not None:
            raise ValueError('Checkpoint ZIP CRC check failed')
        member = next(name for name in archive.namelist() if name.endswith('/data.pkl'))
        for opcode,arg,_ in pickletools.genops(archive.read(member)):
            if opcode.name=='GLOBAL' and tuple(arg.split(' ')) not in allowed:
                raise ValueError(f'Unexpected pickle global: {arg}')
            if opcode.name in {'STACK_GLOBAL','EXT1','EXT2','EXT4'}:
                raise ValueError('Unexpected pickle extension opcode')
    # Legacy pickle is accepted only AFTER exact known-file hash and metadata audit.
    checkpoint = torch.load(original,map_location='cpu',weights_only=False)
    params = vars(checkpoint['hparams']) if isinstance(checkpoint['hparams'],Namespace) else dict(checkpoint['hparams'])
    if params!=profile['model_hparams']:
        raise ValueError('Official checkpoint hparams differ from pinned deployment metadata')
    state = checkpoint['state_dict']
    if len(state)!=432 or any(not isinstance(k,str) or not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for k,v in state.items()):
        raise ValueError('Expected all 432 finite official task state tensors')
    target = (ROOT/'RS-Weight/bbunet'/profile['filename']).resolve()
    if not target.is_relative_to((ROOT/'RS-Weight/bbunet').resolve()):
        raise ValueError('Derived checkpoint path escaped its central directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha256(target)!=profile['sha256']:
            raise ValueError('Existing derived file has an unexpected hash; it was not overwritten')
    else:
        with tempfile.TemporaryDirectory(prefix='bbunet-convert-',dir=target.parent) as temporary:
            candidate = (Path(temporary)/target.name).resolve()
            if not candidate.is_relative_to(target.parent):
                raise ValueError('Temporary checkpoint escaped its central directory')
            torch.save(state,candidate)
            if sha256(candidate)!=profile['sha256']:
                raise ValueError('Derived serialization hash differs; use the locked PyTorch environment')
            candidate.replace(target)
    loaded = torch.load(target,map_location='cpu',weights_only=True)
    if list(loaded)!=list(state) or any(not torch.equal(loaded[k],v) for k,v in state.items()):
        raise ValueError('Derived state tensors differ from the author task checkpoint')
    return {'status':'passed','original':str(original),'original_sha256':source['original_sha256'],
            'derived':str(target),'derived_sha256':profile['sha256'],'tensor_count':len(state),
            'tensors_unchanged':True,'runtime_weights_only':True}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,default=ROOT/'RS-Weight/bbunet/bbunet_r18.pt')
    args=parser.parse_args()
    try:
        print(json.dumps(prepare(args.original),ensure_ascii=False,indent=2))
    except (ValueError,OSError,KeyError,zipfile.BadZipFile) as exc:
        print(f'BBUnet checkpoint preparation failed: {exc}',file=sys.stderr)
        raise SystemExit(1)
