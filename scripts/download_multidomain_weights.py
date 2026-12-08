"""Download fixed public task weights and verify SHA256; never train models.

Run with any Python3.11. Optional --proxy applies only to these curl subprocesses.
Tensor-only FloodViT conversion is a separate audited preparation step.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BIFA='https://raw.githubusercontent.com/zmoka-zht/BiFA/4b439a449f27d51555273d4d5b8ac36b5befa40d/experiments/pretrain/'
ASSETS={
 'bifa_sysu':('bifa/SYSU.pth',BIFA+'SYSU.pth','eebc9903582f8b02afe0464a875ae5dcf1c8ae01a1def7696d647d9635e534c9'),
 'bifa_dsifn':('bifa/DSIFN.pth',BIFA+'DSIFN.pth','bb9ee161fa5aae3e47cc505aa6eed197f077ad040a033e3e9675b709698f3034'),
 'bifa_clcd':('bifa/CLCD.pth',BIFA+'CLCD.pth','33e7ef9b34c1a437b58de2fdce8cf4610cda59fd79c6f8177ec37f452a7b1ae3'),
 'worldfloods':('worldfloods/model.pt','https://huggingface.co/isp-uv-es/ml4floods/resolve/main/models/WF2_unetv2_rgbi/model.pt','f2ffb06e3d2ed71501267492e2b253548ddc113e95f40f19367e97734689f5b8'),
 'floodvit':('floodvit/floodvit.pt','https://www.dropbox.com/scl/fi/srw7u4cw1gtxrf4xzmsh7/floodvit.pt?rlkey=snskpq1qrdav5u2jya8k2bocg&dl=1','baab500abd89b7b383a675ae9b6916dcd8589b71f87c6b23444150400e56e74e'),
 'bright':('changemamba_bright/ckpt_ChangeMamba_bright_standard_ML_split.pth','https://zenodo.org/records/15479555/files/ckpt_ChangeMamba_bright_standard_ML_split.pth?download=1','83fe78691f3ef5b1eea5c774a3663f5f3d64069a06161bc569b31310a5c067b2'),
 'prithvi_burn':('prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt','https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars/resolve/a3f2c410e45b8ac7417976614528a872f024d831/Prithvi_EO_V2_300M_BurnScars.pt','0c5f9334be9a75c9006387ab8f3dc05a55ea7fb5ef7956717316be57c62954d3')}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--models',default='bifa_sysu,bifa_dsifn,bifa_clcd,worldfloods,floodvit,prithvi_burn',help='Comma-separated fixed names; bright is opt-in because its graph is currently incompatible');parser.add_argument('--proxy');args=parser.parse_args()
    names=args.models.split(',')
    if any(name not in ASSETS for name in names):parser.error('Unknown model; choose '+','.join(ASSETS))
    for name in names:
        relative,url,expected=ASSETS[name];target=ROOT/'RS-Weight'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=expected:raise RuntimeError(f'{target}: existing file hash mismatch; not overwritten')
            print(name+': verified existing file',flush=True);continue
        partial=target.with_suffix(target.suffix+'.part');cmd=['curl.exe','-L','--fail','--retry','2','--max-time','1800','-o',str(partial)]
        if args.proxy:cmd+=['--proxy',args.proxy]
        subprocess.run([*cmd,url],check=True)
        if digest(partial)!=expected:raise RuntimeError(f'{name}: downloaded hash mismatch; partial retained for inspection')
        partial.rename(target);print(name+': downloaded and verified',flush=True)
    print('For FloodViT run scripts/prepare_floodvit_checkpoint.py in the multidomain environment. Landslide4Sense weights are not bundled; BRIGHT remains blocked until the graph is verified.')
if __name__=='__main__':main()
