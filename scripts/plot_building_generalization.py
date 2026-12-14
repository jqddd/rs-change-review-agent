"""Export an audited cross-dataset F1 figure; no network or model execution."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/building-generalization-20261208/frozen-v1'


def main():
    data=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    audit=json.loads((OUT/'validation.json').read_text(encoding='utf-8'))
    study=json.loads((OUT/'study.json').read_text(encoding='utf-8'))
    if not audit['passed'] or data['study_sha256']!=audit['study_sha256']:
        raise ValueError('Audited benchmark required')
    names=study['order']; domains=['levir','whu','s2looking','valaiscd']
    labels={'tinycd':'TinyCD-LEVIR','tinycd_whu':'TinyCD-WHU','bit':'BIT-LEVIR',
            'changeformer':'ChangeFormer-LEVIR','mci':'MCI-LEVIR-MCI','snunet_tile':'SNUNet-C16-LEVIR',
            'ddpm_cd':'DDPM-CD-LEVIR','changer':'Changer-S2Looking (1024 context)',
            'anychange':'AnyChange / SAM ViT-B (class-agnostic)'}
    values=np.array([[data['profiles'][n]['scores'].get(d,{}).get('f1',np.nan)*100 for d in domains] for n in names])
    fig,ax=plt.subplots(figsize=(12.4,6.9))
    cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#ececec')
    image=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=100,cmap=cmap,aspect='auto')
    ax.set_xticks(range(4),['LEVIR-CD\n64 crops','WHU-CD mirror\n64 crops','S2Looking\n64 crops','ValaisCD-Sion\n64 crops'])
    ax.set_yticks(range(len(names)),[labels[n] for n in names])
    ax.set_xlabel('Evaluation dataset / fixed RGB256 cohort',labelpad=12)
    ax.set_ylabel('Frozen model / checkpoint configuration')
    for i,name in enumerate(names):
        for j,domain in enumerate(domains):
            value=values[i,j]
            text='Unsupported\nnative size' if np.isnan(value) else f'{value:.2f}%'
            if domain==study['profiles'][name]['trained_on']:text+='  T'
            if name=='mci' and domain=='levir':text+='  R'
            ax.text(j,i,text,ha='center',va='center',fontsize=10,color='white' if value>65 else '#1b1b1b')
    ax.axhline(7.5,color='#555555',linewidth=.8)
    fig.colorbar(image,ax=ax,label='Building-change foreground F1 (%)',shrink=.85)
    ax.set_title('Cross-dataset transfer screening: strong native scores do not imply stable transfer',fontsize=13,pad=15)
    fig.text(.01,.025,'T = declared task-training domain; R = related source, overlap not excluded. Changer uses real 1024 parent context.\nAnyChange scores class-agnostic proposal unions (offline grid32). Previously examined screening cohort; not a fresh blind test.\nSource: local frozen prediction masks and pixel labels, 2026-12-08. Full protocols and SHA256 records accompany this figure.',fontsize=8,color='#444444')
    fig.tight_layout(rect=(0,.12,1,1))
    for ext in ('png','svg'):fig.savefig(OUT/('transfer-f1.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    print(OUT/'transfer-f1.png')


if __name__=='__main__':main()
