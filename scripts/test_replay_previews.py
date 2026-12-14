"""Render raster evidence for the viewer, using an existing raster service environment.

Only display files are written. Algorithm inputs are never resampled or overwritten.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image, ImageDraw

DW_COLORS = np.array([[65,155,223],[57,125,73],[136,176,83],[122,135,198],
                     [228,150,53],[223,195,90],[196,40,27],[165,155,143],[179,159,225]],dtype=np.uint8)
DW_LABELS = ['水体','树木','草地','淹水植被','农作物','灌木','建设用地','裸地','冰雪']


def render(jobs, assets):
    assets=Path(assets); prepared=[]; ranges={}; results={}
    for job in jobs:
        path=Path(job['path'])
        try:
            with rasterio.open(path) as src:
                factor=min(1,768/max(src.width,src.height))
                h,w=max(1,round(src.height*factor)),max(1,round(src.width*factor))
                values=src.read(out_shape=(src.count,h,w),masked=True,resampling=Resampling.nearest)
                band_names={int(k):v for k,v in job.get('bands',{}).items()}
                is_mask=job.get('is_mask',False)
                channels=[]
                if src.count>=3 and job.get('probabilities'):
                    mode='probability'
                elif src.count==3 and src.dtypes[0]=='uint8':
                    mode='rgb';channels=[1,2,3]
                elif src.count>=3:
                    normalized={v.get('name','').upper():k for k,v in band_names.items()}
                    if all(x in normalized for x in ['B04','B03','B02']):
                        channels=[normalized[x] for x in ['B04','B03','B02']]
                    else:
                        channels=[1,2,3]
                    mode='composite'
                else:
                    mode='mask' if is_mask else 'gray'
                item={**job,'values':values,'width':src.width,'height':src.height,'channels':channels,
                      'mode':mode,'band_names':band_names,'dtype':src.dtypes[0]}
            for b in range(1,values.shape[0]+1):
                meta=band_names.get(b,{})
                scale=float(meta.get('scale',1));offset=float(meta.get('offset',0))
                arr=np.ma.masked_invalid(values[b-1].astype(np.float64)*scale+offset)
                item.setdefault('scaled',{})[b]=arr
                group=(job.get('comparison_group',str(path)),meta.get('name',f'band_{b}'),meta.get('unit',''))
                item.setdefault('range_keys',{})[b]=group
                if not is_mask and not job.get('probabilities') and not (mode=='rgb'):
                    valid=arr.compressed();valid=valid[np.isfinite(valid)]
                    if valid.size:ranges.setdefault(group,[]).append(valid)
            prepared.append(item)
        except Exception as exc:
            results[job['id']]={'preview_error':f'{type(exc).__name__}: {exc}'}
    for key,arrays in ranges.items():
        low,high=np.percentile(np.concatenate(arrays),[2,98])
        if high<=low:high=low+1
        ranges[key]=(float(low),float(high))

    def display_band(item,b):
        arr=item['scaled'][b]
        if item.get('is_mask'):low,high=0,1
        elif item.get('probabilities'):low,high=0,1
        else:low,high=ranges.get(item['range_keys'][b],(0,1))
        out=np.clip((arr.filled(low)-low)/(high-low),0,1)*255
        out=np.nan_to_num(out,nan=0,posinf=255,neginf=0).astype('uint8')
        valid=~np.ma.getmaskarray(arr)&np.isfinite(arr.filled(np.nan))
        rgb=np.stack([out,out,out],axis=-1);rgb[~valid]=[220,225,230]
        return rgb,[low,high]

    def save(array,name):
        Image.fromarray(array).save(assets/name)
        return 'assets/'+name

    for item in prepared:
        identity=hashlib.sha256(json.dumps({k:v for k,v in item.items() if k in
            ('id','path','bands','comparison_group','point')},sort_keys=True).encode()).hexdigest()[:20]
        mode=item['mode'];v=item['values'];channels=item['channels'];legend=[]
        if mode=='probability':
            rgb=DW_COLORS[np.argmax(v.filled(-np.inf),axis=0)%len(DW_COLORS)]
            rgb[np.all(np.ma.getmaskarray(v),axis=0)]=[220,225,230]
            note='九类概率最大值对应类别的着色预览；不是原始 RGB，也不是变化检测结果。'
            legend=[{'label':label,'color':'#'+''.join(f'{x:02x}' for x in color)} for label,color in zip(DW_LABELS,DW_COLORS)]
        elif mode=='rgb':
            rgb=np.moveaxis(v[:3].filled(0),0,-1).astype('uint8')
            rgb[np.any(np.ma.getmaskarray(v[:3]),axis=0)]=[220,225,230]
            note='原始 RGB 通道预览；仅缩放显示尺寸，未修改模型输入。'
        elif mode=='composite':
            rgb=np.stack([display_band(item,b)[0][:,:,0] for b in channels],axis=-1)
            rgb[np.any(np.ma.getmaskarray(v[np.array(channels)-1]),axis=0)]=[220,225,230]
            chosen=', '.join(item['band_names'].get(b,{}).get('name',f'波段 {b}') for b in channels)
            note=f'显示通道 R/G/B = {chosen}；同组两期共用 2–98% 显示拉伸，不代表天然 RGB。'
        else:
            rgb,_=display_band(item,1)
            note='二值辅助图层：黑色为 0，白色为 1；浅灰为文件 NoData。' if mode=='mask' else '波段 1 灰度预览；同组两期共用 2–98% 显示拉伸，浅灰为文件 NoData。'
        result={'preview_url':save(rgb,identity+'.png'),'preview_note':note,'preview_legend':legend,
                'raster':{'width':item['width'],'height':item['height'],'bands':v.shape[0],'dtype':item['dtype']},'band_previews':[]}
        if v.shape[0]>1:
            for b in range(1,v.shape[0]+1):
                arr,limits=display_band(item,b)
                result['band_previews'].append({'kind':'input_band','label':item['band_names'].get(b,{}).get('name',f'波段 {b}'),
                    'preview_url':save(arr,f'{identity}-b{b}.png'),'preview_note':f'波段 {b}；显示范围 {limits[0]:.5g} 至 {limits[1]:.5g}，不修改输入数值。'})
        if item.get('point'):
            point=item['point'];im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
            x=(point['x']+.5)*im.width/item['width'];y=(point['y']+.5)*im.height/item['height'];r=7
            draw.ellipse((x-r,y-r,x+r,y+r),outline='white',width=3)
            draw.line((x-r-3,y,x+r+3,y),fill='#ff3567',width=2);draw.line((x,y-r-3,x,y+r+3),fill='#ff3567',width=2)
            name=identity+'-point.png';im.save(assets/name)
            result['point_preview']={'kind':'point_prompt','label':f"提示点 ({point['x']}, {point['y']}) · {point['temporal']}",
                'preview_url':'assets/'+name,'preview_note':'仅在展示副本上标记；原图像素坐标从 0 开始，x 为列，y 为行。'}
        results[item['id']]=result
    return results


if __name__=='__main__':
    request=json.loads(sys.stdin.read())
    result=render(request['jobs'],request['assets'])
    sys.stdout.write(json.dumps(result,ensure_ascii=True))
