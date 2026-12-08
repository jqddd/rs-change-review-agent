"""Iteratively reweighted multivariate alteration detection (weighted CCA).

Independent numerical implementation of Nielsen's IR-MAD. No trained weights.
Chi-square tails are model-based scores, not calibrated change confidence.
"""
import time
import numpy as np
from scipy.stats import chi2
from algorithms.multidomain_common import *

def irmad(before,after,*,max_iterations=50,tolerance=1e-4,eigenvalue_floor=1e-8):
    x=np.asarray(before,np.float64);y=np.asarray(after,np.float64)
    if x.ndim!=2 or y.shape!=x.shape or not 2<=x.shape[1]<=32 or len(x)<max(50,10*x.shape[1]):raise ValueError('IR-MAD expects matched NxB arrays: 2..32 bands, N>=max(50,10B)')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('IR-MAD requires finite valid samples')
    integer(max_iterations,'max_iterations',1,100);finite(tolerance,'tolerance',1e-8,0.1);finite(eigenvalue_floor,'eigenvalue_floor',1e-12,1e-3)
    n,b=x.shape;weights=np.ones(n);previous=None;history=[];converged=False
    def whiten(cov):
        val,vec=np.linalg.eigh(cov);scale=float(val.max())
        if scale<=0 or val.min()<=scale*eigenvalue_floor:raise ValueError('Rank-deficient or ill-conditioned weighted covariance; remove redundant/constant bands upstream')
        return (vec/np.sqrt(val))@vec.T
    for it in range(max_iterations):
        total=weights.sum();denom=total-(weights@weights)/total
        effective=total**2/(weights@weights)
        if effective<max(20,5*b) or denom<=0:raise ValueError('Too few effective unchanged samples for stable weighted CCA')
        xc=x-(weights[:,None]*x).sum(0)/total;yc=y-(weights[:,None]*y).sum(0)/total
        sxx=xc.T@(weights[:,None]*xc)/denom;syy=yc.T@(weights[:,None]*yc)/denom;sxy=xc.T@(weights[:,None]*yc)/denom
        wx,wy=whiten(sxx),whiten(syy)
        u,rho,vt=np.linalg.svd(wx@sxy@wy,full_matrices=False);rho=np.clip(rho,0,1)
        # SVD fixes the signs of each paired variate so its covariance is positive.
        mad=xc@(wx@u)-yc@(wy@vt.T)
        variance=np.maximum(2*(1-rho),1e-10)
        score=np.sum(mad**2/variance,axis=1)
        delta=None if previous is None else float(np.max(np.abs(previous-rho)))
        history.append({'iteration':it+1,'correlations':rho.tolist(),'maximum_correlation_delta':delta,'effective_samples':float(effective)})
        if delta is not None and delta<tolerance:converged=True;break
        previous=rho;weights=np.maximum(chi2.sf(score,df=b),1e-12)
    return {'mad':mad,'chi_square':score,'unchanged_tail':chi2.sf(score,b),'canonical_correlations':rho,'iterations':it+1,'converged':converged,'history':history}

def prepare_inputs(analysis_manifest):
    p,m=manifest(analysis_manifest,'irmad');dated_pair(m);files={p};grid=None;arrays=[];joint=None
    ids=[];meta=[]
    for phase in ('before','after'):
        obs=m[phase]
        if obs.get('modality')!='optical' or obs.get('unit') not in ('surface_reflectance','toa_reflectance'):raise ValueError('IR-MAD requires optical physical reflectance, not display RGB or SAR')
        if not isinstance(obs.get('sensor'),str) or not obs['sensor'].strip():raise ValueError('sensor required')
        names=obs.get('band_ids')
        if not isinstance(names,list) or not 2<=len(names)<=32 or any(not isinstance(x,str) or not x for x in names) or len(set(names))!=len(names):raise ValueError('2..32 unique ordered band_ids required')
        path=local_file(obs.get('path'),p.parent);files.add(path);a,v,g=raster(path,obs.get('bands'),grid);grid=grid or g
        if len(a)!=len(names):raise ValueError('band_ids must match selected bands')
        scale=finite(obs.get('scale'),'scale',1e-12,100);offset=finite(obs.get('offset'),'offset',-100,100);a=a*scale+offset
        v&=quality(obs.get('valid_mask'),p.parent,grid,files)
        if np.any((a[:,v]<-.1)|(a[:,v]>1.5)):raise ValueError('Reflectance outside[-0.1,1.5]; verify scale and QA')
        arrays.append(a);joint=v if joint is None else joint&v;ids.append(names);meta.append((obs['sensor'],obs['unit']))
    if ids[0]!=ids[1] or meta[0]!=meta[1]:raise ValueError('Sensor, units and ordered band identities must match; harmonize upstream')
    if m.get('aligned') is not True:raise ValueError('Explicit aligned=true declaration required; matching grids do not verify image alignment')
    policy=m.get('policy',{})
    if policy.get('calibration_status')!='experimental':raise ValueError('Explicit experimental policy required')
    finite(policy.get('change_tail_threshold'),'change_tail_threshold',1e-9,.25)
    return p,m,files,grid,arrays,joint,policy

def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();p,m,files,grid,(a,b),valid,policy=prepare_inputs(analysis_manifest)
    r=irmad(a[:,valid].T,b[:,valid].T,max_iterations=policy.get('max_iterations',50),tolerance=policy.get('tolerance',1e-4))
    run_id,d=output_directory(output_dir,'irmad',files);artifacts=[]
    for kind,values in [('chi_square',r['chi_square']),('unchanged_tail',r['unchanged_tail'])]:
        image=np.full(valid.shape,NODATA,np.float32);image[valid]=values;artifacts.append(write_raster(d,kind,image,grid,NODATA))
    variates=np.full(a.shape,NODATA,np.float32);variates[:,valid]=r['mad'].T;artifacts.append(write_raster(d,'mad_variates',variates,grid,NODATA))
    labels=np.full(valid.shape,255,np.uint8);labels[valid]=(r['unchanged_tail']<policy['change_tail_threshold']).astype(np.uint8)
    artifacts.extend([write_raster(d,'mask_label',labels,grid,255,{'0':'below_threshold','1':'spectral_change_candidate','255':'invalid'}),write_raster(d,'valid_mask',valid.astype(np.uint8),grid,None)])
    return finish(run_id,d,f'IR-MAD produced {int((labels==1).sum())} spectral-change candidate pixels.',artifacts,
        {'candidate_pixels':int((labels==1).sum()),'valid_pixels':int(valid.sum()),'iterations':r['iterations'],'converged':r['converged'],'iteration_history':r['history'],'policy':policy},
        ['Class-agnostic spectral candidates; no building/forest/change-cause classification.','Chi-square tails rely on the unchanged Gaussian model; they are not calibrated probabilities.','Alignment and QA are caller declarations. Iteration-budget exhaustion is reported, not hidden.'],
        {'algorithm':'IR-MAD weighted CCA','device':'cpu','weights':'not_applicable','input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'sources':['https://doi.org/10.1109/TIP.2006.888195']},started,files)
