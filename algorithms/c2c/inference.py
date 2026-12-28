"""Exact, unsigned, directed T2-to-T1 nearest-neighbour cloud distance."""
import csv
import time
import numpy as np
from scipy.spatial import cKDTree
from algorithms.multidomain_common import *

def distances(before,after):
    a=np.asarray(before,np.float64);b=np.asarray(after,np.float64)
    if any(x.ndim!=2 or x.shape[1]!=3 or not 1<=len(x)<=200000 or not np.isfinite(x).all() for x in (a,b)):raise ValueError('Expected finite Nx3 point arrays, up to200000 points each')
    return cKDTree(a).query(b,k=1,eps=0,workers=1)

def prepare_inputs(analysis_manifest):
    p,m=manifest(analysis_manifest,'pointcloud_c2c');dated_pair(m);files={p};clouds=[];frames=[]
    for phase in ('before','after'):
        obs=m[phase];frame=obs.get('coordinate_system',{})
        if frame.get('unit')!='metre' or frame.get('type') not in ('local_cartesian','projected') or not all(isinstance(frame.get(k),str) and frame[k].strip() for k in ('id','vertical_reference')):raise ValueError('Explicit same-frame Cartesian metre coordinates and vertical reference required')
        if obs.get('format')!='xyz_csv':raise ValueError('Only xyz_csv supported')
        path=local_file(obs.get('path'),p.parent);files.add(path)
        if path.stat().st_size>60_000_000:raise ValueError('Point CSV exceeds60MB')
        with path.open(encoding='utf-8-sig') as stream:
            if stream.readline().strip()!='x,y,z':raise ValueError('Exact x,y,z CSV header required')
        cloud=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2);clouds.append(cloud);frames.append(frame)
    if frames[0]!=frames[1] or m.get('aligned') is not True:raise ValueError('Matched coordinate systems and aligned=true required')
    if m.get('common_coverage_verified') is not True:raise ValueError('common_coverage_verified=true required; acquisition coverage/occlusion differences can cause false changes')
    error=finite(m.get('registration_error_m'),'registration_error_m',0,10)
    policy=m.get('policy',{})
    if policy.get('calibration_status')!='experimental':raise ValueError('Experimental policy required')
    threshold=finite(policy.get('distance_threshold_m'),'distance_threshold_m',1e-6,1000)
    if threshold<=error:raise ValueError('Distance threshold must exceed the declared registration error')
    if any(x.ndim!=2 or x.shape[1]!=3 or not 1<=len(x)<=200000 or not np.isfinite(x).all() for x in clouds):
        raise ValueError('Expected finite Nx3 point arrays, up to200000 points each')
    return m,files,clouds,frames,error,policy,threshold

def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter()
    m,files,clouds,frames,error,policy,threshold=prepare_inputs(analysis_manifest)
    distance,index=distances(*clouds);labels=(distance>threshold).astype(np.uint8)
    run_id,d=output_directory(output_dir,'c2c',files);path=d/'point_changes.csv'
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['after_point_index','x','y','z','nearest_before_index','distance_m','change_label'])
        for i,point in enumerate(clouds[1]):writer.writerow([i,*point,int(index[i]),float(distance[i]),int(labels[i])])
    return finish(run_id,d,f'{int(labels.sum())} T2 points exceed the directed C2C distance threshold.',
        [{'kind':'point_changes','path':str(path),'coordinate_system':frames[0],'direction':'after_to_before','distance_unit':'metre','signed':False,'labels':{'0':'within_threshold','1':'distance_candidate'}}],
        {'after_points':len(distance),'before_points':len(clouds[0]),'candidate_points':int(labels.sum()),'maximum_distance_m':float(distance.max()),'mean_distance_m':float(distance.mean()),'policy':policy,'registration_error_m':error},
        ['Unsigned directed nearest-neighbour distance; not M3C2 significance, displacement, volume or semantic damage.','Sampling density, occlusion and acquisition coverage can create distance candidates. This direction alone does not detect removals that leave no T2 points.'],
        {'algorithm':'Exact directed cloud-to-cloud nearest neighbour','device':'cpu','weights':'not_applicable','direction':'after_to_before','input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'sources':['https://www.cloudcompare.org/doc/wiki/index.php/Cloud-to-Cloud_Distance']},started,files)
