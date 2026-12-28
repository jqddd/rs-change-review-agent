from base import *
import cv2
cv2.setNumThreads(1)
def shape(m):
 r={'s_npix':int(m.sum())}
 n,ll,st,_=cv2.connectedComponentsWithStats(m,connectivity=8)
 a=np.sort(st[1:,4].astype(float))[::-1]
 r['s_max']=int(a[0])if a.size else 0
 r['s_blobs']=n-1
 r['s_second']=int(a[1]) if a.size>=2 else 0
 r['s_largest_frac']=r['s_max']/max(1,r['s_npix'])
 r['s_small_frac']=a[a<64].sum()/max(1,r['s_npix'])
 r['s_medium_cnt']=int((a>=64).sum())
 r['s_open_frac']=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)).sum()/max(1,r['s_npix'])
 r['s_edge_frac']=1-cv2.erode(m,np.ones((3,3),np.uint8)).sum()/max(1,r['s_npix'])
 r['s_border_frac']=1-m[8:-8,8:-8].sum()/max(1,r['s_npix'])
 r['s_spread']=float((m.reshape(8,32,8,32).sum(axis=(1,3))>0).mean())
 if n>1:
  p=st[1:,:];r['s_bboxfill']=float((p[:,4]**1.0/(p[:,2]*p[:,3]))@p[:,4]/m.sum())
 else:r['s_bboxfill']=0.
 return r
def visual(x0,y0,m):
 # All inputs are current RGB or the frozen mask. No evaluation truth enters.
 x=x0.astype('float32')/255.;y=y0.astype('float32')/255.
 fy=(m>0);neigh=(cv2.dilate(m,np.ones((13,13),np.uint8))>0)&(~fy)
 if not fy.any():return {}
 if not neigh.any():neigh=~fy
 if not neigh.any():neigh=fy
 def v(z):
  gray=cv2.cvtColor(z,cv2.COLOR_RGB2GRAY)
  lab=cv2.cvtColor(z,cv2.COLOR_RGB2LAB)
  lum=z.sum(axis=2)
  green=(2*z[:,:,1]-z[:,:,0]-z[:,:,2])/(lum+1e-2)
  rgg=(z[:,:,1]-z[:,:,0])/(z[:,:,1]+z[:,:,0]+1e-2)
  edge=np.abs(cv2.Laplacian(cv2.GaussianBlur(gray,(3,3),0),cv2.CV_32F))
  return {'light':gray,'green':green,'g_vs_r':rgg,'texture':edge,'a':lab[:,:,1]/100,'b':lab[:,:,2]/100}
 f,g=v(x),v(y);r={}
 for k,x1 in f.items():
  y1=g[k];delta=y1-x1
  r.update({k+'_bef':x1[fy].mean(),k+'_aft':y1[fy].mean(),k+'_chg':delta[fy].mean(),k+'_mag':np.abs(delta[fy]).mean(),k+'_std':delta[fy].std(),k+'_local':(delta[fy].mean()-delta[neigh].mean()),k+'_contrast':np.abs(delta[fy]).mean()-np.abs(delta[neigh]).mean()})
 for mod,xx,yy in [('rgb',x,y),('smooth',cv2.blur(x,(9,9)),cv2.blur(y,(9,9)))]:
  dif=np.abs(xx-yy).mean(axis=2)
  r[mod+'_dist']=dif[fy].mean()
  r[mod+'_contrast']=dif[fy].mean()-dif[neigh].mean()
  r[mod+'_p90']=np.percentile(dif[fy],90)
  r[mod+'_spread']=dif[fy].std()
  r[mod+'_global']=dif.mean()
  r[mod+'_scaled']=dif[fy].mean()/(dif.mean()+0.005)
 return {('v_'+k):float(q)for k,q in r.items()}
def aux(m,b):
 ab=int((m&b).sum());d=int(m.sum());e=int(b.sum())
 return dict(a_ab=ab,a_other=e,a_share=ab/max(d,1),a_bshare=ab/max(e,1),a_iou=ab/max(1,e+d-ab),a_dilated=int((m&cv2.dilate(b,np.ones((7,7),np.uint8))).sum())/max(1,d))
def control(r,tool):
 ref=r['controls'][tool];assert ref['ok']
 p=ref['outputs']['mask_label']
 return arr(p,ref['artifacts'][p],'L')
def run():
 t=time.time()
 old=oldorder();allrows=[]
 for split,b0,b1 in [('dev','66ba816b5e362ffc','5da662fdc095fe44'),('eval','298680de78d7f1df','10d8b7ef4c4fa363')]:
  entries=frame(split)
  if split=='dev':
   # Primary model in mixed run is identical to lookup for all five categories.
   v=original(split);ids=set(v.loc[(v.method=='agent')&(v.domain=='forest'),'id']);b1=next((D/'panels').glob('5da662*')).name
  else:ids=set(old.loc[old.tool==FC,'id'])
  assert len(ids)==(332 if split=='dev'else 354)
  c,real=mcp(b0),mcp(b1)
  for k in sorted(ids):
   r=fetch(c,k);entry=entries[k]
   x,y=[arr(entry['inputs'][ty],entry['pins'][entry['inputs'][ty]],'RGB') for ty in ('before','after')]
   l=fetch(real,k)['live']
   d=l['deliveries'][0];assert d['tool']==FC
   path=d['artifacts']['mask_label']
   m=arr(path,l['artifacts'][path],'L')
   ctrl=control(r,FC);assert np.array_equal(m,ctrl)
   a=control(r,AU)
   data=dict(id=k,split=split,status=l['status'],tool=d['tool'],mask_sha=l['artifacts'][path],**shape(m),**visual(x,y,m),**aux(m,a))
   allrows.append(data)
   if len(allrows)%150==0:print(split,len(allrows),round(time.time()-t,2),flush=True)
 df=pd.DataFrame(allrows)
 assert len(df)==df.id.nunique()==686
 assert not df[df.s_npix>0].isna().any().any()
 df.to_csv(root/'features.csv',index=False)
 print(df.groupby(['split','status']).size())
 print('verified',len(df),'mask pairs',sha(root/'features.csv'))
if __name__=='__main__':run()
