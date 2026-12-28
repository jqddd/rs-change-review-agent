"""Separate local evidence experiment. Independent of the original detector and the task router."""
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
def describe(pair):
    """uint8 Nx2x256x256x3 → Nx19x64x64. Local means, variations and paired contrast."""
    p=pair.permute(0,1,4,2,3).float()*(1/255)
    a,b=p[:,0],p[:,1]
    ga,gb=a.mean(1,keepdim=True),b.mean(1,keepdim=True)
    joint=torch.cat([a,b,ga**2,gb**2,ga*gb,(b-a).abs()],1)
    m=F.avg_pool2d(joint,4)
    aa,bb=m[:,:3],m[:,3:6]
    x,y=aa.mean(1,keepdim=True),bb.mean(1,keepdim=True)
    sx=(m[:,6:7]-x*x).clamp_min(0)
    sy=(m[:,7:8]-y*y).clamp_min(0)
    corr=(m[:,8:9]-x*y)/torch.sqrt((sx+.00012)*(sy+.00012))
    def color(z,gs):
        col=(z[:,1:2]-z[:,0:1])/(gs+.05)
        sat=(z[:,1:2]-z[:,2:3])/(gs+.05)
        return torch.cat((col,sat),1)
    col1,col2=color(aa,x),color(bb,y)
    return torch.cat([(aa-.36)*5,(bb-.36)*5,(bb-aa)*5, m[:,9:12]*5, col1*4,col2*4,
                      (torch.sqrt(sx)-.05)*12,(torch.sqrt(sy)-.05)*12,corr],1)
def block(i,o,d=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride=d,padding=1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Support(nn.Module):
    def __init__(self,w=16):
        super().__init__()
        self.local=nn.Sequential(block(19,w),block(w,w))
        self.middle=nn.Sequential(block(w,w+8,2),block(w+8,w+8))
        self.wide=nn.Sequential(block(w+8,w+16,2),block(w+16,w+16),block(w+16,w+16))
        self.join=nn.Sequential(block(2*w+24,w+8),block(w+8,w+8))
        self.final=nn.Sequential(block(2*w+8,w),nn.Conv2d(w,1,1))
    def forward(self,x):
        a=self.local(x)
        b=self.middle(a)
        c=self.wide(b)
        mix=self.join(torch.cat((b,F.interpolate(c,scale_factor=2,mode='nearest')),1))
        return self.final(torch.cat((a,F.interpolate(mix,scale_factor=2,mode='nearest')),1))
def target(y):
    return F.avg_pool2d(y.float().unsqueeze(1),4)
def loss(pred,y):
    ce=F.binary_cross_entropy_with_logits(pred,y,reduction='none')
    prob=pred.sigmoid()
    dice=(2*(prob*y).sum((2,3))+1)/((prob+y).sum((2,3))+1)
    p=(y.sum((2,3))>0).float()
    return (ce*(1+3*y)).mean()+(1-dice).mul(p).mean()*.36
def init_support(state,w=16):
    m=Support(w)
    keys=sorted(m.state_dict())
    with np.load(state,allow_pickle=False) as q:
        if sorted(q.files)!=keys:raise ValueError('Unexpected parameter names')
        data={k:torch.from_numpy(np.asarray(q[k])) for k in keys}
    m.load_state_dict(data,strict=True);m.eval()
    return m
