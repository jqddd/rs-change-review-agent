"""Torch transcription of the unused SegFormer head in the BiFA checkpoint.
The actual BiFA forward uses fpn_ifa; retain all head tensors for strict loading.
Source: zmoka-zht/BiFA models/seghead/segformer_head.py (NVIDIA source header).
"""
import torch
from torch import nn
from torch.nn import functional as F
class MLP(nn.Module):
    def __init__(self,input_dim,embed_dim):
        super().__init__();self.proj=nn.Linear(input_dim,embed_dim)
    def forward(self,x):return self.proj(x.flatten(2).transpose(1,2))
class ConvModule(nn.Module):
    def __init__(self,inc,out):
        super().__init__();self.conv=nn.Conv2d(inc,out,1,bias=False);self.bn=nn.BatchNorm2d(out);self.activate=nn.ReLU(inplace=True)
    def forward(self,x):return self.activate(self.bn(self.conv(x)))
class SegFormerHead(nn.Module):
    def __init__(self,in_channels,channels,dropout_ratio,num_classes,decoder_params,**kwargs):
        super().__init__();e=decoder_params['embed_dim']
        self.conv_seg=nn.Conv2d(channels,num_classes,1);self.dropout=nn.Dropout2d(dropout_ratio)
        for i,inc in enumerate(in_channels,1):setattr(self,'linear_c'+str(i),MLP(inc,e))
        self.linear_fuse=ConvModule(e*4,e);self.linear_pred=nn.Conv2d(e,num_classes,1)
    def forward(self,x):
        features=[]
        for i in (4,3,2,1):
            a=x[i-1];v=getattr(self,'linear_c'+str(i))(a).permute(0,2,1).reshape(a.shape[0],-1,*a.shape[-2:])
            features.append(F.interpolate(v,size=x[0].shape[-2:],mode='bilinear',align_corners=False) if i>1 else v)
        return self.linear_pred(self.dropout(self.linear_fuse(torch.cat(features,dim=1))))

