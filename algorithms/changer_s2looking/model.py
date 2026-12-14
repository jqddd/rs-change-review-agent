"""Inference port of Open-CD ChangerEx-R18, Apache-2.0.

Copyright (c) Open-CD and OpenMMLab. All rights reserved.
Source: reference/legacy at 6c1ee51605311338f860eec7bc8a06b9f4f39abb.
Adaptations: fixed R18 configuration, torchvision BasicBlock, BatchNorm2d in
place of eval SyncBN, pure torch ConvModule/resize, no training or registries.
Parameter names are preserved; all checkpoint tensors must load strictly.
The separate reference comparison checks the arithmetic, not scene accuracy.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock


class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, **unused):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activate(self.bn(self.conv(x)))


def exchange(x1, x2, kind):
    """Exchange even columns/channels, preserving the author's p=2 rule."""
    if kind is None:
        return x1, x2
    axis = 3 if kind == "spatial" else 1
    shape = [1] * 4
    shape[axis] = x1.shape[axis]
    mask = (torch.arange(x1.shape[axis], device=x1.device) % 2 == 0).view(shape)
    return torch.where(mask, x2, x1), torch.where(mask, x1, x2)


class InteractionResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        previous = 64
        for i, channels in enumerate((64, 128, 256, 512)):
            stride = 1 if i == 0 else 2
            down = None if stride == 1 else nn.Sequential(
                nn.Conv2d(previous, channels, 1, stride=stride, bias=False), nn.BatchNorm2d(channels))
            setattr(self, f"layer{i+1}", nn.Sequential(
                BasicBlock(previous, channels, stride=stride, downsample=down), BasicBlock(channels, channels)))
            previous = channels

    def forward(self, before, after):
        before, after = self.maxpool(self.stem(before)), self.maxpool(self.stem(after))
        outputs = []
        for i, kind in enumerate((None, "spatial", "channel", "channel")):
            layer = getattr(self, f"layer{i+1}")
            before, after = exchange(layer(before), layer(after), kind)
            outputs.append(torch.cat((before, after), dim=1))
        return tuple(outputs)


class FDAF(nn.Module):
    def __init__(self, in_channels=64):
        super().__init__()
        self.flow_make = nn.Sequential(
            nn.Conv2d(2*in_channels, 2*in_channels, 5, padding=2, groups=2*in_channels, bias=True),
            nn.InstanceNorm2d(2*in_channels), nn.GELU(),
            nn.Conv2d(2*in_channels, 4, 1, bias=False))

    @staticmethod
    def warp(x, flow):
        n, _, h, w = x.shape
        # Keep original normalization by [w,h], not a replacement by [w-1,h-1].
        norm = torch.tensor([[[[w, h]]]], dtype=x.dtype, device=x.device)
        col = torch.linspace(-1., 1., h).view(-1, 1).repeat(1, w)
        row = torch.linspace(-1., 1., w).repeat(h, 1)
        grid = torch.cat((row.unsqueeze(2), col.unsqueeze(2)), dim=2)
        grid = grid.repeat(n, 1, 1, 1).type_as(x)
        return F.grid_sample(x, grid + flow.permute(0, 2, 3, 1)/norm, align_corners=True)

    def forward(self, x1, x2):
        f1, f2 = torch.chunk(self.flow_make(torch.cat((x1, x2), dim=1)), 2, dim=1)
        return torch.cat((self.warp(x1, f1)-x2, self.warp(x2, f2)-x1), dim=1)


class MixFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(128, 128, 1), nn.Conv2d(128, 128, 3, padding=1, groups=128),
                                    nn.GELU(), nn.Dropout(0.), nn.Conv2d(128, 128, 1), nn.Dropout(0.))

    def forward(self, x):
        return x + self.layers(x)


class ChangerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([ConvNormAct(c, 128) for c in (64, 128, 256, 512)])
        self.fusion_conv = ConvNormAct(512, 64)
        self.neck_layer = FDAF()
        self.discriminator = MixFFN()
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(128, 2, 1)

    def base_forward(self, features):
        outs = [F.interpolate(conv(x), size=features[0].shape[2:], mode="bilinear", align_corners=False)
                for conv, x in zip(self.convs, features)]
        return self.fusion_conv(torch.cat(outs, dim=1))

    def forward(self, features):
        pairs = [torch.chunk(x, 2, dim=1) for x in features]
        a = self.base_forward([x[0] for x in pairs])
        b = self.base_forward([x[1] for x in pairs])
        return self.conv_seg(self.dropout(self.discriminator(self.neck_layer(a, b))))


class ChangerS2Looking(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = InteractionResNet18()
        self.decode_head = ChangerHead()

    def forward(self, before, after):
        logits = self.decode_head(self.backbone(before, after))
        return F.interpolate(logits, size=before.shape[2:], mode="bilinear", align_corners=False)
