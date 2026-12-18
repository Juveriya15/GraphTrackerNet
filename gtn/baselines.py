"""
Image-based baselines (reviewer 1.5).

The submitted "nnU-Net" and "SwinUNETR" baselines were small 1-D networks fed
with a single 128-dimensional node vector. They are replaced by real image
models trained on the same frames, splits, augmentation and loss:

  CNN        the GraphTrackerNet encoder + global pooling + MLP heads
             (same backbone, no graph: isolates the contribution of the graph)
  ResNet18   MONAI ResNet-18 (2D, 1 input channel) regressing (x, y, x_next, y_next)
  SwinUNETR  MONAI SwinUNETR Swin-transformer encoder + pooling + MLP heads
  nnUNet     MONAI DynUNet (the nnU-Net architecture) trained for segmentation
             with Dice + cross-entropy; centroid = centre of mass of the
             predicted tumour probability. Cannot forecast.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from gtn.model import Encoder


def _heads(d):
    mk = lambda: nn.Sequential(nn.Linear(d, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 2))
    return mk(), mk()


class CNNRegressor(nn.Module):
    kind = "regress"
    supports_forecast = True

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.loc_head, self.fore_head = _heads(C.FEAT_DIM)

    def forward(self, img, **_):
        z = self.encoder(img).mean((2, 3))
        return {"loc": self.loc_head(z), "fore": self.fore_head(z), "z": z}


class ResNet18Regressor(nn.Module):
    kind = "regress"
    supports_forecast = True

    def __init__(self):
        super().__init__()
        from monai.networks.nets import resnet18

        self.net = resnet18(spatial_dims=2, n_input_channels=1, num_classes=4)

    def forward(self, img, **_):
        o = self.net(img)
        return {"loc": o[:, :2], "fore": o[:, 2:]}


class SwinUNETRRegressor(nn.Module):
    kind = "regress"
    supports_forecast = True

    def __init__(self, feature_size: int = 24):
        super().__init__()
        from monai.networks.nets import SwinUNETR

        assert C.IMG_SIZE % 32 == 0, "SwinUNETR needs IMG_SIZE divisible by 32"
        self.swin = SwinUNETR(in_channels=1, out_channels=1, feature_size=feature_size, spatial_dims=2)
        self.swin.decoder1 = self.swin.decoder2 = self.swin.decoder3 = None   # encoder only
        self.swin.decoder4 = self.swin.decoder5 = self.swin.out = None
        d = 16 * feature_size
        self.loc_head, self.fore_head = _heads(d)

    def forward(self, img, **_):
        z = self.swin.swinViT(img, self.swin.normalize)[-1].mean((2, 3))
        return {"loc": self.loc_head(z), "fore": self.fore_head(z), "z": z}


class NNUNetSeg(nn.Module):
    kind = "seg"
    supports_forecast = False

    def __init__(self):
        super().__init__()
        from monai.networks.nets import DynUNet

        n_down = 5 if C.IMG_SIZE >= 128 else 3
        filters = [32, 64, 128, 256, 320, 320][: n_down + 1]
        self.net = DynUNet(spatial_dims=2, in_channels=1, out_channels=2,
                           kernel_size=[3] * (n_down + 1), strides=[1] + [2] * n_down,
                           upsample_kernel_size=[2] * n_down, filters=filters, norm_name="instance",
                           deep_supervision=False, res_block=False)

    def forward(self, img, **_):
        logits = self.net(img)
        prob = logits.softmax(1)[:, 1]
        return {"logits": logits, "loc": centre_of_mass(prob), "fore": None, "prob": prob}


def centre_of_mass(prob: torch.Tensor) -> torch.Tensor:
    """Centroid of the thresholded prediction; soft centre of mass when nothing is above 0.5."""
    B, H, W = prob.shape
    xs = (torch.arange(W, device=prob.device) + 0.5) / W
    ys = (torch.arange(H, device=prob.device) + 0.5) / H
    hard = (prob > 0.5).float()
    use = torch.where(hard.flatten(1).sum(1, keepdim=True)[..., None] > 0, hard, prob)
    m = use.sum((1, 2)).clamp_min(1e-6)
    return torch.stack([(use.sum(1) * xs).sum(-1) / m, (use.sum(2) * ys).sum(-1) / m], -1)


def seg_loss(logits, mask):
    target = mask[:, 0].long()
    ce = F.cross_entropy(logits, target)
    p = logits.softmax(1)[:, 1]
    inter = (p * mask[:, 0]).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + mask[:, 0].sum((1, 2)) + 1)
    return ce + dice.mean()
