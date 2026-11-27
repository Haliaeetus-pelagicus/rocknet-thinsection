"""Shared ResNet-50 with lithology, mineral, group, pair, and segmentation heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet50_Weights, resnet50


class GeM(nn.Module):
    def __init__(self, p: float = 2.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        x = F.relu(x).clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, 1)
        return x.pow(1.0 / p)


class RockNet(nn.Module):
    def __init__(
        self,
        n_lithology: int,
        n_minerals: int,
        n_group: int = 3,
        pretrained: bool = True,
        use_gem: bool = False,
        n_pairs: int = 0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.pool = GeM(p=2.0) if use_gem else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.lithology_head = nn.Linear(feat_dim, n_lithology)
        self.mineral_head = nn.Linear(feat_dim, n_minerals)
        self.group_head = nn.Linear(feat_dim, n_group)
        self.pair_head = nn.Linear(feat_dim, n_pairs) if n_pairs > 0 else None
        self.seg_head = nn.Sequential(
            nn.Conv2d(feat_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, n_minerals + 1, kernel_size=1),
        )
        self.n_minerals = n_minerals
        self.n_pairs = n_pairs
        self.use_checkpoint = use_checkpoint
        self.use_gem = use_gem

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        if self.use_checkpoint and self.training:
            x = checkpoint(self.backbone.layer3, x, use_reentrant=False)
            x = checkpoint(self.backbone.layer4, x, use_reentrant=False)
        else:
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)
        return x

    def forward(self, x: torch.Tensor, seg_out_size: int | tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
        feat_map = self.encode(x)
        pooled = self.pool(feat_map)
        feat_raw = pooled.flatten(1)
        feat = self.dropout(feat_raw)
        if seg_out_size is None:
            seg_hw = x.shape[-2:]
        elif isinstance(seg_out_size, int):
            seg_hw = (seg_out_size, seg_out_size)
        else:
            seg_hw = seg_out_size
        seg = self.seg_head(feat_map)
        seg = F.interpolate(seg, size=seg_hw, mode="bilinear", align_corners=False)
        out = {
            "lithology": self.lithology_head(feat),
            "minerals": self.mineral_head(feat),
            "group": self.group_head(feat),
            "seg": seg,
            "feat": feat_raw,
        }
        if self.pair_head is not None:
            out["pair"] = self.pair_head(feat_raw)
        return out
