"""Compact segmentation model: MobileNetV3-Large backbone (timm) + LR-ASPP head
(Howard et al. 2019, "Searching for MobileNetV3"), written out here so the head
is small and easy to read. Low-level features at stride 8, high-level at stride 32.
"""
import timm
import torch.nn as nn
import torch.nn.functional as F

# ImageNet weights: timm/mobilenetv3_large_100.ra_in1k on the Hugging Face hub,
# pinned revision (27 Apr 2023). tools/get_weights.py downloads it.
WEIGHTS_REPO = "timm/mobilenetv3_large_100.ra_in1k"
WEIGHTS_REVISION = "6bb94b5210be33364f802aa99ef7109990a86c5f"
WEIGHTS_FILE = "weights/mobilenetv3_large_100.ra_in1k.safetensors"


class LRASPP(nn.Module):
    def __init__(self, n_classes, weights=None, inter=128):
        super().__init__()
        self.backbone = timm.create_model(
            "mobilenetv3_large_100", features_only=True, out_indices=(2, 4),
            pretrained=weights is not None,
            pretrained_cfg_overlay=dict(file=str(weights)) if weights else None)
        c_low, c_high = self.backbone.feature_info.channels()
        self.cbr = nn.Sequential(nn.Conv2d(c_high, inter, 1, bias=False), nn.BatchNorm2d(inter), nn.ReLU(inplace=True))
        self.scale = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_high, inter, 1, bias=False), nn.Sigmoid())
        self.low_cls = nn.Conv2d(c_low, n_classes, 1)
        self.high_cls = nn.Conv2d(inter, n_classes, 1)

    def forward(self, x):
        low, high = self.backbone(x)
        y = self.cbr(high) * self.scale(high)
        y = F.interpolate(y, size=low.shape[-2:], mode="bilinear", align_corners=False)
        y = self.low_cls(low) + self.high_cls(y)
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
