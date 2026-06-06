"""VGG-based perceptual loss for generator training."""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_vgg16_features() -> nn.Sequential:
    try:
        from torchvision.models import VGG16_Weights, vgg16

        model = vgg16(weights=VGG16_Weights.DEFAULT)
    except (ImportError, AttributeError):
        from torchvision.models import vgg16

        model = vgg16(pretrained=True)
    return model.features


class PerceptualLoss(nn.Module):
    """L1 distance on VGG16 relu1_2 and relu2_2 features."""

    def __init__(self, device: torch.device, layer_indices: List[int] = None):
        super().__init__()
        if layer_indices is None:
            layer_indices = [4, 9]

        vgg = _load_vgg16_features().eval()
        for param in vgg.parameters():
            param.requires_grad = False

        self.layer_indices = sorted(layer_indices)
        self.slices = nn.ModuleList()
        prev = 0
        for idx in self.layer_indices:
            self.slices.append(vgg[prev:idx].eval())
            prev = idx

        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
        )
        self.to(device)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x + 1) / 2
        return (x - self.mean) / self.std

    def _extract(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self._normalize(x)
        feats = []
        for slc in self.slices:
            x = slc(x)
            feats.append(x)
        return feats

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        fake_feats = self._extract(fake)
        with torch.no_grad():
            real_feats = self._extract(real)

        loss = fake_feats[0].new_zeros(())
        for ff, rf in zip(fake_feats, real_feats):
            loss = loss + F.l1_loss(ff, rf)
        return loss
