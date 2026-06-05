"""DCGAN Discriminator with optional Spectral Normalization (no BatchNorm)."""

from typing import List

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class Discriminator(nn.Module):
    def __init__(self, image_size: int = 64, channels: int = 3, use_spectral_norm: bool = True):
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError("image_size must be 64 or 128")

        num_downsamples = {64: 4, 128: 5}[image_size]

        def conv_layer(in_ch: int, out_ch: int, kernel: int = 4, stride: int = 2, padding: int = 1) -> nn.Module:
            layer = nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False)
            if use_spectral_norm:
                layer = spectral_norm(layer)
            return layer

        layers: List[nn.Module] = [
            conv_layer(channels, 64, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        ch = 64
        for _ in range(1, num_downsamples):
            out_ch = min(ch * 2, 512)
            layers.extend([
                conv_layer(ch, out_ch, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            ch = out_ch

        final_conv = nn.Conv2d(ch, 1, 4, 1, 0, bias=False)
        if use_spectral_norm:
            final_conv = spectral_norm(final_conv)
        layers.append(final_conv)

        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x).view(-1)


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
