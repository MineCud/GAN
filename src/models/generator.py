"""DCGAN Generator for anime avatar generation."""

from typing import List

import torch
import torch.nn as nn


# class PALayer(nn.Module):
#     def __init__(self, channel):
#         super(PALayer,self).__init__()
#         self.pa=nn.Sequential(
#             nn.Conv2d(channel, channel // 8, 1, 1, 0, bias=True),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channel // 8, 1, 1, 1, 0, bias=True),
#             nn.Sigmoid(),
#         )
#     def forward(self, x):
#         y=self.pa(x)
#         return y*x

class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100, image_size: int = 64, channels: int = 3):
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError("image_size must be 64 or 128")

        self.latent_dim = latent_dim
        self.image_size = image_size

        # 64x64: 4x4 -> 8 -> 16 -> 32 -> 64
        # 128x128: add one extra upsample stage
        init_size = 4
        num_upsamples = {64: 4, 128: 5}[image_size] #采样次数
        mult = 2 ** (num_upsamples - 1)  # 8 for 64, 16 for 128

        layers: List[nn.Module] = [
            nn.ConvTranspose2d(latent_dim, mult * 64, 4, 1, 0, bias=False),
            nn.BatchNorm2d(mult * 64),#512
            nn.ReLU(True),
        ]

        ch = mult * 64 #512
        for _ in range(num_upsamples - 1):
            layers.extend([
                nn.ConvTranspose2d(ch, ch // 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ch // 2),
                nn.ReLU(True),
            ])
            ch //= 2

        layers.extend([
            # PALayer(ch),
            nn.ConvTranspose2d(ch, channels, 4, 2, 1, bias=False),#转RGB图像
            nn.Tanh(),
        ])
        self.main = nn.Sequential(*layers)
        self._init_size = init_size
        self._init_channels = mult * 64
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.main(z)


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
