"""Shared, per-frame geometry encoder. Never mixes views or frames in a convolution."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class GeoObsEncoder(nn.Module):
    def __init__(self, text_dim, hidden_dim=256, num_views=2):
        super().__init__()
        self.num_views = num_views
        layers = []
        channels = 2
        for width in (64, 128, hidden_dim):
            layers.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1),
                           nn.GroupNorm(math.gcd(8, width), width), nn.SiLU()])
            channels = width
        self.cnn = nn.Sequential(*layers)
        self.camera = nn.Embedding(num_views, hidden_dim)
        self.position = nn.Linear(2, hidden_dim)
        self.project = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, text_dim))

    def forward(self, depth):
        """[B,1,T,H,V*W] unit depth -> [B,T*V*h*w,D] and valid-token mask."""
        if depth.ndim != 5 or depth.shape[1] != 1 or depth.shape[-1] % self.num_views:
            raise ValueError("Expected normalized geometry [B,1,T,H,V*W].")
        b, _, t, h, vw = depth.shape
        v, w = self.num_views, vw // self.num_views
        if h % 8 or w % 8:
            raise ValueError("Each geometry view must have H,W divisible by 8.")
        x = depth[:, 0].reshape(b, t, h, v, w).transpose(2, 3).reshape(b*t*v, 1, h, w)
        valid = torch.isfinite(x) & (x > 0)
        x = torch.where(valid, x, 0.).clamp(max=1.)
        x = self.cnn(torch.cat((x, valid.to(x)), dim=1))
        h, w = x.shape[-2:]
        yx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
                            torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype), indexing="ij")
        pos = self.position(torch.stack(yx, dim=-1))
        x = x.permute(0, 2, 3, 1).reshape(b, t, v, h, w, -1)
        x = x + pos + self.camera.weight[:, None, None, :]
        mask = F.max_pool2d(valid.float(), 8).reshape(b, -1).bool()
        return x.reshape(b, t*v*h*w, -1), mask
