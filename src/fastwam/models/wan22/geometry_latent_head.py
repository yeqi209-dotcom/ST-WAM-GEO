"""Clean depth regression from pre-output MoT states; no depth noise or sampler."""

import torch
from torch import nn
import torch.nn.functional as F


class GeoLatentHead(nn.Module):
    def __init__(self, video_dim, dino_dim, action_dim, latent_channels, patch, *,
                 hidden_dim=512, num_layers=2, num_heads=8, use_action_hidden=False):
        super().__init__()
        d = hidden_dim
        self.patch = patch
        self.video = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, d))
        self.dino = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, d))
        self.group = nn.Linear(4*d, d)
        # View ID, view-local x/y, causal time group and noise level.
        self.position = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.use_action_hidden = use_action_hidden
        if use_action_hidden:
            self.action = nn.Linear(action_dim + 1, d)
            self.read_action = nn.MultiheadAttention(d, num_heads, batch_first=True, dropout=0.)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(d, num_heads, 4*d, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(num_layers)
        ])
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, latent_channels*patch[0]*patch[1]))

    def forward(self, states, video_meta, dino_meta, video_time, action_time, action_is_pad=None):
        b = states["video"].shape[0]
        t, h, w = video_meta["grid_size"]
        td, dh, dw = dino_meta["grid_size"]
        g = t - 1
        if g < 1 or td != 1 + 4*g or w % 2:
            raise ValueError("Depth regression requires 1+4k frames and two aligned views.")
        video = states["video"].reshape(b, t, h, w, -1)[:, 1:]
        dino = states["dino"]
        if dino_meta["latent_patch_mode"] == "view":
            views = dino_meta["latent_num_views"]
            dino = dino.reshape(b, td, views, dh, dw, -1).transpose(2, 3)
            dw *= views
        if dh % h or dw % w:
            raise ValueError("DINO and video grids must align at integral spatial ratios.")
        dino = dino.reshape(b, td, h, dh//h, w, dw//w, -1)[:, 1:].mean((3, 5))
        # Keep the order of the four frames inside each causal VAE time group.
        dino = self.dino(dino).reshape(b, g, 4, h, w, -1).permute(0, 1, 3, 4, 2, 5)
        x = self.video(video) + self.group(dino.flatten(-2))
        coords = torch.meshgrid(*[torch.linspace(-1, 1, n, device=x.device, dtype=x.dtype)
                                  for n in (g, h, 2, w//2)], indexing="ij")
        pos = torch.stack(coords, dim=-1).reshape(1, g, h, w, 4).expand(b, -1, -1, -1, -1)
        noise = video_time.to(x).view(b, 1, 1, 1, 1).expand_as(pos[..., :1])
        x = x + self.position(torch.cat((pos, noise / 1000.), dim=-1))

        if self.use_action_hidden:
            a = states["action"].detach()
            if a.shape[1] % g:
                raise ValueError("Action horizon must be divisible by depth groups.")
            at = action_time.to(a).reshape(b, 1, 1).expand_as(a[..., :1])
            kv = self.action(torch.cat((a, at / 1000.), dim=-1)).reshape(b*g, -1, x.shape[-1])
            mask = None
            if action_is_pad is not None:
                mask = action_is_pad.reshape(b*g, -1).bool()
                # Fully padded groups are excluded from loss. Avoid an all-masked softmax.
                mask = mask & ~mask.all(dim=1, keepdim=True)
            y, _ = self.read_action(x.flatten(0, 1).flatten(1, 2), kv, kv,
                                    key_padding_mask=mask, need_weights=False)
            x = x + y.reshape_as(x)

        x = self.output(self.blocks(x.flatten(1, 3)))
        ph, pw = self.patch
        return (x.reshape(b, g, h, w, ph, pw, -1).permute(0, 6, 1, 2, 4, 3, 5)
                .reshape(b, -1, g, h*ph, w*pw))

    @staticmethod
    def loss(pred, target, valid, image_is_pad):
        if target.shape != pred.shape or valid.shape != pred[:, :1].shape:
            raise ValueError("Future geometry latent or validity shape mismatch.")
        valid = valid.to(device=pred.device, dtype=torch.bool)
        if image_is_pad is not None:
            pad = image_is_pad[:, 1:].reshape(pred.shape[0], pred.shape[2], 4).any(-1)
            valid = valid & ~pad[:, None, :, None, None]
        target = target.to(device=pred.device, dtype=torch.float32)
        valid = valid & torch.isfinite(target).all(dim=1, keepdim=True)
        safe_target = torch.where(valid, target, 0.)
        err = F.mse_loss(pred.float(), safe_target, reduction="none").mean(1, keepdim=True)
        return err.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)
