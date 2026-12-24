"""LIBERO two-view depth conversions. All raw distances are in metres."""

from pathlib import Path

import torch
import torch.nn.functional as F


def observation_depth(depth, size, max_depth):
    """Normalize and downsample each camera independently; zero denotes invalid."""
    if depth.shape[-1] % 2 or size[1] % 2 or max_depth <= 0:
        raise ValueError("Expected horizontal dual-view metric depth and positive max_depth.")
    x = depth.float()
    x = torch.where(torch.isfinite(x) & (x > 0), x, 0.)
    views = x.unflatten(-1, (2, x.shape[-1] // 2)).transpose(-3, -2)
    views = F.interpolate(views, size=(size[0], size[1]//2), mode="nearest")
    return views.transpose(-3, -2).flatten(-2).clamp_max(max_depth) / max_depth


def geometry_spec(bounds, video_size, offsets, model_id):
    bounds = torch.as_tensor(bounds, dtype=torch.float32)
    if (bounds.shape != (2, 2) or not torch.isfinite(bounds).all()
            or not (bounds[:, 0] > 0).all() or not (bounds[:, 1] > bounds[:, 0]).all()):
        raise ValueError("Need positive [near,far] for agentview and wrist in metres.")
    h, w = video_size
    if h % 16 or w % 32 or len(offsets) < 5 or (len(offsets)-1) % 4:
        raise ValueError("Wan depth encoding needs two views divisible by 16 and 1+4k frames.")
    return dict(version=1, bounds=bounds.tolist(), video_size=list(video_size),
                cameras=["agentview", "robot0_eye_in_hand"], representation="inverse",
                offsets=list(offsets), model_id=str(model_id))


def depth_video(metres, spec):
    """[T,H,2W] -> normalized pseudo-RGB [V,3,T,H,W], valid maps [V,T,H,W]."""
    h, w = spec["video_size"]
    x = metres.float().unflatten(-1, (2, metres.shape[-1]//2)).permute(2, 0, 1, 3)
    x = F.interpolate(x, size=(h, w//2), mode="nearest")
    valid = torch.isfinite(x) & (x > 0)
    near, far = x.new_tensor(spec["bounds"]).T[:, :, None, None, None]
    x = torch.where(valid, x, far).clamp(near, far)
    inv = (1/x - 1/far) / (1/near - 1/far)
    return (2*inv - 1)[:, None].expand(-1, 3, -1, -1, -1).contiguous(), valid


def depth_metres(decoded, spec):
    u = (decoded.float().mean(1).clamp(-1, 1) + 1) / 2
    near, far = u.new_tensor(spec["bounds"]).T[:, :, None, None, None]
    return 1 / (u*(1/near - 1/far) + 1/far)


def latent_mask(valid):
    # Require a majority of valid pixels across all four contributing frames.
    kept = F.avg_pool3d(valid[:, None, 1:].float(), (4, 16, 16)) >= 0.5
    return torch.cat(kept.unbind(0), dim=-1)


def load_geometry_latent(root, idx, indices, spec):
    path = Path(root) / f"{idx:08d}.pt"
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["spec"] != spec or item["sample_index"] != idx or item["frame_indices"] != list(indices):
        raise ValueError(f"Depth latent cache configuration or frame alignment mismatch: {path}")
    z, mask = item["latent"], item["valid"]
    h, w = spec["video_size"]
    dims = ((len(indices)-1)//4, h//16, w//16)
    if (z.shape != (48, *dims) or mask.shape != (1, *dims) or mask.dtype != torch.bool
            or not z.is_floating_point() or not torch.isfinite(z).all()):
        raise ValueError(f"Invalid latent or validity mask in {path}")
    return z, mask
