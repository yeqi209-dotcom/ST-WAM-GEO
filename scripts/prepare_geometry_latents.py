"""Encode LIBERO GT depth windows with the frozen Wan VAE; supports torchrun sharding."""

import argparse
import json
import os
from pathlib import Path
import sys

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastwam.datasets.geometry_latents import (
    depth_metres, depth_video, geometry_spec, latent_mask, load_geometry_latent,
)


def metadata_dataset(data):
    cfg = OmegaConf.create(OmegaConf.to_container(data, resolve=True))
    cfg.update(dict(
        processor=None, load_text_context=False, load_semantic_image=False,
        dino_latent_cache_dir=None, vae_latent_cache_dir=None,
        dino_latent_cache_required=False, vae_latent_cache_required=False,
        load_history_dino_latents=False, history_dino_latent_cache_required=False,
        skip_video_load_if_latent_cached=False, load_history_geometry=False,
        geometry_enabled=False, geometry_cache_required=False,
    ))
    return instantiate(cfg)


def build_vae(cfg, device, dtype):
    from precompute_vae_latents import _build_vae
    return _build_vae(cfg, str(device), dtype)


def calibrate(bank, masks, start, stop):
    """Sample the training split at a fixed stride; do not fit per episode."""
    indices = np.linspace(start, stop-1, min(1024, stop-start), dtype=int)
    stride = max(1, bank.shape[1] // 48)
    views = []
    for view in range(2):
        section = slice(view*bank.shape[1], (view+1)*bank.shape[1], stride)
        x = np.asarray(bank[indices, ::stride, section], dtype=np.float32)
        valid = np.isfinite(x) & (x > 0)
        if masks is not None:
            m = masks[indices, ::stride, section]
            valid &= np.isfinite(m) & (m > 0)
        if not valid.any():
            raise ValueError(f"No valid calibration pixels for view {view}")
        near, far = np.percentile(x[valid], [.5, 99.5])
        if near >= far:
            raise ValueError("Degenerate calibration range. Check the input depth bank.")
        views.append([float(near), float(far)])
    print("model.geometry_config.depth_bounds=" + json.dumps(views, separators=(",", ":")))


def measure_reconstruction(decoded, gt, valid, spec):
    restored = depth_metres(decoded, spec)
    truth = torch.stack(gt.float().chunk(2, dim=-1))
    truth = torch.nn.functional.interpolate(truth, size=restored.shape[-2:], mode="nearest")
    stats = []
    for i, (near, far) in enumerate(spec["bounds"]):
        mask = valid[i, 1:]
        pred, actual = restored[i, 1:], truth[i, 1:]
        err = (pred - actual).abs()
        edge = torch.nn.functional.pad(torch.diff(actual, dim=-1).abs() > .02, (1, 0))
        edge = edge & mask & torch.nn.functional.pad(mask[..., :-1], (1, 0), value=False)
        a, p = actual[mask], pred[mask]
        stats.append(torch.stack([
            mask.sum(), err[mask].sum(), (err[mask]/a).sum(),
            ((p > a/1.25) & (p < 1.25*a)).sum(), ((a < near) | (a > far)).sum(),
            edge.sum(), err[edge].sum(),
        ]))
    return torch.stack(stats).double().cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="libero_geometry_latent_aux")
    parser.add_argument("--frame-depths", help="Optional high-resolution metric label bank [N,H,2H]")
    parser.add_argument("--frame-valid", help="Optional valid bank matching --frame-depths")
    parser.add_argument("--output")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--calibrate", action="store_true", help="Print candidate training-set camera bounds")
    mode.add_argument("--reconstruct", action="store_true", help="Report codec error only, never write targets")
    args, overrides = parser.parse_known_args()
    from fastwam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    with hydra.initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = hydra.compose(config_name="train", overrides=[f"task={args.task}", *overrides])
    data = cfg.data.train
    if data.geometry_cache_mode != "latent" or data.global_sample_stride != 1:
        parser.error("Select a future-latent task with global_sample_stride=1.")
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if (args.reconstruct or args.calibrate) and world != 1:
        parser.error("Run calibration and reconstruction checks in a single process.")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dataset = metadata_dataset(data)
    spec = geometry_spec(OmegaConf.to_container(data.geometry_bounds), data.video_size,
                         dataset.video_sample_indices, data.geometry_vae_id)
    output = Path(args.output or data.geometry_cache_dir)
    if not 0 <= args.start < len(dataset) or (args.limit is not None and args.limit <= 0):
        parser.error("Invalid --start or --limit.")
    stop = min(len(dataset), args.start + (args.limit or len(dataset)))
    if not args.check_only:
        bank = np.load(args.frame_depths or data.geometry_frame_cache_path, mmap_mode="r", allow_pickle=False)
        if (bank.ndim != 3 or bank.shape[0] != len(dataset) or bank.shape[2] != 2*bank.shape[1]
                or not np.issubdtype(bank.dtype, np.floating)):
            parser.error(f"Expected floating-point [N={len(dataset)},H,2H] metric depth bank.")
        valid_path = args.frame_valid or (None if args.frame_depths else data.geometry_valid_cache_path)
        masks = np.load(valid_path, mmap_mode="r", allow_pickle=False) if valid_path else None
        if masks is not None and masks.shape != bank.shape:
            parser.error("Validity bank shape differs from depth bank.")
        if args.calibrate:
            calibrate(bank, masks, args.start, stop)
            return
        if not args.reconstruct:
            output.mkdir(parents=True, exist_ok=True)
    vae = None
    stats = torch.zeros(2, 7, dtype=torch.float64)
    count = n_valid = 0
    for idx in range(args.start + rank, stop, world):
        indices = dataset._get_video_global_indices(idx)
        path = output / f"{idx:08d}.pt"
        if args.check_only or (not args.reconstruct and path.exists() and not args.overwrite):
            _, mask = load_geometry_latent(output, idx, indices, spec)
        else:
            if vae is None:
                vae = build_vae(cfg, device, dtype)
            depth = torch.as_tensor(bank[indices], device=device, dtype=torch.float32)
            if masks is not None:
                m = torch.as_tensor(masks[indices], device=device)
                depth = torch.where(torch.isfinite(m) & (m > 0), depth, 0.)
            video, valid = depth_video(depth, spec)
            latents = vae.encode(video.to(dtype), device=device)
            h, w = spec["video_size"]
            expected = (2, 48, 1 + (len(indices)-1)//4, h//16, w//32)
            if tuple(latents.shape) != expected:
                raise ValueError(f"Expected two Wan depth encodings of shape {expected}, got {tuple(latents.shape)}.")
            if not torch.isfinite(latents).all():
                raise ValueError(f"Non-finite VAE output at sample {idx}.")
            if args.reconstruct:
                # Do not inflate reconstruction scores with duplicate episode-end frames.
                for frame, offset in enumerate(spec["offsets"]):
                    if indices[frame] != idx + offset:
                        valid[:, frame] = False
                stats += measure_reconstruction(vae.decode(latents, device=device), depth, valid, spec)
                continue
            mask = latent_mask(valid).cpu()
            # A clamped tail is repeated by the dataset. Exclude partial groups.
            for group, end in enumerate(range(4, len(indices), 4)):
                if indices[end] != idx + spec["offsets"][end]:
                    mask[:, group] = False
            z = torch.cat(latents[:, :, 1:].unbind(0), dim=-1).cpu().bfloat16()
            payload = dict(sample_index=idx, frame_indices=indices, spec=spec, latent=z, valid=mask)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            try:
                torch.save(payload, tmp)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        count += 1
        n_valid += int(mask.any())
        if count % 500 == 0:
            print(f"rank={rank} windows={count} valid={n_valid}", flush=True)
    if args.reconstruct:
        for camera, row in zip(spec["cameras"], stats.tolist()):
            n, mae, rel, delta, clipped, edges, edge_err = row
            if n == 0:
                raise ValueError(f"No valid pixels: {camera}")
            print(json.dumps(dict(camera=camera, mae_cm=100*mae/n, abs_rel=rel/n,
                                  delta1=delta/n, clipped_fraction=clipped/n,
                                  edge_mae_cm=100*edge_err/edges if edges else None)))
    else:
        print(json.dumps(dict(rank=rank, windows=count, with_valid_labels=n_valid, output=str(output))))
        if count and not n_valid:
            raise ValueError("No valid geometry targets in this subset.")


if __name__ == "__main__":
    main()
