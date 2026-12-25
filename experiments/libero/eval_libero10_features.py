"""Run 10 LIBERO-Long episodes, recording aligned tensors at every replan.

From the ST-WAM-GEO repo in the existing LIBERO evaluation environment:
  python eval_libero10_features.py --ckpt /path/step_020000.pt --output /data/long10
Use --override for the same model paths, patch sizes and policy settings as training/eval.
"""
import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


SUITE = "libero_10"
CAMERAS = ("agentview", "robot0_eye_in_hand")


def metric_depth_pair(obs, sim):
    """robosuite depth buffer -> metric depth; rotate exactly like get_libero_image."""
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    if not 0 < near < far:
        raise ValueError(f"Unexpected MuJoCo clipping planes: {near}, {far}")
    views = []
    for camera in CAMERAS:
        z = np.asarray(obs[f"{camera}_depth"], dtype=np.float64)
        if z.ndim == 3 and z.shape[-1] == 1:
            z = z[..., 0]
        if z.shape != obs[f"{camera}_image"].shape[:2] or not np.isfinite(z).all():
            raise ValueError(f"Invalid or unaligned {camera} depth")
        if z.min() < -1e-5 or z.max() > 1 + 1e-5:
            raise ValueError(f"{camera} depth is outside the expected MuJoCo [0,1] buffer range")
        z = z[::-1, ::-1].clip(0, 1)
        views.append((near / (1 - z * (1 - near / far))).astype(np.float32))
    return torch.from_numpy(np.stack(views))


@contextmanager
def capture_policy(model, layer):
    """Capture the policy's own inputs and exact DINO slice of its static K/V."""
    data = {}
    actual_prefill = model._prefill_action_static_cache
    actual_mot_prefill = model.mot.prefill_static_expert_cache
    actual_action = model.action_expert.post_dit
    actual_step = model._predict_action_noise_with_static_cache

    def record_action(x, state):
        data["action_hidden"] = x.detach()
        return actual_action(x, state)

    def record_step(**kwargs):
        data["action_time"] = kwargs["timestep_action"]
        return actual_step(**kwargs)

    def prefill_policy(**kwargs):
        for key in ("first_frame_vae_latents", "first_frame_dino_latents", "context_video",
                    "context_video_mask", "context_dino", "context_dino_mask",
                    "fuse_vae_embedding_in_latents"):
            data[key] = kwargs[key]
        data["current_geometry"] = kwargs.get("current_geometry")
        return actual_prefill(**kwargs)

    def prefill_mot(**kwargs):
        caches = actual_mot_prefill(**kwargs)
        if tuple(kwargs["static_expert_names"][:2]) != ("video", "dino"):
            raise ValueError("Expected VAE/DINO as the first two policy streams.")
        first = kwargs["embeds_all"]["video"].shape[1]
        count = kwargs["embeds_all"]["dino"].shape[1]
        for key in ("k", "v"):
            tensor = caches[layer][key]
            if tensor.shape[1] < first + count:
                raise ValueError("DINO K/V bounds do not match the policy cache")
            data["dino_" + key] = tensor[0, first:first+count].detach().to(device="cpu", copy=True).contiguous()
        return caches

    with patch.object(model, "_prefill_action_static_cache", prefill_policy), \
            patch.object(model.action_expert, "post_dit", record_action), \
            patch.object(model, "_predict_action_noise_with_static_cache", record_step), \
            patch.object(model.mot, "prefill_static_expert_cache", prefill_mot):
        yield data


@torch.no_grad()
def geometry_sample(model, capture, offsets, geometry_size, seed, steps):
    """Sample the coupled video/DINO/depth world streams using only current observations."""
    vae = capture["first_frame_vae_latents"]
    dino = capture["first_frame_dino_latents"]
    video_context = dict(context=capture["context_video"], context_mask=capture["context_video_mask"])
    dino_context = dict(context=capture["context_dino"], context_mask=capture["context_dino_mask"])
    temporal_factor = int(model.vae.temporal_downsample_factor)
    frames = len(offsets)
    if frames <= 1 or (frames - 1) % temporal_factor:
        raise ValueError("Sampled video frame count does not align with the causal VAE.")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def noise(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu").to(vae)

    video_x = noise((1, vae.shape[1], 1 + (frames - 1) // temporal_factor, *vae.shape[-2:]))
    dino_x = noise((1, dino.shape[1], frames, *dino.shape[-2:]))
    latent = model.latent_geometry
    geo_x = None if latent else noise((1, 1, frames, *geometry_size))
    scheduler = model.infer_video_scheduler
    times, deltas = scheduler.build_inference_schedule(steps, vae.device, vae.dtype)
    # One action placeholder satisfies MoT's required expert list. The training mask
    # excludes all action keys from all world queries at every layer.
    action = model.action_expert.pre_dit(vae.new_zeros((1, 1, model.action_expert.action_dim)),
                                         vae.new_zeros(1), **video_context)
    mask = None
    # N1/N2 read the final, clean visual states after all scheduler updates.
    schedule = list(zip(times, deltas))
    if latent:
        schedule.append((vae.new_zeros(()), None))
    for index, (time, delta) in enumerate(schedule):
        video_x[:, :, :1] = vae
        dino_x[:, :, :1] = dino
        t = time.reshape(1)
        video = model.video_expert.pre_dit(video_x, timestep=t, **video_context,
                                           fuse_vae_embedding_in_latents=capture["fuse_vae_embedding_in_latents"])
        semantic = model.dino_video_expert.pre_dit(dino_x, timestep=t, **dino_context,
                                                    fuse_vae_embedding_in_latents=True)
        states = dict(video=video, dino=semantic, action=action)
        if not latent:
            current = capture.get("current_geometry")
            if current is not None:
                geo_x[:, :, 0] = current.reshape_as(geo_x[:, :, 0])
            geo = model.geometry_video_expert.pre_dit(
                geo_x, timestep=t, **video_context, fuse_vae_embedding_in_latents=True
            )
            states["geometry"] = geo
        if mask is None:
            sizes = dict(vae_seq_len=video["tokens"].shape[1], dino_seq_len=semantic["tokens"].shape[1],
                         vae_tokens_per_frame=video["meta"]["tokens_per_frame"],
                         dino_tokens_per_frame=semantic["meta"]["tokens_per_frame"])
            base = model._build_tribranch_attention_mask(**sizes, action_seq_len=1, device=vae.device)
            mask = base if latent else model._extend_geometry_attention_mask(
                base, **sizes, geometry_seq_len=geo["tokens"].shape[1],
                geometry_tokens_per_frame=geo["meta"]["tokens_per_frame"],
                action_conditioning=model.geometry_action_conditioning,
            )
        hidden = model.mot(embeds_all={k: v["tokens"] for k, v in states.items()},
                           freqs_all={k: v["freqs"] for k, v in states.items()},
                           t_mod_all={k: v["t_mod"] for k, v in states.items()},
                           context_all={k: {"context": v["context"], "mask": v["context_mask"]}
                                        for k, v in states.items()}, attention_mask=mask)
        if delta is None:
            break
        if not latent:
            geo_x = scheduler.step(model.geometry_video_expert.post_dit(hidden["geometry"], geo), delta, geo_x)
        if latent or index + 1 < steps:
            video_x = scheduler.step(model.video_expert.post_dit(hidden["video"], video), delta, video_x)
            dino_velocity = model.dino_video_expert.post_dit(hidden["dino"], semantic)
            if dino_velocity.shape != dino_x.shape:
                raise ValueError("Merged-space DINO predicts patch averages only. Use --geometry-steps 1 "
                                 "to export first-step hidden features and a one-step depth estimate.")
            dino_x = scheduler.step(dino_velocity, delta, dino_x)
    if latent:
        from fastwam.datasets.geometry_latents import depth_metres, depth_video
        hidden["action"] = capture["action_hidden"]
        z = model.geometry_head(hidden, video["meta"], semantic["meta"], t, capture["action_time"])
        spec = dict(bounds=model.geometry_config["depth_bounds"], video_size=capture["video_size"])
        # Never use a future GT window to reconstruct the causal prefix.
        first, _ = depth_video(capture["current_depth_m"].to(vae.device), spec)
        prefix = model.vae.encode(first.to(vae), device=vae.device)
        tail = torch.cat(z.chunk(2, dim=-1), dim=0)
        decoded = model.vae.decode(torch.cat((prefix, tail), dim=2), device=vae.device)
        metres = depth_metres(decoded, spec)
        return dict(predicted_future_depth=torch.cat(metres[:, 1:].unbind(0), dim=-1).cpu(),
                    predicted_geometry_latents=z[0].cpu(),
                    predicted_future_dino=dino_x[0, :, 1:].cpu(), future_step_offsets=list(offsets[1:]),
                    geometry_steps=steps, geometry_seed=seed)
    grid = tuple(int(i) for i in geo["meta"]["grid_size"])
    return dict(geometry_hidden=hidden["geometry"][0].detach().cpu(), geometry_grid_thw=grid,
                geometry_hidden_timestep=float(times[-1]), geometry_steps=steps, geometry_seed=seed,
                predicted_future_depth=geo_x[0, 0, 1:].float().cpu(), future_step_offsets=list(offsets[1:]))


def load_policy(cfg, ev):
    model = ev.instantiate(cfg.model, model_dtype=ev._mixed_precision_to_model_dtype(cfg.mixed_precision),
                           device=str(cfg.EVALUATION.device))
    if model.latent_geometry:
        if model.geometry_head is None or model.dino_video_expert.output_patch_space != "dense":
            raise ValueError("Depth traces require N1 or N2 with dense DINO output.")
        ev._load_model_checkpoint(model, str(cfg.ckpt))
        return model.to(str(cfg.EVALUATION.device)).eval()
    if model.geometry_video_expert is None or model.dino_future_mode != "predict" or model.video_expert.action_conditioned:
        raise ValueError("Select the GEO four-expert future-prediction configuration used in training.")
    validate = model._validate_checkpoint_geometry_config

    def require_trained_geometry(payload):
        if not any(k.startswith("mixtures.geometry.") for k in payload["mot"]):
            raise ValueError("Selected checkpoint contains no trained fourth geometry expert.")
        if model.semantic_history_encoder is not None and "semantic_history_encoder" not in payload:
            raise ValueError("Selected checkpoint is missing its configured CAIR adapter.")
        validate(payload)

    with patch.object(model, "_validate_checkpoint_geometry_config", require_trained_geometry):
        ev._load_model_checkpoint(model, str(cfg.ckpt))
    return model.to(str(cfg.EVALUATION.device)).eval()


def run_task(cfg, ev, utils, model, processor, suite, task_id, out, args, layer, offsets):
    cfg.EVALUATION.task_id = task_id
    task = suite.get_task(task_id)
    folder = out / f"task_{task_id:02d}"
    folder.mkdir()
    original_predict = ev._predict_action_chunk
    depth_env = partial(utils.OffScreenRenderEnv, camera_depths=True)
    with patch.object(utils, "OffScreenRenderEnv", depth_env):
        env, description = utils.get_libero_env(task, utils.LIBERO_ENV_RESOLUTION, cfg.seed)
    replan = 0
    policy_step = 0

    def record(**kwargs):
        nonlocal replan, policy_step
        with capture_policy(model, layer) as capture:
            result = original_predict(**kwargs)
        if "dino_k" not in capture:
            raise RuntimeError("Evaluation did not use the expected static action cache.")
        action, imgs, _ = result
        depth_m = metric_depth_pair(kwargs["obs"], env.sim)
        capture["current_depth_m"] = torch.cat(depth_m.unbind(0), dim=-1)[None]
        capture["video_size"] = list(cfg.data.train.video_size)
        diagnostic = geometry_sample(model, capture, offsets, tuple(cfg.data.train.geometry_size),
                                     args.geometry_seed + task_id * 100000 + replan, args.geometry_steps)
        # rgb and observed_depth_m use the same native pixel grid and camera order.
        rgb = np.stack((imgs["image"], imgs["wrist_image"]))
        payload = dict(task_id=task_id, trial_id=0, replan=replan, policy_step=policy_step,
                       camera_names=list(CAMERAS), rgb=torch.from_numpy(rgb),
                       observed_depth_m=depth_m,
                       dino_raw=capture["first_frame_dino_latents"][0, :, 0].detach().cpu(),
                       dino_k=capture["dino_k"], dino_v=capture["dino_v"], dino_kv_layer=layer,
                       action_chunk=torch.from_numpy(action.copy()), **diagnostic)
        target = folder / f"replan_{replan:03d}.pt"
        partial_path = target.with_suffix(".pt.tmp")
        torch.save(payload, partial_path)
        partial_path.replace(target)
        replan += 1
        policy_step += min(len(action), int(cfg.EVALUATION.replan_steps))
        return result

    try:
        with patch.object(ev, "_predict_action_chunk", record):
            success, images, _, _ = ev.run_single_episode(
                env=env, initial_state=suite.get_task_init_states(task_id)[0], task_description=description,
                model=model, processor=processor, cfg=cfg, episode_idx=0,
                action_horizon=int(cfg.EVALUATION.action_horizon or (cfg.data.train.num_frames - 1)),
                input_w=int(cfg.data.train.video_size[1]), input_h=int(cfg.data.train.video_size[0]),
                model_device=str(cfg.EVALUATION.device))
        if replan == 0:
            raise RuntimeError(f"No policy traces recorded for task {task_id}")
        utils.save_rollout_video(folder, images, f"task{task_id}_trial0", success, description)
        return dict(task_id=task_id, trial_id=0, description=description, success=bool(success), replans=replan)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="ST-WAM-GEO checkout")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--stats", type=Path, help="GEO training dataset_stats.json")
    parser.add_argument("--task-config", default="libero_geometry_mot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kv-layer", type=int, default=-1, help="zero-based DINO K/V layer; -1 selects last")
    parser.add_argument("--geometry-steps", type=int, default=10, help="independent diagnostic flow steps")
    parser.add_argument("--geometry-seed", type=int, default=1729)
    parser.add_argument("--override", action="append", default=[], help="repeatable Hydra override")
    args = parser.parse_args()
    repo, ckpt, out = args.repo.resolve(), args.ckpt.resolve(), args.output.resolve()
    stats = args.stats.resolve() if args.stats else None
    if not (repo / "experiments/libero/eval_libero_single.py").is_file() or not ckpt.is_file():
        parser.error("Provide the ST-WAM-GEO repo and an existing checkpoint file.")
    if args.geometry_steps < 1 or (stats and not stats.is_file()):
        parser.error("Check --geometry-steps and the --stats file.")
    if out.exists():
        parser.error("--output must be a new directory to keep different runs separate.")
    os.chdir(repo)
    libero_root = os.environ.get("LIBERO_ROOT", str(repo.parent / "LIBERO"))
    sys.path[:0] = [str(repo), str(repo / "src"), libero_root]
    from experiments.libero import eval_libero_single as ev, libero_utils as utils
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(repo / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_libero", overrides=[
            f"task={args.task_config}", "model.dino_video_dit_pretrained_path=null",
            "++model.semantic_history_config.allow_vlm_path_relocation=true", *args.override])
    cfg.ckpt = str(ckpt)
    cfg.EVALUATION.update(dict(task_suite_name=SUITE, num_trials=1, device=args.device,
                               visualize_future_video=False, output_dir=str(out)))
    if stats:
        cfg.EVALUATION.dataset_stats_path = str(stats)
    cfg.EVALUATION.dataset_stats_path = str(ev._resolve_dataset_stats_path(cfg))
    if cfg.seed is not None:
        ev.set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    suite = ev.benchmark.get_benchmark_dict()[SUITE]()
    if int(suite.n_tasks) != 10:
        raise ValueError(f"Expected standard LIBERO-10, got {suite.n_tasks} tasks.")
    model = load_policy(cfg, ev)
    n_layers = model.mot.num_layers
    if not -n_layers <= args.kv_layer < n_layers:
        parser.error(f"--kv-layer must index one of {n_layers} MoT layers.")
    layer = args.kv_layer % n_layers
    dino = model.dino_video_expert
    if dino.output_patch_space == "merged" and tuple(dino.latent_patch_size) != (1, 1, 1) and args.geometry_steps > 1:
        parser.error("This merged-space DINO checkpoint requires --geometry-steps 1 for this diagnostic.")
    processor = ev.instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(ev.load_dataset_stats_from_json(cfg.EVALUATION.dataset_stats_path))
    offsets = list(range(0, int(cfg.data.train.num_frames), int(cfg.data.train.action_video_freq_ratio)))
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, out / "eval_config.yaml", resolve=True)
    metadata = dict(checkpoint=str(ckpt), observations="MuJoCo metric depth in metres",
                    observed_cameras=list(CAMERAS), dino_kv_layer_zero_based=layer,
                    geometry_features="final geometry expert block, final flow evaluation before its update",
                    predicted_depth_space=str(cfg.data.train.geometry_normalize),
                    geometry_max_depth=float(cfg.data.train.geometry_max_depth),
                    model_future_step_offsets=offsets[1:], geometry_steps=args.geometry_steps,
                    geometry_base_seed=args.geometry_seed)
    if model.latent_geometry:
        metadata.update(geometry_features="clean future Wan depth latents, decoded per camera",
                        predicted_depth_space="metres", depth_bounds=model.geometry_config["depth_bounds"],
                        geometry_steps_meaning="diagnostic video/DINO updates only")
    (out / "trace_info.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = []
    for task_id in range(10):
        row = run_task(cfg, ev, utils, model, processor, suite, task_id, out, args, layer, offsets)
        results.append(row)
        count = sum(r["success"] for r in results)
        report = dict(suite=SUITE, episodes=len(results), expected_episodes=10, successes=count,
                      success_rate=count / len(results), tasks=results)
        tmp = out / "summary.json.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(out / "summary.json")
        print(f"Completed {len(results)}/10, successes {count}, results in {out}", flush=True)


if __name__ == "__main__":
    main()

