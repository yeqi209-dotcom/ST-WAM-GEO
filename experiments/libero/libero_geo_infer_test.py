r"""Evaluate geometry-conditioned actions from an existing four-expert ST-WAM-GEO checkpoint.

Run from the repository root in the LIBERO evaluation environment:
  python experiments/libero/libero_geo_infer_test.py --eval-config /path/eval_config.yaml \
      --ckpt /path/step_020000.pt --stats /path/dataset_stats.json --output /data/geo_abc

A uses the original policy. B adds current-observation geometry. C uses geometry
from the preceding replan of the same rollout, with the same geometry noise.
Every replan compares the arms on exactly the same input and action noise.
The default LIBERO-10 benchmark runs all ten tasks with 50 initial states per task.
A, B and C each drive a separate closed-loop episode from every initial state
(500 episodes per arm, 1,500 total). C uses A on its first replan (no donor).
actions_*.npz contains normalized model outputs before gripper binarization.
replans.jsonl reports paired MAE on the prefix executed by the driving arm.
Baseline timing includes encoding; B/C replay timings cover action denoising
only. Geometry sampling time is reported separately. All times are in seconds.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from functools import wraps
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch


def geometry_kv(model, sample_geometry, prefix_inputs, offsets, size, seed, steps):
    """Tap geometry K (after RoPE) and V in the last joint world denoiser call."""
    mot = model.mot
    expert = model.geometry_video_expert
    selected = [offsets.index(t) for t in (4, 8)]
    layer_cache = []
    calls = 0
    attention_io = mot._build_expert_attention_io

    def capture(**kwargs):
        nonlocal calls
        result = attention_io(**kwargs)
        if kwargs["expert"] is expert:
            iteration, layer = divmod(calls, mot.num_layers)
            calls += 1
            if kwargs["block"] is not expert.blocks[layer]:
                raise RuntimeError("Unexpected geometry block order")
            if iteration == steps - 1:
                k, v = result[1:3]
                # Geometry is flat in (time, height, width) order with temporal patch 1.
                tokens = k.shape[1]
                if tokens % len(offsets):
                    raise ValueError("Geometry token count does not match its temporal grid")
                per_frame = tokens // len(offsets)
                slices = [slice(i * per_frame, (i + 1) * per_frame) for i in selected]
                layer_cache.append(tuple(torch.cat([x[:, s] for s in slices], dim=1) for x in (k, v)))
        return result

    with patch.object(mot, "_build_expert_attention_io", capture):
        trace = sample_geometry(model, prefix_inputs, offsets, size, seed, steps)
    t, h, w = trace["geometry_grid_thw"]
    if (calls != steps * mot.num_layers or len(layer_cache) != mot.num_layers
            or t != len(offsets) or layer_cache[0][0].shape[1] != len(selected) * h * w):
        raise RuntimeError("Geometry cache does not match the final flow evaluation and grid")
    return layer_cache


def replay_actions(model, first_step, timesteps, deltas, cache=None, alpha=0.0):
    """Replay the native action solver; blend the two attention outputs before its output projection."""
    x = first_step["latents_action"].clone()
    static = {key: value for key, value in first_step.items()
              if key not in ("latents_action", "timestep_action")}
    mot = model.mot
    attention = mot._mixed_attention
    seen = 0

    def blend(q_cat, k_cat, v_cat, attention_mask):
        nonlocal seen
        kg, vg = cache[seen % mot.num_layers]
        seen += 1
        allow = attention_mask.new_ones((attention_mask.shape[0], kg.shape[1]))
        extended = attention(q_cat, torch.cat((k_cat, kg), dim=1), torch.cat((v_cat, vg), dim=1),
                             torch.cat((attention_mask, allow), dim=1))
        if alpha == 1:
            return extended
        original = attention(q_cat, k_cat, v_cat, attention_mask)
        return torch.lerp(original.float(), extended.float(), alpha).to(original.dtype)

    active = alpha != 0
    if active and (cache is None or len(cache) != mot.num_layers):
        raise ValueError("Expected one geometry K/V pair per action layer")
    with patch.object(mot, "_mixed_attention", blend) if active else nullcontext():
        for t, delta in zip(timesteps, deltas):
            velocity = model._predict_action_noise_with_static_cache(
                latents_action=x, timestep_action=t.reshape(1).to(x), **static)
            x = model.infer_action_scheduler.step(velocity, delta, x)
    if active and seen != mot.num_layers * len(timesteps):
        raise RuntimeError("The action solver did not use the expected attention path")
    return x[0].detach().to(device="cpu", dtype=torch.float32)


def timed(device, fn, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = fn(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, perf_counter() - start


class EpisodeComparison:
    """One simulator episode, including its one-replan delayed geometry donor."""

    def __init__(self, model, sampler, offsets, size, seed, args, drive, folder, replan_steps):
        self.model = model
        self.sampler = sampler
        self.offsets = offsets
        self.size = size
        self.seed = seed
        self.args = args
        self.drive = drive
        self.folder = folder
        self.replan_steps = replan_steps
        self.previous = None
        self.records = []

    @torch.no_grad()
    def predict(self, original_infer, **kwargs):
        model = self.model
        index = len(self.records)
        device = kwargs["input_image"].device
        prefill = model._prefill_action_static_cache
        denoise = model._predict_action_noise_with_static_cache
        prefix, first = {}, {}

        def observe_prefix(**inputs):
            prefix.update(inputs)
            return prefill(**inputs)

        def observe_action(**inputs):
            if not first:
                first.update(inputs)
                first["latents_action"] = inputs["latents_action"].clone()
            return denoise(**inputs)

        with patch.object(model, "_prefill_action_static_cache", observe_prefix), \
                patch.object(model, "_predict_action_noise_with_static_cache", observe_action):
            a_result, baseline_s = timed(device, lambda: original_infer(**kwargs))
        if not first or not prefix:
            raise RuntimeError("The policy must use the standard static action cache")
        a = a_result["action"]
        x = first["latents_action"]
        times, deltas = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=kwargs["num_inference_steps"], device=x.device, dtype=x.dtype,
            shift_override=kwargs.get("sigma_shift"))
        if index == 0:
            # Catch scheduler, context, seed or layout drift before interpreting any deltas.
            reference = replay_actions(model, first, times, deltas)
            torch.testing.assert_close(reference, a, rtol=1e-4, atol=1e-5)

        alpha = self.args.alpha
        actions = {"A": a}
        cache = None
        geometry_s = b_s = 0.0
        c_s = None
        if alpha:
            cache, geometry_s = timed(device, geometry_kv, model, self.sampler, prefix,
                                      self.offsets, self.size, self.seed, self.args.geometry_steps)
            actions["B"], b_s = timed(device, replay_actions, model, first, times, deltas, cache, alpha)
            if self.previous is not None:
                actions["C"], c_s = timed(device, replay_actions, model, first, times, deltas,
                                           self.previous, alpha)
        else:
            actions["B"] = a
            if index:
                actions["C"] = a
                c_s = 0.0
        if any(not torch.isfinite(tensor).all() for tensor in actions.values()):
            raise ValueError(f"Non-finite policy action at replan {index}")
        if cache is not None and self.args.save_geometry:
            torch.save({"offsets": [4, 8], "kv": [(k.cpu(), v.cpu()) for k, v in cache]},
                       self.folder / f"geometry_{index:03d}.pt")
        self.previous = cache
        executed = self.drive if self.drive in actions else "A"
        chunks = {key: tensor.numpy().copy() for key, tensor in actions.items()}
        self.records.append(dict(actions=chunks, driven_by=executed,
                                 seconds=dict(baseline_full=baseline_s, geometry=geometry_s,
                                              b_action_replay=b_s, c_action_replay=c_s)))
        return {**a_result, "action": actions[executed].clone()}

    def finish(self, success, episode_length):
        used = 0
        sums = {}
        metrics = self.folder / "replans.jsonl"
        with metrics.open("x") as handle:
            for i, rec in enumerate(self.records):
                actions = rec["actions"]
                length = min(self.replan_steps, len(actions["A"]), episode_length - used)
                if length <= 0:
                    raise RuntimeError("Rollout frames do not match the number of replans")
                np.savez_compressed(self.folder / f"actions_{i:03d}.npz", **actions)
                row = dict(replan=i, policy_step=used, executed_steps=length, driven_by=rec["driven_by"],
                           c_donor_replan=i - 1 if "C" in actions else None, seconds=rec["seconds"])
                row["normalized_action_mae"] = {}
                for left, right in (("A", "B"), ("B", "C"), ("A", "C")):
                    if right not in actions:
                        continue
                    diff = np.abs(actions[left][:length] - actions[right][:length]).astype(np.float64)
                    key = left + "-" + right
                    total = sums.setdefault(key, [0.0, 0])
                    total[0] += diff.sum()
                    total[1] += diff.size
                    row["normalized_action_mae"][key] = float(diff.mean())
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                used += length
        if not self.records or used != episode_length:
            raise RuntimeError("Rollout length does not match the saved action chunks")
        return dict(success=bool(success), policy_steps=used, replans=len(self.records),
                    normalized_action_mae={key: total / count for key, (total, count) in sums.items()})


def run_episode(ev, utils, model, sampler, suite, cfg, processor, args, task, trial, drive, offsets):
    folder = args.output / f"task_{task:02d}_trial_{trial:03d}_{drive}"
    folder.mkdir()
    # The same geometry noise is used across replans and arms within a task/trial,
    # so a mismatched donor changes scene conditioning without changing its initial noise.
    seed = args.geometry_seed + task * 100000 + trial
    comp = EpisodeComparison(model, sampler, offsets, tuple(cfg.data.train.geometry_size),
                             seed, args, drive, folder, int(cfg.EVALUATION.replan_steps))
    original = model.infer_action

    @wraps(original)
    def infer(**kwargs):
        return comp.predict(original, **kwargs)

    ev.set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    env, description = utils.get_libero_env(suite.get_task(task), utils.LIBERO_ENV_RESOLUTION, cfg.seed)
    try:
        with patch.object(model, "infer_action", infer):
            success, frames, _, _ = ev.run_single_episode(
                env=env, initial_state=deepcopy(suite.get_task_init_states(task)[trial]),
                task_description=description, model=model, processor=processor, cfg=cfg, episode_idx=trial,
                action_horizon=int(cfg.EVALUATION.action_horizon or (cfg.data.train.num_frames - 1)),
                input_w=int(cfg.data.train.video_size[1]), input_h=int(cfg.data.train.video_size[0]),
                model_device=str(cfg.EVALUATION.device))
        report = comp.finish(success, len(frames))
        if args.video:
            utils.save_rollout_video(folder, frames, f"task{task}_trial{trial}_{drive}", success, description)
        return dict(task=task, trial=trial, drive=drive, geometry_seed=seed, **report)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-config", required=True, type=Path, help="Resolved eval_config.yaml from the 20k run")
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--stats", type=Path, help="Training dataset_stats.json on this host")
    parser.add_argument("--output", required=True, type=Path, help="New results directory")
    parser.add_argument("--override", action="append", default=[], metavar="key=value",
                        help="Override resolved config values, e.g. model.dino_config.model_path=/local/model.safetensors")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tasks", nargs="+", type=int, default=list(range(10)),
                        help="LIBERO-10 task IDs (default: all tasks 0 through 9)")
    parser.add_argument("--trials", type=int, default=50, help="Initial states per task, starting at 0 (default: 50)")
    parser.add_argument("--drive", nargs="+", choices=list("ABC"), default=list("ABC"),
                        help="Arms to evaluate in closed loop (default: A B C). Each also records paired actions.")
    parser.add_argument("--alpha", type=float, default=.1)
    parser.add_argument("--geometry-seed", type=int, default=1729)
    parser.add_argument("--geometry-steps", type=int, default=10)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--save-geometry", action="store_true", help="Save exact per-layer K/V; large disk usage")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or args.geometry_steps < 1 or args.trials < 1 or args.geometry_seed < 0:
        parser.error("Check alpha [0,1], geometry steps, trials and geometry seed")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.drive)) != len(args.drive):
        parser.error("Use distinct tasks and driving arms")
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("--output must be a new directory")
    for key in ("ckpt", "eval_config", "stats"):
        path = getattr(args, key)
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
        if path is not None:
            setattr(args, key, path.resolve())

    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo / "src"), os.environ.get("LIBERO_ROOT", str(repo.parent / "LIBERO"))]
    from experiments.libero import eval_libero_single as ev, libero_utils as utils
    from experiments.libero.eval_libero10_features import SUITE, geometry_sample, load_policy
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(OmegaConf.load(args.eval_config), OmegaConf.from_dotlist(args.override))
    cfg.ckpt = str(args.ckpt)
    cfg.EVALUATION.update(dict(task_suite_name=SUITE, device=args.device, num_trials=args.trials,
                               visualize_future_video=False, output_dir=str(args.output)))
    if args.stats:
        cfg.EVALUATION.dataset_stats_path = str(args.stats)
    cfg.EVALUATION.dataset_stats_path = str(ev._resolve_dataset_stats_path(cfg))
    if cfg.seed is None or cfg.EVALUATION.get("use_action_ensembler", False):
        parser.error("This paired test requires a fixed seed and use_action_ensembler=false")
    offsets = list(range(0, int(cfg.data.train.num_frames), int(cfg.data.train.action_video_freq_ratio)))
    if not {4, 8}.issubset(offsets) or int(cfg.model.geometry_config.patch_size[0]) != 1:
        parser.error("Expected future offsets +4/+8 and independent temporal geometry patches")
    if int(cfg.EVALUATION.replan_steps) < 1:
        parser.error("replan_steps must be positive")
    suite = ev.benchmark.get_benchmark_dict()[SUITE]()
    for task in args.tasks:
        if not 0 <= task < suite.n_tasks or args.trials > len(suite.get_task_init_states(task)):
            parser.error(f"Unavailable task or number of initial states for task {task}")

    ev.set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    expected_episodes = len(args.tasks) * args.trials * len(args.drive)
    print(f"LIBERO-10: tasks={args.tasks}, initial states per task={args.trials}, "
          f"driving arms={args.drive}, total episodes={expected_episodes}", flush=True)
    model = load_policy(cfg, ev)
    dino = model.dino_video_expert
    merged_dino = dino.output_patch_space == "merged" and tuple(dino.latent_patch_size) != (1, 1, 1)
    if args.alpha and args.geometry_steps > 1 and merged_dino:
        parser.error("This merged-output checkpoint only supports --geometry-steps 1")
    processor = ev.instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(ev.load_dataset_stats_from_json(cfg.EVALUATION.dataset_stats_path))
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.output / "eval_config.yaml", resolve=True)
    results = []
    for task in args.tasks:
        cfg.EVALUATION.task_id = task
        for trial in range(args.trials):
            for drive in args.drive:
                row = run_episode(ev, utils, model, geometry_sample, suite, cfg, processor,
                                  args, task, trial, drive, offsets)
                results.append(row)
                rates = {}
                for arm in args.drive:
                    group = [r["success"] for r in results if r["drive"] == arm]
                    if group:
                        rates[arm] = sum(group) / len(group)
                report = dict(alpha=args.alpha, future_offsets=[4, 8], geometry_steps=args.geometry_steps,
                              drive=args.drive, tasks=args.tasks, trials=args.trials, action_seed=int(cfg.seed),
                              completed_episodes=len(results), expected_episodes=expected_episodes,
                              success_rate_by_drive=rates, episodes=results)
                tmp = args.output / "summary.json.tmp"
                tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                tmp.replace(args.output / "summary.json")
                print(f"[{len(results)}/{expected_episodes}] task={task} trial={trial} "
                      f"drive={drive} success={row['success']} "
                      f"paired MAE={row['normalized_action_mae']}", flush=True)


if __name__ == "__main__":
    main()
