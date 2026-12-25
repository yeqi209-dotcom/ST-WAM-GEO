"""CPU integration of the new geometry paths with real small DiTs and CAIR."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import test_geometry_auxiliary as aux
from test_geometry_mot import real_modules, make_model, small_sample

ROOT = Path(__file__).resolve().parents[1]
codec = aux.load_file(ROOT / "src/fastwam/datasets/geometry_latents.py")
GeoLatentHead = aux.load_file(aux.MODEL_PATH.with_name("geometry_latent_head.py")).GeoLatentHead
GeoObsEncoder = aux.load_file(aux.MODEL_PATH.with_name("geometry_observation.py")).GeoObsEncoder
Adapter = aux.load_file(aux.MODEL_PATH.with_name("semantic_history.py")).QwenDINOHistoryActionAdapter


@pytest.fixture
def model_factory(real_modules, monkeypatch):
    scope = aux.Model.__init__.__globals__
    monkeypatch.setitem(scope, "GeoObsEncoder", GeoObsEncoder)
    monkeypatch.setitem(scope, "GeoLatentHead", GeoLatentHead)
    monkeypatch.setattr(Adapter, "_load_processor", lambda *a, **kw: None)
    monkeypatch.setattr(Adapter, "_load_vlm_model", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(Adapter, "_infer_vlm_hidden_dim", lambda *a: 8)
    monkeypatch.setattr(Adapter, "encode_qwen_hidden", lambda *a, **kw: (torch.ones(1, 2, 8), None))

    def create(variant=1, dtype=torch.float32):
        base = make_model(real_modules, enabled=False, dtype=dtype)
        offsets = [-24, -16, -8, -1]
        adapter = Adapter(vlm_model_name_or_path="test", dino_dim=2, text_dim=8, history_offsets=offsets,
                          resampler_dim=8, num_layers=1, num_heads=2, history_geometry_dim=16)
        config = dict(enabled=True, mode="latent_aux", hidden_dim=16, action_conditioning=True,
                      history_conditioning=True, predict_future=variant != 0,
                      prediction_head=dict(hidden_dim=16, num_heads=2, num_layers=1, use_action_hidden=variant == 2))
        model = aux.Model(video_expert=base.video_expert, dino_video_expert=base.dino_video_expert,
                          action_expert=base.action_expert, mot=base.mot, vae=base.vae,
                          dino_encoder=None, text_dim=8, semantic_history_encoder=adapter,
                          semantic_history_config=dict(history_offsets=offsets, geometry_history_enabled=True),
                          geometry_config=config, loss_lambda_geometry=.01 if variant else 0,
                          torch_dtype=dtype).to(dtype=dtype)
        aux.Trainer._apply_dit_only_train_mode(model)
        return model
    return create


def batch_for(variant=1):
    batch = small_sample()
    del batch["geometry"], batch["geometry_valid"]
    batch.update(current_geometry=torch.rand(1, 1, 1, 16, 32), history_geometry=torch.rand(1, 1, 4, 16, 32),
                 history_dino_latents=torch.randn(1, 2, 4, 2, 4), semantic_image=torch.rand(1, 3, 16, 32),
                 prompt=["place object"])
    if variant:
        batch.update(future_geometry_latents=torch.randn(1, 2, 2, 2, 4),
                     future_geometry_valid=torch.ones(1, 1, 2, 2, 4, dtype=torch.bool))
    return batch


@pytest.mark.parametrize("variant,dtype", [(0, torch.float32), (1, torch.bfloat16), (2, torch.float32)])
def test_training_and_reload(variant, dtype, model_factory, tmp_path):
    model = model_factory(variant, dtype)
    assert model.mot.expert_order == ["video", "dino", "action"]
    batch = batch_for(variant)
    loss, metrics = model.training_loss(batch)
    assert torch.isfinite(loss)
    assert (metrics["loss_geometry_raw"] > 0) == bool(variant)
    loss.backward()
    for module in [model.geometry_observation.cnn[0], model.geometry_observation.project[-1],
                   model.semantic_history_encoder.history_geometry_in]:
        assert module.weight.grad.abs().sum() > 0
    if variant:
        assert model.geometry_head.output[-1].weight.grad.abs().sum() > 0
    path = tmp_path / "weights.pt"
    model.save_checkpoint(path, step=25)
    restored = model_factory(variant, dtype)
    assert restored.load_checkpoint(path) == 25
    for key, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[key])
    with pytest.raises(ValueError, match="latent_aux"):
        model_factory((variant+1) % 3).load_checkpoint(path)


def test_policy_isolation_and_static_cache(model_factory, monkeypatch):
    model = model_factory()
    batch = batch_for()
    outputs = []
    original = model.action_expert.post_dit

    def capture(*args, **kw):
        action = original(*args, **kw)
        outputs.append(action)
        return action

    monkeypatch.setattr(model.action_expert, "post_dit", capture)
    torch.manual_seed(42)
    model.training_loss(batch)
    batch["future_geometry_latents"].add_(100)
    for key in ("vae_latents", "dino_latents"):
        batch[key][:, :, 1:].add_(100.)
    torch.manual_seed(42)
    model.training_loss(batch)
    torch.testing.assert_close(outputs[0], outputs[1])

    monkeypatch.setattr(model, "_encode_input_image_latents_tensor", lambda **kw: batch["vae_latents"][:, :, :1])
    monkeypatch.setattr(model, "_encode_single_frame_dino", lambda x: batch["dino_latents"][:, :, :1])
    monkeypatch.setattr(model.geometry_head, "forward", lambda *a, **kw: pytest.fail("Ran training head in policy"))
    kwargs = {k: batch[k] for k in ("context", "context_mask", "current_geometry",
                                      "history_geometry", "history_dino_latents")}
    kwargs.update(input_image=batch["semantic_image"], prompt=None, semantic_prompt="place object",
                  action_horizon=32, num_inference_steps=2, seed=1)
    action = model.infer_action(**kwargs)["action"]
    uncached = model.infer_action(**kwargs, use_static_kv_cache=False)["action"]
    torch.testing.assert_close(action, uncached, rtol=1e-4, atol=1e-5)
    for key in ("current_geometry", "history_geometry"):
        masked = model.infer_action(**{**kwargs, key: torch.zeros_like(kwargs[key])})["action"]
        assert not torch.equal(action, masked), key


def test_regression_gradients_and_mask():
    head = GeoLatentHead(12, 8, 8, 48, (2, 2), hidden_dim=16, num_heads=2, use_action_hidden=True)
    states = dict(video=torch.randn(2, 3*98, 12, requires_grad=True),
                  dino=torch.randn(2, 9*392, 8, requires_grad=True),
                  action=torch.randn(2, 32, 8, requires_grad=True))
    pad = torch.zeros(2, 32, dtype=torch.bool)
    pad[1, 16:] = True
    y = head(states, {"grid_size": (3, 7, 14)}, {"grid_size": (9, 14, 28), "latent_patch_mode": "flat"},
             torch.ones(2), torch.zeros(2), pad)
    assert y.shape == (2, 48, 2, 14, 28)
    valid = torch.ones_like(y[:, :1], dtype=torch.bool)
    is_pad = torch.zeros(2, 9, dtype=torch.bool)
    is_pad[:, -1] = True
    loss = head.loss(y, torch.zeros_like(y), valid, is_pad)
    torch.testing.assert_close(loss, y[:, :, 0].square().mean())
    assert head.loss(y, torch.zeros_like(y), ~valid, None) == 0
    loss.backward()
    for key in ("video", "dino"):
        assert states[key].grad.abs().sum() > 0
    assert states["action"].grad is None


@pytest.mark.parametrize("suffix,mode,use_action", [("_n0", "observations", False), ("", "latent", False),
                                                   ("_n2", "latent", True)])
def test_hydra_variants(suffix, mode, use_action):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["task=libero_geometry_latent_aux" + suffix])
    OmegaConf.resolve(cfg)
    assert cfg.model.geometry_config.mode == "latent_aux"
    assert cfg.model.geometry_config.prediction_head.use_action_hidden == use_action
    assert cfg.data.train.geometry_cache_mode == mode
    assert (cfg.model.loss.lambda_geometry > 0) == (mode == "latent")
    assert cfg.data.train.history_geometry_frame_offsets == cfg.model.semantic_history_config.history_offsets
    assert cfg.data.train.geometry_bounds == cfg.model.geometry_config.depth_bounds
    assert list(cfg.model.dino_video_dit_config.latent_patch_size) == [1, 2, 2]


def test_window_cache_roundtrip_and_alignment(monkeypatch, tmp_path):
    import sys
    monkeypatch.setitem(sys.modules, "fastwam.utils.config_resolvers", aux.load_file(
        ROOT / "src/fastwam/utils/config_resolvers.py"))
    script = aux.load_file(ROOT / "scripts/prepare_geometry_latents.py")

    class Index:
        video_sample_indices = list(range(0, 33, 4))

        def __len__(self):
            return 34

        def _get_video_global_indices(self, i):
            return [min(33, i + off) for off in self.video_sample_indices]

    class VAE:
        def encode(self, x, device):
            return x[:, :1, ::4, ::16, ::16].expand(-1, 48, -1, -1, -1)

        def decode(self, z, device):
            z = torch.cat((z[:, :, :1], z[:, :, 1:].repeat_interleave(4, 2)), 2)
            return z[:, :3].repeat_interleave(16, 3).repeat_interleave(16, 4)

    monkeypatch.setattr(script, "instantiate", lambda cfg: Index())
    monkeypatch.setattr(script, "build_vae", lambda *args: VAE())
    bank = tmp_path / "demo.npy"
    array = np.full((34, 56, 112), 1., dtype=np.float32)
    array[:, :, 56:] = .1
    array[1:] *= np.linspace(1., 1.2, 33, dtype=np.float32)[:, None, None]
    array[1:, :28, :28] = np.nan
    np.save(bank, array)
    out = tmp_path / "latents"
    argv = ["prepare_geometry_latents.py", "--frame-depths", str(bank), "--output", str(out)]
    for more in (["--calibrate"], ["--reconstruct", "--limit", "2"], [], ["--check-only"]):
        monkeypatch.setattr(sys, "argv", argv + more)
        script.main()
        if more and more[0] in ("--calibrate", "--reconstruct"):
            assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv + ["--reconstruct", "--start", "33"])
    with pytest.raises(ValueError, match="No valid pixels"):
        script.main()
    monkeypatch.setattr(sys, "argv", argv + ["--reconstruct", "--limit", "1"])
    monkeypatch.setattr(VAE, "encode", lambda self, x, device: x[:, :1])
    with pytest.raises(ValueError, match="Wan depth encodings"):
        script.main()
    spec = codec.geometry_spec(OmegaConf.create([[.25, 3.], [.02, 2.]]), [224, 448],
                               Index.video_sample_indices, "Wan-AI/Wan2.2-TI2V-5B")
    ids = Index()._get_video_global_indices(0)
    z, valid = codec.load_geometry_latent(out, 0, ids, spec)
    assert z.shape == (48, 2, 14, 28)
    _, tail = codec.load_geometry_latent(out, 33, [33]*9, spec)
    assert not tail.any()
    assert not valid[..., 0, 0].any() and valid[..., 0, -1].all()
    with pytest.raises(ValueError, match="alignment"):
        codec.load_geometry_latent(out, 0, [1]*9, spec)
    gt = torch.from_numpy(array[:1])
    x, _ = codec.depth_video(gt, spec)
    restored = codec.depth_metres(x, spec)
    torch.testing.assert_close(restored[:, 0, 0, 0], torch.tensor([1., .1]))
    obs = codec.observation_depth(gt, (56, 112), 10.)
    torch.testing.assert_close(obs, gt/10.)


@pytest.mark.parametrize("variant", [1, 2])
def test_diagnostic_uses_current_depth_only(model_factory, monkeypatch, variant):
    diag = aux.load_file(ROOT / "experiments/libero/eval_libero10_features.py")
    model = model_factory(variant).eval()
    model.geometry_config["depth_bounds"] = [[.25, 3.], [.02, 2.]]
    monkeypatch.setattr(model.vae, "encode", lambda x, device: x[:, :2, :, ::16, ::16], raising=False)
    monkeypatch.setattr(model.vae, "decode", lambda z, device: torch.cat(
        (z[:, :, :1], z[:, :, 1:].repeat_interleave(4, dim=2)), dim=2), raising=False)
    b = batch_for(variant)
    monkeypatch.setattr(model, "_encode_input_image_latents_tensor", lambda **kw: b["vae_latents"][:, :, :1])
    monkeypatch.setattr(model, "_encode_single_frame_dino", lambda x: b["dino_latents"][:, :, :1])
    with diag.capture_policy(model, 0) as capture:
        model.infer_action(prompt=None, input_image=b["semantic_image"], semantic_prompt="test",
                           action_horizon=32, num_inference_steps=2, seed=1,
                           **{k: b[k] for k in ("context", "context_mask", "history_dino_latents",
                                                "current_geometry", "history_geometry")})
    capture.update(current_depth_m=torch.ones(1, 32, 64), video_size=[32, 64])
    diag_out = diag.geometry_sample(model, capture, list(range(0, 33, 4)), (16, 32), 123, 2)
    assert diag_out["predicted_future_depth"].shape == (8, 2, 4)
    assert diag_out["predicted_future_dino"].shape == (2, 8, 2, 4)
    assert (diag_out["predicted_future_depth"] > 0).all()
