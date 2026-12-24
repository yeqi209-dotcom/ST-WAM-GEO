# ST-WAM-GEO

**LIBERO v2（N1 主方案）**：使用 `task=libero_geometry_latent_aux`。
Video、DINO 和 Action 保留为三个 MoT expert。当前深度经共享编码器进入动作交叉注意力，
历史深度与 DINO 一起进入 CAIR。训练时辅助头回归未来真值深度的 Wan VAE latent；
标准推理只去噪动作，仍需当前和历史深度。服务器准备、缓存生成、N0/N2 消融、训练及评测见
[LIBERO v2 训练指南](configs/TRAIN_LIBERO_LATENT_AUX.md)。
旧四专家权重不能直接用于 v2 续训。

**旧版四专家**：`libero_geometry_mot` 和 `robotwin_geometry_mot` 的说明见
[GEOMETRY_MOT_README.md](GEOMETRY_MOT_README.md)，LIBERO A/B/C 的配置见
[真值深度与 CAIR 指南](configs/TRAIN_LIBERO_GT_GEOMETRY_CAIR.md)。以下保留上游安装、权重与 baseline 说明。

训练默认只保存 `checkpoints/weights/step_xxxxxx.pt`（`save_accelerate_state=false`），
不生成 DeepSpeed/Accelerate state。可用 `resume=/path/to/weights/step_xxxxxx.pt`
加载权重继续训练，但 optimizer、学习率调度、step 和数据进度会重新开始；请使用新的
`output_dir`，并将 `max_steps` 设为本次还要训练的步数。已有启动命令中的
`save_accelerate_state=true` 需要改为 `false`。详见
[8×B200 部署手册](DEPLOY_8xB200.md) 和 [LIBERO 训练手册](configs/TRAIN_LIBERO_8xB200.md)。

[![arXiv](https://img.shields.io/badge/arXiv-2607.28993-b31b1b.svg)](https://arxiv.org/abs/2607.28993)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://thu-wangmx.github.io/st-wam/)
[![ModelScope](https://img.shields.io/badge/ModelScope-Checkpoints-624aff.svg)](https://modelscope.cn/models/THU4Spiderman/Semantic_Temporal_World_Action_Model)

Official implementation of **ST-WAM: Semantic-Temporal World Action Model for
Robust Manipulation under Visual Distribution Shifts**.

ST-WAM extends [FastWAM](https://github.com/yuantianyuan01/FastWAM) with two
complementary components:

- a semantic future expert that predicts frozen DINOv3 features alongside the
  VAE video and action experts; and
- Current-Anchored Intent Readout (CAIR), which uses frozen Qwen3-VL current
  semantics to retrieve short-horizon evidence from frozen DINO history and
  conditions only the action expert.

The repository includes the full LIBERO and RoboTwin training/evaluation paths,
selected paper ablations, latent-cache tools, and persistent multi-GPU evaluators.

## Installation

The reference environment uses Python 3.10, CUDA 12.8, PyTorch 2.7.1, and
bf16 training.

```bash
conda create -n st-wam python=3.10 -y
conda activate st-wam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Install LIBERO and RoboTwin from their official repositories. The RoboTwin
evaluation wrapper expects its checkout at `third_party/RoboTwin` by default.

## Required Models

The main configuration uses:

- `Wan-AI/Wan2.2-TI2V-5B`
- `Wan-AI/Wan2.1-T2V-1.3B` tokenizer assets
- `facebook/dinov3-vits16-pretrain-lvd1689m`
- `Qwen/Qwen3-VL-4B-Instruct`

Put locally generated initialization weights under `checkpoints/`:

```text
checkpoints/
  ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
  DinoVideoDiT_smallvideo_from_Wan22_alphascale_1024hdim.pt
  dinov3_weights/
    dinov3_vits16_timm_lvd1689m.safetensors
```

Generate the two DiT initializations with:

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam_wan5b_dino_s_aux_mot_short_qwen3vl_hist4.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt

python scripts/preprocess_dino_video_dit_backbone.py \
  --model-config configs/model/fastwam_wan5b_dino_s_aux_mot_short_qwen3vl_hist4.yaml \
  --output checkpoints/DinoVideoDiT_smallvideo_from_Wan22_alphascale_1024hdim.pt
```

## Released Checkpoints

Trained ST-WAM checkpoints are available on
[ModelScope](https://modelscope.cn/models/THU4Spiderman/Semantic_Temporal_World_Action_Model).

## Data And Caches

Dataset locations are relative in `configs/data/` and can be overridden with
Hydra. The LIBERO main task expects precomputed Wan VAE and DINO frame caches.
For RoboTwin, online DINO encoding is recommended because both the dataset and
the resulting feature cache are substantially larger. A precomputed
[RoboTwin DINO cache](https://modelscope.cn/datasets/THU4Spiderman/Robotwin-dino-cache)
is nevertheless provided as an optional download.

```bash
TASK=libero_wan5b_dino_s_aux_mot_short_qwen3vl_hist4_vae_mmap_2cam_224_1e-4

torchrun --standalone --nproc_per_node=8 \
  scripts/precompute_text_embeds.py task=${TASK}
torchrun --standalone --nproc_per_node=8 \
  scripts/precompute_vae_latents.py task=${TASK}
torchrun --standalone --nproc_per_node=8 \
  scripts/precompute_dino_latents.py task=${TASK}
```

Cache directories and cache modes are defined in the selected task YAML. Use
Hydra overrides when storing caches elsewhere.

## Training

Main LIBERO training uses 8 GPUs, micro-batch 8 per GPU, gradient accumulation
2, and global batch 128:

```bash
bash scripts/train_zero1.sh 8 \
  task=libero_wan5b_dino_s_aux_mot_short_qwen3vl_hist4_vae_mmap_2cam_224_1e-4 \
  output_dir=./runs/st_wam_libero \
  model.semantic_history_config.vlm_model_name_or_path=/path/to/Qwen3-VL-4B-Instruct \
  wandb.enabled=false
```

The main RoboTwin configuration is
`robotwin_wan5b_dino_s_aux_mot_short_qwen3vl_hist4_3cam_384x320_1e-4`.
Distributed launch details are cluster dependent; keep the paper's global batch
1024 when changing GPU count or per-device batch size.

## Evaluation

LIBERO evaluates all four suites with 50 trials per task and replans every 10
environment steps:

```bash
export LIBERO_ROOT=/path/to/LIBERO
python experiments/libero/run_libero_persistent_pool.py \
  --config libero_wan5b_dino_s_aux_mot_short_qwen3vl_hist4_vae_mmap_2cam_224_1e-4 \
  --ckpt /path/to/checkpoint.pt --num-trials 50 --expected-num-tasks 40 \
  --output-dir ./evaluate_results/libero/st_wam --gpu-ids 0,1,2,3,4,5,6,7 \
  --workers-per-gpu 1 --extra-override model.dino_video_dit_pretrained_path=null
```

`experiments/libero/run_libero_persistent_pool.py` keeps one model instance per
worker, skips completed tasks on resume, supports worker restarts, and accepts a
CUDA-to-EGL device map for headless rendering. Run it with `--help` for all
options.

RoboTwin replans every 24 steps. The manager evaluates every task by default;
set either one task or a validated task list:

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_wan5b_dino_s_aux_mot_short_qwen3vl_hist4_3cam_384x320_1e-4 \
  ckpt=/path/to/checkpoint.pt \
  EVALUATION.task_names='[adjust_bottle,click_bell]' \
  EVALUATION.eval_video_log=false \
  model.semantic_history_config.vlm_model_name_or_path=/path/to/Qwen3-VL-4B-Instruct \
  model.semantic_history_config.allow_vlm_path_relocation=true
```

## Ablation Configurations

| Paper variant | Model configuration |
| --- | --- |
| DINO Future Only | `fastwam_dino_s_smallvideo` |
| Dual-Space w/o CAIR | `fastwam_wan5b_dino_s_aux_mot` |
| w/o Semantic Future Expert | `fastwam_qwen3vl_dino_history` |
| Qwen Current Only | `fastwam_wan5b_dino_s_aux_mot_short_qwen3vl_current` |
| CAIR with VAE History | `fastwam_wan5b_dino_s_aux_mot_short_qwen3vl_vae_hist4` |
| ST-WAM | `fastwam_wan5b_dino_s_aux_mot_short_qwen3vl_hist4` |

Matching benchmark task YAMLs are in `configs/task/`.

## Acknowledgements

This project is built on FastWAM and uses components from Wan, DINOv3,
Qwen3-VL, LIBERO, and RoboTwin. Their licenses and usage terms continue to
apply. RoboTwin-derived source is kept under `third_party/RoboTwin` with its
upstream notices.

## License

See [LICENSE](LICENSE).

## Citation

If you find this work useful, please cite:

```bibtex
@article{wang2026stwam,
  title={{ST-WAM}: Semantic-Temporal World Action Model for Robust Manipulation under Visual Distribution Shifts},
  author={Wang, Mingxin and Hu, Bin and Qian, Bin and Jiang, Kaitao and Wu, Haoning and Yan, Feng and Jing, Bowen and Hao, Ruiyang and Wang, Enyi and Niu, Kangning and Yang, Yandan and Xu, Mu and Wang, Yan and Liu, Houde and Li, Tianlun},
  journal={arXiv preprint arXiv:2607.28993},
  year={2026}
}
```
