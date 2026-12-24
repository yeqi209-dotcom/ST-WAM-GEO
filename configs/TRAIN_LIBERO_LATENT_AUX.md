# ST-WAM-GEO v2：LIBERO 真值深度、三专家与 CAIR

本页对应 `geometry_config.mode=latent_aux`。建议先验证 N0、N1，再跑 N2。旧 C 仍用 `libero_geometry_mot` 和[旧版指南](TRAIN_LIBERO_GT_GEOMETRY_CAIR.md)。**旧四专家 checkpoint 不能直接作为新版 resume。** 新版按原 ST-WAM 从 Wan 及转换后的 Action/DINO 权重初始化，不需要额外具身预训练。

| 实验 | Hydra task | 当前深度 + 历史 CAIR | 未来深度回归 | 辅助头读取动作隐藏态 |
|---|---|---|---|---|
| N0 | `libero_geometry_latent_aux_n0` | 是 | 无，无需深度 latent 缓存 | 否 |
| N1 主方案 | `libero_geometry_latent_aux` | 是 | 是 | 否 |
| N2 | `libero_geometry_latent_aux_n2` | 是 | 是 | 是，截断动作梯度 |

三个版本都只有 Video / DINO / Action 三个 MoT expert。当前和过去四帧 [-24,-16,-8,-1] 的深度共用一个逐视角 CNN。每帧 98 个几何 token；当前帧追加到动作交叉注意力，历史帧与 DINO 一起由 Qwen 查询，CAIR 输出 8 个 token。标准推理只去噪动作，**必须提供当前和历史深度观测，无需未来深度标签或离线缓存**。

N1/N2 用 Video 与 DINO 的 MoT 隐藏态（各自输出头之前）回归干净的 Wan 深度 latent。每四个未来 DINO 时间位置顺序融合为一个 VAE 时间位置。N2 分别读取前后 16 步的加噪动作隐藏态，单向传给辅助头。损失为原三项 Flow Matching 加 `0.01 × masked MSE`，几何梯度回传到视觉专家。DINO 仍使用 36k 的 2×2 dense 设置；本实验不单独解决其输出维度问题。

## 1. 服务器准备

在服务器的干净工作目录中切换到本分支：`git fetch origin`，然后执行 `git switch feature/libero-geometry-latent-aux`。按 [8×B200 手册](../DEPLOY_8xB200.md) 第 1–7 节部署环境、基础权重、四套 LIBERO LeRobot 数据、T5 和 RGB VAE 缓存。DINO 缓存只需一份：按[真值指南](TRAIN_LIBERO_GT_GEOMETRY_CAIR.md)第 1 节下载并核对，或用部署手册第 7 节的自建缓存并调整下方 DINO 路径。按真值指南第 2.1–2.2 节准备和对齐深度帧库。**跳过旧版像素深度窗口打包**。所有真实数据及 checkpoint 仅放服务器数据盘，禁止提交。

从仓库根目录运行以下 Bash 命令。环境脚本由部署手册生成；按本机实际路径调整。训练数据盘通过 `data` 软链接访问。N0 仍需米制帧库；无需执行第 2 节，直接进入第 3 节。

```bash
source deployment/env.sh
export WAIT_FOR_GPUS=0
TASK=libero_geometry_latent_aux
DINO="$STWAM_ROOT/dataset/dino_latents_cache/libero_dino_cache"
BANK="$STWAM_ROOT/dataset/geometry_frames/libero/depth_frames.npy"
CACHE="$STWAM_ROOT/dataset/geometry_latents/libero/train"
python -m pytest -q tests
```

帧库必须是 [N,H,2H] 的浮点米制真值深度，左 agentview、右 robot0_eye_in_hand，旋转须与 RGB 一致；无效值用 0 或 NaN。训练和测评均按相机 nearest 到 56×56，再 clip 到 0–10 m 除以 10。可复用 56×112 帧库；如能从模拟器重渲染，建议用高分辨率帧库生成未来标签。若有效性另存，给下方 `GEO` 数组追加 `"data.train.geometry_valid_cache_path=/path/to/depth_valid.npy"`，形状与 BANK 相同。

## 2. N1/N2 未来标签（共用一份）

先按训练数据估算每视角 [near,far]（0.5/99.5 分位数），检查是否覆盖抓取范围。以下 BOUNDS 只是初始值；采纳标定结果时，替换为命令打印的整行字符串，保留引号。固定该值用于缓存、训练、测评。更换标定、训练集顺序、源帧库、相机或 VAE 版本时使用**新的缓存目录**。

```bash
GEO=("data.train.geometry_frame_cache_path=$BANK" "data.train.geometry_cache_dir=$CACHE")
LABELS=()  # 若另有高分辨率监督，可用 LABELS=(--frame-depths /path/to/native.npy --frame-valid /path/to/valid.npy)
python scripts/prepare_geometry_latents.py --calibrate "${LABELS[@]}" "${GEO[@]}"
BOUNDS='model.geometry_config.depth_bounds=[[0.25,3.0],[0.02,2.0]]'
python scripts/prepare_geometry_latents.py --reconstruct --limit 32 \
  "${LABELS[@]}" "${GEO[@]}" "${STWAM_COMMON[@]}" "$BOUNDS"
```

重建只验证 GT→VAE→GT，不等于模型预测。用不同 `--start` 覆盖各 suite 和抓取阶段，比较双相机 MAE（cm）、AbsRel、δ₁、截断率和深度突变处的 MAE。若腕部边缘误差或截断率很高，先核查标定、源深度与视角顺序，避免直接全量训练。

```bash
torchrun --standalone --nproc_per_node=8 scripts/prepare_geometry_latents.py \
  "${LABELS[@]}" "${GEO[@]}" "${STWAM_COMMON[@]}" "$BOUNDS"
python scripts/prepare_geometry_latents.py --check-only "${GEO[@]}" "$BOUNDS"
```

按 rank 分配互不重叠的 sample 索引，写入临时文件后原子替换；中断后原命令会检查并复用已有窗口。检查器不加载模型。缓存按索引核对 episode 内截断后的帧号、标定和表示参数，仍需人工抽查物理对齐。每窗 [0,4,…,32] 共 9 帧，逐相机转逆深度、按固定界限映射到 [-1,1]，复制到三通道并用冻结 Wan VAE 编码。丢弃首个 latent，只保存 [48,2,14,28] BF16 与 [1,2,14,28] 有效掩码。4 帧组含时间 padding 时整组排除；有效采样不足一半的空间块也排除。按 277713 个窗口估算，纯张量约 21.1 GB，需另留文件系统和约 28 万个文件的 inode 空间。

## 3. 短跑与训练

先在独立输出目录跑 20 个 optimizer step，确认显存、吞吐、总损失和 `loss_geometry_raw`。N0 预期几何损失为零；N1/N2 在有效未来窗口应非零。使用相同初始权重、DINO 网格、训练量、seed 和动作评测参数。按实测调整 microbatch 和梯度累积，保持 8 × 1 × 16 = 128 的全局 batch。短跑结束也可能保存权重。

```bash
# N0 可改为 TASK=libero_geometry_latent_aux_n0，N2 改为 TASK=libero_geometry_latent_aux_n2
RUN="$STWAM_ROOT/runs/${TASK}_seed42"
TRAIN=("task=$TASK" "${STWAM_COMMON[@]}" "data.train.dino_latent_cache_dir=$DINO"
       "data.train.geometry_frame_cache_path=$BANK" batch_size=1 gradient_accumulation_steps=16
       num_workers=6 mixed_precision=bf16 seed=42 resume=null save_accelerate_state=false
       wandb.enabled=false eval_every=0)
if [[ "$TASK" != libero_geometry_latent_aux_n0 ]]; then
  TRAIN+=("data.train.geometry_cache_dir=$CACHE" "${BOUNDS:?请先设置 BOUNDS}")
fi
# 有独立观测有效性帧库时，训练也追加相同的 data.train.geometry_valid_cache_path
bash scripts/train_zero1.sh 8 "${TRAIN[@]}" "output_dir=${RUN}_smoke" max_steps=20 log_every=1 save_every=0
```

确认短跑通过后再启动正式训练，使用新的 RUN 目录。若需要和某个 36k 实验严格比较，统一所有对照组的优化步数及样本曝光量；默认 10 epochs 不一定是 36k。

```bash
bash scripts/train_zero1.sh 8 "${TRAIN[@]}" "output_dir=$RUN" \
  num_epochs=10 max_steps=null learning_rate=1e-4 log_every=10 save_every=2000
```

默认只保存权重。用同模式、同标定的权重重新启动时将 `TRAIN` 中 `resume=null` 替换为权重路径，优化器、调度和步数会重新开始。N0、N1、N2 checkpoint 需各自对应的配置。

## 4. 动作评测和独立诊断

按 [8×B200 手册](../DEPLOY_8xB200.md) 第 11 节准备 LIBERO、MuJoCo 和 EGL。下面用常驻进程评测四个 suite，40 个任务各跑 50 个回合。每个 checkpoint 单独指定输出目录。若 CUDA 与 EGL 编号不同，按服务器配置传入 `--egl-device-map`。

```bash
export LIBERO_ROOT=/path/to/LIBERO
CKPT="$RUN/checkpoints/weights/step_002000.pt"  # 替换为实际待测权重
EVAL=("${STWAM_COMMON[@]}" model.dino_video_dit_pretrained_path=null)
if [[ "$TASK" != libero_geometry_latent_aux_n0 ]]; then EVAL+=("$BOUNDS"); fi
POOL=()
for setting in "${EVAL[@]}" EVALUATION.num_inference_steps=10 EVALUATION.replan_steps=10; do
  POOL+=(--extra-override "$setting")
done
python experiments/libero/run_libero_persistent_pool.py --config "$TASK" --ckpt "$CKPT" \
  --output-dir "$RUN/eval/$(basename "$CKPT" .pt)" --num-trials 50 --expected-num-tasks 40 \
  --gpu-ids 0,1,2,3,4,5,6,7 --workers-per-gpu 1 "${POOL[@]}"
```

单独导出 LIBERO-10 十个任务、每个任务一个回合的特征，限 N1/N2。输出目录必须尚不存在。使用实际训练配置和模型路径，必要时加 `--stats /path/to/dataset_stats.json`。

```bash
TRACE=()
for setting in "${STWAM_COMMON[@]}" "$BOUNDS"; do TRACE+=(--override "$setting"); done
python experiments/libero/eval_libero10_features.py --task-config "$TASK" \
  --ckpt "$CKPT" --output "$RUN/trace10" --geometry-steps 10 "${TRACE[@]}"
```

诊断在动作生成后单独从噪声采样视频和 DINO，再用几何头回归未来 latent；N2 读取动作最后一次去噪的隐藏态。用当前真值深度单帧编码补足因果解码前缀。保存 `predicted_future_depth`（**米，勿再乘 10**）、`predicted_geometry_latents`、`predicted_future_dino`、当前 RGB/深度、DINO 和动作。这里的 `--geometry-steps` 仅控制额外视觉采样，标准动作评测不会运行辅助头。按视角、时间偏移对齐真值，单独比较静止区、运动区及复制当前帧基线。正式策略指标以四个 suite 的配对成功率为准。
