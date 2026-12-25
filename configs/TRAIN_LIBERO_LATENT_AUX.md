# ST-WAM-GEO v2：LIBERO 真值深度、三专家与 CAIR

本页对应 `geometry_config.mode=latent_aux`。**优先训练 N1，再做 N0 对照，最后跑 N2。** 第 3 节给出了 20 步检查、1,000 步权重比较和正式训练命令。旧 C 仍用 `libero_geometry_mot` 和[旧版指南](TRAIN_LIBERO_GT_GEOMETRY_CAIR.md)。**旧四专家 checkpoint 不能直接作为新版 resume。** 新版按原 ST-WAM 从 Wan 及转换后的 Action/DINO 权重初始化，不需要额外具身预训练。

| 实验 | Hydra task | 当前深度 + 历史 CAIR | 未来深度回归 | 辅助头读取动作隐藏态 |
|---|---|---|---|---|
| N0 | `libero_geometry_latent_aux_n0` | 是 | 无，无需深度 latent 缓存 | 否 |
| N1 主方案 | `libero_geometry_latent_aux` | 是 | 是 | 否 |
| N2 | `libero_geometry_latent_aux_n2` | 是 | 是 | 是，截断动作梯度 |

三个版本都只有 Video / DINO / Action 三个 MoT expert。当前和过去四帧 [-24,-16,-8,-1] 的深度共用一个逐视角 CNN。每帧 98 个几何 token；当前帧追加到动作交叉注意力，历史帧与 DINO 一起由 Qwen 查询，CAIR 输出 8 个 token。标准推理只去噪动作，**必须提供当前和历史深度观测，无需未来深度标签或离线缓存**。

N1/N2 用 Video 与 DINO 的 MoT 隐藏态（各自输出头之前）回归干净的 Wan 深度 latent。每四个未来 DINO 时间位置顺序融合为一个 VAE 时间位置。N2 分别读取前后 16 步的加噪动作隐藏态，单向传给辅助头。损失为原三项 Flow Matching 加 `λgeo × masked MSE`（`model.loss.lambda_geometry` 默认 0.01），几何梯度回传到视觉专家。DINO 仍使用 36k 的 2×2 dense 设置；本实验不单独解决其输出维度问题。

## 1. 服务器准备

在服务器的干净工作目录中切换到本分支：`git fetch origin`，然后执行 `git switch feature/libero-geometry-latent-aux`。按 [8×B200 手册](../DEPLOY_8xB200.md) 第 1–7 节部署环境、基础权重、四套 LIBERO LeRobot 数据、T5 和 RGB VAE 缓存。DINO 缓存只需一份：按[真值指南](TRAIN_LIBERO_GT_GEOMETRY_CAIR.md)第 1 节下载并核对，或用部署手册第 7 节的自建缓存并调整下方 DINO 路径。按真值指南第 2.1–2.2 节准备和对齐深度帧库。**跳过旧版像素深度窗口打包**。所有真实数据及 checkpoint 仅放服务器数据盘，禁止提交。

从仓库根目录运行以下 Bash 命令。环境脚本由部署手册生成；按本机实际路径调整。训练数据盘通过 `data` 软链接访问。N0 仍需米制帧库；无需执行第 2 节，直接进入第 3 节。

```bash
source deployment/env.sh
export WAIT_FOR_GPUS=0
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

## 3. 短跑、权重选择与正式训练

**优先 N1，随后 N0，最后 N2。** N1 会实际读取未来标签并训练几何头，先用它检查整条链路。N0 保留当前与历史深度，只去掉未来监督，是判断辅助损失是否改善动作的必要对照。若未来缓存还没建好而观测帧库已就绪，可以先跑 N0。各组独立初始化，不要拿 N0 的权重接着跑 N1。

### 3.1 共用参数与 N1 的 20 步检查

在同一个 Bash 会话中执行第 1 节的变量设置和下方函数定义。N1/N2 还需第 2 节的 `BOUNDS` 和已检查的缓存。各组共用训练数据、预训练权重、DINO 网格、学习率、seed 和全局 batch（8 × 1 × 16 = 128）。如果调整每卡 batch，同步调整梯度累积。每次切换任务、权重或阶段都调用 `select_run` 重建参数；重复实验时换一个 `RUN_ROOT`，避免混用旧输出。

```bash
N1=libero_geometry_latent_aux
N0="${N1}_n0"
N2="${N1}_n2"
RUN_ROOT="$STWAM_ROOT/runs/geo_v2_seed42"

# select_run <任务> <几何权重> <阶段> 只设置变量，不启动训练。
select_run() {
  TASK="$1"
  RUN="$RUN_ROOT/${TASK}_geo${2}_${3}"
  TRAIN=("task=$TASK" "${STWAM_COMMON[@]}" "data.train.dino_latent_cache_dir=$DINO"
         "data.train.geometry_frame_cache_path=$BANK" "model.loss.lambda_geometry=$2"
         batch_size=1 gradient_accumulation_steps=16 num_workers=6 mixed_precision=bf16
         learning_rate=1e-4 seed=42 resume=null save_accelerate_state=false
         wandb.enabled=false eval_every=0 "output_dir=$RUN")
  # 如有独立观测有效性帧库，在此追加 TRAIN+=("data.train.geometry_valid_cache_path=/path/to/depth_valid.npy")
  if [[ "$TASK" != "$N0" ]]; then
    TRAIN+=("data.train.geometry_cache_dir=${CACHE:?请先设置 CACHE}" "${BOUNDS:?请先设置 BOUNDS}")
  fi
}
```

```bash
select_run "$N1" 0.01 smoke
bash scripts/train_zero1.sh 8 "${TRAIN[@]}" max_steps=20 log_every=1 save_every=0
```

确认显存、吞吐和各项损失正常，无 NaN/Inf。N1 在有有效未来标签的窗口上应有非零 `loss_geometry_raw`；若持续为零，先排查标签、时间 padding 和有效掩码。即使 `save_every=0`，训练结束时也会保存权重。20 步只验证流程，不据此选权重。

### 3.2 推荐的 1,000 步对照

新版回归干净的深度 latent，损失尺度与旧版深度 Flow Matching 不同。**建议比较 0.01 和 0.05，但训练不会自动搜索，也不强制先跑消融。** N1 两个权重共用同一份缓存。预算有限时，先用默认 0.01 验证 N1，再补 N0 和 0.05。

| 顺序 | 任务 | λgeo | 优化步数 | 用途 |
|---|---|---:|---:|---|
| 1 | N1 | 0.01 | 1,000 | 默认主方案 |
| 2 | N0 | 0 | 1,000 | 测量不加未来监督时的动作表现 |
| 3 | N1 | 0.05 | 1,000 | 检查加强监督的收益和代价 |
| 可选 | N1 | 0.10 | 1,000 | 仅在 0.05 有收益且动作稳定时扩展 |

```bash
pilot() {
  select_run "$1" "$2" pilot
  bash scripts/train_zero1.sh 8 "${TRAIN[@]}" max_steps=1000 log_every=10 save_every=500
}
# 同一台 8 卡服务器串行执行；任一组失败就先排查。
pilot "$N1" 0.01 && pilot "$N0" 0 && pilot "$N1" 0.05
# 可选：pilot "$N1" 0.10
```

每组独立从第 0 步开始，在 500、1,000 步比较。当前训练器按总步数设置 5% warmup（短跑为 50 步）和后续余弦调度，因此短跑仅用于初筛，不能当作正式长跑的前 1,000 步。固定 `seed=42` 也不保证所有随机初始化相同：训练器在模型构建后设置 seed。结果接近时用多个种子复核。

### 3.3 如何选 λgeo

| 检查项 | 比较方法 |
|---|---|
| `loss_action` | 对照 N0，看相同步段的趋势和末段均值，避免仅看最后一个点。 |
| `loss_video`、`loss_dino` | 检查加强几何监督后原有视觉任务是否持续变差。 |
| `loss_geometry_raw`、`loss_geometry` | 前者是未加权的 masked MSE，后者是 λgeo 乘以前者。N0 两项均为 0，不代表预测误差为零。不同 λ 的总 loss 不能直接排名。 |
| 未来深度 | 只比较 N1 各权重，按第 4 节单独导出预测。对齐相机、帧与轨迹，检查夹爪、物体边界和运动区；有对应真值时比较 MAE、AbsRel 和复制当前帧基线。 |
| 动作成功率 | 用同一组任务、初始状态、种子和重规划参数比较各组，重点记录 LIBERO-10。小样本只筛查明显退化。 |

如需判断梯度冲突，可另行测量几何损失对 Video/DINO 主干的梯度范数；默认训练日志没有这项分支指标。不要把整体梯度范数当作几何梯度。

**选择规则：** 0.05 的几何预测明显改善、动作表现稳定且视觉损失没有持续恶化时，优先选 0.05；差异不明确时保留 0.01。若两组 N1 的动作表现均明显弱于 N0，先检查深度对齐、掩码及损失尺度，再决定是否长跑。不要仅凭几何 loss 下降更快就提高权重。最终以正式训练后四个 suite 的配对成功率判断收益。

### 3.4 正式训练

先跑选定权重的 N1，再用相同预算独立训练 N0。N2 最后跑，沿用 N1 选定的 λ，只改变辅助头是否读取动作隐藏态。若只够一次正式训练，优先 N1；在完成 N0 前不对未来几何监督的增益下结论。

```bash
BEST_GEO=0.01  # 按第 3.3 节结果修改，例如 0.05
select_run "$N1" "$BEST_GEO" full
# 单独启动对照组时，将上一行替换为以下其中一行：
# select_run "$N0" 0 full
# select_run "$N2" "$BEST_GEO" full
bash scripts/train_zero1.sh 8 "${TRAIN[@]}" \
  num_epochs=10 max_steps=null log_every=10 save_every=2000
```

如需与 36k 实验严格比较，各组统一优化步数和样本曝光量；默认 10 epochs 不一定等于 36k。正式训练保留 `resume=null`，不沿用短跑权重。默认只保存权重。同模式、同标定重启时可在函数中将 `resume=null` 替换为 `"resume=/path/to/weights/step_xxxxxx.pt"` 并换输出目录，优化器、调度和步数会重新开始。

## 4. 动作评测和独立诊断

按 [8×B200 手册](../DEPLOY_8xB200.md) 第 11 节准备 LIBERO、MuJoCo 和 EGL。复用第 3.1 节的 `select_run`，每次评测明确指定任务、权重、阶段和 checkpoint。N1/N2 使用训练时的 `BOUNDS`。若 CUDA 与 EGL 编号不同，按服务器配置传入 `--egl-device-map`。

```bash
export LIBERO_ROOT=/path/to/LIBERO
eval_run() {
  select_run "$1" "$2" "$3"
  local ckpt="$RUN/checkpoints/weights/step_${4}.pt"
  local opts=("${STWAM_COMMON[@]}" model.dino_video_dit_pretrained_path=null
              "model.loss.lambda_geometry=$2" EVALUATION.num_inference_steps=10 EVALUATION.replan_steps=10)
  local pool=() setting
  if [[ "$TASK" != "$N0" ]]; then opts+=("$BOUNDS"); fi
  for setting in "${opts[@]}"; do pool+=(--extra-override "$setting"); done
  python experiments/libero/run_libero_persistent_pool.py --config "$TASK" --ckpt "$ckpt" \
    --output-dir "$RUN/eval/step_${4}_trials${5}" --num-trials "$5" --expected-num-tasks 40 \
    --gpu-ids 0,1,2,3,4,5,6,7 --workers-per-gpu 1 "${pool[@]}"
}
```

短跑初筛：四个 suite 共 40 个任务，每个任务先跑相同的 2 个初始状态（每组 80 回合）。下例比较 1,000 步，也可统一换成 `000500`。不以这些小样本结果报告正式成功率。

```bash
eval_run "$N1" 0.01 pilot 001000 2
eval_run "$N0" 0    pilot 001000 2
eval_run "$N1" 0.05 pilot 001000 2
```

正式评测：每个任务 50 个回合，每组共 2,000 回合。先设置第 3.4 节选定的 `BEST_GEO`，将示例步数换成两组实际保存的同一步数。

```bash
eval_run "$N1" "$BEST_GEO" full 002000 50
eval_run "$N0" 0           full 002000 50
```

单独导出 LIBERO-10 十个任务、每个任务一个回合的特征，限 N1/N2。输出目录必须尚不存在。使用实际训练配置和模型路径，必要时加 `--stats /path/to/dataset_stats.json`。

```bash
WEIGHT=0.01  # 改为待诊断的 N1/N2 权重
select_run "$N1" "$WEIGHT" pilot  # 正式训练改为 full
CKPT="$RUN/checkpoints/weights/step_001000.pt"  # 按实际保存步数修改
TRACE=()
for setting in "${STWAM_COMMON[@]}" "$BOUNDS" "model.loss.lambda_geometry=$WEIGHT"; do TRACE+=(--override "$setting"); done
python experiments/libero/eval_libero10_features.py --task-config "$TASK" \
  --ckpt "$CKPT" --output "$RUN/trace10/$(basename "$CKPT" .pt)" --geometry-steps 10 "${TRACE[@]}"
```

诊断在动作生成后单独从噪声采样视频和 DINO，再用几何头回归未来 latent；N2 读取动作最后一次去噪的隐藏态。用当前真值深度单帧编码补足因果解码前缀。保存 `predicted_future_depth`（**米，勿再乘 10**）、`predicted_geometry_latents`、`predicted_future_dino`、当前 RGB/深度、DINO 和动作。这里的 `--geometry-steps` 仅控制额外视觉采样，标准动作评测不会运行辅助头。按视角、时间偏移对齐真值，单独比较静止区、运动区及复制当前帧基线。正式策略指标以四个 suite 的配对成功率为准。
