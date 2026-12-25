# ST-WAM-GEO LIBERO 真值几何训练指南

本文定义下一版的主方法与两项消融，供 8×B200 服务器上的合作者执行。模型保留 ST-WAM 的 RGB/VAE、DINO 和动作分支，以及 Qwen/CAIR 的 DINO 历史路径。geometry 使用 LIBERO/MuJoCo 仿真器输出的米制真值深度。推理只迭代去噪动作，geometry expert 只编码当前深度和 CAIR 读取的历史深度，不生成未来几何。

**真值深度帧库、打包后的 geometry cache 和 DINO cache 都只在训练服务器准备和存储。**不要将这些数据下载到开发电脑、Git 工作区或仓库，也不要提交到 GitHub。执行前完成仓库根目录的 `DEPLOY_8xB200.md` 环境和基础数据/模型准备。所有路径以下均指服务器上的 `$STWAM_ROOT/dataset`。

## 实验定义

| 配置 | 几何未来监督 | 当前深度进入动作 | 历史深度进入 CAIR | 作用 |
|---|---:|---:|---:|---|
| `libero_geometry_mot` | 是 | 是 | 是 | C，论文 Ours |
| `libero_geometry_mot_ablation_a` | 是 | 否 | 否 | A，只测未来几何辅助监督 |
| `libero_geometry_mot_ablation_b` | 是 | 是 | 否 | B，测当前几何对动作的贡献 |

A/B/C 都保留相同的 ST-WAM DINO cache 和 DINO 历史 CAIR。A 仍使用原有 Qwen+历史 DINO adapter，只关闭几何到动作的路径。三组需使用同一数据拆分、初始化、global batch、训练步数与随机种子。每组独立初始化训练一次，另外固定至少 3 个 seed 做论文统计时更稳妥。

## 服务器数据布局

```text
$STWAM_ROOT/dataset/
  libero_mujoco3.3.2/
    libero_spatial_no_noops_lerobot/
    libero_object_no_noops_lerobot/
    libero_goal_no_noops_lerobot/
    libero_10_no_noops_lerobot/
  dino_latents_cache/libero_dino_cache/    # ModelScope 下载，只在服务器
  geometry_frames/libero/depth_frames.npy # 仿真器真值，米制，[N,56,112]
  geometry_frames/libero/depth_valid.npy  # 可选 bool，[N,56,112]
  geometry_cache/libero/train/             # 每 sample 一个未来窗口
```

不要更改 `configs/data/libero_2cam.yaml` 中四个数据集的拼接顺序、`global_sample_stride=1`、episode 选择或分辨率。当前 DINO 和 geometry frame bank 使用全局样本索引。路径、索引或任一预处理变化后，需重新校验或生成对应缓存。

## 1. 取得 ST-WAM DINO cache

建议先评估并复用发布在 ModelScope 的 LIBERO cache。其公开 `metadata.json` 标记 `cache_mode=frame_mmap`、`total_frames=277713`、`latent_shape=[384,14,28]`、`data_video_size=[224,448]`、双相机水平拼接，payload 为 83,607,164,928 bytes，约 83.61 GB / 77.9 GiB。形状和当前代码的读取格式匹配，避免重新计算 DINO 特征。

来源为 [ST-WAM ModelScope LIBERO DINO cache](https://modelscope.cn/models/THU4Spiderman/Semantic_Temporal_World_Action_Model/tree/master/libero_dino_cache)。在 8×B200 服务器下载到数据盘：

```bash
cd "$STWAM_REPO"
source deployment/env.sh
python -m pip install modelscope
mkdir -p "$STWAM_ROOT/dataset/dino_latents_cache"
python - <<'PY'
import os
from modelscope import snapshot_download

repo = "THU4Spiderman/Semantic_Temporal_World_Action_Model"
target = os.path.join(os.environ["STWAM_ROOT"], "dataset/dino_latents_cache")
snapshot_download(
    repo,
    allow_patterns=["libero_dino_cache/**"],
    local_dir=target,
)
PY
```

下载目标保留模型仓库内的 `libero_dino_cache/` 路径。训练配置指向这个子目录，其中直接包含 `metadata.json` 及 metadata 中的 `mmap_file`，无需复制 payload。下载后核对：

```bash
find "$STWAM_ROOT/dataset/dino_latents_cache/libero_dino_cache" -name metadata.json -print
du -h "$STWAM_ROOT/dataset/dino_latents_cache/libero_dino_cache"
```

在 `metadata.json` 所在目录执行：

```bash
python - <<'PY'
import json
import os
from pathlib import Path
p = Path(os.environ["STWAM_ROOT"]) / "dataset/dino_latents_cache/libero_dino_cache/metadata.json"
m = json.loads(p.read_text())
print({k: m.get(k) for k in (
    "cache_mode", "total_frames", "total_samples", "latent_shape",
    "data_video_size", "concat_multi_camera", "mmap_file", "save_dtype"
)})
PY
```

需确认 `total_frames == len(当前四套 LeRobot 数据合并后的 dataset)`，且 cache 生成时的 suite 顺序、no-noops 版本、帧顺序、相机拼接和图像预处理都一致。发布的 metadata 没有数据集内容指纹或逐 episode 索引证明，因此仅仅总帧数相等还不能证明逐帧对应。应抽查多个 suite、episode 和 frame，在线计算 DINO-S 并与 cache 做数值比较。若数据版本/顺序无法证明一致，重新在服务器对当前数据生成 cache，不能静默使用错位特征。

训练启动参数覆盖 cache 目录：

```bash
"data.train.dino_latent_cache_dir=$STWAM_ROOT/dataset/dino_latents_cache/libero_dino_cache"
```

## 2. 准备仿真器真值深度

标签是 LIBERO 的 MuJoCo renderer 输出的 metric depth，单位米。不要用 DINO、单目深度网络、relative/inverse depth 或逐帧归一化来代替。`scripts/prepare_geometry_cache.py` 只负责打包已有的逐帧深度，不负责生成真值。

### 2.1 先确认无损的 episode/frame 对应关系

逐帧深度必须与 `libero_2cam.yaml` 合并后的 LeRobot global sample index 一一对齐。渲染输入应来自对应 LIBERO demonstration 的完整 simulator state，并使用相同 BDDL task、相机名和 MuJoCo 版本。需要一份转换 sidecar，将每个 LeRobot `dataset_idx` 映射到：

```text
dataset_idx -> suite -> task/demo id -> source simulator-state frame index
```

优先在生成 no-noops LeRobot 数据时同步保存这个 sidecar。若现有 no-noops 数据没有原始 state-frame 索引，不能仅凭 episode 名称或总帧数猜测映射。应从源 demonstration 重新转换一次并记录保留的源帧索引，或证明现有转换确实逐帧保留了原始序列。跳过 no-op 帧会改变时间索引，直接将原始 HDF5 深度按序裁到相同长度会导致错标。

### 2.2 从 MuJoCo state 渲染并保存

在服务器的 LIBERO/MuJoCo 环境中，对 sidecar 中每一行恢复对应的完整 simulator state，执行 `sim.forward()`，并从同一个 observation 读取 `agentview` 和 `robot0_eye_in_hand` 的 RGB/depth。渲染时启用 `camera_depths=True`。转换 robosuite 的 `[0,1]` depth buffer 为米制距离，使用该环境 `sim.model` 的 clipping planes：

```python
extent = sim.model.stat.extent
near = sim.model.vis.map.znear * extent
far = sim.model.vis.map.zfar * extent
depth_m = near / (1 - depth_buffer * (1 - near / far))
```

每路相机的 RGB 与 depth 必须取自同一 state。按训练/评测预处理将两路图像均旋转 180°，每个 depth map 用 nearest-neighbor resize 到 `[56,56]`，按 `agentview` 在左、`robot0_eye_in_hand` 在右拼接成 `[56,112]`。将所有帧按数据配置中的 Spatial → Object → Goal → LIBERO-10 及各 LeRobot episode/frame 顺序写入 float32 `depth_frames.npy`，保留米单位；无效像素另写同 shape 的 bool `depth_valid.npy`。可用 `numpy.lib.format.open_memmap` 逐帧写入，避免将整个 bank 装入内存。

当前配置按 277,713 帧估算，float32 depth bank 占 **6.97 GB**，bool validity bank 占 **1.74 GB**。这两个文件都只写到服务器的 `$STWAM_ROOT/dataset/geometry_frames/libero/`，不传回本地仓库。

渲染完成后应在服务器抽查四个 suite 的 episode，输出 RGB/depth 并排图；确认旋转方向、相机顺序、水平拼接接缝、视频帧对齐、深度单位/分位数和无效像素比例。随机选取若干 state，直接与对应原始仿真 observation 的图像对齐。检查 `depth_frames.npy.shape == [len(dataset),56,112]`。

### 2.3 打包当前与未来深度

当前帧及未来监督帧使用同一逐帧 bank。窗口采样与 RGB 一样为 `[0,4,8,12,16,20,24,28,32]`，即 9 帧。episode 末尾遵循 dataloader 的 episode 内边界截断。运行：

```bash
python scripts/prepare_geometry_cache.py \
  --task libero_geometry_mot \
  --frame-depths "$STWAM_ROOT/dataset/geometry_frames/libero/depth_frames.npy" \
  --frame-valid "$STWAM_ROOT/dataset/geometry_frames/libero/depth_valid.npy" \
  --output "$STWAM_ROOT/dataset/geometry_cache/libero/train"

python scripts/prepare_geometry_cache.py \
  --task libero_geometry_mot --check-only \
  --output "$STWAM_ROOT/dataset/geometry_cache/libero/train"
```

若没有 validity bank，省略 `--frame-valid`。缓存 target 中的米制 depth 按训练配置转换为 `clip(depth_m,0,10)/10`。geometry frame bank 在 C 训练中同时用于抽取 CAIR 的历史深度，历史偏移为 `[-24,-16,-8,-1]`，并限制在 episode 内。A/B 不读取历史 geometry bank，但仍使用相同未来深度窗口监督。

## 3. 训练前验收

从服务器仓库根目录运行。`$STWAM_REPO/data` 应指向 `$STWAM_ROOT/dataset`：

```bash
cd "$STWAM_REPO"
source deployment/env.sh
python - <<'PY'
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pathlib import Path

with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.3"):
    cfg = compose(config_name="train", overrides=["task=libero_geometry_mot"])
dataset = RobotVideoDataset(**OmegaConf.to_container(cfg.data.train, resolve=True))
print("merged LeRobot frames:", len(dataset.lerobot_dataset))
PY
```

验收 DINO `metadata.json` 的帧数、分辨率和缓存根目录；验收 geometry frame bank 的总行数和 shape；执行 `prepare_geometry_cache.py --check-only`。取首、中、末样本并检查至少两个不同 episode 的数据：

```python
sample = dataset[idx]
assert sample["dino_latents"].shape == (384, 9, 14, 28)
assert sample["geometry"].shape == (1, 9, 56, 112)
assert sample["history_geometry"].shape == (1, 4, 56, 112)  # C only
```

A/B 不应要求 `history_geometry`；C 必须提供四帧。执行配置解析和测试：

```bash
python -m pytest -q tests/test_geometry_auxiliary.py tests/test_geometry_mot.py
```

## 4. A/B/C 配置与启动

数据路径通过 `data -> $STWAM_ROOT/dataset` 使用。DINO cache 路径也应覆盖为服务器的 ModelScope cache。保持原训练方案的 global batch：八卡、每卡 batch 乘梯度累积仍为 16，即 global batch 128。先按 `configs/TRAIN_LIBERO_8xB200.md` 对目标模型做 OOM/吞吐短跑，再选择相同的 microbatch 和累积步数用于 A/B/C。

```bash
cd "$STWAM_REPO"
source deployment/env.sh
export WAIT_FOR_GPUS=0

TASK=libero_geometry_mot              # C / Ours
# TASK=libero_geometry_mot_ablation_a # A
# TASK=libero_geometry_mot_ablation_b # B
RUN="${TASK}_seed42"

bash scripts/train_zero1.sh 8 \
  "task=$TASK" "${STWAM_COMMON[@]}" \
  "data.train.dino_latent_cache_dir=$STWAM_ROOT/dataset/dino_latents_cache/libero_dino_cache" \
  "output_dir=$STWAM_ROOT/runs/$RUN" \
  batch_size=4 gradient_accumulation_steps=4 \
  num_workers=6 prefetch_factor=4 persistent_workers=true pin_memory=true \
  num_epochs=10 max_steps=null learning_rate=1e-4 \
  log_every=10 save_every=3000 eval_every=0 \
  mixed_precision=bf16 model.mot_checkpoint_mixed_attn=true \
  save_accelerate_state=false resume=null wandb.enabled=false \
  2>&1 | tee "$STWAM_ROOT/logs/$RUN.log"
```

`batch_size=4` 是命令示例，必须以 B200 实测峰值显存和吞吐为准，并在所有 A/B/C 实验中保持一致。每次运行只改 `TASK`、`RUN` 和 seed。启动后检查展开配置中的 `geometry_config.action_conditioning`、`geometry_config.history_conditioning` 与 `semantic_history_config.geometry_history_enabled`：A 为 false/false/false，B 为 true/false/false，C 为 true/true/true。所有组都应有非零 `loss_geometry_raw`，C 的历史 geometry adapter 参数应在优化器中且获得梯度。

## 5. 评测约定

评测时使用 LIBERO/MuJoCo 当前真实 metric depth 输入 B/C；C 额外传入与 DINO 相同 offsets 的历史深度。A 只使用 RGB、DINO、proprio 和文本。所有组在 policy inference 中只去噪动作，不运行 geometry future sampler，也不把未来深度标签交给模型。统计 LIBERO Spatial、Object、Goal、Long 的成功率，并报告逐 task 和多 seed 均值/方差。

## 缓存与数据管理

- DINO cache 约 83.61 GB，真值 depth bank 约 6.97 GB，validity bank 约 1.74 GB，geometry window cache 估算约 62.71 GB，全部保存在 8×B200 服务器数据盘。
- DINO cache 使用远端 ModelScope 发布件时，在实验记录中保存其 metadata、版本/commit 信息、数据集统计、SHA256、匹配性抽查结果。
- 记录深度渲染用的 LIBERO/MuJoCo 版本、源 demonstration ID、state-frame 映射 manifest、相机/clip planes、生成脚本 revision、深度有效率和 cache 校验结果。
- Git 只提交配置、代码和本文档。不要提交 DINO payload、深度帧 bank、geometry windows 或模型 checkpoint。
