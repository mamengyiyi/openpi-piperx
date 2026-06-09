# PiperX pi0.5 折毛巾训练启动文档

本文档记录如何在训练服务器上使用 PiperX 自采 LeRobot 数据微调 OpenPI pi0.5。仓库只保存代码、配置和文档，不保存数据集、模型权重、checkpoint、wandb 离线文件或日志。

## 1. 仓库与产物边界

推荐 remote 设置：

```bash
git remote -v
# origin   https://github.com/mamengyiyi/openpi-piperx.git
# upstream https://github.com/Physical-Intelligence/openpi.git
```

可以提交到 GitHub 的内容：

- OpenPI 代码改动
- PiperX policy transform
- PiperX training config
- LeRobot v3 parts 合并到 v2.1 的脚本
- 训练启动文档

不能提交到 GitHub 的内容：

- `/root/data/my/piperx/lerobot_datasets/`
- `/root/data/my/piperx/openpi_cache/`
- `/root/data/my/piperx/hf_cache/`
- `/root/data/my/piperx/openpi/checkpoints/`
- `/root/data/my/piperx/openpi/assets/`
- `/root/data/my/piperx/wandb_offline/`
- `/root/data/my/piperx/logs/`
- `.venv/`、`*.zarr/`、`*.tar.gz`、`*.safetensors`、`*.pt`、`*.npy` 等训练产物

提交前建议执行：

```bash
git status --short
find . -maxdepth 3 -type f -size +20M -not -path './.git/*' -print
```

## 2. 服务器路径约定

```bash
PIPERX_ROOT=/root/data/my/piperx
OPENPI_DIR=/root/data/my/piperx/openpi
HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets
OPENPI_DATA_HOME=/root/data/my/piperx/openpi_cache
HF_HOME=/root/data/my/piperx/hf_cache
WANDB_DIR=/root/data/my/piperx/wandb_offline
LOG_DIR=/root/data/my/piperx/logs
PI05_BASE=/root/data/my/piperx/openpi_cache/openpi-assets/checkpoints/pi05_base
```

OpenPI 会通过 `$HF_LEROBOT_HOME/<repo_id>` 读取本地 LeRobot 数据。例如：

```text
/root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt/
  meta/
  data/
  videos/
```

## 3. 当前 PiperX 训练配置

配置文件：

```text
src/openpi/training/config.py
```

PiperX 相关配置：

- `pi05_piperx_single_lf`：单臂主从，7 维 state/action
- `pi05_piperx_bimanual_lf`：双臂主从，14 维 state/action
- `pi05_piperx_bimanual_swing_fold_towel_20260531`：双臂折毛巾，14 维 state/action，`action_horizon=60`

折毛巾配置要点：

```text
model: pi0.5
action_horizon: 60
discrete_state_input: true
image keys: front, left_wrist, right_wrist
state dim: 14, padded to 32
action dim: 14, padded to 32 during training, cropped to 14 at inference
optimizer: AdamW, clip_gradient_norm=1.0, weight_decay=0.01
batch_size: 256
base checkpoint: /root/data/my/piperx/openpi_cache/openpi-assets/checkpoints/pi05_base/params
```

数据字段映射由下面两个文件完成：

```text
src/openpi/training/config.py
src/openpi/policies/piperx_policy.py
```

LeRobot 数据期望字段：

```text
observation.images.front
observation.images.left_wrist
observation.images.right_wrist
observation.state
action
prompt 或 task
```

OpenPI 模型输入字段：

```text
base_0_rgb
left_wrist_0_rgb
right_wrist_0_rgb
state
tokenized_prompt
actions
```

## 4. 数据集规模

当前 parts123456789 合并数据集：

```text
repo_id: ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt
fps: 30
total_episodes: 860
total_frames: 686,938
total_videos: 2,580
```

按 30 FPS 计算：

```text
686,938 / 30 = 22,897.93 秒 = 6 小时 21 分 38 秒
平均每条 episode 约 26.6 秒
```

## 5. 登录服务器并进入仓库

```bash
ssh -p <PORT> my@ssh-cn-huabei1.ebcloud.com
cd /root/data/my/piperx/openpi
```

不要把服务器密码、GitHub token 或私钥写进仓库文档。

## 6. 基础环境变量

每次训练前建议先执行：

```bash
cd /root/data/my/piperx/openpi

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets
export OPENPI_DATA_HOME=/root/data/my/piperx/openpi_cache
export HF_HOME=/root/data/my/piperx/hf_cache
export HUGGINGFACE_HUB_CACHE=/root/data/my/piperx/hf_cache/hub
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95

export WANDB_MODE=offline
export WANDB_DIR=/root/data/my/piperx/wandb_offline

mkdir -p /root/data/my/piperx/logs "$WANDB_DIR"
```

如需使用 HuggingFace 镜像，可追加：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 7. 检查 GPU 和基础 checkpoint

```bash
.venv/bin/python -c "import jax, torch; print(jax.devices()); print(torch.cuda.is_available())"

du -sh /root/data/my/piperx/openpi_cache/openpi-assets/checkpoints/pi05_base
ls -lah /root/data/my/piperx/openpi_cache/openpi-assets/checkpoints/pi05_base/params
```

8 卡训练时，`--batch-size` 必须能被 8 整除。常用值：64、128、256。

## 8. 检查 LeRobot 数据可读

将 `repo_id` 改成实际训练数据：

```bash
cd /root/data/my/piperx/openpi
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets

.venv/bin/python - <<'PYCODE'
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

repo_id = "ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt"
ds = LeRobotDataset(repo_id, video_backend="pyav")
print("frames:", len(ds))
print("fps:", ds.meta.fps)
print("features:", ds.features)
item = ds[0]
print("sample keys:", sorted(item.keys()))
print("state shape:", item["observation.state"].shape)
print("action shape:", item["action"].shape)
PYCODE
```

如果报 `meta/info.json` 不存在，通常是数据没有放在：

```text
$HF_LEROBOT_HOME/<repo_id>/meta/info.json
```

## 9. 合并 LeRobot v3 parts 到 v2.1

如果有多个 LeRobot v3 part，需要先合并成 OpenPI 当前可读的 v2.1 episode layout。脚本：

```text
scripts/merge_lerobot_v3_parts_to_v21.py
```

示例：

```bash
cd /root/data/my/piperx/openpi
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets

.venv/bin/python scripts/merge_lerobot_v3_parts_to_v21.py   --src-roots     /root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_part1     /root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_part2     /root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_part3   --repo-id ruio248/swing_fold_towel_20260531_my_merged_v21_parts123_rebuilt   --video-workers 8   --overwrite
```

说明：

- 脚本会先写临时目录，通过抽样读取验证后再发布到目标路径。
- 视频使用 ffmpeg stream copy，避免 CPU 上重新 AV1 编码过慢。
- 输出默认在 `$HF_LEROBOT_HOME/<repo_id>`。

## 10. 计算 normalization statistics

OpenPI 训练前必须为当前数据集计算 norm stats。输出会写到：

```text
assets/<config_name>/<repo_id>/norm_stats.json
```

parts123456789 示例：

```bash
cd /root/data/my/piperx/openpi

export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets
export OPENPI_DATA_HOME=/root/data/my/piperx/openpi_cache
export HF_HOME=/root/data/my/piperx/hf_cache
export HUGGINGFACE_HUB_CACHE=/root/data/my/piperx/hf_cache/hub
export XLA_PYTHON_CLIENT_PREALLOCATE=false

.venv/bin/python scripts/compute_norm_stats.py   --config-name pi05_piperx_bimanual_swing_fold_towel_20260531   --repo-id ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt
```

如果只想快速 smoke test，可加 `--max-frames`，但正式训练必须用全量数据重新计算：

```bash
.venv/bin/python scripts/compute_norm_stats.py   --config-name pi05_piperx_bimanual_swing_fold_towel_20260531   --repo-id ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt   --max-frames 20000
```

训练时报下面错误时，说明 norm stats 路径或 repo_id 不一致：

```text
Normalization stats not found
```

## 11. 启动 8 卡训练

parts123456789 从 pi05_base 从头微调 50k steps：

```bash
cd /root/data/my/piperx/openpi

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets
export OPENPI_DATA_HOME=/root/data/my/piperx/openpi_cache
export HF_HOME=/root/data/my/piperx/hf_cache
export HUGGINGFACE_HUB_CACHE=/root/data/my/piperx/hf_cache/hub
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_MODE=offline
export WANDB_DIR=/root/data/my/piperx/wandb_offline
mkdir -p /root/data/my/piperx/logs "$WANDB_DIR"

EXP_NAME=swing_fold_towel_parts123456789_h60_bs256_workers8_50k_scratch_001
LOG=/root/data/my/piperx/logs/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log

nohup .venv/bin/python scripts/train.py pi05_piperx_bimanual_swing_fold_towel_20260531   --exp-name "$EXP_NAME"   --overwrite   --data.repo-id ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt   --batch-size 256   --num-train-steps 50000   --fsdp-devices 8   --num-workers 8   --save-interval 2500   --keep-period 2500   --log-interval 10   --wandb-enabled   > "$LOG" 2>&1 &

echo "pid=$!"
echo "log=$LOG"
```

注意：不要在 `--wandb-enabled \` 后面插入空行；反斜杠下一行应直接接重定向或继续参数。

## 12. 查看训练状态

查看进程：

```bash
pgrep -af 'scripts/train.py|train.py'
```

查看 GPU：

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
```

查看日志：

```bash
tail -f /root/data/my/piperx/logs/<log-file>.log
```

错误扫描：

```bash
grep -niE 'error|traceback|exception|nan|out of memory|oom|failed' /root/data/my/piperx/logs/<log-file>.log | tail -50
```

正常启动后，日志中应看到类似信息：

```text
Loaded norm stats from .../assets/pi05_piperx_bimanual_swing_fold_towel_20260531/<repo_id>
Initialized data loader:
[0].images['base_0_rgb']: (256, 224, 224, 3)@float32
[0].images['left_wrist_0_rgb']: (256, 224, 224, 3)@float32
[0].images['right_wrist_0_rgb']: (256, 224, 224, 3)@float32
[0].state: (256, 32)@float32
[1]: (256, 60, 32)@float32
Step 100: grad_norm=..., loss=..., param_norm=...
```

## 13. Checkpoint 和 wandb 位置

checkpoint：

```text
/root/data/my/piperx/openpi/checkpoints/pi05_piperx_bimanual_swing_fold_towel_20260531/<exp_name>/
```

wandb offline：

```text
/root/data/my/piperx/wandb_offline/wandb/offline-run-*/
```

如需之后同步到云端，在有网络和账号登录的环境中执行：

```bash
wandb sync /root/data/my/piperx/wandb_offline/wandb/offline-run-*
```

## 14. 中断后续训

续训使用相同 `EXP_NAME`，加 `--resume`，不要加 `--overwrite`：

```bash
cd /root/data/my/piperx/openpi

EXP_NAME=swing_fold_towel_parts123456789_h60_bs256_workers8_50k_scratch_001
LOG=/root/data/my/piperx/logs/${EXP_NAME}_resume_$(date +%Y%m%d_%H%M%S).log

nohup .venv/bin/python scripts/train.py pi05_piperx_bimanual_swing_fold_towel_20260531   --exp-name "$EXP_NAME"   --resume   --data.repo-id ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt   --batch-size 256   --num-train-steps 50000   --fsdp-devices 8   --num-workers 8   --save-interval 2500   --keep-period 2500   --log-interval 10   --wandb-enabled   > "$LOG" 2>&1 &
```

## 15. 部署前 policy server 检查

训练结束后可以启动 OpenPI policy server：

```bash
cd /root/data/my/piperx/openpi

.venv/bin/python scripts/serve_policy.py policy:checkpoint   --policy.config=pi05_piperx_bimanual_swing_fold_towel_20260531   --policy.dir=checkpoints/pi05_piperx_bimanual_swing_fold_towel_20260531/<exp_name>/<step>   --port=8000   --default-prompt="fold the towel"
```

机器人端部署时，需要保证实时输入与训练字段一致：

```text
front -> observation.images.front -> base_0_rgb
left_wrist -> observation.images.left_wrist -> left_wrist_0_rgb
right_wrist -> observation.images.right_wrist -> right_wrist_0_rgb
left_joint_pos + right_joint_pos -> observation.state, 14 dims
policy output -> actions, horizon x 14
```

PiperX-ToolKit 中的 `OpenPIRemotePolicy` 会通过 websocket 请求 policy server，并把 action chunk 拆成单步动作执行。

## 16. 常见问题

### 16.1 `Normalization stats not found`

原因：没有跑 norm stats，或者 `--data.repo-id` 与 `assets/<config>/<repo_id>/norm_stats.json` 不一致。

处理：重新执行第 10 节命令。

### 16.2 视频读取 timestamp tolerance 报错

当前 `src/openpi/training/data_loader.py` 已 patch LeRobot 的 torchvision 视频解码函数，用于处理视频 stream 有非零 start time 的情况。启动时使用 `video_backend="pyav"`。

如果仍然报错，优先检查对应 episode 的 mp4 是否损坏，或合并脚本是否正确 reset timestamp。

### 16.3 GPU OOM

处理顺序：

1. 降低 `--batch-size`，例如 256 -> 128。
2. 确认 `--fsdp-devices 8` 已开启。
3. 降低 `XLA_PYTHON_CLIENT_MEM_FRACTION`，例如 0.95 -> 0.9。
4. 确认没有其他训练进程占 GPU。

### 16.4 训练很慢

优先检查 `--num-workers`。当前 parts123456789 训练中，`--num-workers 8` 比默认 worker 明显更快。

### 16.5 wandb 没有同步到网页

当前默认：

```bash
export WANDB_MODE=offline
```

这是正常的。训练结束后用 `wandb sync` 同步。

## 17. GitHub 提交前检查

```bash
cd /root/data/my/piperx/openpi

git status --short
find . -maxdepth 3 -type f -size +20M -not -path './.git/*' -print

git diff --cached --stat
```

只应提交代码和文档，不应出现：

```text
assets/
checkpoints/
logs/
wandb_offline/
openpi_cache/
hf_cache/
lerobot_datasets/
*.zarr/
*.tar.gz
*.safetensors
*.pt
*.npy
```

推荐提交文件：

```text
.gitignore
docs/piperx_pi05_training_startup_zh.md
scripts/compute_norm_stats.py
scripts/train.py
scripts/merge_lerobot_v3_parts_to_v21.py
src/openpi/policies/piperx_policy.py
src/openpi/training/config.py
src/openpi/training/data_loader.py
```

不推荐提交当前服务器上的 `uv.lock` 镜像源改动，除非明确希望仓库绑定华为云 PyPI mirror。
