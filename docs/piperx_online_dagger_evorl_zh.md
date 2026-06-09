# PiperX Online DAgger / Evo-RL-like 数据闭环

这份文档说明如何把人类纠偏数据接到当前 OpenPI pi0.5 训练流程里。原则是：先把 intervention 数据转成干净的 LeRobot v2.1 数据集，再选择普通 BC 微调或 RL-style 微调。

当前新增了三类文件：

- `scripts/prepare_intervention_dataset.py`: 清洗/切分 intervention 数据。
- `scripts/piperx_online_rl_round.py`: 生成 DAgger/Evo-RL-like/offline-to-online round 数据集。
- `scripts/train_with_rl.py`: 显式训练 value head，并用 advantage-weighted BC 更新 OpenPI policy。

## 1. 数据字段要求

部署工作站采集 intervention 时，尽量保留这些字段：

- `observation.state`
- `action` 或 `executed_action`
- `policy_action`
- `human_action`
- `control_source`: `0=policy`, `1=intervention`, `2=hold`, `3=reset`
- `is_intervention`
- `timestamp`
- `episode_success`: `1=success`, `0=failure`, `255=unknown`
- `collector_policy_id` / `checkpoint_id`

最重要的是同时记录 `policy_action`、`human_action`、`executed_action` 和 `control_source`。没有这些字段也能做基础 DAgger，但很难区分“策略有效动作”“人类纠偏动作”和“接管空窗停滞”。

## 2. 清洗 intervention 数据

新增脚本：

```bash
cd /root/data/my/piperx/openpi

export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets

.venv/bin/python scripts/prepare_intervention_dataset.py \
  --src-roots /path/to/intervention_dataset.zarr::intervention \
  --source-format zarr \
  --repo-id ruio248/fold_towel_online_dagger_round01_clean \
  --task "swing fold the towel" \
  --action-horizon 60 \
  --drop-before-switch-frames 9 \
  --drop-after-switch-frames 15 \
  --stall-min-frames 12 \
  --min-segment-frames 75 \
  --overwrite
```

如果输入已经是 LeRobot v2.1：

```bash
.venv/bin/python scripts/prepare_intervention_dataset.py \
  --src-roots /root/data/my/piperx/lerobot_datasets/ruio248/some_intervention_repo::intervention \
  --source-format lerobot-v21 \
  --repo-id ruio248/fold_towel_online_dagger_round01_clean \
  --action-horizon 60 \
  --overwrite
```

清洗规则：

- control source 切换前后默认丢掉 `9/15` 帧。
- 连续 `12` 帧以上几乎不动的 hold/stall 片段丢掉。
- 默认要求未来 `action_horizon=60` 范围内不跨 bad frame。
- 输出保留 `piperx.control_source`、`piperx.train_mask`、`piperx.stall_mask`、`piperx.sample_weight`、`piperx.value`、`piperx.advantage` 等 metadata。

## 3. DAgger / Evo-RL-like round

新增脚本：

```bash
.venv/bin/python scripts/piperx_online_rl_round.py \
  --src-roots \
    /root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt::demo \
    /path/to/intervention_dataset.zarr::intervention \
  --source-format auto \
  --repo-id ruio248/fold_towel_online_round01_evorl \
  --algorithm evorl \
  --config-name pi05_piperx_bimanual_fold_towel_20260527 \
  --exp-name fold_towel_online_round01_evorl_lora \
  --training-mode lora \
  --batch-size 256 \
  --num-train-steps 10000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --overwrite \
  --overwrite-train
```

脚本会做三件事：

1. 清洗并切分 demo/intervention/online 数据。
2. 按算法给每个 segment 计算 `value / advantage / indicator / sample_weight`。
3. 通过物理重复 segment 的方式实现采样权重，然后打印 norm stats 和 OpenPI 训练命令。

这个脚本本身不训练显式 value function；它是数据准备层。

## 4. 支持的算法

`dagger`

标准人类纠偏 BC。demo 权重默认 `1.0`，intervention 权重默认 `4.0`，成功 autonomous 片段默认 `0.5`。

`evorl`

Evo-RL-like 数据层。根据 episode success、human intervention fraction、policy fraction、stall/switch penalty 构造 return-to-go proxy，再计算 value baseline、advantage 和 indicator。训练仍然是 OpenPI BC/flow-matching，但数据分布更偏向高 advantage 片段。

`awr`

Advantage Weighted Regression。权重近似 `exp(advantage / temperature)`，适合把成功片段和有效纠偏片段放大。

`iql-lite`

用 expectile baseline 做保守 advantage，只放大正优势样本。它不是完整 IQL critic，而是一个不改 OpenPI 训练循环的 IQL 风格近似。

`conservative`

只强保 demo 和 human correction，失败 autonomous 数据几乎不进训练。适合早期轮次，风险最低。

## 5. 训练建议

早期两三轮建议：

```bash
--algorithm dagger
--training-mode lora
--intervention-weight 4.0
--policy-success-weight 0.5
--policy-failure-weight 0.05
```

当 success label 稳定后再切：

```bash
--algorithm evorl
--temperature 0.35
--indicator-quantile 0.6
```

不要在机械臂运动时直接修改当前在线策略权重。推荐部署端跑冻结 checkpoint，训练端异步产生 shadow checkpoint，只在 episode 边界人工确认后切换，并保留上一版用于 rollback。

## 6. 重新计算 norm stats

每次产生新的 round repo 后都重新计算：

```bash
.venv/bin/python scripts/compute_norm_stats.py \
  --config-name pi05_piperx_bimanual_fold_towel_20260527 \
  --repo-id ruio248/fold_towel_online_round01_evorl
```

然后可以用普通 BC 训练：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets
export OPENPI_DATA_HOME=/root/data/my/piperx/openpi_cache
export HF_HOME=/root/data/my/piperx/hf_cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export WANDB_MODE=offline
export WANDB_DIR=/root/data/my/piperx/wandb_offline

nohup .venv/bin/python scripts/train.py pi05_piperx_bimanual_fold_towel_20260527 \
  --exp-name fold_towel_online_round01_evorl_lora \
  --data.repo-id ruio248/fold_towel_online_round01_evorl \
  --batch-size 256 \
  --num-train-steps 10000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --save-interval 1000 \
  --keep-period 2500 \
  --log-interval 10 \
  --wandb-enabled \
  --overwrite \
  > /root/data/my/piperx/logs/fold_towel_online_round01_evorl_lora_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

## 7. 当前实现边界

`piperx_online_rl_round.py` 是 OpenPI 友好的 offline-to-online 数据闭环，不是完整 actor-critic RL。它先用 success/intervention/stall 信号做 value proxy，优点是无需改模型和 dataloader，能快速在真机上迭代。

如果要显式训练值函数，用 `scripts/train_with_rl.py`。它不改已有 `scripts/train.py`，但新增 metadata-preserving dataloader 和一个轻量 `V(s)` head：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_fold_towel_20260527 \
  --repo-id ruio248/fold_towel_online_round01_evorl \
  --exp-name fold_towel_online_round01_value \
  --stage value \
  --training-mode lora \
  --batch-size 256 \
  --num-train-steps 5000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --save-interval 1000 \
  --keep-period 2500 \
  --wandb-enabled \
  --overwrite
```

再用这个 value head 做 advantage-weighted policy update：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_fold_towel_20260527 \
  --repo-id ruio248/fold_towel_online_round01_evorl \
  --exp-name fold_towel_online_round01_policy_rl \
  --stage policy \
  --actor-weight-mode evorl \
  --advantage-source target-minus-value \
  --value-checkpoint ./checkpoints/pi05_piperx_bimanual_fold_towel_20260527/fold_towel_online_round01_value/rl_value \
  --training-mode lora \
  --batch-size 256 \
  --num-train-steps 10000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --save-interval 1000 \
  --keep-period 2500 \
  --wandb-enabled \
  --overwrite
```

也可以合并成 joint 训练：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_fold_towel_20260527 \
  --repo-id ruio248/fold_towel_online_round01_evorl \
  --exp-name fold_towel_online_round01_joint_rl \
  --stage joint \
  --actor-weight-mode evorl \
  --advantage-source dataset \
  --training-mode lora \
  --batch-size 256 \
  --num-train-steps 10000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --save-interval 1000 \
  --keep-period 2500 \
  --wandb-enabled \
  --overwrite
```

`train_with_rl.py` 当前的 value head 使用归一化后的 robot state 作为输入，因此比完整视觉 value critic 保守很多。它的好处是稳定、轻量、能直接跑；后续如果要更接近 Evo-RL，可以把 value head 改成读取 OpenPI prefix token 表征。
