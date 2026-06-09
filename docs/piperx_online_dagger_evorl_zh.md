# PiperX Online DAgger / Evo-RL 数据闭环

## 文件关系

`collect_openpi_intervention_bimanual.py`

部署工作站上的真机采集脚本。它在机器人旁边运行，负责部署当前策略、记录人类接管、保存原始 rollout/intervention 数据。这个脚本不是训练脚本。

`scripts/prepare_intervention_dataset.py`

训练服务器上的清洗脚本。它把采集到的 zarr 或 LeRobot 数据清洗成 OpenPI 可读的 LeRobot v2.1 数据集，去掉接管切换空窗、长时间停滞段和跨 bad-frame 的 action chunk。

`scripts/piperx_online_rl_round.py`

训练服务器上的 round 数据组装脚本。它在采集完成后执行，把 demo、intervention、online rollout 合成一个 round repo。它不训练 value，也不训练 policy。

`scripts/train_with_rl.py`

训练服务器上的 Evo-RL 训练脚本。它负责完整的三阶段流程：

1. `value-train`: 训练 value model。
2. `value-infer`: 对 round dataset 推理 value，回填 `piperx.value / piperx.value_target / piperx.advantage / piperx.indicator`。
3. `policy-train`: 用 Advantage-Conditioned Prompting 训练 OpenPI policy。

## 正确执行时序

1. 在部署工作站收集数据：

```bash
python scripts/collect_openpi_intervention_bimanual.py ...
```

2. 把采集结果同步到训练服务器。

3. 在训练服务器清洗并组装 round 数据：

```bash
cd /root/data/my/piperx/openpi
export HF_LEROBOT_HOME=/root/data/my/piperx/lerobot_datasets

.venv/bin/python scripts/piperx_online_rl_round.py \
  --src-roots \
    /root/data/my/piperx/lerobot_datasets/ruio248/swing_fold_towel_20260531_my_merged_v21_parts123456789_rebuilt::demo \
    /path/to/intervention_dataset.zarr::intervention \
  --source-format auto \
  --repo-id ruio248/fold_towel_online_round01 \
  --mode raw \
  --action-horizon 60 \
  --overwrite
```

`--mode raw` 表示只清洗/组装，不做物理过采样。早期 DAgger baseline 可以用：

```bash
--mode dagger --demo-repeat 1 --intervention-repeat 4 --online-success-repeat 1 --online-failure-repeat 0
```

4. 重新计算 norm stats：

```bash
.venv/bin/python scripts/compute_norm_stats.py \
  --config-name pi05_piperx_bimanual_swing_fold_towel_20260531 \
  --repo-id ruio248/fold_towel_online_round01
```

5. 训练 value model：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_swing_fold_towel_20260531 \
  --repo-id ruio248/fold_towel_online_round01 \
  --exp-name fold_towel_round01_value \
  --stage value-train \
  --training-mode full \
  --batch-size 256 \
  --num-train-steps 8000 \
  --fsdp-devices 8 \
  --num-workers 8 \
  --save-interval 1000 \
  --wandb-enabled \
  --overwrite
```

6. 用 value model 推理并回填 advantage/indicator：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_swing_fold_towel_20260531 \
  --repo-id ruio248/fold_towel_online_round01 \
  --exp-name fold_towel_round01_value_infer \
  --stage value-infer \
  --training-mode full \
  --value-checkpoint ./checkpoints/pi05_piperx_bimanual_swing_fold_towel_20260531/fold_towel_round01_value/value_model \
  --batch-size 256 \
  --fsdp-devices 8 \
  --num-workers 8
```

7. 用 ACP 训练 policy：

```bash
.venv/bin/python scripts/train_with_rl.py pi05_piperx_bimanual_swing_fold_towel_20260531 \
  --repo-id ruio248/fold_towel_online_round01 \
  --exp-name fold_towel_round01_policy_acp \
  --stage policy-train \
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

## Evo-RL 对应关系

Evo-RL 的核心是 ACP：

- value target 由 episode success/failure 和剩余步数构造，范围默认归一化到 `[-1, 0]`。
- value model 预测每帧 `V(s)`。
- 用 value target 差分得到 dense reward。
- 用 n-step return 减 value 得到 advantage。
- 按 task 内 quantile 生成 0/1 `indicator`。
- policy 训练时把 prompt 改成：
  - `任务\nAdvantage: positive`
  - `任务\nAdvantage: negative`

OpenPI 版本的 `train_with_rl.py` 按这个流程实现。最终保存的 policy checkpoint 仍然是 OpenPI checkpoint，可以继续走原部署流程。

## 数据清洗建议

默认清洗参数：

- `--drop-before-switch-frames 9`
- `--drop-after-switch-frames 15`
- `--stall-min-frames 12`
- `--min-segment-frames 75`
- `--action-horizon 60`

30 fps 下大约对应：

- 接管切换前丢 `0.3s`
- 接管切换后丢 `0.5s`
- 连续 `0.4s` 以上几乎不动视为 stall

## 注意

`piperx_online_rl_round.py` 不在机器人采集时运行。机器人采集时运行的是部署工作站里的 `collect_openpi_intervention_bimanual.py`。

`piperx_online_rl_round.py` 的输入是“已经采完并同步到训练服务器的数据”，输出是“一个训练 round 的 LeRobot repo”。
