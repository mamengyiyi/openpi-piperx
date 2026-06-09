#!/usr/bin/env python3
"""OpenPI implementation of the Evo-RL value/inference/ACP policy loop.

This script is intentionally separate from ``scripts/train.py``. It implements
the Evo-RL stages for OpenPI/PiperX:

1. ``value-train``: train a value model from episode success/failure targets.
2. ``value-infer``: write per-frame value, value_target, advantage, and
   integer ACP indicator columns back into the LeRobot dataset.
3. ``policy-train``: train OpenPI with Advantage-Conditioned Prompting (ACP):
   ``<task>\\nAdvantage: positive`` or ``<task>\\nAdvantage: negative``.

The value model uses the frozen OpenPI prefix encoder as the visual-language
backbone and trains a categorical value head over the same normalized value
range used by Evo-RL/Pistar06, [-1, 0] by default.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import os
import platform
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import tqdm
import tqdm_loggable.auto as tqdm_loggable
import wandb

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import openpi.transforms as _transforms
import train as base_train


DEFAULT_LEROBOT_HOME = Path("/root/data/my/piperx/lerobot_datasets")
ACP_POSITIVE_TAG = "Advantage: positive"
ACP_NEGATIVE_TAG = "Advantage: negative"

Stage = Literal["value-train", "value-infer", "policy-train"]
TrainingMode = Literal["full", "lora", "action-expert-lora"]


@dataclasses.dataclass(frozen=True)
class EpisodeTargetInfo:
    episode_index: int
    task_index: int
    length: int
    success: bool


@dataclasses.dataclass(frozen=True)
class ValueConfig:
    stage: Stage
    num_bins: int = 101
    bin_min: float = -1.0
    bin_max: float = 0.0
    c_fail_coef: float = 1.0
    default_success: Literal["success", "failure"] = "failure"
    n_step: int = 50
    positive_ratio: float = 0.3
    force_intervention_positive: bool = True
    value_lr: float = 1e-4
    value_weight_decay: float = 1e-4
    value_hidden_dims: tuple[int, ...] = (512, 512)
    value_grad_clip_norm: float = 1.0
    value_loss_weight_field: str = "piperx.sample_weight"
    value_field: str = "piperx.value"
    value_target_field: str = "piperx.value_target"
    advantage_field: str = "piperx.advantage"
    indicator_field: str = "piperx.indicator"
    intervention_field: str = "piperx.control_source"
    acp_enabled: bool = True
    acp_dropout_prob: float = 0.0
    policy_sample_weight_field: str | None = None


@dataclasses.dataclass
class AnnotationCache:
    root: Path
    max_index: int
    value_targets: np.ndarray
    values: np.ndarray
    advantages: np.ndarray
    indicators: np.ndarray
    sample_weights: np.ndarray
    episode_success: np.ndarray
    control_source: np.ndarray


def _parse_hidden_dims(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def _repo_root(repo_id: str) -> Path:
    path = Path(repo_id).expanduser()
    if path.exists():
        return path.resolve()
    return (Path(os.environ.get("HF_LEROBOT_HOME", DEFAULT_LEROBOT_HOME)) / repo_id).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_episodes(root: Path) -> list[dict[str, Any]]:
    path = root / "meta" / "episodes.jsonl"
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    parquet_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if parquet_files:
        return pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True).to_dict("records")
    raise FileNotFoundError(f"Missing episodes metadata under {root / 'meta'}")


def _read_episode_df(root: Path, info: dict[str, Any], episode_index: int) -> tuple[Path, pd.DataFrame]:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    path = root / template.format(episode_chunk=chunk, episode_index=episode_index)
    if not path.is_file():
        matches = sorted((root / "data").rglob(f"episode_{episode_index:06d}.parquet"))
        if not matches:
            raise FileNotFoundError(path)
        path = matches[0]
    return path, pd.read_parquet(path)


def _success_to_bool(value: Any, default_success: str) -> bool:
    if value is None:
        return default_success == "success"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"success", "succeeded", "true", "1"}:
            return True
        if lowered in {"failure", "failed", "false", "0"}:
            return False
        return default_success == "success"
    try:
        ivalue = int(value)
    except Exception:
        return default_success == "success"
    if ivalue == 1:
        return True
    if ivalue == 0:
        return False
    return default_success == "success"


def _episode_success(row: dict[str, Any], df: pd.DataFrame, default_success: str) -> bool:
    for key in ("episode_success", "success", "piperx.episode_success"):
        if key in row:
            return _success_to_bool(row[key], default_success)
    for key in ("piperx.episode_success", "episode_success", "success"):
        if key in df.columns and len(df):
            return _success_to_bool(df[key].iloc[-1], default_success)
    return default_success == "success"


def _frame_scalar(df: pd.DataFrame, key: str, default: float, dtype: Any) -> np.ndarray:
    if key in df.columns:
        values = np.asarray(df[key].to_numpy(), dtype=dtype)
        if values.ndim > 1:
            values = values.reshape(values.shape[0], -1)[:, 0]
        return values
    return np.full(len(df), default, dtype=dtype)


def compute_normalized_value_targets(
    episode_indices: np.ndarray,
    frame_indices: np.ndarray,
    episode_info: dict[int, EpisodeTargetInfo],
    task_max_lengths: dict[int, int],
    c_fail_coef: float,
    *,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    targets = np.zeros(episode_indices.shape[0], dtype=np.float32)
    for i in range(episode_indices.shape[0]):
        ep_idx = int(episode_indices[i])
        ep = episode_info[ep_idx]
        task_max = int(task_max_lengths[ep.task_index])
        c_fail = float(task_max) * float(c_fail_coef)
        remaining_steps = ep.length - int(frame_indices[i]) - 1
        g = -float(remaining_steps)
        if not ep.success:
            g -= c_fail
        targets[i] = np.clip(g / (float(task_max) + c_fail), clip_min, clip_max)
    return targets


def compute_dense_rewards_from_targets(
    targets: np.ndarray,
    episode_indices: np.ndarray,
    frame_indices: np.ndarray,
) -> np.ndarray:
    rewards = np.zeros_like(targets, dtype=np.float32)
    n = int(targets.shape[0])
    for i in range(n):
        same_next = (
            i + 1 < n
            and episode_indices[i + 1] == episode_indices[i]
            and frame_indices[i + 1] == frame_indices[i] + 1
        )
        rewards[i] = float(targets[i] - targets[i + 1]) if same_next else float(targets[i])
    return rewards


def compute_n_step_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    episode_indices: np.ndarray,
    frame_indices: np.ndarray,
    n_step: int,
) -> np.ndarray:
    advantages = np.zeros_like(rewards, dtype=np.float32)
    n = int(rewards.shape[0])
    for i in range(n):
        ep_i = episode_indices[i]
        start_frame = frame_indices[i]
        discounted_sum = 0.0
        j = i
        steps = 0
        while steps < n_step and j < n:
            if episode_indices[j] != ep_i or frame_indices[j] != start_frame + steps:
                break
            discounted_sum += float(rewards[j])
            steps += 1
            j += 1
        bootstrap = 0.0
        if steps == n_step and j < n and episode_indices[j] == ep_i and frame_indices[j] == start_frame + n_step:
            bootstrap = float(values[j])
        advantages[i] = float(discounted_sum + bootstrap - values[i])
    return advantages


def compute_task_thresholds(task_indices: np.ndarray, advantages: np.ndarray, positive_ratio: float) -> dict[int, float]:
    thresholds: dict[int, float] = {}
    quantile = 1.0 - float(positive_ratio)
    for task_idx in np.unique(task_indices):
        task_adv = advantages[task_indices == task_idx]
        thresholds[int(task_idx)] = float(np.quantile(task_adv, quantile)) if task_adv.size else float("inf")
    return thresholds


def binarize_advantages(
    task_indices: np.ndarray,
    advantages: np.ndarray,
    thresholds: dict[int, float],
    interventions: np.ndarray,
    force_intervention_positive: bool,
) -> np.ndarray:
    indicators = np.zeros_like(advantages, dtype=np.int64)
    for i, advantage in enumerate(advantages):
        indicators[i] = 1 if float(advantage) >= thresholds[int(task_indices[i])] else 0
    if force_intervention_positive:
        indicators[np.asarray(interventions).astype(np.float32) > 0.5] = 1
    return indicators


def build_annotation_cache(repo_id: str, value_config: ValueConfig) -> AnnotationCache:
    root = _repo_root(repo_id)
    info = _read_json(root / "meta" / "info.json")
    episodes = _read_episodes(root)

    dfs: list[pd.DataFrame] = []
    episode_info: dict[int, EpisodeTargetInfo] = {}
    task_max_lengths: dict[int, int] = {}
    for row in episodes:
        ep_idx = int(row["episode_index"])
        _, df = _read_episode_df(root, info, ep_idx)
        if "task_index" in df.columns and len(df):
            task_index = int(np.asarray(df["task_index"].iloc[0]).reshape(-1)[0])
        else:
            task_index = int(row.get("task_index", 0))
        length = int(row.get("length", len(df)))
        success = _episode_success(row, df, value_config.default_success)
        episode_info[ep_idx] = EpisodeTargetInfo(ep_idx, task_index, length, success)
        task_max_lengths[task_index] = max(task_max_lengths.get(task_index, 0), length)
        dfs.append(df)

    frames = pd.concat(dfs, ignore_index=True).sort_values(["episode_index", "frame_index"])
    absolute_indices = np.asarray(frames["index"], dtype=np.int64)
    max_index = int(np.max(absolute_indices))
    episode_indices = np.asarray(frames["episode_index"], dtype=np.int64)
    frame_indices = np.asarray(frames["frame_index"], dtype=np.int64)

    targets = compute_normalized_value_targets(
        episode_indices,
        frame_indices,
        episode_info,
        task_max_lengths,
        value_config.c_fail_coef,
        clip_min=value_config.bin_min,
        clip_max=value_config.bin_max,
    )

    cache = AnnotationCache(
        root=root,
        max_index=max_index,
        value_targets=np.zeros(max_index + 1, dtype=np.float32),
        values=np.zeros(max_index + 1, dtype=np.float32),
        advantages=np.zeros(max_index + 1, dtype=np.float32),
        indicators=np.ones(max_index + 1, dtype=np.int64),
        sample_weights=np.ones(max_index + 1, dtype=np.float32),
        episode_success=np.full(max_index + 1, 255, dtype=np.float32),
        control_source=np.zeros(max_index + 1, dtype=np.float32),
    )
    cache.value_targets[absolute_indices] = targets
    cache.values[absolute_indices] = _frame_scalar(frames, value_config.value_field, 0.0, np.float32)
    cache.advantages[absolute_indices] = _frame_scalar(frames, value_config.advantage_field, 0.0, np.float32)
    cache.indicators[absolute_indices] = _frame_scalar(frames, value_config.indicator_field, 1, np.int64)
    cache.sample_weights[absolute_indices] = _frame_scalar(frames, value_config.value_loss_weight_field, 1.0, np.float32)
    cache.episode_success[absolute_indices] = _frame_scalar(frames, "piperx.episode_success", 255.0, np.float32)
    cache.control_source[absolute_indices] = _frame_scalar(frames, value_config.intervention_field, 0.0, np.float32)
    return cache


def _build_acp_task(task: str | np.ndarray | bytes, indicator: int) -> np.ndarray:
    if isinstance(task, np.ndarray):
        task = str(task.item()) if task.shape == () else str(task.tolist())
    if isinstance(task, bytes):
        task = task.decode("utf-8")
    base = str(task)
    tag = ACP_POSITIVE_TAG if int(indicator) == 1 else ACP_NEGATIVE_TAG
    return np.asarray(f"{base}\n{tag}")


class RLDataset(_data_loader.Dataset):
    def __init__(
        self,
        data_config: _config.DataConfig,
        action_horizon: int,
        model_config: _model.BaseModelConfig,
        value_config: ValueConfig,
        *,
        acp_prompt: bool,
        skip_norm_stats: bool = False,
    ):
        self._raw_dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
        self._cache = build_annotation_cache(data_config.repo_id, value_config)
        self._value_config = value_config
        self._acp_prompt = acp_prompt
        self._rng = random.Random(0)
        norm_stats = {}
        if data_config.repo_id != "fake" and not skip_norm_stats:
            if data_config.norm_stats is None:
                raise ValueError("Normalization stats not found. Run scripts/compute_norm_stats.py first.")
            norm_stats = data_config.norm_stats
        self._transform = _transforms.compose(
            [
                *data_config.repack_transforms.inputs,
                *data_config.data_transforms.inputs,
                _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ]
        )

    def __len__(self) -> int:
        return len(self._raw_dataset)

    def _index_of(self, raw: dict[str, Any], fallback: int) -> int:
        if "index" not in raw:
            return fallback
        return int(np.asarray(raw["index"]).reshape(-1)[0])

    def __getitem__(self, index) -> dict[str, Any]:
        raw = dict(self._raw_dataset[index])
        abs_index = self._index_of(raw, int(index))
        indicator = int(self._cache.indicators[abs_index]) if abs_index <= self._cache.max_index else 1
        if self._acp_prompt and self._value_config.acp_enabled:
            if self._value_config.acp_dropout_prob <= 0 or self._rng.random() >= self._value_config.acp_dropout_prob:
                if "prompt" in raw:
                    raw["prompt"] = _build_acp_task(raw["prompt"], indicator)
                elif "task" in raw:
                    raw["task"] = _build_acp_task(raw["task"], indicator)
        rl = {
            "index": np.asarray([abs_index], dtype=np.int64),
            "value_target": np.asarray([self._cache.value_targets[abs_index]], dtype=np.float32),
            "value": np.asarray([self._cache.values[abs_index]], dtype=np.float32),
            "advantage": np.asarray([self._cache.advantages[abs_index]], dtype=np.float32),
            "indicator": np.asarray([indicator], dtype=np.int64),
            "sample_weight": np.asarray([self._cache.sample_weights[abs_index]], dtype=np.float32),
            "episode_success": np.asarray([self._cache.episode_success[abs_index]], dtype=np.float32),
        }
        transformed = self._transform(raw)
        transformed["rl"] = rl
        return transformed


class RLDataLoader:
    def __init__(self, data_config: _config.DataConfig, loader: Any):
        self._data_config = data_config
        self._loader = loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self._loader


def create_rl_data_loader(
    config: _config.TrainConfig,
    value_config: ValueConfig,
    *,
    sharding_: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    acp_prompt: bool = False,
) -> RLDataLoader:
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = RLDataset(data_config, config.model.action_horizon, config.model, value_config, acp_prompt=acp_prompt)
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size // jax.process_count(),
        sharding=sharding_,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="jax",
    )
    return RLDataLoader(data_config, loader)


def create_infer_dataset(config: _config.TrainConfig, value_config: ValueConfig) -> tuple[_config.DataConfig, RLDataset]:
    data_config = config.data.create(config.assets_dirs, config.model)
    return data_config, RLDataset(
        data_config,
        config.model.action_horizon,
        config.model,
        value_config,
        acp_prompt=False,
    )


def init_value_params(rng: at.KeyArrayLike, input_dim: int, hidden_dims: Sequence[int], num_bins: int) -> dict[str, dict[str, at.Array]]:
    dims = [int(input_dim), *[int(x) for x in hidden_dims], int(num_bins)]
    keys = jax.random.split(rng, len(dims) - 1)
    params: dict[str, dict[str, at.Array]] = {}
    for i, (din, dout, key) in enumerate(zip(dims[:-1], dims[1:], keys, strict=True)):
        params[f"layer_{i}"] = {
            "w": jax.random.normal(key, (din, dout), dtype=jnp.float32) * np.sqrt(2.0 / max(1, din)),
            "b": jnp.zeros((dout,), dtype=jnp.float32),
        }
    return params


def value_head(params: dict[str, dict[str, at.Array]], features: at.Array) -> at.Array:
    x = jnp.asarray(features, dtype=jnp.float32)
    layers = sorted(params)
    for name in layers[:-1]:
        layer = params[name]
        x = jax.nn.gelu(x @ layer["w"] + layer["b"])
    last = params[layers[-1]]
    return x @ last["w"] + last["b"]


def bin_centers(value_config: ValueConfig) -> at.Array:
    return jnp.linspace(value_config.bin_min, value_config.bin_max, value_config.num_bins, dtype=jnp.float32)


def expected_value(logits: at.Array, centers: at.Array) -> at.Array:
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * centers, axis=-1)


def project_values_to_bins(values: at.Array, centers: at.Array) -> at.Array:
    values = jnp.clip(values, centers[0], centers[-1])
    step = centers[1] - centers[0]
    scaled = (values - centers[0]) / step
    low = jnp.floor(scaled).astype(jnp.int32)
    high = jnp.clip(low + 1, 0, centers.shape[0] - 1)
    high_weight = jnp.clip(scaled - low.astype(jnp.float32), 0.0, 1.0)
    low_weight = 1.0 - high_weight
    target = jnp.zeros((values.shape[0], centers.shape[0]), dtype=jnp.float32)
    target = target.at[jnp.arange(values.shape[0]), low].add(low_weight)
    target = target.at[jnp.arange(values.shape[0]), high].add(high_weight)
    return target


def prefix_features(model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, *, train: bool) -> at.Array:
    observation = _model.preprocess_observation(rng, observation, train=train)
    if not hasattr(model, "embed_prefix"):
        raise TypeError("train_with_rl.py currently requires a Pi0/Pi05 model with embed_prefix().")
    tokens, mask, _ = model.embed_prefix(observation)
    mask_f = mask.astype(tokens.dtype)
    denom = jnp.maximum(jnp.sum(mask_f, axis=1, keepdims=True), 1.0)
    return jnp.sum(tokens * mask_f[..., None], axis=1) / denom


def value_loss_fn(
    model: _model.BaseModel,
    value_params: dict[str, dict[str, at.Array]],
    value_config: ValueConfig,
    rng: at.KeyArrayLike,
    observation: _model.Observation,
    rl: dict[str, at.Array],
) -> tuple[at.Array, dict[str, at.Array]]:
    model.eval()
    features = prefix_features(model, rng, observation, train=True)
    logits = value_head(value_params, features)
    centers = bin_centers(value_config)
    target_values = jnp.asarray(rl["value_target"]).reshape((logits.shape[0], -1))[:, 0]
    soft_target = project_values_to_bins(target_values, centers)
    per_sample = -jnp.sum(soft_target * jax.nn.log_softmax(logits, axis=-1), axis=-1)
    weights = jnp.asarray(rl["sample_weight"]).reshape((logits.shape[0], -1))[:, 0]
    loss = jnp.sum(per_sample * weights) / jnp.maximum(jnp.sum(weights), 1e-6)
    pred = expected_value(logits, centers)
    return loss, {
        "value_loss": loss,
        "value_pred_mean": jnp.mean(pred),
        "value_target_mean": jnp.mean(target_values),
        "value_abs_error": jnp.mean(jnp.abs(pred - target_values)),
    }


def value_train_step(
    config: _config.TrainConfig,
    value_config: ValueConfig,
    value_tx: optax.GradientTransformation,
    rng: at.KeyArrayLike,
    policy_state: training_utils.TrainState,
    value_params: dict[str, dict[str, at.Array]],
    value_opt_state: optax.OptState,
    batch: dict[str, Any],
) -> tuple[dict[str, dict[str, at.Array]], optax.OptState, dict[str, at.Array]]:
    observation = _model.Observation.from_dict(batch)
    model = nnx.merge(policy_state.model_def, policy_state.params)
    train_rng = jax.random.fold_in(rng, policy_state.step)

    def loss_only(params):
        return value_loss_fn(model, params, value_config, train_rng, observation, batch["rl"])

    (loss, info), grads = jax.value_and_grad(loss_only, has_aux=True)(value_params)
    updates, new_opt_state = value_tx.update(grads, value_opt_state, value_params)
    new_value_params = optax.apply_updates(value_params, updates)
    info["loss"] = loss
    info["value_grad_norm"] = optax.global_norm(grads)
    return new_value_params, new_opt_state, info


def policy_train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: dict[str, Any],
    sample_weight_field: str | None,
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    observation = _model.Observation.from_dict(batch)
    actions = batch["actions"]
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model: _model.BaseModel, rng: at.KeyArrayLike):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        per_sample = jnp.mean(chunked_loss, axis=-1)
        if sample_weight_field is None:
            return jnp.mean(per_sample), {"policy_loss": jnp.mean(per_sample), "actor_weight_mean": jnp.asarray(1.0)}
        key = "sample_weight" if sample_weight_field == "piperx.sample_weight" else sample_weight_field
        weights = jnp.asarray(batch["rl"].get(key, batch["rl"]["sample_weight"])).reshape((per_sample.shape[0], -1))[:, 0]
        loss = jnp.sum(per_sample * weights) / jnp.maximum(jnp.sum(weights), 1e-6)
        return loss, {"policy_loss": loss, "actor_weight_mean": jnp.mean(weights)}

    train_rng = jax.random.fold_in(rng, state.step)
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, info), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(model, train_rng)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    full_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=full_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, full_params),
        )
    kernels = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info["loss"] = loss
    info["policy_grad_norm"] = optax.global_norm(grads)
    info["param_norm"] = optax.global_norm(kernels)
    return new_state, info


def _flatten_np(params: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in traverse_util.flatten_dict(jax.device_get(params), sep="/").items()}


def save_value_checkpoint(value_dir: Path, step: int, value_params: dict[str, Any], value_config: ValueConfig) -> None:
    value_dir.mkdir(parents=True, exist_ok=True)
    tmp = value_dir / f"value_{step:08d}.tmp.npz"
    dst = value_dir / f"value_{step:08d}.npz"
    np.savez(tmp, **_flatten_np(value_params))
    tmp.replace(dst)
    (value_dir / "latest.txt").write_text(dst.name, encoding="utf-8")
    (value_dir / "config.json").write_text(json.dumps(dataclasses.asdict(value_config), indent=2) + "\n", encoding="utf-8")


def load_value_checkpoint(path: Path, template: dict[str, Any]) -> dict[str, Any]:
    if path.is_dir():
        latest = path / "latest.txt"
        path = path / latest.read_text(encoding="utf-8").strip() if latest.is_file() else sorted(path.glob("value_*.npz"))[-1]
    loaded = dict(np.load(path))
    flat_template = traverse_util.flatten_dict(template, sep="/")
    flat_out = {}
    for key, ref in flat_template.items():
        if key not in loaded:
            raise KeyError(f"Missing {key} in value checkpoint {path}")
        flat_out[key] = loaded[key].astype(np.asarray(ref).dtype)
    return traverse_util.unflatten_dict(flat_out, sep="/")


def _update_info_features(root: Path, value_config: ValueConfig) -> None:
    info_path = root / "meta" / "info.json"
    info = _read_json(info_path)
    features = dict(info.get("features", {}))
    for key, dtype in [
        (value_config.value_field, "float32"),
        (value_config.value_target_field, "float32"),
        (value_config.advantage_field, "float32"),
        (value_config.indicator_field, "int64"),
    ]:
        features[key] = {"dtype": dtype, "shape": [1], "names": None}
    info["features"] = features
    _write_json(info_path, info)


def write_value_annotations(repo_id: str, value_config: ValueConfig, values_by_index: np.ndarray) -> dict[str, Any]:
    cache = build_annotation_cache(repo_id, value_config)
    root = cache.root
    info = _read_json(root / "meta" / "info.json")
    episodes = _read_episodes(root)

    rows: list[pd.DataFrame] = []
    episode_paths: list[tuple[Path, pd.DataFrame]] = []
    for row in episodes:
        path, df = _read_episode_df(root, info, int(row["episode_index"]))
        rows.append(df[["index", "episode_index", "frame_index", "task_index"]].copy())
        episode_paths.append((path, df))
    frames = pd.concat(rows, ignore_index=True).sort_values(["episode_index", "frame_index"])
    absolute_indices = np.asarray(frames["index"], dtype=np.int64)
    episode_indices = np.asarray(frames["episode_index"], dtype=np.int64)
    frame_indices = np.asarray(frames["frame_index"], dtype=np.int64)
    task_indices = np.asarray(frames["task_index"], dtype=np.int64)

    predicted_values = values_by_index[absolute_indices].astype(np.float32)
    value_targets = cache.value_targets[absolute_indices].astype(np.float32)
    rewards = compute_dense_rewards_from_targets(value_targets, episode_indices, frame_indices)
    advantages = compute_n_step_advantages(rewards, predicted_values, episode_indices, frame_indices, value_config.n_step)
    thresholds = compute_task_thresholds(task_indices, advantages, value_config.positive_ratio)
    interventions = cache.control_source[absolute_indices]
    indicators = binarize_advantages(
        task_indices,
        advantages,
        thresholds,
        interventions,
        value_config.force_intervention_positive,
    )

    lookup = {
        value_config.value_field: (predicted_values, pa.float32()),
        value_config.value_target_field: (value_targets, pa.float32()),
        value_config.advantage_field: (advantages.astype(np.float32), pa.float32()),
        value_config.indicator_field: (indicators.astype(np.int64), pa.int64()),
    }
    max_index = int(np.max(absolute_indices))
    tables: dict[str, np.ndarray] = {}
    for key, (values, _) in lookup.items():
        arr = np.zeros(max_index + 1, dtype=values.dtype)
        arr[absolute_indices] = values
        tables[key] = arr

    for path, df in tqdm.tqdm(episode_paths, desc="write value annotations"):
        idx = np.asarray(df["index"], dtype=np.int64)
        table = pa.Table.from_pandas(df, preserve_index=False)
        for key, (_, pa_type) in lookup.items():
            values = tables[key][idx]
            array = pa.array(values, type=pa_type)
            if key in table.schema.names:
                table = table.set_column(table.schema.names.index(key), key, array)
            else:
                table = table.append_column(key, array)
        pq.write_table(table, path)
    _update_info_features(root, value_config)
    return {
        "num_frames": int(len(absolute_indices)),
        "value_min": float(np.min(predicted_values)),
        "value_max": float(np.max(predicted_values)),
        "value_mean": float(np.mean(predicted_values)),
        "advantage_mean": float(np.mean(advantages)),
        "indicator_positive_ratio": float(np.mean(indicators.astype(np.float32))),
        "thresholds": {int(k): float(v) for k, v in thresholds.items()},
    }


def _build_config(args: argparse.Namespace) -> _config.TrainConfig:
    config = _config.get_config(args.config_name)
    data = dataclasses.replace(config.data, repo_id=args.repo_id)
    model = config.model
    freeze_filter = config.freeze_filter
    ema_decay = config.ema_decay
    if args.training_mode != "full":
        if not isinstance(model, pi0_config.Pi0Config):
            raise TypeError("LoRA training modes require Pi0Config/Pi05.")
        if args.training_mode == "lora":
            model = dataclasses.replace(model, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
        else:
            model = dataclasses.replace(model, action_expert_variant="gemma_300m_lora")
        freeze_filter = model.get_freeze_filter()
        ema_decay = None
    weight_loader = config.weight_loader
    if args.weight_loader_path:
        weight_loader = _weight_loaders.CheckpointWeightLoader(args.weight_loader_path)
    return dataclasses.replace(
        config,
        exp_name=args.exp_name,
        model=model,
        data=data,
        weight_loader=weight_loader,
        assets_base_dir=args.assets_base_dir,
        checkpoint_base_dir=args.checkpoint_base_dir,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        num_workers=args.num_workers,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        log_interval=args.log_interval,
        fsdp_devices=args.fsdp_devices,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb_enabled,
        freeze_filter=freeze_filter,
        ema_decay=ema_decay,
        seed=args.seed,
    )


def _init_wandb(config: _config.TrainConfig, *, resuming: bool) -> None:
    if not config.wandb_enabled:
        wandb.init(mode="disabled")
        return
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if resuming and (config.checkpoint_dir / "wandb_id.txt").is_file():
        wandb.init(id=(config.checkpoint_dir / "wandb_id.txt").read_text().strip(), resume="must", project=config.project_name)
    else:
        wandb.init(name=config.exp_name, config=dataclasses.asdict(config), project=config.project_name)
        (config.checkpoint_dir / "wandb_id.txt").write_text(wandb.run.id)


def infer_prefix_dim(policy_state: training_utils.TrainState, batch: dict[str, Any]) -> int:
    model = nnx.merge(policy_state.model_def, policy_state.params)
    obs = _model.Observation.from_dict(batch)
    features = prefix_features(model, jax.random.key(0), obs, train=False)
    return int(features.shape[-1])


def run_value_train(config: _config.TrainConfig, value_config: ValueConfig) -> None:
    rng = jax.random.key(config.seed)
    train_rng, init_rng, value_rng = jax.random.split(rng, 3)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_loader = create_rl_data_loader(config, value_config, sharding_=data_sharding, shuffle=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    policy_state, policy_sharding = base_train.init_train_state(config, init_rng, mesh, resume=False)
    feature_dim = infer_prefix_dim(policy_state, batch)
    value_params = init_value_params(value_rng, feature_dim, value_config.value_hidden_dims, value_config.num_bins)
    if config.resume and (config.checkpoint_dir / "value_model").exists():
        value_params = load_value_checkpoint(config.checkpoint_dir / "value_model", value_params)
    value_tx = optax.chain(
        optax.clip_by_global_norm(value_config.value_grad_clip_norm),
        optax.adamw(value_config.value_lr, weight_decay=value_config.value_weight_decay),
    )
    value_opt_state = value_tx.init(value_params)
    step_fn = jax.jit(
        functools.partial(value_train_step, config, value_config, value_tx),
        in_shardings=(replicated, policy_sharding, replicated, replicated, data_sharding),
        out_shardings=(replicated, replicated, replicated),
        donate_argnums=(2, 3),
    )
    pbar = tqdm_loggable.tqdm(range(config.num_train_steps), total=config.num_train_steps, dynamic_ncols=True)
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            value_params, value_opt_state, info = step_fn(train_rng, policy_state, value_params, value_opt_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            logging.info("Step %d: %s", step, ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            wandb.log(reduced, step=step)
            infos = []
        if (step % config.save_interval == 0 and step > 0) or step == config.num_train_steps - 1:
            save_value_checkpoint(config.checkpoint_dir / "value_model", step, value_params, value_config)
        batch = next(data_iter)


def run_value_infer(config: _config.TrainConfig, value_config: ValueConfig, value_checkpoint: str) -> None:
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_config, dataset = create_infer_dataset(config, value_config)
    torch_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=_data_loader._collate_fn,  # noqa: SLF001
        drop_last=False,
    )
    policy_state, _ = base_train.init_train_state(config, jax.random.key(config.seed), mesh, resume=False)
    first_batch = next(iter(torch_loader))
    feature_dim = infer_prefix_dim(policy_state, first_batch)
    value_params = init_value_params(jax.random.key(config.seed + 1), feature_dim, value_config.value_hidden_dims, value_config.num_bins)
    value_params = load_value_checkpoint(Path(value_checkpoint).expanduser(), value_params)

    @jax.jit
    def predict(policy_state, value_params, batch):
        model = nnx.merge(policy_state.model_def, policy_state.params)
        obs = _model.Observation.from_dict(batch)
        logits = value_head(value_params, prefix_features(model, jax.random.key(0), obs, train=False))
        return expected_value(logits, bin_centers(value_config))

    cache = build_annotation_cache(config.data.repo_id, value_config)
    predictions = np.full(cache.max_index + 1, np.nan, dtype=np.float32)
    for batch in tqdm.tqdm(torch_loader, desc="value inference"):
        vals = np.asarray(jax.device_get(predict(policy_state, value_params, batch)), dtype=np.float32)
        idx = np.asarray(batch["rl"]["index"]).reshape(-1).astype(np.int64)
        predictions[idx] = vals
    missing = np.isnan(predictions[: cache.max_index + 1])
    if np.any(missing):
        fill = cache.value_targets[missing]
        predictions[missing] = fill
        logging.warning("Filled %d missing value predictions with value targets.", int(np.sum(missing)))
    result = write_value_annotations(config.data.repo_id, value_config, predictions)
    out = config.checkpoint_dir / "value_infer_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logging.info("Value inference result: %s", result)


def run_policy_train(config: _config.TrainConfig, value_config: ValueConfig) -> None:
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    _init_wandb(config, resuming=resuming)
    data_loader = create_rl_data_loader(config, value_config, sharding_=data_sharding, shuffle=True, acp_prompt=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    policy_state, policy_sharding = base_train.init_train_state(config, init_rng, mesh, resume=resuming)
    if resuming:
        policy_state = _checkpoints.restore_state(checkpoint_manager, policy_state, data_loader)
    step_fn = jax.jit(
        functools.partial(policy_train_step, config, sample_weight_field=value_config.policy_sample_weight_field),
        in_shardings=(replicated, policy_sharding, data_sharding),
        out_shardings=(policy_sharding, replicated),
        donate_argnums=(1,),
    )
    start_step = int(policy_state.step)
    pbar = tqdm_loggable.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps, dynamic_ncols=True)
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            policy_state, info = step_fn(train_rng, policy_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            logging.info("Step %d: %s", step, ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))
            wandb.log(reduced, step=step)
            infos = []
        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, policy_state, data_loader, step)
        batch = next(data_iter)
    checkpoint_manager.wait_until_finished()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenPI PiperX Evo-RL value/inference/ACP policy training.")
    parser.add_argument("config_name")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--stage", choices=["value-train", "value-infer", "policy-train"], required=True)
    parser.add_argument("--value-checkpoint", default=None, help="Value checkpoint dir/file for value-infer.")
    parser.add_argument("--training-mode", choices=["full", "lora", "action-expert-lora"], default="lora")
    parser.add_argument("--weight-loader-path", default=None)
    parser.add_argument("--assets-base-dir", default="./assets")
    parser.add_argument("--checkpoint-base-dir", default="./checkpoints")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-train-steps", type=int, default=10_000)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fsdp-devices", type=int, default=8)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--keep-period", type=int, default=2500)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb-enabled", action="store_true")
    parser.add_argument("--num-bins", type=int, default=101)
    parser.add_argument("--bin-min", type=float, default=-1.0)
    parser.add_argument("--bin-max", type=float, default=0.0)
    parser.add_argument("--c-fail-coef", type=float, default=1.0)
    parser.add_argument("--default-success", choices=["success", "failure"], default="failure")
    parser.add_argument("--n-step", type=int, default=50)
    parser.add_argument("--positive-ratio", type=float, default=0.3)
    parser.add_argument("--no-force-intervention-positive", action="store_true")
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--value-weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-hidden-dims", default="512,512")
    parser.add_argument("--value-grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--acp-dropout-prob", type=float, default=0.0)
    parser.add_argument("--no-acp", action="store_true")
    parser.add_argument("--policy-sample-weight-field", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _build_config(args)
    value_config = ValueConfig(
        stage=args.stage,
        num_bins=args.num_bins,
        bin_min=args.bin_min,
        bin_max=args.bin_max,
        c_fail_coef=args.c_fail_coef,
        default_success=args.default_success,
        n_step=args.n_step,
        positive_ratio=args.positive_ratio,
        force_intervention_positive=not args.no_force_intervention_positive,
        value_lr=args.value_lr,
        value_weight_decay=args.value_weight_decay,
        value_hidden_dims=_parse_hidden_dims(args.value_hidden_dims),
        value_grad_clip_norm=args.value_grad_clip_norm,
        acp_enabled=not args.no_acp,
        acp_dropout_prob=args.acp_dropout_prob,
        policy_sample_weight_field=args.policy_sample_weight_field,
    )
    base_train.init_logging()
    logging.info("Running train_with_rl on: %s", platform.node())
    logging.info("Value config: %s", value_config)
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by device count {jax.device_count()}.")
    if args.dry_run:
        print(config)
        print(value_config)
        return
    if args.stage == "value-train":
        wandb.init(mode="disabled") if not config.wandb_enabled else wandb.init(name=config.exp_name, config=dataclasses.asdict(config), project=config.project_name)
        run_value_train(config, value_config)
    elif args.stage == "value-infer":
        if not args.value_checkpoint:
            raise ValueError("--value-checkpoint is required for --stage value-infer.")
        wandb.init(mode="disabled")
        run_value_infer(config, value_config, args.value_checkpoint)
    elif args.stage == "policy-train":
        run_policy_train(config, value_config)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()
