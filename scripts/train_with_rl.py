#!/usr/bin/env python3
"""Train OpenPI with a lightweight Evo-RL-style value head.

This entry point does not modify ``scripts/train.py`` or the core OpenPI
dataloader. It adds a metadata-preserving dataloader and a small value function
over the normalized robot state, then supports three stages:

* value: train only V(s) from ``piperx.value`` targets.
* policy: freeze V(s), update OpenPI with advantage-weighted BC.
* joint: train V(s) and the OpenPI policy together.

The policy checkpoint saved by this script is the normal OpenPI checkpoint, so it
can still be served by the existing deployment path. The value head is saved in
``<checkpoint_dir>/rl_value`` and is only needed for later RL-style rounds.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import platform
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
import tqdm_loggable.auto as tqdm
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


Stage = Literal["value", "policy", "joint"]
AdvantageSource = Literal["dataset", "target-minus-value", "positive-target-minus-value"]
ActorWeightMode = Literal["bc", "awr", "evorl", "iql-lite", "conservative"]
TrainingMode = Literal["full", "lora", "action-expert-lora"]


RL_METADATA_DEFAULTS: dict[str, tuple[str, float | bool]] = {
    "sample_weight": ("piperx.sample_weight", 1.0),
    "value": ("piperx.value", 0.0),
    "advantage": ("piperx.advantage", 0.0),
    "indicator": ("piperx.indicator", True),
    "episode_success": ("piperx.episode_success", 255.0),
    "control_source": ("piperx.control_source", 0.0),
}


@dataclasses.dataclass(frozen=True)
class RLConfig:
    stage: Stage = "joint"
    actor_weight_mode: ActorWeightMode = "evorl"
    advantage_source: AdvantageSource = "dataset"
    advantage_temperature: float = 0.35
    max_actor_weight: float = 8.0
    min_actor_weight: float = 0.0
    value_loss_coef: float = 1.0
    actor_loss_coef: float = 1.0
    value_lr: float = 1e-4
    value_weight_decay: float = 1e-4
    value_hidden_dims: tuple[int, ...] = (256, 256)
    value_grad_clip_norm: float = 1.0
    use_indicator_gate: bool = True
    normalize_actor_weights: bool = True


def _parse_hidden_dims(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


class RLMetadataDataset(_data_loader.Dataset):
    """OpenPI transformed dataset that preserves RL side-channel metadata."""

    def __init__(
        self,
        data_config: _config.DataConfig,
        action_horizon: int,
        model_config: _model.BaseModelConfig,
        *,
        skip_norm_stats: bool = False,
    ):
        self._raw_dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
        norm_stats = {}
        if data_config.repo_id != "fake" and not skip_norm_stats:
            if data_config.norm_stats is None:
                raise ValueError(
                    "Normalization stats not found. Run scripts/compute_norm_stats.py before train_with_rl.py."
                )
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

    def __getitem__(self, index) -> dict[str, Any]:
        raw = self._raw_dataset[index]
        rl = self._extract_metadata(raw)
        transformed = self._transform(raw)
        transformed["rl"] = rl
        return transformed

    @staticmethod
    def _extract_metadata(raw: dict[str, Any]) -> dict[str, np.ndarray]:
        rl: dict[str, np.ndarray] = {}
        for out_key, (raw_key, default) in RL_METADATA_DEFAULTS.items():
            if raw_key in raw:
                value = np.asarray(raw[raw_key])
                if value.shape == ():
                    value = value.reshape(1)
                rl[out_key] = value.astype(np.float32 if out_key != "indicator" else bool)
            else:
                dtype = bool if out_key == "indicator" else np.float32
                rl[out_key] = np.asarray([default], dtype=dtype)
        return rl


class RLDataLoader:
    def __init__(self, data_config: _config.DataConfig, loader: _data_loader.TorchDataLoader):
        self._data_config = data_config
        self._loader = loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self._loader


def create_rl_data_loader(
    config: _config.TrainConfig,
    *,
    sharding_: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
) -> RLDataLoader:
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info("data_config: %s", data_config)
    dataset = RLMetadataDataset(
        data_config,
        config.model.action_horizon,
        config.model,
        skip_norm_stats=skip_norm_stats,
    )
    local_batch_size = config.batch_size // jax.process_count()
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=sharding_,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="jax",
    )
    return RLDataLoader(data_config, loader)


def init_value_params(rng: at.KeyArrayLike, input_dim: int, hidden_dims: Sequence[int]) -> dict[str, dict[str, at.Array]]:
    dims = [int(input_dim), *[int(x) for x in hidden_dims], 1]
    params: dict[str, dict[str, at.Array]] = {}
    keys = jax.random.split(rng, len(dims) - 1)
    for i, (din, dout, key) in enumerate(zip(dims[:-1], dims[1:], keys, strict=True)):
        scale = np.sqrt(2.0 / max(1, din))
        params[f"layer_{i}"] = {
            "w": jax.random.normal(key, (din, dout), dtype=jnp.float32) * scale,
            "b": jnp.zeros((dout,), dtype=jnp.float32),
        }
    return params


def value_apply(params: dict[str, dict[str, at.Array]], state: at.Array) -> at.Array:
    x = jnp.asarray(state, dtype=jnp.float32)
    layers = sorted(params)
    for layer_name in layers[:-1]:
        layer = params[layer_name]
        x = jax.nn.gelu(x @ layer["w"] + layer["b"])
    last = params[layers[-1]]
    return jnp.squeeze(x @ last["w"] + last["b"], axis=-1)


def create_value_tx(rl_config: RLConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(rl_config.value_grad_clip_norm),
        optax.adamw(rl_config.value_lr, weight_decay=rl_config.value_weight_decay),
    )


def _rl_scalar(rl: dict[str, at.Array], name: str, batch_size: int, default: float) -> at.Array:
    value = rl.get(name)
    if value is None:
        return jnp.full((batch_size,), default, dtype=jnp.float32)
    value = jnp.asarray(value)
    if value.ndim == 0:
        return jnp.full((batch_size,), value, dtype=jnp.float32)
    return jnp.asarray(value.reshape((batch_size, -1))[:, 0], dtype=jnp.float32)


def _weighted_mean(values: at.Array, weights: at.Array, eps: float = 1e-6) -> at.Array:
    weights = jnp.asarray(weights, dtype=values.dtype)
    if values.ndim > weights.ndim:
        weights = weights.reshape(weights.shape + (1,) * (values.ndim - weights.ndim))
    return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), eps)


def _advantage_from_source(
    rl_config: RLConfig,
    value_target: at.Array,
    value_pred: at.Array,
    dataset_advantage: at.Array,
) -> at.Array:
    if rl_config.advantage_source == "dataset":
        return dataset_advantage
    advantage = value_target - jax.lax.stop_gradient(value_pred)
    if rl_config.advantage_source == "positive-target-minus-value":
        return jnp.maximum(advantage, 0.0)
    return advantage


def _actor_weights(
    rl_config: RLConfig,
    sample_weight: at.Array,
    advantage: at.Array,
    indicator: at.Array,
    episode_success: at.Array,
) -> at.Array:
    temp = max(rl_config.advantage_temperature, 1e-6)
    clipped_advantage = jnp.clip(advantage, -8.0, 8.0)
    if rl_config.actor_weight_mode == "bc":
        weights = jnp.ones_like(sample_weight)
    elif rl_config.actor_weight_mode == "awr":
        weights = jnp.exp(clipped_advantage / temp)
    elif rl_config.actor_weight_mode == "evorl":
        weights = (1.0 + indicator.astype(jnp.float32)) * jnp.exp(jnp.maximum(clipped_advantage, 0.0) / temp)
    elif rl_config.actor_weight_mode == "iql-lite":
        weights = jnp.exp(jnp.maximum(clipped_advantage, 0.0) / temp)
    elif rl_config.actor_weight_mode == "conservative":
        success_bonus = jnp.where(episode_success == 1, 1.0, 0.25)
        weights = jnp.maximum(indicator.astype(jnp.float32), success_bonus)
    else:
        raise ValueError(f"Unknown actor weight mode: {rl_config.actor_weight_mode}")
    weights = weights * sample_weight
    if rl_config.use_indicator_gate:
        weights = weights * jnp.maximum(indicator.astype(jnp.float32), 0.05)
    weights = jnp.clip(weights, rl_config.min_actor_weight, rl_config.max_actor_weight)
    if rl_config.normalize_actor_weights:
        weights = weights / jnp.maximum(jnp.mean(weights), 1e-6)
    return weights


def _value_loss(
    value_params: dict[str, dict[str, at.Array]],
    observation: _model.Observation,
    rl: dict[str, at.Array],
) -> tuple[at.Array, dict[str, at.Array]]:
    batch_size = observation.state.shape[0]
    sample_weight = _rl_scalar(rl, "sample_weight", batch_size, 1.0)
    target = _rl_scalar(rl, "value", batch_size, 0.0)
    pred = value_apply(value_params, observation.state)
    loss = _weighted_mean(jnp.square(pred - target), sample_weight)
    return loss, {
        "value_loss": loss,
        "value_pred_mean": jnp.mean(pred),
        "value_target_mean": jnp.mean(target),
        "value_abs_error": jnp.mean(jnp.abs(pred - target)),
    }


def train_with_rl_step(
    config: _config.TrainConfig,
    rl_config: RLConfig,
    value_tx: optax.GradientTransformation,
    rng: at.KeyArrayLike,
    policy_state: training_utils.TrainState,
    value_params: dict[str, dict[str, at.Array]],
    value_opt_state: optax.OptState,
    batch: dict[str, Any],
) -> tuple[training_utils.TrainState, dict[str, dict[str, at.Array]], optax.OptState, dict[str, at.Array]]:
    observation = _model.Observation.from_dict(batch)
    actions = batch["actions"]
    rl = batch["rl"]

    info: dict[str, at.Array] = {}
    new_policy_state = policy_state
    new_value_params = value_params
    new_value_opt_state = value_opt_state

    if rl_config.stage in ("value", "joint"):
        (value_loss, value_info), value_grads = jax.value_and_grad(_value_loss, has_aux=True)(
            value_params, observation, rl
        )
        updates, new_value_opt_state = value_tx.update(value_grads, value_opt_state, value_params)
        new_value_params = optax.apply_updates(value_params, updates)
        info.update(value_info)
        info["value_grad_norm"] = optax.global_norm(value_grads)
    else:
        value_loss, value_info = _value_loss(value_params, observation, rl)
        info.update(value_info)
        info["value_grad_norm"] = jnp.asarray(0.0, dtype=jnp.float32)

    if rl_config.stage in ("policy", "joint"):
        model = nnx.merge(policy_state.model_def, policy_state.params)
        model.train()

        def policy_loss_fn(model: _model.BaseModel, rng: at.KeyArrayLike):
            chunked_loss = model.compute_loss(rng, observation, actions, train=True)
            per_sample_loss = jnp.mean(chunked_loss, axis=-1)
            batch_size = per_sample_loss.shape[0]
            sample_weight = _rl_scalar(rl, "sample_weight", batch_size, 1.0)
            value_target = _rl_scalar(rl, "value", batch_size, 0.0)
            dataset_advantage = _rl_scalar(rl, "advantage", batch_size, 0.0)
            indicator = _rl_scalar(rl, "indicator", batch_size, 1.0) > 0.5
            episode_success = _rl_scalar(rl, "episode_success", batch_size, 255.0)
            value_pred = value_apply(new_value_params, observation.state)
            advantage = _advantage_from_source(rl_config, value_target, value_pred, dataset_advantage)
            actor_weight = _actor_weights(
                rl_config,
                sample_weight,
                advantage,
                indicator,
                episode_success,
            )
            policy_loss = _weighted_mean(per_sample_loss, actor_weight)
            return rl_config.actor_loss_coef * policy_loss, {
                "policy_loss": policy_loss,
                "flow_loss_unweighted": jnp.mean(per_sample_loss),
                "actor_weight_mean": jnp.mean(actor_weight),
                "actor_weight_max": jnp.max(actor_weight),
                "advantage_mean": jnp.mean(advantage),
                "indicator_frac": jnp.mean(indicator.astype(jnp.float32)),
            }

        train_rng = jax.random.fold_in(rng, policy_state.step)
        diff_state = nnx.DiffState(0, config.trainable_filter)
        (policy_objective, policy_info), grads = nnx.value_and_grad(policy_loss_fn, argnums=diff_state, has_aux=True)(
            model, train_rng
        )
        params = policy_state.params.filter(config.trainable_filter)
        updates, new_opt_state = policy_state.tx.update(grads, policy_state.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        nnx.update(model, new_params)
        full_params = nnx.state(model)
        new_policy_state = dataclasses.replace(
            policy_state, step=policy_state.step + 1, params=full_params, opt_state=new_opt_state
        )
        if policy_state.ema_decay is not None:
            new_policy_state = dataclasses.replace(
                new_policy_state,
                ema_params=jax.tree.map(
                    lambda old, new: policy_state.ema_decay * old + (1 - policy_state.ema_decay) * new,
                    policy_state.ema_params,
                    full_params,
                ),
            )
        kernel_params = nnx.state(
            model,
            nnx.All(
                nnx.Param,
                nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
                lambda _, x: x.value.ndim > 1,
            ),
        )
        info.update(policy_info)
        info["policy_objective"] = policy_objective
        info["policy_grad_norm"] = optax.global_norm(grads)
        info["param_norm"] = optax.global_norm(kernel_params)
    else:
        info.update(
            {
                "policy_loss": jnp.asarray(0.0, dtype=jnp.float32),
                "flow_loss_unweighted": jnp.asarray(0.0, dtype=jnp.float32),
                "actor_weight_mean": jnp.asarray(0.0, dtype=jnp.float32),
                "actor_weight_max": jnp.asarray(0.0, dtype=jnp.float32),
                "advantage_mean": jnp.asarray(0.0, dtype=jnp.float32),
                "indicator_frac": jnp.asarray(0.0, dtype=jnp.float32),
                "policy_objective": jnp.asarray(0.0, dtype=jnp.float32),
                "policy_grad_norm": jnp.asarray(0.0, dtype=jnp.float32),
                "param_norm": jnp.asarray(0.0, dtype=jnp.float32),
            }
        )

    info["loss"] = rl_config.actor_loss_coef * info["policy_loss"] + rl_config.value_loss_coef * value_loss
    return new_policy_state, new_value_params, new_value_opt_state, info


def _flatten_np(params: dict[str, Any]) -> dict[str, np.ndarray]:
    flat = traverse_util.flatten_dict(jax.device_get(params), sep="/")
    return {key: np.asarray(value) for key, value in flat.items()}


def save_value_checkpoint(value_dir: Path, step: int, value_params: dict[str, Any], rl_config: RLConfig) -> None:
    value_dir.mkdir(parents=True, exist_ok=True)
    tmp = value_dir / f"value_{step:08d}.tmp.npz"
    dst = value_dir / f"value_{step:08d}.npz"
    np.savez(tmp, **_flatten_np(value_params))
    tmp.replace(dst)
    (value_dir / "latest.txt").write_text(str(dst.name), encoding="utf-8")
    (value_dir / "config.json").write_text(json.dumps(dataclasses.asdict(rl_config), indent=2) + "\n", encoding="utf-8")


def load_value_checkpoint(path: Path, template: dict[str, Any]) -> dict[str, Any]:
    if path.is_dir():
        latest = path / "latest.txt"
        if latest.is_file():
            path = path / latest.read_text(encoding="utf-8").strip()
        else:
            candidates = sorted(path.glob("value_*.npz"))
            if not candidates:
                raise FileNotFoundError(f"No value_*.npz under {path}")
            path = candidates[-1]
    loaded = dict(np.load(path))
    flat_template = traverse_util.flatten_dict(template, sep="/")
    flat_out = {}
    for key, ref in flat_template.items():
        if key not in loaded:
            raise KeyError(f"Missing {key} in value checkpoint {path}")
        flat_out[key] = loaded[key].astype(np.asarray(ref).dtype)
    return traverse_util.unflatten_dict(flat_out, sep="/")


def _build_config(args: argparse.Namespace) -> _config.TrainConfig:
    config = _config.get_config(args.config_name)
    data = dataclasses.replace(config.data, repo_id=args.repo_id) if args.repo_id else config.data
    model = config.model
    freeze_filter = config.freeze_filter
    ema_decay = config.ema_decay
    if args.training_mode != "full":
        if not isinstance(model, pi0_config.Pi0Config):
            raise TypeError("LoRA training modes are currently implemented for Pi0Config/Pi05 only.")
        if args.training_mode == "lora":
            model = dataclasses.replace(
                model,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
            )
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
    )


def _init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool) -> None:
    if not enabled:
        wandb.init(mode="disabled")
        return
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if resuming and (config.checkpoint_dir / "wandb_id.txt").is_file():
        run_id = (config.checkpoint_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(name=config.exp_name, config=dataclasses.asdict(config), project=config.project_name)
        (config.checkpoint_dir / "wandb_id.txt").write_text(wandb.run.id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenPI PiperX Evo-RL-like value/policy training.")
    parser.add_argument("config_name")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--stage", choices=["value", "policy", "joint"], default="joint")
    parser.add_argument("--actor-weight-mode", choices=["bc", "awr", "evorl", "iql-lite", "conservative"], default="evorl")
    parser.add_argument(
        "--advantage-source",
        choices=["dataset", "target-minus-value", "positive-target-minus-value"],
        default="dataset",
    )
    parser.add_argument("--advantage-temperature", type=float, default=0.35)
    parser.add_argument("--max-actor-weight", type=float, default=8.0)
    parser.add_argument("--min-actor-weight", type=float, default=0.0)
    parser.add_argument("--value-loss-coef", type=float, default=1.0)
    parser.add_argument("--actor-loss-coef", type=float, default=1.0)
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--value-weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-hidden-dims", default="256,256")
    parser.add_argument("--value-grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--no-indicator-gate", action="store_true")
    parser.add_argument("--no-normalize-actor-weights", action="store_true")
    parser.add_argument("--value-checkpoint", default=None)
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
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _build_config(args)
    config = dataclasses.replace(config, seed=args.seed)
    rl_config = RLConfig(
        stage=args.stage,
        actor_weight_mode=args.actor_weight_mode,
        advantage_source=args.advantage_source,
        advantage_temperature=args.advantage_temperature,
        max_actor_weight=args.max_actor_weight,
        min_actor_weight=args.min_actor_weight,
        value_loss_coef=args.value_loss_coef,
        actor_loss_coef=args.actor_loss_coef,
        value_lr=args.value_lr,
        value_weight_decay=args.value_weight_decay,
        value_hidden_dims=_parse_hidden_dims(args.value_hidden_dims),
        value_grad_clip_norm=args.value_grad_clip_norm,
        use_indicator_gate=not args.no_indicator_gate,
        normalize_actor_weights=not args.no_normalize_actor_weights,
    )

    base_train.init_logging()
    logging.info("Running train_with_rl on: %s", platform.node())
    logging.info("RL config: %s", rl_config)
    if config.batch_size % jax.device_count() != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by device count {jax.device_count()}.")
    if args.dry_run:
        print(config)
        print(rl_config)
        return

    jax.config.update("jax_compilation_cache_dir", str(Path("~/.cache/jax").expanduser()))
    rng = jax.random.key(config.seed)
    train_rng, init_rng, value_rng = jax.random.split(rng, 3)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    _init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = create_rl_data_loader(config, sharding_=data_sharding, shuffle=True)
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info("Initialized RL data loader:\n%s", training_utils.array_tree_to_info(batch))

    policy_state, policy_state_sharding = base_train.init_train_state(config, init_rng, mesh, resume=resuming)
    if resuming:
        policy_state = _checkpoints.restore_state(checkpoint_manager, policy_state, data_loader)
    value_params = init_value_params(value_rng, config.model.action_dim, rl_config.value_hidden_dims)
    if args.value_checkpoint:
        value_params = load_value_checkpoint(Path(args.value_checkpoint).expanduser(), value_params)
    elif resuming:
        value_dir = config.checkpoint_dir / "rl_value"
        if value_dir.exists():
            value_params = load_value_checkpoint(value_dir, value_params)
    value_tx = create_value_tx(rl_config)
    value_opt_state = value_tx.init(value_params)

    jax.block_until_ready(policy_state)
    logging.info("Initialized policy state:\n%s", training_utils.array_tree_to_info(policy_state.params))
    logging.info("Initialized value head:\n%s", training_utils.array_tree_to_info(value_params))

    ptrain_step = jax.jit(
        functools.partial(train_with_rl_step, config, rl_config, value_tx),
        in_shardings=(
            replicated_sharding,
            policy_state_sharding,
            replicated_sharding,
            replicated_sharding,
            data_sharding,
        ),
        out_shardings=(policy_state_sharding, replicated_sharding, replicated_sharding, replicated_sharding),
        donate_argnums=(1, 2, 3),
    )

    start_step = int(policy_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            policy_state, value_params, value_opt_state, info = ptrain_step(
                train_rng, policy_state, value_params, value_opt_state, batch
            )
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            logging.info("Step %s: %s", step, info_str)
            wandb.log(reduced_info, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, policy_state, data_loader, step)
            save_value_checkpoint(config.checkpoint_dir / "rl_value", step, value_params, rl_config)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main()
