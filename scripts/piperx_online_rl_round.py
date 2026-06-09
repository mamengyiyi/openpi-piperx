#!/usr/bin/env python3
"""Build a PiperX offline-to-online training round for OpenPI.

This file intentionally stays outside the core OpenPI dataloader/training loop.
It implements Evo-RL-like and offline-to-online policies as a data-reweighting
layer, materializes the selected data as a LeRobot v2.1 dataset, then prints the
OpenPI training command that consumes that dataset with the existing
``scripts/train.py``.

Implemented strategies:

* dagger: human correction / demo weighted BC.
* evorl: success/intervention return-to-go proxy -> value/advantage/indicator.
* awr: exponential advantage-weighted regression on cleaned segments.
* iql-lite: expectile-style baseline with conservative advantage weights.
* conservative: demos + human corrections, downweight autonomous policy frames.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Literal

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_intervention_dataset as prep  # noqa: E402


Algorithm = Literal["dagger", "evorl", "awr", "iql-lite", "conservative"]
TrainingMode = Literal["full", "lora", "action-expert-lora"]


@dataclasses.dataclass(frozen=True)
class ScoreConfig:
    algorithm: Algorithm
    demo_weight: float = 1.0
    intervention_weight: float = 4.0
    policy_success_weight: float = 0.5
    policy_failure_weight: float = 0.05
    max_repeats: int = 6
    min_repeats: int = 1
    temperature: float = 0.35
    discount: float = 0.985
    success_reward: float = 1.0
    failure_reward: float = -1.0
    intervention_reward: float = 0.35
    policy_penalty: float = -0.05
    expectile: float = 0.7
    advantage_clip: float = 3.0
    indicator_quantile: float = 0.6
    seed: int = 42


def _source_tag(segment: prep.Segment) -> str:
    return segment.source.source_tag.lower()


def _base_behavior_weight(segment: prep.Segment, cfg: ScoreConfig) -> float:
    tag = _source_tag(segment)
    if tag == "demo":
        return cfg.demo_weight
    if tag in {"intervention", "human"}:
        return cfg.intervention_weight
    if int(segment.success) == 1:
        return cfg.policy_success_weight
    if int(segment.success) == 0:
        return cfg.policy_failure_weight
    return cfg.policy_success_weight


def _segment_control_mix(segment: prep.Segment, clean_config: prep.CleanConfig) -> dict[str, float]:
    df, masks = prep._load_segment_dataframe(segment, clean_config)  # noqa: SLF001
    control = masks.get("control_source")
    if control is None:
        control = prep._infer_control_source(df)  # noqa: SLF001
    n = max(1, len(control))
    return {
        "human_frac": float(np.mean(control == prep.CONTROL_INTERVENTION)),
        "policy_frac": float(np.mean(control == prep.CONTROL_POLICY)),
        "stall_frac": float(np.mean(masks.get("stall", np.zeros(n, dtype=bool)))),
        "switch_frac": float(np.mean(masks.get("switch", np.zeros(n, dtype=bool)))),
    }


def _discounted_segment_return(segment: prep.Segment, mix: dict[str, float], cfg: ScoreConfig) -> float:
    if int(segment.success) == 1:
        terminal = cfg.success_reward
    elif int(segment.success) == 0:
        terminal = cfg.failure_reward
    else:
        terminal = 0.0
    behavior = cfg.intervention_reward * mix["human_frac"] + cfg.policy_penalty * mix["policy_frac"]
    clean_penalty = -0.5 * mix["stall_frac"] - 0.25 * mix["switch_frac"]
    horizon_discount = cfg.discount ** max(0, segment.length - 1)
    return float(behavior + clean_penalty + horizon_discount * terminal)


def _expectile(values: np.ndarray, expectile: float, iterations: int = 100) -> float:
    if len(values) == 0:
        return 0.0
    v = float(np.mean(values))
    for _ in range(iterations):
        diff = values - v
        weights = np.where(diff > 0, expectile, 1.0 - expectile)
        denom = float(np.sum(weights))
        if denom <= 0:
            break
        v = float(np.sum(weights * values) / denom)
    return v


def score_segments(segments: list[prep.Segment], clean_config: prep.CleanConfig, cfg: ScoreConfig) -> list[prep.Segment]:
    if not segments:
        return []
    rng = np.random.default_rng(cfg.seed)
    mixes = [_segment_control_mix(segment, clean_config) for segment in segments]
    returns = np.asarray([_discounted_segment_return(segment, mix, cfg) for segment, mix in zip(segments, mixes, strict=True)])
    by_tag: dict[str, list[float]] = {}
    for segment, value in zip(segments, returns, strict=True):
        by_tag.setdefault(_source_tag(segment), []).append(float(value))

    if cfg.algorithm == "iql-lite":
        baselines = {tag: _expectile(np.asarray(vals, dtype=np.float32), cfg.expectile) for tag, vals in by_tag.items()}
    else:
        baselines = {tag: float(np.mean(vals)) for tag, vals in by_tag.items()}
    threshold = float(np.quantile(returns, cfg.indicator_quantile)) if len(returns) else 0.0

    scored: list[prep.Segment] = []
    for segment, mix, ret in zip(segments, mixes, returns, strict=True):
        tag = _source_tag(segment)
        base = _base_behavior_weight(segment, cfg)
        baseline = baselines.get(tag, 0.0)
        advantage = float(np.clip(ret - baseline, -cfg.advantage_clip, cfg.advantage_clip))
        value = float(baseline)
        indicator = bool(ret >= threshold)

        if cfg.algorithm == "dagger":
            weight = base
            indicator = tag in {"demo", "intervention", "human"} or int(segment.success) == 1
        elif cfg.algorithm == "conservative":
            weight = base if tag in {"demo", "intervention", "human"} else min(base, cfg.policy_success_weight)
            if int(segment.success) == 0:
                weight = cfg.policy_failure_weight
                indicator = False
        elif cfg.algorithm == "evorl":
            weight = base * (1.0 + float(indicator)) * np.exp(max(0.0, advantage) / max(1e-6, cfg.temperature))
        elif cfg.algorithm == "awr":
            weight = base * np.exp(advantage / max(1e-6, cfg.temperature))
        elif cfg.algorithm == "iql-lite":
            positive_advantage = max(0.0, advantage)
            weight = base * np.exp(positive_advantage / max(1e-6, cfg.temperature))
        else:
            raise ValueError(f"Unknown algorithm: {cfg.algorithm}")

        weight = float(np.clip(weight, 0.0, float(cfg.max_repeats)))
        deterministic = int(np.floor(weight))
        fractional = weight - deterministic
        repeats = deterministic + int(rng.random() < fractional)
        repeats = int(np.clip(repeats, cfg.min_repeats if weight > 0 else 0, cfg.max_repeats))
        if repeats <= 0:
            continue
        segment.sample_weight = weight
        segment.value = value
        segment.advantage = advantage
        segment.indicator = indicator
        segment.repeat = repeats
        segment.extra.update(mix)
        scored.append(segment)
    return scored


def _training_overrides(args: argparse.Namespace) -> list[str]:
    overrides = [
        args.config_name,
        "--exp-name",
        args.exp_name,
        "--data.repo-id",
        args.repo_id,
        "--batch-size",
        str(args.batch_size),
        "--num-train-steps",
        str(args.num_train_steps),
        "--fsdp-devices",
        str(args.fsdp_devices),
        "--save-interval",
        str(args.save_interval),
        "--keep-period",
        str(args.keep_period),
        "--log-interval",
        str(args.log_interval),
    ]
    if args.overwrite_train:
        overrides.append("--overwrite")
    if args.resume_train:
        overrides.append("--resume")
    if args.wandb_enabled:
        overrides.append("--wandb-enabled")
    else:
        overrides.append("--no-wandb-enabled")
    if args.num_workers is not None:
        overrides.extend(["--num-workers", str(args.num_workers)])
    if args.training_mode in {"lora", "action-expert-lora"}:
        overrides.extend(
            [
                "--model.paligemma-variant",
                "gemma_2b_lora" if args.training_mode == "lora" else "gemma_2b",
                "--model.action-expert-variant",
                "gemma_300m_lora",
                "--ema-decay",
                "None",
            ]
        )
    if args.weight_loader:
        overrides.extend(["--weight-loader", args.weight_loader])
    return overrides


def _shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def write_round_manifest(path: Path, args: argparse.Namespace, clean_config: prep.CleanConfig, scored: list[prep.Segment]) -> None:
    by_tag: dict[str, dict[str, float]] = {}
    for segment in scored:
        tag = _source_tag(segment)
        stats = by_tag.setdefault(tag, {"segments": 0, "frames": 0, "materialized_frames": 0})
        stats["segments"] += 1
        stats["frames"] += segment.length
        stats["materialized_frames"] += segment.length * max(1, int(segment.repeat))
    manifest = {
        "algorithm": args.algorithm,
        "repo_id": args.repo_id,
        "output_root": args.root,
        "config_name": args.config_name,
        "exp_name": args.exp_name,
        "clean_config": dataclasses.asdict(clean_config),
        "score_config": {
            key: getattr(args, key.replace("-", "_"), None)
            for key in [
                "demo_weight",
                "intervention_weight",
                "policy_success_weight",
                "policy_failure_weight",
                "temperature",
                "discount",
                "expectile",
                "max_repeats",
            ]
        },
        "by_tag": by_tag,
    }
    path.write_text(json.dumps(prep._jsonify(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # noqa: SLF001


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an OpenPI PiperX online-RL/offline-to-online round dataset.")
    parser.add_argument("--src-roots", nargs="+", required=True, help="Input roots. Use PATH::tag, e.g. demo/intervention.")
    parser.add_argument("--source-format", choices=["auto", "lerobot-v21", "zarr"], default="auto")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", default=None)
    parser.add_argument("--algorithm", choices=["dagger", "evorl", "awr", "iql-lite", "conservative"], default="evorl")
    parser.add_argument("--config-name", default="pi05_piperx_bimanual_fold_towel_20260527")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--task", default="swing fold the towel")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--action-horizon", type=int, default=60)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--drop-before-switch-frames", type=int, default=9)
    parser.add_argument("--drop-after-switch-frames", type=int, default=15)
    parser.add_argument("--stall-min-frames", type=int, default=12)
    parser.add_argument("--min-segment-frames", type=int, default=75)
    parser.add_argument("--keep-policy-frames", action="store_true")
    parser.add_argument("--no-keep-success-policy-frames", action="store_true")
    parser.add_argument("--max-episodes-per-source", type=int, default=None)
    parser.add_argument("--demo-weight", type=float, default=1.0)
    parser.add_argument("--intervention-weight", type=float, default=4.0)
    parser.add_argument("--policy-success-weight", type=float, default=0.5)
    parser.add_argument("--policy-failure-weight", type=float, default=0.05)
    parser.add_argument("--max-repeats", type=int, default=6)
    parser.add_argument("--min-repeats", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--discount", type=float, default=0.985)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--advantage-clip", type=float, default=3.0)
    parser.add_argument("--indicator-quantile", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--video-workers", type=int, default=4)
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--training-mode", choices=["full", "lora", "action-expert-lora"], default="lora")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-train-steps", type=int, default=10000)
    parser.add_argument("--fsdp-devices", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--keep-period", type=int, default=2500)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--wandb-enabled", action="store_true")
    parser.add_argument("--overwrite-train", action="store_true")
    parser.add_argument("--resume-train", action="store_true")
    parser.add_argument("--weight-loader", default=None, help="Optional tyro override for the OpenPI weight loader.")
    parser.add_argument("--launcher-path", default=None, help="Write a shell launcher with prepare+train commands.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clean_config = prep.CleanConfig(
        fps=args.fps,
        action_horizon=args.action_horizon,
        drop_before_switch_frames=args.drop_before_switch_frames,
        drop_after_switch_frames=args.drop_after_switch_frames,
        stall_min_frames=args.stall_min_frames,
        min_segment_frames=args.min_segment_frames,
        keep_policy_frames=args.keep_policy_frames,
        keep_success_policy_frames=not args.no_keep_success_policy_frames,
    )
    sources = [prep._parse_source(value, args.source_format, "online") for value in args.src_roots]  # noqa: SLF001
    segments = prep.collect_segments(sources, clean_config, max_episodes_per_source=args.max_episodes_per_source)
    score_config = ScoreConfig(
        algorithm=args.algorithm,
        demo_weight=args.demo_weight,
        intervention_weight=args.intervention_weight,
        policy_success_weight=args.policy_success_weight,
        policy_failure_weight=args.policy_failure_weight,
        max_repeats=args.max_repeats,
        min_repeats=args.min_repeats,
        temperature=args.temperature,
        discount=args.discount,
        expectile=args.expectile,
        advantage_clip=args.advantage_clip,
        indicator_quantile=args.indicator_quantile,
        seed=args.seed,
    )
    scored = score_segments(segments, clean_config, score_config)
    materialized_frames = sum(segment.length * max(1, int(segment.repeat)) for segment in scored)
    print(f"Segments before scoring: {len(segments)}")
    print(f"Segments after scoring: {len(scored)}")
    print(f"Materialized frames: {materialized_frames}")

    base_home = Path(os.environ.get("HF_LEROBOT_HOME", prep.DEFAULT_LEROBOT_HOME))
    dst_root = Path(args.root).expanduser().resolve() if args.root else (base_home / args.repo_id).resolve()
    args.root = str(dst_root)
    if not args.dry_run:
        prep.write_segments(
            scored,
            clean_config,
            prep.WriteConfig(
                repo_id=args.repo_id,
                dst_root=dst_root,
                overwrite=args.overwrite,
                skip_videos=args.skip_videos,
                video_workers=args.video_workers,
                validate=not args.no_validate,
                validation_samples=args.validation_samples,
                task=args.task,
                fps=args.fps,
                action_dim=args.action_dim,
            ),
        )
        write_round_manifest(dst_root / "meta" / "piperx_online_rl_round.json", args, clean_config, scored)

    train_cmd = [".venv/bin/python", "scripts/train.py", *_training_overrides(args)]
    norm_cmd = [
        ".venv/bin/python",
        "scripts/compute_norm_stats.py",
        "--config-name",
        args.config_name,
        "--repo-id",
        args.repo_id,
    ]
    print("\nNext commands:")
    print(_shell_join(norm_cmd))
    print(_shell_join(train_cmd))

    if args.launcher_path:
        launcher = Path(args.launcher_path).expanduser().resolve()
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "cd /root/data/my/piperx/openpi\n"
            f"{_shell_join(norm_cmd)}\n"
            f"{_shell_join(train_cmd)}\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        print(f"Wrote launcher: {launcher}")


if __name__ == "__main__":
    main()
