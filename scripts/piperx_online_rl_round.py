#!/usr/bin/env python3
"""Assemble a PiperX online learning round dataset.

Run this *after* robot-side collection and before training:

1. collect_openpi_intervention_bimanual.py runs on the deployment workstation.
2. Collected zarr/LeRobot data is synced to the training server.
3. This script cleans and assembles demo/intervention/online sources into one
   LeRobot v2.1 round dataset.
4. scripts/train_with_rl.py trains value, runs value inference, and trains the
   ACP-conditioned policy.

This script does not start training and intentionally does not accept training
hyperparameters such as batch size, FSDP devices, or LoRA mode.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_intervention_dataset as prep  # noqa: E402


RoundMode = Literal["raw", "dagger", "conservative"]


@dataclasses.dataclass(frozen=True)
class RoundConfig:
    mode: RoundMode = "raw"
    demo_repeat: int = 1
    intervention_repeat: int = 4
    online_success_repeat: int = 1
    online_failure_repeat: int = 0


def _source_tag(segment: prep.Segment) -> str:
    return segment.source.source_tag.lower()


def apply_round_repeats(segments: list[prep.Segment], cfg: RoundConfig) -> list[prep.Segment]:
    """Set physical repeat counts for simple BC/DAgger baselines.

    Evo-RL value/advantage/ACP is handled later by ``train_with_rl.py``. This
    function only controls how much data from each source is materialized in the
    round dataset.
    """

    out: list[prep.Segment] = []
    for segment in segments:
        tag = _source_tag(segment)
        if cfg.mode == "raw":
            repeat = 1
        elif tag == "demo":
            repeat = cfg.demo_repeat
        elif tag in {"intervention", "human"}:
            repeat = cfg.intervention_repeat
        elif int(segment.success) == 1:
            repeat = cfg.online_success_repeat
        elif int(segment.success) == 0:
            repeat = cfg.online_failure_repeat
        else:
            repeat = cfg.online_success_repeat

        if cfg.mode == "conservative" and tag not in {"demo", "intervention", "human"} and int(segment.success) != 1:
            repeat = 0
        if repeat <= 0:
            continue
        segment.repeat = int(repeat)
        segment.sample_weight = float(repeat)
        segment.indicator = tag in {"demo", "intervention", "human"} or int(segment.success) == 1
        out.append(segment)
    return out


def write_round_manifest(path: Path, args: argparse.Namespace, clean_config: prep.CleanConfig, segments: list[prep.Segment]) -> None:
    by_tag: dict[str, dict[str, float]] = {}
    for segment in segments:
        tag = _source_tag(segment)
        stats = by_tag.setdefault(tag, {"segments": 0, "frames": 0, "materialized_frames": 0})
        stats["segments"] += 1
        stats["frames"] += segment.length
        stats["materialized_frames"] += segment.length * max(1, int(segment.repeat))
    manifest = {
        "purpose": "round_dataset_assembly",
        "repo_id": args.repo_id,
        "output_root": args.root,
        "mode": args.mode,
        "clean_config": dataclasses.asdict(clean_config),
        "round_config": {
            "demo_repeat": args.demo_repeat,
            "intervention_repeat": args.intervention_repeat,
            "online_success_repeat": args.online_success_repeat,
            "online_failure_repeat": args.online_failure_repeat,
        },
        "by_tag": by_tag,
    }
    path.write_text(json.dumps(prep._jsonify(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # noqa: SLF001


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and assemble a PiperX online-learning round dataset.")
    parser.add_argument("--src-roots", nargs="+", required=True, help="Input roots. Use PATH::tag, e.g. demo/intervention/online.")
    parser.add_argument("--source-format", choices=["auto", "lerobot-v21", "zarr"], default="auto")
    parser.add_argument("--repo-id", required=True, help="Output LeRobot repo id under HF_LEROBOT_HOME.")
    parser.add_argument("--root", default=None, help="Explicit output root. Defaults to HF_LEROBOT_HOME/repo_id.")
    parser.add_argument("--mode", choices=["raw", "dagger", "conservative"], default="raw")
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
    parser.add_argument("--demo-repeat", type=int, default=1)
    parser.add_argument("--intervention-repeat", type=int, default=4)
    parser.add_argument("--online-success-repeat", type=int, default=1)
    parser.add_argument("--online-failure-repeat", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--video-workers", type=int, default=4)
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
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
    segments = apply_round_repeats(
        segments,
        RoundConfig(
            mode=args.mode,
            demo_repeat=args.demo_repeat,
            intervention_repeat=args.intervention_repeat,
            online_success_repeat=args.online_success_repeat,
            online_failure_repeat=args.online_failure_repeat,
        ),
    )
    materialized_frames = sum(segment.length * max(1, int(segment.repeat)) for segment in segments)
    print(f"Segments: {len(segments)}")
    print(f"Materialized frames: {materialized_frames}")
    by_tag: dict[str, int] = {}
    for segment in segments:
        by_tag[_source_tag(segment)] = by_tag.get(_source_tag(segment), 0) + segment.length * segment.repeat
    print("Materialized frames by tag:", json.dumps(by_tag, ensure_ascii=False, indent=2))

    base_home = Path(os.environ.get("HF_LEROBOT_HOME", prep.DEFAULT_LEROBOT_HOME))
    dst_root = Path(args.root).expanduser().resolve() if args.root else (base_home / args.repo_id).resolve()
    args.root = str(dst_root)
    if args.dry_run:
        return

    prep.write_segments(
        segments,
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
    write_round_manifest(dst_root / "meta" / "piperx_online_rl_round.json", args, clean_config, segments)

    print("\nNext steps:")
    print(f"1. .venv/bin/python scripts/compute_norm_stats.py --config-name <CONFIG> --repo-id {args.repo_id}")
    print("2. .venv/bin/python scripts/train_with_rl.py <CONFIG> --stage value-train ...")
    print("3. .venv/bin/python scripts/train_with_rl.py <CONFIG> --stage value-infer ...")
    print("4. .venv/bin/python scripts/train_with_rl.py <CONFIG> --stage policy-train ...")


if __name__ == "__main__":
    main()
