#!/usr/bin/env python3
"""Fast merge LeRobot v3 parts into an episode-based LeRobot v2.1 dataset.

This script is metadata/video-copy based. It does not decode frames and does not
call LeRobotDataset.save_episode(), because that path re-encodes each video with
LeRobot's default AV1 encoder and is very slow on CPU.

The output is first written to a temporary sibling directory, validated through
LeRobotDataset sample reads, and then atomically published to the requested path.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

DEFAULT_LEROBOT_HOME = Path("/root/data/my/piperx/lerobot_datasets")
DEFAULT_FEATURE_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _tmp_root_for(dst_root: Path) -> Path:
    return dst_root.with_name(f".{dst_root.name}.tmp-{os.getpid()}-{int(time.time())}")


def _old_root_for(dst_root: Path) -> Path:
    return dst_root.with_name(f".{dst_root.name}.old-{os.getpid()}-{int(time.time())}")


def _jsonify(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return [_jsonify(x) for x in val.tolist()]
    if isinstance(val, (np.floating, np.integer)):
        return val.item()
    if isinstance(val, dict):
        return {k: _jsonify(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_jsonify(v) for v in val]
    return val


def _task_list(val: Any) -> list[str]:
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def _read_info(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


def _read_tasks(root: Path) -> pd.DataFrame:
    tasks_path = root / "meta" / "tasks.parquet"
    if not tasks_path.is_file():
        raise FileNotFoundError(f"Missing {tasks_path}")
    return pd.read_parquet(tasks_path)


def _read_episodes(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode parquet files under {root / 'meta' / 'episodes'}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _read_data(root: Path) -> pd.DataFrame:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data parquet files under {root / 'data'}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _output_features(info: dict) -> dict:
    return {k: v for k, v in info["features"].items() if k not in DEFAULT_FEATURE_KEYS}


def _validate_sources(src_roots: list[Path]) -> list[dict]:
    infos = [_read_info(root) for root in src_roots]
    ref = infos[0]
    ref_features = _output_features(ref)
    for root, info in zip(src_roots[1:], infos[1:], strict=True):
        if info.get("codebase_version") != ref.get("codebase_version"):
            raise ValueError(f"codebase_version mismatch for {root}")
        if info.get("fps") != ref.get("fps"):
            raise ValueError(f"fps mismatch for {root}")
        if info.get("robot_type") != ref.get("robot_type"):
            raise ValueError(f"robot_type mismatch for {root}")
        if _output_features(info) != ref_features:
            raise ValueError(f"features mismatch for {root}")
    return infos


def _task_name_from_tasks_df(tasks: pd.DataFrame, task_index: int) -> str:
    if "task_index" not in tasks.columns:
        return str(tasks.index[0])
    matches = tasks[tasks["task_index"].astype(int) == int(task_index)]
    if not matches.empty:
        return str(matches.index[0])
    return str(tasks.index[0])


def _write_tasks_jsonl(src_roots: list[Path], dst_root: Path) -> dict[tuple[int, str], int]:
    task_names: list[str] = []
    for root in src_roots:
        tasks = _read_tasks(root)
        for _, row in tasks.iterrows():
            name = _task_name_from_tasks_df(tasks, int(row.get("task_index", 0)))
            if name not in task_names:
                task_names.append(name)

    mapping: dict[tuple[int, str], int] = {}
    with (dst_root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for new_index, task in enumerate(task_names):
            f.write(json.dumps({"task_index": new_index, "task": task}, ensure_ascii=False) + "\n")
    for root in src_roots:
        tasks = _read_tasks(root)
        for _, row in tasks.iterrows():
            old_idx = int(row.get("task_index", 0))
            name = _task_name_from_tasks_df(tasks, old_idx)
            mapping[(old_idx, name)] = task_names.index(name)
    return mapping


def _episode_stats(row: pd.Series) -> dict:
    stats: dict[str, dict[str, Any]] = {}
    for col, val in row.items():
        if not str(col).startswith("stats/"):
            continue
        _, feat, stat_name = str(col).split("/", 2)
        stats.setdefault(feat, {})[stat_name] = _jsonify(val)
    return stats


def _find_ffmpeg() -> str:
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise SystemExit("ffmpeg not found and imageio_ffmpeg is unavailable") from exc


def _extract_clip(ffmpeg: str, src: Path, dst: Path, start_s: float, end_s: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.001, float(end_s) - float(start_s))
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    if tmp.exists():
        tmp.unlink()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{float(start_s):.6f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.6f}",
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-reset_timestamps",
        "1",
        "-f",
        "mp4",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)


def _merge_stats(src_roots: list[Path], infos: list[dict], dst_root: Path) -> None:
    stats_list = []
    for root in src_roots:
        p = root / "meta" / "stats.json"
        if p.is_file():
            stats_list.append(json.loads(p.read_text(encoding="utf-8")))
    if not stats_list:
        return

    frame_counts = [info["total_frames"] for info in infos]
    total = float(sum(frame_counts))
    keys = set(stats_list[0])
    for stats in stats_list[1:]:
        keys &= set(stats)

    merged: dict[str, Any] = {}
    for key in sorted(keys):
        ref = stats_list[0][key]
        out: dict[str, Any] = {}
        for stat in ["min", "max"]:
            vals = [np.asarray(s[key][stat], dtype=np.float64) for s in stats_list if stat in s[key]]
            if not vals:
                continue
            arr = np.minimum.reduce(vals) if stat == "min" else np.maximum.reduce(vals)
            out[stat] = arr.tolist()
        for stat in ["mean", "q01", "q10", "q50", "q90", "q99"]:
            if stat not in ref:
                continue
            vals = [np.asarray(s[key][stat], dtype=np.float64) for s in stats_list]
            weighted = sum(v * w for v, w in zip(vals, frame_counts, strict=True)) / total
            out[stat] = weighted.tolist()
        if "std" in ref and "mean" in out:
            means = [np.asarray(s[key]["mean"], dtype=np.float64) for s in stats_list]
            stds = [np.asarray(s[key]["std"], dtype=np.float64) for s in stats_list]
            mean = np.asarray(out["mean"], dtype=np.float64)
            var = sum((w - 1) * (std ** 2) + w * ((m - mean) ** 2) for m, std, w in zip(means, stds, frame_counts, strict=True))
            out["std"] = np.sqrt(var / max(1.0, total - 1.0)).tolist()
        if "count" in ref:
            counts = [np.asarray(s[key].get("count", fc), dtype=np.float64) for s, fc in zip(stats_list, frame_counts, strict=True)]
            out["count"] = sum(counts).tolist()
        merged[key] = out

    (dst_root / "meta" / "stats.json").write_text(json.dumps(_jsonify(merged), indent=4) + "\n", encoding="utf-8")


def _validate_output_dataset(dst_root: Path, repo_id: str, samples: int, video_backend: str) -> None:
    info = _read_info(dst_root)
    total_episodes = int(info["total_episodes"])
    total_frames = int(info["total_frames"])
    video_keys = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]

    episodes_path = dst_root / "meta" / "episodes.jsonl"
    stats_path = dst_root / "meta" / "episodes_stats.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(episodes) != total_episodes:
        raise ValueError(f"episodes.jsonl count mismatch: {len(episodes)} != {total_episodes}")
    if sum(1 for line in stats_path.open(encoding="utf-8") if line.strip()) != total_episodes:
        raise ValueError("episodes_stats.jsonl count does not match total_episodes")
    if [int(ep["episode_index"]) for ep in episodes] != list(range(total_episodes)):
        raise ValueError("episode_index is not contiguous from 0")
    if sum(int(ep["length"]) for ep in episodes) != total_frames:
        raise ValueError("sum(episode.length) does not match total_frames")

    data_files = sorted((dst_root / "data").rglob("episode_*.parquet"))
    if len(data_files) != total_episodes:
        raise ValueError(f"data parquet count mismatch: {len(data_files)} != {total_episodes}")
    if not info.get("video_path"):
        expected_videos = 0
    else:
        expected_videos = total_episodes * len(video_keys)
    video_files = sorted((dst_root / "videos").rglob("episode_*.mp4"))
    if int(info.get("total_videos", expected_videos)) != expected_videos:
        raise ValueError("info.total_videos does not match total_episodes * video_keys")
    if len(video_files) != expected_videos:
        raise ValueError(f"video count mismatch: {len(video_files)} != {expected_videos}")

    if total_frames == 0 or samples <= 0:
        return

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=dst_root, video_backend=video_backend)
    if len(dataset) != total_frames:
        raise ValueError(f"LeRobotDataset length mismatch: {len(dataset)} != {total_frames}")

    sample_indices = {0, total_frames - 1}
    if samples > 2:
        step = max(1, total_frames // (samples - 1))
        sample_indices.update(range(0, total_frames, step))
    for idx in sorted(sample_indices)[:samples]:
        item = dataset[idx]
        if not 0 <= int(item["episode_index"]) < total_episodes:
            raise ValueError(f"bad episode_index at dataset index {idx}: {item['episode_index']}")
    print(f"Validation OK: {len(sample_indices)} sampled frames readable with video_backend={video_backend}")


def _write_merged_v21(src_roots: list[Path], dst_root: Path, repo_id: str, max_episodes: int | None, video_workers: int, skip_videos: bool) -> None:
    infos = _validate_sources(src_roots)
    first_info = infos[0]
    video_keys = [k for k, ft in first_info["features"].items() if ft.get("dtype") == "video"]

    (dst_root / "meta").mkdir(parents=True)
    (dst_root / "data" / "chunk-000").mkdir(parents=True)
    (dst_root / "images").mkdir(parents=True)
    for key in video_keys:
        (dst_root / "videos" / "chunk-000" / key).mkdir(parents=True)

    task_mapping = _write_tasks_jsonl(src_roots, dst_root)
    expected_episodes = sum(info["total_episodes"] for info in infos)
    if max_episodes is not None:
        expected_episodes = min(expected_episodes, max_episodes)

    print(f"Merging {len(src_roots)} source datasets -> {dst_root}")
    print(f"repo_id={repo_id}")
    print(f"video_keys={video_keys}")
    print(f"expected episodes={expected_episodes}")

    global_ep = 0
    global_frame = 0
    total_frames = 0
    video_jobs: list[tuple[Path, Path, float, float]] = []

    with (dst_root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f_ep, (dst_root / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as f_stats:
        for src_root in src_roots:
            episodes = _read_episodes(src_root).sort_values("episode_index")
            data = _read_data(src_root)
            data_groups = {int(k): g.copy() for k, g in data.groupby("episode_index", sort=True)}
            tasks = _read_tasks(src_root)
            print(f"[{src_root.name}] episodes={len(episodes)} frames={len(data)}")

            for _, row in tqdm(episodes.iterrows(), total=len(episodes), desc=f"metadata {src_root.name}"):
                if max_episodes is not None and global_ep >= max_episodes:
                    break

                old_ep = int(row["episode_index"])
                if old_ep not in data_groups:
                    raise KeyError(f"Missing data for episode {old_ep} in {src_root}")
                group = data_groups[old_ep].copy()
                length = int(row["length"])
                if len(group) != length:
                    raise ValueError(f"Length mismatch in {src_root} episode {old_ep}: data={len(group)} meta={length}")

                if "episode_index" in group.columns:
                    group["episode_index"] = np.int64(global_ep)
                if "index" in group.columns:
                    group["index"] = np.arange(global_frame, global_frame + len(group), dtype=np.int64)
                if "task_index" in group.columns:
                    old_task = int(group["task_index"].iloc[0])
                    task_name = _task_name_from_tasks_df(tasks, old_task)
                    group["task_index"] = np.int64(task_mapping[(old_task, task_name)])

                out_data = dst_root / "data" / "chunk-000" / f"episode_{global_ep:06d}.parquet"
                pq.write_table(pa.Table.from_pandas(group, preserve_index=False), out_data)

                tasks_for_ep = _task_list(row["tasks"])
                f_ep.write(json.dumps({"episode_index": global_ep, "tasks": tasks_for_ep, "length": length}, ensure_ascii=False) + "\n")
                f_stats.write(json.dumps({"episode_index": global_ep, "stats": _episode_stats(row)}, ensure_ascii=False) + "\n")

                for key in video_keys:
                    prefix = f"videos/{key}"
                    src_video = src_root / "videos" / key / f"chunk-{int(row[f'{prefix}/chunk_index']):03d}" / f"file-{int(row[f'{prefix}/file_index']):03d}.mp4"
                    if not src_video.is_file():
                        raise FileNotFoundError(src_video)
                    dst_video = dst_root / "videos" / "chunk-000" / key / f"episode_{global_ep:06d}.mp4"
                    video_jobs.append((src_video, dst_video, float(row[f"{prefix}/from_timestamp"]), float(row[f"{prefix}/to_timestamp"])))

                global_frame += len(group)
                total_frames += len(group)
                global_ep += 1

            if max_episodes is not None and global_ep >= max_episodes:
                break

    info = dict(first_info)
    info["codebase_version"] = "v2.1"
    info["repo_id"] = repo_id
    info["total_episodes"] = global_ep
    info["total_frames"] = total_frames
    info["total_tasks"] = sum(1 for _ in (dst_root / "meta" / "tasks.jsonl").open())
    info["total_videos"] = 0 if skip_videos else global_ep * len(video_keys)
    info["total_chunks"] = 1
    info["chunks_size"] = max(int(first_info.get("chunks_size", 1000)), global_ep, 1)
    info["splits"] = {"train": f"0:{global_ep}"}
    info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    (dst_root / "meta" / "info.json").write_text(json.dumps(_jsonify(info), indent=4) + "\n", encoding="utf-8")

    _merge_stats(src_roots, infos, dst_root)

    if skip_videos:
        print("Skipped video extraction (--skip-videos).")
    else:
        ffmpeg = _find_ffmpeg()
        print(f"Extracting {len(video_jobs)} videos with stream copy using: {ffmpeg}")
        with ThreadPoolExecutor(max_workers=max(1, video_workers)) as pool:
            futures = [pool.submit(_extract_clip, ffmpeg, src, dst, start, end) for src, dst, start, end in video_jobs]
            for future in tqdm(as_completed(futures), total=len(futures), desc="videos"):
                future.result()

    print(f"Done: {dst_root}")
    print(f"episodes={global_ep} frames={total_frames} videos={0 if skip_videos else len(video_jobs)}")


def merge_to_v21(
    src_roots: list[Path],
    dst_root: Path,
    repo_id: str,
    overwrite: bool,
    max_episodes: int | None,
    video_workers: int,
    skip_videos: bool,
    validate: bool,
    validation_samples: int,
    validation_video_backend: str,
) -> None:
    if dst_root.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {dst_root}. Pass --overwrite to replace it.")

    work_root = _tmp_root_for(dst_root)
    old_root: Path | None = None
    if work_root.exists():
        shutil.rmtree(work_root)

    try:
        _write_merged_v21(
            src_roots=src_roots,
            dst_root=work_root,
            repo_id=repo_id,
            max_episodes=max_episodes,
            video_workers=video_workers,
            skip_videos=skip_videos,
        )
        if validate:
            _validate_output_dataset(work_root, repo_id, validation_samples, validation_video_backend)

        if dst_root.exists():
            old_root = _old_root_for(dst_root)
            dst_root.rename(old_root)
        work_root.rename(dst_root)
        if old_root is not None:
            shutil.rmtree(old_root)
        print(f"Published: {dst_root}")
    except Exception:
        print(f"[ERROR] Merge failed. Incomplete output left at: {work_root}", file=sys.stderr)
        if old_root is not None and not dst_root.exists():
            old_root.rename(dst_root)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast merge LeRobot v3 parts directly into v2.1 layout.")
    parser.add_argument("--src-roots", nargs="+", required=True, help="Source LeRobot v3 dataset directories.")
    parser.add_argument("--repo-id", required=True, help="Output repo id, e.g. ruio248/fold_towel_20260527_merged_v21_rebuilt")
    parser.add_argument("--root", default=None, help="Explicit output directory. Defaults to HF_LEROBOT_HOME/repo_id or /root/data/my/piperx/lerobot_datasets/repo_id.")
    parser.add_argument("--overwrite", action="store_true", help="Remove output directory first if it exists.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--video-workers", type=int, default=4, help="Number of parallel ffmpeg stream-copy workers.")
    parser.add_argument("--skip-videos", action="store_true", help="Only write metadata and parquet files.")
    parser.add_argument("--no-validate", action="store_true", help="Skip post-merge LeRobotDataset validation.")
    parser.add_argument("--validation-samples", type=int, default=32, help="Number of output frames to sample-read after merging.")
    parser.add_argument("--validation-video-backend", default="pyav", help="Video backend used for validation reads.")
    parser.add_argument("--image-writer-processes", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--image-writer-threads", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_roots = [Path(p).resolve() for p in args.src_roots]
    base_home = Path(os.environ.get("HF_LEROBOT_HOME", DEFAULT_LEROBOT_HOME))
    dst_root = Path(args.root).resolve() if args.root else (base_home / args.repo_id).resolve()
    try:
        merge_to_v21(
            src_roots=src_roots,
            dst_root=dst_root,
            repo_id=args.repo_id,
            overwrite=args.overwrite,
            max_episodes=args.max_episodes,
            video_workers=args.video_workers,
            skip_videos=args.skip_videos,
            validate=not args.no_validate,
            validation_samples=args.validation_samples,
            validation_video_backend=args.validation_video_backend,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
