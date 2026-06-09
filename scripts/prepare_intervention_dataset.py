#!/usr/bin/env python3
"""Prepare PiperX intervention rollouts for OpenPI training.

The script turns human-intervention rollouts into a cleaned LeRobot v2.1 dataset:

* control-source switch windows are masked out,
* long hold/stall windows are removed,
* action chunks that would cross bad frames are filtered,
* source/control metadata is preserved in sidecar columns, and
* the output keeps the LeRobot v2.1 layout consumed by the existing OpenPI
  dataloader.

It supports two input families:

* LeRobot v2.1 datasets with per-episode parquet/video files.
* PiperX ToolKit simple zarr datasets with ``data`` and ``meta`` groups.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


DEFAULT_LEROBOT_HOME = Path("/root/data/my/piperx/lerobot_datasets")
DEFAULT_CAMERA_NAMES = ("front", "left_wrist", "right_wrist")
DEFAULT_VIDEO_KEYS = tuple(f"observation.images.{name}" for name in DEFAULT_CAMERA_NAMES)
CONTROL_POLICY = 0
CONTROL_INTERVENTION = 1
CONTROL_HOLD = 2
CONTROL_RESET = 3
UNKNOWN_SUCCESS = 255

VECTOR_FEATURES = {
    "observation.state",
    "action",
    "piperx.policy_action",
    "piperx.human_action",
    "piperx.executed_action",
}
SCALAR_FEATURES: dict[str, tuple[str, str]] = {
    "piperx.control_source": ("int64", "control_source"),
    "piperx.train_mask": ("bool", "train_mask"),
    "piperx.stall_mask": ("bool", "stall_mask"),
    "piperx.switch_mask": ("bool", "switch_mask"),
    "piperx.sample_weight": ("float32", "sample_weight"),
    "piperx.value": ("float32", "value"),
    "piperx.advantage": ("float32", "advantage"),
    "piperx.indicator": ("int64", "indicator"),
    "piperx.episode_success": ("int64", "episode_success"),
    "piperx.source_tag": ("int64", "source_tag"),
    "piperx.original_episode_index": ("int64", "original_episode_index"),
    "piperx.segment_index": ("int64", "segment_index"),
    "piperx.copy_index": ("int64", "copy_index"),
}


@dataclasses.dataclass(frozen=True)
class CleanConfig:
    fps: float = 30.0
    action_horizon: int = 60
    drop_before_switch_frames: int = 9
    drop_after_switch_frames: int = 15
    stall_min_frames: int = 12
    stall_state_delta_eps: float = 1e-4
    stall_action_delta_eps: float = 1e-4
    min_segment_frames: int = 75
    keep_policy_frames: bool = False
    keep_success_policy_frames: bool = True
    keep_intervention_frames: bool = True
    trim_tail_for_action_horizon: bool = True
    require_future_chunk_clean: bool = True


@dataclasses.dataclass(frozen=True)
class SourceSpec:
    root: Path
    source_format: Literal["auto", "lerobot-v21", "zarr"] = "auto"
    source_tag: str = "intervention"


@dataclasses.dataclass
class Segment:
    source: SourceSpec
    source_format: Literal["lerobot-v21", "zarr"]
    episode_index: int
    start: int
    end: int
    tasks: tuple[str, ...]
    success: int = UNKNOWN_SUCCESS
    sample_weight: float = 1.0
    value: float = 0.0
    advantage: float = 0.0
    indicator: bool = True
    repeat: int = 1
    segment_index: int = 0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.end - self.start)


@dataclasses.dataclass(frozen=True)
class WriteConfig:
    repo_id: str
    dst_root: Path
    overwrite: bool = False
    skip_videos: bool = False
    video_workers: int = 4
    validate: bool = True
    validation_samples: int = 16
    validation_video_backend: str = "pyav"
    task: str | None = None
    fps: float = 30.0
    action_dim: int = 14
    image_width: int = 640
    image_height: int = 480


def _tmp_root_for(dst_root: Path) -> Path:
    return dst_root.with_name(f".{dst_root.name}.tmp-{os.getpid()}-{int(time.time())}")


def _old_root_for(dst_root: Path) -> Path:
    return dst_root.with_name(f".{dst_root.name}.old-{os.getpid()}-{int(time.time())}")


def _jsonify(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonify(x) for x in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(x) for x in value]
    return value


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(_jsonify(value), indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def _infer_source_format(spec: SourceSpec) -> Literal["lerobot-v21", "zarr"]:
    if spec.source_format != "auto":
        return spec.source_format
    if (spec.root / "meta" / "info.json").is_file() and (spec.root / "data").is_dir():
        return "lerobot-v21"
    if (spec.root / "data").exists() and (spec.root / "meta").exists():
        return "zarr"
    raise ValueError(f"Cannot infer source format for {spec.root}")


def _read_tasks_jsonl(root: Path) -> dict[int, str]:
    path = root / "meta" / "tasks.jsonl"
    tasks: dict[int, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            tasks[int(item.get("task_index", len(tasks)))] = str(item.get("task", ""))
    tasks_parquet = root / "meta" / "tasks.parquet"
    if not tasks and tasks_parquet.is_file():
        df = pd.read_parquet(tasks_parquet)
        for _, row in df.iterrows():
            task_index = int(row.get("task_index", len(tasks)))
            task = str(row.get("task", df.index[0] if len(df.index) else ""))
            tasks[task_index] = task
    return tasks or {0: ""}


def _read_episodes_jsonl(root: Path) -> list[dict[str, Any]]:
    path = root / "meta" / "episodes.jsonl"
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    parquet_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if parquet_files:
        return pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True).to_dict("records")
    raise FileNotFoundError(f"Missing episodes metadata under {root / 'meta'}")


def _episode_task_names(row: dict[str, Any], tasks: dict[int, str]) -> tuple[str, ...]:
    raw_tasks = row.get("tasks")
    if isinstance(raw_tasks, np.ndarray):
        raw_tasks = raw_tasks.tolist()
    if isinstance(raw_tasks, (list, tuple)) and raw_tasks:
        return tuple(str(x) for x in raw_tasks)
    task_index = int(row.get("task_index", 0))
    return (tasks.get(task_index, next(iter(tasks.values()), "")),)


def _source_tag_id(tag: str) -> int:
    known = {"demo": 0, "intervention": 1, "online": 2, "success": 3, "failure": 4}
    return known.get(tag, abs(hash(tag)) % 100_000 + 100)


def _read_lerobot_episode(root: Path, info: dict[str, Any], episode_index: int) -> pd.DataFrame:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    path = root / template.format(episode_chunk=chunk, episode_index=episode_index)
    if not path.is_file():
        matches = sorted((root / "data").rglob(f"episode_{episode_index:06d}.parquet"))
        if not matches:
            raise FileNotFoundError(path)
        path = matches[0]
    return pd.read_parquet(path)


def _find_lerobot_video(root: Path, info: dict[str, Any], episode_index: int, video_key: str) -> Path:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    path = root / template.format(episode_chunk=chunk, video_key=video_key, episode_index=episode_index)
    if path.is_file():
        return path
    matches = sorted((root / "videos").rglob(f"{video_key}/episode_{episode_index:06d}.mp4"))
    if not matches:
        matches = sorted((root / "videos").rglob(f"episode_{episode_index:06d}.mp4"))
    if not matches:
        raise FileNotFoundError(path)
    return matches[0]


def _video_keys_from_info(info: dict[str, Any]) -> list[str]:
    return [k for k, v in info.get("features", {}).items() if isinstance(v, dict) and v.get("dtype") == "video"]


def _as_matrix(series: pd.Series, dim: int | None = None) -> np.ndarray:
    values = series.to_numpy()
    if len(values) == 0:
        return np.zeros((0, dim or 0), dtype=np.float32)
    if isinstance(values[0], (list, tuple, np.ndarray)):
        arr = np.asarray([np.asarray(x, dtype=np.float32) for x in values], dtype=np.float32)
    else:
        arr = np.asarray(values, dtype=np.float32).reshape(len(values), 1)
    if dim is not None and arr.shape[1] > dim:
        arr = arr[:, :dim]
    return arr


def _vector_column(df: pd.DataFrame, candidates: Sequence[str], dim: int | None = None) -> np.ndarray | None:
    for key in candidates:
        if key in df.columns:
            return _as_matrix(df[key], dim=dim)
    return None


def _scalar_column(df: pd.DataFrame, candidates: Sequence[str], default: int | float | bool, dtype: Any) -> np.ndarray:
    for key in candidates:
        if key in df.columns:
            return np.asarray(df[key].to_numpy(), dtype=dtype)
    return np.full(len(df), default, dtype=dtype)


def _infer_control_source(df: pd.DataFrame) -> np.ndarray:
    if "piperx.control_source" in df.columns:
        return np.asarray(df["piperx.control_source"].to_numpy(), dtype=np.int64)
    if "control_source" in df.columns:
        raw = df["control_source"].to_numpy()
        if len(raw) and isinstance(raw[0], str):
            mapping = {
                "policy": CONTROL_POLICY,
                "auto": CONTROL_POLICY,
                "autonomous": CONTROL_POLICY,
                "intervention": CONTROL_INTERVENTION,
                "human": CONTROL_INTERVENTION,
                "teleop": CONTROL_INTERVENTION,
                "hold": CONTROL_HOLD,
                "reset": CONTROL_RESET,
            }
            return np.asarray([mapping.get(str(x).lower(), CONTROL_POLICY) for x in raw], dtype=np.int64)
        return np.asarray(raw, dtype=np.int64)
    for key in ("is_intervention", "intervention", "human_intervention", "piperx.is_intervention"):
        if key in df.columns:
            return np.asarray(df[key].to_numpy(), dtype=bool).astype(np.int64)
    return np.zeros(len(df), dtype=np.int64)


def _infer_success(df: pd.DataFrame, row: dict[str, Any] | None = None) -> int:
    for key in ("piperx.episode_success", "episode_success", "success"):
        if key in df.columns and len(df):
            value = df[key].iloc[-1]
            if not (isinstance(value, float) and math.isnan(value)):
                return int(value)
    if row is not None:
        for key in ("success", "episode_success"):
            if key in row:
                return int(row[key])
    return UNKNOWN_SUCCESS


def _runs(mask: np.ndarray) -> Iterable[tuple[int, int]]:
    start: int | None = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            yield start, idx
            start = None
    if start is not None:
        yield start, len(mask)


def _dilate_true(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    indices = np.flatnonzero(mask)
    for idx in indices:
        lo = max(0, int(idx) - before)
        hi = min(len(mask), int(idx) + after + 1)
        out[lo:hi] = True
    return out


def _mark_long_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    for start, end in _runs(mask):
        if end - start >= min_frames:
            out[start:end] = True
    return out


def _future_clean_mask(base_mask: np.ndarray, horizon: int) -> np.ndarray:
    if horizon <= 1:
        return base_mask.copy()
    bad = (~base_mask).astype(np.int32)
    prefix = np.concatenate([[0], np.cumsum(bad)])
    out = np.zeros_like(base_mask, dtype=bool)
    for idx in range(len(base_mask)):
        hi = min(len(base_mask), idx + horizon)
        out[idx] = (prefix[hi] - prefix[idx]) == 0
    return out


def clean_episode_frame_mask(df: pd.DataFrame, config: CleanConfig) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(df)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, {"control_source": np.zeros(0, dtype=np.int64), "stall": empty, "switch": empty}

    control = _infer_control_source(df)
    state = _vector_column(df, ("observation.state", "state"), dim=14)
    action = _vector_column(df, ("action", "piperx.executed_action", "executed_action"), dim=14)

    moving = np.ones(n, dtype=bool)
    if state is not None and len(state) > 1:
        state_delta = np.zeros(n, dtype=np.float32)
        state_delta[1:] = np.linalg.norm(np.diff(state, axis=0), axis=1)
        moving &= state_delta > config.stall_state_delta_eps
    if action is not None and len(action) > 1:
        action_delta = np.zeros(n, dtype=np.float32)
        action_delta[1:] = np.linalg.norm(np.diff(action, axis=0), axis=1)
        moving &= action_delta > config.stall_action_delta_eps

    stall_candidates = ~moving
    stall = _mark_long_runs(stall_candidates, config.stall_min_frames)
    explicit_hold = np.isin(control, [CONTROL_HOLD, CONTROL_RESET])
    stall |= explicit_hold

    switches = np.zeros(n, dtype=bool)
    switches[1:] = control[1:] != control[:-1]
    switch_mask = _dilate_true(switches, config.drop_before_switch_frames, config.drop_after_switch_frames)

    keep_source = np.zeros(n, dtype=bool)
    if config.keep_intervention_frames:
        keep_source |= control == CONTROL_INTERVENTION
    if config.keep_policy_frames:
        keep_source |= control == CONTROL_POLICY
    if config.keep_success_policy_frames and _infer_success(df) == 1:
        keep_source |= control == CONTROL_POLICY

    base_mask = keep_source & ~stall & ~switch_mask
    if config.require_future_chunk_clean:
        base_mask &= _future_clean_mask(base_mask, config.action_horizon)
    if config.trim_tail_for_action_horizon and len(base_mask) >= config.action_horizon:
        base_mask[-(config.action_horizon - 1) :] = False

    return base_mask, {"control_source": control, "stall": stall, "switch": switch_mask}


def _clip_segments_from_mask(mask: np.ndarray, min_segment_frames: int) -> list[tuple[int, int]]:
    return [(start, end) for start, end in _runs(mask) if end - start >= min_segment_frames]


def collect_lerobot_segments(spec: SourceSpec, config: CleanConfig, max_episodes: int | None = None) -> list[Segment]:
    info = _read_json(spec.root / "meta" / "info.json")
    tasks = _read_tasks_jsonl(spec.root)
    episodes = _read_episodes_jsonl(spec.root)
    segments: list[Segment] = []
    for row in tqdm(episodes[:max_episodes], desc=f"scan {spec.root.name}"):
        episode_index = int(row["episode_index"])
        df = _read_lerobot_episode(spec.root, info, episode_index)
        mask, _ = clean_episode_frame_mask(df, config)
        success = _infer_success(df, row)
        for start, end in _clip_segments_from_mask(mask, config.min_segment_frames):
            segments.append(
                Segment(
                    source=spec,
                    source_format="lerobot-v21",
                    episode_index=episode_index,
                    start=start,
                    end=end,
                    tasks=_episode_task_names(row, tasks),
                    success=success,
                )
            )
    return segments


def _open_zarr_root(root: Path) -> Any:
    try:
        import zarr
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("zarr is required for zarr intervention inputs") from exc
    try:
        return zarr.open(str(root), mode="r", zarr_format=2)
    except TypeError:
        return zarr.open(str(root), mode="r")


def _zarr_episode_ranges(data: Any, meta: Any, max_episodes: int | None = None) -> list[tuple[int, int, int]]:
    if "episode_ends" in meta and int(meta["episode_ends"].shape[0]) > 0:
        ends = list(map(int, meta["episode_ends"][:]))
        ranges: list[tuple[int, int, int]] = []
        start = 0
        for ep, end in enumerate(ends):
            ranges.append((ep, start, end))
            start = end
        return ranges[:max_episodes]
    if "episode" not in data:
        n = int(next(iter(data.values())).shape[0])
        return [(0, 0, n)]
    episode = np.asarray(data["episode"][:], dtype=np.int64)
    ranges = []
    for ep in np.unique(episode):
        idx = np.flatnonzero(episode == ep)
        ranges.append((int(ep), int(idx[0]), int(idx[-1]) + 1))
    return ranges[:max_episodes]


def _zarr_vec(data: Any, keys: Sequence[str], start: int, end: int) -> np.ndarray | None:
    for key in keys:
        if key in data:
            return np.asarray(data[key][start:end], dtype=np.float32)
    return None


def _zarr_concat(data: Any, left_keys: Sequence[str], right_keys: Sequence[str], start: int, end: int) -> np.ndarray | None:
    left = _zarr_vec(data, left_keys, start, end)
    right = _zarr_vec(data, right_keys, start, end)
    if left is None or right is None:
        return None
    return np.concatenate([left, right], axis=-1)


def zarr_episode_dataframe(data: Any, meta: Any, ep: int, start: int, end: int, config: CleanConfig) -> pd.DataFrame:
    state = _zarr_vec(data, ("observation.state", "state"), start, end)
    if state is None:
        state = _zarr_concat(data, ("left_joint_pos",), ("right_joint_pos",), start, end)
    action = _zarr_vec(data, ("action", "executed_action"), start, end)
    if action is None:
        action = _zarr_concat(
            data,
            ("executed_action_left", "human_action_left", "action_left"),
            ("executed_action_right", "human_action_right", "action_right"),
            start,
            end,
        )
    if state is None or action is None:
        raise KeyError("zarr input must contain state/action arrays or left/right joint/action arrays")

    n = end - start
    if "timestamp" in data:
        timestamp = np.asarray(data["timestamp"][start:end], dtype=np.float32)
        timestamp = timestamp - float(timestamp[0])
    else:
        timestamp = np.arange(n, dtype=np.float32) / float(config.fps)
    if "control_source" in data:
        control = np.asarray(data["control_source"][start:end], dtype=np.int64)
    elif "is_intervention" in data:
        control = np.asarray(data["is_intervention"][start:end], dtype=bool).astype(np.int64)
    else:
        control = np.zeros(n, dtype=np.int64)
    success = int(np.asarray(data["success"][-1]).item()) if "success" in data else UNKNOWN_SUCCESS

    df = pd.DataFrame(
        {
            "observation.state": [x.astype(np.float32) for x in state],
            "action": [x.astype(np.float32) for x in action],
            "timestamp": timestamp.astype(np.float32),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, ep, dtype=np.int64),
            "index": np.arange(start, end, dtype=np.int64),
            "task_index": np.zeros(n, dtype=np.int64),
            "piperx.control_source": control,
            "piperx.episode_success": np.full(n, success, dtype=np.int64),
        }
    )
    for out_key, names in {
        "piperx.policy_action": ("policy_action",),
        "piperx.human_action": ("human_action",),
        "piperx.executed_action": ("executed_action",),
    }.items():
        value = _zarr_vec(data, names, start, end)
        if value is None:
            value = _zarr_concat(data, (f"{names[0]}_left",), (f"{names[0]}_right",), start, end)
        if value is not None:
            df[out_key] = [x.astype(np.float32) for x in value]
    return df


def collect_zarr_segments(spec: SourceSpec, config: CleanConfig, max_episodes: int | None = None) -> list[Segment]:
    root = _open_zarr_root(spec.root)
    data = root["data"]
    meta = root["meta"]
    config_attr = json.loads(meta.attrs.get("config", "{}")) if hasattr(meta, "attrs") else {}
    task = str(config_attr.get("task", ""))
    segments: list[Segment] = []
    for ep, start, end in tqdm(_zarr_episode_ranges(data, meta, max_episodes), desc=f"scan {spec.root.name}"):
        df = zarr_episode_dataframe(data, meta, ep, start, end, config)
        mask, _ = clean_episode_frame_mask(df, config)
        success = _infer_success(df)
        for rel_start, rel_end in _clip_segments_from_mask(mask, config.min_segment_frames):
            segments.append(
                Segment(
                    source=spec,
                    source_format="zarr",
                    episode_index=ep,
                    start=start + rel_start,
                    end=start + rel_end,
                    tasks=(task,),
                    success=success,
                )
            )
    return segments


def collect_segments(
    sources: Sequence[SourceSpec],
    config: CleanConfig,
    *,
    max_episodes_per_source: int | None = None,
) -> list[Segment]:
    segments: list[Segment] = []
    segment_index = 0
    for spec in sources:
        source_config = config
        if spec.source_tag.lower() == "demo":
            source_config = dataclasses.replace(
                config,
                keep_policy_frames=True,
                keep_success_policy_frames=True,
                keep_intervention_frames=True,
            )
        source_format = _infer_source_format(spec)
        if source_format == "lerobot-v21":
            new_segments = collect_lerobot_segments(spec, source_config, max_episodes_per_source)
        else:
            new_segments = collect_zarr_segments(spec, source_config, max_episodes_per_source)
        for segment in new_segments:
            segment.segment_index = segment_index
            segment_index += 1
        segments.extend(new_segments)
    return segments


def _first_source_info(segments: Sequence[Segment], write_config: WriteConfig) -> dict[str, Any]:
    for segment in segments:
        if segment.source_format == "lerobot-v21":
            return _read_json(segment.source.root / "meta" / "info.json")
    return _zarr_info_template(write_config)


def _zarr_info_template(write_config: WriteConfig) -> dict[str, Any]:
    video_info = {
        "video.height": write_config.image_height,
        "video.width": write_config.image_width,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": int(write_config.fps),
        "video.channels": 3,
        "has_audio": False,
    }
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [write_config.action_dim], "names": ["state"]},
        "action": {"dtype": "float32", "shape": [write_config.action_dim], "names": ["action"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for name in DEFAULT_CAMERA_NAMES:
        features[f"observation.images.{name}"] = {
            "dtype": "video",
            "shape": [write_config.image_height, write_config.image_width, 3],
            "names": ["height", "width", "channel"],
            "info": video_info,
        }
    return {
        "codebase_version": "v2.1",
        "robot_type": "piperx_bimanual",
        "fps": int(write_config.fps),
        "features": features,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
    }


def _augment_features(info: dict[str, Any], action_dim: int) -> dict[str, Any]:
    out = dict(info)
    features = dict(out.get("features", {}))
    for key in VECTOR_FEATURES:
        if key not in features:
            features[key] = {"dtype": "float32", "shape": [action_dim], "names": [key.split(".")[-1]]}
    for key, (dtype, name) in SCALAR_FEATURES.items():
        if key not in features:
            features[key] = {"dtype": dtype, "shape": [1], "names": [name]}
    out["features"] = features
    return out


def _episode_stats(df: pd.DataFrame, feature_keys: Sequence[str]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for key in feature_keys:
        if key not in df.columns or key.startswith("observation.images."):
            continue
        try:
            values = _as_matrix(df[key])
        except Exception:
            continue
        if values.size == 0:
            continue
        stats[key] = {
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0).tolist(),
            "count": [int(values.shape[0])] * int(values.shape[1]),
        }
    return stats


def _load_segment_dataframe(segment: Segment, clean_config: CleanConfig) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    if segment.source_format == "lerobot-v21":
        info = _read_json(segment.source.root / "meta" / "info.json")
        df = _read_lerobot_episode(segment.source.root, info, segment.episode_index)
        mask, masks = clean_episode_frame_mask(df, clean_config)
        return df.iloc[segment.start : segment.end].copy(), {k: v[segment.start : segment.end] for k, v in masks.items()} | {
            "train": mask[segment.start : segment.end]
        }
    root = _open_zarr_root(segment.source.root)
    df = zarr_episode_dataframe(root["data"], root["meta"], segment.episode_index, segment.start, segment.end, clean_config)
    mask, masks = clean_episode_frame_mask(df, clean_config)
    return df.copy(), masks | {"train": mask}


def _prepare_output_frame(
    df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    *,
    global_ep: int,
    global_frame: int,
    segment: Segment,
    copy_index: int,
    source_tag_id: int,
    fps: float,
) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    out["timestamp"] = (np.arange(n, dtype=np.float32) / float(fps)).astype(np.float32)
    out["frame_index"] = np.arange(n, dtype=np.int64)
    out["episode_index"] = np.full(n, global_ep, dtype=np.int64)
    out["index"] = np.arange(global_frame, global_frame + n, dtype=np.int64)
    if "task_index" not in out.columns:
        out["task_index"] = np.zeros(n, dtype=np.int64)

    control = masks.get("control_source")
    if control is None:
        control = _infer_control_source(out)
    out["piperx.control_source"] = np.asarray(control, dtype=np.int64)
    out["piperx.train_mask"] = np.asarray(masks.get("train", np.ones(n, dtype=bool)), dtype=bool)
    out["piperx.stall_mask"] = np.asarray(masks.get("stall", np.zeros(n, dtype=bool)), dtype=bool)
    out["piperx.switch_mask"] = np.asarray(masks.get("switch", np.zeros(n, dtype=bool)), dtype=bool)
    out["piperx.sample_weight"] = np.full(n, float(segment.sample_weight), dtype=np.float32)
    out["piperx.value"] = np.full(n, float(segment.value), dtype=np.float32)
    out["piperx.advantage"] = np.full(n, float(segment.advantage), dtype=np.float32)
    out["piperx.indicator"] = np.full(n, 1 if segment.indicator else 0, dtype=np.int64)
    out["piperx.episode_success"] = np.full(n, int(segment.success), dtype=np.int64)
    out["piperx.source_tag"] = np.full(n, source_tag_id, dtype=np.int64)
    out["piperx.original_episode_index"] = np.full(n, int(segment.episode_index), dtype=np.int64)
    out["piperx.segment_index"] = np.full(n, int(segment.segment_index), dtype=np.int64)
    out["piperx.copy_index"] = np.full(n, int(copy_index), dtype=np.int64)
    return out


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


def _write_frames_ffmpeg(ffmpeg: str, frames: np.ndarray, dst: Path, fps: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if frames.ndim != 4:
        raise ValueError(f"Expected video frames with shape (T,H,W,C) or (T,C,H,W), got {frames.shape}")
    if frames.shape[1] == 3:
        frames = np.moveaxis(frames, 1, -1)
    frames = np.asarray(frames, dtype=np.uint8)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    if tmp.exists():
        tmp.unlink()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {dst}")
    tmp.replace(dst)


def _zarr_video_jobs(segment: Segment, dst_video: Path, video_key: str) -> Callable[[str], None]:
    camera = video_key.split(".")[-1]

    def run(ffmpeg: str) -> None:
        root = _open_zarr_root(segment.source.root)
        data = root["data"]
        key = f"rgb_{camera}"
        if key not in data:
            raise FileNotFoundError(f"{segment.source.root}: missing zarr video array {key}")
        frames = np.asarray(data[key][segment.start : segment.end])
        _write_frames_ffmpeg(ffmpeg, frames, dst_video, fps=30.0)

    return run


def _validate_output_dataset(dst_root: Path, repo_id: str, samples: int, video_backend: str) -> None:
    info = _read_json(dst_root / "meta" / "info.json")
    total_frames = int(info["total_frames"])
    total_episodes = int(info["total_episodes"])
    if total_frames <= 0 or total_episodes <= 0 or samples <= 0:
        return
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=dst_root, video_backend=video_backend)
    if len(dataset) != total_frames:
        raise ValueError(f"LeRobotDataset length mismatch: {len(dataset)} != {total_frames}")
    sample_indices = sorted({0, total_frames - 1, *(range(0, total_frames, max(1, total_frames // samples)))})[:samples]
    for idx in sample_indices:
        item = dataset[idx]
        if int(item["episode_index"]) < 0:
            raise ValueError(f"bad episode index at sample {idx}")
    print(f"Validation OK: sampled {len(sample_indices)} frames from {dst_root}")


def write_segments(segments: Sequence[Segment], clean_config: CleanConfig, write_config: WriteConfig) -> None:
    if not segments:
        raise ValueError("No cleaned segments to write.")
    if write_config.dst_root.exists() and not write_config.overwrite:
        raise FileExistsError(f"Output exists: {write_config.dst_root}. Pass --overwrite to replace it.")

    work_root = _tmp_root_for(write_config.dst_root)
    old_root: Path | None = None
    if work_root.exists():
        shutil.rmtree(work_root)
    (work_root / "meta").mkdir(parents=True)
    (work_root / "data" / "chunk-000").mkdir(parents=True)

    first_info = _augment_features(_first_source_info(segments, write_config), write_config.action_dim)
    video_keys = _video_keys_from_info(first_info)
    for key in video_keys:
        (work_root / "videos" / "chunk-000" / key).mkdir(parents=True, exist_ok=True)

    task_names: list[str] = []
    for segment in segments:
        tasks = tuple(t for t in segment.tasks if t) or ((write_config.task or ""),)
        for task in tasks:
            if task not in task_names:
                task_names.append(task)
    if not task_names:
        task_names = [write_config.task or ""]
    with (work_root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for task_index, task in enumerate(task_names):
            f.write(json.dumps({"task_index": task_index, "task": task}, ensure_ascii=False) + "\n")

    video_jobs: list[tuple[str, Path, Path, float, float] | tuple[str, Callable[[str], None]]] = []
    global_ep = 0
    global_frame = 0
    manifest: list[dict[str, Any]] = []
    feature_keys = list(first_info.get("features", {}))

    with (work_root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f_ep, (
        work_root / "meta" / "episodes_stats.jsonl"
    ).open("w", encoding="utf-8") as f_stats:
        for segment in tqdm(segments, desc="write parquet"):
            source_tag_id = _source_tag_id(segment.source.source_tag)
            for copy_index in range(max(1, int(segment.repeat))):
                raw_df, masks = _load_segment_dataframe(segment, clean_config)
                out = _prepare_output_frame(
                    raw_df,
                    masks,
                    global_ep=global_ep,
                    global_frame=global_frame,
                    segment=segment,
                    copy_index=copy_index,
                    source_tag_id=source_tag_id,
                    fps=write_config.fps,
                )
                tasks = tuple(t for t in segment.tasks if t) or (write_config.task or "",)
                out["task_index"] = np.full(len(out), task_names.index(tasks[0]), dtype=np.int64)
                pq.write_table(
                    pa.Table.from_pandas(out, preserve_index=False),
                    work_root / "data" / "chunk-000" / f"episode_{global_ep:06d}.parquet",
                )
                f_ep.write(
                    json.dumps(
                        {
                            "episode_index": global_ep,
                            "tasks": list(tasks),
                            "length": len(out),
                            "episode_success": int(segment.success),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f_stats.write(
                    json.dumps({"episode_index": global_ep, "stats": _episode_stats(out, feature_keys)}, ensure_ascii=False)
                    + "\n"
                )
                manifest.append(
                    {
                        "output_episode_index": global_ep,
                        "source_root": str(segment.source.root),
                        "source_format": segment.source_format,
                        "source_tag": segment.source.source_tag,
                        "source_episode_index": segment.episode_index,
                        "start": segment.start,
                        "end": segment.end,
                        "length": segment.length,
                        "copy_index": copy_index,
                        "sample_weight": segment.sample_weight,
                        "value": segment.value,
                        "advantage": segment.advantage,
                        "indicator": segment.indicator,
                        "success": segment.success,
                    }
                )

                if not write_config.skip_videos:
                    if segment.source_format == "lerobot-v21":
                        info = _read_json(segment.source.root / "meta" / "info.json")
                        source_df = _read_lerobot_episode(segment.source.root, info, segment.episode_index)
                        src_start_ts = float(source_df["timestamp"].iloc[segment.start])
                        src_end_ts = float(source_df["timestamp"].iloc[segment.end - 1]) + 1.0 / write_config.fps
                        for key in video_keys:
                            src_video = _find_lerobot_video(segment.source.root, info, segment.episode_index, key)
                            dst_video = work_root / "videos" / "chunk-000" / key / f"episode_{global_ep:06d}.mp4"
                            video_jobs.append(("clip", src_video, dst_video, src_start_ts, src_end_ts))
                    else:
                        for key in video_keys:
                            dst_video = work_root / "videos" / "chunk-000" / key / f"episode_{global_ep:06d}.mp4"
                            video_jobs.append(("zarr", _zarr_video_jobs(segment, dst_video, key)))

                global_frame += len(out)
                global_ep += 1

    info = dict(first_info)
    info["repo_id"] = write_config.repo_id
    info["codebase_version"] = "v2.1"
    info["total_episodes"] = global_ep
    info["total_frames"] = global_frame
    info["total_tasks"] = len(task_names)
    info["total_videos"] = 0 if write_config.skip_videos else global_ep * len(video_keys)
    info["total_chunks"] = 1
    info["chunks_size"] = max(1000, global_ep)
    info["splits"] = {"train": f"0:{global_ep}"}
    info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    _write_json(work_root / "meta" / "info.json", info)
    (work_root / "meta" / "piperx_intervention_manifest.jsonl").write_text(
        "".join(json.dumps(_jsonify(item), ensure_ascii=False) + "\n" for item in manifest),
        encoding="utf-8",
    )

    if write_config.skip_videos:
        print("Skipped video writing (--skip-videos).")
    else:
        ffmpeg = _find_ffmpeg()
        with ThreadPoolExecutor(max_workers=max(1, write_config.video_workers)) as pool:
            futures = []
            for job in video_jobs:
                if job[0] == "clip":
                    _, src, dst, start_s, end_s = job
                    futures.append(pool.submit(_extract_clip, ffmpeg, src, dst, start_s, end_s))
                else:
                    _, fn = job
                    futures.append(pool.submit(fn, ffmpeg))
            for future in tqdm(as_completed(futures), total=len(futures), desc="videos"):
                future.result()

    try:
        if write_config.validate:
            _validate_output_dataset(
                work_root, write_config.repo_id, write_config.validation_samples, write_config.validation_video_backend
            )
        if write_config.dst_root.exists():
            old_root = _old_root_for(write_config.dst_root)
            write_config.dst_root.rename(old_root)
        work_root.rename(write_config.dst_root)
        if old_root is not None:
            shutil.rmtree(old_root)
        print(f"Published: {write_config.dst_root}")
        print(f"episodes={global_ep} frames={global_frame} videos={0 if write_config.skip_videos else len(video_jobs)}")
    except Exception:
        print(f"[ERROR] Prepare failed. Incomplete output left at: {work_root}", file=sys.stderr)
        if old_root is not None and not write_config.dst_root.exists():
            old_root.rename(write_config.dst_root)
        raise


def _parse_source(value: str, source_format: str, source_tag: str) -> SourceSpec:
    if "::" in value:
        path, tag = value.split("::", 1)
    else:
        path, tag = value, source_tag
    return SourceSpec(root=Path(path).expanduser().resolve(), source_format=source_format, source_tag=tag)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean PiperX intervention data and publish a LeRobot v2.1 dataset.")
    parser.add_argument("--src-roots", nargs="+", required=True, help="Input roots. Use PATH::tag to override source tag.")
    parser.add_argument("--source-format", choices=["auto", "lerobot-v21", "zarr"], default="auto")
    parser.add_argument("--source-tag", default="intervention")
    parser.add_argument("--repo-id", required=True, help="Output repo id under HF_LEROBOT_HOME, e.g. ruio248/fold_towel_dagger_r1")
    parser.add_argument("--root", default=None, help="Explicit output root. Defaults to HF_LEROBOT_HOME/repo_id.")
    parser.add_argument("--task", default=None, help="Fallback task text for zarr inputs.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--action-horizon", type=int, default=60)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--drop-before-switch-frames", type=int, default=9)
    parser.add_argument("--drop-after-switch-frames", type=int, default=15)
    parser.add_argument("--stall-min-frames", type=int, default=12)
    parser.add_argument("--stall-state-delta-eps", type=float, default=1e-4)
    parser.add_argument("--stall-action-delta-eps", type=float, default=1e-4)
    parser.add_argument("--min-segment-frames", type=int, default=75)
    parser.add_argument("--keep-policy-frames", action="store_true")
    parser.add_argument("--no-keep-success-policy-frames", action="store_true")
    parser.add_argument("--no-keep-intervention-frames", action="store_true")
    parser.add_argument("--no-trim-tail-for-action-horizon", action="store_true")
    parser.add_argument("--no-require-future-chunk-clean", action="store_true")
    parser.add_argument("--max-episodes-per-source", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--video-workers", type=int, default=4)
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--validation-video-backend", default="pyav")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clean_config = CleanConfig(
        fps=args.fps,
        action_horizon=args.action_horizon,
        drop_before_switch_frames=args.drop_before_switch_frames,
        drop_after_switch_frames=args.drop_after_switch_frames,
        stall_min_frames=args.stall_min_frames,
        stall_state_delta_eps=args.stall_state_delta_eps,
        stall_action_delta_eps=args.stall_action_delta_eps,
        min_segment_frames=args.min_segment_frames,
        keep_policy_frames=args.keep_policy_frames,
        keep_success_policy_frames=not args.no_keep_success_policy_frames,
        keep_intervention_frames=not args.no_keep_intervention_frames,
        trim_tail_for_action_horizon=not args.no_trim_tail_for_action_horizon,
        require_future_chunk_clean=not args.no_require_future_chunk_clean,
    )
    sources = [_parse_source(value, args.source_format, args.source_tag) for value in args.src_roots]
    segments = collect_segments(sources, clean_config, max_episodes_per_source=args.max_episodes_per_source)
    total_frames = sum(segment.length * max(1, int(segment.repeat)) for segment in segments)
    print(f"Clean segments: {len(segments)}")
    print(f"Clean frames: {total_frames}")
    by_tag: dict[str, int] = {}
    for segment in segments:
        by_tag[segment.source.source_tag] = by_tag.get(segment.source.source_tag, 0) + segment.length
    print("Frames by source tag:", json.dumps(by_tag, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    base_home = Path(os.environ.get("HF_LEROBOT_HOME", DEFAULT_LEROBOT_HOME))
    dst_root = Path(args.root).expanduser().resolve() if args.root else (base_home / args.repo_id).resolve()
    write_segments(
        segments,
        clean_config,
        WriteConfig(
            repo_id=args.repo_id,
            dst_root=dst_root,
            overwrite=args.overwrite,
            skip_videos=args.skip_videos,
            video_workers=args.video_workers,
            validate=not args.no_validate,
            validation_samples=args.validation_samples,
            validation_video_backend=args.validation_video_backend,
            task=args.task,
            fps=args.fps,
            action_dim=args.action_dim,
        ),
    )


if __name__ == "__main__":
    main()
