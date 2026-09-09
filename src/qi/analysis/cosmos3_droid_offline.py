"""Deterministic, shard-efficient sampling for Cosmos3-DROID offline evals."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq


IMAGE_KEYS = (
    "observation.image.wrist_image_left",
    "observation.image.exterior_image_1_left",
    "observation.image.exterior_image_2_left",
)


def load_episode_metadata(meta_root: Path) -> list[dict]:
    columns = [
        "episode_index",
        "episode_id",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
    ]
    for key in IMAGE_KEYS:
        columns.extend(
            (
                f"videos/{key}/chunk_index",
                f"videos/{key}/file_index",
                f"videos/{key}/from_timestamp",
                f"videos/{key}/to_timestamp",
            )
        )
    rows: list[dict] = []
    for path in sorted((meta_root / "episodes").glob("chunk-*/*.parquet")):
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    if not rows:
        raise FileNotFoundError(f"no episode metadata under {meta_root}")
    return rows


def institution(episode: dict) -> str:
    return str(episode["episode_id"]).split("/", 1)[0]


def data_path(episode: dict, split: str = "success") -> str:
    return (
        f"{split}/data/chunk-{int(episode['data/chunk_index']):03d}/"
        f"file-{int(episode['data/file_index']):03d}.parquet"
    )


def video_path(episode: dict, key: str, split: str = "success") -> str:
    return (
        f"{split}/videos/{key}/"
        f"chunk-{int(episode[f'videos/{key}/chunk_index']):03d}/"
        f"file-{int(episode[f'videos/{key}/file_index']):03d}.mp4"
    )


def episode_shards(episode: dict, split: str = "success") -> frozenset[str]:
    return frozenset(
        [data_path(episode, split)]
        + [video_path(episode, key, split) for key in IMAGE_KEYS]
    )


def _stable_tiebreak(seed: int, institution_name: str, start: int) -> str:
    return hashlib.sha256(
        f"{seed}:{institution_name}:{start}".encode("utf-8")
    ).hexdigest()


def _best_contiguous_window(
    episodes: list[dict], quota: int, seed: int, institution_name: str
) -> list[dict]:
    if len(episodes) < quota:
        raise ValueError(
            f"institution {institution_name} has {len(episodes)} eligible episodes, "
            f"fewer than quota {quota}"
        )
    best: tuple[tuple[int, str], list[dict]] | None = None
    for start in range(len(episodes) - quota + 1):
        window = episodes[start : start + quota]
        shard_count = len(set().union(*(episode_shards(row) for row in window)))
        score = (shard_count, _stable_tiebreak(seed, institution_name, start))
        if best is None or score < best[0]:
            best = (score, window)
    assert best is not None
    return list(best[1])


def select_balanced_episodes(
    episodes: Iterable[dict],
    *,
    count: int = 500,
    seed: int = 42,
    action_horizon: int = 32,
) -> list[dict]:
    """Balance institutions and minimize files via contiguous episode windows."""

    eligible = [
        row
        for row in episodes
        if int(row["length"]) >= action_horizon
        and any(
            part.strip()
            for task in list(row.get("tasks") or [])
            for part in str(task).split(" | ")
        )
    ]
    by_institution: dict[str, list[dict]] = {}
    for row in eligible:
        by_institution.setdefault(institution(row), []).append(row)
    names = sorted(by_institution)
    if not names:
        raise ValueError("no eligible episodes")
    base, extra = divmod(count, len(names))
    selected: list[dict] = []
    for index, name in enumerate(names):
        quota = base + int(index < extra)
        if quota == 0:
            continue
        candidates = sorted(
            by_institution[name], key=lambda row: int(row["episode_index"])
        )
        selected.extend(_best_contiguous_window(candidates, quota, seed, name))
    selected.sort(key=lambda row: int(row["episode_index"]))
    if len(selected) != count:
        raise RuntimeError(f"selected {len(selected)} episodes, expected {count}")
    if len({int(row["episode_index"]) for row in selected}) != count:
        raise RuntimeError("selected episode indices are not unique")
    return selected


def select_frame_offset(
    episode: dict, *, seed: int = 42, action_horizon: int = 32
) -> int:
    """Choose a deterministic valid point in the central 60% of an episode."""

    max_start = int(episode["length"]) - action_horizon
    if max_start < 0:
        raise ValueError("episode is shorter than the action horizon")
    low = int(round(0.2 * max_start))
    high = int(round(0.8 * max_start))
    digest = hashlib.sha256(
        f"{seed}:{episode['episode_id']}".encode("utf-8")
    ).digest()
    return low + int.from_bytes(digest[:8], "little") % (high - low + 1)


def prompt_variants(episode: dict) -> list[str]:
    tasks = list(episode.get("tasks") or [])
    raw = str(tasks[0]) if tasks else ""
    variants = [part.strip() for part in raw.split(" | ") if part.strip()]
    if not variants:
        raise ValueError(f"episode {episode['episode_index']} has no task text")
    return variants


def select_prompt(episode: dict, *, seed: int = 42) -> str:
    variants = prompt_variants(episode)
    digest = hashlib.sha256(
        f"prompt:{seed}:{episode['episode_id']}".encode("utf-8")
    ).digest()
    return variants[int.from_bytes(digest[:8], "little") % len(variants)]


def build_sample_manifest(
    episodes: Iterable[dict],
    *,
    seed: int = 42,
    action_horizon: int = 32,
    fps: float = 15.0,
) -> dict:
    samples = []
    for row in episodes:
        offset = select_frame_offset(
            row, seed=seed, action_horizon=action_horizon
        )
        video_files = {key: video_path(row, key) for key in IMAGE_KEYS}
        video_timestamps = {
            key: float(row[f"videos/{key}/from_timestamp"]) + offset / fps
            for key in IMAGE_KEYS
        }
        episode_index = int(row["episode_index"])
        samples.append(
            {
                "sample_id": f"episode_{episode_index:06d}",
                "episode_index": episode_index,
                "episode_id": str(row["episode_id"]),
                "institution": institution(row),
                "task": select_prompt(row, seed=seed),
                "task_variants": prompt_variants(row),
                "frame_offset": offset,
                "episode_length": int(row["length"]),
                "data_file": data_path(row),
                "video_files": video_files,
                "video_timestamps": video_timestamps,
                "cache_file": f"cache/episode_{episode_index:06d}.npz",
            }
        )
    required = sorted(
        {
            path
            for sample in samples
            for path in [
                sample["data_file"],
                *sample["video_files"].values(),
            ]
        }
    )
    digest = hashlib.sha256(
        json.dumps(samples, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 1,
        "dataset": "nvidia/Cosmos3-DROID",
        "split": "success",
        "seed": seed,
        "fps": fps,
        "action_horizon": action_horizon,
        "sample_count": len(samples),
        "institution_counts": dict(
            sorted(Counter(sample["institution"] for sample in samples).items())
        ),
        "required_files": required,
        "required_file_count": len(required),
        "samples_sha256": digest,
        "samples": samples,
    }


__all__ = [
    "IMAGE_KEYS",
    "build_sample_manifest",
    "data_path",
    "episode_shards",
    "institution",
    "load_episode_metadata",
    "prompt_variants",
    "select_balanced_episodes",
    "select_frame_offset",
    "select_prompt",
    "video_path",
]
