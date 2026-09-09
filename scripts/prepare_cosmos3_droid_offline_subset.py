#!/usr/bin/env python3
"""Prepare a compact 500-episode Cosmos3-DROID offline evaluation cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "src"))

from qi.analysis.cosmos3_droid_offline import (  # noqa: E402
    IMAGE_KEYS,
    build_sample_manifest,
    load_episode_metadata,
    select_balanced_episodes,
)


DEFAULT_ROOT = Path("/mnt/others/datasets/Cosmos3-DROID-offline-500")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--repo-id", default="nvidia/Cosmos3-DROID")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument(
        "--stage",
        choices=("manifest", "download", "materialize", "all"),
        default="all",
    )
    parser.add_argument(
        "--video-backend", choices=("pyav", "torchcodec"), default="pyav"
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def download_metadata(repo_id: str, root: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=root,
        allow_patterns=["README.md", "success/meta/*", "success/meta/**/*"],
    )


def create_manifest(args: argparse.Namespace) -> dict:
    download_metadata(args.repo_id, args.root)
    rows = load_episode_metadata(args.root / "success/meta")
    selected = select_balanced_episodes(
        rows,
        count=args.count,
        seed=args.seed,
        action_horizon=args.action_horizon,
    )
    manifest = build_sample_manifest(
        selected,
        seed=args.seed,
        action_horizon=args.action_horizon,
        fps=args.fps,
    )
    manifest["repo_id"] = args.repo_id
    write_json_atomic(args.root / "manifest.json", manifest)
    return manifest


def read_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def remote_size(repo_id: str, paths: list[str]) -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    total = 0
    for start in range(0, len(paths), 100):
        info = api.get_paths_info(
            repo_id,
            paths[start : start + 100],
            repo_type="dataset",
        )
        total += sum(int(item.size or 0) for item in info)
    return total


def download_required_files(args: argparse.Namespace, manifest: dict) -> None:
    from huggingface_hub import snapshot_download

    paths = list(manifest["required_files"])
    size = remote_size(args.repo_id, paths)
    print(
        f"downloading {len(paths)} exact shards ({size / 2**30:.2f} GiB)",
        flush=True,
    )
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=args.root,
        allow_patterns=paths,
    )
    missing = [path for path in paths if not (args.root / path).is_file()]
    if missing:
        raise RuntimeError(f"download left {len(missing)} files missing: {missing[:5]}")
    manifest["required_size_bytes"] = size
    write_json_atomic(args.root / "manifest.json", manifest)


def _decode_frame(path: Path, timestamp: float, fps: float, backend: str) -> np.ndarray:
    from lerobot.datasets.video_utils import decode_video_frames

    frames = decode_video_frames(
        path,
        [float(timestamp)],
        tolerance_s=0.5 / fps + 1e-4,
        backend=backend,
    )
    if tuple(frames.shape[:2]) != (1, 3):
        raise RuntimeError(f"unexpected decoded frame shape {tuple(frames.shape)} from {path}")
    frame = frames[0].permute(1, 2, 0).cpu().numpy()
    if np.issubdtype(frame.dtype, np.floating):
        frame = np.rint(np.clip(frame, 0.0, 1.0) * 255.0)
    return np.ascontiguousarray(frame.astype(np.uint8))


def _column_matrix(table, key: str, dtype=np.float32) -> np.ndarray:
    return np.asarray(table[key].to_pylist(), dtype=dtype)


def _cache_valid(path: Path, horizon: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as data:
            return (
                data["joint_position"].shape == (7,)
                and data["gripper_position"].shape == (1,)
                and data["gt_action"].shape == (horizon, 8)
                and all(data[key].shape[-1] == 3 for key in IMAGE_KEYS)
            )
    except Exception:
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def materialize(args: argparse.Namespace, manifest: dict) -> None:
    by_data_file: dict[str, list[dict]] = defaultdict(list)
    for sample in manifest["samples"]:
        by_data_file[sample["data_file"]].append(sample)
    completed = 0
    for relative_data, samples in sorted(by_data_file.items()):
        table = pq.read_table(args.root / relative_data)
        for sample in samples:
            cache_path = args.root / sample["cache_file"]
            if not args.force and _cache_valid(cache_path, args.action_horizon):
                sample["cache_sha256"] = _sha256(cache_path)
                completed += 1
                continue
            episode_index = int(sample["episode_index"])
            episode = table.filter(pc.equal(table["episode_index"], episode_index))
            episode = episode.sort_by("frame_index")
            offset = int(sample["frame_offset"])
            stop = offset + args.action_horizon
            if episode.num_rows < stop:
                raise RuntimeError(
                    f"episode {episode_index} has {episode.num_rows} rows, needs {stop}"
                )
            current = episode.slice(offset, 1)
            future = episode.slice(offset, args.action_horizon)
            joint_state = _column_matrix(
                current, "observation.state.joint_positions"
            )[0]
            gripper_state = _column_matrix(
                current, "observation.state.gripper_position"
            ).reshape(-1)[:1]
            gt_joint = _column_matrix(future, "action.joint_position")
            gt_gripper = _column_matrix(
                future, "action.gripper_position"
            ).reshape(-1, 1)
            gt_action = np.concatenate((gt_joint, gt_gripper), axis=-1).astype(
                np.float32
            )
            images = {
                key: _decode_frame(
                    args.root / sample["video_files"][key],
                    sample["video_timestamps"][key],
                    args.fps,
                    args.video_backend,
                )
                for key in IMAGE_KEYS
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.npz")
            np.savez_compressed(
                temporary,
                joint_position=joint_state.astype(np.float32),
                gripper_position=gripper_state.astype(np.float32),
                gt_action=gt_action,
                **images,
            )
            os.replace(temporary, cache_path)
            sample["cache_sha256"] = _sha256(cache_path)
            completed += 1
            if completed % 25 == 0 or completed == manifest["sample_count"]:
                print(
                    f"materialized {completed}/{manifest['sample_count']}", flush=True
                )
                write_json_atomic(args.root / "manifest.json", manifest)
    manifest["materialized_count"] = completed
    manifest["materialized"] = completed == int(manifest["sample_count"])
    write_json_atomic(args.root / "manifest.json", manifest)


def main() -> None:
    args = parse_args()
    if args.count <= 0 or args.action_horizon <= 0 or args.fps <= 0:
        raise ValueError("count, action horizon, and fps must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    manifest = (
        create_manifest(args)
        if args.stage in {"manifest", "all"}
        else read_manifest(args.root)
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "sample_count",
                    "institution_counts",
                    "required_file_count",
                    "samples_sha256",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    if args.stage in {"download", "all"}:
        download_required_files(args, manifest)
    if args.stage in {"materialize", "all"}:
        materialize(args, manifest)


if __name__ == "__main__":
    main()
