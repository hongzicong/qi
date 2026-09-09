"""Utilities for evaluating LIBERO from Cosmos-Policy episode metadata.

The HDF5 trajectories identify which demonstrations are part of the requested
dataset subset.  Only their simulator initial states are consumed during
closed-loop evaluation; observations and actions come from the live LIBERO
environment and the policy under evaluation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np


_DEMO_ID_PATTERN = re.compile(r"^demo_(\d+)$")


@dataclass(frozen=True)
class CosmosPolicyEpisode:
    """One dataset episode and the simulator state used to replay its setup."""

    episode_id: str
    initial_state: np.ndarray


def _demo_sort_key(episode_id: str) -> int:
    match = _DEMO_ID_PATTERN.fullmatch(str(episode_id))
    if match is None:
        raise ValueError(f"Invalid demo id {episode_id!r}; expected demo_<integer>.")
    return int(match.group(1))


def _language_to_key(language: str) -> str:
    return "_".join(str(language).strip().split())


def resolve_metainfo_task_key(task: Any, metainfo: Mapping[str, Any]) -> str:
    """Match a LIBERO benchmark task to its Cosmos-Policy metadata key."""

    task_name = str(task.name)
    language_key = _language_to_key(str(task.language))
    candidates = [
        key
        for key in metainfo
        if key == language_key or task_name == key or task_name.endswith(f"_{key}")
    ]
    if len(candidates) != 1:
        raise KeyError(
            "Expected exactly one Cosmos-Policy metadata task match for "
            f"name={task_name!r}, language={task.language!r}; got {candidates}."
        )
    return candidates[0]


def load_cosmos_policy_episodes(
    task: Any,
    *,
    metainfo_path: str | Path,
    hdf5_root: str | Path,
) -> tuple[list[CosmosPolicyEpisode], dict[str, str]]:
    """Load the HDF5/metadata intersection for one LIBERO benchmark task."""

    metainfo_path = Path(metainfo_path).expanduser().resolve()
    hdf5_root = Path(hdf5_root).expanduser().resolve()
    if not metainfo_path.is_file():
        raise FileNotFoundError(f"Cosmos-Policy metadata file does not exist: {metainfo_path}")
    if not hdf5_root.is_dir():
        raise FileNotFoundError(f"Cosmos-Policy HDF5 root does not exist: {hdf5_root}")

    with metainfo_path.open("r", encoding="utf-8") as handle:
        metainfo = json.load(handle)
    if not isinstance(metainfo, dict):
        raise ValueError(f"Expected metadata root to be a dict, got {type(metainfo)}")

    task_key = resolve_metainfo_task_key(task, metainfo)
    task_metainfo = metainfo[task_key]
    if not isinstance(task_metainfo, dict):
        raise ValueError(f"Metadata entry for {task_key!r} must be a dict.")

    hdf5_path = hdf5_root / f"{task.name}_demo.hdf5"
    if not hdf5_path.is_file():
        raise FileNotFoundError(f"Cosmos-Policy task HDF5 file does not exist: {hdf5_path}")
    with h5py.File(hdf5_path, "r") as handle:
        if "data" not in handle:
            raise KeyError(f"Missing HDF5 group 'data' in {hdf5_path}")
        episode_ids = sorted(handle["data"].keys(), key=_demo_sort_key)

    if not episode_ids:
        raise ValueError(f"No demo_<integer> groups found in {hdf5_path}")

    episodes: list[CosmosPolicyEpisode] = []
    for episode_id in episode_ids:
        if episode_id not in task_metainfo:
            raise KeyError(
                f"HDF5 episode {episode_id!r} is missing from metadata task {task_key!r}."
            )
        entry = task_metainfo[episode_id]
        if not isinstance(entry, dict):
            raise ValueError(f"Metadata entry {task_key}/{episode_id} must be a dict.")
        if entry.get("success") is not True:
            raise ValueError(
                f"HDF5 episode {task_key}/{episode_id} is not marked success=True in metadata."
            )
        if "initial_state" not in entry:
            raise KeyError(f"Missing initial_state for {task_key}/{episode_id}.")
        initial_state = np.asarray(entry["initial_state"], dtype=np.float64)
        if initial_state.ndim != 1 or initial_state.size == 0:
            raise ValueError(
                f"initial_state for {task_key}/{episode_id} must be a non-empty vector, "
                f"got shape {initial_state.shape}."
            )
        if not np.isfinite(initial_state).all():
            raise ValueError(f"initial_state for {task_key}/{episode_id} contains non-finite values.")
        episodes.append(CosmosPolicyEpisode(episode_id=episode_id, initial_state=initial_state))

    provenance = {
        "metainfo_path": str(metainfo_path),
        "hdf5_path": str(hdf5_path),
        "metainfo_task_key": task_key,
    }
    return episodes, provenance
