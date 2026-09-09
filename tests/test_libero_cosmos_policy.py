import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


LIBERO_TEST_ROOT = Path(__file__).resolve().parent / "libero"
if str(LIBERO_TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBERO_TEST_ROOT))

from cosmos_policy_utils import load_cosmos_policy_episodes


def _write_fixture(tmp_path: Path, *, include_demo_10_metadata: bool = True):
    task = SimpleNamespace(
        name="KITCHEN_SCENE3_do_the_thing",
        language="do the thing",
    )
    entries = {
        "demo_2": {"success": True, "initial_state": [2.0, 3.0]},
    }
    if include_demo_10_metadata:
        entries["demo_10"] = {"success": True, "initial_state": [10.0, 11.0]}
    metainfo_path = tmp_path / "metainfo.json"
    metainfo_path.write_text(json.dumps({"do_the_thing": entries}), encoding="utf-8")

    hdf5_path = tmp_path / f"{task.name}_demo.hdf5"
    with h5py.File(hdf5_path, "w") as handle:
        data = handle.create_group("data")
        data.create_group("demo_10")
        data.create_group("demo_2")
    return task, metainfo_path


def test_load_cosmos_policy_episodes_uses_hdf5_subset_and_numeric_order(tmp_path):
    task, metainfo_path = _write_fixture(tmp_path)

    episodes, provenance = load_cosmos_policy_episodes(
        task,
        metainfo_path=metainfo_path,
        hdf5_root=tmp_path,
    )

    assert [episode.episode_id for episode in episodes] == ["demo_2", "demo_10"]
    np.testing.assert_array_equal(episodes[0].initial_state, np.array([2.0, 3.0]))
    assert provenance["metainfo_task_key"] == "do_the_thing"
    assert provenance["hdf5_path"].endswith("KITCHEN_SCENE3_do_the_thing_demo.hdf5")


def test_load_cosmos_policy_episodes_rejects_missing_metadata(tmp_path):
    task, metainfo_path = _write_fixture(tmp_path, include_demo_10_metadata=False)

    with pytest.raises(KeyError, match="demo_10"):
        load_cosmos_policy_episodes(
            task,
            metainfo_path=metainfo_path,
            hdf5_root=tmp_path,
        )
