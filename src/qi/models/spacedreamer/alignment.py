"""Lossless (BF16 values widened to float32) CPU snapshots in sampling order."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np


VIDEO = (1, 144, 9, 16, 16)
ACTION = (1, 32, 14)
SHAPES = {
    "condition.rgb": (1, 48, 1, 16, 16), "condition.depth": (1, 48, 1, 16, 16),
    "condition.state": (1, 14), "condition.context": (1, 128, 4096), "condition.mask": (1, 128),
    "noise.video": VIDEO, "noise.action": ACTION,
}
for step in range(4):
    for stage, shape in (("t.video", (1,)), ("t.action", (1,)), ("velocity.video", VIDEO),
                         ("velocity.action", ACTION), ("updated.video", VIDEO), ("updated.action", ACTION)):
        SHAPES[f"step.{step}.{stage}"] = shape
SHAPES.update({"action.normalized": (32, 14), "action.physical": (32, 14)})


class Trace:
    def __init__(self):
        self.arrays = {}
        self.dtypes = {}

    def record(self, name, value):
        if name not in SHAPES or name in self.arrays or tuple(value.shape) != SHAPES[name]:
            raise ValueError(f"Unexpected trace point or shape: {name}, {value.shape}")
        self.dtypes[name] = str(value.dtype).removeprefix("torch.")
        if hasattr(value, "detach"):
            value = value.detach().cpu()
            if self.dtypes[name] == "bfloat16":
                value = value.float()
            value = value.numpy()
        self.arrays[name] = np.array(value, copy=True)

    def conditions(self, rgb, depth, state, context, mask):
        for name, value in zip(("rgb", "depth", "state", "context", "mask"),
                               (rgb, depth, state, context, mask), strict=True):
            self.record(f"condition.{name}", value)

    def prediction(self, step, vt, at, prediction):
        prefix = f"step.{step}."
        self.record(prefix + "t.video", vt)
        self.record(prefix + "t.action", at)
        for stream in ("video", "action"):
            self.record(prefix + "velocity." + stream, prediction[stream])

    def updated(self, step, video, action):
        self.record(f"step.{step}.updated.video", video)
        self.record(f"step.{step}.updated.action", action)

    def save(self, path, identity):
        if self.arrays.keys() != SHAPES.keys():
            raise ValueError(f"Incomplete trace: {SHAPES.keys() - self.arrays.keys()}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as f:
            np.savez(f, metadata=json.dumps({"identity": identity, "dtypes": self.dtypes}), **self.arrays)
            f.flush()
            # Publish complete evidence without overwriting an earlier run.
            os.link(f.name, path)


def compare(left_path, right_path):
    rows = []
    with np.load(left_path, allow_pickle=False) as left, np.load(right_path, allow_pickle=False) as right:
        lm, rm = (json.loads(str(file["metadata"])) for file in (left, right))
        if lm["identity"] != rm["identity"]:
            raise ValueError("Different input, sampler, environment or release identity")
        for file, meta in ((left, lm), (right, rm)):
            if set(file.files) != set(SHAPES) | {"metadata"} or meta["dtypes"].keys() != SHAPES.keys():
                raise ValueError("Incomplete or unknown trace points")
        for name, shape in SHAPES.items():
            a, b = left[name], right[name]
            if a.shape != shape or b.shape != shape:
                raise ValueError(f"Invalid shape at {name}: {a.shape}, {b.shape}")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Nonfinite tensor at {name}")
            delta = a.astype(np.float64) - b.astype(np.float64)
            dtypes = [lm["dtypes"][name], rm["dtypes"][name]]
            rows.append(dict(point=name, shape=shape, dtypes=dtypes,
                             exact=dtypes[0] == dtypes[1] and a.dtype == b.dtype and np.array_equal(a, b),
                             max_abs=float(np.abs(delta).max()), rmse=float(np.sqrt(np.mean(delta**2)))))
    return {"identity": lm["identity"], "exact": all(row["exact"] for row in rows),
            "first_difference": next((row["point"] for row in rows if not row["exact"]), None),
            "points": rows}
