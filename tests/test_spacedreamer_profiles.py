"""No hardware, data, or calibration files required."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

from qi.configuration import EngineConfig
from qi.pipelines.spacedreamer import SpaceDreamerPlugin
from qi.specs import UnsupportedConfiguration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_spacedreamer_orin_profiles import profiles
from spacedreamer_tasks import DEFAULT_BITS, RETIRED, active_inventory


def validate(cfg):
    SpaceDreamerPlugin().validate(cfg.model, cfg.device, cfg.precision, cfg.execution, cfg.reuse)


class OrinProfiles(unittest.TestCase):
    def test_archived_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inventory.json"
            tasks = [*DEFAULT_BITS, *sorted(RETIRED)]
            path.write_text(json.dumps([dict(task=name) for name in tasks]))
            self.assertEqual([row["task"] for row in active_inventory(path)], list(DEFAULT_BITS))
            self.assertEqual(len(json.loads(path.read_text())), 5)
            for invalid in (sorted(RETIRED), ["unknown"], ["stack_cups", "stack_cups"]):
                path.write_text(json.dumps([dict(task=name) for name in invalid]))
                with self.assertRaises(ValueError):
                    active_inventory(path)

    def test_portable(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for task, bits in (("stack_cups", 4), ("zipper_pulling", 8), ("plug_in_charger", 4)):
                ckpt = base / "weights" / task / "checkpoint.pt"
                out = base / "profiles"
                out.mkdir(exist_ok=True)
                cases = profiles(task, base / "release", ckpt, out)
                for name, data in cases.items():
                    path = out / f"{task}-{name}.json"
                    path.write_text(json.dumps(data))
                    cfg = EngineConfig.read(path)
                    validate(cfg)
                    self.assertEqual(Path(cfg.model.checkpoint).resolve(), base / "release" / task / "final_weights.pt")
                    self.assertEqual(cfg.execution.mode, "cuda_graph")
                    if name != "bf16":
                        self.assertEqual(cfg.precision.default, f"int{bits}")
                        self.assertEqual(Path(cfg.precision.calibration).resolve(), ckpt)
                        self.assertEqual(cfg.reuse.parameters.get("fused_sparse", False), name == "fused")
                    else:
                        self.assertEqual(cfg.precision.default, "bf16")

    def test_reject_inconsistent(self):
        with self.assertRaises(ValueError):
            profiles("tennis_ball_stopping_left_arm", Path("."), Path("x"), Path("."))
        raw = profiles("stack_cups", Path("."), Path("x"), Path("."))
        dense = EngineConfig.from_mapping(raw["bf16"])
        cfg = EngineConfig.from_mapping(raw["fused"])
        with self.assertRaises(UnsupportedConfiguration):
            validate(replace(cfg, precision=dense.precision))
        for change in (dict(fused_ffn="auto"), dict(fused_sparse=1), dict(keep=64), dict(keep=0)):
            reuse = replace(cfg.reuse, parameters=dict(cfg.reuse.parameters, **change))
            with self.assertRaises(UnsupportedConfiguration):
                validate(replace(cfg, reuse=reuse))


if __name__ == "__main__":
    unittest.main(verbosity=2)
