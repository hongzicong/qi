"""Regression checks for the four-step trace contract and the Orin profile."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from qi import UnsupportedConfiguration
from qi.configuration import EngineConfig
from qi.models.spacedreamer.alignment import SHAPES, Trace, compare
from qi.pipelines import register_builtins
from qi.registry import models


class SpaceDreamerTests(unittest.TestCase):
    def test_four_step_trace_detects_first_difference(self):
        with TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / f"{name}.npz" for name in ("reference", "candidate"))
            trace = Trace()
            for name, shape in SHAPES.items():
                trace.record(name, np.zeros(shape, dtype=np.float32))
            trace.save(a, {"seed": 0})
            self.assertTrue(compare(a, a)["exact"])
            trace.arrays["step.2.velocity.action"][0, 7, 6] = 1
            trace.save(b, {"seed": 0})
            diff = compare(a, b)
            self.assertFalse(diff["exact"])
            self.assertEqual(diff["first_difference"], "step.2.velocity.action")
            self.assertEqual(diff["points"][-1]["max_abs"], 0)
            del trace.arrays["step.3.velocity.video"]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                trace.save(Path(tmp) / "partial.npz", {})

    def test_pinned_profile_and_contract(self):
        cfg = EngineConfig.read(Path(__file__).resolve().parents[2] /
                                "configs/engine/spacedreamer_stack_cups_orin_bf16.json")
        register_builtins()
        adapter = models.get(cfg.model.family)
        adapter.validate(cfg.model, cfg.device, cfg.precision, cfg.execution, cfg.reuse)
        with self.assertRaises(UnsupportedConfiguration):
            adapter.validate(replace(cfg.model, revision="ecbb369"), cfg.device, cfg.precision,
                             cfg.execution, cfg.reuse)
        schema = replace(cfg.model.action_schema, interval_s=1.)
        with self.assertRaises(UnsupportedConfiguration):
            adapter.validate(replace(cfg.model, action_schema=schema), cfg.device, cfg.precision,
                             cfg.execution, cfg.reuse)


if __name__ == "__main__":
    unittest.main()
