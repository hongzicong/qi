"""CPU tests for the four-step Orin profile and graph conditioning contract."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from qi.configuration import EngineConfig
from qi.models.spacedreamer.cuda_graph import _request_projections
from qi.models.spacedreamer.sparse import selected_positions
from qi.pipelines.spacedreamer import SpaceDreamerPlugin
from qi.specs import PrecisionSpec, ReuseSpec, UnsupportedConfiguration


class SpaceDreamerWeek3(unittest.TestCase):
    def test_profile_contract(self):
        path = Path(__file__).parents[1] / "configs/engine/spacedreamer_stack_cups_orin_bf16.json"
        cfg = EngineConfig.read(path)
        validate = SpaceDreamerPlugin().validate
        graph = replace(cfg.execution, mode="cuda_graph")
        for bits in (4, 8):
            quant = PrecisionSpec(default=f"int{bits}", scheme="steerquant_native", calibration="x.pt")
            for keep in (1, 48, 56, 64):
                reuse = ReuseSpec(name="sparse_wam", parameters={"keep": keep})
                validate(cfg.model, cfg.device, quant, graph, reuse)
            reference = replace(quant, scheme="steerquant_reference")
            with self.assertRaises(UnsupportedConfiguration):
                validate(cfg.model, cfg.device, reference, graph, reuse)
        for bad in (0, -1, 65, "48", True, 48.0):
            with self.assertRaises(UnsupportedConfiguration):
                validate(cfg.model, cfg.device, cfg.precision, graph,
                         ReuseSpec(name="sparse_wam", parameters={"keep": bad}))

    def test_fixed_selection(self):
        for value in (0., 1.):
            profiles = torch.full((30, 8, 64), value)
            for keep in (1, 48, 56, 60, 64):
                idx = selected_positions(profiles, keep)
                self.assertTrue(torch.equal(idx[:64], torch.arange(64)))
                self.assertTrue((idx[1:] > idx[:-1]).all())
                counts = torch.bincount(idx // 64).tolist()
                self.assertEqual(counts, [64] + [keep] * 8)

    def test_cache_excludes_step_dependent_sites(self):
        def expert():
            k, v = nn.Identity(), nn.Identity()
            k.step_dependent = True
            attn = SimpleNamespace(k=k, v=v)
            return SimpleNamespace(text_embedding=nn.Identity(),
                                   blocks=[SimpleNamespace(cross_attn=attn)])
        model = SimpleNamespace(video_expert=expert(), action_expert=expert())
        attn = model.action_expert.blocks[0].cross_attn
        old_k, old_v = attn.k, attn.v
        with self.assertRaisesRegex(RuntimeError, "test"):
            with _request_projections(model):
                self.assertIs(attn.k, old_k)
                self.assertEqual(attn.v(1), attn.v(2))
                raise RuntimeError("test")
        self.assertIs(attn.v, old_v)
        self.assertIs(attn.k, old_k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
