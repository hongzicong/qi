"""Reusable lifecycle contracts for custom chunk-local cache strategies."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from qi.interfaces import ReuseDecision


@dataclass(frozen=True)
class ChunkContext:
    chunk_id: str
    num_steps: int
    weight_revision: str
    precision_signature: str
    prompt_signature: str
    layout_signature: str


@dataclass(frozen=True)
class ResidualEvent:
    body_input: Any
    body_output: Any


class NoReuse:
    def supports(self, model, spec): return spec.name=='none' and spec.version=='1'
    def bind(self, pipeline, spec): return BoundNoReuse()


class BoundNoReuse:
    def begin_chunk(self, context): pass
    def plan_forward(self, context): return ReuseDecision()
    def observe(self, event): pass
    def merge_prediction(self, context, prediction): return prediction
    def end_chunk(self, outcome): pass
    def reset(self): pass


class FixedStepReuse:
    def supports(self, model, spec):
        return model.family=='fastwam' and spec.name=='fixed_step' and spec.version=='1'

    def bind(self, pipeline, spec):
        from qi.dit_cache.fixed_step import FixedStepCacheConfig
        return BoundFixedStep(FixedStepCacheConfig(**spec.parameters))


class BoundFixedStep:
    """One residual per CFG branch/stage; no residual crosses action chunks."""
    def __init__(self, config):
        self.config=config
        self.reset()

    def begin_chunk(self, context):
        if self.context is not None: raise RuntimeError('Previous chunk was not ended')
        if context.num_steps<1: raise ValueError('num_steps must be positive')
        self.context=context

    def plan_forward(self, context):
        if self.context is None or context.chunk_id != self.context.chunk_id:
            raise RuntimeError('Forward does not belong to the active chunk')
        if context.layout.signature != self.context.layout_signature:
            raise ValueError('Token layout changed within a reuse chunk')
        from qi.dit_cache.fixed_step import FixedStepCacheState
        key=(context.cfg_branch,context.stage)
        if key not in self.states:
            self.states[key]=FixedStepCacheState(self.config,self.context.num_steps)
        self.active=key
        state=self.states[key]
        decision=state.begin_step(context.step)
        return ReuseDecision('residual' if decision.should_reuse else 'dense',
                             cache_references={'residual':state.previous_residual} if decision.should_reuse else {})

    def observe(self, event):
        if self.active is None: raise RuntimeError('No forward is active')
        self.states[self.active].update(event.body_input,event.body_output)

    def merge_prediction(self, context, prediction):
        # Residual reuse is applied to the DiT body by the pipeline. Never replace
        # CFG velocities with a body residual.
        return prediction

    def end_chunk(self, outcome): self.reset()

    def reset(self):
        self.context=None
        self.active=None
        self.states={}
