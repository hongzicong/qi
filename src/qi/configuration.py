"""Serializable engine configuration, independent of training frameworks."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping
from qi.specs import ActionSchema, DeviceSpec, ExecutionSpec, ModelSpec, PrecisionSpec, ReuseSpec


@dataclass(frozen=True)
class EngineConfig:
    model: ModelSpec
    device: DeviceSpec = DeviceSpec()
    precision: PrecisionSpec = PrecisionSpec()
    execution: ExecutionSpec = ExecutionSpec()
    reuse: ReuseSpec = ReuseSpec()

    def load(self):
        from qi import Engine
        return Engine.load(model=self.model, device=self.device, precision=self.precision,
                           execution=self.execution, reuse=self.reuse)

    @classmethod
    def from_mapping(cls, raw: Mapping, *, base_dir: str | Path = '.'):
        unknown=set(raw)-{'model','device','precision','execution','reuse'}
        if unknown: raise ValueError(f'Unknown engine config fields: {unknown}')
        model=dict(raw['model'])
        model['action_schema']=ActionSchema(**model['action_schema'])
        base=Path(base_dir).resolve()
        for key in ('checkpoint','norm_stats'):
            if model.get(key):
                path=Path(model[key]).expanduser()
                model[key]=str(path if path.is_absolute() else base/path)
        if isinstance(model.get('native_config'),str):
            path=Path(model['native_config']).expanduser()
            model['native_config']=str(path if path.is_absolute() else base/path)
        assets=dict(model.get('assets',{}))
        for key in ('python','context_cache_dir','hf_cache'):
            if key in assets:
                path=Path(assets[key]).expanduser()
                assets[key]=str(path if path.is_absolute() else base/path)
        model['assets']=assets
        precision=dict(raw.get('precision',{}))
        if precision.get('calibration'):
            path=Path(precision['calibration']).expanduser()
            precision['calibration']=str(path if path.is_absolute() else base/path)
        return cls(ModelSpec(**model),DeviceSpec(**raw.get('device',{})),
                   PrecisionSpec(**precision),ExecutionSpec(**raw.get('execution',{})),
                   ReuseSpec(**raw.get('reuse',{})))

    @classmethod
    def read(cls,path):
        path=Path(path).expanduser().resolve()
        return cls.from_mapping(json.loads(path.read_text()),base_dir=path.parent)
