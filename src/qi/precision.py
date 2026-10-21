"""Preparation-time precision planning and calibration for explicit FFN regions."""
from __future__ import annotations
from fnmatch import fnmatchcase
import json
from pathlib import Path

from qi.specs import PrecisionPlan, PrecisionRegion, UnsupportedConfiguration


def validate_precision(spec, *, reuse, model_family):
    if spec.default not in {'bf16', 'int4', 'int8', 'fp8'}:
        raise UnsupportedConfiguration('Implemented precision modes: bf16/int4/int8/fp8')
    if spec.scheme not in (None, 'rtn'):
        raise UnsupportedConfiguration('The initial packed providers implement RTN only')
    if spec.default == 'bf16' and (spec.overrides or spec.calibration):
        raise UnsupportedConfiguration('Use a low-bit default when specifying quantized FFN regions')
    if any(value not in {'bf16', spec.default} for value in spec.overrides.values()):
        raise UnsupportedConfiguration('Region overrides currently select default precision or BF16')
    if spec.calibration and not Path(spec.calibration).is_file():
        raise FileNotFoundError(spec.calibration)


class PrecisionPreparation:
    def __init__(self, spec, family):
        self.spec, self.family = spec, family
        self.prepared = False
        self.plan = PrecisionPlan((PrecisionRegion('*','bf16','bf16','fp32','bf16','none','torch'),))

    def prepare(self, model, requests, run_reference):
        if self.prepared:
            return
        if self.spec.default == 'bf16':
            self.prepared = True
            return
        import torch
        from qi.kernels.lowbit import LowBitLinear
        candidates = {}
        matched = set()
        for name,module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            selected = ('.blocks.' in name and '.ffn.' in name if self.family == 'fastwam'
                        else '.layers.' in name and '.mlp_moe_gen.' in name)
            if not selected:
                continue
            precision = self.spec.default
            for pattern,value in self.spec.overrides.items():
                if fnmatchcase(name,pattern):
                    precision=value
                    matched.add(pattern)
            if precision != 'bf16':
                candidates[name] = module
        if set(self.spec.overrides)-matched:
            raise ValueError(f'Unmatched precision regions: {set(self.spec.overrides)-matched}')
        if not candidates:
            raise UnsupportedConfiguration('No eligible generative FFN Linear modules found')
        scales={}
        if self.spec.default=='fp8':
            if self.spec.calibration:
                scales=json.loads(Path(self.spec.calibration).read_text())['activation_scales']
            else:
                hooks=[]
                try:
                    for name,module in candidates.items():
                        def collect(_,inputs,name=name):
                            amax=float(inputs[0].detach().abs().max())
                            scales[name]=max(scales.get(name,1e-12),amax/448)
                        hooks.append(module.register_forward_pre_hook(collect))
                    for request in requests:
                        run_reference(request)
                finally:
                    for hook in hooks: hook.remove()
                if set(candidates)-set(scales):
                    raise ValueError('Calibration did not execute all selected FFNs')
        regions=list(self.plan.regions)
        # Validate all shapes/scales before replacing any module.
        for name,module in candidates.items():
            if self.spec.default=='fp8' and (module.in_features%16 or module.out_features%16):
                raise UnsupportedConfiguration(f'FP8 dimensions must be multiples of 16: {name}')
            if self.spec.default=='fp8' and (name not in scales or not 0<float(scales[name])<float('inf')):
                raise ValueError(f'Missing/invalid FP8 calibration: {name}')
        try:
            for name,module in candidates.items():
                packed=LowBitLinear(module.weight,module.bias,precision=self.spec.default,
                                    group_size=self.spec.group_size,activation_scale=scales.get(name))
                parent,leaf=name.rsplit('.',1)
                setattr(model.get_submodule(parent),leaf,packed)
                kind=self.spec.default
                regions.append(PrecisionRegion(name,kind,'bf16' if kind=='int4' else kind,
                    'int32' if kind=='int8' else 'fp32','bf16',
                    'group' if kind=='int4' else 'token/channel' if kind=='int8' else 'tensor',
                    'qi.triton' if kind!='fp8' else 'torch.cublaslt',
                    self.spec.group_size if kind=='int4' else None,
                    'N,ceil(K/group)' if kind=='int4' else 'N' if kind=='int8' else 'scalar',
                    self.spec.calibration or ('prepare-examples' if kind=='fp8' else None)))
        except BaseException:
            for name,module in candidates.items():
                parent,leaf=name.rsplit('.',1)
                setattr(model.get_submodule(parent),leaf,module)
            raise
        self.plan=PrecisionPlan(tuple(regions))
        self.prepared=True
