"""Shape-admitted tensor execution, including explicit CUDA Graph ownership.

Model pipelines can use this for pure tensor regions. Dynamic token selection and
host sampler logic stay outside captured regions. Results never alias graph buffers.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from qi.specs import ExecutionSpec, NeedsPrepare


def _key(inputs):
    return tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device) for x in inputs)


def _owned(value):
    if isinstance(value,torch.Tensor): return value.clone()
    if isinstance(value,tuple): return tuple(_owned(v) for v in value)
    if isinstance(value,list): return [_owned(v) for v in value]
    if isinstance(value,dict): return {k:_owned(v) for k,v in value.items()}
    raise TypeError('Prepared operations must return tensors or tensor containers')


@dataclass
class PreparedRegion:
    operation: object
    inputs: tuple
    graph: object = None
    output: object = None


class TorchExecution:
    def __init__(self, spec: ExecutionSpec, device='cuda:0'):
        self.spec,self.device=spec,torch.device(device)
        self._regions={}
        self._closed=False
        self._operation=None

    @torch.inference_mode()
    def prepare(self, operation, examples):
        if self._closed: raise RuntimeError('Execution backend is closed')
        if self._operation is not None and self._operation is not operation:
            raise ValueError('Use a separate backend instance for another operation')
        self._operation=operation
        examples=list(examples)
        keys={_key(args) for args in examples}
        if len(keys|self._regions.keys())>self.spec.graph_cache_budget:
            raise ValueError('Graph cache budget exceeded')
        for args in examples:
            key=_key(args)
            if key in self._regions: continue
            if any(x.device != self.device for x in args):
                raise ValueError('All prepared tensors must be on the execution device')
            fn=operation
            if self.spec.mode in {'compile','compile_graph'}:
                fn=torch.compile(operation,fullgraph=True,dynamic=False,mode='default')
            static=tuple(x.detach().clone() for x in args)
            region=PreparedRegion(fn,static)
            if self.spec.mode in {'cuda_graph','compile_graph'}:
                if self.device.type!='cuda': raise ValueError('CUDA Graph requires CUDA')
                with torch.cuda.device(self.device):
                    warmup=torch.cuda.Stream(device=self.device)
                    warmup.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(warmup):
                        for _ in range(max(3,self.spec.warmup)):
                            fn(*static)
                    torch.cuda.current_stream(self.device).wait_stream(warmup)
                    warmup.synchronize()
                    region.graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(region.graph):
                        region.output=fn(*static)
            else:
                for _ in range(self.spec.warmup): fn(*static)
            self._regions[key]=region

    @torch.inference_mode()
    def enqueue(self, inputs):
        if self._closed: raise RuntimeError('Execution backend is closed')
        key=_key(inputs)
        if key not in self._regions: raise NeedsPrepare('Tensor signature was not prepared')
        region=self._regions[key]
        if region.graph is None: return _owned(region.operation(*inputs))
        for dest,source in zip(region.inputs,inputs): dest.copy_(source)
        region.graph.replay()
        return _owned(region.output)

    def synchronize(self):
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)

    def close(self):
        if not self._closed:
            self.synchronize()
            for region in self._regions.values():
                if region.graph is not None: region.graph.reset()
            self._regions.clear()
            self._closed=True
