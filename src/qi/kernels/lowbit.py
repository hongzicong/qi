"""Qi-owned SM90 low-bit Linear operators; no dependency on FlashRT Python routing.

INT4 unpacks tiles inside GEMM (no materialized dequantized weight). INT8 uses
integer dot products. FP8 uses PyTorch's cuBLASLt scaled-MM entry point. These are
correctness baselines; performance promotion requires separate model benchmarks.
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _int4_mm(A, W, S, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             GROUP: tl.constexpr, BM: tl.constexpr=16, BN: tl.constexpr=32, BK: tl.constexpr=64):
    mi = tl.program_id(0)*BM + tl.arange(0, BM)
    ni = tl.program_id(1)*BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start*BK + ki
        a = tl.load(A + mi[:,None]*K + kk[None,:], (mi[:,None]<M)&(kk[None,:]<K), 0)
        packed = tl.load(W + ni[None,:]*tl.cdiv(K,2) + kk[:,None]//2,
                         (ni[None,:]<N)&(kk[:,None]<K), 0)
        q = ((packed >> ((kk[:,None]%2)*4)) & 15).to(tl.float32)-8
        scale = tl.load(S + ni[None,:]*tl.cdiv(K,GROUP) + kk[:,None]//GROUP,
                        (ni[None,:]<N)&(kk[:,None]<K), 0)
        b = (q*scale).to(a.dtype)
        acc += tl.dot(a,b)
    tl.store(C + mi[:,None]*N+ni[None,:], acc, (mi[:,None]<M)&(ni[None,:]<N))


@triton.jit
def _quant_int8(A, Q, S, M: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(A+row*K+col, col<K, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x))/127, 1e-12)
    # Round-to-nearest-even matches torch.round used by the mathematical oracle.
    q = tl.extra.cuda.libdevice.nearbyint(x/scale)
    tl.store(Q+row*K+col, tl.minimum(tl.maximum(q,-127),127).to(tl.int8), col<K)
    tl.store(S+row, scale)


@triton.jit
def _int8_mm(A,W,AS,WS,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
             BM:tl.constexpr=16,BN:tl.constexpr=32,BK:tl.constexpr=64):
    mi=tl.program_id(0)*BM+tl.arange(0,BM)
    ni=tl.program_id(1)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),tl.int32)
    for start in range(tl.cdiv(K,BK)):
        kk=start*BK+ki
        a=tl.load(A+mi[:,None]*K+kk[None,:],(mi[:,None]<M)&(kk[None,:]<K),0)
        b=tl.load(W+ni[None,:]*K+kk[:,None],(ni[None,:]<N)&(kk[:,None]<K),0)
        acc+=tl.dot(a,b)
    sa=tl.load(AS+mi,mi<M,0)
    sw=tl.load(WS+ni,ni<N,0)
    out=acc.to(tl.float32)*sa[:,None]*sw[None,:]
    tl.store(C+mi[:,None]*N+ni[None,:],out,(mi[:,None]<M)&(ni[None,:]<N))


class LowBitLinear(torch.nn.Module):
    def __init__(self, weight, bias=None, *, precision='int4', group_size=128, activation_scale=None):
        super().__init__()
        if weight.ndim != 2 or precision not in {'int4','int8','fp8'}:
            raise ValueError('Expected a matrix and INT4/INT8/FP8 precision')
        if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (9,0):
            raise ValueError('LowBitLinear currently targets sm90')
        self.out_features,self.in_features=weight.shape
        self.precision,self.group_size=precision,group_size
        if group_size < 1:
            raise ValueError('group_size must be positive')
        w=weight.detach().float()
        if not torch.isfinite(w).all():
            raise ValueError('Non-finite weight')
        if precision=='int4':
            groups=triton.cdiv(self.in_features,group_size)
            padded=torch.nn.functional.pad(w,(0,groups*group_size-self.in_features)).reshape(self.out_features,groups,group_size)
            scales=padded.abs().amax(-1).clamp_min(1e-12)/7
            q=torch.round(padded/scales.unsqueeze(-1)).clamp(-7,7).reshape(self.out_features,-1)[:,:self.in_features].to(torch.uint8)+8
            if self.in_features%2:
                q=torch.nn.functional.pad(q,(0,1),value=8)
            packed=(q[:,0::2] | (q[:,1::2]<<4)).contiguous()
        elif precision=='int8':
            scales=w.abs().amax(1).clamp_min(1e-12)/127
            packed=torch.round(w/scales[:,None]).clamp(-127,127).to(torch.int8).contiguous()
        else:
            if self.in_features%16 or self.out_features%16:
                raise ValueError('FP8 cuBLASLt requires input/output dimensions divisible by 16')
            if activation_scale is None or not 0 < float(activation_scale) < float('inf'):
                raise ValueError('FP8 requires a finite calibrated activation scale')
            scales=w.abs().max().clamp_min(1e-12)/448
            packed=(w/scales).clamp(-448,448).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer('packed_weight',packed)
        self.register_buffer('scales',scales.float().contiguous())
        self.register_buffer('activation_scale',torch.tensor(float(activation_scale or 1),device=weight.device,dtype=torch.float32))
        self.register_buffer('bias',None if bias is None else bias.detach().clone())

    def _apply(self, fn, recurse=True):
        # Model offload may call .to(dtype=bf16). Packed formats and float32
        # scales are storage contracts, not floating model parameters.
        preserved = {name: self._buffers[name] for name in
                     ('packed_weight', 'scales', 'activation_scale')}
        super()._apply(fn, recurse=recurse)
        for name, old in preserved.items():
            self._buffers[name] = old.to(device=self._buffers[name].device, dtype=old.dtype)
        return self

    def get_extra_state(self):
        return dict(precision=self.precision,group_size=self.group_size,version=1,
                    in_features=self.in_features,out_features=self.out_features)

    def set_extra_state(self,state):
        if state != self.get_extra_state():
            raise ValueError('Packed checkpoint metadata does not match this operator')

    def forward(self,x):
        if x.shape[-1] != self.in_features or x.device != self.packed_weight.device:
            raise ValueError('Input shape/device does not match packed weights')
        if x.dtype not in (torch.bfloat16,torch.float16):
            raise ValueError('Low-bit activations must be BF16 or FP16')
        shape=x.shape[:-1]
        a=x.reshape(-1,self.in_features).contiguous()
        m,k=a.shape; n=self.out_features
        out=torch.empty((m,n),device=x.device,dtype=x.dtype)
        if not m:
            return out.reshape(*shape,n)
        grid=(triton.cdiv(m,16),triton.cdiv(n,32))
        if self.precision=='int4':
            _int4_mm[grid](a,self.packed_weight,self.scales,out,m,n,k,self.group_size)
        elif self.precision=='int8':
            qa=torch.empty_like(a,dtype=torch.int8)
            sa=torch.empty(m,device=a.device,dtype=torch.float32)
            _quant_int8[(m,)](a,qa,sa,m,k,triton.next_power_of_2(k))
            _int8_mm[grid](qa,self.packed_weight,sa,self.scales,out,m,n,k)
        else:
            qa=(a.float()/self.activation_scale).clamp(-448,448).to(torch.float8_e4m3fn)
            out=torch._scaled_mm(qa,self.packed_weight.t(),self.activation_scale,self.scales,
                                 out_dtype=x.dtype,use_fast_accum=False)
        if self.bias is not None:
            out=out+self.bias.to(x.dtype)
        return out.reshape(*shape,n)


class LowBitKernelProvider:
    """Bind immutable weights once, then prepare a shape before enqueueing."""
    def __init__(self, weight, bias=None, *, precision='int4', group_size=128, activation_scale=None):
        self.weight,self.bias=weight,bias
        self.precision,self.group_size=precision,group_size
        self.activation_scale=activation_scale

    def supports(self, op_spec):
        return (op_spec.name=='linear' and op_spec.target=='sm90'
                and op_spec.precision==self.precision and len(op_spec.shape)==3
                and not op_spec.return_lse and not op_spec.return_qk
                and op_spec.shape[1:]==tuple(self.weight.shape))

    def prepare(self, op_spec):
        if not self.supports(op_spec): raise ValueError('Unsupported low-bit operator specification')
        linear=LowBitLinear(self.weight,self.bias,precision=self.precision,
                            group_size=self.group_size,activation_scale=self.activation_scale)
        m,n,k=op_spec.shape
        with torch.inference_mode():
            linear(torch.zeros((m,k),device=self.weight.device,dtype=torch.bfloat16))
        return PreparedLowBit(linear,op_spec.shape)


class PreparedLowBit:
    def __init__(self,linear,shape): self.linear,self.shape=linear,shape

    def enqueue(self,inputs,outputs,stream=None):
        m,n,k=self.shape
        if tuple(inputs.shape)!=(m,k) or tuple(outputs.shape)!=(m,n):
            raise ValueError('Prepared GEMM shape mismatch')
        if inputs.device != self.linear.packed_weight.device or outputs.device != inputs.device:
            raise ValueError('Prepared inputs and outputs must share the weight device')
        if inputs.dtype!=torch.bfloat16 or outputs.dtype!=torch.bfloat16:
            raise ValueError('Prepared provider currently admits BF16 input/output only')
        with torch.cuda.stream(stream),torch.inference_mode():
            outputs.copy_(self.linear(inputs))
