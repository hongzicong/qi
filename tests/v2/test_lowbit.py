import io
import pytest
import torch
from qi.kernels.lowbit import LowBitLinear

pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(9,0),reason='requires H200/sm90')


def reference(layer,x):
    kind=layer.precision
    if kind=='int4':
        p=layer.packed_weight
        q=torch.stack((p&15,p>>4),dim=-1).reshape(p.shape[0],-1)[:,:layer.in_features].float()-8
        scales=layer.scales.repeat_interleave(layer.group_size,dim=1)[:,:layer.in_features]
        w=(q*scales).to(x.dtype)
        y=x.float()@w.float().t()
    elif kind=='int8':
        sa=x.float().abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
        a=torch.round(x.float()/sa).clamp(-127,127)
        y=(a@layer.packed_weight.float().t())*sa*layer.scales[None,:]
    else:
        a=(x.float()/layer.activation_scale).clamp(-448,448).to(torch.float8_e4m3fn).float()
        y=(a@layer.packed_weight.float().t())*layer.activation_scale*layer.scales
    y=y.to(x.dtype)
    if layer.bias is not None: y=y+layer.bias.to(x.dtype)
    return y


@pytest.mark.parametrize('kind',['int4','int8','fp8'])
@pytest.mark.parametrize('m,k,n',[(1,128,64),(17,256,96),(33,512,128)])
def test_gemm_matches_quantized_reference_and_checkpoint(kind,m,k,n):
    torch.manual_seed(31)
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.1
    b=torch.randn(n,device='cuda',dtype=torch.bfloat16)*.01
    layer=LowBitLinear(w,b,precision=kind,activation_scale=.01 if kind=='fp8' else None)
    torch.testing.assert_close(layer(x),reference(layer,x),rtol=.015,atol=.032)
    stream=io.BytesIO(); torch.save(layer.state_dict(),stream);stream.seek(0)
    other=LowBitLinear(torch.zeros_like(w),b,precision=kind,activation_scale=.02 if kind=='fp8' else None)
    other.load_state_dict(torch.load(stream,weights_only=True))
    torch.testing.assert_close(other(x),layer(x),rtol=0,atol=0)


@pytest.mark.parametrize('kind',['int4','int8'])
def test_odd_shapes_zeros_noncontiguous(kind):
    w=torch.randn(35,131,device='cuda',dtype=torch.bfloat16)
    layer=LowBitLinear(w,precision=kind)
    x=torch.randn(131,7,device='cuda',dtype=torch.bfloat16).t()
    torch.testing.assert_close(layer(x),reference(layer,x),rtol=.02,atol=.125)
    assert torch.count_nonzero(layer(torch.zeros_like(x)))==0


def test_model_dtype_migration_preserves_quantized_storage():
    weight=torch.randn(32,128,device='cuda',dtype=torch.bfloat16)
    layer=LowBitLinear(weight,precision='fp8',activation_scale=.012345)
    scale=layer.scales.clone()
    activation_scale=layer.activation_scale.clone()
    packed=layer.packed_weight.view(torch.uint8).clone()
    layer.to(dtype=torch.bfloat16)
    assert layer.packed_weight.dtype==torch.float8_e4m3fn
    assert layer.scales.dtype==torch.float32
    torch.testing.assert_close(layer.scales,scale,rtol=0,atol=0)
    torch.testing.assert_close(layer.activation_scale,activation_scale,rtol=0,atol=0)
    assert torch.equal(layer.packed_weight.view(torch.uint8),packed)
