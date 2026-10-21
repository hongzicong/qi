import pytest
import torch
from qi import ExecutionSpec, NeedsPrepare
from qi.torch_execution import TorchExecution


@pytest.mark.parametrize('mode',['eager','compile','cuda_graph','compile_graph'])
def test_prepared_region_owns_output_and_admits_shapes(mode):
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    backend=TorchExecution(ExecutionSpec(mode=mode))
    try:
        x=torch.ones(8,16,device='cuda')
        backend.prepare(lambda a: a.sin()+2*a,[(x,)])
        first=backend.enqueue((x,))
        x.fill_(3)
        second=backend.enqueue((x,))
        torch.testing.assert_close(first,torch.full_like(x,2+torch.sin(torch.tensor(1.)).item()))
        torch.testing.assert_close(second,x.sin()+2*x)
        with pytest.raises(NeedsPrepare): backend.enqueue((torch.ones(2,16,device='cuda'),))
    finally:
        backend.close(); backend.close()
