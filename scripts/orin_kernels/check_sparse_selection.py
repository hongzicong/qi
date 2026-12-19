"""Fixed-shape sparse selection and reference comparisons on Orin."""
import importlib.util
from pathlib import Path

import torch
from qi.models.spacedreamer.sparse import selected_positions, action_scores

spec = importlib.util.spec_from_file_location("reference", "/ref/sparse_wam/backends/spacedreamer.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
torch.manual_seed(3)
weights = torch.tensor([1/6, 1/3, 1/3, 1/6], device="cuda")
q, k = [torch.randn((1,608,3072),device="cuda",dtype=torch.bfloat16) for _ in range(2)]
for mask in (None, torch.rand((608,608), device="cuda") > .15):
    actual = action_scores(q, k, 24, weights, mask)
    expected = ref.action_profiles(q, k, 24, mask)
    print("Action profile maximum difference", (actual-expected).abs().max().item())
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)
for dist in (torch.rand(30,8,64,device="cuda"),torch.zeros(30,8,64,device="cuda")):
    for keep in (1,32,40,48,56,64):
        expected = ref.video_indices(ref.select_geometry_tokens(dist,keep,round(.6*keep))[0])
        actual = selected_positions(dist,keep)
        assert torch.equal(expected, actual), keep
        assert actual.shape == (64+8*keep,)
print("Sparse-WAM reference selection passed")
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    x = torch.rand(30,8,64,device="cuda")
    out = selected_positions(x,48)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        out = selected_positions(x,48)
    for _ in range(3):
        x.uniform_()
        g.replay()
        assert torch.equal(out, selected_positions(x,48))
print("Graph mask refresh passed")
