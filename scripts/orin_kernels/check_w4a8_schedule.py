"""Check the existing SteerQuant Orin provider before wrapping it as a Qi op."""
import argparse
import torch

from fastwam_steerquant.kernels.w4a8.ops import pack_signed_int4, symmetric_scheduled_stream_linear


@torch.inference_mode()
def main(qi=False):
    width = 64
    rng = torch.Generator().manual_seed(0)
    # Identity columns in the output expose every A8 code. The final eight
    # outputs exercise signed nibbles, accumulation, column scales and bias.
    extra = torch.randint(-8, 8, (8, width), dtype=torch.int8, generator=rng)
    weights = torch.cat((torch.eye(width, dtype=torch.int8), extra))
    scales = torch.cat((torch.ones(width), torch.arange(1, 9) / 8))
    bias = torch.cat((torch.zeros(width), torch.arange(-4, 4))).bfloat16()
    inverse = torch.tensor([0.5, 1.0, 2.0, 1.0]).repeat(width // 4)
    clips = torch.tensor([0.25, 0.5, 1.0, 0.125])
    packed = pack_signed_int4(weights).cuda()
    gpu_scales, gpu_bias, gpu_inverse, gpu_clips = (t.cuda() for t in (scales, bias, inverse, clips))
    for counts in ([4] * 8, [128], [64] + [48] * 8, [64] * 9):
        rows = sum(counts)
        x = (torch.randint(-32, 33, (rows, width), generator=rng) / 4).bfloat16()
        x[0].zero_()
        x[1, :4] = torch.tensor([128, -128, 0.5, -1.5])
        if qi:
            x[1, 4:6] = torch.tensor([1e20, -1e20])
        gains = torch.tensor([[0.5, 1.0, 2.0][(i + step) % 3]
                              for step in range(4) for i in range(len(counts))]).reshape(4, -1)
        gpu_x, gpu_gains = x.cuda(), gains.cuda()
        if qi:
            from qi.kernels.orin import load_w4a8_ops
            op = load_w4a8_ops().linear_out
            expanded = gpu_gains.repeat_interleave(torch.tensor(counts, device="cuda"), dim=1)
            q = torch.empty_like(gpu_x, dtype=torch.int8)
            row = torch.empty(rows, device="cuda")
            out = torch.empty((rows,weights.size(0)),device="cuda",dtype=gpu_x.dtype)
            step_gpu = torch.zeros((), device="cuda", dtype=torch.int32)
            def native():
                op(gpu_x,packed,gpu_scales,gpu_inverse,gpu_clips,expanded,step_gpu,gpu_bias,q,row,out)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                native()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    native()
            torch.cuda.current_stream().wait_stream(stream)
        for step in range(4):
            if qi:
                step_gpu.fill_(step)
                gpu_x.copy_(x if step % 2 == 0 else -x)
            current = -x if qi and step % 2 else x
            row_gain = gains[step].repeat_interleave(torch.tensor(counts))[:, None]
            codes = (current.float() * inverse * row_gain / clips[step]).round().clamp(-127, 127).int()
            acc = codes @ weights.int().T
            expected = (acc.float() * (clips[step] / row_gain) * scales + bias).bfloat16()

            def call(inputs, group_gains, group_counts):
                return symmetric_scheduled_stream_linear(
                    inputs, packed, gpu_scales, gpu_bias, gpu_inverse, gpu_clips,
                    group_gains, group_counts, step,
                )

            if qi:
                graph.replay()
                actual = out
                torch.testing.assert_close(q.cpu().int(), codes, rtol=0, atol=0)
            elif rows == 448:
                actual = torch.cat((call(gpu_x[:64], gpu_gains[:, :1], counts[:1]),
                                    call(gpu_x[64:], gpu_gains[:, 1:], counts[1:])))
            else:
                actual = call(gpu_x, gpu_gains, counts)
            result = actual.cpu()
            recovered = result[:, :width].float() * row_gain / clips[step]
            torch.testing.assert_close(recovered, codes.float(), rtol=0, atol=0)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        print(f"M={rows}, K={width}, N={weights.size(0)}: four scheduled steps exact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qi", action="store_true", help="test Qi wheel on a captured CUDA Graph")
    main(parser.parse_args().qi)
