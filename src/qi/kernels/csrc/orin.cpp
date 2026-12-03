#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cmath>
#include <limits>
#include "attention/fa2_wrapper.h"

struct __nv_bfloat16;
void quantize_int8_rowwise(const __nv_bfloat16*, int8_t*, float*, int, int, cudaStream_t);
void dequant_int32_to_bf16(const int32_t*, __nv_bfloat16*, const float*, const float*, int, cudaStream_t);

namespace {
using at::Tensor;

void operand(const Tensor& tensor, const Tensor& ref, at::ScalarType dtype) {
    TORCH_CHECK(tensor.device() == ref.device() && tensor.scalar_type() == dtype &&
                tensor.layout() == at::kStrided && tensor.is_contiguous(),
                "Expected contiguous tensor on ", ref.device(), " with dtype ", dtype);
    TORCH_CHECK(tensor.numel() > 0 && tensor.numel() <= std::numeric_limits<int>::max() - 256,
                "Orin kernels require nonempty tensors with 32-bit indexing");
}

void check_device(const Tensor& x) {
    const auto* prop = at::cuda::getDeviceProperties(x.get_device());
    TORCH_CHECK(prop->major == 8 && prop->minor == 7, "Expected an SM87 Orin GPU");
}

void quant_meta(const Tensor& x, Tensor q, Tensor scales) {
    operand(x, x, at::kBFloat16);
    operand(q, x, at::kChar);
    operand(scales, x, at::kFloat);
    TORCH_CHECK(x.dim() == 2 && q.sizes() == x.sizes() && scales.dim() == 1 &&
                scales.size(0) == x.size(0), "Expected [M,K], [M,K], [M]");
}

void quant(const Tensor& x, Tensor q, Tensor scales) {
    quant_meta(x, q, scales);
    at::assert_no_overlap(q, x);
    at::assert_no_overlap(scales, x);
    at::assert_no_overlap(q, scales);
    c10::cuda::CUDAGuard guard(x.device());
    check_device(x);
    quantize_int8_rowwise(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<int8_t>(),
                          scales.data_ptr<float>(), x.size(0), x.size(1), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dequant_meta(const Tensor& x, const Tensor& a, const Tensor& w, Tensor y) {
    operand(x, x, at::kInt);
    operand(a, x, at::kFloat);
    operand(w, x, at::kFloat);
    operand(y, x, at::kBFloat16);
    TORCH_CHECK(a.numel() == 1 && w.numel() == 1 && x.sizes() == y.sizes(),
                "Expected two scalar scales and an output matching the accumulator");
}

void dequant(const Tensor& x, const Tensor& a, const Tensor& w, Tensor y) {
    dequant_meta(x, a, w, y);
    at::assert_no_overlap(y, x);
    at::assert_no_overlap(y, a);
    at::assert_no_overlap(y, w);
    c10::cuda::CUDAGuard guard(x.device());
    check_device(x);
    dequant_int32_to_bf16(x.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
                          a.data_ptr<float>(), w.data_ptr<float>(), x.numel(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_meta(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, Tensor lse) {
    for (const auto& t : {q, k, v, out}) operand(t, q, at::kBFloat16);
    operand(lse, q, at::kFloat);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && q.size(0) == 1 && k.size(0) == 1 &&
                q.size(2) == 24 && k.size(2) == 24 && q.size(3) == 128 && k.size(3) == 128 &&
                k.sizes() == v.sizes() && out.sizes() == q.sizes() &&
                lse.sizes() == at::IntArrayRef({1, 24, q.size(1)}),
                "Expected [1,Q,24,128], [1,K,24,128], and FP32 LSE [1,24,Q]");
}

void attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, Tensor lse) {
    attention_meta(q, k, v, out, lse);
    for (const auto& t : {q,k,v,out}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "FA2 needs 16-byte alignment");
        at::assert_no_overlap(lse, t);
    }
    for (const auto& t : {q,k,v}) at::assert_no_overlap(out, t);
    c10::cuda::CUDAGuard guard(q.device());
    check_device(q);
    fvk_attention_fa2_fwd_bf16(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(),
        nullptr, nullptr, 1, q.size(1), k.size(1), 24, 24, 128,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1), out.stride(2),
        1.f/std::sqrt(128.f), 0, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY(qi_flashrt, m) {
    m.def("attention_out(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!) lse) -> ()");
    m.def("quant_out(Tensor x, Tensor(a!) q, Tensor(b!) scales) -> ()");
    m.def("dequant_out(Tensor x, Tensor a, Tensor w, Tensor(a!) y) -> ()");
}
TORCH_LIBRARY_IMPL(qi_flashrt, CUDA, m) {
    m.impl("attention_out", attention);
    m.impl("quant_out", quant);
    m.impl("dequant_out", dequant);
}
TORCH_LIBRARY_IMPL(qi_flashrt, Meta, m) {
    m.impl("attention_out", attention_meta);
    m.impl("quant_out", quant_meta);
    m.impl("dequant_out", dequant_meta);
}
