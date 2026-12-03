// Checked Orin forward operators for the pinned benchmark providers.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include "attention/fa2_wrapper.h"
using at::Tensor;
#define QUANT_ARGS const void*, void*, void*, int, int, cudaStream_t
#define GEMM_ARGS const void*, const void*, const void*, const void*, void*, int, int, int, cudaStream_t
extern "C" void flash_quant(QUANT_ARGS);
extern "C" void qi_quant(QUANT_ARGS);
extern "C" void flash_dequant(const void*,void*,const void*,const void*,int,cudaStream_t);
extern "C" int cutlass_int8_rowwise_bf16out(GEMM_ARGS);
extern "C" int qi_cutlass_int8_rowwise_bf16out(GEMM_ARGS);
extern "C" int qi_cutlass_int8_rowwise_bf16out_bias(const void*, const void*, const void*, const void*,
                                                     const void*, void*, int,int,int,cudaStream_t);

extern "C" int cutlass_int8_rowwise_bf16out_t64x128(GEMM_ARGS);
extern "C" int qi_cutlass_int8_rowwise_bf16out_t64x128(GEMM_ARGS);
extern "C" int qi_cutlass_int8_rowwise_bf16out_bias_t64x128(const void*, const void*, const void*, const void*,
                                                            const void*, void*, int,int,int,cudaStream_t);
static void check(const Tensor& x,const Tensor& ref,at::ScalarType dtype) {
    TORCH_CHECK(x.is_cuda() && x.device()==ref.device() && x.scalar_type()==dtype && x.is_contiguous(),
                "Expected contiguous CUDA operands on one device with the specified dtype");
}
static void quant(const Tensor& x,Tensor q,Tensor scale,bool flash) {
    check(x,x,at::kBFloat16); check(q,x,at::kChar); check(scale,x,at::kFloat);
    TORCH_CHECK(x.dim()==2 && x.sizes()==q.sizes() && scale.numel()==x.size(0));
    c10::cuda::CUDAGuard guard(x.device());
    (flash ? flash_quant : qi_quant)(x.data_ptr(),q.data_ptr(),scale.data_ptr(),x.size(0),x.size(1),
                                      at::cuda::getCurrentCUDAStream());
}
static void dequant(const Tensor& x,const Tensor& a,const Tensor& w,Tensor y) {
    check(x,x,at::kInt); check(y,x,at::kBFloat16); check(a,x,at::kFloat); check(w,x,at::kFloat);
    TORCH_CHECK(a.numel()==1 && w.numel()==1 && x.sizes()==y.sizes());
    c10::cuda::CUDAGuard guard(x.device());
    flash_dequant(x.data_ptr(),y.data_ptr(),a.data_ptr(),w.data_ptr(),x.numel(),at::cuda::getCurrentCUDAStream());
}
static void gemm(const Tensor& x,const Tensor& w,const Tensor& a,const Tensor& s,
                 const c10::optional<Tensor>& bias,Tensor y,bool flash,bool tile64) {
    check(x,x,at::kChar); check(w,x,at::kChar); check(y,x,at::kBFloat16);
    check(a,x,at::kFloat); check(s,x,at::kFloat);
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && y.dim()==2);
    int m=x.size(0),k=x.size(1),n=w.size(0);
    TORCH_CHECK(k==w.size(1) && a.numel()==m && s.numel()==n && y.size(0)==m && y.size(1)==n);
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream();
    int status;
    if (bias.has_value()) {
        check(*bias,x,at::kBFloat16);
        TORCH_CHECK(!flash && bias->numel()==n);
        status=(tile64 ? qi_cutlass_int8_rowwise_bf16out_bias_t64x128 : qi_cutlass_int8_rowwise_bf16out_bias)(x.data_ptr(),w.data_ptr(),a.data_ptr(),s.data_ptr(),
                                                     bias->data_ptr(),y.data_ptr(),m,n,k,stream);
    } else {
        auto launch=flash ? (tile64 ? cutlass_int8_rowwise_bf16out_t64x128 : cutlass_int8_rowwise_bf16out)
                          : (tile64 ? qi_cutlass_int8_rowwise_bf16out_t64x128 : qi_cutlass_int8_rowwise_bf16out);
        status=launch(
                x.data_ptr(),w.data_ptr(),a.data_ptr(),s.data_ptr(),y.data_ptr(),m,n,k,stream);
    }
    TORCH_CHECK(!status,"CUTLASS failed: ",status);
}
static void attention(const Tensor& q,const Tensor& k,const Tensor& v,Tensor o,Tensor lse) {
    check(q,q,at::kBFloat16); check(k,q,at::kBFloat16); check(v,q,at::kBFloat16);
    check(o,q,at::kBFloat16); check(lse,q,at::kFloat);
    TORCH_CHECK(q.dim()==4 && k.dim()==4 && q.size(0)==1 && k.size(0)==1 && q.size(2)==24 &&
                k.size(2)==24 && q.size(3)==128 && k.size(3)==128 && k.sizes()==v.sizes() &&
                q.sizes()==o.sizes() && lse.sizes()==at::IntArrayRef({1,24,q.size(1)}));
    c10::cuda::CUDAGuard guard(q.device());
    fvk_attention_fa2_fwd_bf16(q.data_ptr(),k.data_ptr(),v.data_ptr(),o.data_ptr(),lse.data_ptr(),
        nullptr,nullptr,1,q.size(1),k.size(1),24,24,128,
        q.stride(0),q.stride(1),q.stride(2),k.stride(0),k.stride(1),k.stride(2),
        v.stride(0),v.stride(1),v.stride(2),o.stride(0),o.stride(1),o.stride(2),
        1.f/std::sqrt(128.f),0,at::cuda::getCurrentCUDAStream());
}
TORCH_LIBRARY(qi_orin, m) {
    m.def("quant_out(Tensor x, Tensor(a!) q, Tensor(b!) scales, bool flash) -> ()");
    m.def("dequant_out(Tensor x, Tensor a, Tensor w, Tensor(a!) y) -> ()");
    m.def("gemm_out(Tensor x, Tensor w, Tensor a, Tensor s, Tensor? bias, Tensor(a!) y, bool flash, bool tile64=False) -> ()");
    m.def("attention_out(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!) lse) -> ()");
}
TORCH_LIBRARY_IMPL(qi_orin, CUDA, m) {
    m.impl("quant_out",quant); m.impl("dequant_out",dequant);
    m.impl("gemm_out",gemm); m.impl("attention_out",attention);
}

// All four schemas write preallocated outputs whose metadata is already known.
TORCH_LIBRARY_IMPL(qi_orin, Meta, m) {
    m.impl("quant_out", +[](const Tensor&,Tensor,Tensor,bool) {});
    m.impl("dequant_out", +[](const Tensor&,const Tensor&,const Tensor&,Tensor) {});
    m.impl("gemm_out", +[](const Tensor&,const Tensor&,const Tensor&,const Tensor&,
                          const c10::optional<Tensor>&,Tensor,bool,bool) {});
    m.impl("attention_out", +[](const Tensor&,const Tensor&,const Tensor&,Tensor,Tensor) {});
}
