// Benchmark entry to the original SteerQuant translation unit's internal GEMM.
#include "w4a8.cu"
void bench_w4_raw(torch::Tensor x, torch::Tensor w, torch::Tensor a, torch::Tensor s, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && w.device()==x.device() && a.device()==x.device() &&
              s.device()==x.device() && out.device()==x.device());
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && a.is_contiguous() &&
              s.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(x.scalar_type()==at::kChar && w.scalar_type()==at::kByte &&
              a.scalar_type()==at::kFloat && s.scalar_type()==at::kFloat && out.scalar_type()==at::kBFloat16);
  TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)%32==0 && w.size(0)%8==0 &&
              w.size(1)*2==x.size(1) && a.numel()==x.size(0) && s.numel()==w.size(0) &&
              out.sizes()==at::IntArrayRef({x.size(0),w.size(0)}));
  c10::cuda::CUDAGuard guard(x.device());
  launch_packed_w4a8_gemm<cutlass::bfloat16_t>(x,w,a,s,std::nullopt,std::nullopt,std::nullopt,1,0,
                                                out,at::cuda::getCurrentCUDAStream());
}
TORCH_LIBRARY(qi_orin_w4bench,m) {
  m.def("gemm_out(Tensor x, Tensor w, Tensor a, Tensor s, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(qi_orin_w4bench,CUDA,m) { m.impl("gemm_out",bench_w4_raw); }
