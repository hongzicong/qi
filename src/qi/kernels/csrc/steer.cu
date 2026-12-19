#include "../third_party/steerquant/packed_gemm.cuh"
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>

namespace {
using at::Tensor;

void operand(const Tensor& t, const Tensor& x, at::ScalarType type) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type && t.is_contiguous()
                && t.numel() > 0 && t.numel() < INT_MAX, "Invalid device, dtype, size or strides");
}

template<int Bits>
void meta(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
          const Tensor& clips, const Tensor& gains, const Tensor& step,
          const std::optional<Tensor>& bias, Tensor q, Tensor row, Tensor out) {
    operand(x,x,at::kBFloat16); operand(w,x,Bits == 4 ? at::kByte : at::kChar); operand(step,x,at::kInt);
    for (const auto& t : {scales,inverse,clips,gains,row}) operand(t,x,at::kFloat);
    operand(q,x,at::kChar); operand(out,x,at::kBFloat16);
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)%32==0 && w.size(0)%8==0 &&
                w.size(1)*(8/Bits)==x.size(1) && scales.dim()==1 && scales.numel()==w.size(0) &&
                inverse.dim()==1 && inverse.numel()==x.size(1) && clips.dim()==1 &&
                gains.sizes()==at::IntArrayRef({clips.numel(),x.size(0)}) && step.numel()==1 &&
                q.sizes()==x.sizes() && row.dim()==1 && row.numel()==x.size(0) &&
                out.sizes()==at::IntArrayRef({x.size(0),w.size(0)}), "Invalid SteerQuant shapes");
    if (bias) {
        operand(*bias,x,at::kBFloat16);
        TORCH_CHECK(bias->dim()==1 && bias->numel()==w.size(0),"Invalid bias");
    }
}

__global__ void quant_rows(const at::BFloat16* x, const float* inverse, const float* clips,
                           const float* gains, const int* step, int calls, int m, int k,
                           int8_t* q, float* row_scales) {
    int r=blockIdx.x, s=*step;
    CUDA_KERNEL_ASSERT(s>=0 && s<calls);
    float gain=gains[s*m+r], clip=clips[s], multiplier=gain/clip;
    if (threadIdx.x==0) row_scales[r]=clip/gain;
    for (int c=threadIdx.x;c<k;c+=blockDim.x) {
        float value=float(x[r*k+c])*inverse[c];
        q[r*k+c]=__float2int_rn(fminf(127.f,fmaxf(-127.f,value*multiplier)));
    }
}

template<int Bits, int TileM>
void linear(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
            const Tensor& clips, const Tensor& gains, const Tensor& step,
            const std::optional<Tensor>& bias, Tensor q, Tensor row, Tensor out) {
    meta<Bits>(x,w,scales,inverse,clips,gains,step,bias,q,row,out);
    c10::cuda::CUDAGuard guard(x.device());
    auto prop=at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major==8 && prop->minor==7,"Expected SM87");
    for (const auto& dest : {q,row,out}) {
        for (const auto& src : {x,w,scales,inverse,clips,gains,step}) at::assert_no_overlap(dest,src);
        if (bias) at::assert_no_overlap(dest,*bias);
    }
    at::assert_no_overlap(q,row); at::assert_no_overlap(out,row); at::assert_no_overlap(q,out);
    for (const auto& t : {q,w,out,scales}) TORCH_CHECK(uintptr_t(t.data_ptr())%16==0,"Unaligned operand");
    if (bias) TORCH_CHECK(uintptr_t(bias->data_ptr())%16==0,"Unaligned bias");
    auto stream=at::cuda::getCurrentCUDAStream();
    quant_rows<<<x.size(0),256,0,stream>>>(x.data_ptr<at::BFloat16>(),inverse.data_ptr<float>(),
        clips.data_ptr<float>(),gains.data_ptr<float>(),step.data_ptr<int>(),clips.numel(),
        x.size(0),x.size(1),q.data_ptr<int8_t>(),row.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    using Storage = std::conditional_t<Bits == 4, PackedElementB, int8_t>;
    launch_steer_gemm<cutlass::bfloat16_t, TileM, 128, 64, 128, Storage>(q,w,row,scales,bias,out,stream);
}
}
namespace {
constexpr auto signature = "(Tensor x, Tensor packed, Tensor scales, Tensor inverse, Tensor clips, Tensor gains, Tensor step, Tensor? bias, Tensor(a!) q, Tensor(b!) row_scales, Tensor(c!) out) -> ()";

template<int Bits>
void register_linear(torch::Library& m) {
    for (const auto* name : {"linear_out", "linear_128_out"}) {
        m.def((std::string(name) + signature).c_str());
        m.impl(name, torch::kMeta, &meta<Bits>);
    }
    m.impl("linear_out", torch::kCUDA, &linear<Bits, 256>);
    m.impl("linear_128_out", torch::kCUDA, &linear<Bits, 128>);
}
}
TORCH_LIBRARY(qi_w4a8, m) { register_linear<4>(m); }
TORCH_LIBRARY(qi_w8a8_steer, m) { register_linear<8>(m); }
