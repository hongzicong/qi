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
void gemm_meta(const Tensor& q, const Tensor& w, const Tensor& scales, const Tensor& row,
               const std::optional<Tensor>& bias, Tensor out) {
    operand(q,q,at::kChar); operand(w,q,Bits == 4 ? at::kByte : at::kChar);
    operand(scales,q,at::kFloat); operand(row,q,at::kFloat); operand(out,q,at::kBFloat16);
    TORCH_CHECK(q.dim()==2 && w.dim()==2 && q.size(1)%32==0 && w.size(0)%8==0 &&
                w.size(1)*(8/Bits)==q.size(1) && scales.dim()==1 && scales.numel()==w.size(0) &&
                row.dim()==1 && row.numel()==q.size(0) &&
                out.sizes()==at::IntArrayRef({q.size(0),w.size(0)}), "Invalid SteerQuant shapes");
    if (bias) {
        operand(*bias,q,at::kBFloat16);
        TORCH_CHECK(bias->dim()==1 && bias->numel()==w.size(0),"Invalid bias");
    }
}

template<int Bits>
void meta(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
          const Tensor& clips, const Tensor& gains, const Tensor& step,
          const std::optional<Tensor>& bias, Tensor q, Tensor row, Tensor out) {
    gemm_meta<Bits>(q,w,scales,row,bias,out);
    operand(x,q,at::kBFloat16); operand(step,x,at::kInt);
    for (const auto& t : {inverse,clips,gains}) operand(t,x,at::kFloat);
    TORCH_CHECK(x.sizes()==q.sizes() && inverse.dim()==1 && inverse.numel()==x.size(1) &&
                clips.dim()==1 && gains.sizes()==at::IntArrayRef({clips.numel(),x.size(0)}) &&
                step.numel()==1, "Invalid SteerQuant schedule");
}

void check_gemm(const Tensor& q, const Tensor& w, const Tensor& scales, const Tensor& row,
                const std::optional<Tensor>& bias, const Tensor& out) {
    auto prop=at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major==8 && prop->minor==7,"Expected SM87");
    for (const auto& t : {q,w,scales,row}) at::assert_no_overlap(out,t);
    for (const auto& t : {q,w,out,scales}) TORCH_CHECK(uintptr_t(t.data_ptr())%16==0,"Unaligned operand");
    if (bias) {
        at::assert_no_overlap(out,*bias);
        TORCH_CHECK(uintptr_t(bias->data_ptr())%16==0,"Unaligned bias");
    }
}

// Input is already encoded by the fused AdaLN producer.
template<int Bits>
void gemm(const Tensor& q, const Tensor& w, const Tensor& scales, const Tensor& row,
          const std::optional<Tensor>& bias, Tensor out) {
    gemm_meta<Bits>(q,w,scales,row,bias,out);
    c10::cuda::CUDAGuard guard(q.device());
    check_gemm(q,w,scales,row,bias,out);
    using Storage = std::conditional_t<Bits == 4, PackedElementB, int8_t>;
    launch_steer_gemm<cutlass::bfloat16_t,128,128,64,128,Storage>(
        q,w,row,scales,bias,out,at::cuda::getCurrentCUDAStream());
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

void encode(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
            const Tensor& clips, const Tensor& gains, const Tensor& step,
            const std::optional<Tensor>& bias, Tensor q, Tensor row, Tensor out) {
    check_gemm(q,w,scales,row,bias,out);
    for (const auto& dest : {q,row,out}) {
        for (const auto& src : {x,w,scales,inverse,clips,gains,step}) at::assert_no_overlap(dest,src);
        if (bias) at::assert_no_overlap(dest,*bias);
    }
    at::assert_no_overlap(q,row);
    auto stream=at::cuda::getCurrentCUDAStream();
    quant_rows<<<x.size(0),256,0,stream>>>(x.data_ptr<at::BFloat16>(),inverse.data_ptr<float>(),
        clips.data_ptr<float>(),gains.data_ptr<float>(),step.data_ptr<int>(),clips.numel(),
        x.size(0),x.size(1),q.data_ptr<int8_t>(),row.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int Bits, int TileM>
void linear(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
            const Tensor& clips, const Tensor& gains, const Tensor& step,
            const std::optional<Tensor>& bias, Tensor q, Tensor row, Tensor out) {
    meta<Bits>(x,w,scales,inverse,clips,gains,step,bias,q,row,out);
    c10::cuda::CUDAGuard guard(x.device());
    encode(x,w,scales,inverse,clips,gains,step,bias,q,row,out);
    using Storage = std::conditional_t<Bits == 4, PackedElementB, int8_t>;
    launch_steer_gemm<cutlass::bfloat16_t,TileM,128,64,128,Storage>(
        q,w,row,scales,bias,out,at::cuda::getCurrentCUDAStream());
}

template<int Bits>
void gated_meta(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
                const Tensor& clips, const Tensor& gains, const Tensor& step,
                const std::optional<Tensor>& bias, const Tensor& gate, const Tensor& residual,
                Tensor q, Tensor row, Tensor out) {
    meta<Bits>(x,w,scales,inverse,clips,gains,step,bias,q,row,out);
    for (const auto& t : {gate,residual}) {
        TORCH_CHECK(t.device()==x.device() && t.scalar_type()==at::kBFloat16 &&
                    t.sizes()==out.sizes() && t.stride(1)==1 && t.stride(0)>=out.size(1) &&
                    t.stride(0)%8==0, "Invalid gate or residual layout");
    }
}

template<int Bits>
void gated(const Tensor& x, const Tensor& w, const Tensor& scales, const Tensor& inverse,
           const Tensor& clips, const Tensor& gains, const Tensor& step,
           const std::optional<Tensor>& bias, const Tensor& gate, const Tensor& residual,
           Tensor q, Tensor row, Tensor out) {
    gated_meta<Bits>(x,w,scales,inverse,clips,gains,step,bias,gate,residual,q,row,out);
    c10::cuda::CUDAGuard guard(x.device());
    for (const auto& t : {gate,residual}) {
        TORCH_CHECK(uintptr_t(t.data_ptr())%16==0,"Unaligned gate or residual");
        for (const auto& dest : {q,row,out}) at::assert_no_overlap(dest,t);
    }
    encode(x,w,scales,inverse,clips,gains,step,bias,q,row,out);
    using Storage = std::conditional_t<Bits == 4, PackedElementB, int8_t>;
    launch_steer_gated<Storage>(q,w,row,scales,bias,gate,residual,out,at::cuda::getCurrentCUDAStream());
}

constexpr auto signature = "(Tensor x, Tensor packed, Tensor scales, Tensor inverse, Tensor clips, Tensor gains, Tensor step, Tensor? bias, Tensor(a!) q, Tensor(b!) row_scales, Tensor(c!) out) -> ()";

template<int Bits>
void register_linear(torch::Library& m) {
    for (const auto* name : {"linear_out", "linear_128_out"}) {
        m.def((std::string(name) + signature).c_str());
        m.impl(name, torch::kMeta, &meta<Bits>);
    }
    m.def("gemm_128_out(Tensor q, Tensor packed, Tensor scales, Tensor row_scales, Tensor? bias, Tensor(a!) out) -> ()");
    m.impl("gemm_128_out", torch::kMeta, &gemm_meta<Bits>);
    m.impl("gemm_128_out", torch::kCUDA, &gemm<Bits>);
    m.def("gated_128_out(Tensor x, Tensor packed, Tensor scales, Tensor inverse, Tensor clips, Tensor gains, Tensor step, Tensor? bias, Tensor gate, Tensor residual, Tensor(a!) q, Tensor(b!) row_scales, Tensor(c!) out) -> ()");
    m.impl("gated_128_out", torch::kMeta, &gated_meta<Bits>);
    m.impl("gated_128_out", torch::kCUDA, &gated<Bits>);
    m.impl("linear_out", torch::kCUDA, &linear<Bits, 256>);
    m.impl("linear_128_out", torch::kCUDA, &linear<Bits, 128>);
}
}
TORCH_LIBRARY(qi_w4a8, m) { register_linear<4>(m); }
TORCH_LIBRARY(qi_w8a8_steer, m) { register_linear<8>(m); }
