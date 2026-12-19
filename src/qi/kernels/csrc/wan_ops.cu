// Wan BF16 elementwise operations on caller-owned outputs.
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <climits>

namespace {
using at::Tensor;
using BF = at::BFloat16;

void check(const Tensor& x, const Tensor& t, at::ScalarType type) {
    TORCH_CHECK(t.device()==x.device() && t.scalar_type()==type && t.is_contiguous() &&
                t.numel()>0 && t.numel()<INT_MAX, "Invalid device, dtype, layout or size");
}
void distinct(const Tensor& out, std::initializer_list<Tensor> inputs) {
    for (const auto& t: inputs) at::assert_no_overlap(out,t);
}

void gelu_meta(const Tensor& x,const Tensor& bias,Tensor y) {
    check(x,x,at::kBFloat16); check(x,bias,at::kBFloat16); check(x,y,at::kBFloat16);
    TORCH_CHECK(x.dim()==2 && bias.dim()==1 && bias.size(0)==x.size(1) && y.sizes()==x.sizes());
}
// FlashRT bias_gelu_inplace_bf16_strict rounding boundary (33be2af).
__global__ void bias_gelu(const BF* x,const BF* b,BF* y,int n,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        float v=float(BF(float(x[i])+float(b[i%k])));
        y[i]=BF(0.5f*v*(1.f+tanhf(0.7978845608f*(v+0.044715f*v*v*v))));
    }
}
void gelu(const Tensor& x,const Tensor& b,Tensor y) {
    gelu_meta(x,b,y); distinct(y,{x,b}); c10::cuda::CUDAGuard guard(x.device());
    bias_gelu<<<(x.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<BF>(),b.data_ptr<BF>(),y.data_ptr<BF>(),x.numel(),x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void norm_meta(const Tensor& residual,const Tensor& x,const Tensor& scale,const Tensor& shift,
               double eps,Tensor y) {
    for (const auto& t:{residual,x,scale,shift,y}) check(x,t,at::kBFloat16);
    TORCH_CHECK(x.dim()==2 && residual.sizes()==x.sizes() && y.sizes()==x.sizes() &&
                scale.dim()==2 && scale.size(1)==x.size(1) && x.size(0)%scale.size(0)==0 &&
                shift.sizes()==scale.sizes() && std::isfinite(eps) && eps>0.);
}
__device__ float block_sum(float v,float* shared) {
    int tid=threadIdx.x;
    shared[tid]=v;
    __syncthreads();
    for(int stride=blockDim.x/2;stride>0;stride/=2) {
        if(tid<stride) shared[tid]+=shared[tid+stride];
        __syncthreads();
    }
    float sum=shared[0];
    __syncthreads();
    return sum;
}
__global__ void ln_mod(const BF* residual,const BF* x,const BF* scale,const BF* shift,BF* y,
                       int k,int span,float eps) {
    __shared__ float scratch[256];
    int r=blockIdx.x,base=r*k,group=(r/span)*k;
    float sum=0.f;
    for(int j=threadIdx.x;j<k;j+=blockDim.x) {
        y[base+j]=BF(float(residual[base+j])+float(x[base+j]));
        sum+=float(y[base+j]);
    }
    float mean=block_sum(sum,scratch)/k, squares=0.f;
    for(int j=threadIdx.x;j<k;j+=blockDim.x) {
        float d=float(y[base+j])-mean;
        squares+=d*d;
    }
    float inv=rsqrtf(block_sum(squares,scratch)/k+eps);
    for(int j=threadIdx.x;j<k;j+=blockDim.x) {
        BF norm=BF((float(y[base+j])-mean)*inv), factor=BF(1.f+float(scale[group+j]));
        BF product=BF(float(norm)*float(factor));
        y[base+j]=BF(float(product)+float(shift[group+j]));
    }
}
void norm_cuda(const Tensor& r,const Tensor& x,const Tensor& s,const Tensor& h,double eps,Tensor y) {
    norm_meta(r,x,s,h,eps,y); distinct(y,{r,x,s,h}); c10::cuda::CUDAGuard guard(x.device());
    ln_mod<<<x.size(0),256,0,at::cuda::getCurrentCUDAStream()>>>(r.data_ptr<BF>(),x.data_ptr<BF>(),
        s.data_ptr<BF>(),h.data_ptr<BF>(),y.data_ptr<BF>(),x.size(1),x.size(0)/s.size(0),eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rope_meta(const Tensor& q,const Tensor& k,const Tensor& f,const Tensor& pos,Tensor qo,Tensor ko) {
    for(const auto& t:{q,k,qo,ko}) check(q,t,at::kBFloat16);
    check(q,f,at::kComplexDouble); check(q,pos,at::kLong);
    TORCH_CHECK(q.dim()==3 && q.sizes()==k.sizes() && q.sizes()==qo.sizes() && q.sizes()==ko.sizes() &&
                q.size(2)%2==0 && pos.dim()==1 && pos.numel()==q.size(0) && f.dim()==2 && f.size(1)==q.size(2)/2);
}
__device__ void rotate_pair(const BF* x,BF* y,int i,double c,double s) {
    double a=float(x[2*i]),b=float(x[2*i+1]);
    y[2*i]=BF(float(a*c-b*s)); y[2*i+1]=BF(float(b*c+a*s));
}
__global__ void rope_all(const BF* q,const BF* k,const c10::complex<double>* f,const int64_t* pos,
                         BF* qo,BF* ko,int n,int heads,int half,int positions) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto p=pos[i/(heads*half)];
    CUDA_KERNEL_ASSERT(p>=0 && p<positions);
    auto z=f[p*half+i%half];
    rotate_pair(q,qo,i,z.real(),z.imag()); rotate_pair(k,ko,i,z.real(),z.imag());
}
void rope(const Tensor& q,const Tensor& k,const Tensor& f,const Tensor& p,Tensor qo,Tensor ko) {
    rope_meta(q,k,f,p,qo,ko); distinct(qo,{q,k,f,p,ko}); distinct(ko,{q,k,f,p});
    c10::cuda::CUDAGuard guard(q.device()); int n=q.numel()/2;
    rope_all<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(q.data_ptr<BF>(),k.data_ptr<BF>(),
        f.data_ptr<c10::complex<double>>(),p.data_ptr<int64_t>(),qo.data_ptr<BF>(),ko.data_ptr<BF>(),
        n,q.size(1),q.size(2)/2,f.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY(qi_wan,m) {
    m.def("bias_gelu_out(Tensor x, Tensor bias, Tensor(a!) out) -> ()");
    m.def("residual_ln_mod_out(Tensor residual, Tensor x, Tensor scale, Tensor shift, float eps, Tensor(a!) out) -> ()");
    m.def("rope_out(Tensor q, Tensor k, Tensor freqs, Tensor positions, Tensor(a!) qout, Tensor(b!) kout) -> ()");
}
TORCH_LIBRARY_IMPL(qi_wan, CUDA,m) {
    m.impl("bias_gelu_out",gelu); m.impl("residual_ln_mod_out",norm_cuda); m.impl("rope_out",rope);
}
TORCH_LIBRARY_IMPL(qi_wan, Meta,m) {
    m.impl("bias_gelu_out",gelu_meta); m.impl("residual_ln_mod_out",norm_meta); m.impl("rope_out",rope_meta);
}

// Symmetric, pre-calibrated per-tensor activation scale. No reductions or host reads.
namespace {
void static_meta(const Tensor& x, const Tensor& scale, Tensor out) {
    check(x,x,at::kBFloat16);
    check(x,scale,at::kFloat);
    check(x,out,at::kChar);
    TORCH_CHECK(scale.numel()==1 && x.sizes()==out.sizes(), "Expected a scalar step and equal shapes");
}
__global__ void quantize_static(const BF* x, const float* scale, int8_t* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float delta=*scale;
    CUDA_KERNEL_ASSERT(isfinite(delta) && delta>0.f);
    out[i]=__float2int_rn(fminf(127.f,fmaxf(-127.f,float(x[i])/delta)));
}
void static_cuda(const Tensor& x,const Tensor& scale,Tensor out) {
    static_meta(x,scale,out);
    distinct(out,{x,scale});
    c10::cuda::CUDAGuard guard(x.device());
    int64_t n=x.numel();
    quantize_static<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<BF>(),scale.data_ptr<float>(),out.data_ptr<int8_t>(),int(n));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
TORCH_LIBRARY_FRAGMENT(qi_wan,m) {
    m.def("static_int8_out(Tensor x, Tensor scale, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(qi_wan, CUDA,m) { m.impl("static_int8_out",static_cuda); }
TORCH_LIBRARY_IMPL(qi_wan, Meta,m) { m.impl("static_int8_out",static_meta); }
