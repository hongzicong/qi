// Fixed batch-one SpaceDreamer operators. All indices and schedule steps stay on device.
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
using Complex = c10::complex<double>;

void check(const Tensor& ref, const Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device()==ref.device() && t.scalar_type()==dtype && t.is_contiguous() &&
                t.numel()>0 && t.numel()<INT_MAX, "Unexpected SpaceDreamer tensor");
}

void disjoint(const Tensor& dst, std::initializer_list<Tensor> inputs) {
    for (const auto& t : inputs) at::assert_no_overlap(dst,t);
}

// Gather the original RoPE phases, rotate Q/K and write V into the matching
// slice of joint attention. Once projected on short tokens, Q/K/V are already
// compact, whereas the phase table always uses the original spatiotemporal IDs.
void gather_meta(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& f,
                 const Tensor& pos, Tensor qo, Tensor ko, Tensor vo) {
    for (const auto& t : {q,k,v,qo,ko,vo}) check(q,t,at::kBFloat16);
    check(q,f,at::kComplexDouble); check(q,pos,at::kLong);
    TORCH_CHECK(q.dim()==3 && q.size(2)==128 && q.sizes()==k.sizes() && q.sizes()==v.sizes() &&
                f.dim()==2 && f.size(1)==64 && pos.dim()==1 &&
                (q.size(0)==pos.size(0) || q.size(0)==f.size(0)) &&
                qo.sizes()==at::IntArrayRef({pos.size(0),q.size(1),128}) &&
                ko.sizes()==qo.sizes() && vo.sizes()==qo.sizes(), "Invalid QKV/position layout");
}

__device__ __forceinline__ void rotate(const BF* x, BF* y, double c, double s) {
    double a=float(x[0]), b=float(x[1]);
    y[0]=BF(float(a*c-b*s)); y[1]=BF(float(a*s+b*c));
}

__global__ void gather_rope(const BF* q, const BF* k, const BF* v, const Complex* freq,
                            const int64_t* pos, BF* qo, BF* ko, BF* vo,
                            int heads, int length, bool full) {
    int row=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=heads*64) return;
    const int64_t original=pos[row];
    CUDA_KERNEL_ASSERT(original>=0 && original<length);
    int src=((full ? int(original) : row)*heads*64+i)*2;
    int dst=(row*heads*64+i)*2;
    auto z=freq[original*64+(i%64)];
    rotate(q+src,qo+dst,z.real(),z.imag());
    rotate(k+src,ko+dst,z.real(),z.imag());
    vo[dst]=v[src]; vo[dst+1]=v[src+1];
}

void gather_cuda(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& f,
                 const Tensor& pos, Tensor qo, Tensor ko, Tensor vo) {
    gather_meta(q,k,v,f,pos,qo,ko,vo);
    disjoint(qo,{q,k,v,f,pos,ko,vo}); disjoint(ko,{q,k,v,f,pos,vo}); disjoint(vo,{q,k,v,f,pos});
    c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(pos.numel()<=65535, "Too many token rows");
    dim3 grid((q.size(1)*64+255)/256,pos.numel());
    gather_rope<<<grid,256,0,at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<BF>(),k.data_ptr<BF>(),v.data_ptr<BF>(),f.data_ptr<Complex>(),
        pos.data_ptr<int64_t>(),qo.data_ptr<BF>(),ko.data_ptr<BF>(),vo.data_ptr<BF>(),
        q.size(1),f.size(0),q.size(0)==f.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Gather tokens, timestep and the six modulation fields in one vectorized pass.
void compact_meta(const Tensor& x, const Tensor& t, const Tensor& mod, const Tensor& pos,
                  Tensor xo, Tensor to, Tensor mo) {
    for (const auto& a : {x,t,mod,xo,to,mo}) check(x,a,at::kBFloat16);
    check(x,pos,at::kLong);
    TORCH_CHECK(pos.dim()==1 && pos.numel()<=576 && x.sizes()==at::IntArrayRef({576,3072}) &&
                t.sizes()==x.sizes() && mod.sizes()==at::IntArrayRef({576,6,3072}) &&
                xo.sizes()==at::IntArrayRef({pos.numel(),3072}) && to.sizes()==xo.sizes() &&
                mo.sizes()==at::IntArrayRef({pos.numel(),6,3072}), "Invalid video token shape");
}

__global__ void compact(const int4* x, const int4* t, const int4* mod, const int64_t* pos,
                        int4* xo, int4* to, int4* mo) {
    constexpr int cols=3072/8;
    int r=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    int64_t src=pos[r];
    CUDA_KERNEL_ASSERT(src>=0 && src<576);
    if (j<cols) xo[r*cols+j]=x[src*cols+j];
    else if (j<2*cols) to[r*cols+j-cols]=t[src*cols+j-cols];
    else mo[r*6*cols+j-2*cols]=mod[src*6*cols+j-2*cols];
}

void compact_cuda(const Tensor& x, const Tensor& t, const Tensor& mod, const Tensor& pos,
                  Tensor xo, Tensor to, Tensor mo) {
    compact_meta(x,t,mod,pos,xo,to,mo);
    disjoint(xo,{x,t,mod,pos,to,mo}); disjoint(to,{x,t,mod,pos,mo}); disjoint(mo,{x,t,mod,pos});
    c10::cuda::CUDAGuard guard(x.device());
    auto vec=[](const Tensor& a) {
        TORCH_CHECK(uintptr_t(a.data_ptr())%16==0,"Unaligned video token");
        return reinterpret_cast<int4*>(a.data_ptr());
    };
    compact<<<dim3(12,pos.numel()),256,0,at::cuda::getCurrentCUDAStream()>>>(
        vec(x),vec(t),vec(mod),pos.data_ptr<int64_t>(),vec(xo),vec(to),vec(mo));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// A single writer per original position. Merge the sorted short update with
// step-zero velocity and undo patchification directly in channels-last layout.
void scatter_meta(const Tensor& base, const Tensor& delta, const Tensor& pos, Tensor out) {
    for (const auto& a : {base,delta,out}) check(base,a,at::kBFloat16);
    check(base,pos,at::kLong);
    TORCH_CHECK(base.sizes()==at::IntArrayRef({576,576}) && pos.dim()==1 && pos.numel()<=576 &&
                delta.sizes()==at::IntArrayRef({pos.numel(),576}) &&
                out.sizes()==at::IntArrayRef({9,16,16,144}), "Expected video patches [1,2,2,144]");
}

__global__ void scatter_velocity(const BF* base, const BF* update, const int64_t* pos,
                                 BF* out, int m) {
    int p=blockIdx.x;
    if (p<m && threadIdx.x==0) {
        CUDA_KERNEL_ASSERT(pos[p]>=0 && pos[p]<576 && (p==0 || pos[p-1]<pos[p]));
    }
    int lo=0,hi=m;
    while (lo<hi) {
        int mid=(lo+hi)/2;
        if (pos[mid]<p) lo=mid+1;
        else hi=mid;
    }
    const BF* src=(lo<m && pos[lo]==p) ? update+lo*576 : base+p*576;
    int top_left=(p/8)*32+(p%8)*2;
    for (int i=threadIdx.x;i<576;i+=blockDim.x) {
        int corner=i/144;
        out[(top_left+(corner/2)*16+corner%2)*144+i%144]=src[i];
    }
}

void scatter_cuda(const Tensor& base, const Tensor& delta, const Tensor& pos, Tensor out) {
    scatter_meta(base,delta,pos,out); disjoint(out,{base,delta,pos});
    c10::cuda::CUDAGuard guard(base.device());
    scatter_velocity<<<576,192,0,at::cuda::getCurrentCUDAStream()>>>(
        base.data_ptr<BF>(),delta.data_ptr<BF>(),pos.data_ptr<int64_t>(),out.data_ptr<BF>(),pos.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

TORCH_LIBRARY_FRAGMENT(qi_wan,m) {
    m.def("gather_rope_out(Tensor q, Tensor k, Tensor v, Tensor freqs, Tensor positions, Tensor(a!) qo, Tensor(b!) ko, Tensor(c!) vo) -> ()");
    m.def("compact_video_out(Tensor x, Tensor t, Tensor modulation, Tensor positions, Tensor(a!) xo, Tensor(b!) to, Tensor(c!) mo) -> ()");
    m.def("scatter_velocity_out(Tensor base, Tensor update, Tensor positions, Tensor(a!) out) -> ()");
}
TORCH_LIBRARY_IMPL(qi_wan,Meta,m) {
    m.impl("gather_rope_out",gather_meta);
    m.impl("compact_video_out",compact_meta);
    m.impl("scatter_velocity_out",scatter_meta);
}
TORCH_LIBRARY_IMPL(qi_wan,CUDA,m) {
    m.impl("gather_rope_out",gather_cuda);
    m.impl("compact_video_out",compact_cuda);
    m.impl("scatter_velocity_out",scatter_cuda);
}

namespace {
// One vectorized Welford reduction per video token. Retain BF16 boundaries
// between normalization, modulation and the existing SteerQuant A8 formula.
struct Moments {
    float mean, m2, count;
    __device__ void add(float x) {
        count+=1.f;
        float d=x-mean;
        mean+=d*(1.f/count);
        m2+=d*(x-mean);
    }
    __device__ void merge(Moments b) {
        float d=b.mean-mean;
        // Equal populations at every level for 3072 features. A balanced
        // mean matches the pinned Torch vectorized LayerNorm rounding.
        mean=(mean+b.mean)*0.5f;
        m2=m2+b.m2+d*d*count*0.5f;
        count+=b.count;
    }
};
constexpr int width=3072;
constexpr int threads=128;
struct alignas(8) B4 { BF a[4]; };
struct alignas(4) I4 { int8_t a[4]; };

__global__ void adaln_quant(const B4* x, const B4* scale, const B4* shift, int stride,
                             const float4* inv, const float* clips, const float* gains,
                             const int* step, int steps, float eps, I4* q, float* rows) {
    constexpr int vecs=width/4;
    int r=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32, s=*step;
    CUDA_KERNEL_ASSERT(s>=0 && s<steps);
    const float clip=clips[s], gain=gains[s*gridDim.x+r];
    const float mul=gain/clip;
    if (tid==0) rows[r]=clip/gain;
    Moments v{0.f,0.f,0.f};
    B4 values[vecs/threads];
    #pragma unroll
    for (int j=0;j<vecs/threads;j++) {
        values[j]=x[r*vecs+j*threads+tid];
        #pragma unroll
        for (int i=0;i<4;i++) v.add(float(values[j].a[i]));
    }
    #pragma unroll
    for (int d=16;d>0;d/=2) {
        Moments b{__shfl_down_sync(0xffffffff,v.mean,d),
                  __shfl_down_sync(0xffffffff,v.m2,d),
                  __shfl_down_sync(0xffffffff,v.count,d)};
        v.merge(b);
    }
    __shared__ Moments partial[threads/32];
    if (lane==0) partial[warp]=v;
    __syncthreads();
    #pragma unroll
    for (int d=threads/64;d>0;d/=2) {
        if (lane==0 && warp<d) partial[warp].merge(partial[warp+d]);
        __syncthreads();
    }
    float mean=partial[0].mean, std_inv=rsqrtf(partial[0].m2/width+eps);
    #pragma unroll
    for (int j=0;j<vecs/threads;j++) {
        int col=j*threads+tid;
        B4 a=scale[r*stride+col], b=shift[r*stride+col];
        float4 d=inv[col];
        float inverse[4]={d.x,d.y,d.z,d.w};
        I4 result;
        #pragma unroll
        for (int i=0;i<4;i++) {
            BF norm=BF((float(values[j].a[i])-mean)*std_inv);
            BF product=BF(float(norm)*float(BF(1.f+float(a.a[i]))));
            BF modulated=BF(float(product)+float(b.a[i]));
            float value=float(modulated)*inverse[i]*mul;
            result.a[i]=__float2int_rn(fminf(127.f,fmaxf(-127.f,value)));
        }
        q[r*vecs+col]=result;
    }
}

void adaln_meta(const Tensor& x, const Tensor& scale, const Tensor& shift, double eps,
                const Tensor& inv, const Tensor& clips, const Tensor& gains,
                const Tensor& step, Tensor q, Tensor rows) {
    check(x,x,at::kBFloat16); check(x,q,at::kChar); check(x,step,at::kInt);
    for (const auto& a : {inv,clips,gains,rows}) check(x,a,at::kFloat);
    TORCH_CHECK(x.dim()==2 && x.size(1)==width && x.size(0)<=576 && q.sizes()==x.sizes() &&
                rows.dim()==1 && rows.numel()==x.size(0) && inv.dim()==1 && inv.numel()==width &&
                clips.dim()==1 && step.numel()==1 && std::isfinite(eps) && eps>0 &&
                gains.sizes()==at::IntArrayRef({clips.numel(),x.size(0)}),
                "Invalid video AdaLN schedule");
    for (const auto& a : {scale,shift}) {
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==at::kBFloat16 &&
                    a.sizes()==x.sizes() && a.stride(1)==1 && a.stride(0)>=width &&
                    a.stride(0)%4==0 && a.stride(0)<=INT_MAX/576 &&
                    a.stride(0)==scale.stride(0), "Invalid modulation layout");
    }
}

void adaln_cuda(const Tensor& x, const Tensor& scale, const Tensor& shift, double eps,
                const Tensor& inv, const Tensor& clips, const Tensor& gains,
                const Tensor& step, Tensor q, Tensor rows) {
    adaln_meta(x,scale,shift,eps,inv,clips,gains,step,q,rows);
    disjoint(q,{x,scale,shift,inv,clips,gains,step,rows});
    disjoint(rows,{x,scale,shift,inv,clips,gains,step});
    for (const auto& a : {x,scale,shift}) TORCH_CHECK(uintptr_t(a.data_ptr())%8==0,"Unaligned BF16");
    TORCH_CHECK(uintptr_t(inv.data_ptr())%16==0 && uintptr_t(q.data_ptr())%4==0,"Unaligned scale or output");
    c10::cuda::CUDAGuard guard(x.device());
    adaln_quant<<<x.size(0),threads,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const B4*>(x.data_ptr()),reinterpret_cast<const B4*>(scale.data_ptr()),
        reinterpret_cast<const B4*>(shift.data_ptr()),scale.stride(0)/4,
        reinterpret_cast<const float4*>(inv.data_ptr()),clips.data_ptr<float>(),gains.data_ptr<float>(),
        step.data_ptr<int>(),clips.numel(),eps,reinterpret_cast<I4*>(q.data_ptr()),rows.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

TORCH_LIBRARY_FRAGMENT(qi_wan,m) {
    m.def("adaln_quant_out(Tensor x, Tensor scale, Tensor shift, float eps, Tensor inverse, Tensor clips, Tensor gains, Tensor step, Tensor(a!) q, Tensor(b!) rows) -> ()");
}
TORCH_LIBRARY_IMPL(qi_wan,Meta,m) { m.impl("adaln_quant_out",adaln_meta); }
TORCH_LIBRARY_IMPL(qi_wan,CUDA,m) { m.impl("adaln_quant_out",adaln_cuda); }
