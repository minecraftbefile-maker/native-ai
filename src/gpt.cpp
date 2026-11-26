#include "gpt.hpp"
#include "tokenizer.hpp"
#include "cpu_kernels.hpp"
#include "gpu_backend.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <thread>
#include <fstream>
#include <filesystem>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace nai::gpt {
struct Model::Tensor {
    struct WeightView {
        const std::vector<float>* full=nullptr;
        std::vector<float> decoded;
        const float* data()const{return decoded.empty()?full->data():decoded.data();}
    };
    std::size_t r=0,c=0;
    unsigned bits=0;
    std::vector<float> w,g,row_state,col_state,qscale;
    std::vector<std::uint8_t> qdata;
    std::vector<std::uint16_t> residual16;
    static std::uint16_t to_half(float value){
        std::uint32_t x=0;std::memcpy(&x,&value,sizeof(x));const std::uint32_t sign=(x>>16)&0x8000u;
        int exp=int((x>>23)&0xffu)-127+15;std::uint32_t mant=x&0x7fffffu;
        if(exp<=0){if(exp<-10)return std::uint16_t(sign);mant=(mant|0x800000u)>>unsigned(1-exp);return std::uint16_t(sign+((mant+0x1000u)>>13));}
        if(exp>=31)return std::uint16_t(sign|0x7c00u|(mant?0x0200u:0u));
        return std::uint16_t(sign|(std::uint32_t(exp)<<10)|((mant+0x1000u)>>13));
    }
    static float from_half(std::uint16_t h){
        const std::uint32_t sign=std::uint32_t(h&0x8000u)<<16;std::uint32_t exp=(h>>10)&31u,mant=h&1023u,x=0;
        if(exp==0){if(mant==0)x=sign;else{int e=-14;while((mant&1024u)==0){mant<<=1;--e;}mant&=1023u;x=sign|(std::uint32_t(e+127)<<23)|(mant<<13);}}
        else if(exp==31)x=sign|0x7f800000u|(mant<<13);
        else x=sign|((exp+112u)<<23)|(mant<<13);
        float f=0;std::memcpy(&f,&x,sizeof(f));return f;
    }
    static int levels(unsigned b){return b==4?7:1;}
    std::vector<float> values() const {
        if(bits==0)return w;
        std::vector<float> out(r*c,0.0f);const int maxq=levels(bits);
        for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<c;++j){
            const std::size_t k=i*c+j;int q=0;
            if(bits==4){const unsigned byte=qdata[k/2];unsigned nib=(k&1)?(byte>>4):(byte&15);q=(nib&8)?int(nib)-16:int(nib);}
            else {const unsigned byte=qdata[k/4];const unsigned code=(byte>>((k&3)*2))&3u;q=code==0?0:(code==1?1:(code==2?-1:0));}
            out[k]=float(q)*qscale[i]/float(maxq);
        }
        return out;
    }
    WeightView view()const{WeightView v;v.full=&w;if(bits)v.decoded=values();return v;}
    void store_values(const std::vector<float>& src,unsigned qbits,bool keep_residual=false){
        bits=qbits;
        if(bits==0){w=src;qdata.clear();qscale.clear();residual16.clear();return;}
        qscale.assign(r,0.0f);qdata.assign((src.size()*bits+7)/8,0);
        const int maxq=levels(bits);
        for(std::size_t i=0;i<r;++i){float m=0;for(std::size_t j=0;j<c;++j)m=std::max(m,std::abs(src[i*c+j]));qscale[i]=m;}
        for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<c;++j){
            const std::size_t k=i*c+j;const float s=qscale[i];int q=0;
            if(s>0&&std::isfinite(s)){const float scaled=src[k]*float(maxq)/s;q=std::clamp(int(std::nearbyint(scaled)),-maxq,maxq);}
            if(bits==4){const unsigned nib=unsigned(q)&15u;if(k&1)qdata[k/2]|=std::uint8_t(nib<<4);else qdata[k/2]|=std::uint8_t(nib);}
            else {const unsigned code=q>0?1u:(q<0?2u:0u);qdata[k/4]|=std::uint8_t(code<<((k&3)*2));}
        }
        std::vector<float>().swap(w);
        if(keep_residual){residual16.resize(src.size());for(std::size_t k=0;k<src.size();++k)residual16[k]=to_half(src[k]-at(k));}
        else residual16.clear();
    }
    void compress(unsigned qbits){if(qbits==0||qbits==bits)return;auto tmp=w;store_values(tmp,qbits);}
    float at(std::size_t k)const{
        if(bits==0)return w[k];
        const int maxq=levels(bits);int q=0;
        if(bits==4){unsigned nib=(k&1)?(qdata[k/2]>>4):(qdata[k/2]&15);q=(nib&8)?int(nib)-16:int(nib);}
        else {unsigned code=(qdata[k/4]>>((k&3)*2))&3u;q=code==1?1:(code==2?-1:0);}
        return float(q)*qscale[k/c]/float(maxq);
    }
    bool valid()const{
        for(float v:w)if(!std::isfinite(v))return false;
        for(float v:qscale)if(!std::isfinite(v)||v<0.0f)return false;
        for(float v:row_state)if(!std::isfinite(v)||v<0.0f)return false;
        for(float v:col_state)if(!std::isfinite(v)||v<0.0f)return false;
        for(std::uint16_t v:residual16)if(!std::isfinite(from_half(v)))return false;
        return true;
    }
    void init(std::size_t rows,std::size_t cols,float scale,std::mt19937_64& rng,bool zero=false,bool training=true,unsigned qbits=0){
        r=rows;c=cols;bits=0;w.clear();g.clear();row_state.clear();col_state.clear();qscale.clear();qdata.clear();residual16.clear();
        if(training){g.assign(r*c,0.0f);row_state.assign(r,0.0f);col_state.assign(c,0.0f);}
        if(qbits&&!training){
            bits=qbits;qscale.assign(r,0.0f);qdata.assign((r*c*bits+7)/8,0);
            const int maxq=levels(bits);std::vector<float> row(c,0.0f);std::normal_distribution<float>d(0.0f,scale);
            for(std::size_t i=0;i<r;++i){float m=0.0f;for(auto&v:row){v=zero?0.0f:d(rng);m=std::max(m,std::abs(v));}qscale[i]=m;for(std::size_t j=0;j<c;++j){const std::size_t k=i*c+j;int q=0;if(m>0.0f){const float z=row[j]*float(maxq)/m;q=std::clamp(int(std::nearbyint(z)),-maxq,maxq);}if(bits==4){const unsigned nib=unsigned(q)&15u;if(k&1)qdata[k/2]|=std::uint8_t(nib<<4);else qdata[k/2]|=std::uint8_t(nib);}else{const unsigned code=q>0?1u:(q<0?2u:0u);qdata[k/4]|=std::uint8_t(code<<((k&3)*2));}}}
            return;
        }
        w.resize(r*c);if(zero)std::fill(w.begin(),w.end(),0.0f);else{std::normal_distribution<float>d(0.0f,scale);for(auto&v:w)v=d(rng);}
        if(qbits){compress(qbits);if(training)residual16.assign(r*c,0);}
    }
    void zero_grad(){std::fill(g.begin(),g.end(),0.0f);}
    bool update(float lr,float wd,float clip_scale,bool adafactor){
        for(float v:g)if(!std::isfinite(v))return false;
        if(!valid())return false;
        std::vector<float> master=values();
        if(bits&&!residual16.empty())for(std::size_t k=0;k<master.size();++k)master[k]+=from_half(residual16[k]);
        for(float v:master)if(!std::isfinite(v))return false;
        if(adafactor){
            constexpr float beta=0.999f, eps=1.0e-30f;
            for(std::size_t i=0;i<r;++i){double s=0;for(std::size_t j=0;j<c;++j){float x=g[i*c+j]*clip_scale;s+=double(x)*x;}float v=float(s/double(c));row_state[i]=beta*row_state[i]+(1-beta)*v;}
            for(std::size_t j=0;j<c;++j){double s=0;for(std::size_t i=0;i<r;++i){float x=g[i*c+j]*clip_scale;s+=double(x)*x;}float v=float(s/double(r));col_state[j]=beta*col_state[j]+(1-beta)*v;}
            double rm=0;for(float x:row_state)rm+=x;float mean=float(rm/double(std::max<std::size_t>(1,r)));
            for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<c;++j){std::size_t k=i*c+j;float variance=(row_state[i]*col_state[j])/std::max(mean,eps);float u=(g[k]*clip_scale)/std::sqrt(variance+1.0e-8f);u=std::clamp(u,-1.0f,1.0f);master[k]-=lr*(u+wd*master[k]);}
        }else{
            // AdamW with factored state is intentionally not selected; the compact optimizer here is Adafactor.
            for(std::size_t k=0;k<master.size();++k)master[k]-=lr*(g[k]*clip_scale+wd*master[k]);
        }
        for(float v:master)if(!std::isfinite(v))return false;
        store_values(master,bits,true);
        zero_grad();
        return valid();
    }
};
struct Model::Block { Tensor n1,q,k,v,o,n2,gate,up,down; };
namespace {
constexpr std::size_t BYTE_VOCAB=256;
constexpr std::size_t SAT=std::numeric_limits<std::size_t>::max();
std::size_t sat_add(std::size_t a,std::size_t b){return b>SAT-a?SAT:a+b;}
std::size_t sat_mul(std::size_t a,std::size_t b){return a&&b>SAT/a?SAT:a*b;}
struct Shape {std::size_t r,c;bool quantized;};
std::vector<Shape> tensor_shapes(const Config& c){
    const std::size_t d=c.width,f=c.ff_width?c.ff_width:4*d;std::vector<Shape> s;
    s.push_back({c.vocab_size,d,true});s.push_back({c.context,d,true});s.push_back({1,d,false});s.push_back({d,c.vocab_size,true});
    for(std::size_t i=0;i<c.layers;++i){s.push_back({1,d,false});s.push_back({d,d,true});s.push_back({d,d,true});s.push_back({d,d,true});s.push_back({d,d,true});s.push_back({1,d,false});s.push_back({d,f,true});s.push_back({d,f,true});s.push_back({f,d,true});}
    return s;
}
std::size_t expected_checkpoint_size(const Config& c,bool legacy){
    const auto shapes=tensor_shapes(c);std::size_t total=legacy?36:40;
    for(const auto& s:shapes){const auto n=sat_mul(s.r,s.c);if(legacy){total=sat_add(total,24);total=sat_add(total,sat_mul(n,4));}
        else{total=sat_add(total,40);if(s.quantized&&c.quant_bits){const auto qbytes=c.quant_bits==4?(n+1)/2:(n+3)/4;total=sat_add(total,sat_add(sat_mul(s.r,4),qbytes));}else total=sat_add(total,sat_mul(n,4));}}
    return total;
}
bool shape_trainable(const Config&c,std::size_t tensor_index){
    if(c.shard_count<1||c.shard_index>=c.shard_count)return false;
    return tensor_index%c.shard_count==c.shard_index;
}
std::size_t expected_training_state_size(const Config& c,bool extended=true){
    std::size_t total=extended?84:76;const auto shapes=tensor_shapes(c);for(std::size_t i=0;i<shapes.size();++i){const auto&s=shapes[i];const auto n=sat_mul(s.r,s.c);const bool q=s.quantized&&c.quant_bits,trainable=shape_trainable(c,i);total=sat_add(total,64);
        if(q){const auto qbytes=c.quant_bits==4?(n+1)/2:(n+3)/4;total=sat_add(total,sat_add(sat_mul(s.r,4),sat_add(qbytes,trainable?sat_mul(n,2):0)));}
        else total=sat_add(total,sat_mul(n,4));
        if(trainable)total=sat_add(total,sat_mul(sat_add(s.r,s.c),4));}
    return total;
}
std::uint64_t available_ram_bytes(){
#ifdef _WIN32
    MEMORYSTATUSEX state{}; state.dwLength=sizeof(state);
    if(GlobalMemoryStatusEx(&state)) return static_cast<std::uint64_t>(state.ullAvailPhys);
#else
    const long pages=sysconf(_SC_AVPHYS_PAGES), page_size=sysconf(_SC_PAGESIZE);
    std::uint64_t host_available=0;
    if(pages>0&&page_size>0){const auto p=std::uint64_t(pages),s=std::uint64_t(page_size);if(p<=std::numeric_limits<std::uint64_t>::max()/s)host_available=p*s;}
    // sysconf reports host memory in containers. Respect cgroup limits as well,
    // otherwise a model can pass preflight and then be killed by the container.
    auto read_number=[](const char* path)->std::uint64_t{
        std::ifstream f(path);std::string value;if(!(f>>value)||value=="max")return 0;
        try{std::size_t used=0;auto n=std::stoull(value,&used);return used==value.size()?n:0;}catch(...){return 0;}
    };
    const auto v2_limit=read_number("/sys/fs/cgroup/memory.max");
    const auto v2_used=read_number("/sys/fs/cgroup/memory.current");
    if(v2_limit&&v2_used){const auto remaining=v2_limit>v2_used?v2_limit-v2_used:0;return host_available?std::min(host_available,remaining):remaining;}
    const auto v1_limit=read_number("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    const auto v1_used=read_number("/sys/fs/cgroup/memory/memory.usage_in_bytes");
    if(v1_limit&&v1_used&&v1_limit<(std::uint64_t(1)<<60)){const auto remaining=v1_limit>v1_used?v1_limit-v1_used:0;return host_available?std::min(host_available,remaining):remaining;}
    if(host_available)return host_available;
#endif
    return 0;
}
inline float silu(float x){return x/(1.0f+std::exp(-std::clamp(x,-30.0f,30.0f)));}
inline float silu_grad(float x){float s=1.0f/(1.0f+std::exp(-std::clamp(x,-30.0f,30.0f)));return s*(1.0f+x*(1.0f-s));}
std::size_t kernel_threads(){static const std::size_t value=[](){if(const char*e=std::getenv("NATIVEAI_THREADS")){char*end=nullptr;unsigned long n=std::strtoul(e,&end,10);if(end&&!*end&&n>=1&&n<=256)return std::size_t(n);}return std::max<std::size_t>(1,std::min<std::size_t>(8,std::thread::hardware_concurrency()?std::thread::hardware_concurrency():1));}();return value;}
void linear(const float*x,const float*w,float*y,std::size_t t,std::size_t in,std::size_t out){
    std::string error;
    if(gpu::try_gemm_f32(x,w,y,t,out,in,error))return;
    error.clear();
    if(cpu::gemm_f32(x,w,y,t,out,in,kernel_threads(),error))return;
    for(std::size_t i=0;i<t;++i)for(std::size_t j=0;j<out;++j){double sum=0;for(std::size_t k=0;k<in;++k)sum+=double(x[i*in+k])*w[k*out+j];y[i*out+j]=float(sum);}
}
void linear_backward(const float*x,const float*w,const float*dy,float*dx,float*dw,std::size_t t,std::size_t in,std::size_t out){
    // Use the same Vulkan GEMM path for both backward products.
    // Transposes are explicit so the backend contract stays simple row-major
    // GEMM and the CPU implementation remains the deterministic fallback.
    {
        std::vector<float> wt(out*in), dx_add(t*in), xt;
        for(std::size_t i=0;i<in;++i)
            for(std::size_t j=0;j<out;++j) wt[j*in+i]=w[i*out+j];
        if(dw){
            xt.resize(in*t);
            for(std::size_t i=0;i<t;++i)
                for(std::size_t j=0;j<in;++j) xt[j*t+i]=x[i*in+j];
        }
        std::string gpu_error;
        const bool dx_ok=gpu::try_gemm_f32(dy,wt.data(),dx_add.data(),t,in,out,gpu_error);
        std::vector<float> dw_add;
        const bool dw_ok=!dw || (dw_add.resize(in*out),gpu::try_gemm_f32(xt.data(),dy,dw_add.data(),in,out,t,gpu_error));
        if(dx_ok&&dw_ok){
            for(std::size_t i=0;i<t*in;++i)dx[i]+=dx_add[i];
            if(dw)for(std::size_t i=0;i<in*out;++i)dw[i]+=dw_add[i];
            return;
        }
    }
#ifdef NATIVEAI_GPT_OPENMP
#pragma omp parallel for schedule(static) if(t*in >= 4096)
#endif
    // The old implementation accumulated every dot product in double and
    // traversed each weight row once per output token.  That prevented SIMD
    // vectorization on the hot input-gradient path.  FP32 accumulation is
    // sufficient here (the optimizer still checks every gradient for finite
    // values), and the explicit reduction lets AVX2/AVX-512 do the work.
    for(std::ptrdiff_t ii=0;ii<std::ptrdiff_t(t);++ii){
        const std::size_t i=std::size_t(ii);
        const float* dy_row=dy+i*out;
        for(std::size_t k=0;k<in;++k){
            const float* w_row=w+k*out;
            float sum=0.0f;
#if defined(NATIVEAI_GPT_OPENMP)
#pragma omp simd reduction(+:sum)
#endif
            for(std::size_t j=0;j<out;++j)sum+=dy_row[j]*w_row[j];
            dx[i*in+k]+=sum;
        }
    }
    if(dw){
#ifdef NATIVEAI_GPT_OPENMP
#pragma omp parallel for schedule(static) if(in*out >= 4096)
#endif
        // Keep the output-channel dimension innermost and contiguous.  This
        // reuses each dy row and vectorizes the multiply-add across channels,
        // instead of performing one strided scalar reduction per weight.
        for(std::ptrdiff_t kk=0;kk<std::ptrdiff_t(in);++kk){
            const std::size_t k=std::size_t(kk);
            float* dw_row=dw+k*out;
            for(std::size_t i=0;i<t;++i){
                const float xv=x[i*in+k];
                const float* dy_row=dy+i*out;
#if defined(NATIVEAI_GPT_OPENMP)
#pragma omp simd
#endif
                for(std::size_t j=0;j<out;++j)dw_row[j]+=xv*dy_row[j];
            }
        }
    }
}

inline float dot_f32(const float* a,const float* b,std::size_t n){
    float sum=0.0f;
#if defined(NATIVEAI_GPT_OPENMP)
#pragma omp simd reduction(+:sum)
#endif
    for(std::size_t i=0;i<n;++i)sum+=a[i]*b[i];
    return sum;
}
void rms_forward(const float*x,const float*scale,std::vector<float>&y,std::size_t t,std::size_t d,std::vector<float>&inv){
    y.resize(t*d);inv.resize(t);for(std::size_t i=0;i<t;++i){double s=0;for(std::size_t j=0;j<d;++j)s+=double(x[i*d+j])*x[i*d+j];float q=1.0f/std::sqrt(float(s/d)+1.0e-5f);inv[i]=q;for(std::size_t j=0;j<d;++j)y[i*d+j]=x[i*d+j]*q*scale[j];}
}
void rms_backward(const float*x,const float*scale,const float*dy,const std::vector<float>&inv,float*dx,float*ds,std::size_t t,std::size_t d){
    for(std::size_t i=0;i<t;++i){double dot=0;for(std::size_t j=0;j<d;++j){float z=dy[i*d+j]*scale[j];dot+=double(z)*x[i*d+j];if(ds)ds[j]+=dy[i*d+j]*x[i*d+j]*inv[i];}float coeff=inv[i]*inv[i]*inv[i]*float(dot/d);for(std::size_t j=0;j<d;++j)dx[i*d+j]+=dy[i*d+j]*scale[j]*inv[i]-x[i*d+j]*coeff;}
}
struct Cache {std::vector<float>x,n1,q,k,v,att,proj,r,n2,g,u,a,down,y,inv1,inv2;};
}
Model::Model(){embedding_=new Tensor;position_=new Tensor;final_norm_=new Tensor;lm_head_=new Tensor;blocks_=new std::vector<Block>;}
Model::~Model(){clear();delete embedding_;delete position_;delete final_norm_;delete lm_head_;delete blocks_;}
void Model::clear(){ready_=false;training_buffers_=false;*embedding_=Tensor{};*position_=Tensor{};*final_norm_=Tensor{};*lm_head_=Tensor{};blocks_->clear();}
bool Model::prepare_bpe_tokenizer(const std::string& path,std::size_t max_vocab,std::string& error){
    if(ready_){error="BPE tokenizer must be prepared before Transformer initialization.";return false;}
    if(max_vocab<256||max_vocab>65536){error="BPE vocabulary must be between 256 and 65536 tokens.";return false;}
    std::ifstream in(path,std::ios::binary);if(!in){error="Cannot open corpus for BPE tokenizer training.";return false;}
    std::string corpus;constexpr std::size_t limit=256u*1024u*1024u;char buffer[65536];
    while(in){in.read(buffer,sizeof(buffer));const auto n=in.gcount();if(n>0){if(corpus.size()+std::size_t(n)>limit){error="BPE tokenizer training corpus exceeds the 256 MiB safety limit.";return false;}corpus.append(buffer,std::size_t(n));}}
    if(in.bad()||corpus.size()<2){error="BPE tokenizer corpus must contain at least two bytes and be readable.";return false;}
    try{tokenizer_.train(std::vector<std::string>{std::move(corpus)},max_vocab,2);}catch(const std::exception& e){error=std::string("BPE tokenizer training failed: ")+e.what();return false;}
    if(tokenizer_.vocab_size()<256){error="BPE tokenizer produced an invalid vocabulary.";return false;}
    cfg_.vocab_size=tokenizer_.vocab_size();use_bpe_=true;return true;
}
std::size_t estimate_parameters(const Config&c){
    const std::size_t d=c.width,f=c.ff_width?c.ff_width:sat_mul(4,d);
    std::size_t base=sat_add(sat_mul(c.vocab_size,d),sat_mul(c.context,d));
    base=sat_add(base,d);base=sat_add(base,sat_mul(d,c.vocab_size));
    std::size_t per=sat_add(sat_mul(4,sat_mul(d,d)),sat_mul(3,sat_mul(d,f)));
    per=sat_add(per,sat_mul(2,d));return sat_add(base,sat_mul(c.layers,per));
}
std::size_t estimate_quantized_weight_bytes(const Config&c,unsigned bits){
    const auto p=estimate_parameters(c);if(bits!=2&&bits!=4)return sat_mul(p,sizeof(float));
    const std::size_t d=c.width,f=c.ff_width?c.ff_width:sat_mul(4,d);
    const std::size_t unquantized=sat_mul(d,sat_add(1,sat_mul(2,c.layers)));
    const std::size_t quantized=p>unquantized?p-unquantized:0;
    const std::size_t scales=sat_add(sat_add(c.vocab_size,c.context),d);
    const std::size_t matrix_scales=sat_mul(c.layers,sat_add(sat_mul(6,d),f));
    const std::size_t scale_count=sat_add(scales,matrix_scales);
    return sat_add(sat_add(sat_mul(sat_add(quantized,7)/8,bits),sat_mul(unquantized,sizeof(float))),sat_mul(scale_count,sizeof(float)));
}
std::size_t estimate_training_bytes(const Config&c,std::size_t seq,std::size_t accum,bool adafactor){
    (void)accum; // Gradient accumulation reuses one activation workspace and one gradient set.
    if(c.shard_count<1||c.shard_count>64||c.shard_index>=c.shard_count)return SAT;
    const std::size_t d=c.width,t=seq,l=c.layers,f=c.ff_width?c.ff_width:4*d;
    const auto shapes=tensor_shapes(c);std::size_t trainable_params=0,optimizer_elements=0,quantized_trainable=0,max_trainable_tensor=0;
    for(std::size_t i=0;i<shapes.size();++i)if(shape_trainable(c,i)){const auto n=sat_mul(shapes[i].r,shapes[i].c);trainable_params=sat_add(trainable_params,n);max_trainable_tensor=std::max(max_trainable_tensor,n);optimizer_elements=sat_add(optimizer_elements,sat_add(shapes[i].r,shapes[i].c));if(shapes[i].quantized&&c.quant_bits)quantized_trainable=sat_add(quantized_trainable,n);}
    const std::size_t weights=sat_add(estimate_quantized_weight_bytes(c,c.quant_bits),(c.quant_bits?sat_mul(quantized_trainable,2):0)),grads=sat_mul(trainable_params,4);
    const std::size_t opt=adafactor?sat_mul(optimizer_elements,sizeof(float)):sat_mul(trainable_params,8);
    // Checkpoint mode stores each block input and recomputes one block during backward.
    // Otherwise all block activations are retained. Attention probabilities are recomputed,
    // so the score workspace is O(T), not O(T^2).
    const std::size_t activ=c.activation_checkpointing
        ? sat_mul(sat_add(sat_add(sat_mul(sat_mul(l,t),d),sat_mul(3,sat_mul(t,d))),sat_add(sat_mul(t,sat_add(sat_mul(11,d),sat_mul(3,f))),sat_mul(t,sat_add(sat_mul(8,d),sat_mul(4,f))))),sizeof(float))
        : sat_mul(sat_add(sat_mul(sat_mul(l,t),sat_add(sat_mul(11,d),sat_mul(3,f))),sat_mul(t,sat_add(sat_mul(8,d),sat_mul(4,f)))),sizeof(float));
    const std::size_t dequant_workspace=(c.quant_bits==2||c.quant_bits==4)
        ? sat_mul(sat_add(sat_mul(4,sat_mul(d,d)),sat_mul(3,sat_mul(d,f))),sizeof(float)) : 0;
    // Quantized initialization temporarily holds the current trainable tensor
    // in FP32 while packing it; include a conservative two-buffer allowance.
    const std::size_t quant_init_workspace=(c.quant_bits==2||c.quant_bits==4)?sat_mul(max_trainable_tensor,2*sizeof(float)):0;
    return sat_add(sat_add(sat_add(sat_add(sat_add(weights,grads),opt),activ),dequant_workspace),quant_init_workspace);
}
std::size_t Model::parameter_count()const{return estimate_parameters(cfg_);}
bool Model::initialize(const Config&c,std::uint64_t seed,std::string&error,bool training_buffers){
    if(c.layers<1||c.layers>128||c.width<16||c.width>16384||c.heads<1||c.heads>256||c.width%c.heads||c.context<2||c.context>32768||c.vocab_size<256||c.vocab_size>65536||(use_bpe_&&c.vocab_size!=tokenizer_.vocab_size())||c.grad_accum<1||c.grad_accum>1024||c.shard_count<1||c.shard_count>64||c.shard_count>4+9*c.layers||c.shard_index>=c.shard_count||(c.quant_bits!=0&&c.quant_bits!=2&&c.quant_bits!=4)){error="Invalid model dimensions, vocabulary, parameter shard, or quantization.";return false;}
    const std::size_t requested_ff=c.ff_width?c.ff_width:4*c.width;
    if(requested_ff<c.width||requested_ff>8*c.width){error="Feed-forward width must be between width and 8*width.";return false;}
    const auto params=estimate_parameters(c);
    if(params==SAT){error="Model dimensions overflow the addressable memory size; reduce width, layers, or context.";return false;}
    Config estimate_config=c;estimate_config.ff_width=requested_ff;
    const auto required=training_buffers?estimate_training_bytes(estimate_config,c.context,c.grad_accum,c.adafactor):estimate_quantized_weight_bytes(estimate_config,c.quant_bits);
    if(required==SAT){error="Estimated model allocation overflows the addressable memory size.";return false;}
    const auto available=available_ram_bytes();
    if(available&&required>available*85/100){error="Insufficient available RAM for the estimated model allocation; refusing before allocating tensors.";return false;}
    clear();cfg_=c;ff_=requested_ff;training_buffers_=training_buffers;
    try {
        std::mt19937_64 rng(seed?seed:std::random_device{}());const float scale=1.0f/std::sqrt(float(c.width));
        std::size_t tensor_index=0;auto init_tensor=[&](Tensor*p,std::size_t rows,std::size_t cols,float init_scale,bool zero,unsigned bits){const bool trainable=training_buffers&&(tensor_index%c.shard_count)==c.shard_index;++tensor_index;p->init(rows,cols,init_scale,rng,zero,trainable,bits);};
        init_tensor(embedding_,c.vocab_size,c.width,0.02f,false,c.quant_bits);init_tensor(position_,c.context,c.width,0.01f,false,c.quant_bits);init_tensor(final_norm_,1,c.width,1.0f,true,0);std::fill(final_norm_->w.begin(),final_norm_->w.end(),1.0f);init_tensor(lm_head_,c.width,c.vocab_size,scale,false,c.quant_bits);
        blocks_->resize(c.layers);for(std::size_t li=0;li<c.layers;++li){auto&b=(*blocks_)[li];init_tensor(&b.n1,1,c.width,1.0f,true,0);std::fill(b.n1.w.begin(),b.n1.w.end(),1.0f);init_tensor(&b.q,c.width,c.width,scale,false,c.quant_bits);init_tensor(&b.k,c.width,c.width,scale,false,c.quant_bits);init_tensor(&b.v,c.width,c.width,scale,false,c.quant_bits);init_tensor(&b.o,c.width,c.width,scale,false,c.quant_bits);init_tensor(&b.n2,1,c.width,1.0f,true,0);std::fill(b.n2.w.begin(),b.n2.w.end(),1.0f);init_tensor(&b.gate,c.width,ff_,scale,false,c.quant_bits);init_tensor(&b.up,c.width,ff_,scale,false,c.quant_bits);init_tensor(&b.down,ff_,c.width,1.0f/std::sqrt(float(ff_)),false,c.quant_bits);}
    } catch(const std::bad_alloc&) { clear();error="Insufficient memory while allocating model tensors; reduce model dimensions or sequence length.";return false; }
    ready_=true;return true;
}

bool Model::train_sequence(const std::vector<std::uint32_t>& ids,double&loss,std::string&error){
    (void)error;
    const std::size_t T=ids.size()-1,D=cfg_.width,F=ff_,H=cfg_.heads,HD=D/H,L=cfg_.layers;if(T<1)return false;
    const auto embw=embedding_->view(),posw=position_->view();
    std::vector<float>x(T*D);for(std::size_t t=0;t<T;++t)for(std::size_t j=0;j<D;++j)x[t*D+j]=embw.data()[ids[t]*D+j]+(t<cfg_.context?posw.data()[t*D+j]:0.0f);
    auto run_block=[&](const std::vector<float>& input,Block& b,Cache& c){
        const auto n1w=b.n1.view(),qw=b.q.view(),kw=b.k.view(),vw=b.v.view(),ow=b.o.view(),n2w=b.n2.view(),gw=b.gate.view(),uw=b.up.view(),dw=b.down.view();
        c.x=input;rms_forward(c.x.data(),n1w.data(),c.n1,T,D,c.inv1);c.q.resize(T*D);c.k.resize(T*D);c.v.resize(T*D);
        linear(c.n1.data(),qw.data(),c.q.data(),T,D,D);linear(c.n1.data(),kw.data(),c.k.data(),T,D,D);linear(c.n1.data(),vw.data(),c.v.data(),T,D,D);c.att.assign(T*D,0.0f);std::vector<float> scores(T);
        const float inv=1.0f/std::sqrt(float(HD));for(std::size_t t=0;t<T;++t)for(std::size_t h=0;h<H;++h){float mx=-1e30f;for(std::size_t s=0;s<=t;++s){scores[s]=dot_f32(c.q.data()+t*D+h*HD,c.k.data()+s*D+h*HD,HD)*inv;mx=std::max(mx,scores[s]);}double sum=0;for(std::size_t s=0;s<=t;++s){scores[s]=std::exp(std::max(-80.0f,scores[s]-mx));sum+=scores[s];}for(std::size_t s=0;s<=t;++s){float p=float(scores[s]/sum);for(std::size_t j=0;j<HD;++j)c.att[t*D+h*HD+j]+=p*c.v[s*D+h*HD+j];}}
        c.proj.resize(T*D);linear(c.att.data(),ow.data(),c.proj.data(),T,D,D);c.r.resize(T*D);for(std::size_t i=0;i<T*D;++i)c.r[i]=c.x[i]+c.proj[i];rms_forward(c.r.data(),n2w.data(),c.n2,T,D,c.inv2);c.g.resize(T*F);c.u.resize(T*F);linear(c.n2.data(),gw.data(),c.g.data(),T,D,F);linear(c.n2.data(),uw.data(),c.u.data(),T,D,F);c.a.resize(T*F);for(std::size_t i=0;i<T*F;++i)c.a[i]=silu(c.g[i])*c.u[i];c.down.resize(T*D);linear(c.a.data(),dw.data(),c.down.data(),T,F,D);c.y.resize(T*D);for(std::size_t i=0;i<T*D;++i)c.y[i]=c.r[i]+c.down[i];
    };
    std::vector<Cache> cs(L);std::vector<std::vector<float>> checkpoints;if(cfg_.activation_checkpointing)checkpoints.resize(L);
    for(std::size_t li=0;li<L;++li){if(cfg_.activation_checkpointing)checkpoints[li]=x;Cache c;run_block(x,(*blocks_)[li],c);x=c.y;if(!cfg_.activation_checkpointing)cs[li]=std::move(c);}
    const auto fnw=final_norm_->view(),headw=lm_head_->view();
    std::vector<float> nf;std::vector<float> invf;rms_forward(x.data(),fnw.data(),nf,T,D,invf);std::vector<float> logits(T*cfg_.vocab_size);linear(nf.data(),headw.data(),logits.data(),T,D,cfg_.vocab_size);std::vector<float>dlogits(T*cfg_.vocab_size);loss=0;
    for(std::size_t t=0;t<T;++t){
        float mx=-std::numeric_limits<float>::infinity();
        for(std::size_t v=0;v<cfg_.vocab_size;++v)mx=std::max(mx,logits[t*cfg_.vocab_size+v]);
        double sum=0.0;
        for(std::size_t v=0;v<cfg_.vocab_size;++v){
            const float e=std::exp(std::max(-80.0f,logits[t*cfg_.vocab_size+v]-mx));
            dlogits[t*cfg_.vocab_size+v]=e;sum+=e;
        }
        // Exact log-sum-exp cross entropy in nats/token. Do not clamp target
        // probabilities to 1e-12: that silently caps difficult-token loss.
        loss+=(double(mx)+std::log(sum))-double(logits[t*cfg_.vocab_size+ids[t+1]]);
        for(std::size_t v=0;v<cfg_.vocab_size;++v){
            const float p=float(dlogits[t*cfg_.vocab_size+v]/sum);
            dlogits[t*cfg_.vocab_size+v]=(p-(v==ids[t+1]?1.0f:0.0f));
        }
    }
    loss/=double(T);
    if(!std::isfinite(loss)){error="Non-finite cross-entropy loss; update aborted.";return false;}
    std::vector<float>dnf(T*D,0.0f);linear_backward(nf.data(),headw.data(),dlogits.data(),dnf.data(),lm_head_->g.data(),T,D,cfg_.vocab_size);std::vector<float>dx(T*D,0.0f);rms_backward(x.data(),fnw.data(),dnf.data(),invf,dx.data(),final_norm_->g.data(),T,D);
    for(std::size_t rev=0;rev<L;++rev){std::size_t li=L-1-rev;auto&b=(*blocks_)[li];Cache recomputed;if(cfg_.activation_checkpointing)run_block(checkpoints[li],b,recomputed);auto&c=cfg_.activation_checkpointing?recomputed:cs[li];const auto n1w=b.n1.view(),qw=b.q.view(),kw=b.k.view(),vw=b.v.view(),ow=b.o.view(),n2w=b.n2.view(),gw=b.gate.view(),uw=b.up.view(),dw=b.down.view();std::vector<float>dr=dx,ddown=dx,da(T*F,0.0f),dg(T*F,0.0f),du(T*F,0.0f),dn2(T*D,0.0f);
        linear_backward(c.a.data(),dw.data(),ddown.data(),da.data(),b.down.g.data(),T,F,D);for(std::size_t i=0;i<T*F;++i){dg[i]=da[i]*c.u[i]*silu_grad(c.g[i]);du[i]=da[i]*silu(c.g[i]);}
        linear_backward(c.n2.data(),gw.data(),dg.data(),dn2.data(),b.gate.g.data(),T,D,F);linear_backward(c.n2.data(),uw.data(),du.data(),dn2.data(),b.up.g.data(),T,D,F);rms_backward(c.r.data(),n2w.data(),dn2.data(),c.inv2,dr.data(),b.n2.g.data(),T,D);
        std::vector<float>datt(T*D,0.0f),dproj=dr;linear_backward(c.att.data(),ow.data(),dproj.data(),datt.data(),b.o.g.data(),T,D,D);
        std::vector<float>dq(T*D,0.0f),dk(T*D,0.0f),dv(T*D,0.0f),dscores(T,0.0f);const float inv=1.0f/std::sqrt(float(HD));
        for(std::size_t t=0;t<T;++t)for(std::size_t h=0;h<H;++h){float mx=-1e30f;double denom=0;for(std::size_t s=0;s<=t;++s){dscores[s]=dot_f32(c.q.data()+t*D+h*HD,c.k.data()+s*D+h*HD,HD)*inv;mx=std::max(mx,dscores[s]);}for(std::size_t s=0;s<=t;++s){dscores[s]=std::exp(std::max(-80.0f,dscores[s]-mx));denom+=dscores[s];}double weighted=0;for(std::size_t s=0;s<=t;++s){float p=float(dscores[s]/denom);for(std::size_t j=0;j<HD;++j)dv[s*D+h*HD+j]+=p*datt[t*D+h*HD+j];float dp=dot_f32(datt.data()+t*D+h*HD,c.v.data()+s*D+h*HD,HD);dscores[s]=float(dp);weighted+=p*dp;}for(std::size_t s=0;s<=t;++s){float sc=dot_f32(c.q.data()+t*D+h*HD,c.k.data()+s*D+h*HD,HD)*inv;float ps=float(std::exp(std::max(-80.0f,sc-mx))/denom);float dsc=ps*(dscores[s]-float(weighted));for(std::size_t j=0;j<HD;++j){dq[t*D+h*HD+j]+=dsc*c.k[s*D+h*HD+j]*inv;dk[s*D+h*HD+j]+=dsc*c.q[t*D+h*HD+j]*inv;}}}
        std::vector<float>dn1(T*D,0.0f);linear_backward(c.n1.data(),qw.data(),dq.data(),dn1.data(),b.q.g.data(),T,D,D);linear_backward(c.n1.data(),kw.data(),dk.data(),dn1.data(),b.k.g.data(),T,D,D);linear_backward(c.n1.data(),vw.data(),dv.data(),dn1.data(),b.v.g.data(),T,D,D);rms_backward(c.x.data(),n1w.data(),dn1.data(),c.inv1,dr.data(),b.n1.g.data(),T,D);dx=std::move(dr);
    }
    // Keep gradients as token sums. The outer training loop divides by the
    // exact number of target tokens in an accumulation window. Averaging each
    // sequence separately incorrectly gives a short final window full weight.
    for(std::size_t t=0;t<T;++t)for(std::size_t j=0;j<D;++j){if(!embedding_->g.empty())embedding_->g[ids[t]*D+j]+=dx[t*D+j];if(!position_->g.empty())position_->g[t*D+j]+=dx[t*D+j];}
    return true;
}

bool Model::train_text_file(const std::string&path,std::size_t epochs,Stats&stats,std::string&error,
                            const std::string&state_path,std::size_t resume_epoch,
                            std::uint64_t dataset_fingerprint){
    if(!ready_||epochs<1||epochs>100000){error="Model is not initialized or epoch count is invalid.";return false;}
    if(resume_epoch>epochs){error="Resume epoch exceeds requested total epochs.";return false;}
    if(!training_buffers_){error="This checkpoint was loaded for inference only; load it with training buffers before training.";return false;}std::ifstream in(path,std::ios::binary);if(!in){error="Cannot open training text file.";return false;}
    std::vector<std::uint32_t> bpe_ids;
    if(use_bpe_){std::string text;constexpr std::size_t limit=256u*1024u*1024u;char chunk[65536];while(in){in.read(chunk,sizeof(chunk));auto n=in.gcount();if(n>0){if(text.size()+std::size_t(n)>limit){error="BPE training corpus exceeds the 256 MiB in-memory tokenization limit.";return false;}text.append(chunk,std::size_t(n));}}if(in.bad()){error="Failed reading BPE training corpus.";return false;}bpe_ids=tokenizer_.encode(text);if(bpe_ids.size()<2){error="BPE training corpus must encode to at least two tokens.";return false;}in.clear();in.seekg(0);}
    std::vector<Tensor*> params;auto add_trainable=[&](Tensor*p){if(!p->g.empty())params.push_back(p);};add_trainable(embedding_);add_trainable(position_);add_trainable(final_norm_);add_trainable(lm_head_);for(auto&b:*blocks_)for(Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})add_trainable(p);
    if(params.empty()){error="This parameter shard owns no trainable tensors. Increase the model layer count or reduce the number of shards.";return false;}
    for(auto*p:params) p->zero_grad();
    const std::size_t seq=cfg_.context;
    std::error_code corpus_size_error;
    const auto corpus_bytes=std::filesystem::file_size(path,corpus_size_error);
    if(corpus_size_error||corpus_bytes<2){error="Cannot determine a valid training-corpus size.";return false;}
    const std::uint64_t target_tokens=use_bpe_?std::uint64_t(bpe_ids.size()-1):std::uint64_t(corpus_bytes-1);
    const std::uint64_t sequences_per_epoch=(target_tokens+seq-1)/seq;
    const std::uint64_t updates_per_epoch=(sequences_per_epoch+cfg_.grad_accum-1)/cfg_.grad_accum;
    auto evaluate=[&](double& result)->bool {
        std::ifstream eval_in(path,std::ios::binary); if(!eval_in){error="Cannot reopen corpus for evaluation.";return false;}
        std::vector<std::uint32_t> window;window.reserve(seq+1);char ch;double sum=0;std::uint64_t count=0;
        auto eval_window=[&](){if(window.size()<2)return;std::vector<std::uint32_t> input(window.begin(),window.end()-1);auto logits=forward_logits(input);for(std::size_t t=0;t<input.size();++t){float mx=-1e30f;for(std::size_t v=0;v<cfg_.vocab_size;++v)mx=std::max(mx,logits[t*cfg_.vocab_size+v]);double den=0;for(std::size_t v=0;v<cfg_.vocab_size;++v)den+=std::exp(std::max(-80.0f,logits[t*cfg_.vocab_size+v]-mx));float target=logits[t*cfg_.vocab_size+window[t+1]]-mx;sum+=std::log(den)-target;++count;}};
        if(use_bpe_){for(auto id:bpe_ids){window.push_back(id);if(window.size()==seq+1){eval_window();auto last=window.back();window.clear();window.push_back(last);}}}
        else while(eval_in.get(ch)){window.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(ch)));if(window.size()==seq+1){eval_window();auto last=window.back();window.clear();window.push_back(last);}}
        if(window.size()>1)eval_window();
        if(eval_in.bad()){error="Corpus read failed during evaluation.";return false;}result=count?sum/double(count):0.0;return count>0;
    };
    if(!evaluate(stats.initial_loss)){error="Training corpus must contain at least two bytes.";return false;}
    std::vector<std::uint32_t> buf;buf.reserve(seq+1);std::uint64_t tokens=0,steps=0,loss_tokens=0;double loss_sum=0;std::size_t accum=0,accum_tokens=0;std::uint64_t epoch_update=0;auto start=std::chrono::steady_clock::now();
    auto update=[&](){
        double norm2=0;for(auto*p:params)for(float g:p->g)norm2+=double(g)*g;
        const float n=float(std::max<std::size_t>(1,accum_tokens));
        float scale=1.0f/n;
        // Accumulated gradients are token sums, not per-window means. This
        // weights a short tail window by its actual number of target tokens.
        if(cfg_.grad_clip>0&&norm2*double(scale)*double(scale)>double(cfg_.grad_clip)*cfg_.grad_clip)
            scale=cfg_.grad_clip*n/float(std::sqrt(norm2));
        if(!std::isfinite(norm2)||!std::isfinite(scale)){error="Non-finite accumulated gradients; refusing optimizer update.";return false;}
        for(auto*p:params)for(float g:p->g)if(!std::isfinite(g)){error="Non-finite gradient detected; refusing optimizer update.";return false;}
        float effective_lr=cfg_.learning_rate;
        if(cfg_.cosine_schedule&&updates_per_epoch>=8){
            const double step=double(std::min<std::uint64_t>(epoch_update,updates_per_epoch-1));
            const double last=double(updates_per_epoch-1);
            const double warmup=updates_per_epoch>=20?std::max(2.0,std::floor(double(updates_per_epoch)*0.05)):0.0;
            double factor=1.0;
            if(warmup>0.0&&step<warmup)factor=0.2+0.8*(step+1.0)/warmup;
            else{
                const double denominator=std::max(1.0,last-warmup);
                const double progress=std::clamp((step-warmup)/denominator,0.0,1.0);
                factor=0.2+0.8*0.5*(1.0+std::cos(3.14159265358979323846*progress));
            }
            effective_lr=float(double(cfg_.learning_rate)*factor);
        }
        for(auto*p:params)if(!p->update(effective_lr,cfg_.weight_decay,scale,cfg_.adafactor)){error="Optimizer produced invalid weights or state; training stopped before publishing a checkpoint.";return false;}
        ++steps;++epoch_update;accum=0;accum_tokens=0;return true;
    };
    for(std::size_t ep=resume_epoch;ep<epochs;++ep){epoch_update=0;in.clear();in.seekg(0);buf.clear();auto consume=[&](std::uint32_t id){buf.push_back(id);if(buf.size()==seq+1){double l=0;if(!train_sequence(buf,l,error))return false;loss_sum+=l*double(seq);loss_tokens+=seq;tokens+=seq;++accum;accum_tokens+=seq;if(accum>=cfg_.grad_accum&&!update())return false;std::uint32_t last=buf.back();buf.clear();buf.push_back(last);}return true;};if(use_bpe_){for(auto id:bpe_ids)if(!consume(id))return false;}else{char ch;while(in.get(ch))if(!consume(static_cast<std::uint32_t>(static_cast<unsigned char>(ch))))return false;}if(buf.size()>1){double l=0;if(!train_sequence(buf,l,error))return false;const auto n=buf.size()-1;loss_sum+=l*double(n);loss_tokens+=n;tokens+=n;++accum;accum_tokens+=n;}if(accum&&!update())return false;
        if(!state_path.empty()&&!save_training_state(state_path,ep+1,dataset_fingerprint,error))return false;
    }
    if(in.bad()){error="Error while streaming training corpus.";return false;}stats.tokens=tokens;stats.steps=steps;stats.training_loss=loss_tokens?loss_sum/double(loss_tokens):0;if(!evaluate(stats.final_loss))return false;stats.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();stats.parameters=parameter_count();stats.model_bytes=estimate_quantized_weight_bytes(cfg_,cfg_.quant_bits);stats.peak_estimate_bytes=estimate_training_bytes(cfg_,seq,cfg_.grad_accum,cfg_.adafactor);return true;
}

bool Model::evaluate_text_file(const std::string&path,double&loss,std::string&error)const{
    if(!ready_){error="Model is not initialized.";return false;}
    std::ifstream in(path,std::ios::binary);if(!in){error="Cannot open evaluation corpus.";return false;}
    std::vector<std::uint32_t> all;
    if(use_bpe_){std::string text;char b[65536];while(in){in.read(b,sizeof(b));auto n=in.gcount();if(n>0){if(text.size()+std::size_t(n)>256u*1024u*1024u){error="BPE evaluation corpus exceeds the 256 MiB tokenization limit.";return false;}text.append(b,std::size_t(n));}}if(in.bad()){error="Evaluation corpus read failed.";return false;}all=tokenizer_.encode(text);}
    else{char ch;while(in.get(ch))all.push_back(static_cast<std::uint32_t>(static_cast<unsigned char>(ch)));if(in.bad()){error="Evaluation corpus read failed.";return false;}}
    const std::size_t seq=cfg_.context;std::vector<std::uint32_t> window;window.reserve(seq+1);double sum=0;std::uint64_t count=0;
    auto evaluate_window=[&](){if(window.size()<2)return;std::vector<std::uint32_t> ids(window.begin(),window.end()-1);const auto logits=forward_logits(ids);for(std::size_t t=0;t<ids.size();++t){float mx=-std::numeric_limits<float>::infinity();for(std::size_t v=0;v<cfg_.vocab_size;++v)mx=std::max(mx,logits[t*cfg_.vocab_size+v]);double den=0;for(std::size_t v=0;v<cfg_.vocab_size;++v)den+=std::exp(std::max(-80.0f,logits[t*cfg_.vocab_size+v]-mx));sum+=std::log(den)-double(logits[t*cfg_.vocab_size+window[t+1]]-mx);++count;}};
    for(auto id:all){window.push_back(id);if(window.size()==seq+1){evaluate_window();const auto last=window.back();window.clear();window.push_back(last);}}
    if(window.size()>1)evaluate_window();
    if(in.bad()){error="Evaluation corpus read failed.";return false;}
    if(!count){error="Evaluation corpus must contain at least two tokens.";return false;}
    loss=sum/double(count);return std::isfinite(loss);
}

bool Model::save(const std::string&path,std::string&error)const{
    if(!ready_){error="No initialized model to save.";return false;}
    std::vector<const Tensor*> ps{embedding_,position_,final_norm_,lm_head_};
    for(auto&b:*blocks_)for(const Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})ps.push_back(p);
    for(auto*p:ps)if(!p->valid()){error="Refusing to save a checkpoint containing non-finite tensor data or optimizer state.";return false;}
    const std::filesystem::path destination(path),temporary=destination.string()+".tmp";
    std::error_code ec;if(destination.has_parent_path())std::filesystem::create_directories(destination.parent_path(),ec);
    if(ec){error="Cannot create checkpoint directory: "+ec.message();return false;}
    std::ofstream o(temporary,std::ios::binary|std::ios::trunc);if(!o){error="Cannot create temporary checkpoint.";return false;}
    o.write("NAIGPT33",8);auto w32=[&](std::uint32_t x){o.write(reinterpret_cast<const char*>(&x),4);};auto w64=[&](std::uint64_t x){o.write(reinterpret_cast<const char*>(&x),8);};
    w32(std::uint32_t(cfg_.layers));w32(std::uint32_t(cfg_.width));w32(std::uint32_t(cfg_.heads));w32(std::uint32_t(cfg_.context));w32(std::uint32_t(ff_));w32(std::uint32_t(cfg_.vocab_size));w32(std::uint32_t(ps.size()));w32(cfg_.quant_bits);
    for(auto*p:ps){w64(p->r);w64(p->c);w64(p->bits);w64(p->qdata.size());w64(p->qscale.size());if(p->bits==0)o.write(reinterpret_cast<const char*>(p->w.data()),std::streamsize(p->w.size()*sizeof(float)));else{o.write(reinterpret_cast<const char*>(p->qscale.data()),std::streamsize(p->qscale.size()*sizeof(float)));o.write(reinterpret_cast<const char*>(p->qdata.data()),std::streamsize(p->qdata.size()));}}
    w32(use_bpe_?1u:0u);if(use_bpe_&&!tokenizer_.save(o)){o.close();std::filesystem::remove(temporary,ec);error="Could not serialize the BPE tokenizer into the checkpoint.";return false;}
    o.flush();if(!o){o.close();std::filesystem::remove(temporary,ec);error="Checkpoint write failed.";return false;}o.close();
    std::filesystem::rename(temporary,destination,ec);
    if(ec){std::error_code re;std::filesystem::remove(destination,re);ec.clear();std::filesystem::rename(temporary,destination,ec);}
    if(ec){std::filesystem::remove(temporary);error="Cannot publish checkpoint: "+ec.message();return false;}
    return true;
}
bool Model::save_training_state(const std::string&path,std::size_t completed_epochs,
                                std::uint64_t dataset_fingerprint,std::string&error)const{
    if(!ready_||!training_buffers_){
        error="A resumable training state requires an initialized training model.";return false;
    }
    const std::filesystem::path destination(path);
    const std::filesystem::path temporary=destination.string()+".tmp";
    std::error_code ec;
    if(destination.has_parent_path())std::filesystem::create_directories(destination.parent_path(),ec);
    if(ec){error="Cannot create training-state directory: "+ec.message();return false;}
    std::ofstream out(temporary,std::ios::binary|std::ios::trunc);
    if(!out){error="Cannot create temporary training-state file.";return false;}
    auto w32=[&](std::uint32_t x){out.write(reinterpret_cast<const char*>(&x),sizeof(x));};
    auto w64=[&](std::uint64_t x){out.write(reinterpret_cast<const char*>(&x),sizeof(x));};
    auto wf=[&](float x){out.write(reinterpret_cast<const char*>(&x),sizeof(x));};
    out.write("NAITR33\0",8);
    w32(std::uint32_t(cfg_.layers));w32(std::uint32_t(cfg_.width));
    w32(std::uint32_t(cfg_.heads));w32(std::uint32_t(cfg_.context));
    w32(std::uint32_t(ff_));w32(std::uint32_t(cfg_.vocab_size));
    std::vector<const Tensor*> tensors{embedding_,position_,final_norm_,lm_head_};
    for(const auto&b:*blocks_)for(const Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})tensors.push_back(p);
    for(const Tensor*p:tensors)if(!p->valid()){error="Refusing to save training state containing non-finite tensor data or optimizer statistics.";return false;}
    w32(std::uint32_t(tensors.size()));w32(std::uint32_t(cfg_.grad_accum));
    wf(cfg_.learning_rate);wf(cfg_.weight_decay);wf(cfg_.grad_clip);
    w32((cfg_.adafactor?1u:0u)|(cfg_.activation_checkpointing?2u:0u)|(cfg_.cosine_schedule?4u:0u));w32(cfg_.quant_bits);w32(std::uint32_t(cfg_.shard_index));w32(std::uint32_t(cfg_.shard_count));w64(completed_epochs);w64(dataset_fingerprint);
    for(const Tensor*p:tensors){
        w64(p->r);w64(p->c);w64(p->bits);w64(p->qdata.size());w64(p->qscale.size());w64(p->residual16.size());w64(p->row_state.size());w64(p->col_state.size());
        if(p->bits==0)out.write(reinterpret_cast<const char*>(p->w.data()),std::streamsize(p->w.size()*sizeof(float)));
        else {out.write(reinterpret_cast<const char*>(p->qscale.data()),std::streamsize(p->qscale.size()*sizeof(float)));out.write(reinterpret_cast<const char*>(p->qdata.data()),std::streamsize(p->qdata.size()));}
        if(!p->residual16.empty())out.write(reinterpret_cast<const char*>(p->residual16.data()),std::streamsize(p->residual16.size()*sizeof(std::uint16_t)));
        out.write(reinterpret_cast<const char*>(p->row_state.data()),std::streamsize(p->row_state.size()*sizeof(float)));
        out.write(reinterpret_cast<const char*>(p->col_state.data()),std::streamsize(p->col_state.size()*sizeof(float)));
    }
    w32(use_bpe_?1u:0u);if(use_bpe_&&!tokenizer_.save(out)){out.close();std::filesystem::remove(temporary,ec);error="Could not serialize BPE tokenizer into resumable training state.";return false;}
    out.flush();
    if(!out){out.close();std::filesystem::remove(temporary,ec);error="Writing training-state checkpoint failed.";return false;}
    out.close();
    std::filesystem::rename(temporary,destination,ec);
    if(ec){
        // Windows does not replace an existing destination on rename.
        std::error_code remove_error;std::filesystem::remove(destination,remove_error);ec.clear();
        std::filesystem::rename(temporary,destination,ec);
    }
    if(ec){std::filesystem::remove(temporary);error="Cannot publish training-state checkpoint: "+ec.message();return false;}
    return true;
}

bool Model::load_training_state(const std::string&path,std::size_t&completed_epochs,
                                std::uint64_t&dataset_fingerprint,std::string&error){
    std::ifstream in(path,std::ios::binary);
    if(!in){error="Cannot open resumable training state.";return false;}
    char magic[8]{};in.read(magic,8);
    const bool newest=!std::memcmp(magic,"NAITR33\0",8),current=!std::memcmp(magic,"NAITR29\0",8),extended=newest||current||!std::memcmp(magic,"NAITR28\0",8),legacy=!std::memcmp(magic,"NAITR25\0",8);
    if(!in||(!extended&&!legacy)){error="Unsupported or corrupt NativeAI training-state file.";return false;}
    auto r32=[&](){std::uint32_t x=0;in.read(reinterpret_cast<char*>(&x),sizeof(x));return x;};
    auto r64=[&](){std::uint64_t x=0;in.read(reinterpret_cast<char*>(&x),sizeof(x));return x;};
    auto rf=[&](){float x=0;in.read(reinterpret_cast<char*>(&x),sizeof(x));return x;};
    Config c;c.layers=r32();c.width=r32();c.heads=r32();c.context=r32();c.ff_width=r32();
    const auto vocab=r32(),count=r32();c.vocab_size=vocab;c.grad_accum=r32();c.learning_rate=rf();c.weight_decay=rf();c.grad_clip=rf();
    const auto flags=r32();c.quant_bits=r32();if(extended){c.shard_index=r32();c.shard_count=r32();}const auto done=r64();const auto saved_fingerprint=r64();
    if(!in||(newest?(vocab<BYTE_VOCAB||vocab>65536):(vocab!=BYTE_VOCAB))||c.layers<1||c.layers>128||c.width<16||c.width>16384||
       c.heads<1||c.heads>256||c.width%c.heads||c.context<2||c.context>32768||
       c.ff_width<c.width||c.ff_width>8*c.width||c.grad_accum<1||c.grad_accum>1024||
       !(std::isfinite(c.learning_rate)&&c.learning_rate>0.0f&&c.learning_rate<=0.01f)||
       !std::isfinite(c.weight_decay)||c.weight_decay<0.0f||
       !std::isfinite(c.grad_clip)||c.grad_clip<0.0f||flags>((current||newest)?7u:3u)||count!=4+c.layers*9||c.shard_count<1||c.shard_count>64||c.shard_count>4+9*c.layers||c.shard_index>=c.shard_count||(c.quant_bits!=0&&c.quant_bits!=2&&c.quant_bits!=4)){
        error="Invalid dimensions or optimizer metadata in training-state file.";return false;
    }
    c.adafactor=(flags&1u)!=0;c.activation_checkpointing=(flags&2u)!=0;c.cosine_schedule=(flags&4u)!=0;
    const auto expected=expected_training_state_size(c,extended);std::error_code size_error;const auto actual=std::filesystem::file_size(path,size_error);
    if(size_error||expected==SAT||(!newest&&actual!=expected)||(newest&&actual<expected+4)){error="Training-state file size does not match its declared tensor dimensions.";return false;}
    use_bpe_=false;std::string init_error;if(!initialize(c,1,init_error,true)){error="Cannot allocate resumed model: "+init_error;return false;}
    std::vector<Tensor*> tensors{embedding_,position_,final_norm_,lm_head_};
    for(auto&b:*blocks_)for(Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})tensors.push_back(p);
    for(Tensor*p:tensors){
        const auto rows=r64(),cols=r64(),bits=r64(),qbytes=r64(),scales=r64(),residual_n=r64(),row_n=r64(),col_n=r64();
        const auto expected_qbytes=bits==4?(p->r*p->c+1)/2:(bits==2?(p->r*p->c+3)/4:0);
        if(!in||rows!=p->r||cols!=p->c||bits!=p->bits||qbytes!=expected_qbytes||scales!=(bits? p->r:0)||residual_n!=p->residual16.size()||row_n!=p->row_state.size()||col_n!=p->col_state.size()){
            clear();error="Training-state tensor metadata mismatch.";return false;
        }
        if(bits==0)in.read(reinterpret_cast<char*>(p->w.data()),std::streamsize(p->w.size()*sizeof(float)));
        else {in.read(reinterpret_cast<char*>(p->qscale.data()),std::streamsize(p->qscale.size()*sizeof(float)));in.read(reinterpret_cast<char*>(p->qdata.data()),std::streamsize(p->qdata.size()));}
        if(residual_n)in.read(reinterpret_cast<char*>(p->residual16.data()),std::streamsize(p->residual16.size()*sizeof(std::uint16_t)));
        in.read(reinterpret_cast<char*>(p->row_state.data()),std::streamsize(p->row_state.size()*sizeof(float)));
        in.read(reinterpret_cast<char*>(p->col_state.data()),std::streamsize(p->col_state.size()*sizeof(float)));
        if(!in){clear();error="Training-state file is truncated.";return false;}
        if(!p->valid()){clear();error="Training-state contains non-finite weights, quantization scales, residuals, or optimizer statistics.";return false;}
    }
    if(newest){std::uint32_t has_bpe=0;in.read(reinterpret_cast<char*>(&has_bpe),4);if(!in||has_bpe>1){clear();error="Invalid tokenizer metadata in training state.";return false;}use_bpe_=has_bpe!=0;if(use_bpe_&&(!tokenizer_.load(in)||tokenizer_.vocab_size()!=cfg_.vocab_size)){clear();error="Training-state BPE tokenizer is corrupt or vocabulary-mismatched.";return false;}}
    char extra;if(in.get(extra)){clear();error="Unexpected trailing bytes in training-state file.";return false;}
    completed_epochs=std::size_t(done);dataset_fingerprint=saved_fingerprint;
    return true;
}

bool Model::load(const std::string&path,std::string&error){return load_checkpoint(path,error,false);}
bool Model::load_for_training(const std::string&path,std::string&error){return load_checkpoint(path,error,true);}
bool Model::load_for_training(const std::string&path,const Config&training_config,std::string&error){return load_checkpoint(path,error,true,&training_config);}
bool Model::load_checkpoint(const std::string&path,std::string&error,bool training_buffers,const Config*training_config){
    std::ifstream in(path,std::ios::binary);if(!in){error="Cannot open checkpoint.";return false;}
    char magic[8]{};in.read(magic,8);const bool old=!std::memcmp(magic,"NAIGPT20",8),packed=!std::memcmp(magic,"NAIGPT25",8),modern=!std::memcmp(magic,"NAIGPT33",8);
    if(!in||(!old&&!packed&&!modern)){error="Unsupported NativeAI GPT checkpoint.";return false;}
    auto r32=[&](){std::uint32_t x=0;in.read(reinterpret_cast<char*>(&x),4);return x;};
    auto r64=[&](){std::uint64_t x=0;in.read(reinterpret_cast<char*>(&x),8);return x;};
    Config c;c.layers=r32();c.width=r32();c.heads=r32();c.context=r32();const auto saved_ff=r32();c.ff_width=saved_ff;const auto vocab=r32(),count=r32();if(packed||modern)c.quant_bits=r32();c.vocab_size=vocab;
    if(!in||(modern?(vocab<BYTE_VOCAB||vocab>65536):(vocab!=BYTE_VOCAB))||count!=4+c.layers*9||c.layers<1||c.layers>128||c.width<16||c.width>16384||c.heads<1||c.width%c.heads||c.context<2||c.context>32768||saved_ff<c.width||saved_ff>8*c.width||(c.quant_bits!=0&&c.quant_bits!=2&&c.quant_bits!=4)){error="Invalid checkpoint header or dimensions.";return false;}
    if(training_config){const auto& t=*training_config;if(t.layers!=c.layers||t.width!=c.width||t.heads!=c.heads||t.context!=c.context||t.vocab_size!=c.vocab_size||(t.ff_width&&t.ff_width!=saved_ff)||t.quant_bits!=c.quant_bits||t.shard_count<1||t.shard_count>64||t.shard_index>=t.shard_count){error="Initial checkpoint architecture, vocabulary, precision, or parameter-shard configuration does not match the requested training configuration.";return false;}
        c.grad_accum=t.grad_accum;c.learning_rate=t.learning_rate;c.weight_decay=t.weight_decay;c.grad_clip=t.grad_clip;c.adafactor=t.adafactor;c.activation_checkpointing=t.activation_checkpointing;c.cosine_schedule=t.cosine_schedule;c.shard_index=t.shard_index;c.shard_count=t.shard_count;}
    const auto expected=expected_checkpoint_size(c,old);std::error_code fec;const auto actual=std::filesystem::file_size(path,fec);
    if(fec||expected==SAT||(!modern&&actual!=expected)|| (modern&&actual<expected+4)){error="Checkpoint file size does not match its declared tensor dimensions.";return false;}
    use_bpe_=false;std::string init_error;if(!initialize(c,1,init_error,training_buffers)){error=init_error;return false;}
    std::vector<Tensor*> ps{embedding_,position_,final_norm_,lm_head_};for(auto&b:*blocks_)for(Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})ps.push_back(p);
    for(auto*p:ps){const auto rr=r64(),cc=r64();if(old){const auto sz=r64();if(!in||rr!=p->r||cc!=p->c||sz!=p->w.size()){error="Checkpoint tensor shape mismatch.";clear();return false;}in.read(reinterpret_cast<char*>(p->w.data()),std::streamsize(sz*sizeof(float)));}
        else{const auto bits=r64(),qbytes=r64(),scales=r64();const auto expected_q=bits==4?(p->r*p->c+1)/2:(bits==2?(p->r*p->c+3)/4:0);
            if(!in||rr!=p->r||cc!=p->c||bits!=p->bits||qbytes!=expected_q||scales!=(bits?p->r:0)){error="Quantized checkpoint tensor metadata mismatch.";clear();return false;}
            if(bits==0)in.read(reinterpret_cast<char*>(p->w.data()),std::streamsize(p->w.size()*sizeof(float)));
            else{in.read(reinterpret_cast<char*>(p->qscale.data()),std::streamsize(p->qscale.size()*sizeof(float)));in.read(reinterpret_cast<char*>(p->qdata.data()),std::streamsize(p->qdata.size()));}}
        if(!in){error="Truncated checkpoint tensor.";clear();return false;}if(!p->valid()){error="Checkpoint contains non-finite tensor values or invalid quantization scales.";clear();return false;}}
    if(modern){std::uint32_t has_bpe=0;in.read(reinterpret_cast<char*>(&has_bpe),4);if(!in||has_bpe>1){error="Invalid tokenizer metadata in checkpoint.";clear();return false;}use_bpe_=has_bpe!=0;if(use_bpe_&&(!tokenizer_.load(in)||tokenizer_.vocab_size()!=cfg_.vocab_size)){error="Checkpoint BPE tokenizer is corrupt or does not match the embedding vocabulary.";clear();return false;}}
    char extra;if(in.get(extra)){error="Unexpected trailing checkpoint bytes.";clear();return false;}return true;
}

bool Model::merge_checkpoints(const std::vector<std::string>& inputs,const std::string& output,std::string& error){
    if(inputs.size()<2){error="At least two branch checkpoints are required for merging.";return false;}
    Model merged;if(!merged.load(inputs.front(),error)){error="Cannot load first branch: "+error;return false;}
    auto tensors=[](Model& m){std::vector<Tensor*> v{m.embedding_,m.position_,m.final_norm_,m.lm_head_};for(auto&b:*m.blocks_)for(Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})v.push_back(p);return v;};
    auto dst=tensors(merged);const Config base=merged.cfg_;
    std::error_code ec;const std::filesystem::path acc_path=output+".merge-accum.tmp";
    const auto required=sat_mul(merged.parameter_count(),sizeof(float));
    if(required==SAT){error="Merge accumulator size overflow.";return false;}
    if(acc_path.has_parent_path())std::filesystem::create_directories(acc_path.parent_path(),ec);
    if(ec){error="Cannot create merge directory: "+ec.message();return false;}
    auto space=std::filesystem::space(acc_path.has_parent_path()?acc_path.parent_path():std::filesystem::current_path(),ec);
    if(!ec&&space.available<required){error="Insufficient disk space for the streaming FP32 merge accumulator ("+std::to_string(required)+" bytes required).";return false;}
    std::fstream accumulator(acc_path,std::ios::binary|std::ios::in|std::ios::out|std::ios::trunc);
    if(!accumulator){error="Cannot create streaming merge accumulator.";return false;}
    std::uint64_t offset=0;
    for(auto*p:dst){auto values=p->values();accumulator.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size()*sizeof(float)));offset+=std::uint64_t(values.size()*sizeof(float));}
    if(!accumulator){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot initialize merge accumulator.";return false;}
    for(std::size_t branch=1;branch<inputs.size();++branch){
        Model part;if(!part.load(inputs[branch],error)){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot load branch "+std::to_string(branch)+": "+error;return false;}
        const auto& c=part.cfg_;
        std::ostringstream base_tok,part_tok;if(merged.use_bpe_)merged.tokenizer_.save(base_tok);if(part.use_bpe_)part.tokenizer_.save(part_tok);
        if(c.layers!=base.layers||c.width!=base.width||c.heads!=base.heads||c.context!=base.context||c.vocab_size!=base.vocab_size||part.ff_!=merged.ff_||c.quant_bits!=base.quant_bits||part.use_bpe_!=merged.use_bpe_||base_tok.str()!=part_tok.str()){
            accumulator.close();std::filesystem::remove(acc_path,ec);error="Branch checkpoints have incompatible architecture or weight precision.";return false;
        }
        auto src=tensors(part);std::uint64_t pos=0;
        for(std::size_t ti=0;ti<dst.size();++ti){auto values=src[ti]->values();std::vector<float> sums(values.size());
            accumulator.clear();accumulator.seekg(std::streamoff(pos));accumulator.read(reinterpret_cast<char*>(sums.data()),std::streamsize(sums.size()*sizeof(float)));
            if(!accumulator){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot read merge accumulator.";return false;}
            for(std::size_t k=0;k<sums.size();++k)sums[k]+=values[k];
            accumulator.clear();accumulator.seekp(std::streamoff(pos));accumulator.write(reinterpret_cast<const char*>(sums.data()),std::streamsize(sums.size()*sizeof(float)));
            if(!accumulator){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot update merge accumulator.";return false;}
            pos+=std::uint64_t(sums.size()*sizeof(float));
        }
        if(pos!=offset){accumulator.close();std::filesystem::remove(acc_path,ec);error="Branch tensor layout differs from the merge accumulator.";return false;}
    }
    accumulator.flush();if(!accumulator){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot flush merge accumulator.";return false;}
    std::uint64_t pos=0;for(auto*p:dst){std::vector<float> average(p->r*p->c);accumulator.clear();accumulator.seekg(std::streamoff(pos));accumulator.read(reinterpret_cast<char*>(average.data()),std::streamsize(average.size()*sizeof(float)));
        if(!accumulator){accumulator.close();std::filesystem::remove(acc_path,ec);error="Cannot read final merged tensor.";return false;}
        const float divisor=float(inputs.size());for(auto&v:average){v/=divisor;if(!std::isfinite(v)){accumulator.close();std::filesystem::remove(acc_path,ec);error="Non-finite value encountered during branch averaging.";return false;}}
        p->store_values(average,p->bits,false);pos+=std::uint64_t(average.size()*sizeof(float));
    }
    accumulator.close();std::filesystem::remove(acc_path,ec);
    if(!merged.save(output,error))return false;
    return true;
}

bool Model::merge_sharded_checkpoints(const std::vector<std::string>&inputs,const std::string&output,std::string&error){
    if(inputs.size()<2||inputs.size()>64){error="Sharded merge requires between 2 and 64 branch checkpoints.";return false;}
    Model merged;if(!merged.load(inputs.front(),error)){error="Cannot load parameter-shard 0: "+error;return false;}
    if(inputs.size()>4+9*merged.cfg_.layers){error="There are more branches than trainable tensor groups in this model.";return false;}
    auto tensors=[](Model&m){std::vector<Tensor*>v{m.embedding_,m.position_,m.final_norm_,m.lm_head_};for(auto&b:*m.blocks_)for(Tensor*p:{&b.n1,&b.q,&b.k,&b.v,&b.o,&b.n2,&b.gate,&b.up,&b.down})v.push_back(p);return v;};
    auto dst=tensors(merged);const Config base=merged.cfg_;
    for(std::size_t branch=1;branch<inputs.size();++branch){
        Model part;if(!part.load(inputs[branch],error)){error="Cannot load parameter-shard "+std::to_string(branch)+": "+error;return false;}
        const auto&c=part.cfg_;std::ostringstream base_tok,part_tok;if(merged.use_bpe_)merged.tokenizer_.save(base_tok);if(part.use_bpe_)part.tokenizer_.save(part_tok);if(c.layers!=base.layers||c.width!=base.width||c.heads!=base.heads||c.context!=base.context||c.vocab_size!=base.vocab_size||part.ff_!=merged.ff_||c.quant_bits!=base.quant_bits||part.use_bpe_!=merged.use_bpe_||base_tok.str()!=part_tok.str()){error="Parameter-shard checkpoints have incompatible architecture, vocabulary, tokenizer, or precision.";return false;}
        auto src=tensors(part);for(std::size_t ti=0;ti<src.size();++ti)if(ti%inputs.size()==branch){auto values=src[ti]->values();dst[ti]->store_values(values,dst[ti]->bits,false);}
    }
    if(!merged.save(output,error))return false;
    return true;
}

std::vector<float> Model::forward_logits(const std::vector<std::uint32_t>& ids)const{
    const std::size_t T=ids.size(),D=cfg_.width,F=ff_,H=cfg_.heads,HD=D/H;const auto embw=embedding_->view(),posw=position_->view();std::vector<float>x(T*D);for(std::size_t t=0;t<T;++t)for(std::size_t j=0;j<D;++j)x[t*D+j]=embw.data()[ids[t]*D+j]+posw.data()[t*D+j];
    for(const auto&b:*blocks_){const auto n1w=b.n1.view(),qw=b.q.view(),kw=b.k.view(),vw=b.v.view(),ow=b.o.view(),n2w=b.n2.view(),gw=b.gate.view(),uw=b.up.view(),dw=b.down.view();std::vector<float>n1,inv1,q(T*D),k(T*D),v(T*D),att(T*D,0),scores(T);rms_forward(x.data(),n1w.data(),n1,T,D,inv1);linear(n1.data(),qw.data(),q.data(),T,D,D);linear(n1.data(),kw.data(),k.data(),T,D,D);linear(n1.data(),vw.data(),v.data(),T,D,D);float inv=1.0f/std::sqrt(float(HD));for(std::size_t t=0;t<T;++t)for(std::size_t h=0;h<H;++h){float mx=-1e30f;double sum=0;for(std::size_t s=0;s<=t;++s){scores[s]=dot_f32(q.data()+t*D+h*HD,k.data()+s*D+h*HD,HD)*inv;mx=std::max(mx,scores[s]);}for(std::size_t s=0;s<=t;++s){scores[s]=std::exp(std::max(-80.0f,scores[s]-mx));sum+=scores[s];}for(std::size_t s=0;s<=t;++s){float p=float(scores[s]/sum);for(std::size_t j=0;j<HD;++j)att[t*D+h*HD+j]+=p*v[s*D+h*HD+j];}}
        std::vector<float>proj(T*D);linear(att.data(),ow.data(),proj.data(),T,D,D);for(std::size_t i=0;i<T*D;++i)x[i]+=proj[i];std::vector<float>n2,inv2; rms_forward(x.data(),n2w.data(),n2,T,D,inv2);std::vector<float>g(T*F),u(T*F),a(T*F),down(T*D);linear(n2.data(),gw.data(),g.data(),T,D,F);linear(n2.data(),uw.data(),u.data(),T,D,F);for(std::size_t i=0;i<T*F;++i)a[i]=silu(g[i])*u[i];linear(a.data(),dw.data(),down.data(),T,F,D);for(std::size_t i=0;i<T*D;++i)x[i]+=down[i];}
    const auto fnw=final_norm_->view(),headw=lm_head_->view();std::vector<float>nf,invf;rms_forward(x.data(),fnw.data(),nf,T,D,invf);std::vector<float>logits(T*cfg_.vocab_size);linear(nf.data(),headw.data(),logits.data(),T,D,cfg_.vocab_size);return logits;
}
std::string Model::generate(const std::string&prompt,std::size_t max_tokens,float temperature,std::uint64_t seed,std::size_t top_k,float top_p,float repetition_penalty)const{
    if(!ready_) return {};
    temperature=std::clamp(temperature,0.05f,2.0f);
    top_p=std::clamp(top_p,0.05f,1.0f);
    repetition_penalty=std::clamp(repetition_penalty,1.0f,2.0f);
    if(top_k==0||top_k>cfg_.vocab_size)top_k=cfg_.vocab_size;
    std::vector<std::uint32_t>ids=use_bpe_?tokenizer_.encode(prompt):std::vector<std::uint32_t>(prompt.begin(),prompt.end());
    if(ids.empty())ids.push_back(0);
    if(ids.size()>cfg_.context)ids.erase(ids.begin(),ids.end()-std::ptrdiff_t(cfg_.context));
    std::mt19937_64 rng(seed?seed:std::random_device{}());std::string out;
    for(std::size_t n=0;n<max_tokens;++n){
        auto logits=forward_logits(ids);const std::size_t row=ids.size()-1;
        std::vector<std::pair<float,std::size_t>> ranked;ranked.reserve(cfg_.vocab_size);
        for(std::size_t v=0;v<cfg_.vocab_size;++v){
            float value=logits[row*cfg_.vocab_size+v];
            if(repetition_penalty>1.0f&&std::find(ids.begin(),ids.end(),static_cast<std::uint32_t>(v))!=ids.end())
                value=value>=0.0f?value/repetition_penalty:value*repetition_penalty;
            ranked.emplace_back(value/temperature,v);
        }
        std::partial_sort(ranked.begin(),ranked.begin()+std::ptrdiff_t(top_k),ranked.end(),[](const auto&a,const auto&b){return a.first>b.first;});
        ranked.resize(top_k);const float mx=ranked.front().first;
        std::vector<double>weights;weights.reserve(top_k);double sum=0.0;
        for(const auto&item:ranked){double w=std::exp(std::max(-80.0f,item.first-mx));weights.push_back(w);sum+=w;}
        // Nucleus filtering keeps the smallest high-probability prefix whose mass reaches top_p.
        std::size_t keep=ranked.size();double cumulative=0.0;
        for(std::size_t i=0;i<weights.size();++i){cumulative+=weights[i]/sum;if(cumulative>=top_p){keep=i+1;break;}}
        weights.resize(keep);ranked.resize(keep);
        std::discrete_distribution<std::size_t>dist(weights.begin(),weights.end());
        const auto id=static_cast<std::uint32_t>(ranked[dist(rng)].second);
        if(use_bpe_)out+=tokenizer_.decode(std::vector<std::uint32_t>{id});
        else out.push_back(static_cast<char>(id));
        ids.push_back(id);if(ids.size()>cfg_.context)ids.erase(ids.begin());
    }
    return out;
}
}
