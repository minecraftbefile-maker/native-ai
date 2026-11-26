#include "cpu_kernels.hpp"
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc,char**argv){
    const std::size_t n=argc>1?std::strtoull(argv[1],nullptr,10):768;
    const int threads=argc>2?std::atoi(argv[2]):1;
    if(n<16||n>4096||threads<1||threads>256){std::cerr<<"Usage: nativeai-pytorch-gemm-compare [dimension 16..4096] [threads 1..256]\n";return 2;}
    at::set_num_threads(threads);
    at::set_num_interop_threads(1);
    at::manual_seed(7);
    auto opts=at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    auto a=at::rand({static_cast<long>(n),static_cast<long>(n)},opts);
    auto b=at::rand({static_cast<long>(n),static_cast<long>(n)},opts);
    auto out=at::empty({static_cast<long>(n),static_cast<long>(n)},opts);
    std::vector<float>A(n*n),B(n*n),C(n*n);
    std::copy(a.data_ptr<float>(),a.data_ptr<float>()+A.size(),A.begin());
    std::copy(b.data_ptr<float>(),b.data_ptr<float>()+B.size(),B.begin());
    std::string error; nai::cpu::GemmStats stats;
    auto native=[&](){return nai::cpu::gemm_f32(A.data(),B.data(),C.data(),n,n,n,threads,error,&stats);};
    auto torch=[&](){at::mm_out(out,a,b);};
    for(int i=0;i<8;++i){if(!native()){std::cerr<<error<<'\n';return 1;}torch();}
    constexpr int repeats=21;
    std::vector<double> native_ms,torch_ms;native_ms.reserve(repeats);torch_ms.reserve(repeats);
    for(int i=0;i<repeats;++i){
        if((i&1)==0){
            auto t0=std::chrono::steady_clock::now();if(!native()){std::cerr<<error<<'\n';return 1;}
            native_ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());
            auto t1=std::chrono::steady_clock::now();torch();
            torch_ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count());
        }else{
            auto t0=std::chrono::steady_clock::now();torch();
            torch_ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());
            auto t1=std::chrono::steady_clock::now();if(!native()){std::cerr<<error<<'\n';return 1;}
            native_ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count());
        }
    }
    auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};
    const double native_time=median(native_ms),torch_time=median(torch_ms);
    torch(); const float* ref=out.data_ptr<float>();double max_error=0;
    for(std::size_t i=0;i<C.size();++i)max_error=std::max(max_error,double(std::abs(C[i]-ref[i])));
    std::cout<<"Same-host FP32 GEMM comparison (preallocated outputs, alternating order, 8 warmups + 21 samples)\n"
             <<"CPU threads requested: "<<threads<<" | matrix: "<<n<<"x"<<n<<" | dtype: FP32\n"
             <<"NativeAI backend: "<<stats.backend<<" (direct caller-owned buffers)\n"
             <<"NativeAI median: "<<std::fixed<<std::setprecision(3)<<native_time<<" ms\n"
             <<"PyTorch ATen median: "<<torch_time<<" ms\n"
             <<"NativeAI/PyTorch time ratio: "<<std::setprecision(3)<<(native_time/torch_time)<<"x\n"
             <<"Maximum absolute output difference: "<<std::scientific<<max_error<<"\n";
}
