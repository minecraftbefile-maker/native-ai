#include "cpu_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main(int argc,char**argv){
    const std::size_t n=argc>1?std::strtoull(argv[1],nullptr,10):768;
    const std::size_t threads=argc>2?std::strtoull(argv[2],nullptr,10):1;
    if(n<16||n>4096||threads<1||threads>256){std::cerr<<"Usage: nativeai-kernel-bench [dimension 16..4096] [threads 1..256]\n";return 2;}
    std::vector<float>A(n*n),B(n*n),C(n*n),R;
    std::mt19937 rng(7);std::uniform_real_distribution<float>d(-0.1f,0.1f);
    for(auto&x:A)x=d(rng);for(auto&x:B)x=d(rng);
    nai::cpu::GemmStats stats;std::string error;
    auto run=[&](){return nai::cpu::gemm_f32(A.data(),B.data(),C.data(),n,n,n,threads,error,&stats);};
    for(int i=0;i<4;++i)if(!run()){std::cerr<<error<<'\n';return 1;}
    std::vector<double> samples;samples.reserve(15);
    for(int i=0;i<15;++i){auto t=std::chrono::steady_clock::now();if(!run()){std::cerr<<error<<'\n';return 1;}samples.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
    std::sort(samples.begin(),samples.end());const double median=samples[samples.size()/2];
    double max_error=-1.0;
    if(n<=1024){R.resize(n*n);if(!nai::cpu::gemm_f32_reference(A.data(),B.data(),R.data(),n,n,n,error)){std::cerr<<error<<'\n';return 1;}max_error=0;for(std::size_t i=0;i<C.size();++i)max_error=std::max(max_error,double(std::abs(C[i]-R[i])));}
    const double ops=2.0*double(n)*double(n)*double(n);
    std::cout<<"NativeAI CPU GEMM benchmark (FP32, 4 warmups + 15 samples, median)\n"
             <<"Dimension: "<<n<<"x"<<n<<"x"<<n<<"\nThreads: "<<stats.threads<<"\nTile: "<<stats.tile_m<<"x"<<stats.tile_n<<"x"<<stats.tile_k<<"\n"
             <<"Median time: "<<std::fixed<<std::setprecision(3)<<median<<" ms\n"
             <<"Throughput: "<<std::setprecision(2)<<(ops/(median*1e6))<<" GFLOP/s\n"
             <<"Maximum absolute error: ";if(max_error>=0)std::cout<<std::scientific<<max_error<<"\n";else std::cout<<"not computed (reference disabled above 1024)\n";
    std::cout<<"Checksum: "<<std::fixed<<std::setprecision(6)<<C[(n/2)*n+n/2]<<"\n";
}
