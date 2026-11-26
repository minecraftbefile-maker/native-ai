#include "neural.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc,char**argv){
    if(argc<2){std::cerr<<"Usage: nativeai-neural-bench <model.nainet> [generated_bytes=512] [repeats=9]\n";return 2;}
    const std::size_t bytes=argc>2?std::strtoull(argv[2],nullptr,10):512;
    const int repeats=argc>3?std::atoi(argv[3]):9;
    if(bytes<1||bytes>4096||repeats<3||repeats>101){std::cerr<<"Invalid benchmark size or repeat count.\n";return 2;}
    nai::NeuralLM model;std::string error;if(!model.load(argv[1],error)){std::cerr<<error<<'\n';return 1;}
    model.set_knowledge({});
    const std::string prompt="Benchmark prompt for NativeAI autoregressive inference.";
    for(int i=0;i<3;++i)(void)model.generate(prompt,bytes,0.7,32,1234+i);
    std::vector<double> times;times.reserve(repeats);std::size_t produced=0;
    for(int i=0;i<repeats;++i){const auto t=std::chrono::steady_clock::now();auto out=model.generate(prompt,bytes,0.7,32,9000+i);const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();produced=out.size();times.push_back(ms);}
    std::sort(times.begin(),times.end());const double median=times[times.size()/2];
    std::cout<<"NativeAI autoregressive inference benchmark\n"
             <<"Generated output bytes (last run): "<<produced<<"\n"
             <<"Median generation time: "<<std::fixed<<std::setprecision(3)<<median<<" ms\n"
             <<"Generation throughput: "<<std::setprecision(2)<<(produced/(median/1000.0))<<" byte-tokens/s\n"
             <<"Model mapped bytes: "<<model.mapped_bytes()<<" | tensor heap copy bytes: "<<model.weight_heap_bytes()<<"\n";
}
