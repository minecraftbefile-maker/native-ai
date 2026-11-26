#include "engine.hpp"
#include <chrono>
#include <iostream>
#include <string>

int main(int argc,char**argv){
    if(argc<2){std::cerr<<"Usage: nativeai_bench <database> [iterations]\n";return 2;}
    std::size_t iterations=10000;
    if(argc>=3)iterations=static_cast<std::size_t>(std::stoull(argv[2]));
    nai::Engine engine;std::string error;
    if(!engine.load(argv[1],error)){std::cerr<<error<<'\n';return 1;}
    const std::string queries[]={"What is JSONL?","ما اسمك؟","Why is the sky blue?","ما هي ذاكرة RAM؟","Who invented telephone?"};
    std::size_t hits=0;
    const auto start=std::chrono::steady_clock::now();
    for(std::size_t i=0;i<iterations;++i){
        auto result=engine.search(queries[i%5],5);
        if(!result.empty())++hits;
    }
    const auto end=std::chrono::steady_clock::now();
    const double seconds=std::chrono::duration<double>(end-start).count();
    std::cout<<"documents="<<engine.size()<<" iterations="<<iterations
             <<" successful_searches="<<hits<<" elapsed_seconds="<<seconds
             <<" queries_per_second="<<(seconds>0?iterations/seconds:0.0)
             <<" average_ms="<<(seconds*1000.0/iterations)<<'\n';
    return hits==iterations?0:1;
}
