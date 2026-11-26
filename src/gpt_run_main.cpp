#include "gpt.hpp"
#include "gpu_backend.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc,char**argv){
    std::cerr<<nai::gpu::device_info()<<"\n";
    if(argc<4||std::string(argv[2])!="generate"){
        std::cerr<<"Usage: nativeai-gpt-run <model.naigpt> generate <prompt> [tokens=128] [temperature=0.8] [top_k=40] [top_p=0.9] [repetition_penalty=1.15] [seed=0]\n";
        return 2;
    }
    auto uarg=[&](int i,std::size_t d){if(argc<=i)return d;char*e=nullptr;auto v=std::strtoull(argv[i],&e,10);return e&&*e=='\0'?std::size_t(v):d;};
    auto farg=[&](int i,float d){if(argc<=i)return d;char*e=nullptr;float v=std::strtof(argv[i],&e);return e&&*e=='\0'?v:d;};
    nai::gpt::Model model;std::string error;
    if(!model.load(argv[1],error)){std::cerr<<error<<'\n';return 1;}
    const auto tokens=uarg(4,128);const float temperature=farg(5,0.8f);
    const auto top_k=uarg(6,40);const float top_p=farg(7,0.9f);
    const float repetition=farg(8,1.15f);const auto seed=static_cast<std::uint64_t>(uarg(9,0));
    if(tokens>100000||!(temperature>0.0f&&temperature<=2.0f)||top_k>256||!(top_p>0.0f&&top_p<=1.0f)||!(repetition>=1.0f&&repetition<=2.0f)){
        std::cerr<<"Invalid generation settings. Check token limit, temperature, top-k, top-p and repetition penalty.\\n";return 2;
    }
    std::cout<<model.generate(argv[3],tokens,temperature,seed,top_k,top_p,repetition)<<'\n';
    return 0;
}
