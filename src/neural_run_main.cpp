#include "neural.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>

int run_neural_server(const nai::NeuralLM&,int,std::size_t);
int main(int argc,char**argv){
    if(argc<3){std::cout<<"NativeAI Neural Runtime\nUsage: nativeai-neural-run <model.nainet> generate <prompt...> [--tokens N] [--temperature X]\n       nativeai-neural-run <model.nainet> serve [--port 8081] [--threads 10]\n";return 2;}
    std::string model_path=argv[1],cmd=argv[2];
    nai::NeuralLM model;std::string error;if(!model.load(model_path,error)){std::cerr<<error<<"\n";return 1;}
    std::cerr<<"Model storage: read-only demand-paged mapping | mapped="<<model.mapped_bytes()
             <<" bytes | tensor heap copy="<<model.weight_heap_bytes()<<" bytes\n";
    if(cmd=="generate"){
        std::string prompt;std::size_t tokens=160;double temp=.8;
        for(int i=3;i<argc;++i){std::string a=argv[i];
            if(a=="--tokens"&&i+1<argc){tokens=std::clamp<std::size_t>(std::strtoull(argv[++i],nullptr,10),1,4096);}
            else if(a=="--temperature"&&i+1<argc)temp=std::atof(argv[++i]);
            else {if(!prompt.empty())prompt+=' ';prompt+=a;}
        }
        std::cout<<model.generate(prompt,tokens,temp)<<"\n";return 0;
    }
    if(cmd=="serve"){
        int port=8081;std::size_t threads=10;
        for(int i=3;i<argc;++i){std::string a=argv[i];if((a=="--port"||a=="--threads")&&i+1<argc){std::string v=argv[++i];if(a=="--port")port=std::atoi(v.c_str());else if(a=="--threads")threads=std::clamp<std::size_t>(std::strtoull(v.c_str(),nullptr,10),1,256);}}
        return run_neural_server(model,port,threads);
    }
    std::cerr<<"Unknown command.\n";return 2;
}
