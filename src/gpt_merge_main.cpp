#include "gpt.hpp"
#include <iostream>
#include <string>
#include <vector>
int main(int argc,char**argv){
    const bool sharded=argc>1&&std::string(argv[1])=="--sharded";
    const int first=sharded?2:1;
    if(argc<first+3||std::string(argv[1])=="--help"){
        std::cout<<"NativeAI checkpoint merger\n"
                 <<"Usage: nativeai-gpt-merge <output.naigpt> <branch-1.naigpt> <branch-2.naigpt> [branch...]\n"
                 <<"       nativeai-gpt-merge --sharded <output.naigpt> <parameter-shard-0> <parameter-shard-1> [branch...]\n"
                 <<"Default mode averages matching weights (model soup). --sharded mode assembles each tensor from the branch assigned to that tensor, for NativeAI parameter-sharded training.\n";
        return argc<first+3?2:0;
    }
    const std::string output=argv[first];std::vector<std::string>inputs;for(int i=first+1;i<argc;++i)inputs.emplace_back(argv[i]);
    std::string error;const bool ok=sharded?nai::gpt::Model::merge_sharded_checkpoints(inputs,output,error):nai::gpt::Model::merge_checkpoints(inputs,output,error);
    if(!ok){std::cerr<<"Merge failed: "<<error<<'\n';return 1;}
    std::cout<<(sharded?"NATIVEAI PARAMETER-SHARD ASSEMBLY COMPLETE\n":"NATIVEAI BRANCH WEIGHT AVERAGING COMPLETE\n")<<"Branches: "<<inputs.size()<<"\nOutput: "<<output<<"\n";return 0;
}
