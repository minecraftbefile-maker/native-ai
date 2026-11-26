#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif
namespace fs=std::filesystem;
namespace {
std::string quote(const std::string&s){
#ifdef _WIN32
    std::string out="\"";for(char c:s){if(c=='"')out+='\\';out+=c;}return out+"\"";
#else
    std::string out="'";for(char c:s){if(c=='\'')out+="'\\''";else out+=c;}return out+"'";
#endif
}
bool run(const std::vector<std::string>&args){std::string command;for(const auto&a:args){if(!command.empty())command+=' ';command+=quote(a);}std::cout<<"\n[split-training] ";for(std::size_t i=0;i<args.size();++i)std::cout<<(i?" ":"")<<args[i];std::cout<<'\n'<<std::flush;int rc=std::system(command.c_str());
#ifndef _WIN32
    if(rc!=-1&&WIFEXITED(rc))return WEXITSTATUS(rc)==0;
#endif
    return rc==0;
}
std::uint64_t fingerprint(const fs::path&path){std::ifstream in(path,std::ios::binary);if(!in)return 0;std::uint64_t h=1469598103934665603ULL;char b[65536];while(in){in.read(b,sizeof(b));for(std::streamsize i=0;i<in.gcount();++i){h^=static_cast<unsigned char>(b[i]);h*=1099511628211ULL;}}return in.bad()?0:h;}
}
int main(int argc,char**argv){
    if(argc<3||std::string(argv[1])=="--help"){
        std::cout<<"NativeAI parameter-split training (sequential branches + tensor assembly)\n"
                 <<"Usage: nativeai-gpt-split-train <corpus.txt|corpus.jsonl> <output.naigpt> [branches=10] [layers=2] [width=128] [heads=4] [context=128] [epochs=1] [lr=0.001] [grad_accum=1] [memory_gib=0] [grad_clip=1.0] [precision=fp32|q4|q2] [validation.txt|validation.jsonl|-] [--init-from checkpoint.naigpt] [--rounds N] [--cosine-lr]\n"
                 <<"Each branch sees the COMPLETE corpus but allocates gradients, Adafactor state and Q4/Q2 error feedback only for its assigned parameter tensors. Frozen tensors still participate in forward/backward propagation. Branches run sequentially, then their owned tensors are assembled.\n"
                 <<"The default is 10 branches and 2 merge rounds. Constant learning rate is the default; --cosine-lr enables deterministic per-epoch cosine decay. Full model weights, full-model activations and one layer's dequantization workspace are still required.\n";
        return argc<3?2:0;
    }
    auto number=[&](int i,std::size_t d){if(argc<=i)return d;char*e=nullptr;auto v=std::strtoull(argv[i],&e,10);return e&&!*e?std::size_t(v):std::size_t(0);};
    const std::size_t branches=number(3,10);if(branches<2||branches>64){std::cerr<<"Branch count must be between 2 and 64.\n";return 2;}
    const std::string input=argv[1],output=argv[2],precision=argc>13?argv[13]:"fp32";
    if(precision!="fp32"&&precision!="q4"&&precision!="q2"){std::cerr<<"Precision must be fp32, q4 or q2.\n";return 2;}
    std::error_code ec;if(!fs::is_regular_file(input,ec)||ec){std::cerr<<"Training corpus does not exist or is not a regular file.\n";return 1;}
    const std::string layers=argc>4?argv[4]:"2",width=argc>5?argv[5]:"128",heads=argc>6?argv[6]:"4",context=argc>7?argv[7]:"128",epochs=argc>8?argv[8]:"1",lr=argc>9?argv[9]:"0.001",accum=argc>10?argv[10]:"1",memory=argc>11?argv[11]:"0",clip=argc>12?argv[12]:"1.0";
    char*layer_end=nullptr;const auto layer_count=std::strtoull(layers.c_str(),&layer_end,10);if(!layer_end||*layer_end||layer_count<1||branches>4+9*layer_count){std::cerr<<"Branch count cannot exceed the model's tensor count (4 + 9*layers).\n";return 2;}
    std::string validation,init_from;std::size_t rounds=2;bool cosine_lr=false;if(argc>14&&std::string(argv[14])!="-"&&std::string(argv[14])!="--init-from"&&std::string(argv[14])!="--rounds"&&std::string(argv[14])!="--cosine-lr")validation=argv[14];
    for(int i=14;i<argc;++i){const std::string option=argv[i];if(option=="--init-from"&&i+1<argc)init_from=argv[++i];else if(option=="--rounds"&&i+1<argc)rounds=std::strtoull(argv[++i],nullptr,10);else if(option=="--cosine-lr")cosine_lr=true;else if(i==14&&!validation.empty())continue;else if(i==14&&option=="-")continue;else{std::cerr<<"Unknown or incomplete split-training option: "<<argv[i]<<'\n';return 2;}}
    if(rounds<1||rounds>100){std::cerr<<"Merge rounds must be between 1 and 100.\n";return 2;}
    const auto corpus_hash=fingerprint(input);if(!corpus_hash){std::cerr<<"Cannot fingerprint training corpus.\n";return 1;}
    const auto init_hash=init_from.empty()?0:fingerprint(init_from);if(!init_from.empty()&&!init_hash){std::cerr<<"Cannot read initial checkpoint for split training.\n";return 1;}
    fs::path branch_root=output+".branches";fs::create_directories(branch_root,ec);if(ec){std::cerr<<"Cannot create branch directory: "<<ec.message()<<'\n';return 1;}
    fs::path self=fs::absolute(argv[0]);fs::path bin=self.parent_path();const std::string trainer=(bin/"nativeai-gpt-train").string(),merger=(bin/"nativeai-gpt-merge").string(),evaluator=(bin/"nativeai-gpt-eval").string(),initializer=(bin/"nativeai-gpt-init").string();
    fs::path base_checkpoint;if(!init_from.empty()){
        base_checkpoint=branch_root/"initial-base-user.naigpt";
        if(fingerprint(base_checkpoint)!=init_hash){fs::copy_file(init_from,base_checkpoint,fs::copy_options::overwrite_existing,ec);if(ec){std::cerr<<"Cannot preserve the initial checkpoint for repeatable split rounds: "<<ec.message()<<'\n';return 1;}}
    }else{
        const std::string base_name="initial-base-L"+layers+"-W"+width+"-H"+heads+"-C"+context+"-"+precision+".naigpt";base_checkpoint=branch_root/base_name;
        if(!fs::exists(base_checkpoint)){if(!run({initializer,base_checkpoint.string(),layers,width,heads,context,"1312901426",precision})){std::cerr<<"Cannot create the deterministic initial model checkpoint.\n";return 1;}}
    }
    std::cout<<"NativeAI parameter-split training: "<<branches<<" branches x "<<rounds<<" rounds, sequential, precision="<<precision<<"\n";
    for(std::size_t round=0;round<rounds;++round){
        const auto base_hash=fingerprint(base_checkpoint);if(!base_hash){std::cerr<<"Cannot fingerprint current round's base checkpoint.\n";return 1;}
        std::ostringstream rd;rd<<"round-"<<std::setw(2)<<std::setfill('0')<<round;fs::path round_dir=branch_root/rd.str();fs::create_directories(round_dir,ec);if(ec){std::cerr<<"Cannot create round directory: "<<ec.message()<<'\n';return 1;}
        std::vector<fs::path>checkpoints;for(std::size_t i=0;i<branches;++i){std::ostringstream n;n<<"branch-"<<std::setw(2)<<std::setfill('0')<<i<<".naigpt";checkpoints.push_back(round_dir/n.str());}
        for(std::size_t i=0;i<branches;++i){
            std::ostringstream metadata;metadata<<"NAI-PARAM-SPLIT-2.9\n"<<corpus_hash<<'\n'<<base_hash<<'\n'<<layers<<' '<<width<<' '<<heads<<' '<<context<<' '<<epochs<<' '<<lr<<' '<<accum<<' '<<memory<<' '<<clip<<' '<<precision<<' '<<(cosine_lr?"cosine":"constant")<<'\n'<<round<<' '<<i<<' '<<branches<<'\n';
            const fs::path marker=checkpoints[i].string()+".splitmeta";std::ifstream old_marker(marker);std::string old_text((std::istreambuf_iterator<char>(old_marker)),{});std::error_code sec;
            if(fs::exists(checkpoints[i],sec)&&!sec&&old_text==metadata.str()){std::cout<<"Skipping verified completed branch "<<i<<" in round "<<round<<" (resume).\n";continue;}
            std::vector<std::string>cmd{trainer,input,checkpoints[i].string(),layers,width,heads,context,epochs,lr,accum,memory,clip,precision};cmd.push_back(validation.empty()?"-":validation);cmd.push_back("--init-from");cmd.push_back(base_checkpoint.string());cmd.push_back("--shard-index");cmd.push_back(std::to_string(i));cmd.push_back("--shard-count");cmd.push_back(std::to_string(branches));
            if(cosine_lr)cmd.push_back("--cosine-lr");
            if(!run(cmd)){std::cerr<<"Parameter branch "<<i<<" in round "<<round<<" failed. Completed checkpoints are preserved in "<<round_dir<<".\n";return 1;}
            const fs::path marker_tmp=marker.string()+".tmp";{std::ofstream m(marker_tmp,std::ios::binary|std::ios::trunc);m<<metadata.str();m.flush();if(!m){std::cerr<<"Cannot save branch resume metadata.\n";return 1;}}fs::rename(marker_tmp,marker,sec);if(sec){fs::remove(marker_tmp);std::cerr<<"Cannot publish branch resume metadata: "<<sec.message()<<'\n';return 1;}
        }
        std::vector<std::string>merge_cmd{merger,"--sharded",output};for(const auto&p:checkpoints)merge_cmd.push_back(p.string());if(!run(merge_cmd)){std::cerr<<"Parameter branches completed, but tensor assembly failed in round "<<round<<". Branch checkpoints are preserved in "<<round_dir<<".\n";return 1;}
        if(!validation.empty()&&!run({evaluator,output,validation})){std::cerr<<"Merged checkpoint was created, but validation evaluation failed in round "<<round<<".\n";return 1;}
        base_checkpoint=output;
    }
    std::cout<<"\nNATIVEAI PARAMETER-SPLIT TRAINING COMPLETE\nBranches per round: "<<branches<<"\nMerge rounds: "<<rounds<<"\nMerged model: "<<output<<"\nBranch checkpoints: "<<branch_root<<"\nPrecision selected before training: "<<precision<<"\nEach branch trained the full corpus and updated only its assigned parameter tensors.\n";
    return 0;
}
