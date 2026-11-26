#include "gpt.hpp"
#include "json.hpp"
#include "gpu_backend.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif
namespace {
void extract_text(const nai::Json& j,std::ostream& out){
    if(j.type==nai::Json::Type::String){out<<j.string<<'\n';return;}
    if(j.type==nai::Json::Type::Object){
        const nai::Json* question=j.get("question");const nai::Json* answer=j.get("answer");
        if(question&&answer&&question->type==nai::Json::Type::String&&answer->type==nai::Json::Type::String){out<<"Question: "<<question->string<<"\nAnswer: "<<answer->string<<'\n';return;}
        const nai::Json* messages=j.get("messages");
        if(messages&&messages->type==nai::Json::Type::Array){for(const auto&m:messages->array){if(m.type!=nai::Json::Type::Object)continue;auto*r=m.get("role");auto*c=m.get("content");if(!c)c=m.get("text");if(c&&c->type==nai::Json::Type::String){if(r&&r->type==nai::Json::Type::String)out<<r->string<<": ";out<<c->string<<'\n';}}return;}
        for(const auto&kv:j.object){if(kv.second.type==nai::Json::Type::String)out<<kv.first<<": "<<kv.second.string<<'\n';else extract_text(kv.second,out);}
    }else if(j.type==nai::Json::Type::Array){for(const auto&v:j.array)extract_text(v,out);}
}
bool make_jsonl_text(const std::string&input,const std::string&output,std::string&err){std::ifstream in(input);std::ofstream out(output,std::ios::binary|std::ios::trunc);if(!in||!out){err="Cannot open JSONL input or temporary text file.";return false;}std::string line;std::size_t n=0,bad=0;while(std::getline(in,line)){if(line.find_first_not_of(" \t\r") == std::string::npos)continue;nai::Json j;std::string e;if(!nai::parse_json(line,j,e)){++bad;continue;}extract_text(j,out);++n;}if(!n){err="JSONL contains no valid records.";return false;}if(bad)std::cerr<<"Warning: skipped "<<bad<<" invalid JSONL records.\n";return bool(out);}
std::uint64_t available_memory(){
#ifdef _WIN32
    MEMORYSTATUSEX state{}; state.dwLength=sizeof(state);
    if(GlobalMemoryStatusEx(&state)) return static_cast<std::uint64_t>(state.ullAvailPhys);
#else
    long pages=sysconf(_SC_AVPHYS_PAGES),size=sysconf(_SC_PAGESIZE);std::uint64_t host=0;
    if(pages>0&&size>0)host=std::uint64_t(pages)*std::uint64_t(size);
    auto read_number=[](const char*path)->std::uint64_t{std::ifstream f(path);std::string s;if(!(f>>s)||s=="max")return 0;try{std::size_t n=0;auto v=std::stoull(s,&n);return n==s.size()?v:0;}catch(...){return 0;}};
    auto limit=read_number("/sys/fs/cgroup/memory.max"),used=read_number("/sys/fs/cgroup/memory.current");
    if(limit&&used){auto remain=limit>used?limit-used:0;return host?std::min(host,remain):remain;}
    limit=read_number("/sys/fs/cgroup/memory/memory.limit_in_bytes");used=read_number("/sys/fs/cgroup/memory/memory.usage_in_bytes");
    if(limit&&used&&limit<(std::uint64_t(1)<<60)){auto remain=limit>used?limit-used:0;return host?std::min(host,remain):remain;}
    if(host)return host;
#endif
    return 0;
}
std::uint64_t fingerprint_file(const std::string& path){
    std::ifstream in(path,std::ios::binary);if(!in)return 0;
    std::uint64_t hash=1469598103934665603ULL;char buffer[65536];
    while(in){in.read(buffer,sizeof(buffer));const auto n=in.gcount();
        for(std::streamsize i=0;i<n;++i){hash^=static_cast<unsigned char>(buffer[i]);hash*=1099511628211ULL;}}
    return in.bad()?0:hash;
}
}
int main(int argc,char**argv){
    std::cout<<nai::gpu::device_info()<<"\n";
    if(argc<3||std::string(argv[1])=="--help"){
        std::cout<<"NativeAI 3.2 native decoder-Transformer trainer (C++20)\n"
                 <<"Usage: nativeai-gpt-train <text-or-jsonl> <output.naigpt> [layers=2] [width=128] [heads=4] [context=128] [epochs=1] [lr=0.001] [grad_accum=1] [memory_gib=0] [grad_clip=1.0] [precision=fp32|q4|q2|0|4|2] [validation-text-or-jsonl|-] [--init-from checkpoint.naigpt] [--shard-index N --shard-count N] [--cosine-lr]\n"
                 <<"Example: nativeai-gpt-train corpus.txt models/my-125m.naigpt 12 768 12 1024 1 0.0003 8 0 1.0\n"
                 <<"Q4/Q2 quantize stored weights per row; gradients stay FP32 and an FP16 error-feedback residual preserves small updates. Q2 is highly lossy.\n"
                 <<"Precision is selected before model initialization. --init-from warm-starts from existing FP32/Q4/Q2 weights with fresh optimizer statistics. Parameter shards update only their assigned tensors while backpropagating through frozen tensors.\n"
                 <<"Constant learning rate is the default; --cosine-lr enables deterministic per-epoch cosine decay.\n"
                 <<"Use --bpe-vocab N to train a native byte-level BPE tokenizer before Transformer initialization (N=256..65536).\n"
                 <<"JSONL records are streamed and string fields are extracted; plain text files are streamed directly.\n";return argc<3?2:0;
    }
    auto uarg=[&](int i,std::size_t d){if(argc<=i)return d;char*e=nullptr;auto x=std::strtoull(argv[i],&e,10);return e&&*e=='\0'?std::size_t(x):std::size_t(0);};
    auto farg=[&](int i,float d){if(argc<=i)return d;char*e=nullptr;float x=std::strtof(argv[i],&e);return e&&*e=='\0'?x:0.0f;};
    nai::gpt::Config c;c.layers=uarg(3,2);c.width=uarg(4,128);c.heads=uarg(5,4);c.context=uarg(6,128);std::size_t epochs=uarg(7,1);c.learning_rate=farg(8,0.001f);c.grad_accum=uarg(9,1);double budget=argc>10?std::atof(argv[10]):0.0;c.grad_clip=farg(11,1.0f);
    if(argc>12){const std::string precision=argv[12];if(precision=="fp32"||precision=="0")c.quant_bits=0;else if(precision=="q4"||precision=="4")c.quant_bits=4;else if(precision=="q2"||precision=="2")c.quant_bits=2;else c.quant_bits=99;}
    if(!epochs||!(c.learning_rate>0&&c.learning_rate<=0.01f)||!c.grad_accum||!std::isfinite(c.grad_clip)||c.grad_clip<0.0f||c.grad_clip>100.0f||(c.quant_bits!=0&&c.quant_bits!=2&&c.quant_bits!=4)){std::cerr<<"Invalid epochs, learning rate, accumulation, or quantization mode.\n";return 2;}
    nai::gpt::Model model;std::string error;std::size_t bpe_vocab=0;
    for(int i=14;i<argc;++i)if(std::string(argv[i])=="--bpe-vocab"&&i+1<argc){char*e=nullptr;auto n=std::strtoull(argv[i+1],&e,10);if(!e||*e||n<256||n>65536){std::cerr<<"--bpe-vocab must be between 256 and 65536.\n";return 2;}bpe_vocab=std::size_t(n);}
    std::string train_path=argv[1],temp;bool is_jsonl=train_path.size()>=6&&train_path.substr(train_path.size()-6)==".jsonl";
    if(is_jsonl){temp=(std::filesystem::temp_directory_path()/("nativeai-2-jsonl-stream-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".txt")).string();std::string e;if(!make_jsonl_text(train_path,temp,e)){std::cerr<<e<<'\n';std::filesystem::remove(temp);return 1;}train_path=temp;}
    if(bpe_vocab){if(!model.prepare_bpe_tokenizer(train_path,bpe_vocab,error)){std::cerr<<error<<'\n';if(!temp.empty())std::filesystem::remove(temp);return 1;}c.vocab_size=model.config().vocab_size;std::cout<<"Native BPE tokenizer trained: vocabulary="<<c.vocab_size<<" | merges="<<(c.vocab_size-256)<<"\n";}
    const auto params=nai::gpt::estimate_parameters(c);const auto packed=nai::gpt::estimate_quantized_weight_bytes(c,c.quant_bits);
    const std::uint64_t dataset_fingerprint=fingerprint_file(train_path);
    if(!dataset_fingerprint){std::cerr<<"Could not fingerprint the training corpus.\n";if(!temp.empty())std::filesystem::remove(temp);return 1;}
    std::string validation_path,validation_temp,init_from;
    if(argc>13&&std::string(argv[13])!="-"&&std::string(argv[13])!="--init-from"){validation_path=argv[13];if(validation_path.size()>=6&&validation_path.substr(validation_path.size()-6)==".jsonl"){
        validation_temp=(std::filesystem::temp_directory_path()/("nativeai-2-validation-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".txt")).string();
        std::string validation_error;if(!make_jsonl_text(validation_path,validation_temp,validation_error)){std::cerr<<validation_error<<'\n';if(!temp.empty())std::filesystem::remove(temp);return 1;}validation_path=validation_temp;
    }}
    for(int i=14;i<argc;++i){const std::string option=argv[i];if(option=="--init-from"&&i+1<argc)init_from=argv[++i];
        else if(option=="--shard-index"&&i+1<argc)c.shard_index=uarg(++i,0);
        else if(option=="--shard-count"&&i+1<argc)c.shard_count=uarg(++i,1);
        else if(option=="--cosine-lr")c.cosine_schedule=true;
        else if(option=="--bpe-vocab"&&i+1<argc)++i;
        else{std::cerr<<"Unknown or incomplete training option: "<<argv[i]<<'\n';if(!temp.empty())std::filesystem::remove(temp);if(!validation_temp.empty())std::filesystem::remove(validation_temp);return 2;}}
    if(c.shard_count<1||c.shard_count>64||c.shard_count>4+9*c.layers||c.shard_index>=c.shard_count){std::cerr<<"Invalid parameter shard index/count for this model.\n";return 2;}
    const auto estimate=nai::gpt::estimate_training_bytes(c,c.context,c.grad_accum,c.adafactor);
    std::cout<<"NativeAI 3.2 preflight: parameters="<<params<<" | stored_weights="<<(packed/1048576.0)<<" MiB ("<<(c.quant_bits?"Q"+std::to_string(c.quant_bits):"FP32")<<") | parameter_shard="<<(c.shard_index+1)<<"/"<<c.shard_count<<" | estimated_training_peak="<<(estimate/1073741824.0)<<" GiB (only this shard's gradients/optimizer state; full-model activations)\n";
    if(budget>0&&estimate>std::uint64_t(budget*1073741824.0)){std::cerr<<"Refusing allocation: estimated training memory exceeds requested budget.\n";return 3;}
    auto avail=available_memory();if(avail&&estimate>avail*85/100){std::cerr<<"Refusing allocation: estimated peak exceeds 85% of currently available RAM. Reduce layers/width/context or increase parameter shard count.\n";return 3;}
    std::size_t completed_epochs=0;std::uint64_t saved_fingerprint=0;
    const std::string state_path=std::string(argv[2])+".trainstate";
    if(std::filesystem::exists(state_path)){
        if(!model.load_training_state(state_path,completed_epochs,saved_fingerprint,error)){std::cerr<<"Cannot resume training: "<<error<<'\n';if(!temp.empty())std::filesystem::remove(temp);return 2;}
        if(saved_fingerprint!=dataset_fingerprint){std::cerr<<"The training dataset changed since the checkpoint. Refusing an unsafe resume.\n";if(!temp.empty())std::filesystem::remove(temp);return 2;}
        const auto& saved=model.config();
        if(saved.layers!=c.layers||saved.width!=c.width||saved.heads!=c.heads||saved.context!=c.context||saved.vocab_size!=c.vocab_size||
           saved.grad_accum!=c.grad_accum||saved.quant_bits!=c.quant_bits||saved.shard_index!=c.shard_index||saved.shard_count!=c.shard_count||saved.cosine_schedule!=c.cosine_schedule||std::abs(saved.learning_rate-c.learning_rate)>1.0e-12f||std::abs(saved.grad_clip-c.grad_clip)>1.0e-7f){
            std::cerr<<"Resume configuration differs from the saved training state. Use the original model dimensions, quantization, learning rate and accumulation settings.\n";
            if(!temp.empty())std::filesystem::remove(temp);
            return 2;
        }
        std::cout<<"Resuming from completed epoch "<<completed_epochs<<" / "<<epochs<<"\n";
    }else if(!init_from.empty()){
        if(!model.load_for_training(init_from,c,error)){std::cerr<<"Cannot initialize training from checkpoint: "<<error<<'\n';if(!temp.empty())std::filesystem::remove(temp);if(!validation_temp.empty())std::filesystem::remove(validation_temp);return 2;}
        std::cout<<"Initialized training from existing checkpoint: "<<init_from<<" (optimizer state reset; weights retained)\n";
    }else if(!model.initialize(c,0x4e414932ULL,error)){
        std::cerr<<error<<'\n';if(!temp.empty())std::filesystem::remove(temp);return 2;
    }
    if(completed_epochs>epochs){std::cerr<<"Requested total epochs are below the saved completed epoch count.\n";if(!temp.empty())std::filesystem::remove(temp);return 2;}
    double validation_initial=0.0;if(!validation_path.empty()&&!model.evaluate_text_file(validation_path,validation_initial,error)){std::cerr<<error<<'\n';if(!temp.empty())std::filesystem::remove(temp);if(!validation_temp.empty())std::filesystem::remove(validation_temp);return 1;}
    nai::gpt::Stats stats;bool ok=true;
    ok=model.train_text_file(train_path,epochs,stats,error,state_path,completed_epochs,dataset_fingerprint);
    if(!temp.empty())std::filesystem::remove(temp);
    if(!ok){std::cerr<<error<<'\n';return 1;}
    double validation_final=0.0;if(!validation_path.empty()&&!model.evaluate_text_file(validation_path,validation_final,error)){std::cerr<<error<<'\n';if(!validation_temp.empty())std::filesystem::remove(validation_temp);return 1;}
    if(!model.save(argv[2],error)){std::cerr<<error<<'\n';return 1;}
    if(!validation_temp.empty())std::filesystem::remove(validation_temp);
    std::filesystem::remove(state_path);
    std::cout<<"NATIVEAI 3.1 TRAINING COMPLETE\nArchitecture: decoder-only Transformer | multi-head causal attention | RMSNorm | SwiGLU | untied output projection\nOptimizer: Adafactor (factored row/column second moments) | learning-rate schedule: "<<(c.cosine_schedule?"per-epoch cosine":"constant")<<" | weight format selected before initialization: "<<(c.quant_bits?"Q"+std::to_string(c.quant_bits):"FP32")<<" | trainable tensor shard: "<<(c.shard_index+1)<<"/"<<c.shard_count<<" | gradients: FP32 | dataset tokenization: "<<(bpe_vocab?"native byte-level BPE":"raw byte IDs")<<"\nParameters: "<<stats.parameters<<" | tokens_this_run: "<<stats.tokens<<" | optimizer_steps_this_run: "<<stats.steps<<" | total_epochs: "<<epochs<<"\nInitial loss: "<<stats.initial_loss<<" | final loss: "<<stats.final_loss<<" | mean step loss: "<<stats.training_loss<<" | time: "<<stats.seconds<<" s | throughput: "<<(stats.seconds>0?stats.tokens/stats.seconds:0)<<(bpe_vocab?" tokens/s\n":" byte-tokens/s\n");
    if(!validation_path.empty())std::cout<<"Validation initial loss: "<<validation_initial<<" | validation final loss: "<<validation_final<<(bpe_vocab?" nats/token\n":" nats/byte-token\n");
    std::cout<<"Estimated training peak: "<<(stats.peak_estimate_bytes/1073741824.0)<<" GiB | checkpoint: "<<argv[2]<<'\n';
    return 0;
}
