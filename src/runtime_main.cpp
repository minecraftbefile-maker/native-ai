#include "engine.hpp"
#include <iostream>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
int run_server(const nai::Engine&,int,unsigned long long,unsigned long long);
static void help(){std::cout<<"NativeAI Runtime 1.3\nUsage:\n  nativeai-run <model.naimodel> ask <question...> [--max-memory-mb N]\n  nativeai-run <model.naimodel> tokenize <text...>\n  nativeai-run <model.naimodel> chat [--max-memory-mb N]\n  nativeai-run <model.naimodel> serve [--host 127.0.0.1] [--port 8080] [--threads N] [--max-concurrent-requests N] [--max-memory-mb N]\n\n--max-concurrent-requests N: persistent C++ worker threads; up to N requests run concurrently (1..256).\n--threads N: alias for the concurrent request limit. Default: 10.\nIdle workers receive requests directly; if all workers are busy, HTTP 503 is returned immediately. No application request queue is used.\n";}
int main(int argc,char**argv){if(argc<3){help();return 2;}int threads=10,port=8080;unsigned long long memory=1024;std::string cmd=argv[2],host="127.0.0.1",question;
 for(int i=3;i<argc;++i){std::string a=argv[i];if((a=="--threads"||a=="--max-concurrent-requests")&&i+1<argc)threads=std::max(1,std::atoi(argv[++i]));else if(a=="--max-memory-mb"&&i+1<argc)memory=std::strtoull(argv[++i],nullptr,10);else if(a=="--port"&&i+1<argc)port=std::atoi(argv[++i]);else if(a=="--host"&&i+1<argc)host=argv[++i];else {if(!question.empty())question+=' ';question+=a;}}
 if(memory==0){std::cerr<<"--max-memory-mb must be greater than zero\n";return 2;}
 std::error_code ec;auto bytes=std::filesystem::file_size(argv[1],ec);if(!ec&&bytes>memory*1024ULL*1024ULL){std::cerr<<"Model rejected: file size "<<bytes<<" bytes exceeds --max-memory-mb limit ("<<memory<<" MiB).\n";return 1;}
 nai::Engine e;std::string err;if(!e.load(argv[1],err)){std::cerr<<err<<"\n";return 1;}
 if(cmd=="ask"){if(question.empty()){help();return 2;}std::cout<<e.answer(question)<<"\n";return 0;}
 if(cmd=="tokenize"){if(question.empty()){help();return 2;}auto ids=e.encode_tokens(question);std::cout<<"Tokenizer: byte-level BPE\nVocabulary: "<<e.tokenizer_vocab_size()<<" | Merges: "<<e.tokenizer_merge_count()<<"\nToken count: "<<ids.size()<<"\nIDs:";for(auto id:ids)std::cout<<' '<<id;std::cout<<"\nDecoded: "<<e.decode_tokens(ids)<<"\n";return 0;}
 if(cmd=="chat"){std::cout<<"NativeAI Runtime. Type /exit to quit.\n";std::string q;while(std::cout<<"> "&&std::getline(std::cin,q)){if(q=="/exit")break;if(!q.empty())std::cout<<e.answer(q)<<"\n[token usage: "<<e.token_count(q)<<" prompt tokens]\n";}return 0;}
 if(cmd=="serve"){if(host!="127.0.0.1"){std::cerr<<"This build binds IPv4 loopback only; use 127.0.0.1.\n";return 2;}if(threads>256){std::cerr<<"Concurrency limit cannot exceed 256.\n";return 2;}std::cout<<"Model loaded once: "<<e.size()<<" records | tokenizer=byte-BPE vocab="<<e.tokenizer_vocab_size()<<" | max_concurrent_requests="<<threads<<" | model_file_limit="<<memory<<" MiB\n";return run_server(e,port,memory,static_cast<unsigned long long>(threads));}
 help();return 2;}
