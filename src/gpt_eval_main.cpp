#include "gpt.hpp"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <chrono>
namespace {
bool to_text(const std::string& input,const std::string& output,std::string& error){
    std::ifstream in(input);std::ofstream out(output,std::ios::binary|std::ios::trunc);if(!in||!out){error="Cannot open JSONL evaluation input or temporary output.";return false;}
    std::string line;std::size_t records=0,bad=0;
    while(std::getline(in,line)){if(line.find_first_not_of(" \t\r")==std::string::npos)continue;nai::Json j;std::string parse_error;if(!nai::parse_json(line,j,parse_error)){++bad;continue;}if(j.type!=nai::Json::Type::Object)continue;const auto*q=j.get("question");const auto*a=j.get("answer");if(q&&a&&q->type==nai::Json::Type::String&&a->type==nai::Json::Type::String){out<<"Question: "<<q->string<<"\nAnswer: "<<a->string<<'\n';++records;}}
    if(!records){error="JSONL evaluation file contains no valid question/answer records.";return false;}if(bad)std::cerr<<"Warning: skipped "<<bad<<" malformed JSONL records.\n";return bool(out);
}
}
int main(int argc,char**argv){
    if(argc<3||std::string(argv[1])=="--help"){std::cout<<"Usage: nativeai-gpt-eval <model.naigpt> <validation.txt-or-jsonl>\nReports byte-level cross-entropy in nats/byte-token. Keep validation data separate from training data.\n";return argc<3?2:0;}
    nai::gpt::Model model;std::string error;if(!model.load(argv[1],error)){std::cerr<<error<<'\n';return 1;}
    std::string path=argv[2],temporary;const auto ext=std::filesystem::path(path).extension().string();
    if(ext==".jsonl"){temporary=(std::filesystem::temp_directory_path()/("nativeai25-eval-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".txt")).string();if(!to_text(path,temporary,error)){std::cerr<<error<<'\n';return 1;}path=temporary;}
    double loss=0;const bool ok=model.evaluate_text_file(path,loss,error);if(!temporary.empty())std::filesystem::remove(temporary);if(!ok){std::cerr<<error<<'\n';return 1;}
    std::cout<<"Validation cross-entropy: "<<loss<<" nats/byte-token\n";return 0;
}
