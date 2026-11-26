#include "neural.hpp"
#include "json.hpp"
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <cctype>
#include <limits>

namespace {
std::string trim(std::string s) {
    auto ws=[](unsigned char c){ return std::isspace(c)!=0; };
    while(!s.empty() && ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while(!s.empty() && ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}
void append_scalar(const nai::Json& value, std::string& out) {
    switch(value.type) {
        case nai::Json::Type::String: out += value.string; break;
        case nai::Json::Type::Number: out += value.as_string(); break;
        case nai::Json::Type::Bool: out += value.boolean ? "true" : "false"; break;
        case nai::Json::Type::Null: out += "null"; break;
        default: break;
    }
}
bool consumed_qa_key(const std::string& key) {
    static const char* names[]={"question","prompt","instruction","input","query","user","answer","completion","output","response","target","assistant","messages"};
    for (const char* name : names) if (key == name) return true;
    return false;
}
void flatten_json(const nai::Json& value, std::string& out, const std::string& path = {}, bool root = true) {
    switch(value.type) {
        case nai::Json::Type::Object:
            if (value.object.empty()) { out += "{}\n"; break; }
            for (const auto& [key, child] : value.object) {
                if (root && consumed_qa_key(key)) continue;
                std::string child_path = path.empty() ? key : path + "." + key;
                if (child.type == nai::Json::Type::Object || child.type == nai::Json::Type::Array) {
                    out += "\n" + child_path + ":\n"; flatten_json(child, out, child_path, false);
                } else { std::string scalar; append_scalar(child,scalar); out += child_path + ": " + scalar + "\n"; }
            }
            break;
        case nai::Json::Type::Array:
            if (value.array.empty()) { out += "[]\n"; break; }
            for (std::size_t i=0;i<value.array.size();++i) {
                const auto& child=value.array[i]; std::string p=path+"["+std::to_string(i)+"]";
                if(child.type==nai::Json::Type::Object||child.type==nai::Json::Type::Array){out+=p+":\n";flatten_json(child,out,p,false);}
                else {std::string scalar;append_scalar(child,scalar);out+=p+": "+scalar+"\n";}
            }
            break;
        case nai::Json::Type::String: case nai::Json::Type::Number: case nai::Json::Type::Bool: case nai::Json::Type::Null:
            append_scalar(value,out); out+='\n'; break;
    }
}
const nai::Json* first_present(const nai::Json& j, const char* const* names, std::size_t count) {
    for(std::size_t i=0;i<count;++i){const nai::Json* p=j.get(names[i]);if(p&&p->type!=nai::Json::Type::Null)return p;}return nullptr;
}
std::string scalar_text(const nai::Json* p) {
    if (!p) return {};
    if (p->type==nai::Json::Type::String || p->type==nai::Json::Type::Number || p->type==nai::Json::Type::Bool) return p->as_string();
    return {};
}
std::string make_record(const nai::Json& j, bool& supervised) {
    supervised=false; std::string record;
    // OpenAI/ShareGPT style: {"messages":[{"role":"user","content":"..."}, ...]}
    if(const nai::Json* messages=j.get("messages"); messages && messages->type==nai::Json::Type::Array) {
        for(const auto& message:messages->array) {
            if(message.type!=nai::Json::Type::Object) continue;
            std::string role=scalar_text(message.get("role"));
            std::string content=scalar_text(message.get("content"));
            if(content.empty()) content=scalar_text(message.get("text"));
            if(content.empty()) continue;
            if(role!="system"&&role!="user"&&role!="assistant") role="user";
            record += role=="assistant" ? "\n### Assistant\n" : role=="system" ? "\n### System\n" : "\n### User\n";
            record += content;
            if(role=="assistant") record += "\n<|end|>";
            supervised=true;
        }
        if(supervised) return record+"\n";
    }
    static const char* q_names[]={"question","prompt","instruction","query","user"};
    static const char* a_names[]={"answer","completion","output","response","target","assistant"};
    std::string question=scalar_text(first_present(j,q_names,sizeof(q_names)/sizeof(q_names[0])));
    std::string input=scalar_text(j.get("input"));
    std::string answer=scalar_text(first_present(j,a_names,sizeof(a_names)/sizeof(a_names[0])));
    if(!question.empty()&&!answer.empty()) {
        record="\n### User\n"+question;
        if(!input.empty()) record+="\n"+input;
        record+="\n### Assistant\n"+answer+"\n<|end|>\n";
        supervised=true;
        return record;
    }
    // Keep arbitrary valid JSONL support for records that are not instruction pairs.
    flatten_json(j,record);
    return record;
}
}

int main(int argc,char**argv) {
    if(argc<3) {
        std::cerr << "NativeAI 1.9 Experimental Neural Trainer\n"
                  << "Usage: nativeai-neural-train <dataset.jsonl> <output.nainet> [epochs=20] [learning-rate=0.003] [context=64] [hidden=32]\n"
                  << "Supports instruction/response pairs, messages arrays, and arbitrary JSONL fallback.\n";
        return 2;
    }
    std::ifstream in(argv[1],std::ios::binary); if(!in){std::cerr<<"Cannot open dataset: "<<argv[1]<<"\n";return 1;}
    std::string line,corpus;std::size_t rows=0,bad=0,blank=0,line_no=0,supervised_rows=0;
    std::vector<std::pair<std::string,std::string>> knowledge;
    while(std::getline(in,line)) {
        ++line_no;if(trim(line).empty()){++blank;continue;}
        nai::Json j;std::string err;
        if(!nai::parse_json(line,j,err)){++bad;std::cerr<<"Warning: rejected JSONL line "<<line_no<<": "<<err<<"\n";continue;}
        bool supervised=false;std::string record=make_record(j,supervised);
        if(trim(record).empty()){++bad;std::cerr<<"Warning: JSONL line "<<line_no<<" contains no trainable scalar data.\n";continue;}
        if(const nai::Json* messages=j.get("messages");messages&&messages->type==nai::Json::Type::Array){std::string pending;for(const auto&m:messages->array){if(m.type!=nai::Json::Type::Object)continue;std::string role=scalar_text(m.get("role")),content=scalar_text(m.get("content"));if(content.empty())content=scalar_text(m.get("text"));if(content.empty())continue;if(role=="user")pending=content;else if(role=="assistant"&&!pending.empty()){knowledge.emplace_back(pending,content);pending.clear();}}}
        else {static const char* qn[]={"question","prompt","instruction","query","user"};static const char* an[]={"answer","completion","output","response","target","assistant"};std::string q=scalar_text(first_present(j,qn,5)),a=scalar_text(first_present(j,an,6)),input=scalar_text(j.get("input"));if(!q.empty()&&!a.empty()){if(!input.empty())q+="\n"+input;knowledge.emplace_back(std::move(q),std::move(a));}}
        corpus+=record;corpus+='\n';++rows;if(supervised)++supervised_rows;
    }
    if(in.bad()){std::cerr<<"Error while reading dataset.\n";return 1;}
    if(!rows||corpus.size()<8){std::cerr<<"No usable training records (need at least 8 bytes of text).\n";return 1;}
    auto arg=[&](int i,double d){return argc>i?std::atof(argv[i]):d;};
    double epv=arg(3,20),lrv=arg(4,0.003),cv=arg(5,64),hv=arg(6,32);
    if(epv<1||epv>100||epv!=static_cast<std::size_t>(epv)||cv<1||cv>256||cv!=static_cast<std::size_t>(cv)||hv<8||hv>512||hv!=static_cast<std::size_t>(hv)||!(lrv>0&&lrv<=0.1)){
        std::cerr<<"Invalid configuration: epochs 1..100, learning-rate (0,0.1], context 1..256, hidden 8..512.\n";return 2;
    }
    std::size_t epochs=static_cast<std::size_t>(epv),context=static_cast<std::size_t>(cv),hidden=static_cast<std::size_t>(hv);
    nai::NeuralLM model;nai::TrainStats stats;std::string error;
    if(!model.train(corpus,epochs,lrv,context,hidden,stats,error)){std::cerr<<error<<"\n";return 1;}
    model.set_knowledge(std::move(knowledge));
    if(!model.save(argv[2],error)){std::cerr<<error<<"\n";return 1;}
    std::cout<<"NATIVEAI 1.9 EXPERIMENTAL NEURAL TRAINING COMPLETE\n"
             <<"Architecture: decoder-style single-head causal self-attention + residual FFN (C++20)\n"
             <<"Dataset mode: supervised instruction/response formatting + generic JSONL fallback\n"
             <<"Grounded QA examples: "<<supervised_rows<<" (answers preserved verbatim for reliable matching)\n"
             <<"Records: "<<rows<<" | supervised pairs: "<<supervised_rows<<" | rejected: "<<bad<<" | blank lines: "<<blank<<"\n"
             <<"Training bytes: "<<stats.bytes<<" | epochs: "<<stats.epochs<<" | SGD steps: "<<stats.steps<<"\n"
             <<"Context: "<<context<<" bytes | hidden: "<<hidden<<" | vocab: 256\n"
             <<"Initial loss: "<<stats.initial_loss<<" | final loss: "<<stats.final_loss<<" | full-training-corpus accuracy: "<<stats.accuracy<<"\n"
             <<"Model: "<<argv[2]<<"\n";
}
