
#include "engine.hpp"
#include <iostream>
#include <string>

#ifndef NATIVEAI_VERSION
#define NATIVEAI_VERSION "3.2.0"
#endif

static void help(){
    std::cout<<"NativeAI "<<NATIVEAI_VERSION<<" - C++20 native AI toolkit\n\n"
      <<"Usage:\n"
      <<"  nativeai ingest <data.jsonl> [database.naidb]\n"
      <<"  nativeai add <database.naidb> <more.jsonl>\n"
      <<"  nativeai ask <database.naidb> <question...>\n"
      <<"  nativeai search <database.naidb> <query...>\n"
      <<"  nativeai chat <database.naidb>\n"
      <<"  nativeai stats <database.naidb>\n\n"
      <<"JSONL fields: text, content, document, body, question+answer,\n"
      <<"prompt+completion, instruction+output, response, messages[].content.\n";
}
static bool load_db(nai::Engine& e,const char* path){
    std::string err;if(!e.load(path,err)){std::cerr<<err<<"\n";return false;}return true;
}
int main(int argc,char**argv){
    if(argc<2){help();return 0;}
    std::string cmd=argv[1],err;
    if(cmd=="--version"||cmd=="version"){std::cout<<"NativeAI "<<NATIVEAI_VERSION<<"\n";return 0;}
    nai::Engine engine;
    if(cmd=="ingest"){
        if(argc<3){help();return 2;}
        std::size_t ok=0,bad=0;
        if(!engine.ingest_jsonl(argv[2],ok,bad,err)){std::cerr<<err<<"\n";return 1;}
        std::string db=argc>=4?argv[3]:"knowledge.naidb";
        if(!engine.save(db,err)){std::cerr<<err<<"\n";return 1;}
        std::cout<<"Imported: "<<ok<<" | Rejected: "<<bad<<" | Total: "<<engine.size()<<"\nSaved: "<<db<<"\n";
        return 0;
    }
    if(cmd=="add"){
        if(argc<4){help();return 2;}
        if(!load_db(engine,argv[2]))return 1;
        std::size_t ok=0,bad=0;
        if(!engine.ingest_jsonl(argv[3],ok,bad,err)){std::cerr<<err<<"\n";return 1;}
        if(!engine.save(argv[2],err)){std::cerr<<err<<"\n";return 1;}
        std::cout<<"Added: "<<ok<<" | Rejected: "<<bad<<" | Total: "<<engine.size()<<"\n";
        return 0;
    }
    if(cmd=="ask"||cmd=="search"||cmd=="chat"||cmd=="stats"){
        if(argc<3){help();return 2;}
        if(!load_db(engine,argv[2]))return 1;
        if(cmd=="stats"){std::cout<<"Documents: "<<engine.size()<<"\n";return 0;}
        if(cmd=="ask"||cmd=="search"){
            if(argc<4){help();return 2;}
            std::string q;for(int i=3;i<argc;++i){if(!q.empty())q+=' ';q+=argv[i];}
            if(cmd=="ask")std::cout<<engine.answer(q)<<"\n";
            else {
                auto hits=engine.search(q,10);
                if(hits.empty()){std::cout<<"No matching records.\n";return 0;}
                for(const auto& h:hits){
                    const auto* d=engine.get_document(h.index);
                    std::cout<<"["<<(d?d->id:"?")<<"] score="<<h.score<<"\n"<<h.excerpt<<"\n\n";
                }
            }
            return 0;
        }
        std::cout<<"NativeAI chat. Type /exit to quit.\n";
        std::string q;
        while(std::cout<<"> "&&std::getline(std::cin,q)){
            if(q=="/exit")break;
            if(!q.empty())std::cout<<engine.answer(q)<<"\n";
        }
        return 0;
    }
    help();return 2;
}
