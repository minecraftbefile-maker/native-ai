#include "engine.hpp"
#include <iostream>
#include <string>
int main(int argc,char**argv){
 if(argc<3){std::cout<<"NativeAI Trainer 1.0\nUsage: nativeai-train <dataset.jsonl> <output.naimodel>\n";return 2;}
 nai::Engine model;std::size_t ok=0,bad=0;std::string error;
 if(!model.ingest_jsonl(argv[1],ok,bad,error)){std::cerr<<error<<"\n";return 1;}
 if(!model.size()){std::cerr<<"Training refused: dataset produced zero usable records.\n";return 1;}
 if(!model.save(argv[2],error)){std::cerr<<error<<"\n";return 1;}
 std::cout<<"TRAINING COMPLETE\nRecords learned: "<<model.size()<<"\nRejected lines: "<<bad<<"\nModel artifact: "<<argv[2]<<"\nFormat: NativeAI single-file retrieval model\n";
 std::cout<<"Tokenizer: byte-level BPE\nVocabulary size: "<<model.tokenizer_vocab_size()<<"\nMerge rules: "<<model.tokenizer_merge_count()<<"\n";
}
