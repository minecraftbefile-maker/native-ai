#include "engine.hpp"
#include "json.hpp"
#include "text.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <unordered_set>

namespace nai {
static std::string field(const Json& j,const std::string& k){
    auto p=j.get(k); return p?p->as_string():std::string{};
}
struct Extracted { std::string question, answer; };
static Extracted extract_record(const Json& j){
    Extracted r;
    r.question=field(j,"question");
    if(r.question.empty())r.question=field(j,"prompt");
    if(r.question.empty())r.question=field(j,"instruction");
    const char* keys[]={"answer","completion","output","response","text","content","document","body"};
    for(const char* k:keys){
        std::string value=field(j,k);
        if(!value.empty()){
            if(!r.answer.empty())r.answer+='\n';
            r.answer+=value;
        }
    }
    // Conversation-style JSONL: keep only assistant/model responses as answer text.
    if(r.answer.empty()){
        const Json* msgs=j.get("messages");
        if(msgs&&msgs->type==Json::Type::Array){
            for(const auto& m:msgs->array){
                std::string role=field(m,"role");
                if(role=="assistant"||role=="bot"||role=="model"){
                    std::string c=field(m,"content");
                    if(!c.empty()){if(!r.answer.empty())r.answer+='\n';r.answer+=c;}
                }
            }
        }
    }
    // For raw text-only records, there is no separate prompt.
    return r;
}
void Engine::add_document(std::string id,std::string question,std::string text){
    if(text.empty())return;
    if(id.empty())id=std::to_string(documents_.size()+1);
    std::string searchable=question;
    if(!searchable.empty())searchable+=' ';
    searchable+=text;
    documents_.push_back({std::move(id),std::move(question),std::move(text),tokenize(searchable)});
}
bool Engine::ingest_jsonl(const std::string& path,std::size_t& accepted,std::size_t& rejected,std::string& error){
    std::ifstream in(path);
    if(!in){error="Cannot open JSONL file: "+path;return false;}
    accepted=rejected=0;std::string line;
    while(std::getline(in,line)){
        if(line.find_first_not_of(" \t\r")==std::string::npos)continue;
        Json j;std::string parse_error;
        if(!parse_json(line,j,parse_error)||j.type!=Json::Type::Object){++rejected;continue;}
        auto r=extract_record(j);
        if(r.answer.empty()){
            // A record containing only a text field is still valid. Empty objects are not.
            ++rejected;continue;
        }
        add_document(field(j,"id"),std::move(r.question),std::move(r.answer));
        ++accepted;
    }
    rebuild_index();return true;
}
const Document* Engine::get_document(std::size_t index) const {
    return index<documents_.size()?&documents_[index]:nullptr;
}
void Engine::rebuild_index(){
    document_frequency_.clear();
    std::vector<std::string> corpus; corpus.reserve(documents_.size()*2);
    for(const auto& d:documents_){ corpus.push_back(d.question); corpus.push_back(d.text);
        std::unordered_set<std::string> seen(d.terms.begin(),d.terms.end());
        for(const auto& t:seen)++document_frequency_[t];
    }
    tokenizer_.train(corpus, 4096, 2);
}
std::vector<SearchResult> Engine::search(const std::string& query,std::size_t limit) const{
    auto q=tokenize(query);
    if(documents_.empty()||limit==0)return {};
    if(q.empty()){
        std::vector<SearchResult> exact;
        const std::string nq=normalize_text(query);
        for(std::size_t i=0;i<documents_.size();++i)
            if(!documents_[i].question.empty()&&normalize_text(documents_[i].question)==nq)
                exact.push_back({i,100.0,documents_[i].text});
        if(exact.size()>limit)exact.resize(limit);
        return exact;
    }
    std::unordered_map<std::string,double> qtf;
    for(const auto&t:q)qtf[t]+=1.0;
    const double N=double(documents_.size());
    double avgdl=0;
    for(const auto& d:documents_)avgdl+=double(d.terms.size());
    avgdl=std::max(1.0,avgdl/N);
    const std::string nq=normalize_text(query);
    std::vector<SearchResult> results;
    for(std::size_t i=0;i<documents_.size();++i){
        const auto& d=documents_[i];
        std::unordered_map<std::string,int> tf;
        for(const auto&t:d.terms)++tf[t];
        double score=0;
        for(const auto& [term,count]:qtf){
            auto it=tf.find(term);if(it==tf.end())continue;
            const double df=double(document_frequency_.at(term));
            const double idf=std::log(1.0+(N-df+0.5)/(df+0.5));
            const double dl=double(d.terms.size()),freq=double(it->second);
            constexpr double k1=1.35,b=0.72;
            score+=idf*(freq*(k1+1.0))/(freq+k1*(1.0-b+b*dl/avgdl))*count;
        }
        const std::string nq_question=normalize_text(d.question);
        if(!nq.empty()&&!nq_question.empty()){
            if(nq==nq_question)score+=12.0;
            else if(nq_question.find(nq)!=std::string::npos||nq.find(nq_question)!=std::string::npos)score+=4.0;
        }
        // A direct phrase match in the answer is also useful, but weaker than a prompt match.
        if(!nq.empty()&&normalize_text(d.text).find(nq)!=std::string::npos)score+=2.0;
        if(q.size()>1){
            for(std::size_t k=1;k<q.size();++k)
                for(std::size_t z=1;z<d.terms.size();++z)
                    if(d.terms[z-1]==q[k-1]&&d.terms[z]==q[k])score+=0.15;
        }
        if(score>0){
            std::string excerpt=d.text;
            if(excerpt.size()>500)excerpt=excerpt.substr(0,497)+"...";
            results.push_back({i,score,std::move(excerpt)});
        }
    }
    std::sort(results.begin(),results.end(),[](const auto&a,const auto&b){return a.score>b.score;});
    if(results.size()>limit)results.resize(limit);
    return results;
}
std::string Engine::answer(const std::string& query,std::size_t limit) const{
    static const std::string unknown =
        "لا أملك معلومات كافية للإجابة عن هذا السؤال في قاعدة المعرفة الحالية.";
    auto hits=search(query,limit);
    if(hits.empty())return unknown;

    const std::string normalized_query=normalize_text(query);
    const auto* best=get_document(hits.front().index);
    if(!best)return unknown;

    // An exact question is the strongest possible retrieval signal. Preserve
    // the curated answer verbatim instead of sentence-splicing it.
    if(!best->question.empty()&&normalize_text(best->question)==normalized_query)
        return best->text;

    const auto query_terms=tokenize(query);
    if(query_terms.empty())return unknown;
    std::unordered_set<std::string> unique_query(query_terms.begin(),query_terms.end());
    std::unordered_set<std::string> question_terms;
    for(const auto& term:tokenize(best->question))question_terms.insert(term);
    std::unordered_set<std::string> document_terms(best->terms.begin(),best->terms.end());

    std::size_t matched=0,matched_in_question=0;
    for(const auto& term:unique_query){
        if(document_terms.count(term))++matched;
        if(question_terms.count(term))++matched_in_question;
    }

    // A single shared generic word is not evidence that a document answers
    // the question. For short queries, require the important term to occur in
    // the stored question, not merely somewhere in an unrelated answer.
    if(unique_query.size()==1){
        if(matched_in_question==0)return unknown;
    }else{
        const double coverage=double(matched)/double(unique_query.size());
        const std::size_t required=unique_query.size()==2 ? 1 : (unique_query.size()*2+2)/3;
        const double minimum_coverage=unique_query.size()==2 ? 0.50 : 0.66;
        if(matched<required || coverage<minimum_coverage || matched_in_question==0)
            return unknown;
    }

    // The retrieval score must also be meaningful; this rejects accidental
    // token overlap on broad or out-of-domain questions.
    if(hits.front().score<0.35)return unknown;

    // Return one coherent, curated answer. The former sentence-level
    // re-ranking could combine a weakly related sentence from another record
    // and produce a fluent-looking but factually irrelevant response.
    return best->text;
}

static void write_u64(std::ostream& o,std::uint64_t x){o.write(reinterpret_cast<const char*>(&x),sizeof(x));}
static bool read_u64(std::istream& i,std::uint64_t& x){return bool(i.read(reinterpret_cast<char*>(&x),sizeof(x)));}
static void write_string(std::ostream&o,const std::string&s){write_u64(o,s.size());o.write(s.data(),std::streamsize(s.size()));}
static bool read_string(std::istream&i,std::string&s){
    std::uint64_t n;if(!read_u64(i,n)||n>100000000)return false;
    s.resize(std::size_t(n));return bool(i.read(s.data(),std::streamsize(n)));
}
bool Engine::save(const std::string& path,std::string& error)const{
    std::ofstream o(path,std::ios::binary);
    if(!o){error="Cannot write database";return false;}
    o.write("NAIMOD2",7);write_u64(o,documents_.size());
    for(const auto& d:documents_){write_string(o,d.id);write_string(o,d.question);write_string(o,d.text);}
    if(!tokenizer_.save(o)){error="Failed while writing tokenizer vocabulary";return false;}
    if(!o){error="Failed while writing database";return false;}
    return true;
}
bool Engine::load(const std::string& path,std::string& error){
    std::ifstream i(path,std::ios::binary);
    if(!i){error="Cannot open database: "+path;return false;}
    char magic[7];
    if(!i.read(magic,7) || (std::string(magic,7)!="NAIMOD2" && std::string(magic,7)!="NAIMOD1" && std::string(magic,7)!="NAIDB03")){error="Invalid model format; rebuild from JSONL";return false;}
    const bool has_tokenizer=std::string(magic,7)=="NAIMOD2";
    std::uint64_t n;
    if(!read_u64(i,n)||n>10000000){error="Invalid document count";return false;}
    std::vector<Document> loaded;
    for(std::uint64_t x=0;x<n;++x){
        std::string id,q,t;
        if(!read_string(i,id)||!read_string(i,q)||!read_string(i,t)){error="Truncated database";return false;}
        std::string searchable=q;if(!searchable.empty())searchable+=' ';searchable+=t;
        loaded.push_back({std::move(id),std::move(q),std::move(t),tokenize(searchable)});
    }
    documents_=std::move(loaded);rebuild_index();
    if(has_tokenizer && !tokenizer_.load(i)){error="Invalid or truncated tokenizer section";return false;}
    return true;
}
}
