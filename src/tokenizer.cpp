#include "tokenizer.hpp"
#include <algorithm>
#include <istream>
#include <ostream>
#include <limits>
#include <unordered_map>

namespace nai {
namespace {
static void put_u32(std::ostream& o, std::uint32_t v) { o.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static bool get_u32(std::istream& i, std::uint32_t& v) { return bool(i.read(reinterpret_cast<char*>(&v), sizeof(v))); }
static std::uint64_t pair_key(std::uint32_t a, std::uint32_t b) { return (std::uint64_t(a) << 32) | b; }
}
void Tokenizer::train(const std::vector<std::string>& corpus, std::size_t max_vocab, std::size_t min_pair_frequency) {
    vocabulary_.clear(); merges_.clear();
    vocabulary_.reserve(std::max<std::size_t>(256, max_vocab));
    for (unsigned i=0;i<256;++i) vocabulary_.emplace_back(1, static_cast<char>(i));
    std::vector<std::vector<std::uint32_t>> sequences;
    std::size_t total=0;
    for (const auto& s:corpus) {
        std::vector<std::uint32_t> seq; seq.reserve(s.size());
        for (unsigned char c:s) seq.push_back(c);
        total+=seq.size(); if(!seq.empty()) sequences.push_back(std::move(seq));
    }
    // Bound training cost on huge corpora while preserving deterministic order.
    constexpr std::size_t max_training_bytes = 256'000;
    if(total>max_training_bytes) {
        std::size_t seen=0; std::vector<std::vector<std::uint32_t>> bounded;
        for(auto& seq:sequences) { if(seen>=max_training_bytes) break; if(seen+seq.size()>max_training_bytes) seq.resize(max_training_bytes-seen); seen+=seq.size(); bounded.push_back(std::move(seq)); }
        sequences=std::move(bounded);
    }
    max_vocab=std::max<std::size_t>(256,max_vocab);
    while(vocabulary_.size()<max_vocab) {
        std::unordered_map<std::uint64_t,std::size_t> counts;
        for(const auto& seq:sequences) for(std::size_t i=1;i<seq.size();++i) ++counts[pair_key(seq[i-1],seq[i])];
        std::uint64_t best=0; std::size_t best_count=0;
        for(const auto& kv:counts) if(kv.second>best_count || (kv.second==best_count && kv.first<best)) { best=kv.first; best_count=kv.second; }
        if(best_count<min_pair_frequency || best_count==0) break;
        const auto left=std::uint32_t(best>>32), right=std::uint32_t(best);
        const auto result=std::uint32_t(vocabulary_.size());
        vocabulary_.push_back(vocabulary_[left]+vocabulary_[right]);
        merges_.push_back({left,right,result});
        for(auto& seq:sequences) {
            std::size_t w=0;
            for(std::size_t r=0;r<seq.size();) {
                if(r+1<seq.size()&&seq[r]==left&&seq[r+1]==right) { seq[w++]=result; r+=2; }
                else seq[w++]=seq[r++];
            }
            seq.resize(w);
        }
    }
}
std::vector<std::uint32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::uint32_t> ids; ids.reserve(text.size());
    for(unsigned char c:text) ids.push_back(c);
    for(const auto& m:merges_) {
        std::size_t w=0;
        for(std::size_t r=0;r<ids.size();) {
            if(r+1<ids.size()&&ids[r]==m.left&&ids[r+1]==m.right) { ids[w++]=m.result; r+=2; }
            else ids[w++]=ids[r++];
        }
        ids.resize(w);
    }
    return ids;
}
std::string Tokenizer::decode(const std::vector<std::uint32_t>& ids) const {
    std::string out;
    for(auto id:ids) if(id<vocabulary_.size()) out+=vocabulary_[id];
    return out;
}
std::size_t Tokenizer::count(const std::string& text) const { return encode(text).size(); }
bool Tokenizer::save(std::ostream& out) const {
    put_u32(out,static_cast<std::uint32_t>(vocabulary_.size()));
    put_u32(out,static_cast<std::uint32_t>(merges_.size()));
    for(const auto& token:vocabulary_) { if(token.size()>std::numeric_limits<std::uint32_t>::max()) return false; put_u32(out,static_cast<std::uint32_t>(token.size())); out.write(token.data(),static_cast<std::streamsize>(token.size())); }
    for(const auto& m:merges_) { put_u32(out,m.left); put_u32(out,m.right); put_u32(out,m.result); }
    return bool(out);
}
bool Tokenizer::load(std::istream& in) {
    std::uint32_t vc=0,mc=0;
    if(!get_u32(in,vc)||!get_u32(in,mc)||vc<256||vc>1'000'000||mc>vc-256) return false;
    std::vector<std::string> vocab; vocab.reserve(vc);
    for(std::uint32_t n=0;n<vc;++n) { std::uint32_t len=0; if(!get_u32(in,len)||len>16*1024*1024) return false; std::string s(len,'\0'); if(!in.read(s.data(),len)) return false; vocab.push_back(std::move(s)); }
    for(unsigned i=0;i<256;++i) if(vocab[i].size()!=1||static_cast<unsigned char>(vocab[i][0])!=i) return false;
    std::vector<Merge> merges; merges.reserve(mc);
    for(std::uint32_t n=0;n<mc;++n) { Merge m{}; if(!get_u32(in,m.left)||!get_u32(in,m.right)||!get_u32(in,m.result)||m.left>=m.result||m.right>=m.result||m.result>=vc) return false; merges.push_back(m); }
    vocabulary_=std::move(vocab); merges_=std::move(merges); return true;
}
}
