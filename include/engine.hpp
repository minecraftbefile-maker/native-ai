#pragma once
#include "tokenizer.hpp"
#include <string>
#include <vector>
#include <unordered_map>

namespace nai {
struct Document {
    std::string id;
    std::string question;
    std::string text;                 // answer/body only; never echoes the prompt
    std::vector<std::string> terms;   // question + answer terms for retrieval
};
struct SearchResult {
    std::size_t index = 0;
    double score = 0.0;
    std::string excerpt;
};
class Engine {
public:
    bool ingest_jsonl(const std::string& path, std::size_t& accepted,
                      std::size_t& rejected, std::string& error);
    std::vector<SearchResult> search(const std::string& query, std::size_t limit = 5) const;
    std::string answer(const std::string& query, std::size_t limit = 4) const;
    bool save(const std::string& path, std::string& error) const;
    bool load(const std::string& path, std::string& error);
    std::size_t token_count(const std::string& text) const { return tokenizer_.count(text); }
    std::vector<std::uint32_t> encode_tokens(const std::string& text) const { return tokenizer_.encode(text); }
    std::string decode_tokens(const std::vector<std::uint32_t>& ids) const { return tokenizer_.decode(ids); }
    std::string truncate_tokens(const std::string& text, std::size_t limit) const { auto ids=tokenizer_.encode(text); if(ids.size()>limit) ids.resize(limit); return tokenizer_.decode(ids); }
    std::size_t tokenizer_vocab_size() const { return tokenizer_.vocab_size(); }
    std::size_t tokenizer_merge_count() const { return tokenizer_.merge_count(); }
    std::size_t size() const { return documents_.size(); }
    const Document* get_document(std::size_t index) const;
private:
    std::vector<Document> documents_;
    std::unordered_map<std::string, std::size_t> document_frequency_;
    Tokenizer tokenizer_;
    void rebuild_index();
    void add_document(std::string id, std::string question, std::string text);
};
}
