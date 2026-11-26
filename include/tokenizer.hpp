#pragma once
#include <cstddef>
#include <iosfwd>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nai {
// Byte-level BPE tokenizer: all 256 byte values are valid fallback tokens.
// Training and inference are implemented in native C++ with no runtime dependencies.
class Tokenizer {
public:
    void train(const std::vector<std::string>& corpus, std::size_t max_vocab = 2048,
               std::size_t min_pair_frequency = 2);
    std::vector<std::uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::uint32_t>& ids) const;
    std::size_t count(const std::string& text) const;
    std::size_t vocab_size() const { return vocabulary_.size(); }
    std::size_t merge_count() const { return merges_.size(); }
    bool save(std::ostream& out) const;
    bool load(std::istream& in);
private:
    struct Merge { std::uint32_t left, right, result; };
    std::vector<std::string> vocabulary_;
    std::vector<Merge> merges_;
};
}
