#pragma once
#include <string>
#include <vector>
#include <unordered_map>

namespace nai {
std::string normalize_text(const std::string& input);
std::vector<std::string> tokenize(const std::string& input);
std::vector<std::string> split_sentences(const std::string& input);
}
