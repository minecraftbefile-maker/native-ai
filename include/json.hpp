#pragma once
#include <map>
#include <string>
#include <vector>

namespace nai {
struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    const Json* get(const std::string& key) const;
    std::string as_string() const;
};
bool parse_json(const std::string& input, Json& out, std::string& error);
}
