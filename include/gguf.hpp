#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace nai {
struct GGUFValue { std::string text; std::uint32_t type=0; };
struct GGUFTensor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t type=0;
    std::uint64_t relative_offset=0;
    std::uint64_t absolute_offset=0;
    std::uint64_t byte_size=0;
    std::uint64_t elements=0;
};
struct GGUFStats {
    std::uint32_t version=0;
    std::uint64_t file_bytes=0;
    std::uint64_t tensor_count=0;
    std::uint64_t metadata_count=0;
    std::uint64_t data_offset=0;
    std::uint64_t tensor_bytes=0;
    std::uint64_t parameter_count=0;
    std::uint32_t alignment=32;
    std::string architecture="unknown";
    std::string name;
    std::string file_type;
    std::uint32_t split_no=0, split_count=1;
};
class GGUFFile {
public:
    GGUFFile()=default; ~GGUFFile();
    GGUFFile(const GGUFFile&)=delete; GGUFFile& operator=(const GGUFFile&)=delete;
    GGUFFile(GGUFFile&&) noexcept; GGUFFile& operator=(GGUFFile&&) noexcept;
    bool open(const std::string& path,std::string& error);
    void close();
    const GGUFStats& stats() const{return stats_;}
    const std::vector<GGUFTensor>& tensors() const{return tensors_;}
    const std::unordered_map<std::string,GGUFValue>& metadata() const{return metadata_;}
    const GGUFTensor* find_tensor(const std::string& name) const;
    bool read_tensor_f32(const std::string& name,std::uint64_t first,std::size_t count,std::vector<float>& out,std::string& error) const;
    bool dot_tensor_row(const std::string& name,std::uint64_t row,const std::vector<float>& input,float& result,std::string& error) const;
    bool tensor_type_name(std::uint32_t type,std::string& name) const;
    bool is_open() const{return base_!=nullptr;}
private:
    void* base_=nullptr; std::size_t mapped_size_=0; void* file_handle_=nullptr;
    GGUFStats stats_{}; std::vector<GGUFTensor> tensors_;
    std::unordered_map<std::string,GGUFValue> metadata_;
};
}
