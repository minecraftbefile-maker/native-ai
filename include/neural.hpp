#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nai {
struct TrainStats { std::size_t bytes=0, steps=0, epochs=0; double initial_loss=0, final_loss=0; double accuracy=0; };
class NeuralLM {
public:
    NeuralLM(); ~NeuralLM();
    NeuralLM(const NeuralLM&)=delete; NeuralLM& operator=(const NeuralLM&)=delete;
    NeuralLM(NeuralLM&&)=delete; NeuralLM& operator=(NeuralLM&&)=delete;
    bool train(const std::string&,std::size_t,double,std::size_t,std::size_t,TrainStats&,std::string&);
    void set_knowledge(std::vector<std::pair<std::string,std::string>> examples);
    bool save(const std::string&,std::string&) const;
    bool load(const std::string&,std::string&);
    std::string generate(const std::string&,std::size_t=160,double=0.8,std::size_t=32,std::uint64_t=0) const;
    std::size_t context_size()const{return context_;} std::size_t hidden_size()const{return hidden_;}
    bool ready()const{return ready_;} bool demand_paged()const{return mapped_base_!=nullptr;}
    std::size_t mapped_bytes()const{return mapped_size_;}
    std::size_t weight_heap_bytes()const;
private:
    std::size_t context_=32,embedding_=32,hidden_=64,vocab_=256;
    // Token/position embeddings, single-head causal self-attention, FFN, output projection.
    std::vector<float> tensors_[12];
    std::vector<std::pair<std::string,std::string>> knowledge_;
    const float* mapped_[12]{};
    void* mapped_base_=nullptr; std::size_t mapped_size_=0;
    void* platform_file_=nullptr; void* platform_mapping_=nullptr; bool ready_=false;
    const float* data(std::size_t i)const{return mapped_[i]?mapped_[i]:tensors_[i].data();}
    void release_mapping();
    void forward(const std::vector<unsigned char>&,std::vector<float>&,std::vector<float>* cache=nullptr)const;
    std::string retrieve_answer(const std::string&) const;
};
}
