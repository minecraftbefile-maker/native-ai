#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "tokenizer.hpp"

namespace nai::gpt {
struct Config {
    std::size_t layers=2, width=128, heads=4, context=128, ff_width=0, vocab_size=256;
    std::size_t grad_accum=1;
    // Parameter-sharded training: each branch updates only its assigned tensors.
    std::size_t shard_index=0, shard_count=1;
    // 0 = FP32 weights, 4 = packed signed 4-bit weights, 2 = packed ternary 2-bit weights.
    // Gradients and Adafactor statistics remain FP32 in this experimental implementation.
    unsigned quant_bits=0;
    float learning_rate=1.0e-3f, weight_decay=0.01f, grad_clip=1.0f;
    bool adafactor=true;
    bool activation_checkpointing=true;
    // Optional per-epoch cosine decay; constant LR remains the default because
    // it performed better on the current real-world validation benchmark.
    bool cosine_schedule=false;
};
struct Stats {
    std::uint64_t tokens=0, steps=0;
    double initial_loss=0.0, final_loss=0.0, training_loss=0.0, seconds=0.0;
    std::size_t parameters=0, model_bytes=0, peak_estimate_bytes=0;
};
class Model {
public:
    Model(); ~Model();
    Model(const Model&)=delete; Model& operator=(const Model&)=delete;
    bool prepare_bpe_tokenizer(const std::string& corpus_path, std::size_t max_vocab, std::string& error);
    bool initialize(const Config&, std::uint64_t seed, std::string& error, bool training_buffers=true);
    bool train_text_file(const std::string& path, std::size_t epochs, Stats&, std::string& error,
                         const std::string& state_path = {}, std::size_t resume_epoch = 0,
                         std::uint64_t dataset_fingerprint = 0);
    bool evaluate_text_file(const std::string& path, double& loss, std::string& error) const;
    bool save(const std::string& path, std::string& error) const;
    bool load(const std::string& path, std::string& error);
    bool load_for_training(const std::string& path, std::string& error);
    bool load_for_training(const std::string& path, const Config& training_config, std::string& error);
    static bool merge_checkpoints(const std::vector<std::string>& inputs, const std::string& output, std::string& error);
    static bool merge_sharded_checkpoints(const std::vector<std::string>& inputs, const std::string& output, std::string& error);
    bool save_training_state(const std::string& path, std::size_t completed_epochs,
                             std::uint64_t dataset_fingerprint, std::string& error) const;
    bool load_training_state(const std::string& path, std::size_t& completed_epochs,
                             std::uint64_t& dataset_fingerprint, std::string& error);
    std::string generate(const std::string& prompt, std::size_t max_tokens, float temperature=0.8f, std::uint64_t seed=0, std::size_t top_k=40, float top_p=0.9f, float repetition_penalty=1.15f) const;
    const Config& config() const { return cfg_; }
    std::size_t parameter_count() const;
private:
    struct Tensor;
    struct Block;
    Config cfg_{};
    std::size_t ff_=0;
    Tensor* embedding_=nullptr;
    Tensor* position_=nullptr;
    Tensor* final_norm_=nullptr;
    Tensor* lm_head_=nullptr;
    std::vector<Block>* blocks_=nullptr;
    bool ready_=false;
    bool training_buffers_=false;
    nai::Tokenizer tokenizer_;
    bool use_bpe_=false;
    void clear();
    bool train_sequence(const std::vector<std::uint32_t>& seq, double& loss, std::string& error);
    std::vector<float> forward_logits(const std::vector<std::uint32_t>& ids) const;
    bool load_checkpoint(const std::string& path, std::string& error, bool training_buffers, const Config* training_config=nullptr);
};
std::size_t estimate_parameters(const Config& c);
std::size_t estimate_training_bytes(const Config& c, std::size_t sequence_length, std::size_t accumulation, bool adafactor);
std::size_t estimate_quantized_weight_bytes(const Config& c, unsigned bits);
}
