#include "gpt.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <iterator>
#include <string>
#include <vector>

static std::vector<char> bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "nativeai-resume-test";
    std::filesystem::create_directories(dir);
    const auto corpus = dir / "corpus.txt";
    const auto state = dir / "resume.trainstate";
    const auto full = dir / "full.naigpt";
    const auto resumed = dir / "resumed.naigpt";
    {
        std::ofstream out(corpus, std::ios::binary | std::ios::trunc);
        out << "NativeAI trains a decoder transformer.\n"
               "A model predicts the next byte from previous bytes.\n";
    }
    nai::gpt::Config cfg;
    cfg.layers = 1; cfg.width = 16; cfg.heads = 4; cfg.context = 8;
    cfg.learning_rate = 0.0003f; cfg.grad_accum = 2;
    // Exercise serialization of the scheduler flag and deterministic resume.
    cfg.cosine_schedule = true;

    std::string error;
    nai::gpt::Stats stats;
    constexpr std::uint64_t fingerprint = 0x1234abcddcba4321ULL;
    nai::gpt::Model uninterrupted;
    if (!uninterrupted.initialize(cfg, 123456, error) ||
        !uninterrupted.train_text_file(corpus.string(), 2, stats, error) ||
        !uninterrupted.save(full.string(), error)) {
        std::cerr << "uninterrupted path failed: " << error << '\n'; return 1;
    }

    nai::gpt::Model first;
    if (!first.initialize(cfg, 123456, error) ||
        !first.train_text_file(corpus.string(), 1, stats, error, state.string(), 0, fingerprint)) {
        std::cerr << "first epoch failed: " << error << '\n'; return 2;
    }
    nai::gpt::Model resumed_model;
    std::size_t completed = 0;std::uint64_t loaded_fingerprint=0;
    if (!resumed_model.load_training_state(state.string(), completed, loaded_fingerprint, error) ||
        completed != 1 || loaded_fingerprint != fingerprint ||
        !resumed_model.train_text_file(corpus.string(), 2, stats, error, state.string(), completed, fingerprint) ||
        !resumed_model.save(resumed.string(), error)) {
        std::cerr << "resume path failed: " << error << '\n'; return 3;
    }
    if (bytes(full) != bytes(resumed)) {
        std::cerr << "resumed checkpoint differs from uninterrupted two-epoch training\n"; return 4;
    }
    // A truncated state must be rejected rather than partially accepted.
    const auto corrupt = dir / "corrupt.trainstate";
    { std::ofstream out(corrupt, std::ios::binary); out << "NAITR21"; }
    nai::gpt::Model rejected;
    if (rejected.load_training_state(corrupt.string(), completed, loaded_fingerprint, error)) {
        std::cerr << "truncated training state was accepted\n"; return 5;
    }
    // Resource preflight must reject impossible requests before attempting tensor allocation.
    nai::gpt::Config oversized;
    oversized.layers=128;oversized.width=16384;oversized.heads=256;
    oversized.context=32768;oversized.ff_width=131072;
    nai::gpt::Model guarded;
    if(guarded.initialize(oversized,7,error)){
        std::cerr << "oversized model allocation bypassed the RAM guard\n"; return 6;
    }
    nai::gpt::Config overflow;
    overflow.layers=std::numeric_limits<std::size_t>::max();
    overflow.width=std::numeric_limits<std::size_t>::max();
    if(nai::gpt::estimate_parameters(overflow)!=std::numeric_limits<std::size_t>::max()){
        std::cerr << "parameter estimator did not saturate on integer overflow\n"; return 7;
    }
    std::filesystem::remove_all(dir);
    std::cout << "resume equivalence and corrupt-state rejection: PASS\n";
    return 0;
}
