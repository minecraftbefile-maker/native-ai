#include "gpt.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>

static std::uint64_t fingerprint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    std::uint64_t hash = 1469598103934665603ULL;
    char buffer[65536];
    while (in) {
        in.read(buffer, sizeof(buffer));
        for (std::streamsize i = 0; i < in.gcount(); ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ULL;
        }
    }
    return in.bad() ? 0 : hash;
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) return 2;
    const auto fp = fingerprint(argv[1]);
    if (!fp) return 3;
    nai::gpt::Config cfg;
    cfg.layers = 1; cfg.width = 16; cfg.heads = 4; cfg.context = 8;
    cfg.learning_rate = 0.0003f; cfg.grad_accum = 2;
    if(argc==5){cfg.shard_index=std::stoull(argv[3]);cfg.shard_count=std::stoull(argv[4]);}
    nai::gpt::Model model;
    nai::gpt::Stats stats;
    std::string error;
    if (!model.initialize(cfg, 123456, error) ||
        !model.train_text_file(argv[1], 1, stats, error, argv[2], 0, fp)) {
        std::cerr << error << '\n'; return 1;
    }
    return 0;
}
