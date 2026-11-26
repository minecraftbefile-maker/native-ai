#include "gpt.hpp"
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: nativeai_gpt_init_fixture <output.naigpt> <layers> <width> <heads> <context> [grad_accum=4] [learning_rate=0.0003] [grad_clip=1.0]\n";
        return 2;
    }
    nai::gpt::Config config;
    config.layers = std::strtoull(argv[2], nullptr, 10);
    config.width = std::strtoull(argv[3], nullptr, 10);
    config.heads = std::strtoull(argv[4], nullptr, 10);
    config.context = std::strtoull(argv[5], nullptr, 10);
    if (argc > 6) config.grad_accum = std::strtoull(argv[6], nullptr, 10);
    if (argc > 7) config.learning_rate = std::strtof(argv[7], nullptr);
    if (argc > 8) config.grad_clip = std::strtof(argv[8], nullptr);

    nai::gpt::Model model;
    std::string error;
    if (!model.initialize(config, 0x4e414932ULL, error, true)) {
        std::cerr << error << '\n';
        return 1;
    }
    if (!model.save(argv[1], error)) {
        std::cerr << error << '\n';
        return 1;
    }
    std::cout << "Initial training checkpoint created; parameters=" << model.parameter_count() << '\n';
    return 0;
}
