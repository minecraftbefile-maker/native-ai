#include "gpt.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3 || std::string(argv[1]) == "--help") {
        std::cout << "NativeAI GPT model initializer\n"
                  << "Usage: nativeai-gpt-init <output.naigpt> <layers> <width> <heads> <context> [seed=20261126] [precision=fp32|q4|q2|0|4|2]\n"
                  << "Creates a real, allocated and serialized model checkpoint. It is randomly initialized, NOT trained.\n";
        return argc < 3 ? 2 : 0;
    }
    auto number = [&](int i, std::size_t fallback) -> std::size_t {
        if (argc <= i) return fallback;
        char* end = nullptr;
        const auto v = std::strtoull(argv[i], &end, 10);
        return end && *end == '\0' ? static_cast<std::size_t>(v) : 0;
    };
    nai::gpt::Config c;
    c.layers = number(2, 15);
    c.width = number(3, 2048);
    c.heads = number(4, 16);
    c.context = number(5, 128);
    const auto seed = number(6, 20261126);
    if(argc>7){const std::string p=argv[7];if(p=="fp32"||p=="0")c.quant_bits=0;else if(p=="q4"||p=="4")c.quant_bits=4;else if(p=="q2"||p=="2")c.quant_bits=2;else c.quant_bits=99;}else c.quant_bits=4;
    if (c.quant_bits != 0 && c.quant_bits != 4 && c.quant_bits != 2) {
        std::cerr << "Initializer supports FP32, Q4 or Q2.\n";
        return 2;
    }
    nai::gpt::Model model;
    std::string error;
    std::cout << "Allocating " << nai::gpt::estimate_parameters(c)
              << " parameters in " << (c.quant_bits?"Q"+std::to_string(c.quant_bits):"FP32") << " inference format...\n";
    if (!model.initialize(c, seed, error, false)) {
        std::cerr << "Initialization failed: " << error << '\n';
        return 3;
    }
    if (!model.save(argv[1], error)) {
        std::cerr << "Checkpoint save failed: " << error << '\n';
        return 4;
    }
    std::cout << "Checkpoint created: " << argv[1] << "\n"
              << "Parameters: " << model.parameter_count() << "\n"
              << "Stored weight bytes (estimated): "
              << nai::gpt::estimate_quantized_weight_bytes(c, c.quant_bits) << "\n"
              << "Status: UNTRAINED RANDOM INITIALIZATION; no corpus learning has occurred.\n";
    return 0;
}
