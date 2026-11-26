#include "gpu_backend.hpp"
#include <cstdlib>
#include <string>
#include <iostream>

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "NativeAI Linux compute diagnostics\n"
                     "Set NATIVEAI_DEVICE=auto|cpu|vulkan to select compute.\n";
        return 0;
    }
    std::cout << nai::gpu::device_info() << '\n';
    const char* selected = std::getenv("NATIVEAI_DEVICE");
    std::cout << "Selected policy: " << (selected ? selected : "auto (Vulkan -> CPU)") << '\n';
    return 0;
}
