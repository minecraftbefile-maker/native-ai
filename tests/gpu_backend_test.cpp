#include "gpu_backend.hpp"
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <string>

static void set_env(const char* key, const char* value) { setenv(key, value, 1); }

int main() {
    float a[4]{1, 2, 3, 4}, b[4]{5, 6, 7, 8}, c[4]{};
    std::string error;

    set_env("NATIVEAI_DEVICE", "cpu");
    if (nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error)) {
        std::cerr << "CPU policy unexpectedly dispatched to Vulkan.\n";
        return 1;
    }

    set_env("NATIVEAI_DEVICE", "invalid-device");
    error.clear();
    if (nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error) ||
        error.find("must be auto, cpu, or vulkan") == std::string::npos) {
        std::cerr << "Invalid backend policy was not rejected.\n";
        return 1;
    }

    set_env("NATIVEAI_DEVICE", "auto");
    error.clear();
    if (nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error)) {
        const float expected[4]{19, 22, 43, 50};
        for (int i = 0; i < 4; ++i) {
            if (std::abs(c[i] - expected[i]) > 1e-4f) {
                std::cerr << "Vulkan GEMM returned an incorrect value.\n";
                return 1;
            }
        }
    }

    set_env("NATIVEAI_DEVICE", "vulkan");
    error.clear();
    const bool available = nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error);
    if (!available && error.empty()) {
        std::cerr << "Unavailable Vulkan backend did not report a reason.\n";
        return 1;
    }
    if (available) {
        const float expected[4]{19, 22, 43, 50};
        for (int i = 0; i < 4; ++i) {
            if (std::abs(c[i] - expected[i]) > 1e-4f) {
                std::cerr << "Vulkan GEMM returned an incorrect value.\n";
                return 1;
            }
        }
    }

    set_env("NATIVEAI_DEVICE", "cuda");
    error.clear();
    if (nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error) ||
        error.find("must be auto, cpu, or vulkan") == std::string::npos) {
        std::cerr << "Removed CUDA backend was not rejected.\n";
        return 1;
    }
    set_env("NATIVEAI_DEVICE", "metal");
    error.clear();
    if (nai::gpu::try_gemm_f32(a, b, c, 2, 2, 2, error) ||
        error.find("must be auto, cpu, or vulkan") == std::string::npos) {
        std::cerr << "Removed Metal backend was not rejected.\n";
        return 1;
    }

    set_env("NATIVEAI_DEVICE", "auto");
    if (nai::gpu::device_info().find("CPU") == std::string::npos) {
        std::cerr << "CPU fallback missing from device report.\n";
        return 1;
    }
    std::cout << "Vulkan-only backend selection and CPU fallback tests passed.\n";
    return 0;
}
