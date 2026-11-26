#include "gpu_backend.hpp"
#include <cstdlib>
#include <sstream>

namespace nai::gpu {
#ifdef NATIVEAI_HAS_VULKAN
bool vulkan_available(std::string& info);
bool vulkan_gemm_f32(const float*, const float*, float*, std::size_t,
                     std::size_t, std::size_t, std::string&);
#endif

bool vulkan_compiled() {
#ifdef NATIVEAI_HAS_VULKAN
    return true;
#else
    return false;
#endif
}

std::string device_info() {
    std::ostringstream out;
    out << "NativeAI compute backends: CPU";
    std::string info;
#ifdef NATIVEAI_HAS_VULKAN
    if (vulkan_available(info)) out << "; Vulkan: " << info;
    else out << "; Vulkan compiled, unavailable: " << info;
#else
    out << "; Vulkan: not compiled";
#endif
    return out.str();
}

bool try_gemm_f32(const float* a, const float* b, float* c,
                  std::size_t m, std::size_t n, std::size_t k,
                  std::string& error) {
    const char* setting = std::getenv("NATIVEAI_DEVICE");
    const std::string wanted = setting ? setting : "auto";
#ifndef NATIVEAI_HAS_VULKAN
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
#endif
    if (wanted == "cpu") return false;
    if (wanted != "auto" && wanted != "vulkan") {
        error = "NATIVEAI_DEVICE must be auto, cpu, or vulkan.";
        return false;
    }
#ifdef NATIVEAI_HAS_VULKAN
    std::string detail;
    if (vulkan_available(detail) && vulkan_gemm_f32(a, b, c, m, n, k, error))
        return true;
    if (wanted == "vulkan") {
        if (error.empty()) error = detail.empty() ? "Vulkan GEMM is unavailable." : detail;
    }
#else
    if (wanted == "vulkan")
        error = "NativeAI was built without Vulkan. Configure with -DNATIVEAI_ENABLE_VULKAN=ON.";
#endif
    return false;
}
}
