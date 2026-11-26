#pragma once
#include <cstddef>
#include <string>

namespace nai::gpu {
// Attempts Vulkan FP32 row-major GEMM. Returns false when Vulkan is not
// selected/available; callers then use the native CPU kernel.
bool try_gemm_f32(const float* a, const float* b, float* c,
                  std::size_t m, std::size_t n, std::size_t k,
                  std::string& error);
std::string device_info();
bool vulkan_compiled();
}
