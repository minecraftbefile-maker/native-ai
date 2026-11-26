#pragma once
#include <cstddef>
#include <string>

namespace nai::cpu {
struct GemmStats {
    double milliseconds = 0.0;
    std::size_t threads = 1;
    std::size_t tile_m = 32;
    std::size_t tile_n = 64;
    std::size_t tile_k = 128;
    std::string backend = "native-simd";
};

// Row-major C[M,N] = A[M,K] * B[K,N]. C is overwritten.
// Inputs and output remain caller-owned; the native kernel allocates no matrix-sized scratch.
bool gemm_f32(const float* A, const float* B, float* C,
              std::size_t M, std::size_t N, std::size_t K,
              std::size_t threads, std::string& error,
              GemmStats* stats = nullptr);

// Row-major y[rows] = W[rows,cols] * x[cols].
// SIMD dot products; no temporary vector or matrix allocation.
bool gemv_f32(const float* W, const float* x, float* y,
              std::size_t rows, std::size_t cols, std::string& error);

bool gemm_f32_reference(const float* A, const float* B, float* C,
                        std::size_t M, std::size_t N, std::size_t K,
                        std::string& error);
}
