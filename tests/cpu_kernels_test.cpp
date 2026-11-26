#include "cpu_kernels.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(42); std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::array<std::array<std::size_t,3>,10> shapes{{
        {1,7,5},{17,33,9},{65,129,71},{128,96,160},{256,256,256},
        {512,512,512},{768,768,768},{1024,1024,1024},{7,17,13},{19,31,23}
    }};
    for (const auto& dims : shapes) {
        const auto M=dims[0], N=dims[1], K=dims[2];
        std::vector<float> A(M*K), B(K*N), ref(M*N), got(M*N);
        for (auto& x:A) x=dist(rng);
        for (auto& x:B) x=dist(rng);
        std::string error;
        if (!nai::cpu::gemm_f32_reference(A.data(),B.data(),ref.data(),M,N,K,error) ||
            !nai::cpu::gemm_f32(A.data(),B.data(),got.data(),M,N,K,3,error)) {
            std::cerr << error << '\n'; return 1;
        }
        for (std::size_t i=0;i<ref.size();++i)
            if (std::abs(ref[i]-got[i]) > 4e-4f * (1.0f + std::abs(ref[i]))) {
                std::cerr << "GEMM mismatch at " << i << '\n'; return 2;
            }
        if (!nai::cpu::gemm_f32(A.data(),B.data(),got.data(),M,N,K,3,error)) return 3;
        for (std::size_t i=0;i<ref.size();++i)
            if (std::abs(ref[i]-got[i]) > 4e-4f * (1.0f + std::abs(ref[i]))) return 4;
    }
    // GEMV correctness over aligned, unaligned, and tail dimensions.
    for (const auto dims : {std::array<std::size_t,2>{7,5}, {64,64}, {257,129}, {512,96}}) {
        const auto rows=dims[0], cols=dims[1];
        std::vector<float> W(rows*cols), x(cols), y(rows);
        for(auto&v:W)v=dist(rng);for(auto&v:x)v=dist(rng);
        std::string error;
        if(!nai::cpu::gemv_f32(W.data(),x.data(),y.data(),rows,cols,error)){std::cerr<<error<<'\n';return 5;}
        for(std::size_t r=0;r<rows;++r){float ref=0;for(std::size_t c=0;c<cols;++c)ref+=W[r*cols+c]*x[c];if(std::abs(ref-y[r])>2e-4f*(1.0f+std::abs(ref))){std::cerr<<"GEMV mismatch\n";return 6;}}
    }
    std::string error;
    if (nai::cpu::gemm_f32(nullptr,nullptr,nullptr,1,1,1,1,error)) return 7;
    if (nai::cpu::gemm_f32(nullptr,nullptr,nullptr,0,1,1,1,error)) return 8;
    if (nai::cpu::gemm_f32(nullptr,nullptr,nullptr,1,1,1,0,error)) return 9;
    if (nai::cpu::gemv_f32(nullptr,nullptr,nullptr,1,1,error)) return 10;
    std::cout << "cpu_kernels: PASS (10 GEMM shapes, 4 GEMV shapes, SIMD tails, 3-thread correctness, repeatability, invalid-input checks)\n";
}
