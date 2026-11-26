#include "cpu_kernels.hpp"
#ifdef NATIVEAI_USE_ONEDNN
#include <oneapi/dnnl/dnnl.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#ifdef NATIVEAI_USE_OPENMP
#include <omp.h>
#endif
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace nai::cpu {
namespace {
bool valid(const float* A, const float* B, float* C,
           std::size_t M, std::size_t N, std::size_t K, std::string& error) {
    if (!A || !B || !C) { error = "GEMM received a null buffer."; return false; }
    if (!M || !N || !K) { error = "GEMM dimensions must be non-zero."; return false; }
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (M > max / K || K > max / N || M > max / N || M * N > max / sizeof(float) ||
        M * K > max / sizeof(float) || K * N > max / sizeof(float)) {
        error = "GEMM dimensions overflow addressable size."; return false;
    }
    return true;
}
using Kernel = void(*)(const float*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t,std::size_t);

void scalar_rows(const float* A,const float* B,float* C,std::size_t,std::size_t N,std::size_t K,std::size_t begin,std::size_t end){
    for(std::size_t i=begin;i<end;++i){
        float* crow=C+i*N; std::fill(crow,crow+N,0.0f); const float* arow=A+i*K;
        for(std::size_t k=0;k<K;++k){const float a=arow[k];const float* brow=B+k*N;for(std::size_t j=0;j<N;++j)crow[j]+=a*brow[j];}
    }
}
void scalar_tail_columns(const float* A,const float* B,float* C,std::size_t N,std::size_t K,
                         std::size_t begin,std::size_t end,std::size_t col_begin){
    for(std::size_t i=begin;i<end;++i) for(std::size_t j=col_begin;j<N;++j){
        float sum=0.0f; for(std::size_t k=0;k<K;++k) sum+=A[i*K+k]*B[k*N+j]; C[i*N+j]=sum;
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// 6x32 AVX-512 micro-kernel: 12 independent accumulators hide FMA latency
// while reusing each B cache line across six output rows.
__attribute__((target("avx512f,fma")))
void avx512_rows(const float* A,const float* B,float* C,std::size_t,std::size_t N,std::size_t K,std::size_t begin,std::size_t end){
    constexpr std::size_t RM=6, CN=32, W=16;
    std::size_t i=begin;
    for(;i+RM<=end;i+=RM){
        std::size_t j=0;
        for(;j+CN<=N;j+=CN){
            __m512 c00=_mm512_setzero_ps(),c01=_mm512_setzero_ps();
            __m512 c10=_mm512_setzero_ps(),c11=_mm512_setzero_ps();
            __m512 c20=_mm512_setzero_ps(),c21=_mm512_setzero_ps();
            __m512 c30=_mm512_setzero_ps(),c31=_mm512_setzero_ps();
            __m512 c40=_mm512_setzero_ps(),c41=_mm512_setzero_ps();
            __m512 c50=_mm512_setzero_ps(),c51=_mm512_setzero_ps();
            for(std::size_t k=0;k<K;++k){
                const __m512 b0=_mm512_loadu_ps(B+k*N+j), b1=_mm512_loadu_ps(B+k*N+j+W);
                c00=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+0)*K+k]),b0,c00); c01=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+0)*K+k]),b1,c01);
                c10=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+1)*K+k]),b0,c10); c11=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+1)*K+k]),b1,c11);
                c20=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+2)*K+k]),b0,c20); c21=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+2)*K+k]),b1,c21);
                c30=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+3)*K+k]),b0,c30); c31=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+3)*K+k]),b1,c31);
                c40=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+4)*K+k]),b0,c40); c41=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+4)*K+k]),b1,c41);
                c50=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+5)*K+k]),b0,c50); c51=_mm512_fmadd_ps(_mm512_set1_ps(A[(i+5)*K+k]),b1,c51);
            }
            _mm512_storeu_ps(C+(i+0)*N+j,c00);_mm512_storeu_ps(C+(i+0)*N+j+W,c01);
            _mm512_storeu_ps(C+(i+1)*N+j,c10);_mm512_storeu_ps(C+(i+1)*N+j+W,c11);
            _mm512_storeu_ps(C+(i+2)*N+j,c20);_mm512_storeu_ps(C+(i+2)*N+j+W,c21);
            _mm512_storeu_ps(C+(i+3)*N+j,c30);_mm512_storeu_ps(C+(i+3)*N+j+W,c31);
            _mm512_storeu_ps(C+(i+4)*N+j,c40);_mm512_storeu_ps(C+(i+4)*N+j+W,c41);
            _mm512_storeu_ps(C+(i+5)*N+j,c50);_mm512_storeu_ps(C+(i+5)*N+j+W,c51);
        }
        if(j<N) scalar_tail_columns(A,B,C,N,K,i,i+RM,j);
    }
    if(i<end) scalar_rows(A,B,C,0,N,K,i,end);
}

// 6x16 AVX2 micro-kernel for mainstream x86-64 CPUs.
__attribute__((target("avx2,fma")))
void avx2_rows(const float* A,const float* B,float* C,std::size_t,std::size_t N,std::size_t K,std::size_t begin,std::size_t end){
    constexpr std::size_t RM=6, CN=16, W=8;
    std::size_t i=begin;
    for(;i+RM<=end;i+=RM){
        std::size_t j=0;
        for(;j+CN<=N;j+=CN){
            __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps();
            __m256 c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps();
            __m256 c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
            __m256 c40=_mm256_setzero_ps(),c41=_mm256_setzero_ps();
            __m256 c50=_mm256_setzero_ps(),c51=_mm256_setzero_ps();
            for(std::size_t k=0;k<K;++k){
                const __m256 b0=_mm256_loadu_ps(B+k*N+j),b1=_mm256_loadu_ps(B+k*N+j+W);
                c00=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+0)*K+k]),b0,c00);c01=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+0)*K+k]),b1,c01);
                c10=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+1)*K+k]),b0,c10);c11=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+1)*K+k]),b1,c11);
                c20=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+2)*K+k]),b0,c20);c21=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+2)*K+k]),b1,c21);
                c30=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+3)*K+k]),b0,c30);c31=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+3)*K+k]),b1,c31);
                c40=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+4)*K+k]),b0,c40);c41=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+4)*K+k]),b1,c41);
                c50=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+5)*K+k]),b0,c50);c51=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+5)*K+k]),b1,c51);
            }
            _mm256_storeu_ps(C+(i+0)*N+j,c00);_mm256_storeu_ps(C+(i+0)*N+j+W,c01);
            _mm256_storeu_ps(C+(i+1)*N+j,c10);_mm256_storeu_ps(C+(i+1)*N+j+W,c11);
            _mm256_storeu_ps(C+(i+2)*N+j,c20);_mm256_storeu_ps(C+(i+2)*N+j+W,c21);
            _mm256_storeu_ps(C+(i+3)*N+j,c30);_mm256_storeu_ps(C+(i+3)*N+j+W,c31);
            _mm256_storeu_ps(C+(i+4)*N+j,c40);_mm256_storeu_ps(C+(i+4)*N+j+W,c41);
            _mm256_storeu_ps(C+(i+5)*N+j,c50);_mm256_storeu_ps(C+(i+5)*N+j+W,c51);
        }
        if(j<N) scalar_tail_columns(A,B,C,N,K,i,i+RM,j);
    }
    if(i<end) scalar_rows(A,B,C,0,N,K,i,end);
}
#endif

#ifdef NATIVEAI_USE_ONEDNN
void onednn_gemm(const float* A,const float* B,float* C,std::size_t M,std::size_t N,std::size_t K){
    using namespace dnnl;
    struct Plan {
        engine eng; stream strm; memory::desc a_md,b_md,c_md; matmul op;
        Plan(std::size_t m,std::size_t n,std::size_t k)
            : eng(engine::kind::cpu,0), strm(eng),
              a_md({static_cast<dnnl_dim_t>(m),static_cast<dnnl_dim_t>(k)},memory::data_type::f32,memory::format_tag::ab),
              b_md({static_cast<dnnl_dim_t>(k),static_cast<dnnl_dim_t>(n)},memory::data_type::f32,memory::format_tag::ab),
              c_md({static_cast<dnnl_dim_t>(m),static_cast<dnnl_dim_t>(n)},memory::data_type::f32,memory::format_tag::ab),
              op(matmul::primitive_desc(eng,a_md,b_md,c_md)) {}
    };
    static thread_local std::map<std::tuple<std::size_t,std::size_t,std::size_t>,std::unique_ptr<Plan>> plans;
    const auto key=std::make_tuple(M,N,K);
    auto& plan=plans[key]; if(!plan)plan=std::make_unique<Plan>(M,N,K);
    auto am=memory(plan->a_md,plan->eng,const_cast<float*>(A));
    auto bm=memory(plan->b_md,plan->eng,const_cast<float*>(B));
    auto cm=memory(plan->c_md,plan->eng,C);
    plan->op.execute(plan->strm,{{DNNL_ARG_SRC,am},{DNNL_ARG_WEIGHTS,bm},{DNNL_ARG_DST,cm}});
    plan->strm.wait();
}
#endif

using DotKernel = float(*)(const float*, const float*, std::size_t);
float dot_scalar(const float* a,const float* b,std::size_t n){float s=0.0f;for(std::size_t i=0;i<n;++i)s+=a[i]*b[i];return s;}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx512f,fma")))
float dot_avx512(const float* a,const float* b,std::size_t n){
    __m512 acc=_mm512_setzero_ps();std::size_t i=0;
    for(;i+16<=n;i+=16)acc=_mm512_fmadd_ps(_mm512_loadu_ps(a+i),_mm512_loadu_ps(b+i),acc);
    float sum=_mm512_reduce_add_ps(acc);for(;i<n;++i)sum+=a[i]*b[i];return sum;
}
__attribute__((target("avx2,fma")))
float dot_avx2(const float* a,const float* b,std::size_t n){
    __m256 acc=_mm256_setzero_ps();std::size_t i=0;
    for(;i+8<=n;i+=8)acc=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),acc);
    alignas(32) float lanes[8];_mm256_store_ps(lanes,acc);float sum=0;for(float v:lanes)sum+=v;
    for(;i<n;++i) sum+=a[i]*b[i];
    return sum;
}
#endif
DotKernel select_dot_kernel(){
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    const char* forced=std::getenv("NATIVEAI_CPU_ISA");
    const bool has512=__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("fma");
    const bool has256=__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
    if(forced&&std::strcmp(forced,"scalar")==0)return dot_scalar;
    if(forced&&std::strcmp(forced,"avx2")==0)return has256?dot_avx2:dot_scalar;
    if(forced&&std::strcmp(forced,"avx512")==0)return has512?dot_avx512:dot_scalar;
    if(has512)return dot_avx512;
    if(has256)return dot_avx2;
#endif
    return dot_scalar;
}

[[maybe_unused]] Kernel select_kernel(){
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    const char* forced=std::getenv("NATIVEAI_CPU_ISA");
    const bool has512=__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("fma");
    const bool has256=__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
    if(forced&&std::strcmp(forced,"scalar")==0)return scalar_rows;
    if(forced&&std::strcmp(forced,"avx2")==0)return has256?avx2_rows:scalar_rows;
    if(forced&&std::strcmp(forced,"avx512")==0)return has512?avx512_rows:scalar_rows;
    if(has512)return avx512_rows;
    if(has256)return avx2_rows;
#endif
    return scalar_rows;
}
}

bool gemm_f32_reference(const float* A, const float* B, float* C,
                        std::size_t M, std::size_t N, std::size_t K,
                        std::string& error) {
    if (!valid(A, B, C, M, N, K, error)) return false;
    std::fill(C, C + M * N, 0.0f);
    scalar_rows(A,B,C,M,N,K,0,M);
    return true;
}


bool gemv_f32(const float* W,const float* x,float* y,
              std::size_t rows,std::size_t cols,std::string& error){
    if(!W||!x||!y){error="GEMV received a null buffer.";return false;}
    if(!rows||!cols){error="GEMV dimensions must be non-zero.";return false;}
    if(rows>std::numeric_limits<std::size_t>::max()/cols || rows*cols>std::numeric_limits<std::size_t>::max()/sizeof(float)){
        error="GEMV dimensions overflow addressable size.";return false;
    }
    const DotKernel dot=select_dot_kernel();
    for(std::size_t r=0;r<rows;++r)y[r]=dot(W+r*cols,x,cols);
    return true;
}

bool gemm_f32(const float* A, const float* B, float* C,
              std::size_t M, std::size_t N, std::size_t K,
              std::size_t threads, std::string& error, GemmStats* stats) {
    if (!valid(A, B, C, M, N, K, error)) return false;
    if (threads == 0 || threads > 256) { error = "GEMM thread count must be 1..256."; return false; }
    const auto start = std::chrono::steady_clock::now();
    const std::size_t workers = std::min(threads, M);
#ifdef NATIVEAI_USE_ONEDNN
    // Small and medium matrices favor the compact native micro-kernel; oneDNN's
    // packing/blocking pays off on larger matrices. Threshold is in multiply terms.
    const bool use_onednn = (static_cast<long double>(M) * static_cast<long double>(N) * static_cast<long double>(K)) >= 6.0e9L;
    if (use_onednn) {
#ifdef NATIVEAI_USE_OPENMP
        omp_set_num_threads(static_cast<int>(threads));
#endif
        try { onednn_gemm(A,B,C,M,N,K); } catch (const std::exception& ex) { error = std::string("oneDNN GEMM failed: ")+ex.what(); return false; }
        if (stats) { stats->milliseconds = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); stats->threads=threads; stats->tile_m=0; stats->tile_n=0; stats->tile_k=0; stats->backend="oneDNN"; }
        return true;
    }
#endif
    const Kernel kernel=select_kernel();
#ifdef NATIVEAI_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(workers)) if(workers > 1)
    for (std::ptrdiff_t worker = 0; worker < static_cast<std::ptrdiff_t>(workers); ++worker) {
        const std::size_t w = static_cast<std::size_t>(worker);
        const std::size_t base = M / workers, extra = M % workers;
        const std::size_t begin = w * base + std::min(w, extra);
        const std::size_t end = begin + base + (w < extra ? 1u : 0u);
        kernel(A,B,C,M,N,K,begin,end);
    }
#else
    auto work = [&](std::size_t worker) {
        const std::size_t base = M / workers, extra = M % workers;
        const std::size_t begin = worker * base + std::min(worker, extra);
        const std::size_t end = begin + base + (worker < extra ? 1u : 0u);
        kernel(A,B,C,M,N,K,begin,end);
    };
    std::vector<std::thread> pool;
    pool.reserve(workers > 0 ? workers - 1 : 0);
    for (std::size_t t = 1; t < workers; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& thread : pool) thread.join();
#endif
    if (stats) {
        stats->milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        stats->threads = workers; stats->tile_m = 6; stats->tile_n = 32; stats->tile_k = K; stats->backend = "native-SIMD";
    }
    return true;
}
}
