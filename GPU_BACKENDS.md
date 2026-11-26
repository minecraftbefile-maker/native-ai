# NativeAI 3.2.0 — Linux Vulkan backend

NativeAI supports one GPU compute backend in this release: **Vulkan**. CUDA and Apple Metal implementations and build options have been removed. Native CPU kernels remain available in every build and are used whenever Vulkan is disabled or unavailable.

## Requirements

- Linux.
- Vulkan loader and development headers (`libvulkan-dev` on Ubuntu/Debian).
- A Vulkan-capable GPU and compatible driver for hardware acceleration. Mesa's lavapipe can provide a software Vulkan device for CI/testing.
- `glslc` to compile the compute shader to SPIR-V.

Ubuntu/Debian packages:

```bash
sudo apt update
sudo apt install build-essential cmake libvulkan-dev mesa-vulkan-drivers glslc
```

## Build

```bash
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_ENABLE_VULKAN=ON -DNATIVEAI_USE_OPENMP=ON
cmake --build build-vulkan --parallel 2
./build-vulkan/nativeai-gpu-info
```

CPU-only build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_ENABLE_VULKAN=OFF -DNATIVEAI_USE_OPENMP=ON
cmake --build build --parallel 2
```

## Device selection

```bash
NATIVEAI_DEVICE=auto   ./build-vulkan/nativeai-gpt-run model.naigpt generate 'Hello' 64
NATIVEAI_DEVICE=vulkan ./build-vulkan/nativeai-gpt-train corpus.txt model.naigpt
NATIVEAI_DEVICE=cpu    ./build/nativeai-gpt-run model.naigpt generate 'Hello' 64
```

Accepted values are `auto`, `vulkan`, and `cpu`. `auto` attempts Vulkan when compiled and available, otherwise the CPU implementation is used. Explicit `vulkan` selection reports a reason if the Vulkan device or runtime is unavailable; calling operations retain CPU fallback behavior.

## Implementation scope

Vulkan currently accelerates selected FP32 row-major GEMM operations used by Transformer linear layers and dense linear backward products. Attention score/softmax, normalization, optimizer updates, tokenization, data loading, and other non-GEMM operations remain on CPU. Vulkan is not a full GPU-resident Transformer implementation.

## Verification

The Linux CI workflow has separate CPU and Vulkan jobs. The Vulkan job installs Mesa's software Vulkan driver, Vulkan headers, and `glslc`, then builds and runs the regression suite. A successful software-driver test validates Vulkan integration but does not prove performance or compatibility with every physical GPU. Hardware validation should be performed on the target Linux GPU and driver before making device-specific performance claims.
